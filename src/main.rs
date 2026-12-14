use std::time::Instant;

use anyhow::{Context, Result};
use clap::Parser;

use kuickklust::ann::{build_ann_index, resolve_processor};
use kuickklust::cli::Args;
use kuickklust::cluster::cluster_graph;
use kuickklust::consensus::{
    build_output_clusters, merge_output_clusters_by_identity, remove_chimeric_clusters,
};
use kuickklust::encode::{EXACT_DENSE_DIM_LIMIT, KmerSpec, encode_dataset};
use kuickklust::io::{
    load_dataset, resolve_samples, write_assignments_tsv, write_chimeras_fasta, write_counts_tsv,
    write_representatives_fasta,
};
use kuickklust::log::RunLogger;

fn main() -> Result<()> {
    let args = Args::parse();
    args.validate()?;

    let kmer_weight = args.kmer_weight;
    let rbf_bins = args.rbf_bins;
    let min_similarity = args.resolved_min_similarity();
    let merge_identity = args.merge_identity;

    let (resolved_proc, gpu_info) = resolve_processor(args.processor)?;
    let exact_dim = KmerSpec::exact_dim(kmer_weight, rbf_bins)?;
    let (vector_dim, auto_sketch) = args.resolve_vector_dim(exact_dim)?;
    let spec = KmerSpec::new(kmer_weight, rbf_bins, args.rbf_sigma_scale, vector_dim)?;

    if let Some(threads) = args.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global()
            .context("failed to configure Rayon thread pool")?;
    }

    let mut logger = RunLogger::new(&args.output)?;
    let proc_note = match &gpu_info {
        Some(dev) => format!("gpu ({dev})"),
        None => "cpu".to_string(),
    };
    logger.stage(&format!(
        "kuickklust v{} starting (processor={}, threads={}, seed={})",
        env!("CARGO_PKG_VERSION"),
        proc_note,
        rayon::current_num_threads(),
        args.seed
    ))?;
    logger.line(&format!(
        "params: preset={:?} kmer_weight={} rbf_bins={} rbf_sigma_scale={} vector_dim={} min_df={} idf_mode={:?} neighbors={} min_similarity={} resolution={} merge_identity={} chimera_min_score={} min_cluster_size={} processor={:?} rep_mode={:?} poa_reads={}",
        args.preset,
        kmer_weight,
        rbf_bins,
        args.rbf_sigma_scale,
        vector_dim,
        args.min_df,
        args.idf_mode,
        args.neighbors,
        min_similarity,
        args.resolution,
        merge_identity,
        args.chimera_min_score,
        args.min_cluster_size,
        args.processor,
        args.rep_mode,
        args.poa_reads
    ))?;
    if auto_sketch {
        logger.line(&format!(
            "note: auto-selected --vector-dim {vector_dim} CountSketch for dense ANN (exact_dim={exact_dim} > {})",
            EXACT_DENSE_DIM_LIMIT
        ))?;
    }

    // Stage 1: Sample discovery, streaming FASTX ingestion, and exact dereplication.
    let t1 = Instant::now();
    let samples = resolve_samples(&args)?;
    let dataset = load_dataset(&samples, args.write_assignments)?;
    let dedup_ratio = if dataset.num_unique() == 0 {
        0.0
    } else {
        dataset.total_reads as f64 / dataset.num_unique() as f64
    };
    let median_len = dataset.median_read_len();
    logger.stage(&format!(
        "stage 1 (load & exact dedup) done in {:.2}s: samples={}, total_reads={}, unique_seqs={}, dedup_ratio={:.2}x, len_bp={}/{}/{} (min/med/max)",
        t1.elapsed().as_secs_f64(),
        samples.len(),
        dataset.total_reads,
        dataset.num_unique(),
        dedup_ratio,
        dataset.min_len,
        median_len,
        dataset.max_len
    ))?;

    let fasta_path = args.output.join("representatives.fasta");
    let chimeras_path = args.output.join("chimeras.fasta");
    let counts_path = args.output.join("counts.tsv");
    let assigns_path = args.output.join("assignments.tsv");

    if dataset.total_reads == 0 {
        write_representatives_fasta(&fasta_path, &[])?;
        write_chimeras_fasta(&chimeras_path, &[])?;
        write_counts_tsv(&counts_path, &dataset.sample_names, &[])?;
        if args.write_assignments {
            write_assignments_tsv(&assigns_path, &dataset, &[])?;
        }
        logger.stage("no reads found across inputs; wrote empty outputs")?;
        return Ok(());
    }

    // Stage 2: Spaced Gaussian-RBF k-mer encoding (exact dense or CountSketch).
    let t2 = Instant::now();
    let embeddings = encode_dataset(&dataset, &spec, args.min_df, args.idf_mode, args.seed);
    logger.stage(&format!(
        "stage 2 (RBF encode) done in {:.2}s: repr={}, dim={}, active_words={}/{} (min_df={}, idf={:?}), zero_norm_seqs={}",
        t2.elapsed().as_secs_f64(),
        embeddings.repr_label(spec.mode),
        embeddings.dim,
        embeddings.active_words,
        embeddings.total_words,
        args.min_df,
        args.idf_mode,
        embeddings.zero_norm_count
    ))?;

    // Stage 3: Pluggable dense ANN k-NN graph construction (CPU USearch or GPU cuVS).
    let t3 = Instant::now();
    let (ann, ann_label) = build_ann_index(resolved_proc, &embeddings, args.neighbors)?;
    let (edges, graph_stats) = ann.knn_edges(&embeddings, args.neighbors, min_similarity)?;
    logger.stage(&format!(
        "stage 3 ({ann_label} k-NN graph) done in {:.2}s: nodes={}, edges={}, mean_deg={:.2}, max_deg={}, isolated={}",
        t3.elapsed().as_secs_f64(),
        graph_stats.num_nodes,
        graph_stats.num_edges,
        graph_stats.mean_degree,
        graph_stats.max_degree,
        graph_stats.isolated_nodes
    ))?;

    // Stage 4: Parallel CPM Leiden + min-cluster-size filter.
    let t4 = Instant::now();
    let mut clustered = cluster_graph(
        &dataset,
        &embeddings,
        &edges,
        args.resolution,
        args.min_cluster_size,
        args.seed,
    )?;
    let cs = clustered.stats;
    let pct_clustered = 100.0 * (cs.clustered_reads as f64) / (dataset.total_reads as f64);
    logger.stage(&format!(
        "stage 4 (CPM Leiden) done in {:.2}s: raw_clusters={}, retained={}, dropped={} ({} reads), clustered_reads={}/{} ({:.2}%), size_min/med/p90/max={}/{}/{}/{}, quality={:.4}",
        t4.elapsed().as_secs_f64(),
        cs.raw_leiden_clusters,
        cs.retained_clusters,
        cs.dropped_clusters,
        cs.dropped_reads,
        cs.clustered_reads,
        dataset.total_reads,
        pct_clustered,
        cs.size_min,
        cs.size_median,
        cs.size_p90,
        cs.size_max,
        cs.leiden_quality
    ))?;

    // Stage 5: Representative consensus (SIMD POA / medoid), post-POA alignment merge, chimera filter, and outputs.
    let t5 = Instant::now();
    let raw_outputs = build_output_clusters(
        &clustered.clusters,
        &dataset,
        &embeddings,
        args.rep_mode,
        args.poa_reads,
    )?;
    let (merged_outputs, align_stats) = merge_output_clusters_by_identity(
        raw_outputs,
        &clustered.clusters,
        &mut clustered.unique_to_cluster,
        merge_identity,
    )?;
    let (output_clusters, chimeras, chimera_stats) = remove_chimeric_clusters(
        merged_outputs,
        &mut clustered.unique_to_cluster,
        args.chimera_min_score,
    )?;
    write_representatives_fasta(&fasta_path, &output_clusters)?;
    write_chimeras_fasta(&chimeras_path, &chimeras)?;
    write_counts_tsv(&counts_path, &dataset.sample_names, &output_clusters)?;

    if args.write_assignments {
        let uid_to_label: Vec<Option<String>> = clustered
            .unique_to_cluster
            .iter()
            .map(|opt| opt.map(|c_idx| output_clusters[c_idx].id.clone()))
            .collect();
        write_assignments_tsv(&assigns_path, &dataset, &uid_to_label)?;
    }

    let align_note = if merge_identity > 0.0 {
        format!(
            "align_merge={}->{} ({} pairs), ",
            align_stats.before_clusters, align_stats.after_clusters, align_stats.aligned_pairs
        )
    } else {
        String::new()
    };
    let chimera_note = if args.chimera_min_score > 0.0 {
        format!(
            "chimeras={} ({} reads, {} pairs), ",
            chimera_stats.removed_clusters,
            chimera_stats.removed_reads,
            chimera_stats.aligned_pairs
        )
    } else {
        String::new()
    };
    logger.stage(&format!(
        "stage 5 (consensus & write outputs) done in {:.2}s: {align_note}{chimera_note}wrote {} clusters to {}",
        t5.elapsed().as_secs_f64(),
        output_clusters.len(),
        args.output.display()
    ))?;

    // Per-sample clustering retention summary in `kuickklust.log`.
    logger.line("")?;
    logger.line("per_sample_summary:")?;
    logger.line("sample\ttotal_reads\tclustered_reads\tpct_clustered\tclusters_present")?;
    for (s_idx, sample_name) in dataset.sample_names.iter().enumerate() {
        let total = dataset.sample_total_reads[s_idx];
        let mut s_clustered = 0u64;
        let mut s_present = 0usize;
        for c in &output_clusters {
            let cnt = c.per_sample[s_idx];
            if cnt > 0 {
                s_clustered += cnt;
                s_present += 1;
            }
        }
        let pct = if total == 0 {
            0.0
        } else {
            100.0 * (s_clustered as f64) / (total as f64)
        };
        logger.line(&format!(
            "{sample_name}\t{total}\t{s_clustered}\t{pct:.2}\t{s_present}"
        ))?;
    }

    logger.stage(&format!(
        "kuickklust finished in {:.2}s",
        logger.elapsed_secs()
    ))?;
    logger.flush()?;
    Ok(())
}
