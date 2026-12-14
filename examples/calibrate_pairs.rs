use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use needletail::{Sequence, parse_fastx_file};
use rayon::prelude::*;
use spoars::align::{AlignmentType, Scoring, SimdEngine};
use spoars::graph::Graph;

use kuickklust::ann::{build_ann_index, dense_dot, resolve_processor};
use kuickklust::cli::{DEFAULT_SKETCH_DIM, IdfMode, Processor};
use kuickklust::consensus::pairwise_alignment_identity;
use kuickklust::encode::{KmerSpec, encode_dataset};
use kuickklust::io::{SampleSpec, load_dataset};

const RBF_BINS: usize = 2;
const RBF_SIGMA_SCALE: f32 = 0.8;
const NEIGHBORS: usize = 20;

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
enum Backend {
    Cpu,
    Gpu,
}

impl From<Backend> for Processor {
    fn from(b: Backend) -> Self {
        match b {
            Backend::Cpu => Processor::Cpu,
            Backend::Gpu => Processor::Gpu,
        }
    }
}

#[derive(Parser, Debug)]
#[command(name = "calibrate_pairs")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Args, Debug)]
struct KnnArgs {
    #[arg(short, long)]
    input: PathBuf,
    #[arg(long)]
    nodes_out: PathBuf,
    #[arg(long)]
    edges_out: PathBuf,
    #[arg(long, default_value_t = 8)]
    kmer_weight: usize,
    #[arg(long, default_value_t = 2)]
    min_df: u32,
    #[arg(long, value_enum, default_value_t = IdfMode::DatasetSqrt)]
    idf_mode: IdfMode,
    #[arg(long, default_value_t = 50_000)]
    bg_pairs: usize,
    #[arg(long, value_enum, default_value_t = Backend::Cpu)]
    processor: Backend,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(short = 't', long)]
    threads: Option<usize>,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Encode FASTX, emit nodes.tsv and packed binary edges.bin (u32, u32, f32, u32)
    KnnPairs(KnnArgs),
    /// Compute exact kuickklust spoars overlap alignment identity for candidate sequence pairs
    AlignPairs {
        #[arg(long)]
        fasta: PathBuf,
        #[arg(long)]
        pairs: PathBuf,
        #[arg(short, long)]
        out: PathBuf,
        #[arg(short = 't', long)]
        threads: Option<usize>,
    },
}

fn run_knn_pairs(args: KnnArgs) -> Result<()> {
    let t0 = Instant::now();
    let (resolved_proc, gpu_info) = resolve_processor(args.processor.into())?;
    let spec = KmerSpec::new(
        args.kmer_weight,
        RBF_BINS,
        RBF_SIGMA_SCALE,
        DEFAULT_SKETCH_DIM,
    )?;

    let samples = vec![SampleSpec {
        name: "calibration".to_string(),
        path: args.input,
    }];
    let dataset = load_dataset(&samples, true)?;
    let n_unique = dataset.num_unique();

    let embeddings = encode_dataset(&dataset, &spec, args.min_df, args.idf_mode, args.seed);
    let (ann, ann_label) = build_ann_index(resolved_proc, &embeddings, NEIGHBORS)?;
    let (edges, stats) = ann.knn_edges(&embeddings, NEIGHBORS, 0.0)?;

    let mut node_ops: Vec<HashMap<String, u32>> = vec![HashMap::new(); n_unique];
    for (read_id, _, uid) in dataset.read_assignments.as_deref().unwrap() {
        let op_id = read_id.split('|').next().unwrap_or(read_id);
        *node_ops[*uid as usize]
            .entry(op_id.to_string())
            .or_insert(0) += 1;
    }

    let mut nw = BufWriter::new(File::create(&args.nodes_out)?);
    writeln!(nw, "unique_idx\ttotal_reads\top_counts")?;
    for (uid, ops) in node_ops.iter().enumerate() {
        let mut pairs: Vec<(&String, &u32)> = ops.iter().collect();
        pairs.sort_unstable_by(|a, b| a.0.cmp(b.0));
        let op_str = pairs
            .iter()
            .map(|(k, v)| format!("{k}:{v}"))
            .collect::<Vec<_>>()
            .join(";");
        writeln!(nw, "{uid}\t{}\t{op_str}", dataset.total_counts[uid])?;
    }
    nw.flush()?;

    // Deterministic random background pairs (disjoint from k-NN edges) to anchor the far tail.
    let active: Vec<u32> = (0..n_unique as u32)
        .filter(|&u| !embeddings.is_zero_norm[u as usize])
        .collect();
    let max_possible = active.len().saturating_mul(active.len().saturating_sub(1)) / 2;
    let target_bg = args.bg_pairs.min(max_possible.saturating_sub(edges.len()));
    let mut seen_bg: HashSet<(u32, u32)> = HashSet::with_capacity(target_bg);
    let mut bg_list: Vec<(u32, u32, f32)> = Vec::with_capacity(target_bg);

    let mut state = args.seed ^ 0xBADC_0FFE_E000_0001;
    let dim = embeddings.dim;
    for _ in 0..target_bg.saturating_mul(10) {
        if bg_list.len() >= target_bg {
            break;
        }
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let h1 = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let ia = ((h1 ^ (h1 >> 31)) as usize) % active.len();
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let h2 = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let ib = ((h2 ^ (h2 >> 31)) as usize) % active.len();
        if ia == ib {
            continue;
        }
        let (u, v) = if active[ia] < active[ib] {
            (active[ia], active[ib])
        } else {
            (active[ib], active[ia])
        };
        if edges.binary_search_by_key(&(u, v), |e| (e.u, e.v)).is_ok() || !seen_bg.insert((u, v)) {
            continue;
        }
        let row_u = &embeddings.data[u as usize * dim..(u as usize + 1) * dim];
        let row_v = &embeddings.data[v as usize * dim..(v as usize + 1) * dim];
        bg_list.push((u, v, dense_dot(row_u, row_v).clamp(0.0, 1.0)));
    }

    // Write packed 16-byte little-endian records: (u: u32, v: u32, cosine: f32, is_knn: u32).
    let mut ew = BufWriter::new(File::create(&args.edges_out)?);
    for e in &edges {
        ew.write_all(&e.u.to_le_bytes())?;
        ew.write_all(&e.v.to_le_bytes())?;
        ew.write_all(&e.weight.to_le_bytes())?;
        ew.write_all(&1u32.to_le_bytes())?;
    }
    for (u, v, sim) in &bg_list {
        ew.write_all(&u.to_le_bytes())?;
        ew.write_all(&v.to_le_bytes())?;
        ew.write_all(&sim.to_le_bytes())?;
        ew.write_all(&0u32.to_le_bytes())?;
    }
    ew.flush()?;

    eprintln!(
        "knn-pairs done in {:.2}s ({ann_label}{}, idf={:?}): reads={}, unique={}, dim={}, knn={}, bg={}",
        t0.elapsed().as_secs_f64(),
        gpu_info
            .as_deref()
            .map(|g| format!(" {g}"))
            .unwrap_or_default(),
        args.idf_mode,
        dataset.total_reads,
        stats.num_nodes,
        embeddings.dim,
        edges.len(),
        bg_list.len()
    );
    Ok(())
}

fn run_align_pairs(fasta: PathBuf, pairs: PathBuf, out: PathBuf) -> Result<()> {
    let t0 = Instant::now();
    let mut seq_ids: Vec<String> = Vec::new();
    let mut seqs: Vec<Vec<u8>> = Vec::new();
    let mut id_to_idx: HashMap<String, usize> = HashMap::new();

    let mut reader = parse_fastx_file(&fasta)?;
    while let Some(rec) = reader.next() {
        let rec = rec?;
        let raw_id = rec.id();
        let end = raw_id
            .iter()
            .position(|b| b.is_ascii_whitespace())
            .unwrap_or(raw_id.len());
        let id = String::from_utf8_lossy(&raw_id[..end]).into_owned();
        id_to_idx.insert(id.clone(), seqs.len());
        seq_ids.push(id);
        seqs.push(rec.normalize(false).into_owned());
    }

    let mut grouped: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut total_pairs = 0usize;
    for line in BufReader::new(File::open(&pairs)?).lines().skip(1) {
        let line = line?;
        let (a, b) = line
            .trim()
            .split_once('\t')
            .context("malformed pair line")?;
        let (ia, ib) = (id_to_idx[a], id_to_idx[b]);
        let (u, v) = if ia <= ib { (ia, ib) } else { (ib, ia) };
        grouped.entry(u).or_default().push(v);
        total_pairs += 1;
    }

    let mut work: Vec<(usize, Vec<usize>)> = grouped.into_iter().collect();
    work.sort_unstable_by_key(|(u, _)| *u);

    let scoring = Scoring::spoa_default();
    let aligned_chunks: Result<Vec<Vec<(usize, usize, f32)>>> = work
        .par_iter()
        .map_init(
            || SimdEngine::new(AlignmentType::Global, scoring),
            |engine, (u, vs)| -> Result<Vec<(usize, usize, f32)>> {
                let seq_u = &seqs[*u];
                let mut graph_u = Graph::new();
                graph_u.add_alignment_weight(&[], seq_u, 1)?;
                Ok(vs
                    .iter()
                    .map(|&v| {
                        (
                            *u,
                            v,
                            pairwise_alignment_identity(engine, seq_u, &graph_u, &seqs[v]),
                        )
                    })
                    .collect())
            },
        )
        .collect();

    let mut ow = BufWriter::new(File::create(&out)?);
    writeln!(ow, "seq_a\tseq_b\tidentity")?;
    for chunk in aligned_chunks? {
        for (u, v, id) in chunk {
            writeln!(ow, "{}\t{}\t{:.6}", seq_ids[u], seq_ids[v], id)?;
        }
    }
    ow.flush()?;

    eprintln!(
        "align-pairs done in {:.2}s: seqs={}, pairs={total_pairs}",
        t0.elapsed().as_secs_f64(),
        seqs.len()
    );
    Ok(())
}

fn main() -> Result<()> {
    let init_threads = |threads: Option<usize>| -> Result<()> {
        if let Some(t) = threads {
            rayon::ThreadPoolBuilder::new()
                .num_threads(t)
                .build_global()?;
        }
        Ok(())
    };

    match Cli::parse().command {
        Command::KnnPairs(args) => {
            init_threads(args.threads)?;
            run_knn_pairs(args)
        }
        Command::AlignPairs {
            fasta,
            pairs,
            out,
            threads,
        } => {
            init_threads(threads)?;
            run_align_pairs(fasta, pairs, out)
        }
    }
}
