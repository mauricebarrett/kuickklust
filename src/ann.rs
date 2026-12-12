use anyhow::{Context, Result};
use rayon::prelude::*;
use usearch::{Index, IndexOptions, MetricKind, ScalarKind};

use crate::cli::Processor;
use crate::encode::EncodedEmbeddings;

/// Fast dot product for dense `f32` slices, using runtime-detected `AVX2 + FMA` on `x86_64`.
#[inline]
pub fn dense_dot(va: &[f32], vb: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 and FMA verified at runtime; pointer reads bounded by `va.len().min(vb.len())`.
            return unsafe { dense_dot_avx2_fma(va, vb) };
        }
    }
    va.iter().zip(vb.iter()).map(|(&a, &b)| a * b).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dense_dot_avx2_fma(va: &[f32], vb: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = va.len().min(vb.len());
    let (pa, pb) = (va.as_ptr(), vb.as_ptr());
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        unsafe {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(pa.add(i + 8)),
                _mm256_loadu_ps(pb.add(i + 8)),
                acc1,
            );
            acc2 = _mm256_fmadd_ps(
                _mm256_loadu_ps(pa.add(i + 16)),
                _mm256_loadu_ps(pb.add(i + 16)),
                acc2,
            );
            acc3 = _mm256_fmadd_ps(
                _mm256_loadu_ps(pa.add(i + 24)),
                _mm256_loadu_ps(pb.add(i + 24)),
                acc3,
            );
        }
        i += 32;
    }
    let mut vsum = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    while i + 8 <= n {
        unsafe {
            vsum = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), vsum);
        }
        i += 8;
    }
    let hi = _mm256_extractf128_ps(vsum, 1);
    let lo = _mm256_castps256_ps128(vsum);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let mut total = _mm_cvtss_f32(_mm_add_ss(sums, _mm_movehl_ps(sums, sums)));
    while i < n {
        unsafe {
            total += *pa.add(i) * *pb.add(i);
        }
        i += 1;
    }
    total
}

#[derive(Debug, Clone, Copy)]
pub struct WeightedEdge {
    pub u: u32,
    pub v: u32,
    pub weight: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct GraphStats {
    pub num_nodes: usize,
    pub num_edges: usize,
    pub isolated_nodes: usize,
    pub mean_degree: f64,
    pub max_degree: usize,
}

/// Pluggable dense ANN index boundary (CPU `USearch` HNSW or GPU `cuVS` CAGRA/brute-force).
pub trait AnnIndex: Sync {
    /// Query a symmetrized, similarity-thresholded undirected k-NN edge list over indexed nodes.
    fn knn_edges(
        &self,
        embeddings: &EncodedEmbeddings,
        k: usize,
        min_similarity: f32,
    ) -> Result<(Vec<WeightedEdge>, GraphStats)>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedProcessor {
    Cpu,
    Gpu,
}

/// Resolve the active hardware processor and fail fast when `--processor gpu` is unavailable.
pub fn resolve_processor(requested: Processor) -> Result<(ResolvedProcessor, Option<String>)> {
    match requested {
        Processor::Cpu => Ok((ResolvedProcessor::Cpu, None)),
        Processor::Gpu => {
            #[cfg(feature = "gpu")]
            {
                let info = crate::ann_gpu::check_gpu_available()?;
                Ok((ResolvedProcessor::Gpu, Some(info)))
            }
            #[cfg(not(feature = "gpu"))]
            {
                anyhow::bail!(
                    "kuickklust was built without GPU support; rebuild with 'pixi run -e gpu release-gpu' or 'cargo build --release --features gpu', or pass --processor cpu"
                )
            }
        }
        Processor::Auto => {
            #[cfg(feature = "gpu")]
            {
                if let Ok(info) = crate::ann_gpu::check_gpu_available() {
                    return Ok((ResolvedProcessor::Gpu, Some(info)));
                }
            }
            Ok((ResolvedProcessor::Cpu, None))
        }
    }
}

/// Build the configured dense ANN index backend (`cuVS` on GPU, `USearch` on CPU).
pub fn build_ann_index(
    processor: ResolvedProcessor,
    embeddings: &EncodedEmbeddings,
    neighbors_hint: usize,
) -> Result<(Box<dyn AnnIndex>, &'static str)> {
    if processor == ResolvedProcessor::Gpu {
        #[cfg(feature = "gpu")]
        {
            let (backend, label) = crate::ann_gpu::CuvsBackend::build(embeddings, neighbors_hint)?;
            return Ok((Box::new(backend), label));
        }
        #[cfg(not(feature = "gpu"))]
        {
            anyhow::bail!("GPU processor requested without Cargo 'gpu' feature");
        }
    }
    Ok((
        Box::new(UsearchBackend::build(embeddings, neighbors_hint)?),
        "USearch",
    ))
}

const ORPHAN_EXACT_LIMIT: usize = 4_096;
const ORPHAN_SELF_SIM_THRESHOLD: f32 = 0.99;

/// Deterministic SplitMix64 Fisher-Yates shuffle so HNSW parallel insertion interleaves
/// distinct taxa/samples evenly regardless of input ordering or worker thread count.
fn shuffle_deterministic(ids: &mut [usize], mut state: u64) {
    for i in (1..ids.len()).rev() {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let j = (z as usize) % (i + 1);
        ids.swap(i, j);
    }
}

/// Rescue edges among vectors stranded in disconnected HNSW components unreachable from the
/// entry point (e.g., rare orthogonal taxa inserted after dominant clusters saturate layer-0 slots).
fn rescue_orphan_edges(
    orphans: &[usize],
    embeddings: &EncodedEmbeddings,
    k: usize,
    min_similarity: f32,
) -> Result<Vec<WeightedEdge>> {
    if orphans.len() <= 1 || k == 0 {
        return Ok(Vec::new());
    }
    let dim = embeddings.dim;
    if orphans.len() <= ORPHAN_EXACT_LIMIT {
        let edges = orphans
            .par_iter()
            .flat_map(|&u| {
                let row_u = &embeddings.data[u * dim..(u + 1) * dim];
                let mut hits: Vec<(f32, usize)> = Vec::new();
                for &v in orphans {
                    if v == u {
                        continue;
                    }
                    let row_v = &embeddings.data[v * dim..(v + 1) * dim];
                    let sim = dense_dot(row_u, row_v).clamp(0.0, 1.0);
                    if sim >= min_similarity {
                        hits.push((sim, v));
                    }
                }
                if hits.len() > k {
                    hits.select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                    hits.truncate(k);
                }
                hits.into_iter()
                    .map(|(sim, v)| WeightedEdge {
                        u: u.min(v) as u32,
                        v: u.max(v) as u32,
                        weight: sim,
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        return Ok(edges);
    }

    let mut sub_data = Vec::with_capacity(orphans.len() * dim);
    for &uid in orphans {
        sub_data.extend_from_slice(&embeddings.data[uid * dim..(uid + 1) * dim]);
    }
    let sub_emb = EncodedEmbeddings {
        data: sub_data,
        dim,
        is_zero_norm: vec![false; orphans.len()],
        active_words: embeddings.active_words,
        total_words: embeddings.total_words,
        zero_norm_count: 0,
    };
    let sub_index = UsearchBackend::build(&sub_emb, k)?;
    let k_query = (k + 1).min(orphans.len());
    let ef_search = (k * 6).max(128).max(k_query);
    sub_index.index.change_expansion_search(ef_search);

    let edges: Vec<WeightedEdge> = (0..orphans.len())
        .into_par_iter()
        .try_fold(Vec::new, |mut local, lu| -> Result<Vec<WeightedEdge>> {
            let row = &sub_emb.data[lu * dim..(lu + 1) * dim];
            let matches = sub_index
                .index
                .search(row, k_query)
                .context("USearch orphan rescue k-NN search failed")?;
            let u = orphans[lu];
            for (&key, &dist) in matches.keys.iter().zip(matches.distances.iter()) {
                let lv = key as usize;
                if lv == lu {
                    continue;
                }
                let sim = (1.0 - dist).clamp(0.0, 1.0);
                if sim >= min_similarity {
                    let v = orphans[lv];
                    local.push(WeightedEdge {
                        u: u.min(v) as u32,
                        v: u.max(v) as u32,
                        weight: sim,
                    });
                }
            }
            Ok(local)
        })
        .try_reduce(Vec::new, |mut a, b| {
            a.extend(b);
            Ok(a)
        })?;
    Ok(edges)
}

pub struct UsearchBackend {
    index: Index,
    indexed_count: usize,
}

impl UsearchBackend {
    pub fn build(embeddings: &EncodedEmbeddings, neighbors_hint: usize) -> Result<Self> {
        let n_nodes = embeddings.is_zero_norm.len();
        let mut active_ids: Vec<usize> = (0..n_nodes)
            .filter(|&i| !embeddings.is_zero_norm[i])
            .collect();
        let indexed_count = active_ids.len();
        let dim = embeddings.dim;
        shuffle_deterministic(&mut active_ids, 0x9E37_79B9_7F4A_7C15);

        let options = IndexOptions {
            dimensions: dim,
            metric: MetricKind::IP,
            quantization: ScalarKind::F16,
            connectivity: neighbors_hint.clamp(24, 48),
            expansion_add: 128,
            expansion_search: (neighbors_hint * 6).max(128),
            multi: false,
        };
        let index = Index::new(&options).context("failed to initialize USearch HNSW index")?;
        index
            .reserve_capacity_and_threads(indexed_count.max(1), rayon::current_num_threads().max(1))
            .context("failed to reserve USearch index capacity and thread contexts")?;

        active_ids.par_iter().try_for_each(|&id| -> Result<()> {
            index
                .add(id as u64, &embeddings.data[id * dim..(id + 1) * dim])
                .with_context(|| format!("USearch failed to insert vector {id}"))
        })?;

        Ok(Self {
            index,
            indexed_count,
        })
    }
}

pub(crate) fn finalize_undirected_edges(
    mut edges: Vec<WeightedEdge>,
    n_nodes: usize,
) -> (Vec<WeightedEdge>, GraphStats) {
    // Symmetrize & deduplicate undirected edges, retaining max weight on bidirectional hits.
    edges.par_sort_unstable_by(|a, b| {
        a.u.cmp(&b.u)
            .then(a.v.cmp(&b.v))
            .then(b.weight.total_cmp(&a.weight))
    });
    edges.dedup_by(|a, b| a.u == b.u && a.v == b.v);

    let mut degrees = vec![0usize; n_nodes];
    for e in &edges {
        degrees[e.u as usize] += 1;
        degrees[e.v as usize] += 1;
    }
    let isolated_nodes = degrees.iter().filter(|&&d| d == 0).count();
    let max_degree = degrees.iter().copied().max().unwrap_or(0);
    let mean_degree = if n_nodes == 0 {
        0.0
    } else {
        (2.0 * edges.len() as f64) / (n_nodes as f64)
    };

    (
        edges,
        GraphStats {
            num_nodes: n_nodes,
            num_edges: 0, // filled below
            isolated_nodes,
            mean_degree,
            max_degree,
        },
    )
}

impl AnnIndex for UsearchBackend {
    fn knn_edges(
        &self,
        embeddings: &EncodedEmbeddings,
        k: usize,
        min_similarity: f32,
    ) -> Result<(Vec<WeightedEdge>, GraphStats)> {
        let n_nodes = embeddings.is_zero_norm.len();
        if self.indexed_count <= 1 || k == 0 {
            return Ok((
                Vec::new(),
                GraphStats {
                    num_nodes: n_nodes,
                    num_edges: 0,
                    isolated_nodes: n_nodes,
                    mean_degree: 0.0,
                    max_degree: 0,
                },
            ));
        }

        let k_query = (k + 1).min(self.indexed_count);
        let ef_search = (k * 6).max(128).max(k_query);
        self.index.change_expansion_search(ef_search);
        let dim = embeddings.dim;

        let (mut raw_edges, orphans): (Vec<WeightedEdge>, Vec<usize>) = (0..n_nodes)
            .into_par_iter()
            .filter(|&u| !embeddings.is_zero_norm[u])
            .try_fold(
                || (Vec::new(), Vec::new()),
                |(mut local_edges, mut local_orphans),
                 u|
                 -> Result<(Vec<WeightedEdge>, Vec<usize>)> {
                    let row = &embeddings.data[u * dim..(u + 1) * dim];
                    let matches = self
                        .index
                        .search(row, k_query)
                        .context("USearch k-NN search failed")?;
                    let mut reached_self = false;
                    let mut max_sim = 0.0_f32;
                    for (&key, &dist) in matches.keys.iter().zip(matches.distances.iter()) {
                        let v = key as usize;
                        let sim = (1.0 - dist).clamp(0.0, 1.0);
                        if sim > max_sim {
                            max_sim = sim;
                        }
                        if v == u {
                            reached_self = true;
                            continue;
                        }
                        if sim >= min_similarity {
                            local_edges.push(WeightedEdge {
                                u: u.min(v) as u32,
                                v: u.max(v) as u32,
                                weight: sim,
                            });
                        }
                    }
                    if !reached_self && max_sim < ORPHAN_SELF_SIM_THRESHOLD {
                        local_orphans.push(u);
                    }
                    Ok((local_edges, local_orphans))
                },
            )
            .try_reduce(
                || (Vec::new(), Vec::new()),
                |(mut edges_a, mut orphans_a), (edges_b, orphans_b)| {
                    edges_a.extend(edges_b);
                    orphans_a.extend(orphans_b);
                    Ok((edges_a, orphans_a))
                },
            )?;

        if orphans.len() >= 2 {
            raw_edges.extend(rescue_orphan_edges(
                &orphans,
                embeddings,
                k,
                min_similarity,
            )?);
        }

        let (edges, mut stats) = finalize_undirected_edges(raw_edges, n_nodes);
        stats.num_edges = edges.len();
        Ok((edges, stats))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_dot_matches_f64_reference_across_tail_lengths() {
        for len in [0usize, 1, 7, 8, 15, 31, 32, 33, 63, 64, 4096, 4103] {
            let a: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.137).sin()).collect();
            let b: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.271).cos()).collect();
            let got = dense_dot(&a, &b);
            let expected: f64 = a
                .iter()
                .zip(&b)
                .map(|(&x, &y)| (x as f64) * (y as f64))
                .sum();
            let tol = (len.max(1) as f32) * 1e-6;
            assert!(
                (got - expected as f32).abs() <= tol,
                "len={len}: got {got}, expected {expected}"
            );
        }
    }

    #[test]
    fn resolve_processor_cpu_and_auto_behave_cleanly() {
        assert_eq!(
            resolve_processor(Processor::Cpu).unwrap(),
            (ResolvedProcessor::Cpu, None)
        );
        let (auto_proc, _) = resolve_processor(Processor::Auto).unwrap();
        #[cfg(not(feature = "gpu"))]
        {
            assert_eq!(auto_proc, ResolvedProcessor::Cpu);
            assert!(resolve_processor(Processor::Gpu).is_err());
        }
        #[cfg(feature = "gpu")]
        {
            let _ = auto_proc;
        }
    }

    #[test]
    fn usearch_dense_separates_two_clusters_and_skips_zero_norm() {
        let vecs: Vec<[f32; 4]> = vec![
            [1.0, 0.0, 0.0, 0.0],
            [0.99, 0.14106736, 0.0, 0.0],
            [0.98, -0.19899749, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.99, 0.14106736],
            [0.0, 0.0, 0.98, -0.19899749],
            [0.0, 0.0, 0.0, 0.0],
        ];
        let emb = EncodedEmbeddings {
            data: vecs.iter().flat_map(|v| v.iter().copied()).collect(),
            dim: 4,
            is_zero_norm: vec![false, false, false, false, false, false, true],
            active_words: 4,
            total_words: 4,
            zero_norm_count: 1,
        };

        let backend = UsearchBackend::build(&emb, 10).unwrap();
        let (edges, stats) = backend.knn_edges(&emb, 10, 0.8).unwrap();

        assert_eq!(stats.num_nodes, 7);
        assert_eq!(stats.isolated_nodes, 1);
        assert_eq!(edges.len(), 6);
        for e in &edges {
            let same_group = (e.u < 3 && e.v < 3) || (e.u >= 3 && e.u < 6 && e.v >= 3 && e.v < 6);
            assert!(same_group, "unexpected cross-cluster edge: {e:?}");
            let expected = dense_dot(&vecs[e.u as usize], &vecs[e.v as usize]);
            assert!(
                (e.weight - expected).abs() < 2e-3,
                "USearch F16 cosine {} drifted from exact dot {}",
                e.weight,
                expected
            );
        }
    }

    #[test]
    fn usearch_recalls_separated_islands_under_parallel_insert() {
        let dim = 32usize;
        let per_island = 600usize;
        let n = 4 * per_island;
        let mut data = vec![0.0_f32; n * dim];

        for island in 0..4usize {
            let base_col = island * 8;
            for i in 0..per_island {
                let uid = island * per_island + i;
                let row = &mut data[uid * dim..(uid + 1) * dim];
                row[base_col] = 0.98;
                row[base_col + 1 + (i % 7)] = 0.19899749;
                let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
                for v in row.iter_mut() {
                    *v /= norm;
                }
            }
        }

        let emb = EncodedEmbeddings {
            data,
            dim,
            is_zero_norm: vec![false; n],
            active_words: dim,
            total_words: dim,
            zero_norm_count: 0,
        };

        let backend = UsearchBackend::build(&emb, 20).unwrap();
        let (edges, stats) = backend.knn_edges(&emb, 20, 0.90).unwrap();
        assert_eq!(stats.isolated_nodes, 0, "no island nodes should be dropped");
        assert!(edges.len() >= n * 5);
        for e in &edges {
            assert_eq!(
                (e.u as usize) / per_island,
                (e.v as usize) / per_island,
                "unexpected cross-island edge: {e:?}"
            );
        }
    }

    #[test]
    fn usearch_recalls_rare_orthogonal_island_under_single_thread() {
        let dim = 32usize;
        let dominant_n = 1_200usize;
        let rare_n = 15usize;
        let n = dominant_n + rare_n;
        let mut data = vec![0.0_f32; n * dim];

        for i in 0..dominant_n {
            let row = &mut data[i * dim..(i + 1) * dim];
            row[0] = 0.98;
            row[1 + (i % 7)] = 0.19899749;
            let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            for v in row.iter_mut() {
                *v /= norm;
            }
        }
        for i in 0..rare_n {
            let uid = dominant_n + i;
            let row = &mut data[uid * dim..(uid + 1) * dim];
            row[16] = 0.98;
            row[17 + (i % 7)] = 0.19899749;
            let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            for v in row.iter_mut() {
                *v /= norm;
            }
        }

        let emb = EncodedEmbeddings {
            data,
            dim,
            is_zero_norm: vec![false; n],
            active_words: dim,
            total_words: dim,
            zero_norm_count: 0,
        };

        // Run inside a dedicated 1-thread Rayon pool (worst case for HNSW island stranding).
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let (edges, stats) = pool.install(|| {
            let backend = UsearchBackend::build(&emb, 20).unwrap();
            backend.knn_edges(&emb, 20, 0.90).unwrap()
        });

        assert_eq!(
            stats.isolated_nodes, 0,
            "rare orthogonal island should not be dropped under single-threaded HNSW insert"
        );
        for e in &edges {
            let u_rare = (e.u as usize) >= dominant_n;
            let v_rare = (e.v as usize) >= dominant_n;
            assert_eq!(u_rare, v_rare, "unexpected cross-island edge: {e:?}");
        }
    }
}
