use std::cmp::Reverse;

use anyhow::{Context, Result};
use leiden_rs::{GraphDataBuilder, Leiden, LeidenConfig, QualityType};
use rayon::prelude::*;

use crate::ann::{WeightedEdge, dense_dot};
use crate::encode::EncodedEmbeddings;
use crate::io::UniqueDataset;

#[derive(Debug, Clone)]
pub struct Centroid(pub Vec<f32>);

impl Centroid {
    #[inline]
    pub fn dot(&self, other: &Self) -> f32 {
        dense_dot(&self.0, &other.0)
    }

    #[inline]
    pub fn dot_member(&self, embeddings: &EncodedEmbeddings, uid: usize) -> f32 {
        let dim = embeddings.dim;
        let row = &embeddings.data[uid * dim..(uid + 1) * dim];
        dense_dot(&self.0, row)
    }
}

#[derive(Debug, Clone)]
pub struct Cluster {
    pub id: String,
    pub members: Vec<u32>,
    pub total_reads: u64,
    pub centroid: Centroid,
    pub has_centroid: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ClusterStats {
    pub raw_leiden_clusters: usize,
    pub retained_clusters: usize,
    pub dropped_clusters: usize,
    pub dropped_reads: u64,
    pub clustered_reads: u64,
    pub leiden_quality: f64,
    pub size_min: u64,
    pub size_median: u64,
    pub size_p90: u64,
    pub size_max: u64,
}

pub struct ClusterResult {
    pub clusters: Vec<Cluster>,
    /// Maps each `unique_idx` to its retained cluster index in `clusters`, or `None` if filtered out.
    pub unique_to_cluster: Vec<Option<usize>>,
    pub stats: ClusterStats,
}

fn compute_weighted_centroid(
    members: &[u32],
    dataset: &UniqueDataset,
    embeddings: &EncodedEmbeddings,
) -> (Centroid, bool) {
    let dim = embeddings.dim;
    if members.len() == 1 {
        let idx = members[0] as usize;
        return if embeddings.is_zero_norm[idx] {
            (Centroid(vec![0.0; dim]), false)
        } else {
            (
                Centroid(embeddings.data[idx * dim..(idx + 1) * dim].to_vec()),
                true,
            )
        };
    }

    let mut acc = vec![0.0_f32; dim];
    let mut any_nonzero = false;
    for &uid in members {
        let idx = uid as usize;
        if embeddings.is_zero_norm[idx] {
            continue;
        }
        any_nonzero = true;
        let w = dataset.total_counts[idx] as f32;
        let row = &embeddings.data[idx * dim..(idx + 1) * dim];
        for (a, &r) in acc.iter_mut().zip(row) {
            *a += w * r;
        }
    }
    if !any_nonzero {
        return (Centroid(acc), false);
    }
    let norm_sq: f32 = acc.iter().map(|&x| x * x).sum();
    if norm_sq > 1e-24 {
        let inv = norm_sq.sqrt().recip();
        for x in &mut acc {
            *x *= inv;
        }
        (Centroid(acc), true)
    } else {
        acc.fill(0.0);
        (Centroid(acc), false)
    }
}

struct RawCommunity {
    members: Vec<u32>,
    total_reads: u64,
    min_uid: u32,
    centroid: Centroid,
    has_centroid: bool,
}

/// Run CPM Leiden on the undirected weighted k-NN graph and filter by `min_cluster_size`.
pub fn cluster_graph(
    dataset: &UniqueDataset,
    embeddings: &EncodedEmbeddings,
    edges: &[WeightedEdge],
    resolution: f64,
    min_cluster_size: usize,
    seed: u64,
) -> Result<ClusterResult> {
    let n_unique = dataset.num_unique();
    if n_unique == 0 {
        return Ok(ClusterResult {
            clusters: Vec::new(),
            unique_to_cluster: Vec::new(),
            stats: ClusterStats::default(),
        });
    }

    // 1. Run CPM Leiden (short-circuiting trivial 0-edge / 1-node graphs cleanly).
    let (raw_groups, leiden_quality): (Vec<Vec<u32>>, f64) = if n_unique == 1 || edges.is_empty() {
        ((0..n_unique as u32).map(|i| vec![i]).collect(), 0.0)
    } else {
        let mut builder = GraphDataBuilder::new(n_unique);
        for e in edges {
            builder
                .add_edge(e.u as usize, e.v as usize, e.weight as f64)
                .with_context(|| format!("invalid graph edge ({}, {}, {})", e.u, e.v, e.weight))?;
        }
        let graph = builder
            .build()
            .context("failed to build Leiden CSR graph")?;
        let config = LeidenConfig::builder()
            .quality(QualityType::CPM)
            .resolution(resolution)
            .seed(seed)
            // Avoid leiden-rs 0.8.1 parallel_local_moving stale-snapshot CPM pile-in and per-color Vec<f64> alloc storm.
            .parallel_local_moving_threshold(usize::MAX)
            .build();
        let output = Leiden::new(config)
            .run(&graph)
            .context("CPM Leiden clustering failed")?;
        let groups = output
            .partition
            .communities()
            .into_iter()
            .map(|(_, nodes)| nodes.into_iter().map(|n| n as u32).collect())
            .collect();
        (groups, output.quality)
    };

    let raw_leiden_clusters = raw_groups.len();
    let min_reads = min_cluster_size as u64;

    // 2. Filter communities by min_cluster_size and compute read-weighted centroids.
    let mut major_groups: Vec<(Vec<u32>, u64)> = Vec::new();
    let mut dropped_clusters = 0usize;
    let mut dropped_reads = 0u64;
    for group in raw_groups {
        let total_reads: u64 = group
            .iter()
            .map(|&uid| dataset.total_counts[uid as usize] as u64)
            .sum();
        if total_reads >= min_reads {
            major_groups.push((group, total_reads));
        } else {
            dropped_clusters += 1;
            dropped_reads += total_reads;
        }
    }

    let mut kept: Vec<RawCommunity> = major_groups
        .into_par_iter()
        .map(|(mut members, total_reads)| {
            members.sort_unstable();
            let min_uid = members[0];
            let (centroid, has_centroid) = compute_weighted_centroid(&members, dataset, embeddings);
            RawCommunity {
                members,
                total_reads,
                min_uid,
                centroid,
                has_centroid,
            }
        })
        .collect();

    kept.sort_unstable_by_key(|c| (Reverse(c.total_reads), c.min_uid));

    let id_width = kept.len().max(1).to_string().len().max(5);
    let mut unique_to_cluster = vec![None; n_unique];
    let mut clusters = Vec::with_capacity(kept.len());
    let mut clustered_reads = 0u64;

    for (c_idx, c) in kept.into_iter().enumerate() {
        for &uid in &c.members {
            unique_to_cluster[uid as usize] = Some(c_idx);
        }
        clustered_reads += c.total_reads;
        clusters.push(Cluster {
            id: format!("cluster_{:0width$}", c_idx + 1, width = id_width),
            members: c.members,
            total_reads: c.total_reads,
            centroid: c.centroid,
            has_centroid: c.has_centroid,
        });
    }

    let (size_min, size_median, size_p90, size_max) = if clusters.is_empty() {
        (0, 0, 0, 0)
    } else {
        let n = clusters.len();
        let max_s = clusters[0].total_reads;
        let min_s = clusters[n - 1].total_reads;
        let med_s = clusters[n / 2].total_reads;
        let p90_idx = ((n as f64 * 0.10).floor() as usize).min(n - 1);
        let p90_s = clusters[p90_idx].total_reads;
        (min_s, med_s, p90_s, max_s)
    };

    let stats = ClusterStats {
        raw_leiden_clusters,
        retained_clusters: clusters.len(),
        dropped_clusters,
        dropped_reads,
        clustered_reads,
        leiden_quality,
        size_min,
        size_median,
        size_p90,
        size_max,
    };

    Ok(ClusterResult {
        clusters,
        unique_to_cluster,
        stats,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_inputs(vecs: &[[f32; 4]], counts: &[u32]) -> (UniqueDataset, EncodedEmbeddings) {
        let mut seq_arena = Vec::new();
        let mut seq_offsets = vec![0u64];
        let mut sample_counts = Vec::new();
        let mut total_reads = 0u64;
        for (i, &c) in counts.iter().enumerate() {
            let s = format!("ACGT{:04}", i);
            seq_arena.extend_from_slice(s.as_bytes());
            seq_offsets.push(seq_arena.len() as u64);
            sample_counts.push(vec![(0, c)]);
            total_reads += c as u64;
        }
        let ds = UniqueDataset {
            sample_names: vec!["s1".into()],
            sample_total_reads: vec![total_reads],
            seq_arena,
            seq_offsets,
            total_counts: counts.to_vec(),
            best_mean_q: vec![0; counts.len()],
            sample_counts,
            total_reads,
            min_len: 8,
            max_len: 8,
            read_assignments: None,
        };
        let mut data = Vec::with_capacity(vecs.len() * 4);
        let mut is_zero = Vec::with_capacity(vecs.len());
        for v in vecs {
            let norm: f32 = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
            if norm > 1e-12 {
                for &x in v {
                    data.push(x / norm);
                }
                is_zero.push(false);
            } else {
                data.extend_from_slice(&[0.0; 4]);
                is_zero.push(true);
            }
        }
        let emb = EncodedEmbeddings {
            data,
            dim: 4,
            is_zero_norm: is_zero,
            active_words: 10,
            total_words: 10,
            zero_norm_count: 0,
        };
        (ds, emb)
    }

    #[test]
    fn cpm_separates_taxa_and_keeps_high_count_singleton() {
        let vecs = [
            [1.0, 0.0, 0.0, 0.0],
            [0.99, 0.05, 0.0, 0.0],
            [0.99, -0.05, 0.0, 0.0],
            [0.995, 0.02, 0.01, 0.0],
            [0.995, -0.02, 0.01, 0.0],
            [0.99, 0.0, 0.02, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.05, 0.99, 0.0],
            [0.0, -0.05, 0.99, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 0.0],
        ];
        let counts = [5, 5, 5, 2, 2, 2, 4, 4, 4, 10, 1];
        let (ds, emb) = synthetic_inputs(&vecs, &counts);

        let edges = vec![
            WeightedEdge {
                u: 0,
                v: 1,
                weight: 0.99,
            },
            WeightedEdge {
                u: 1,
                v: 2,
                weight: 0.99,
            },
            WeightedEdge {
                u: 0,
                v: 2,
                weight: 0.99,
            },
            WeightedEdge {
                u: 3,
                v: 4,
                weight: 0.99,
            },
            WeightedEdge {
                u: 4,
                v: 5,
                weight: 0.99,
            },
            WeightedEdge {
                u: 3,
                v: 5,
                weight: 0.99,
            },
            WeightedEdge {
                u: 6,
                v: 7,
                weight: 0.99,
            },
            WeightedEdge {
                u: 7,
                v: 8,
                weight: 0.99,
            },
            WeightedEdge {
                u: 6,
                v: 8,
                weight: 0.99,
            },
        ];

        let res = cluster_graph(&ds, &emb, &edges, 0.1, 3, 42).unwrap();
        assert_eq!(res.stats.raw_leiden_clusters, 5);
        assert_eq!(res.stats.retained_clusters, 4);
        assert_eq!(res.stats.dropped_clusters, 1);
        assert_eq!(res.stats.dropped_reads, 1);

        assert_eq!(res.clusters[0].id, "cluster_00001");
        assert_eq!(res.clusters[0].total_reads, 15);
        assert_eq!(res.clusters[1].total_reads, 12);
        assert_eq!(res.clusters[2].total_reads, 10);
        assert_eq!(res.clusters[3].total_reads, 6);
        assert!(res.unique_to_cluster[9].is_some());
        assert!(res.unique_to_cluster[10].is_none());
    }

    #[test]
    fn cpm_quality_stays_nonnegative_above_parallel_threshold() {
        let mut vecs = Vec::with_capacity(150);
        let mut counts = Vec::with_capacity(150);
        let mut edges = Vec::new();
        for g in 0..3usize {
            let mut v = [0.0_f32; 4];
            v[g] = 1.0;
            let base = g * 50;
            for i in 0..50usize {
                vecs.push(v);
                counts.push(1);
                for j in (i + 1)..50usize {
                    edges.push(WeightedEdge {
                        u: (base + i) as u32,
                        v: (base + j) as u32,
                        weight: 0.9,
                    });
                }
            }
        }
        let (ds, emb) = synthetic_inputs(&vecs, &counts);
        let res = cluster_graph(&ds, &emb, &edges, 0.05, 1, 42).unwrap();
        assert_eq!(res.stats.retained_clusters, 3);
        assert!(
            res.stats.leiden_quality > 0.0,
            "CPM quality should be positive, got {}",
            res.stats.leiden_quality
        );
    }
}
