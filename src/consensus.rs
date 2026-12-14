use std::cmp::Reverse;
use std::collections::HashMap;

use anyhow::{Context, Result};
use rayon::prelude::*;
use spoars::align::{AlignmentEngine, AlignmentType, Scoring, SimdEngine};
use spoars::graph::Graph;

use crate::cli::RepMode;
use crate::cluster::Cluster;
use crate::encode::EncodedEmbeddings;
use crate::io::{ChimeraRecord, OutputCluster, UniqueDataset};

const ALIGN_PREFILTER_COSINE: f32 = 0.50;
const CHIMERA_KMER_K: usize = 10;
const CHIMERA_KMER_MASK: u32 = (1u32 << (2 * CHIMERA_KMER_K)) - 1;
const CHIMERA_ABUNDANCE_SKEW: u64 = 2;
const CHIMERA_TOP_PARENTS: usize = 4;
const CHIMERA_MIN_DIFFS: u32 = 3;
const CHIMERA_MIN_DIV: f32 = 0.015;
const UCHIME_XN: f32 = 8.0;
const UCHIME_DN: f32 = 1.4;

#[derive(Debug, Clone, Copy, Default)]
pub struct AlignMergeStats {
    pub before_clusters: usize,
    pub after_clusters: usize,
    pub aligned_pairs: usize,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ChimeraStats {
    pub removed_clusters: usize,
    pub removed_reads: u64,
    pub aligned_pairs: usize,
}

fn rank_cluster_members(
    cluster: &Cluster,
    dataset: &UniqueDataset,
    embeddings: &EncodedEmbeddings,
) -> Vec<(u32, f32)> {
    let mut ranked: Vec<(u32, f32)> = cluster
        .members
        .iter()
        .map(|&uid| {
            let idx = uid as usize;
            let sim = if cluster.has_centroid && !embeddings.is_zero_norm[idx] {
                cluster.centroid.dot_member(embeddings, idx)
            } else {
                0.0
            };
            (uid, sim)
        })
        .collect();

    ranked.sort_unstable_by(|&(u_a, s_a), &(u_b, s_b)| {
        s_b.total_cmp(&s_a)
            .then_with(|| {
                dataset.total_counts[u_b as usize].cmp(&dataset.total_counts[u_a as usize])
            })
            .then_with(|| dataset.best_mean_q[u_b as usize].cmp(&dataset.best_mean_q[u_a as usize]))
            .then_with(|| u_a.cmp(&u_b))
    });
    ranked
}

fn poa_consensus(
    engine: &mut SimdEngine,
    selected: &[(u32, f32)],
    dataset: &UniqueDataset,
) -> Result<String> {
    let mut graph = Graph::new();
    for &(uid, _) in selected {
        let seq = dataset.seq(uid as usize);
        let (alignment, _score) = engine.align(seq, &graph);
        // Cap per-unique weight to prevent edge-weight overflow while keeping abundance voting.
        let weight = dataset.total_counts[uid as usize].clamp(1, 1_000);
        graph
            .add_alignment_weight(&alignment, seq, weight)
            .context("spoars failed to add alignment to POA graph")?;
    }
    Ok(graph.generate_consensus())
}

/// Build representative sequences (SIMD POA consensus or medoid) and per-sample counts per cluster.
pub fn build_output_clusters(
    clusters: &[Cluster],
    dataset: &UniqueDataset,
    embeddings: &EncodedEmbeddings,
    rep_mode: RepMode,
    poa_reads: usize,
) -> Result<Vec<OutputCluster>> {
    let n_samples = dataset.sample_names.len();
    let scoring =
        Scoring::new(5, -4, -8, -6, -10, -4).context("invalid spoars scoring configuration")?;

    clusters
        .par_iter()
        .map_init(
            || SimdEngine::new(AlignmentType::Global, scoring),
            |engine, cluster| -> Result<OutputCluster> {
                let ranked = rank_cluster_members(cluster, dataset, embeddings);
                let top_uid = ranked[0].0 as usize;
                // When the top member already has >= poa_reads exact copies, it is already an
                // error-free phased template; running POA across other unique members would mix
                // distinct intragenomic operons into an unphased mosaic.
                let representative = if rep_mode == RepMode::Medoid
                    || ranked.len() == 1
                    || cluster.total_reads < 3
                    || dataset.total_counts[top_uid] as usize >= poa_reads
                {
                    String::from_utf8_lossy(dataset.seq(top_uid)).into_owned()
                } else {
                    let take_n = ranked.len().min(poa_reads);
                    poa_consensus(engine, &ranked[..take_n], dataset)?
                };

                let mut per_sample = vec![0u64; n_samples];
                for &uid in &cluster.members {
                    for &(s_idx, count) in &dataset.sample_counts[uid as usize] {
                        per_sample[s_idx as usize] += count as u64;
                    }
                }

                Ok(OutputCluster {
                    id: cluster.id.clone(),
                    total_reads: cluster.total_reads,
                    per_sample,
                    representative,
                })
            },
        )
        .collect()
}

/// Pairwise global alignment identity excluding leading/trailing overhangs (`vsearch --iddef 2` style).
pub fn pairwise_alignment_identity(
    engine: &mut SimdEngine,
    seq_a: &[u8],
    graph_a: &Graph,
    seq_b: &[u8],
) -> f32 {
    if seq_a.is_empty() || seq_b.is_empty() {
        return 0.0;
    }
    let (alignment, _score) = engine.align(seq_b, graph_a);
    let Some(first) = alignment.iter().position(|&(n, s)| n >= 0 && s >= 0) else {
        return 0.0;
    };
    let last = alignment
        .iter()
        .rposition(|&(n, s)| n >= 0 && s >= 0)
        .unwrap_or(first);

    let mut matches = 0usize;
    let mut cols = 0usize;
    let mut span_a = 0usize;
    let mut span_b = 0usize;
    for &(n, s) in &alignment[first..=last] {
        cols += 1;
        if n >= 0 && s >= 0 {
            span_a += 1;
            span_b += 1;
            if seq_a[n as usize] == seq_b[s as usize] {
                matches += 1;
            }
        } else if n >= 0 {
            span_a += 1;
        } else if s >= 0 {
            span_b += 1;
        }
    }
    // Require >= 80% coverage on both sequences so short shared segments cannot trigger a merge.
    if cols == 0 || span_a * 5 < seq_a.len() * 4 || span_b * 5 < seq_b.len() * 4 {
        return 0.0;
    }
    matches as f32 / cols as f32
}

/// Greedily merge smaller polished clusters into larger leaders whose pairwise alignment identity
/// meets `merge_identity`, prefiltered by k-mer centroid cosine, and remap `unique_to_cluster`.
pub fn merge_output_clusters_by_identity(
    mut outputs: Vec<OutputCluster>,
    clusters: &[Cluster],
    unique_to_cluster: &mut [Option<usize>],
    merge_identity: f32,
) -> Result<(Vec<OutputCluster>, AlignMergeStats)> {
    let before = outputs.len();
    if merge_identity <= 0.0 || before <= 1 {
        return Ok((
            outputs,
            AlignMergeStats {
                before_clusters: before,
                after_clusters: before,
                aligned_pairs: 0,
            },
        ));
    }

    let scoring = Scoring::spoa_default();
    let mut engine = SimdEngine::new(AlignmentType::Global, scoring);
    let reps_upper: Vec<Vec<u8>> = outputs
        .iter()
        .map(|o| o.representative.as_bytes().to_ascii_uppercase())
        .collect();

    let mut leaders: Vec<(usize, Graph)> = Vec::new();
    let mut old_to_leader: Vec<usize> = (0..before).collect();
    let mut aligned_pairs = 0usize;

    for i in 0..before {
        let mut best_leader: Option<(usize, f32)> = None;
        for &(l_idx, ref graph_l) in &leaders {
            if clusters[i].has_centroid
                && clusters[l_idx].has_centroid
                && clusters[i].centroid.dot(&clusters[l_idx].centroid) < ALIGN_PREFILTER_COSINE
            {
                continue;
            }
            aligned_pairs += 1;
            let id = pairwise_alignment_identity(
                &mut engine,
                &reps_upper[l_idx],
                graph_l,
                &reps_upper[i],
            );
            if id >= merge_identity && best_leader.is_none_or(|(_, best_id)| id > best_id) {
                best_leader = Some((l_idx, id));
            }
        }

        if let Some((l_idx, _)) = best_leader {
            old_to_leader[i] = l_idx;
        } else {
            let mut g = Graph::new();
            g.add_alignment_weight(&[], &reps_upper[i], 1)
                .context("spoars failed to build representative graph for alignment merge")?;
            leaders.push((i, g));
        }
    }

    for i in 0..before {
        let l = old_to_leader[i];
        if l != i {
            let add_reads = outputs[i].total_reads;
            let add_samples = std::mem::take(&mut outputs[i].per_sample);
            outputs[l].total_reads += add_reads;
            for (dst, src) in outputs[l].per_sample.iter_mut().zip(add_samples) {
                *dst += src;
            }
        }
    }

    let mut leader_slots: Vec<(usize, OutputCluster)> = leaders
        .into_iter()
        .map(|(l_idx, _)| {
            let oc = std::mem::replace(
                &mut outputs[l_idx],
                OutputCluster {
                    id: String::new(),
                    total_reads: 0,
                    per_sample: Vec::new(),
                    representative: String::new(),
                },
            );
            (l_idx, oc)
        })
        .collect();
    leader_slots.sort_unstable_by_key(|(old_idx, oc)| (Reverse(oc.total_reads), *old_idx));

    let after = leader_slots.len();
    let id_width = after.max(1).to_string().len().max(5);
    let mut old_leader_to_new = vec![0usize; before];
    let mut merged_outputs = Vec::with_capacity(after);
    for (new_idx, (old_l_idx, mut oc)) in leader_slots.into_iter().enumerate() {
        oc.id = format!("cluster_{:0width$}", new_idx + 1, width = id_width);
        old_leader_to_new[old_l_idx] = new_idx;
        merged_outputs.push(oc);
    }

    for slot in unique_to_cluster.iter_mut() {
        if let Some(old_c) = *slot {
            *slot = Some(old_leader_to_new[old_to_leader[old_c]]);
        }
    }

    Ok((
        merged_outputs,
        AlignMergeStats {
            before_clusters: before,
            after_clusters: after,
            aligned_pairs,
        },
    ))
}

#[inline]
fn for_each_kmer(seq: &[u8], mut f: impl FnMut(usize, u32)) {
    let mut code = 0u32;
    let mut valid = 0usize;
    for (pos, &b) in seq.iter().enumerate() {
        let bits = match b {
            b'A' => 0u32,
            b'C' => 1,
            b'G' => 2,
            b'T' => 3,
            _ => {
                valid = 0;
                code = 0;
                continue;
            }
        };
        code = ((code << 2) | bits) & CHIMERA_KMER_MASK;
        valid += 1;
        if valid >= CHIMERA_KMER_K {
            f(pos + 1 - CHIMERA_KMER_K, code);
        }
    }
}

struct ChimeraLeader {
    orig_idx: usize,
    seq: Vec<u8>,
    graph: Graph,
}

struct ParentAlignment {
    q_start: usize,
    q_end: usize,
    matched: Vec<bool>,
    del_after: Vec<u16>,
}

fn parents_cooccur_with_skew(a: &OutputCluster, b: &OutputCluster, q: &OutputCluster) -> bool {
    let min_total = q.total_reads.saturating_mul(CHIMERA_ABUNDANCE_SKEW);
    if a.total_reads < min_total || b.total_reads < min_total {
        return false;
    }
    if q.per_sample.len() <= 1 {
        return true;
    }
    let mut supported_reads = 0u64;
    for ((&qa, &qb), &qq) in a.per_sample.iter().zip(&b.per_sample).zip(&q.per_sample) {
        let req = qq.saturating_mul(CHIMERA_ABUNDANCE_SKEW);
        if qq > 0 && qa >= req && qb >= req {
            supported_reads += qq;
        }
    }
    supported_reads.saturating_mul(2) > q.total_reads
}

fn push_top_leaders(
    dst: &mut Vec<usize>,
    counts: &[[u16; 4]],
    eligible: &[bool],
    score_fn: impl Fn(&[u16; 4]) -> u32,
) {
    let mut scored: Vec<(u32, usize)> = counts
        .iter()
        .enumerate()
        .filter_map(|(idx, c)| {
            if !eligible[idx] {
                return None;
            }
            let s = score_fn(c);
            (s > 0).then_some((s, idx))
        })
        .collect();
    scored.sort_unstable_by_key(|&(s, idx)| (Reverse(s), idx));
    for &(_, idx) in scored.iter().take(CHIMERA_TOP_PARENTS) {
        if !dst.contains(&idx) {
            dst.push(idx);
        }
    }
}

fn select_parent_candidates(
    seq_q: &[u8],
    q_reads: u64,
    leaders: &[ChimeraLeader],
    outputs: &[OutputCluster],
    kmer_index: &HashMap<u32, Vec<usize>>,
) -> (Vec<usize>, Vec<usize>) {
    let len = seq_q.len();
    if leaders.len() < 2 || len < CHIMERA_KMER_K * 4 {
        return (Vec::new(), Vec::new());
    }
    let min_parent_reads = q_reads.saturating_mul(CHIMERA_ABUNDANCE_SKEW);
    let eligible: Vec<bool> = leaders
        .iter()
        .map(|l| outputs[l.orig_idx].total_reads >= min_parent_reads)
        .collect();
    if eligible.iter().filter(|&&e| e).count() < 2 {
        return (Vec::new(), Vec::new());
    }

    let mut counts = vec![[0u16; 4]; leaders.len()];
    for_each_kmer(seq_q, |start, code| {
        if let Some(hits) = kmer_index.get(&code) {
            let q_idx = ((start * 4) / len).min(3);
            for &l_pos in hits {
                if eligible[l_pos] {
                    counts[l_pos][q_idx] = counts[l_pos][q_idx].saturating_add(1);
                }
            }
        }
    });

    let mut left_cands = Vec::with_capacity(CHIMERA_TOP_PARENTS * 2);
    let mut right_cands = Vec::with_capacity(CHIMERA_TOP_PARENTS * 2);
    push_top_leaders(&mut left_cands, &counts, &eligible, |c| c[0] as u32);
    push_top_leaders(&mut left_cands, &counts, &eligible, |c| {
        c[0] as u32 + c[1] as u32
    });
    push_top_leaders(&mut right_cands, &counts, &eligible, |c| c[3] as u32);
    push_top_leaders(&mut right_cands, &counts, &eligible, |c| {
        c[2] as u32 + c[3] as u32
    });
    (left_cands, right_cands)
}

fn align_to_parent(
    engine: &mut SimdEngine,
    seq_p: &[u8],
    graph_p: &Graph,
    seq_q: &[u8],
) -> Option<ParentAlignment> {
    if seq_p.is_empty() || seq_q.is_empty() {
        return None;
    }
    let (alignment, _score) = engine.align(seq_q, graph_p);
    let first = alignment.iter().position(|&(n, s)| n >= 0 && s >= 0)?;
    let last = alignment
        .iter()
        .rposition(|&(n, s)| n >= 0 && s >= 0)
        .unwrap_or(first);

    let q_start = alignment[first].1 as usize;
    let q_end = alignment[last].1 as usize;
    let span_q = q_end.saturating_sub(q_start) + 1;
    if span_q * 5 < seq_q.len() * 4 {
        return None;
    }

    let mut matched = vec![false; seq_q.len()];
    let mut del_after = vec![0u16; seq_q.len()];
    let mut last_s = q_start;
    for &(n, s) in &alignment[first..=last] {
        if n >= 0 && s >= 0 {
            let si = s as usize;
            matched[si] = seq_p[n as usize] == seq_q[si];
            last_s = si;
        } else if s >= 0 {
            last_s = s as usize;
        } else if n >= 0 {
            del_after[last_s] = del_after[last_s].saturating_add(1);
        }
    }

    Some(ParentAlignment {
        q_start,
        q_end,
        matched,
        del_after,
    })
}

#[inline]
fn position_votes(a: &ParentAlignment, b: &ParentAlignment, i: usize) -> (u32, u32, u32, u32) {
    let (mut a_only, mut b_only, mut abstain) = match (a.matched[i], b.matched[i]) {
        (true, false) => (1u32, 0u32, 0u32),
        (false, true) => (0, 1, 0),
        (false, false) => (0, 0, 1),
        (true, true) => (0, 0, 0),
    };
    let da = a.del_after[i] as u32;
    let db = b.del_after[i] as u32;
    let shared = da.min(db);
    abstain += shared;
    a_only += db - shared;
    b_only += da - shared;
    (a_only, b_only, abstain, 1 + da.max(db))
}

/// Evaluate UCHIME bimera score over all split points `bp` (`start..=bp` from `a`, `bp+1..=end` from `b`).
fn uchime_bimera_hit(
    a: &ParentAlignment,
    b: &ParentAlignment,
    q_len: usize,
    min_score: f32,
) -> Option<(f32, usize)> {
    let start = a.q_start.max(b.q_start);
    let end = a.q_end.min(b.q_end);
    if end <= start || (end - start + 1) * 5 < q_len * 4 {
        return None;
    }

    let (mut tot_a, mut tot_b, mut tot_abstain, mut cols) = (0u32, 0u32, 0u32, 0u32);
    for i in start..=end {
        let (ao, bo, ab, c) = position_votes(a, b, i);
        tot_a += ao;
        tot_b += bo;
        tot_abstain += ab;
        cols += c;
    }
    if tot_a < CHIMERA_MIN_DIFFS || tot_b < CHIMERA_MIN_DIFFS {
        return None;
    }
    let best_single_diffs = tot_abstain + tot_a.min(tot_b);

    let (mut left_a, mut left_b, mut left_abstain) = (0u32, 0u32, 0u32);
    let mut best: Option<(f32, usize)> = None;
    for bp in start..end {
        let (ao, bo, ab, _) = position_votes(a, b, bp);
        left_a += ao;
        left_b += bo;
        left_abstain += ab;

        let y_l = left_a;
        let y_r = tot_b - left_b;
        if y_l < CHIMERA_MIN_DIFFS || y_r < CHIMERA_MIN_DIFFS {
            continue;
        }
        let n_l = left_b;
        let a_l = left_abstain;
        let n_r = tot_a - left_a;
        let a_r = tot_abstain - left_abstain;

        let h_l = y_l as f32 / (UCHIME_XN * (n_l as f32 + UCHIME_DN) + a_l as f32);
        let h_r = y_r as f32 / (UCHIME_XN * (n_r as f32 + UCHIME_DN) + a_r as f32);
        let h = h_l * h_r;
        if h < min_score {
            continue;
        }
        let model_diffs = n_l + n_r + tot_abstain;
        let div_gain = best_single_diffs.saturating_sub(model_diffs) as f32 / cols.max(1) as f32;
        if div_gain >= CHIMERA_MIN_DIV && best.is_none_or(|(best_h, _)| h > best_h) {
            best = Some((h, bp + 1));
        }
    }
    best
}

/// Filter post-POA two-parent PCR chimeras using an incremental 10-mer parent index and UCHIME scoring,
/// renumbering surviving clusters and remapping `unique_to_cluster` (chimeric clusters become `None`).
pub fn remove_chimeric_clusters(
    mut outputs: Vec<OutputCluster>,
    unique_to_cluster: &mut [Option<usize>],
    min_score: f32,
) -> Result<(Vec<OutputCluster>, Vec<ChimeraRecord>, ChimeraStats)> {
    let before = outputs.len();
    if min_score <= 0.0 || before <= 2 {
        return Ok((outputs, Vec::new(), ChimeraStats::default()));
    }

    let mut engine = SimdEngine::new(AlignmentType::Global, Scoring::spoa_default());
    let mut leaders: Vec<ChimeraLeader> = Vec::with_capacity(before);
    let mut kmer_index: HashMap<u32, Vec<usize>> = HashMap::new();
    let mut raw_chimeras: Vec<(usize, usize, usize, usize, f32)> = Vec::new();
    let mut aligned_pairs = 0usize;
    let mut removed_reads = 0u64;

    for i in 0..before {
        let seq_q = outputs[i].representative.as_bytes().to_ascii_uppercase();
        let (left_cands, right_cands) = select_parent_candidates(
            &seq_q,
            outputs[i].total_reads,
            &leaders,
            &outputs,
            &kmer_index,
        );

        let mut best_hit: Option<(f32, usize, usize, usize)> = None;
        if !left_cands.is_empty() && !right_cands.is_empty() {
            let mut align_cache: HashMap<usize, Option<ParentAlignment>> = HashMap::new();
            for &l_a in &left_cands {
                for &l_b in &right_cands {
                    if l_a == l_b {
                        continue;
                    }
                    let orig_a = leaders[l_a].orig_idx;
                    let orig_b = leaders[l_b].orig_idx;
                    if !parents_cooccur_with_skew(&outputs[orig_a], &outputs[orig_b], &outputs[i]) {
                        continue;
                    }
                    align_cache.entry(l_a).or_insert_with(|| {
                        aligned_pairs += 1;
                        align_to_parent(&mut engine, &leaders[l_a].seq, &leaders[l_a].graph, &seq_q)
                    });
                    align_cache.entry(l_b).or_insert_with(|| {
                        aligned_pairs += 1;
                        align_to_parent(&mut engine, &leaders[l_b].seq, &leaders[l_b].graph, &seq_q)
                    });
                    if let (Some(Some(aln_a)), Some(Some(aln_b))) =
                        (align_cache.get(&l_a), align_cache.get(&l_b))
                        && let Some((score, bp)) =
                            uchime_bimera_hit(aln_a, aln_b, seq_q.len(), min_score)
                        && best_hit.is_none_or(|(best_s, _, _, _)| score > best_s)
                    {
                        best_hit = Some((score, orig_a, orig_b, bp));
                    }
                }
            }
        }

        if let Some((score, orig_a, orig_b, bp)) = best_hit {
            removed_reads += outputs[i].total_reads;
            raw_chimeras.push((i, orig_a, orig_b, bp, score));
        } else {
            let mut graph = Graph::new();
            graph
                .add_alignment_weight(&[], &seq_q, 1)
                .context("spoars failed to build leader graph for chimera filtering")?;
            let l_pos = leaders.len();
            let mut uniq_kmers = Vec::with_capacity(seq_q.len());
            for_each_kmer(&seq_q, |_, code| uniq_kmers.push(code));
            uniq_kmers.sort_unstable();
            uniq_kmers.dedup();
            for code in uniq_kmers {
                kmer_index.entry(code).or_default().push(l_pos);
            }
            leaders.push(ChimeraLeader {
                orig_idx: i,
                seq: seq_q,
                graph,
            });
        }
    }

    if raw_chimeras.is_empty() {
        return Ok((
            outputs,
            Vec::new(),
            ChimeraStats {
                removed_clusters: 0,
                removed_reads: 0,
                aligned_pairs,
            },
        ));
    }

    let id_width = leaders.len().max(1).to_string().len().max(5);
    let mut old_to_new: Vec<Option<usize>> = vec![None; before];
    let mut kept_outputs = Vec::with_capacity(leaders.len());
    for (new_idx, leader) in leaders.into_iter().enumerate() {
        let mut oc = std::mem::replace(
            &mut outputs[leader.orig_idx],
            OutputCluster {
                id: String::new(),
                total_reads: 0,
                per_sample: Vec::new(),
                representative: String::new(),
            },
        );
        oc.id = format!("cluster_{:0width$}", new_idx + 1, width = id_width);
        old_to_new[leader.orig_idx] = Some(new_idx);
        kept_outputs.push(oc);
    }

    let chim_width = raw_chimeras.len().max(1).to_string().len().max(5);
    let mut chimeras = Vec::with_capacity(raw_chimeras.len());
    for (c_idx, (orig_q, orig_a, orig_b, bp, score)) in raw_chimeras.into_iter().enumerate() {
        let oc = std::mem::take(&mut outputs[orig_q].representative);
        let parent_a = kept_outputs[old_to_new[orig_a].expect("accepted leader must survive")]
            .id
            .clone();
        let parent_b = kept_outputs[old_to_new[orig_b].expect("accepted leader must survive")]
            .id
            .clone();
        chimeras.push(ChimeraRecord {
            id: format!("chimera_{:0width$}", c_idx + 1, width = chim_width),
            total_reads: outputs[orig_q].total_reads,
            parent_a,
            parent_b,
            breakpoint: bp,
            score,
            representative: oc,
        });
    }

    for slot in unique_to_cluster.iter_mut() {
        if let Some(old_c) = *slot {
            *slot = old_to_new[old_c];
        }
    }

    let removed_clusters = before - kept_outputs.len();
    Ok((
        kept_outputs,
        chimeras,
        ChimeraStats {
            removed_clusters,
            removed_reads,
            aligned_pairs,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::Centroid;

    fn splitmix64(mut x: u64) -> u64 {
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    fn simulate_ont_read(template: &[u8], sub_rate: f64, indel_rate: f64, seed: u64) -> Vec<u8> {
        const BASES: [u8; 4] = *b"ACGT";
        let mut out = Vec::with_capacity(template.len() + 16);
        for (i, &b) in template.iter().enumerate() {
            let h = splitmix64(seed ^ ((i as u64) << 8));
            let u = (h as f64) / (u64::MAX as f64);
            if u < indel_rate * 0.5 {
                continue; // deletion
            } else if u < indel_rate {
                out.push(b);
                out.push(BASES[((h >> 12) & 3) as usize]); // insertion
            } else if u < indel_rate + sub_rate {
                let alt = BASES[((h >> 16) & 3) as usize];
                out.push(if alt == b {
                    BASES[(((h >> 16) + 1) & 3) as usize]
                } else {
                    alt
                });
            } else {
                out.push(b);
            }
        }
        out
    }

    #[test]
    fn poa_recovers_near_exact_16s_consensus_from_noisy_ont_reads() {
        const BASES: [u8; 4] = *b"ACGT";
        let template: Vec<u8> = (0..1450)
            .map(|i| BASES[(splitmix64(999 ^ (i as u64)) & 3) as usize])
            .collect();

        let n_reads = 30usize;
        let mut seq_arena = Vec::new();
        let mut seq_offsets = vec![0u64];
        let mut total_counts = Vec::new();
        let mut sample_counts = Vec::new();
        for i in 0..n_reads {
            let read = simulate_ont_read(&template, 0.02, 0.005, 5000 + i as u64);
            seq_arena.extend_from_slice(&read);
            seq_offsets.push(seq_arena.len() as u64);
            total_counts.push(1);
            sample_counts.push(vec![(0, 1)]);
        }

        let ds = UniqueDataset {
            sample_names: vec!["s1".into()],
            sample_total_reads: vec![n_reads as u64],
            seq_arena,
            seq_offsets,
            total_counts,
            best_mean_q: vec![2000; n_reads],
            sample_counts,
            total_reads: n_reads as u64,
            min_len: 1400,
            max_len: 1500,
            read_assignments: None,
        };
        let emb = EncodedEmbeddings {
            data: vec![1.0; n_reads * 4],
            dim: 4,
            is_zero_norm: vec![false; n_reads],
            active_words: 10,
            total_words: 10,
            zero_norm_count: 0,
        };
        let cluster = Cluster {
            id: "cluster_00001".into(),
            members: (0..n_reads as u32).collect(),
            total_reads: n_reads as u64,
            centroid: Centroid(vec![0.5; 4]),
            has_centroid: true,
        };

        let out = build_output_clusters(&[cluster], &ds, &emb, RepMode::Poa, 30).unwrap();
        assert_eq!(out.len(), 1);
        let cons = out[0].representative.as_bytes();
        // Verify consensus matches true template with >= 99.8% exact positional accuracy.
        let min_l = cons.len().min(template.len());
        let matches = cons
            .iter()
            .zip(template.iter())
            .filter(|&(a, b)| a == b)
            .count();
        let id_frac = matches as f64 / cons.len().max(template.len()) as f64;
        assert!(
            id_frac >= 0.998 && min_l >= 1445,
            "POA consensus identity too low: {id_frac:.4} (len {} vs {})",
            cons.len(),
            template.len()
        );
    }

    #[test]
    fn medoid_picks_highest_centroid_similarity_member() {
        let mut seq_arena = Vec::new();
        let mut seq_offsets = vec![0u64];
        for s in [b"AAAAAAAA", b"CCCCCCCC"] {
            seq_arena.extend_from_slice(s);
            seq_offsets.push(seq_arena.len() as u64);
        }
        let ds = UniqueDataset {
            sample_names: vec!["s1".into()],
            sample_total_reads: vec![6],
            seq_arena,
            seq_offsets,
            total_counts: vec![3, 3],
            best_mean_q: vec![2000, 2000],
            sample_counts: vec![vec![(0, 3)], vec![(0, 3)]],
            total_reads: 6,
            min_len: 8,
            max_len: 8,
            read_assignments: None,
        };
        let emb = EncodedEmbeddings {
            data: vec![0.6, 0.8, 1.0, 0.0],
            dim: 2,
            is_zero_norm: vec![false, false],
            active_words: 2,
            total_words: 2,
            zero_norm_count: 0,
        };
        let cluster = Cluster {
            id: "cluster_00001".into(),
            members: vec![0, 1],
            total_reads: 6,
            centroid: Centroid(vec![1.0, 0.0]),
            has_centroid: true,
        };
        let out = build_output_clusters(&[cluster], &ds, &emb, RepMode::Medoid, 30).unwrap();
        assert_eq!(out[0].representative, "CCCCCCCC");
    }

    #[test]
    fn high_multiplicity_seed_preserves_operon_phasing_without_poa_mosaic() {
        // 4 phased operons with two unlinked 2-vs-2 / 3-vs-1 sites: POA across all 4 creates a
        // non-existent mosaic ("AC"), whereas >= poa_reads exact copies keeps phased operon 0 ("AT").
        let operons: [&[u8]; 4] = [b"GGGGATGGGG", b"GGGGAGGGGG", b"GGGGCTGGGG", b"GGGGCTGGGG"];
        let mut seq_arena = Vec::new();
        let mut seq_offsets = vec![0u64];
        for s in operons {
            seq_arena.extend_from_slice(s);
            seq_offsets.push(seq_arena.len() as u64);
        }
        let ds = UniqueDataset {
            sample_names: vec!["s1".into()],
            sample_total_reads: vec![400],
            seq_arena,
            seq_offsets,
            total_counts: vec![100, 100, 100, 100],
            best_mean_q: vec![4000; 4],
            sample_counts: vec![vec![(0, 100)]; 4],
            total_reads: 400,
            min_len: 10,
            max_len: 10,
            read_assignments: None,
        };
        let emb = EncodedEmbeddings {
            data: vec![1.0, 0.0, 0.99, 0.14, 0.98, 0.20, 0.98, -0.20],
            dim: 2,
            is_zero_norm: vec![false; 4],
            active_words: 4,
            total_words: 4,
            zero_norm_count: 0,
        };
        let cluster = Cluster {
            id: "cluster_00001".into(),
            members: vec![0, 1, 2, 3],
            total_reads: 400,
            centroid: Centroid(vec![1.0, 0.0]),
            has_centroid: true,
        };
        let out = build_output_clusters(&[cluster], &ds, &emb, RepMode::Poa, 30).unwrap();
        assert_eq!(out[0].representative, "GGGGATGGGG");
    }

    #[test]
    fn alignment_merge_unites_operons_with_overhang_but_separates_sister_and_chimera() {
        const BASES: [u8; 4] = *b"ACGT";
        let sp_a: Vec<u8> = (0..400)
            .map(|i| BASES[(splitmix64(111 ^ (i as u64)) & 3) as usize])
            .collect();
        // Operon 2 of species A: 2 SNPs (~99.5% identical) + 6 bp 5' overhang.
        let mut sp_a_op2 = b"CAGGAT".to_vec();
        sp_a_op2.extend_from_slice(&sp_a);
        for pos in [106usize, 256] {
            sp_a_op2[pos] = if sp_a_op2[pos] == b'A' { b'G' } else { b'A' };
        }
        // Sister species (~97.0% identical: 12 SNPs across 400 bp).
        let mut sp_sister = sp_a.clone();
        for k in 0..12 {
            let pos = 15 + k * 31;
            sp_sister[pos] = if sp_sister[pos] == b'C' { b'T' } else { b'C' };
        }
        // 85/15 V9-style chimera: 340 bp of sp_a + 60 bp unrelated tail (~11% total divergence on tail).
        let mut chimera = sp_a[..340].to_vec();
        for i in 340..400 {
            chimera.push(BASES[(splitmix64(9999 ^ (i as u64)) & 3) as usize]);
        }

        let make_cl = |id: &str, reads: u64, c: [f32; 2]| Cluster {
            id: id.into(),
            members: vec![],
            total_reads: reads,
            centroid: Centroid(c.to_vec()),
            has_centroid: true,
        };
        let make_out = |id: &str, reads: u64, per_s: [u64; 2], seq: &[u8]| OutputCluster {
            id: id.into(),
            total_reads: reads,
            per_sample: per_s.to_vec(),
            representative: String::from_utf8(seq.to_vec()).unwrap(),
        };

        // Order descending by reads; sp_a_op2 (50) should merge into sp_a (100), jumping to 150.
        let clusters = vec![
            make_cl("cluster_00001", 100, [1.0, 0.0]),
            make_cl("cluster_00002", 80, [0.9, 0.436]),
            make_cl("cluster_00003", 50, [0.99, 0.141]),
            make_cl("cluster_00004", 20, [0.85, 0.527]),
        ];
        let outputs = vec![
            make_out("cluster_00001", 100, [60, 40], &sp_a),
            make_out("cluster_00002", 80, [30, 50], &sp_sister),
            make_out("cluster_00003", 50, [25, 25], &sp_a_op2),
            make_out("cluster_00004", 20, [10, 10], &chimera),
        ];
        let mut unique_to_cluster = vec![Some(0), Some(1), Some(2), Some(3), None];

        let (merged, stats) =
            merge_output_clusters_by_identity(outputs, &clusters, &mut unique_to_cluster, 0.985)
                .unwrap();

        assert_eq!(stats.before_clusters, 4);
        assert_eq!(stats.after_clusters, 3);
        assert_eq!(merged.len(), 3);
        assert_eq!(merged[0].id, "cluster_00001");
        assert_eq!(merged[0].total_reads, 150);
        assert_eq!(merged[0].per_sample, vec![85, 65]);
        assert_eq!(merged[0].representative.as_bytes(), sp_a.as_slice());
        assert_eq!(merged[1].id, "cluster_00002");
        assert_eq!(merged[1].total_reads, 80);
        assert_eq!(merged[2].id, "cluster_00003");
        assert_eq!(merged[2].total_reads, 20);
        // Operon 2 (old cluster 2) remapped to merged cluster 0; chimera (old 3) remapped to 2.
        assert_eq!(
            unique_to_cluster,
            vec![Some(0), Some(1), Some(0), Some(2), None]
        );
    }

    #[test]
    fn chimera_filter_removes_50_50_and_85_15_bimeras_but_keeps_sister_and_operon() {
        const BASES: [u8; 4] = *b"ACGT";
        let make_seq = |seed: u64| -> Vec<u8> {
            (0..600)
                .map(|i| BASES[(splitmix64(seed ^ (i as u64)) & 3) as usize])
                .collect()
        };
        let parent_a = make_seq(1001);
        let parent_b = make_seq(2002);
        let rare_unrelated = make_seq(3003);

        // 50/50 chimera (300 bp A + 300 bp B)
        let mut chim_50_50 = parent_a[..300].to_vec();
        chim_50_50.extend_from_slice(&parent_b[300..]);

        // 85/15 V9-style chimera (510 bp A + 90 bp B)
        let mut chim_85_15 = parent_a[..510].to_vec();
        chim_85_15.extend_from_slice(&parent_b[510..]);

        // 97% sister species (18 scattered SNPs from A, Salmonella-like)
        let mut sister = parent_a.clone();
        for k in 0..18 {
            let pos = 10 + k * 32;
            sister[pos] = if sister[pos] == b'A' { b'G' } else { b'A' };
        }

        // 99% intragenomic operon (6 scattered SNPs from A)
        let mut operon = parent_a.clone();
        for k in 0..6 {
            let pos = 40 + k * 90;
            operon[pos] = if operon[pos] == b'C' { b'T' } else { b'C' };
        }

        let make_out = |id: &str, reads: u64, seq: &[u8]| OutputCluster {
            id: id.into(),
            total_reads: reads,
            per_sample: vec![reads],
            representative: String::from_utf8(seq.to_vec()).unwrap(),
        };

        let outputs = vec![
            make_out("cluster_00001", 200, &parent_a),
            make_out("cluster_00002", 180, &parent_b),
            make_out("cluster_00003", 40, &operon),
            make_out("cluster_00004", 30, &chim_50_50),
            make_out("cluster_00005", 20, &sister),
            make_out("cluster_00006", 15, &chim_85_15),
            make_out("cluster_00007", 10, &rare_unrelated),
        ];
        let mut u2c = vec![
            Some(0),
            Some(1),
            Some(2),
            Some(3),
            Some(4),
            Some(5),
            Some(6),
            None,
        ];

        let (kept, chimeras, stats) = remove_chimeric_clusters(outputs, &mut u2c, 0.28).unwrap();

        assert_eq!(stats.removed_clusters, 2);
        assert_eq!(stats.removed_reads, 45);
        assert_eq!(kept.len(), 5);
        assert_eq!(kept[0].representative.as_bytes(), parent_a.as_slice());
        assert_eq!(kept[1].representative.as_bytes(), parent_b.as_slice());
        assert_eq!(kept[2].representative.as_bytes(), operon.as_slice());
        assert_eq!(kept[3].representative.as_bytes(), sister.as_slice());
        assert_eq!(kept[4].representative.as_bytes(), rare_unrelated.as_slice());
        assert_eq!(kept[4].id, "cluster_00005");

        assert_eq!(chimeras.len(), 2);
        assert_eq!(chimeras[0].id, "chimera_00001");
        assert_eq!(chimeras[0].total_reads, 30);
        assert_eq!(chimeras[0].parent_a, "cluster_00001");
        assert_eq!(chimeras[0].parent_b, "cluster_00002");
        assert!(
            (295..=305).contains(&chimeras[0].breakpoint),
            "bp={}",
            chimeras[0].breakpoint
        );
        assert_eq!(chimeras[1].id, "chimera_00002");
        assert_eq!(chimeras[1].total_reads, 15);
        assert_eq!(chimeras[1].parent_a, "cluster_00001");
        assert_eq!(chimeras[1].parent_b, "cluster_00002");
        assert!(
            (505..=515).contains(&chimeras[1].breakpoint),
            "bp={}",
            chimeras[1].breakpoint
        );

        // Chimeras (old 3, 5) mapped to None; sister (old 4) -> 3; rare (old 6) -> 4.
        assert_eq!(
            u2c,
            vec![
                Some(0),
                Some(1),
                Some(2),
                None,
                Some(3),
                None,
                Some(4),
                None
            ]
        );
    }

    #[test]
    fn chimera_filter_respects_multisample_cooccurrence_and_disable_flag() {
        const BASES: [u8; 4] = *b"ACGT";
        let parent_a: Vec<u8> = (0..500)
            .map(|i| BASES[(splitmix64(444 ^ (i as u64)) & 3) as usize])
            .collect();
        let parent_b: Vec<u8> = (0..500)
            .map(|i| BASES[(splitmix64(555 ^ (i as u64)) & 3) as usize])
            .collect();
        let mut hybrid = parent_a[..250].to_vec();
        hybrid.extend_from_slice(&parent_b[250..]);

        // Parents never co-occur with the query in sample 2 -> must NOT be flagged.
        let disjoint = vec![
            OutputCluster {
                id: "cluster_00001".into(),
                total_reads: 200,
                per_sample: vec![200, 0, 0],
                representative: String::from_utf8(parent_a.clone()).unwrap(),
            },
            OutputCluster {
                id: "cluster_00002".into(),
                total_reads: 200,
                per_sample: vec![0, 200, 0],
                representative: String::from_utf8(parent_b.clone()).unwrap(),
            },
            OutputCluster {
                id: "cluster_00003".into(),
                total_reads: 20,
                per_sample: vec![0, 0, 20],
                representative: String::from_utf8(hybrid.clone()).unwrap(),
            },
        ];
        let mut u2c = vec![Some(0), Some(1), Some(2)];
        let (kept, chimeras, stats) = remove_chimeric_clusters(disjoint, &mut u2c, 0.28).unwrap();
        assert_eq!(kept.len(), 3);
        assert!(chimeras.is_empty());
        assert_eq!(stats.removed_clusters, 0);

        // Same sequences co-occurring in sample 0, but disabled with min_score = 0.0 -> kept.
        let cooccurring = vec![
            OutputCluster {
                id: "cluster_00001".into(),
                total_reads: 200,
                per_sample: vec![200],
                representative: String::from_utf8(parent_a).unwrap(),
            },
            OutputCluster {
                id: "cluster_00002".into(),
                total_reads: 200,
                per_sample: vec![200],
                representative: String::from_utf8(parent_b).unwrap(),
            },
            OutputCluster {
                id: "cluster_00003".into(),
                total_reads: 20,
                per_sample: vec![20],
                representative: String::from_utf8(hybrid).unwrap(),
            },
        ];
        let mut u2c2 = vec![Some(0), Some(1), Some(2)];
        let (kept2, chimeras2, _) = remove_chimeric_clusters(cooccurring, &mut u2c2, 0.0).unwrap();
        assert_eq!(kept2.len(), 3);
        assert!(chimeras2.is_empty());
    }
}
