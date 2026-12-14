use anyhow::{Result, ensure};
use rayon::prelude::*;

use crate::cli::IdfMode;
use crate::io::UniqueDataset;

const RBF_LUT_SLOTS: usize = 2048;
const RBF_PRUNE_TOL: f64 = 1e-3;

/// Exact dense RBF is supported up to this dimension (`8,192 * 4B = 32 KB/read`); larger vocabularies use CountSketch.
pub const EXACT_DENSE_DIM_LIMIT: usize = 8_192;

const BASE_CODE: [u8; 256] = {
    let mut table = [0xFFu8; 256];
    table[b'A' as usize] = 0;
    table[b'a' as usize] = 0;
    table[b'C' as usize] = 1;
    table[b'c' as usize] = 1;
    table[b'G' as usize] = 2;
    table[b'g' as usize] = 2;
    table[b'T' as usize] = 3;
    table[b't' as usize] = 3;
    table
};

/// Complementary spaced seeds with strictly disjoint interior wildcard slots (matching `transplicon`).
fn spaced_masks_for_weight(weight: usize) -> Result<&'static [&'static str]> {
    match weight {
        5 => Ok(&["1101011", "1011101"]),
        6 => Ok(&["110100111", "101011011"]),
        7 => Ok(&["1110100111", "1101011011"]),
        8 => Ok(&["111010010111", "110101101011"]),
        _ => anyhow::bail!("kmer_weight must be in 5..=8, got {weight}"),
    }
}

#[derive(Debug, Clone)]
pub struct MaskDef {
    pub span: usize,
    pub offsets: Vec<usize>,
    pub vocab_offset: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncodingMode {
    ExactDense,
    CountSketch { dim_per_bin: usize },
}

#[derive(Debug, Clone)]
pub struct KmerSpec {
    pub n_bins: usize,
    pub sigma_scale: f32,
    pub masks: Vec<MaskDef>,
    pub n_words: usize,
    pub mode: EncodingMode,
}

impl KmerSpec {
    pub fn exact_dim(weight: usize, n_bins: usize) -> Result<usize> {
        ensure!((5..=8).contains(&weight), "weight must be in 5..=8");
        ensure!(n_bins >= 1, "n_bins must be >= 1");
        let n_masks = spaced_masks_for_weight(weight)?.len();
        Ok(n_masks * (1usize << (2 * weight)) * n_bins)
    }

    pub fn new(weight: usize, n_bins: usize, sigma_scale: f32, vector_dim: usize) -> Result<Self> {
        ensure!((5..=8).contains(&weight), "weight must be in 5..=8");
        ensure!(n_bins >= 1, "n_bins must be >= 1");
        ensure!(
            sigma_scale.is_finite() && sigma_scale > 0.0,
            "sigma_scale must be finite and > 0"
        );

        let vocab_per_mask = 1usize << (2 * weight);
        let masks: Vec<MaskDef> = spaced_masks_for_weight(weight)?
            .iter()
            .enumerate()
            .map(|(m_idx, pattern)| {
                let offsets: Vec<usize> = pattern
                    .bytes()
                    .enumerate()
                    .filter_map(|(i, b)| (b == b'1').then_some(i))
                    .collect();
                debug_assert_eq!(offsets.len(), weight);
                MaskDef {
                    span: pattern.len(),
                    offsets,
                    vocab_offset: m_idx * vocab_per_mask,
                }
            })
            .collect();
        let n_words = masks.len() * vocab_per_mask;
        let exact_dim = n_words * n_bins;

        let mode = if vector_dim == 0 {
            ensure!(
                exact_dim <= EXACT_DENSE_DIM_LIMIT,
                "exact RBF dimension {exact_dim} exceeds dense limit {EXACT_DENSE_DIM_LIMIT}; pass --vector-dim > 0"
            );
            EncodingMode::ExactDense
        } else {
            EncodingMode::CountSketch {
                dim_per_bin: (vector_dim / n_bins).max(1),
            }
        };

        Ok(Self {
            n_bins,
            sigma_scale,
            masks,
            n_words,
            mode,
        })
    }

    pub fn output_dim(&self) -> usize {
        match self.mode {
            EncodingMode::ExactDense => self.n_words * self.n_bins,
            EncodingMode::CountSketch { dim_per_bin } => self.n_bins * dim_per_bin,
        }
    }
}

/// Precomputed quantized unit-L2 Gaussian RBF lookup table across `p in [0, 1]`.
pub struct RbfLut {
    slots: Vec<Vec<(u16, f32)>>,
}

impl RbfLut {
    pub fn new(n_bins: usize, sigma_scale: f32) -> Self {
        let mut slots = Vec::with_capacity(RBF_LUT_SLOTS + 1);
        for s in 0..=RBF_LUT_SLOTS {
            let p = s as f64 / RBF_LUT_SLOTS as f64;
            slots.push(compute_rbf_weights(p, n_bins, sigma_scale as f64));
        }
        Self { slots }
    }

    #[inline]
    pub fn lookup(&self, p: f64) -> &[(u16, f32)] {
        let idx = (p.clamp(0.0, 1.0) * RBF_LUT_SLOTS as f64).round() as usize;
        &self.slots[idx]
    }
}

/// Unit-L2 Gaussian RBF weights with `prune_tol = 1e-3`, matching `transplicon/create_model/kmer.py`.
pub fn compute_rbf_weights(p: f64, n_bins: usize, sigma_scale: f64) -> Vec<(u16, f32)> {
    if n_bins <= 1 {
        return vec![(0, 1.0)];
    }
    let p = p.clamp(0.0, 1.0);
    let inv_step = (n_bins - 1) as f64;
    let sigma = sigma_scale / inv_step;
    let mut g = vec![0.0_f64; n_bins];
    let mut norm_sq = 0.0_f64;
    for (b, slot) in g.iter_mut().enumerate() {
        let center = b as f64 / inv_step;
        let z = (p - center) / sigma;
        let w = (-0.5 * z * z).exp();
        *slot = w;
        norm_sq += w * w;
    }
    let norm = norm_sq.sqrt().max(1e-12);
    let mut pruned_norm_sq = 0.0_f64;
    for slot in &mut g {
        *slot /= norm;
        if *slot < RBF_PRUNE_TOL {
            *slot = 0.0;
        } else {
            pruned_norm_sq += (*slot) * (*slot);
        }
    }
    let final_norm = pruned_norm_sq.sqrt().max(1e-12);
    g.into_iter()
        .enumerate()
        .filter_map(|(b, w)| (w > 0.0).then_some((b as u16, (w / final_norm) as f32)))
        .collect()
}

#[inline]
pub fn extract_word(seq: &[u8], start: usize, offsets: &[usize]) -> Option<usize> {
    let mut word = 0usize;
    for &off in offsets {
        let code = BASE_CODE[seq[start + off] as usize];
        if code == 0xFF {
            return None;
        }
        word = (word << 2) | (code as usize);
    }
    Some(word)
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Compute read-weighted smoothed per-word weights per `idf_mode`, zeroing words seen in fewer than `min_df` reads.
pub fn compute_idf(
    dataset: &UniqueDataset,
    spec: &KmerSpec,
    min_df: u32,
    idf_mode: IdfMode,
) -> (Vec<f32>, usize) {
    let n_words = spec.n_words;
    let n_unique = dataset.num_unique();
    if n_unique == 0 || dataset.total_reads == 0 {
        return (vec![0.0; n_words], 0);
    }

    let df = (0..n_unique)
        .into_par_iter()
        .fold(
            || (vec![0u64; n_words], vec![0u32; n_words], 0u32),
            |(mut local_df, mut seen, mut epoch), uid| {
                epoch = epoch.wrapping_add(1);
                if epoch == 0 {
                    seen.fill(0);
                    epoch = 1;
                }
                let seq = dataset.seq(uid);
                let read_weight = dataset.total_counts[uid] as u64;
                for mask in &spec.masks {
                    if seq.len() < mask.span {
                        continue;
                    }
                    for start in 0..=(seq.len() - mask.span) {
                        if let Some(w) = extract_word(seq, start, &mask.offsets) {
                            let word_id = mask.vocab_offset + w;
                            if seen[word_id] != epoch {
                                seen[word_id] = epoch;
                                local_df[word_id] += read_weight;
                            }
                        }
                    }
                }
                (local_df, seen, epoch)
            },
        )
        .map(|(local_df, _, _)| local_df)
        .reduce(
            || vec![0u64; n_words],
            |mut acc, part| {
                for (a, p) in acc.iter_mut().zip(part) {
                    *a += p;
                }
                acc
            },
        );

    let n_reads = dataset.total_reads as f64;
    let min_df_u64 = min_df as u64;
    let mut active_words = 0usize;
    let idf: Vec<f32> = df
        .into_iter()
        .map(|d| {
            if d < min_df_u64 {
                0.0
            } else {
                active_words += 1;
                match idf_mode {
                    IdfMode::Dataset => (((1.0 + n_reads) / (1.0 + d as f64)).ln() + 1.0) as f32,
                    IdfMode::DatasetSqrt => {
                        ((((1.0 + n_reads) / (1.0 + d as f64)).ln() + 1.0) as f32).sqrt()
                    }
                    IdfMode::None => 1.0,
                }
            }
        })
        .collect();

    (idf, active_words)
}

pub struct EncodedEmbeddings {
    /// Flat row-major L2-normalized dense matrix `(n_unique, dim)`.
    pub data: Vec<f32>,
    pub dim: usize,
    pub is_zero_norm: Vec<bool>,
    pub active_words: usize,
    pub total_words: usize,
    pub zero_norm_count: usize,
}

impl EncodedEmbeddings {
    pub fn repr_label(&self, mode: EncodingMode) -> &'static str {
        match mode {
            EncodingMode::ExactDense => "exact-dense",
            EncodingMode::CountSketch { .. } => "countsketch",
        }
    }
}

fn l2_normalize_dense_row(row: &mut [f32]) -> bool {
    let norm_sq: f32 = row.iter().map(|&x| x * x).sum();
    if norm_sq > 1e-24 {
        let inv = norm_sq.sqrt().recip();
        for x in row.iter_mut() {
            *x *= inv;
        }
        false
    } else {
        true
    }
}

/// Encode every unique sequence into L2-normalized dense exact or CountSketch RBF vectors.
pub fn encode_dataset(
    dataset: &UniqueDataset,
    spec: &KmerSpec,
    min_df: u32,
    idf_mode: IdfMode,
    seed: u64,
) -> EncodedEmbeddings {
    let (idf, _) = compute_idf(dataset, spec, min_df, idf_mode);
    encode_dataset_with_idf(dataset, spec, &idf, seed)
}

/// Encode every unique sequence using an explicit per-word weight vector (`idf.len() == spec.n_words`).
pub fn encode_dataset_with_idf(
    dataset: &UniqueDataset,
    spec: &KmerSpec,
    idf: &[f32],
    seed: u64,
) -> EncodedEmbeddings {
    debug_assert_eq!(idf.len(), spec.n_words);
    let n_unique = dataset.num_unique();
    let dim = spec.output_dim();
    let active_words = idf.iter().filter(|&&w| w > 0.0).count();
    let rbf_lut = RbfLut::new(spec.n_bins, spec.sigma_scale);

    match spec.mode {
        EncodingMode::ExactDense => {
            let n_bins = spec.n_bins;
            let mut data = vec![0.0_f32; n_unique * dim];
            let is_zero_norm: Vec<bool> = data
                .par_chunks_exact_mut(dim)
                .enumerate()
                .map(|(uid, row)| {
                    let seq = dataset.seq(uid);
                    let denom = seq.len().saturating_sub(1).max(1) as f64;
                    for mask in &spec.masks {
                        if seq.len() < mask.span {
                            continue;
                        }
                        let half_span = 0.5 * (mask.span - 1) as f64;
                        for start in 0..=(seq.len() - mask.span) {
                            let Some(w) = extract_word(seq, start, &mask.offsets) else {
                                continue;
                            };
                            let word_id = mask.vocab_offset + w;
                            let w_idf = idf[word_id];
                            if w_idf == 0.0 {
                                continue;
                            }
                            let pos = (start as f64 + half_span) / denom;
                            let base_col = word_id * n_bins;
                            for &(bin, rbf_w) in rbf_lut.lookup(pos) {
                                row[base_col + bin as usize] += w_idf * rbf_w;
                            }
                        }
                    }
                    l2_normalize_dense_row(row)
                })
                .collect();
            let zero_norm_count = is_zero_norm.iter().filter(|&&z| z).count();
            EncodedEmbeddings {
                data,
                dim,
                is_zero_norm,
                active_words,
                total_words: spec.n_words,
                zero_norm_count,
            }
        }
        EncodingMode::CountSketch { dim_per_bin } => {
            let mut data = vec![0.0_f32; n_unique * dim];
            let is_zero_norm: Vec<bool> = data
                .par_chunks_exact_mut(dim)
                .enumerate()
                .map(|(uid, row)| {
                    let seq = dataset.seq(uid);
                    let denom = seq.len().saturating_sub(1).max(1) as f64;
                    for mask in &spec.masks {
                        if seq.len() < mask.span {
                            continue;
                        }
                        let half_span = 0.5 * (mask.span - 1) as f64;
                        for start in 0..=(seq.len() - mask.span) {
                            let Some(w) = extract_word(seq, start, &mask.offsets) else {
                                continue;
                            };
                            let word_id = mask.vocab_offset + w;
                            let w_idf = idf[word_id];
                            if w_idf == 0.0 {
                                continue;
                            }
                            let pos = (start as f64 + half_span) / denom;
                            let word_key = seed ^ ((word_id as u64) << 16);
                            for &(bin, rbf_w) in rbf_lut.lookup(pos) {
                                let h = splitmix64(word_key ^ (bin as u64));
                                let bucket = (h as usize) % dim_per_bin;
                                let sign = if (h >> 63) == 0 { 1.0_f32 } else { -1.0_f32 };
                                row[(bin as usize) * dim_per_bin + bucket] += sign * w_idf * rbf_w;
                            }
                        }
                    }
                    l2_normalize_dense_row(row)
                })
                .collect();
            let zero_norm_count = is_zero_norm.iter().filter(|&&z| z).count();
            EncodedEmbeddings {
                data,
                dim,
                is_zero_norm,
                active_words,
                total_words: spec.n_words,
                zero_norm_count,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn make_dataset(seqs: &[(&[u8], u32)]) -> UniqueDataset {
        let mut seq_arena = Vec::new();
        let mut seq_offsets = vec![0u64];
        let mut total_counts = Vec::new();
        let mut sample_counts = Vec::new();
        let mut total_reads = 0u64;
        let mut min_len = usize::MAX;
        let mut max_len = 0usize;

        for &(s, c) in seqs {
            seq_arena.extend_from_slice(s);
            seq_offsets.push(seq_arena.len() as u64);
            total_counts.push(c);
            sample_counts.push(vec![(0u32, c)]);
            total_reads += c as u64;
            min_len = min_len.min(s.len());
            max_len = max_len.max(s.len());
        }

        UniqueDataset {
            sample_names: vec!["s1".into()],
            sample_total_reads: vec![total_reads],
            seq_arena,
            seq_offsets,
            total_counts,
            best_mean_q: vec![0; seqs.len()],
            sample_counts,
            total_reads,
            min_len,
            max_len,
            read_assignments: None,
        }
    }

    fn random_dna(len: usize, seed: u64) -> Vec<u8> {
        const BASES: [u8; 4] = *b"ACGT";
        (0..len)
            .map(|i| BASES[(splitmix64(seed ^ (i as u64)) & 3) as usize])
            .collect()
    }

    fn mutate_dna(src: &[u8], rate: f64, seed: u64) -> Vec<u8> {
        const BASES: [u8; 4] = *b"ACGT";
        src.iter()
            .enumerate()
            .map(|(i, &b)| {
                let h = splitmix64(seed ^ ((i as u64) << 8));
                let u = (h as f64) / (u64::MAX as f64);
                if u < rate {
                    let alt = BASES[((h >> 16) & 3) as usize];
                    if alt == b {
                        BASES[(((h >> 16) + 1) & 3) as usize]
                    } else {
                        alt
                    }
                } else {
                    b
                }
            })
            .collect()
    }

    fn dot_pair(emb: &EncodedEmbeddings, i: usize, j: usize) -> f32 {
        let dim = emb.dim;
        let a = &emb.data[i * dim..(i + 1) * dim];
        let b = &emb.data[j * dim..(j + 1) * dim];
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    fn exact_reference_rbf(seq: &[u8], spec: &KmerSpec, idf: &[f32]) -> HashMap<(usize, u16), f32> {
        let mut map = HashMap::new();
        let denom = seq.len().saturating_sub(1).max(1) as f64;
        for mask in &spec.masks {
            if seq.len() < mask.span {
                continue;
            }
            let half_span = 0.5 * (mask.span - 1) as f64;
            for start in 0..=(seq.len() - mask.span) {
                if let Some(w) = extract_word(seq, start, &mask.offsets) {
                    let word_id = mask.vocab_offset + w;
                    let w_idf = idf[word_id];
                    if w_idf == 0.0 {
                        continue;
                    }
                    let pos = (start as f64 + half_span) / denom;
                    for (bin, rbf_w) in
                        compute_rbf_weights(pos, spec.n_bins, spec.sigma_scale as f64)
                    {
                        *map.entry((word_id, bin)).or_insert(0.0) += w_idf * rbf_w;
                    }
                }
            }
        }
        let norm: f32 = map.values().map(|&v| v * v).sum::<f32>().sqrt();
        if norm > 1e-12 {
            for v in map.values_mut() {
                *v /= norm;
            }
        }
        map
    }

    #[test]
    fn rbf_lut_matches_exact_unit_l2_weights() {
        let lut = RbfLut::new(16, 0.8);
        for &p in &[0.0, 0.137, 0.5, 0.823, 1.0] {
            let exact = compute_rbf_weights(p, 16, 0.8);
            let approx = lut.lookup(p);
            let norm_sq: f32 = approx.iter().map(|&(_, w)| w * w).sum();
            assert!((norm_sq - 1.0).abs() < 1e-4, "not unit L2: {norm_sq}");
            let mut map = HashMap::new();
            for &(b, w) in &exact {
                map.insert(b, w);
            }
            for &(b, w) in approx {
                let diff = (w - map.get(&b).copied().unwrap_or(0.0)).abs();
                assert!(
                    diff < 0.01,
                    "RBF LUT drift too large at p={p}, bin={b}: {diff}"
                );
            }
        }
    }

    #[test]
    fn min_df_zeroes_singleton_error_words_using_read_counts() {
        let s_common = b"AAAAAAAAAAAAAAAAAAAA";
        let s_rare_single = b"TTTTTTTTTTTTTTTTTTTT";
        let ds = make_dataset(&[(s_common, 5), (s_rare_single, 1)]);
        let spec = KmerSpec::new(5, 1, 0.8, 0).unwrap();
        assert_eq!(spec.mode, EncodingMode::ExactDense);
        let (idf, active) = compute_idf(&ds, &spec, 2, IdfMode::Dataset);
        let ttttt = 0b11_11_11_11_11usize;
        let aaaaa = 0usize;
        assert_eq!(idf[ttttt], 0.0, "singleton error word should be zeroed");
        assert!(idf[aaaaa] > 0.0, "multi-read unique seq should pass min_df");
        assert!(active >= 1);
    }

    #[test]
    fn countsketch_tracks_exact_reference_and_rejects_oversized_exact_dim() {
        let taxon_a = random_dna(1450, 101);
        let taxon_b = random_dna(1450, 202);
        let a_noisy1 = mutate_dna(&taxon_a, 0.01, 301);
        let a_noisy2 = mutate_dna(&taxon_a, 0.01, 302);
        let a_div = mutate_dna(&taxon_a, 0.05, 401);
        let mut chimera = taxon_a[..725].to_vec();
        chimera.extend_from_slice(&taxon_b[725..]);

        let ds = make_dataset(&[
            (&taxon_a, 10),
            (&a_noisy1, 2),
            (&a_noisy2, 2),
            (&a_div, 5),
            (&taxon_b, 10),
            (&chimera, 2),
        ]);

        // Exact dim for w=7 spaced, B=8 is 262,144 (> EXACT_DENSE_DIM_LIMIT), so vector_dim=0 fails fast.
        assert!(KmerSpec::new(7, 8, 0.8, 0).is_err());

        // CountSketch (`vector_dim = 2048`) tracks exact RBF cosine closely and separates taxa/chimeras.
        let sketch_spec = KmerSpec::new(7, 8, 0.8, 2048).unwrap();
        let sketch_emb = encode_dataset(&ds, &sketch_spec, 2, IdfMode::Dataset, 42);
        let (idf, _) = compute_idf(&ds, &sketch_spec, 2, IdfMode::Dataset);

        let sp0 = exact_reference_rbf(&taxon_a, &sketch_spec, &idf);
        let sp1 = exact_reference_rbf(&a_noisy1, &sketch_spec, &idf);
        let ref_cos: f32 = sp0
            .iter()
            .map(|(k, &v)| v * sp1.get(k).copied().unwrap_or(0.0))
            .sum();
        let sketch_cos = dot_pair(&sketch_emb, 0, 1);
        assert!(
            (sketch_cos - ref_cos).abs() < 0.06,
            "sketch ({sketch_cos:.3}) drifted from exact ({ref_cos:.3})"
        );

        let sim_same = dot_pair(&sketch_emb, 1, 2);
        let sim_div = dot_pair(&sketch_emb, 0, 3);
        let sim_diff = dot_pair(&sketch_emb, 0, 4);
        let sim_chimera = dot_pair(&sketch_emb, 0, 5);
        assert!(sim_same > sim_div && sim_div > sim_diff);
        assert!(sim_chimera > sim_diff && sim_chimera < sim_same);
    }

    #[test]
    fn exact_dense_matches_exact_reference() {
        let a = random_dna(1450, 11);
        let b = mutate_dna(&a, 0.02, 22);
        let ds = make_dataset(&[(&a, 5), (&b, 5)]);
        let spec = KmerSpec::new(5, 4, 0.8, 0).unwrap();
        assert_eq!(spec.mode, EncodingMode::ExactDense);
        let emb = encode_dataset(&ds, &spec, 2, IdfMode::Dataset, 42);
        let (idf, _) = compute_idf(&ds, &spec, 2, IdfMode::Dataset);
        let r0 = exact_reference_rbf(&a, &spec, &idf);
        let r1 = exact_reference_rbf(&b, &spec, &idf);
        let ref_cos: f32 = r0
            .iter()
            .map(|(k, &v)| v * r1.get(k).copied().unwrap_or(0.0))
            .sum();
        assert!((dot_pair(&emb, 0, 1) - ref_cos).abs() < 1e-3);
    }

    #[test]
    fn encode_dataset_with_idf_matches_encode_dataset() {
        let a = random_dna(1450, 77);
        let b = mutate_dna(&a, 0.02, 88);
        let ds = make_dataset(&[(&a, 4), (&b, 4)]);
        let spec = KmerSpec::new(7, 2, 0.8, 2048).unwrap();
        for mode in [IdfMode::Dataset, IdfMode::DatasetSqrt, IdfMode::None] {
            let emb1 = encode_dataset(&ds, &spec, 2, mode, 42);
            let (idf, _) = compute_idf(&ds, &spec, 2, mode);
            let emb2 = encode_dataset_with_idf(&ds, &spec, &idf, 42);
            assert_eq!(emb1.data, emb2.data);
            assert_eq!(emb1.active_words, emb2.active_words);
        }
    }

    #[test]
    fn idf_modes_scale_weights_and_preserve_min_df_filtering() {
        let s_common = b"AAAAAAAAAAAAAAAAAAAA";
        let s_mid = b"CCCCCCCCCCCCCCCCCCCC";
        let s_single = b"TTTTTTTTTTTTTTTTTTTT";
        let ds = make_dataset(&[(s_common, 10), (s_mid, 2), (s_single, 1)]);
        let spec = KmerSpec::new(5, 1, 0.8, 0).unwrap();
        let aaaaa = 0usize;
        let ccccc = 0b01_01_01_01_01usize;
        let ttttt = 0b11_11_11_11_11usize;

        let (idf_ds, act_ds) = compute_idf(&ds, &spec, 2, IdfMode::Dataset);
        let (idf_sq, act_sq) = compute_idf(&ds, &spec, 2, IdfMode::DatasetSqrt);
        let (idf_no, act_no) = compute_idf(&ds, &spec, 2, IdfMode::None);

        assert_eq!(act_ds, act_sq);
        assert_eq!(act_ds, act_no);
        assert_eq!(idf_ds[ttttt], 0.0);
        assert_eq!(idf_sq[ttttt], 0.0);
        assert_eq!(idf_no[ttttt], 0.0);

        assert!(idf_ds[ccccc] > idf_ds[aaaaa] && idf_ds[aaaaa] > 1.0);
        assert!((idf_sq[aaaaa] - idf_ds[aaaaa].sqrt()).abs() < 1e-6);
        assert!((idf_sq[ccccc] - idf_ds[ccccc].sqrt()).abs() < 1e-6);
        assert_eq!(idf_no[aaaaa], 1.0);
        assert_eq!(idf_no[ccccc], 1.0);
    }
}
