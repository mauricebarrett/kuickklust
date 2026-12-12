use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use needletail::{Sequence, parse_fastx_file};
use xxhash_rust::xxh3::xxh3_128;

use crate::cli::Args;

const COMPRESSION_EXTS: &[&str] = &["gz", "bz2", "xz", "zst"];
const FASTX_EXTS: &[&str] = &["fastq", "fq", "fasta", "fa", "fna"];

#[derive(Debug, Clone)]
pub struct SampleSpec {
    pub name: String,
    pub path: PathBuf,
}

/// Losslessly exact-dereplicated read dataset stored in contiguous arenas for low heap overhead.
pub struct UniqueDataset {
    pub sample_names: Vec<String>,
    pub sample_total_reads: Vec<u64>,
    // shortcut: uppercase ASCII unique sequences in RAM (~1.5 GB per 1M unique 16S reads);
    // pack 2-bit or re-stream FASTX when scaling past ~20M unique sequences.
    pub seq_arena: Vec<u8>,
    pub seq_offsets: Vec<u64>,
    pub total_counts: Vec<u32>,
    /// Maximum mean Phred quality * 100 observed for each unique sequence (0 for FASTA).
    pub best_mean_q: Vec<u16>,
    /// Sparse `(sample_idx, read_count)` entries per unique sequence.
    pub sample_counts: Vec<Vec<(u32, u32)>>,
    pub total_reads: u64,
    pub min_len: usize,
    pub max_len: usize,
    /// Populated only when `--write-assignments` is enabled: `(read_id, sample_idx, unique_idx)`.
    pub read_assignments: Option<Vec<(String, u32, u32)>>,
}

impl UniqueDataset {
    pub fn num_unique(&self) -> usize {
        self.total_counts.len()
    }

    #[inline]
    pub fn seq(&self, idx: usize) -> &[u8] {
        let start = self.seq_offsets[idx] as usize;
        let end = self.seq_offsets[idx + 1] as usize;
        &self.seq_arena[start..end]
    }

    /// Weighted median read length across all ingested reads.
    pub fn median_read_len(&self) -> usize {
        if self.total_reads == 0 {
            return 0;
        }
        let mut pairs: Vec<(usize, u32)> = (0..self.num_unique())
            .map(|i| (self.seq(i).len(), self.total_counts[i]))
            .collect();
        pairs.sort_unstable_by_key(|&(len, _)| len);
        let half = self.total_reads / 2;
        let mut acc = 0u64;
        for (len, count) in pairs {
            acc += count as u64;
            if acc > half {
                return len;
            }
        }
        self.max_len
    }
}

/// Strip optional compression extension then FASTX extension; returns `(stem, is_fastx)`.
fn strip_fastx_extensions(file_name: &str) -> (&str, bool) {
    let without_comp = match file_name.rsplit_once('.') {
        Some((prefix, ext)) if COMPRESSION_EXTS.iter().any(|c| ext.eq_ignore_ascii_case(c)) => {
            prefix
        }
        _ => file_name,
    };
    match without_comp.rsplit_once('.') {
        Some((stem, ext))
            if FASTX_EXTS.iter().any(|f| ext.eq_ignore_ascii_case(f)) && !stem.is_empty() =>
        {
            (stem, true)
        }
        _ => (without_comp, false),
    }
}

fn is_fastx_path(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    !name.starts_with('.') && strip_fastx_extensions(name).1
}

fn sample_name_from_path(path: &Path) -> Result<String> {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .with_context(|| format!("invalid UTF-8 filename: {}", path.display()))?;
    let (stem, _) = strip_fastx_extensions(name);
    ensure!(
        !stem.is_empty(),
        "could not derive sample name from {}",
        path.display()
    );
    Ok(stem.to_string())
}

pub fn resolve_samples(args: &Args) -> Result<Vec<SampleSpec>> {
    let mut specs = Vec::new();

    if let Some(manifest_path) = &args.manifest {
        let base_dir = manifest_path.parent().unwrap_or_else(|| Path::new(""));
        let file = File::open(manifest_path)
            .with_context(|| format!("failed to open manifest {}", manifest_path.display()))?;
        let mut first_data_line = true;
        for (line_no, line) in BufReader::new(file).lines().enumerate() {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let mut cols = trimmed.split('\t');
            let sample_id = cols.next().unwrap_or("").trim();
            let raw_path = cols.next().unwrap_or("").trim();
            ensure!(
                !sample_id.is_empty() && !raw_path.is_empty(),
                "manifest {}:{} expected `sample_id<TAB>path`",
                manifest_path.display(),
                line_no + 1
            );
            if first_data_line {
                first_data_line = false;
                if sample_id.eq_ignore_ascii_case("sample")
                    || sample_id.eq_ignore_ascii_case("sample_id")
                {
                    continue;
                }
            }
            let path = {
                let p = PathBuf::from(raw_path);
                if p.is_relative() && !base_dir.as_os_str().is_empty() {
                    base_dir.join(p)
                } else {
                    p
                }
            };
            ensure!(
                path.is_file(),
                "manifest sample '{}' path not found: {}",
                sample_id,
                path.display()
            );
            specs.push(SampleSpec {
                name: sample_id.to_string(),
                path,
            });
        }
        ensure!(
            !specs.is_empty(),
            "manifest {} contained no sample entries",
            manifest_path.display()
        );
    } else {
        for input_path in &args.input {
            if input_path.is_dir() {
                let mut dir_files: Vec<PathBuf> = fs::read_dir(input_path)
                    .with_context(|| format!("failed to read directory {}", input_path.display()))?
                    .filter_map(|e| e.ok().map(|entry| entry.path()))
                    .filter(|p| p.is_file() && is_fastx_path(p))
                    .collect();
                dir_files.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
                ensure!(
                    !dir_files.is_empty(),
                    "no FASTQ/FASTA files found in directory {}",
                    input_path.display()
                );
                for path in dir_files {
                    specs.push(SampleSpec {
                        name: sample_name_from_path(&path)?,
                        path,
                    });
                }
            } else if input_path.is_file() {
                specs.push(SampleSpec {
                    name: sample_name_from_path(input_path)?,
                    path: input_path.clone(),
                });
            } else {
                bail!(
                    "input path does not exist or is not a file/directory: {}",
                    input_path.display()
                );
            }
        }
    }

    let mut seen = HashSet::with_capacity(specs.len());
    for spec in &specs {
        ensure!(
            seen.insert(spec.name.clone()),
            "duplicate sample name '{}' — rename files or use --manifest",
            spec.name
        );
    }
    Ok(specs)
}

#[inline]
fn mean_phred_x100(qual: &[u8]) -> u16 {
    if qual.is_empty() {
        return 0;
    }
    let sum: u64 = qual.iter().map(|&q| q.saturating_sub(33) as u64).sum();
    ((sum * 100) / qual.len() as u64).min(u16::MAX as u64) as u16
}

#[inline]
fn extract_read_id(raw_id: &[u8]) -> String {
    let end = raw_id
        .iter()
        .position(|b| b.is_ascii_whitespace())
        .unwrap_or(raw_id.len());
    String::from_utf8_lossy(&raw_id[..end]).into_owned()
}

/// Stream all samples, normalize to uppercase ASCII, and exact-dereplicate via 128-bit XXH3.
pub fn load_dataset(samples: &[SampleSpec], track_assignments: bool) -> Result<UniqueDataset> {
    let mut seq_arena: Vec<u8> = Vec::new();
    let mut seq_offsets: Vec<u64> = vec![0];
    let mut total_counts: Vec<u32> = Vec::new();
    let mut best_mean_q: Vec<u16> = Vec::new();
    let mut sample_counts: Vec<Vec<(u32, u32)>> = Vec::new();
    let mut read_assignments = track_assignments.then(Vec::new);

    let mut hash_to_uid: HashMap<u128, u32> = HashMap::new();
    let mut hash_collisions: Vec<(u128, u32)> = Vec::new();

    let mut sample_names = Vec::with_capacity(samples.len());
    let mut sample_total_reads = vec![0u64; samples.len()];
    let mut total_reads = 0u64;
    let mut min_len = usize::MAX;
    let mut max_len = 0usize;

    for (sample_idx, sample) in samples.iter().enumerate() {
        sample_names.push(sample.name.clone());
        let sample_idx_u32 = sample_idx as u32;

        // Needletail errors on 0-byte files; treat empty files as 0-read samples.
        if fs::metadata(&sample.path)
            .with_context(|| format!("failed to stat {}", sample.path.display()))?
            .len()
            == 0
        {
            continue;
        }

        let mut reader = parse_fastx_file(&sample.path)
            .with_context(|| format!("failed to open FASTX file {}", sample.path.display()))?;

        while let Some(rec) = reader.next() {
            let rec = rec
                .with_context(|| format!("malformed FASTX record in {}", sample.path.display()))?;
            let norm = rec.normalize(false);
            let seq = norm.as_ref();
            if seq.is_empty() {
                continue;
            }

            let len = seq.len();
            min_len = min_len.min(len);
            max_len = max_len.max(len);
            total_reads += 1;
            sample_total_reads[sample_idx] += 1;

            let q = rec.qual().map(mean_phred_x100).unwrap_or(0);
            let h = xxh3_128(seq);

            // Verify byte equality on hash hit to guarantee lossless exact dereplication.
            let mut matched_uid = None;
            if let Some(&uid) = hash_to_uid.get(&h) {
                let s = seq_offsets[uid as usize] as usize;
                let e = seq_offsets[uid as usize + 1] as usize;
                if &seq_arena[s..e] == seq {
                    matched_uid = Some(uid);
                } else {
                    for &(ch, cuid) in &hash_collisions {
                        if ch == h {
                            let cs = seq_offsets[cuid as usize] as usize;
                            let ce = seq_offsets[cuid as usize + 1] as usize;
                            if &seq_arena[cs..ce] == seq {
                                matched_uid = Some(cuid);
                                break;
                            }
                        }
                    }
                }
            }

            let uid = if let Some(uid) = matched_uid {
                let u = uid as usize;
                total_counts[u] = total_counts[u].saturating_add(1);
                best_mean_q[u] = best_mean_q[u].max(q);
                let sc = &mut sample_counts[u];
                // Samples are streamed sequentially, so current sample is always at the tail.
                if let Some(last) = sc.last_mut()
                    && last.0 == sample_idx_u32
                {
                    last.1 = last.1.saturating_add(1);
                } else {
                    sc.push((sample_idx_u32, 1));
                }
                uid
            } else {
                let uid = total_counts.len() as u32;
                seq_arena.extend_from_slice(seq);
                seq_offsets.push(seq_arena.len() as u64);
                total_counts.push(1);
                best_mean_q.push(q);
                sample_counts.push(vec![(sample_idx_u32, 1)]);
                if hash_to_uid.insert(h, uid).is_some() {
                    hash_collisions.push((h, uid));
                }
                uid
            };

            if let Some(assigns) = read_assignments.as_mut() {
                assigns.push((extract_read_id(rec.id()), sample_idx_u32, uid));
            }
        }
    }

    if total_reads == 0 {
        min_len = 0;
    }

    Ok(UniqueDataset {
        sample_names,
        sample_total_reads,
        seq_arena,
        seq_offsets,
        total_counts,
        best_mean_q,
        sample_counts,
        total_reads,
        min_len,
        max_len,
        read_assignments,
    })
}

pub struct OutputCluster {
    pub id: String,
    pub total_reads: u64,
    pub per_sample: Vec<u64>,
    pub representative: String,
}

pub struct ChimeraRecord {
    pub id: String,
    pub total_reads: u64,
    pub parent_a: String,
    pub parent_b: String,
    pub breakpoint: usize,
    pub score: f32,
    pub representative: String,
}

pub fn write_representatives_fasta(path: &Path, clusters: &[OutputCluster]) -> Result<()> {
    let file =
        File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    let mut w = BufWriter::new(file);
    for c in clusters {
        writeln!(w, ">{};size={}", c.id, c.total_reads)?;
        writeln!(w, "{}", c.representative)?;
    }
    w.flush()?;
    Ok(())
}

pub fn write_chimeras_fasta(path: &Path, chimeras: &[ChimeraRecord]) -> Result<()> {
    let file =
        File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    let mut w = BufWriter::new(file);
    for c in chimeras {
        writeln!(
            w,
            ">{};size={};parent_a={};parent_b={};bp={};score={:.2}",
            c.id, c.total_reads, c.parent_a, c.parent_b, c.breakpoint, c.score
        )?;
        writeln!(w, "{}", c.representative)?;
    }
    w.flush()?;
    Ok(())
}

pub fn write_counts_tsv(
    path: &Path,
    sample_names: &[String],
    clusters: &[OutputCluster],
) -> Result<()> {
    let file =
        File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    let mut w = BufWriter::new(file);
    write!(w, "cluster_id")?;
    for name in sample_names {
        write!(w, "\t{name}")?;
    }
    writeln!(w)?;
    for c in clusters {
        write!(w, "{}", c.id)?;
        for &count in &c.per_sample {
            write!(w, "\t{count}")?;
        }
        writeln!(w)?;
    }
    w.flush()?;
    Ok(())
}

pub fn write_assignments_tsv(
    path: &Path,
    dataset: &UniqueDataset,
    unique_to_cluster_id: &[Option<String>],
) -> Result<()> {
    let Some(assigns) = &dataset.read_assignments else {
        return Ok(());
    };
    let file =
        File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    let mut w = BufWriter::new(file);
    writeln!(w, "read_id\tsample\tcluster_id")?;
    for (read_id, sample_idx, uid) in assigns {
        let sample = &dataset.sample_names[*sample_idx as usize];
        let label = unique_to_cluster_id[*uid as usize]
            .as_deref()
            .unwrap_or("unassigned");
        writeln!(w, "{read_id}\t{sample}\t{label}")?;
    }
    w.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("kuickklust_io_{tag}_{}_{}", std::process::id(), id));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn resolves_directory_sorted_and_ignores_non_fastx() {
        let dir = temp_dir("dir");
        fs::write(dir.join("s2.fastq"), "@r1\nACGT\n+\nIIII\n").unwrap();
        fs::write(dir.join("s1.fq"), "@r1\nTGCA\n+\nIIII\n").unwrap();
        fs::write(dir.join(".hidden.fq"), "@r1\nAAAA\n+\nIIII\n").unwrap();
        fs::write(dir.join("notes.txt"), "ignore me\n").unwrap();

        let args = Args::try_parse_from([
            "kuickklust",
            "-i",
            dir.to_str().unwrap(),
            "-o",
            dir.join("out").to_str().unwrap(),
        ])
        .unwrap();
        let samples = resolve_samples(&args).unwrap();
        assert_eq!(samples.len(), 2);
        assert_eq!(samples[0].name, "s1");
        assert_eq!(samples[1].name, "s2");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn exact_dedup_tracks_per_sample_counts_and_best_q() {
        let dir = temp_dir("dedup");
        let f1 = dir.join("a.fq");
        let f2 = dir.join("b.fq");
        // Lowercase + uppercase identical sequences across two samples with different Q scores.
        fs::write(
            &f1,
            "@r1 extra info\nacgtacgt\n+\n########\n@r2\nACGTACGT\n+\nIIIIIIII\n",
        )
        .unwrap();
        fs::write(
            &f2,
            "@r3\nACGTACGT\n+\n55555555\n@r4\nTTTTTTTT\n+\nIIIIIIII\n",
        )
        .unwrap();

        let samples = vec![
            SampleSpec {
                name: "a".into(),
                path: f1,
            },
            SampleSpec {
                name: "b".into(),
                path: f2,
            },
        ];
        let ds = load_dataset(&samples, true).unwrap();
        assert_eq!(ds.total_reads, 4);
        assert_eq!(ds.num_unique(), 2);
        assert_eq!(ds.seq(0), b"ACGTACGT");
        assert_eq!(ds.total_counts[0], 3);
        assert_eq!(ds.sample_counts[0], vec![(0, 2), (1, 1)]);
        assert_eq!(ds.best_mean_q[0], 4000); // 'I' - 33 = 40 -> 4000
        assert_eq!(ds.seq(1), b"TTTTTTTT");
        assert_eq!(ds.total_counts[1], 1);
        assert_eq!(ds.sample_counts[1], vec![(1, 1)]);
        let assigns = ds.read_assignments.as_ref().unwrap();
        assert_eq!(assigns[0].0, "r1");
        assert_eq!(assigns.len(), 4);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolves_manifest_with_header() {
        let dir = temp_dir("manifest");
        fs::write(dir.join("reads_1.fa"), ">s1\nACGT\n").unwrap();
        let manifest = dir.join("samples.tsv");
        fs::write(&manifest, "sample_id\tpath\nmy_sample\treads_1.fa\n").unwrap();

        let args = Args::try_parse_from([
            "kuickklust",
            "-m",
            manifest.to_str().unwrap(),
            "-o",
            dir.join("out").to_str().unwrap(),
        ])
        .unwrap();
        let samples = resolve_samples(&args).unwrap();
        assert_eq!(samples.len(), 1);
        assert_eq!(samples[0].name, "my_sample");
        let _ = fs::remove_dir_all(&dir);
    }
}
