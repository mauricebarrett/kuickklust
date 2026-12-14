use std::path::PathBuf;

use anyhow::{Result, ensure};
use clap::{Parser, ValueEnum};

use crate::encode::EXACT_DENSE_DIM_LIMIT;

pub const DEFAULT_SKETCH_DIM: usize = 2_048;

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preset {
    /// Modern ONT R10.4.1 SUP Q>=15 reads (~99% accuracy): min_similarity=0.65
    OntSup,
    /// High-accuracy PacBio HiFi / ONT Duplex / Q30+ reads (>=99.8% accuracy): min_similarity=0.70
    Hifi,
}

impl Preset {
    /// Default `min_similarity` for each read-accuracy preset.
    pub fn default_min_similarity(self) -> f32 {
        match self {
            Self::OntSup => 0.65,
            Self::Hifi => 0.70,
        }
    }
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdfMode {
    /// Read-weighted smoothed dataset IDF: ln((1 + N) / (1 + df)) + 1 (0 if df < min_df)
    Dataset,
    /// Square-root dampened dataset IDF: sqrt(ln((1 + N) / (1 + df)) + 1) (0 if df < min_df)
    DatasetSqrt,
    /// Uniform term frequency with min_df noise filtering: 1.0 if df >= min_df, else 0.0
    None,
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepMode {
    /// Generate a SIMD Partial Order Alignment consensus from top centroid-closest reads
    Poa,
    /// Select the single read closest to the cluster embedding centroid
    Medoid,
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum Processor {
    /// Multi-threaded CPU HNSW index (`USearch` dense)
    Cpu,
    /// NVIDIA GPU ANN index via RAPIDS `cuVS` (requires `--features gpu` build)
    Gpu,
    /// Use GPU `cuVS` when built with `--features gpu` and a CUDA GPU is available, else CPU
    Auto,
}

#[derive(Parser, Debug)]
#[command(
    name = "kuickklust",
    version,
    about = "Fast 16S read clustering via Gaussian-RBF position-aware k-mers, HNSW, and CPM Leiden"
)]
pub struct Args {
    /// Input FASTQ/FASTA files or directories (plain or compressed; sample name from filename stem)
    #[arg(short, long, value_name = "PATH", num_args = 1.., conflicts_with = "manifest")]
    pub input: Vec<PathBuf>,

    /// Tab-separated sample manifest (`sample_id<TAB>path`, optional header)
    #[arg(short, long, value_name = "TSV", conflicts_with = "input")]
    pub manifest: Option<PathBuf>,

    /// Output directory for `representatives.fasta`, `chimeras.fasta`, `counts.tsv`, and `kuickklust.log`
    #[arg(short, long, value_name = "DIR")]
    pub output: PathBuf,

    /// Also write per-read cluster assignments to `assignments.tsv`
    #[arg(long)]
    pub write_assignments: bool,

    // --- Encoding ---
    /// Read-accuracy preset setting default min-similarity (explicit --min-similarity overrides)
    #[arg(long, value_enum, default_value_t = Preset::OntSup, help_heading = "Encoding")]
    pub preset: Preset,

    /// Number of active bases per k-mer seed (5..=8)
    #[arg(long, default_value_t = 8, help_heading = "Encoding")]
    pub kmer_weight: usize,

    /// Number of Gaussian RBF positional centers across [0, 1] (1 disables positional encoding)
    #[arg(long, default_value_t = 2, help_heading = "Encoding")]
    pub rbf_bins: usize,

    /// Gaussian RBF bandwidth multiplier relative to bin spacing
    #[arg(long, default_value_t = 0.8, help_heading = "Encoding")]
    pub rbf_sigma_scale: f32,

    /// CountSketch vector dimension (omit = exact dense if dim <= 8192, else auto 2048 CountSketch; >0 = CountSketch)
    #[arg(long, help_heading = "Encoding")]
    pub vector_dim: Option<usize>,

    /// Minimum total read count for a k-mer word to receive non-zero IDF weight
    #[arg(long, default_value_t = 2, help_heading = "Encoding")]
    pub min_df: u32,

    /// Inverse document frequency weighting scheme for k-mer words
    #[arg(
        long,
        value_enum,
        default_value_t = IdfMode::DatasetSqrt,
        help_heading = "Encoding"
    )]
    pub idf_mode: IdfMode,

    // --- Graph & Clustering ---
    /// Number of approximate nearest neighbors queried per unique sequence
    #[arg(
        short = 'k',
        long,
        default_value_t = 20,
        help_heading = "Graph & Clustering"
    )]
    pub neighbors: usize,

    /// Minimum cosine similarity required to retain a k-NN graph edge [0.0, 1.0] [preset default: ont-sup=0.65, hifi=0.70]
    #[arg(long, help_heading = "Graph & Clustering")]
    pub min_similarity: Option<f32>,

    /// Leiden Constant Potts Model (CPM) resolution parameter gamma (> 0)
    #[arg(long, default_value_t = 0.001, help_heading = "Graph & Clustering")]
    pub resolution: f64,

    /// Post-POA pairwise alignment identity threshold for merging cluster representatives (0 disables; 0.985 for ~1 cl/species OTUs)
    #[arg(long, default_value_t = 0.995, help_heading = "Graph & Clustering")]
    pub merge_identity: f32,

    /// Post-POA de novo UCHIME bimera score threshold for removing PCR chimeras (0 disables)
    #[arg(long, default_value_t = 0.28, help_heading = "Graph & Clustering")]
    pub chimera_min_score: f32,

    /// Minimum total reads required to retain a cluster in final outputs
    #[arg(long, default_value_t = 3, help_heading = "Graph & Clustering")]
    pub min_cluster_size: usize,

    // --- Representatives & Runtime ---
    /// Hardware backend for approximate nearest-neighbor graph construction
    #[arg(
        long,
        value_enum,
        default_value_t = Processor::Cpu,
        help_heading = "Representatives & Runtime"
    )]
    pub processor: Processor,

    /// Strategy for generating representative sequences
    #[arg(
        long,
        value_enum,
        default_value_t = RepMode::Poa,
        help_heading = "Representatives & Runtime"
    )]
    pub rep_mode: RepMode,

    /// Maximum number of centroid-closest reads used per cluster for POA consensus
    #[arg(long, default_value_t = 30, help_heading = "Representatives & Runtime")]
    pub poa_reads: usize,

    /// Number of worker threads (defaults to all available logical cores)
    #[arg(short = 't', long, help_heading = "Representatives & Runtime")]
    pub threads: Option<usize>,

    /// Random seed for deterministic hashing, HNSW, and Leiden
    #[arg(long, default_value_t = 42, help_heading = "Representatives & Runtime")]
    pub seed: u64,
}

impl Args {
    pub fn resolved_min_similarity(&self) -> f32 {
        self.min_similarity
            .unwrap_or_else(|| self.preset.default_min_similarity())
    }

    pub fn validate(&self) -> Result<()> {
        let min_similarity = self.resolved_min_similarity();

        ensure!(
            !self.input.is_empty() || self.manifest.is_some(),
            "provide either --input <FILE>... or --manifest <TSV>"
        );
        ensure!(
            (5..=8).contains(&self.kmer_weight),
            "--kmer-weight must be between 5 and 8 (got {})",
            self.kmer_weight
        );
        ensure!(self.rbf_bins >= 1, "--rbf-bins must be >= 1");
        ensure!(
            self.rbf_sigma_scale.is_finite() && self.rbf_sigma_scale > 0.0,
            "--rbf-sigma-scale must be finite and > 0"
        );
        ensure!(self.neighbors >= 1, "--neighbors must be >= 1");
        ensure!(
            min_similarity.is_finite() && (0.0..=1.0).contains(&min_similarity),
            "--min-similarity must be in [0.0, 1.0]"
        );
        ensure!(
            self.resolution.is_finite() && self.resolution > 0.0,
            "--resolution must be finite and > 0"
        );
        ensure!(
            self.merge_identity.is_finite() && (0.0..=1.0).contains(&self.merge_identity),
            "--merge-identity must be in [0.0, 1.0]"
        );
        ensure!(
            self.chimera_min_score.is_finite() && self.chimera_min_score >= 0.0,
            "--chimera-min-score must be finite and >= 0"
        );
        ensure!(
            self.min_cluster_size >= 1,
            "--min-cluster-size must be >= 1"
        );
        ensure!(self.poa_reads >= 1, "--poa-reads must be >= 1");
        if let Some(t) = self.threads {
            ensure!(t >= 1, "--threads must be >= 1");
        }
        Ok(())
    }

    /// Resolve effective `vector_dim` and whether CountSketch was auto-selected for dense ANN.
    pub fn resolve_vector_dim(&self, exact_dim: usize) -> Result<(usize, bool)> {
        match self.vector_dim {
            Some(0) if exact_dim > EXACT_DENSE_DIM_LIMIT => {
                anyhow::bail!(
                    "dense ANN requires CountSketch when exact RBF dimension is {exact_dim} (> {EXACT_DENSE_DIM_LIMIT}); omit --vector-dim (auto-selects {DEFAULT_SKETCH_DIM}) or pass --vector-dim {DEFAULT_SKETCH_DIM}"
                );
            }
            Some(d) => Ok((d, false)),
            None if exact_dim > EXACT_DENSE_DIM_LIMIT => Ok((DEFAULT_SKETCH_DIM, true)),
            None => Ok((0, false)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_parse_and_validate() {
        let args = Args::try_parse_from(["kuickklust", "-i", "a.fq.gz", "-o", "out"]).unwrap();
        assert!(args.validate().is_ok());
        assert_eq!(args.preset, Preset::OntSup);
        assert_eq!(args.kmer_weight, 8);
        assert_eq!(args.rbf_bins, 2);
        assert_eq!(args.vector_dim, None);
        assert_eq!(args.idf_mode, IdfMode::DatasetSqrt);
        assert_eq!(args.resolved_min_similarity(), 0.65);
        assert_eq!(args.merge_identity, 0.995);
        assert_eq!(args.chimera_min_score, 0.28);
        assert_eq!(args.processor, Processor::Cpu);
        assert_eq!(args.rep_mode, RepMode::Poa);
    }

    #[test]
    fn preset_defaults_and_explicit_overrides() {
        assert!(
            Args::try_parse_from([
                "kuickklust",
                "-i",
                "a.fq",
                "-o",
                "out",
                "--preset",
                "ont-hac"
            ])
            .is_err()
        );

        let hifi =
            Args::try_parse_from(["kuickklust", "-i", "a.fq", "-o", "out", "--preset", "hifi"])
                .unwrap();
        assert!(hifi.validate().is_ok());
        assert_eq!(hifi.preset, Preset::Hifi);
        assert_eq!(hifi.kmer_weight, 8);
        assert_eq!(hifi.rbf_bins, 2);
        assert_eq!(hifi.resolved_min_similarity(), 0.70);
        assert_eq!(hifi.merge_identity, 0.995);

        let overridden = Args::try_parse_from([
            "kuickklust",
            "-i",
            "a.fq",
            "-o",
            "out",
            "--preset",
            "hifi",
            "--min-similarity",
            "0.75",
            "--merge-identity",
            "0.985",
        ])
        .unwrap();
        assert!(overridden.validate().is_ok());
        assert_eq!(overridden.resolved_min_similarity(), 0.75);
        assert_eq!(overridden.merge_identity, 0.985);
    }

    #[test]
    fn idf_mode_parses_all_variants_and_rejects_unknown() {
        for (flag, expected) in [
            ("dataset", IdfMode::Dataset),
            ("dataset-sqrt", IdfMode::DatasetSqrt),
            ("none", IdfMode::None),
        ] {
            let args =
                Args::try_parse_from(["kuickklust", "-i", "a.fq", "-o", "out", "--idf-mode", flag])
                    .unwrap();
            assert!(args.validate().is_ok());
            assert_eq!(args.idf_mode, expected);
        }
        assert!(
            Args::try_parse_from([
                "kuickklust",
                "-i",
                "a.fq",
                "-o",
                "out",
                "--idf-mode",
                "ref16s"
            ])
            .is_err()
        );
    }

    #[test]
    fn vector_dim_resolution() {
        let gpu_args = Args::try_parse_from([
            "kuickklust",
            "-i",
            "a.fq",
            "-o",
            "out",
            "--processor",
            "gpu",
        ])
        .unwrap();
        assert_eq!(gpu_args.processor, Processor::Gpu);
        assert_eq!(gpu_args.resolve_vector_dim(8_192).unwrap(), (0, false));
        assert_eq!(
            gpu_args.resolve_vector_dim(524_288).unwrap(),
            (DEFAULT_SKETCH_DIM, true)
        );

        let explicit_zero = Args::try_parse_from([
            "kuickklust",
            "-i",
            "a.fq",
            "-o",
            "out",
            "--processor",
            "auto",
            "--vector-dim",
            "0",
        ])
        .unwrap();
        assert_eq!(explicit_zero.processor, Processor::Auto);
        assert!(explicit_zero.resolve_vector_dim(524_288).is_err());
        assert_eq!(explicit_zero.resolve_vector_dim(8_192).unwrap(), (0, false));

        let explicit_sketch = Args::try_parse_from([
            "kuickklust",
            "-i",
            "a.fq",
            "-o",
            "out",
            "--vector-dim",
            "2048",
        ])
        .unwrap();
        assert_eq!(
            explicit_sketch.resolve_vector_dim(524_288).unwrap(),
            (2048, false)
        );
    }

    #[test]
    fn rejects_missing_inputs() {
        let args = Args::try_parse_from(["kuickklust", "-o", "out"]).unwrap();
        assert!(args.validate().is_err());
    }

    #[test]
    fn rejects_invalid_kmer_weight() {
        let args = Args::try_parse_from([
            "kuickklust",
            "-i",
            "a.fq",
            "-o",
            "out",
            "--kmer-weight",
            "9",
        ])
        .unwrap();
        assert!(args.validate().is_err());

        let neg_chimera = Args::try_parse_from([
            "kuickklust",
            "-i",
            "a.fq",
            "-o",
            "out",
            "--chimera-min-score=-0.1",
        ])
        .unwrap();
        assert!(neg_chimera.validate().is_err());
    }
}
