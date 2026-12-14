# KuickKlust

KuickKlust performs rapid, reference-free clustering of long reads—including error-prone reads—from third-generation sequencing platforms such as Oxford Nanopore Technologies (ONT) and Pacific Biosciences (PacBio). It is primarily built for full-length 16S rRNA microbiome amplicon data, and can also be applied to other oriented long-read amplicon or full-length transcriptomic datasets.

By replacing expensive pairwise sequence alignment with position-aware spaced $k$-mer vectors and near-linear approximate nearest-neighbor (ANN) search on CPU or GPU, KuickKlust avoids the quadratic scaling bottleneck of alignment-based clusterers, enabling reference-free long-read clustering across large cohorts and population-scale microbiome studies. In preliminary GPU benchmarks on full-length ONT 16S datasets (50k–125k reads), KuickKlust clusters reads in 8–16 s—**8–20× faster than VSEARCH** (97–99%) and **>30× faster end-to-end** (including `minimap2` classification of consensus representatives against GTDB r232) than read-level profilers like **Emu**, with comparable or higher species-level accuracy.

## About

A common strategy in sequence-based analyses—including full-length 16S rRNA microbiome profiling—is to cluster reads prior to downstream analysis. The main goals of clustering are to:

- Suppress non-biological variation introduced by sequencing and library preparation errors.
- Reduce the computational burden for downstream steps such as taxonomic classification and phylogenetic placement.
- Reduce high-dimensional read data into a compact feature table suitable for statistical and ecological analyses.

Traditional alignment-based clustering approaches—whether all-vs-all pairwise comparison or greedy centroid aligners such as VSEARCH—suffer from super-linear to quadratic ($O(N^2)$) scaling as the number of unique sequences grows. This bottleneck is exacerbated by long reads (where each pairwise alignment is more expensive) and sequencing errors (which inflate the number of unique sequences and centroids).

To address this, KuickKlust embeds reads as position-aware spaced $k$-mer vectors, builds an ANN $k$-NN graph on CPU or GPU, partitions it with Leiden community detection, and calls Partial Order Alignment (POA) consensus sequences.

In addition, KuickKlust performs post-consensus identity-based merging to consolidate over-split clusters and *de novo* chimera removal, outputting polished representative sequences and a unified multi-sample count table ready for downstream analysis.

## Installation

### Prebuilt binaries (CPU, recommended)

Download the precompiled CPU binary for Linux (`x86_64` with AVX2 / `aarch64`) or macOS (`aarch64` / `x86_64`) from the [GitHub Releases](https://github.com/mauricebarrett/kuickklust/releases) page.

### With Cargo (CPU)

Requires Rust `1.88` or newer ([install rustup](https://rustup.rs)) and a C++17 compiler (for `USearch`):

```bash
# Install from crates.io
cargo install kuickklust

# Or build from source
git clone https://github.com/mauricebarrett/kuickklust.git
cd kuickklust
cargo build --release
```

### With Pixi (CPU or NVIDIA GPU)

```bash
git clone https://github.com/mauricebarrett/kuickklust.git
cd kuickklust

# CPU build (zero CUDA dependencies)
pixi run release

# NVIDIA GPU build (installs RAPIDS libcuvs + CUDA runtime into isolated .pixi/envs/gpu)
pixi run -e gpu release-gpu
```

The compiled binary is written to `target/release/kuickklust` (with embedded RPATH in GPU builds so `--processor gpu` / `--processor auto` works from any shell).

## Input Expectations

`kuickklust` assumes input reads have already been:
- **Primer-trimmed** and **oriented 5' → 3'** (required so normalized positional coordinates $p \in [0, 1]$ align across reads),
- **Quality- and length-filtered** (e.g., ~1,300–1,600 bp for full-length bacterial 16S to remove short fragments and ligated concatemers).

Recommended preprocessing with [PrimerPincer](https://github.com/mauricebarrett/primerpincer) (`cargo install primerpincer`):

```bash
primerpincer \
  -i raw_reads.fastq.gz \
  -o trimmed_reads.fastq.gz \
  -f "AGRGTTYGATYMTGGCTCAG" \
  -r "RGYTACCTTGTTACGACTT" \
  -e 0.15 -O 6 -w 200 -m 1300 -M 1600 -q 15 -t 16
```

## Usage

### Cluster a folder of FASTQ/FASTA files (one sample per file)

```bash
kuickklust -i path/to/trimmed_fastqs/ -o results/
```

Passing a directory to `-i` discovers all `.fastq`, `.fq`, `.fasta`, `.fa`, and `.fna` files (plain or `.gz`/`.bz2`/`.xz`/`.zst`) in sorted filename order and derives each sample name from the filename stem.

### Cluster explicit files or a sample manifest

```bash
# Explicit files
kuickklust -i sample_a.fastq.gz sample_b.fastq.gz -o results/

# Sample manifest (TSV: sample_id<TAB>path, optional header)
kuickklust --manifest samples.tsv -o results/ --write-assignments
```

### Presets, GPU acceleration, and OTU merging

```bash
# PacBio HiFi / ONT Duplex / Q30+ reads
kuickklust -i path/to/trimmed_fastqs/ -o results/ --preset hifi

# Use NVIDIA GPU backend (requires GPU build) or auto-detect GPU/CPU
kuickklust -i path/to/trimmed_fastqs/ -o results/ --processor auto

# Coarser species-level post-POA merging (default: 0.995)
kuickklust -i path/to/trimmed_fastqs/ -o results/ --merge-identity 0.99
```

### Inspecting outputs

```bash
cat results/kuickklust.log
head -n 20 results/counts.tsv
grep "^>" results/representatives.fasta | head -n 20
```

## Outputs

Every run writes into `-o / --output`:

| File | Description |
|---|---|
| `representatives.fasta` | Representative consensus/medoid sequence per retained cluster (`>cluster_00001;size=14230`), ordered descending by total read abundance. |
| `chimeras.fasta` | Removed de novo PCR bimeras (`>chimera_00001;size=12;parent_a=cluster_00001;parent_b=cluster_00004;bp=612;score=4.85`), with `parent_a`/`parent_b` referencing final surviving IDs in `representatives.fasta` (empty when none are detected or when disabled with `--chimera-min-score 0`). |
| `counts.tsv` | Tab-separated `cluster_id × sample` read count matrix. |
| `kuickklust.log` | Persistent run log mirrored from `stderr`: resolved parameters, per-stage timings, dereplication ratio, active $k$-mer vocabulary, graph degree stats, raw/retained/aligned-merged/chimera cluster counts, cluster size quantiles, and per-sample read retention table. |
| `assignments.tsv` | *(Optional, `--write-assignments`)* Per-read mapping (`read_id`, `sample`, `cluster_id`, or `unassigned` for reads in clusters dropped by `--min-cluster-size` or removed as chimeras). |

## CLI Parameters

Run `kuickklust --help` for the full CLI summary. All flags are named literally for the parameter they control:

### Input / Output
- `-i, --input <PATH>...` — One or more FASTQ/FASTA files or directories (conflicts with `--manifest`).
- `-m, --manifest <TSV>` — Tab-separated `sample_id<TAB>path` manifest (conflicts with `--input`).
- `-o, --output <DIR>` — Output directory.
- `--write-assignments` — Also write per-read assignments to `assignments.tsv`.

### Encoding
- `--preset <ont-sup|hifi>` *(default: `ont-sup`)* — Read-accuracy preset setting default `--min-similarity` (explicit `--min-similarity` overrides):
  - `ont-sup` (~99% accuracy, ONT R10.4.1 SUP Q≥15 — **default**): `min_similarity=0.65`
  - `hifi` (≥99.8% accuracy, PacBio HiFi / ONT Duplex / Q30+): `min_similarity=0.70`
- `--kmer-weight <5..=8>` *(default: `8`)* — Active bases per complementary disjoint-wildcard spaced seed (2 masks).
- `--rbf-bins <usize>` *(default: `2`)* — Number of Gaussian RBF centers across $[0, 1]$ (`1` disables positional encoding).
- `--rbf-sigma-scale <f32>` *(default: `0.8`)* — Gaussian bandwidth multiplier relative to bin spacing ($\sigma = \text{scale} / (B - 1)$).
- `--vector-dim <usize>` *(default: exact dense when `<= 8,192`, else auto `2048` CountSketch)* — CountSketch dimensionality reduction used uniformly on both CPU and GPU. Omitting `--vector-dim` uses exact dense RBF when `n_words * rbf_bins <= 8,192` and auto-selects `2048` CountSketch above that limit.
- `--min-df <u32>` *(default: `2`)* — Minimum total read count required for a $k$-mer word to receive non-zero IDF weight. Setting `>= 2` drops singleton ONT error $k$-mers before L2 normalization.
- `--idf-mode <dataset|dataset-sqrt|none>` *(default: `dataset-sqrt`)* — Inverse document frequency weighting scheme for $k$-mer words: `dataset` (read-weighted smoothed IDF), `dataset-sqrt` (square-root dampened IDF), or `none` (uniform term frequency with `--min-df` noise filtering).

### Graph & Clustering
- `-k, --neighbors <usize>` *(default: `20`)* — Number of approximate nearest neighbors queried per unique sequence in ANN search.
- `--min-similarity <f32>` *(preset default: `0.65` / `0.70`)* — Minimum cosine similarity required to retain an edge in the $k$-NN graph. Higher values tighten separation between closely related taxa; lower values tolerate higher sequencing error rates.
- `--resolution <f64>` *(default: `0.001`)* — Leiden CPM resolution $\gamma > 0$. Higher $\gamma$ enforces denser communities (finer strain/operon-level splitting); lower $\gamma$ produces broader species-level clusters.
- `--merge-identity <f32>` *(default: `0.995`)* — Post-POA greedy pairwise sequence alignment identity threshold (`0` disables, ignoring terminal overhangs and requiring ≥ 80% overlap). Preserves fine strain/sub-species resolution (~99.15% splits) on full-length V1–V9 16S; pass `0.99` for ~1–2 clusters/species or `0.985` for ultra-compact ~1 cluster/species OTUs while still separating *E. coli* vs *Salmonella*.
- `--chimera-min-score <f32>` *(default: `0.28`)* — Minimum UCHIME bimera score (`H`) to flag and remove a post-POA consensus cluster as a PCR chimera (`0` disables). Removed sequences are written to `chimeras.fasta` and their reads are excluded from `counts.tsv` (marked `unassigned` in `assignments.tsv`).
- `--min-cluster-size <usize>` *(default: `3`)* — Minimum **total reads** (not unique sequences) required to keep a cluster in final outputs.

### Representatives & Runtime
- `--processor <cpu|gpu|auto>` *(default: `cpu`)* — Hardware ANN backend: `cpu` (`USearch` dense HNSW with `NumKong` SIMD `f16` inner product), `gpu` (NVIDIA RAPIDS `cuVS` CAGRA / brute-force; requires `--features gpu` build), or `auto` (use GPU when compiled with `--features gpu` and a CUDA device is available, else CPU).
- `--rep-mode <poa|medoid>` *(default: `poa`)* — Build a SIMD POA consensus per cluster or select the single centroid-closest read.
- `--poa-reads <usize>` *(default: `30`)* — Maximum number of centroid-closest unique sequences fed into `spoars` per cluster.
- `-t, --threads <usize>` — Worker thread count (defaults to all logical cores).
- `--seed <u64>` *(default: `42`)* — Deterministic seed for CountSketch hashing and Leiden.

## How It Works

1. **Streaming ingest & lossless exact dereplication** — Reads one or more FASTQ/FASTA files (or an entire folder / sample manifest, plain or `.gz`/`.bz2`/`.xz`/`.zst`), tracks per-sample read counts and best quality scores, and collapses exact duplicate sequences via 128-bit XXH3 (preventing zero-distance cliques from starving $k$-NN neighborhoods on high-Q reads).
2. **Position-aware spaced Gaussian-RBF $k$-mers + block-wise CountSketch** — Extracts complementary spaced seeds, weights occurrences across $B$ unit-L2 Gaussian RBF positional centers across $[0, 1]$ via a precomputed lookup table, scales by smoothed IDF (`--idf-mode`, default `dataset-sqrt`, zeroing out words below `--min-df` so singleton ONT errors do not inflate L2 norms), and encodes each sequence as an L2-normalized dense vector (exact when `n_words * rbf_bins <= 8,192`, else block-wise CountSketch auto-defaulting to `2048`).
3. **Approximate $k$-NN graph (`USearch` CPU / `cuVS` GPU)** — Indexes L2-normalized dense vectors behind a pluggable `AnnIndex` trait (`--processor cpu|gpu|auto`: `USearch` HNSW with `NumKong` SIMD `f16` inner product on CPU; NVIDIA RAPIDS `cuVS` CAGRA / brute-force on GPU), queries top-$k$ neighbors per unique sequence, prunes edges below `--min-similarity`, and symmetrizes to an undirected weighted graph.
4. **Parallel CPM Leiden (`leiden-rs`)** — Clusters using the Constant Potts Model (avoiding Modularity's resolution limit so rare taxa are judged by the same local density bar regardless of dataset size).
5. **Representative consensus (`spoars`), post-POA alignment merge, de novo chimera removal, & count table** — Selects the top `--poa-reads` centroid-closest unique sequences per micro-cluster (preserving phased templates when exact read multiplicity already meets `--poa-reads`), runs parallel SIMD POA (`--rep-mode poa`) or single-read medoid selection (`--rep-mode medoid`), merges over-split representatives whose pairwise alignment identity meets `--merge-identity` (default `0.995`, prefiltered by k-mer centroid cosine), and removes post-POA PCR bimeras using abundance-skewed UCHIME scoring (`--chimera-min-score`, default `0.28`, writing removed sequences to `chimeras.fasta`).

## Benchmarking & Parameter Tuning

Scripts for generating GTDB r232 synthetic mocks, downloading real ONT/HiFi mock communities, calibrating `--merge-identity`, running CPU/GPU parameter grid sweeps (phylogenetic + `minimap2` evaluation), and benchmarking against VSEARCH and Emu are documented in [scripts/README.md](scripts/README.md).

## Contributing

Contributions to KuickKlust are welcome!

1. Fork the repository and create a branch (`git checkout -b feat/my-change`).
2. Install the dev environment and git hooks:
   ```bash
   pixi install -e dev
   pixi run -e dev pre-commit install --hook-type pre-commit --hook-type commit-msg
   ```
3. Run formatting, linting, and tests:
   ```bash
   cargo fmt --all -- --check
   cargo clippy --all-targets -- -D warnings
   cargo test --locked
   ```
4. Commit using [Conventional Commits](https://www.conventionalcommits.org/) (`feat: ...`, `fix: ...`) and open a Pull Request.

**CI & Releases:**
- Pull requests run Commitizen message checks, `cargo fmt`, `cargo clippy --all-targets -- -D warnings`, `cargo test --locked`, and `cargo audit`.
- Merges to `main` trigger [`release-plz`](https://release-plz.dev) to maintain Release PRs (`Cargo.toml`, `Cargo.lock`, `CHANGELOG.md`), publish to crates.io via Trusted Publishing, and build cross-platform CPU release binaries.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
