# GutMock Benchmarking & Parameter Tuning

This directory contains the scripts used to build the ZymoBIOMICS D6331 (GutMock) evaluation suite and sweep `kuickklust` parameters on CPU and GPU against a Raxtax reference database:

- [prepare_gutmock_benchmark.py](prepare_gutmock_benchmark.py) — Downloads D6331 references, builds the pure-Raxtax `gold_standard.tsv`, simulates Badread synthetic tiers, and downloads/trims real ONT R10.4.1 SUP replicates.
- [grid_search.py](grid_search.py) — Runs resumable CPU or GPU parameter sweeps across all prepared GutMock tiers, classifies cluster representatives with `raxtax`, scores accuracy/compactness against `gold_standard.tsv`, and generates summary tables and stacked species barplots.

Run all commands below from the repository root (`kuickklust/`). For general tool documentation, see [../README.md](../README.md).

## Environment Setup

Install the `test` Pixi environment (provides Python, `matplotlib`, `raxtax`, `badread`, `samtools`, `seqkit`, `seqtk`) and `primerpincer`, and compile the `kuickklust` release binary:

```bash
pixi install -e test
pixi run -e test install-primerpincer

# CPU-only binary
pixi run release

# Or GPU-enabled binary (supports both --processor cpu and --processor gpu)
pixi run -e gpu release-gpu
```

Both scripts require a prebuilt `raxtax` 16S reference database (passed via `-d / --raxtax-db`).

## 1. Prepare the GutMock Benchmark

Build the benchmark directory containing:
- `gold_standard.tsv` (pure `raxtax` species expectations derived from ZymoBIOMICS D6331 Table 1 16S abundances),
- Badread synthetic tiers (`synthetic/perfect_0pct`, `synthetic/sup_99pct` with `nanopore2023`, and `synthetic/hifi_998pct` with `pacbio2021`; 100k reads each),
- Real ONT R10.4.1 SUP replicates (`real_trimmed/rep{1..4}.fastq.gz`, streamed from `ont-open-data` and trimmed with `primerpincer`).

```bash
pixi run -e test python scripts/prepare_gutmock_benchmark.py \
  -o path/to/gutmock_benchmark \
  -d path/to/raxtax_db.bin \
  -t 24
```

## 2. Run Parameter Grid Search

Pass the `prepare_gutmock_benchmark.py` output directory to [grid_search.py](grid_search.py) to evaluate `kuickklust` across all four tiers (`sup_99pct`, `real_trimmed`, `hifi_998pct`, `perfect_0pct`). Both `--processor cpu` and `--processor gpu` operate in the exact same dense CountSketch space and run the same flat 36-point default grid per tier:

```bash
# CPU sweep (USearch -> <input>/grid_search/cpu/<tier>/)
pixi run -e test python scripts/grid_search.py \
  -i path/to/gutmock_benchmark \
  -d path/to/raxtax_db.bin \
  -t 32

# GPU sweep (cuVS -> <input>/grid_search/gpu/<tier>/)
pixi run -e test python scripts/grid_search.py \
  -i path/to/gutmock_benchmark \
  -d path/to/raxtax_db.bin \
  --processor gpu \
  -t 32
```

### Useful Options
- `-o, --out-dir <DIR>` — Custom output root (defaults to `<input>/grid_search/<processor>`).
- `--binary <PATH>` — Path to the `kuickklust` binary (defaults to `target/release/kuickklust`).
- `--min-species-conf <FLOAT>` — Minimum Raxtax species confidence threshold (default: `0.5`).
- `--force` — Re-run grid points even if outputs already exist (by default, existing completed grid points are reused so interrupted sweeps resume cleanly).

## Default Parameter Grid (36 Points / Tier)

Shared by both CPU and GPU sweeps; any axis can be overridden on the CLI with one or more space-separated values:

| Axis | Flag | Default Values |
|---|---|---|
| $k$-mer weight | `--kmer-weights` | `8` |
| RBF positional bins | `--rbf-bins` | `2 4` |
| CountSketch dim | `--vector-dims` | `2048` |
| Min cosine similarity | `--min-similarities` | `0.60 0.65 0.70` |
| CPM Leiden resolution | `--resolutions` | `0.0003 0.001` |
| Post-POA merge identity | `--merge-identities` | `0.985 0.99 0.995` |
| Post-POA chimera min score | `--chimera-min-scores` | `0.28` |

## Outputs & Ranking

Written under `-o / --out-dir` (default: `<input>/grid_search/<processor>/<tier>/`):

- **Per grid point (`<out_dir>/<tier>/<tag>/`):**
  - Standard `kuickklust` outputs (`representatives.fasta`, `chimeras.fasta`, `counts.tsv`, `kuickklust.log`)
  - Raw `raxtax/raxtax.tsv` and parsed `cluster_taxonomy.tsv`
  - `species_counts.tsv` (`species × sample` abundance matrix)
  - `species_barplot.png` (per-sample stacked barplot with leftmost `Expected (Gold)` column)
- **Per tier (`<out_dir>/<tier>/`):**
  - `grid_summary.tsv` (unsorted grid results)
  - `grid_ranked.tsv` (ranked using pure `raxtax` species from `gold_standard.tsv` and clustered-read-normalized Bray-Curtis: applies `< 0.5%` false-positive and `≥ 85%` read-capture guardrails and maximizes taxa recall, then ranks by normalized Bray-Curtis + cluster compactness on synthetic tiers, or false positives + compactness + capture on `real_trimmed`)
  - `grid_species_barplot.png` (cross-grid pooled species stacked barplot annotated with `clusters/species` and Bray-Curtis)
