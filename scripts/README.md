# Benchmarking, Calibration & Data Generation Scripts

Five dataset-agnostic scripts backed by official GTDB r232 web downloads (no local `transplicon` dependency) and declarative `plotnine` charts, sharing one common library (`bench_lib.py`):

- [generate_mock_data.py](generate_mock_data.py) — Generates standalone GTDB r232 synthetic 16S mock datasets (`sup` / `hifi`) with configurable `--n-species`, `--profile` (`uniform`, `lognormal`, `dominant`), `--n-samples`, and `--sister-pairs`, taking GTDB species names directly as ground truth.
- [download_real_data.py](download_real_data.py) — Downloads and trims 3 real biological mock communities (**ONT R10.4.1 SUP ZymoBIOMICS D6331 GutMock**, **ONT R10.4.1 SUP ZymoBIOMICS D6305 Even** [`PRJNA925180`], and **PacBio HiFi Kinnex-16S Revio ATCC MSA-1003**) with uniform whole-genome **GTDB-Tk v2.9.0 (R232)** ground truth.
- [calibrate_gtdb.py](calibrate_gtdb.py) — Calibrates `--merge-identity` via exact V1–V9 pairwise alignment (`spoars`) across official GTDB r232 intra-species vs. nearest-sister inter-species 16S operons using `examples/calibrate_pairs.rs`.
- [grid_search.py](grid_search.py) — Resumable dataset-agnostic KuickKlust parameter sweep with shared Axis-1 phylogenetic evaluation (`MAFFT` + `FastTree`: Weighted/Unweighted UniFrac, patristic distance, MSA consensus identity) and `minimap2` classification against GTDB r232 Emu DB + `plotnine` charts.
- [benchmark_tools.py](benchmark_tools.py) — Dataset-agnostic Axis 1 phylogenetic sequence-level evaluation (`MAFFT` + `FastTree`: Weighted/Unweighted UniFrac, Faith's $\Delta\text{PD}$, patristic distance, MSA consensus identity) and Axis 2 3-way matched-aligner species comparison (`KuickKlust + minimap2` vs. `VSEARCH 97%/99% + minimap2` vs. `Emu`).

All generated mock and real datasets follow one uniform folder layout:

```text
<dataset_dir>/
  dataset_meta.json          # name, kind (mock|real), error_profile (sup|hifi), n_samples
  reads/*.fastq.gz           # 1 sample or N replicates
  gold_standard.tsv          # species, genus, expected_pct, n_operons (optional)
  ref/trimmed_operons.fasta  # V1-V9 trimmed true operons (optional; enables Axis 1 phylogeny)
  ref/operon_dups.tsv        # operon weights (optional)
```

Run all commands below from the repository root (`kuickklust/`).

## Environment Setup

```bash
pixi install -e bench
pixi run -e bench install-primerpincer

# CPU-only binary
pixi run release

# Or GPU-enabled binary (supports --processor cpu and --processor gpu)
pixi run -e gpu release-gpu

# Global GTDB-Tk v2.9.0 + R232 reference data (for whole-genome truth in download_real_data.py)
pixi global install --channel conda-forge --channel bioconda gtdbtk=2.9.0
mkdir -p /home/maurice/sata_storage/databases/gtdbtk_r232
curl -fSL -C - \
  https://data.ace.uq.edu.au/public/gtdb/data/releases/release232/232.0/auxillary_files/gtdbtk_package/full_package/gtdbtk_r232_data.tar.gz \
  -o /home/maurice/sata_storage/databases/gtdbtk_r232/gtdbtk_r232_data.tar.gz
tar -xzf /home/maurice/sata_storage/databases/gtdbtk_r232/gtdbtk_r232_data.tar.gz \
  -C /home/maurice/sata_storage/databases/gtdbtk_r232 --strip-components=1
export GTDBTK_DATA_PATH="/home/maurice/sata_storage/databases/gtdbtk_r232"
gtdbtk check_install
```

---

## 1. Generate GTDB r232 Synthetic Mock Datasets

Downloads official GTDB r232 (`bac120_metadata_r232.tsv.gz` + `ssu_all_r232.fna.gz`) directly into `<out-dir>/gtdb_r232/` on demand (reusing them across multiple runs sharing `-o`):

```bash
# 30-species log-normal mock (sup + hifi, 50k reads/sample)
pixi run -e bench python scripts/generate_mock_data.py \
  -o /home/maurice/projects/kuickklust/datasets/mocks \
  --n-species 30 --profile lognormal --sister-pairs 4 \
  --error-profiles sup hifi --reads-per-sample 50000 -t 32

# 20-species 80%-dominant taxon stress test (4 replicates x 50k reads)
pixi run -e bench python scripts/generate_mock_data.py \
  -o /home/maurice/projects/kuickklust/datasets/mocks \
  --n-species 20 --profile dominant --dominant-frac 0.80 \
  --n-samples 4 --reads-per-sample 50000 -t 32
```

## 2. Download Real Mock Datasets

Downloads and classifies constituent reference genomes via **GTDB-Tk v2.9.0 (R232)** (zero GTDB metadata/SSU download) for **ONT R10.4.1 SUP ZymoBIOMICS D6331 GutMock** (`gutmock_ont`, 4 reps), **ONT R10.4.1 SUP ZymoBIOMICS D6305 Even** (`zymo_d6305_ont`, `PRJNA925180`, 3 reps), and **PacBio HiFi Kinnex-16S Revio ATCC MSA-1003** (`atcc_msa1003_hifi`, 20 verified RefSeq strains, 4 reps):

```bash
pixi run -e bench python scripts/download_real_data.py \
  --dataset all \
  -o /home/maurice/projects/kuickklust/datasets/real \
  --max-reads-per-rep 50000 \
  -t 32
```

## 3. GTDB r232 Merge-Identity Calibration

Calibrates `--merge-identity` by comparing exact V1–V9 pairwise alignment identities of intra-species operon pairs against nearest-sister inter-species operon pairs across GTDB r232, writing `merge_identity_curve.tsv`, `merge_identity_summary.tsv`, and `merge_identity_calibration.png`:

```bash
# Build GPU-enabled calibration helper (or drop `-e gpu --features gpu` for CPU)
pixi run -e gpu cargo build --release --features gpu --example calibrate_pairs

pixi run -e bench python scripts/calibrate_gtdb.py \
  -o /home/maurice/projects/kuickklust/gtdb_calibration \
  --processor gpu \
  -t 32
```

## 4. Parameter Grid Sweep

Default 15-point sweep per dataset combining shared Axis-1 phylogenetic evaluation (ranked primarily by `weighted_unifrac` whenever `ref/trimmed_operons.fasta` is present) with `minimap2` species classification against `--emu-db`: `--idf-modes dataset-sqrt`, `--kmer-weights 8`, `--rbf-bins 2`, `--min-similarities 0.65 0.70 0.75 0.80 0.85`, `--resolutions 0.0003 0.001 0.003`, `--merge-identities 0.995`.

```bash
pixi run -e bench python scripts/grid_search.py \
  --datasets \
    /home/maurice/projects/kuickklust/datasets/mocks/gtdb_lognormal_30sp_sup \
    /home/maurice/projects/kuickklust/datasets/mocks/gtdb_lognormal_30sp_hifi \
    /home/maurice/projects/kuickklust/datasets/mocks/gtdb_dominant_20sp_sup \
    /home/maurice/projects/kuickklust/datasets/mocks/gtdb_dominant_20sp_hifi \
    /home/maurice/projects/kuickklust/datasets/real/gutmock_ont \
    /home/maurice/projects/kuickklust/datasets/real/zymo_d6305_ont \
    /home/maurice/projects/kuickklust/datasets/real/atcc_msa1003_hifi \
  --emu-db /home/maurice/sata_storage/databases/emu_16s/ssu_all_r232_full_emu_db \
  -o /home/maurice/projects/kuickklust/grid_search/gpu \
  --processor gpu \
  -t 32
```

Outputs per dataset: `grid_summary.tsv`, `grid_ranked.tsv`, `grid_phylo_summary.png`, `grid_species_barplot.png`, and `phylo/` (joint MAFFT + FastTree phylogeny).

## 5. Tool Benchmarking (KuickKlust vs. VSEARCH vs. Emu)

```bash
pixi run -e bench python scripts/benchmark_tools.py \
  --datasets \
    /home/maurice/projects/kuickklust/datasets/mocks/gtdb_lognormal_30sp_sup \
    /home/maurice/projects/kuickklust/datasets/mocks/gtdb_lognormal_30sp_hifi \
    /home/maurice/projects/kuickklust/datasets/mocks/gtdb_dominant_20sp_sup \
    /home/maurice/projects/kuickklust/datasets/mocks/gtdb_dominant_20sp_hifi \
    /home/maurice/projects/kuickklust/datasets/real/gutmock_ont \
    /home/maurice/projects/kuickklust/datasets/real/zymo_d6305_ont \
    /home/maurice/projects/kuickklust/datasets/real/atcc_msa1003_hifi \
  --emu-db /home/maurice/sata_storage/databases/emu_16s/ssu_all_r232_full_emu_db \
  -o /home/maurice/projects/kuickklust/benchmark_3way/gpu \
  --processor gpu \
  -t 32
```

Outputs written to `-o`: `phylo_clustering_summary.tsv`, `species_3way_summary.tsv`, `per_species_abundance.tsv` (flushed incrementally after each dataset), plus `plotnine` figures (`fig1_phylo_sequence_eval.png`, `fig2_species_3way_eval.png`, `fig3_joint_phylogeny.png`, `composition_<dataset>.png`).

## Verification Tests

```bash
pixi run -e bench python -m unittest discover -s scripts -p "test_benchmarks.py" -v
```
