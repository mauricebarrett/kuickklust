#!/usr/bin/env python3
"""Download and prepare 3 real biological 16S mock datasets with GTDB-Tk v2.9.0 (R232) whole-genome truth."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import shutil
import subprocess
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_lib import (  # noqa: E402
    FWD_PRIMER,
    REV_PRIMER,
    download_url,
    is_clean_dna,
    iter_fasta,
    normalize_taxon,
    open_text,
    trim_operons_cutadapt,
)

# ---------------------------------------------------------------------------
# Dataset 1: ZymoBIOMICS D6331 GutMock (ONT R10.4.1 SUP v5.2.0, SQK-MAB114.24)
# ---------------------------------------------------------------------------
D6331_URL = "https://s3.amazonaws.com/zymo-files/BioPool/D6331.refseq.zip"
GUTMOCK_REAL_BAMS: dict[str, str] = {
    "rep1": "https://ont-open-data.s3.amazonaws.com/zymo_16s_2025.09/basecalls/GutMock/MAB114/sup/rep1/FBB38036_bam_pass_674d971e_5417eff2_0.bam",
    "rep2": "https://ont-open-data.s3.amazonaws.com/zymo_16s_2025.09/basecalls/GutMock/MAB114/sup/rep2/FBB38036_bam_pass_674d971e_5417eff2_0.bam",
    "rep3": "https://ont-open-data.s3.amazonaws.com/zymo_16s_2025.09/basecalls/GutMock/MAB114/sup/rep3/FBC30060_bam_pass_ca957908_9759ccf5_0.bam",
    "rep4": "https://ont-open-data.s3.amazonaws.com/zymo_16s_2025.09/basecalls/GutMock/MAB114/sup/rep4/FBC30060_bam_pass_ca957908_9759ccf5_0.bam",
}
# (strain_id, genome_relpath, rna_relpath, table1_16s_pct) — 19 prokaryotic strains (excludes 2 yeasts).
D6331_STRAINS: list[tuple[str, str, str, float]] = [
    ("Faecalibacterium_prausnitzii", "genomes/Faecalibacterium_prausnitzii.fasta", "ssrRNAs/Faecalibacterium_prausnitzii_16S.fasta", 17.63),
    ("Veillonella_rogosae", "genomes/Veillonella_rogosae.fasta", "ssrRNAs/Veillonella_rogosae_16S.fasta", 15.87),
    ("Roseburia_hominis", "genomes/Roseburia_hominis.fasta", "ssrRNAs/Roseburia_hominis_16S.fasta", 9.89),
    ("Bacteroides_fragilis", "genomes/Bacteroides_fragilis.fasta", "ssrRNAs/Bacteroides_fragilis_16S.fasta", 9.94),
    ("Escherichia_coli_JM109", "genomes/Escherichia_coli_JM109.fasta", "ssrRNAs/Escherichia_coli_JM109_16S.fasta", 2.53),
    ("Escherichia_coli_B3008", "genomes/Escherichia_coli_B3008.fasta", "ssrRNAs/Escherichia_coli_B-3008_16S.fasta", 2.53),
    ("Escherichia_coli_B2207", "genomes/Escherichia_coli_b2207.fasta", "ssrRNAs/Escherichia_oli_B-2207_16S.fasta", 2.29),
    ("Escherichia_coli_B766", "genomes/Escherichia_coli_B766.fasta", "ssrRNAs/Escherichia_coli_B-766_16S.fasta", 2.31),
    ("Escherichia_coli_B1109", "genomes/Escherichia_coli_B1109.fasta", "ssrRNAs/Escherichia_coli_B-1109_16S.fasta", 2.46),
    ("Prevotella_corporis", "genomes/Prevotella_corporis.fasta", "ssrRNAs/Prevotella_corporis.fasta", 4.98),
    ("Bifidobacterium_adolescentis", "genomes/Bifidobacterium_adolescentis.fasta", "ssrRNAs/Bifidobacterium adolescentis_16S.fasta", 8.78),
    ("Fusobacterium_nucleatum", "genomes/Fusobacterium_nucleatum.fasta", "ssrRNAs/Fusobacterium nucleatum_16S.fasta", 7.49),
    ("Lactobacillus_fermentum", "genomes/Lactobacillus_fermentum.fasta", "ssrRNAs/Lactobacillus_fermentum_16S.fasta", 9.63),
    ("Clostridioides_difficile", "genomes/Clostridioides_difficile.fasta", "ssrRNAs/Clostridioides_difficile_16S.fasta", 2.62),
    ("Akkermansia_muciniphila", "genomes/Akkermansia_muciniphila.fasta", "ssrRNAs/Akkermansia_muciniphila_16S.fasta", 0.97),
    ("Methanobrevibacter_smithii", "genomes/Methanobrevibacter_smithii.fasta", "ssrRNAs/Methanobrevibacter_smithii_16S.fasta", 0.066),
    ("Salmonella_enterica", "genomes/Salmonella_enterica.fasta", "ssrRNAs/Salmonella_enterica_16S.fasta", 0.009),
    ("Enterococcus_faecalis", "genomes/Enterococcus_faecalis.fasta", "ssrRNAs/Enterococcus_faecalis_16S.fasta", 0.0009),
    ("Clostridium_perfringens", "genomes/Clostridium_perfringens.fasta", "ssrRNAs/Clostridium_perfringens_16S.fasta", 0.0002),
]

# ---------------------------------------------------------------------------
# Dataset 2: Unspiked ZymoBIOMICS D6305 Even (ONT R10.4.1 SUP, PRJNA925180)
# Zhang et al. (2023), Appl. Environ. Microbiol. (already 27F/1492R-trimmed & 5'->3' oriented)
# ---------------------------------------------------------------------------
D6305_URL = "https://s3.amazonaws.com/zymo-files/BioPool/ZymoBIOMICS.STD.refseq.v2.zip"
D6305_FASTQS: dict[str, str] = {
    "rep1": "http://ftp.sra.ebi.ac.uk/vol1/fastq/SRR231/015/SRR23176515/SRR23176515_1.fastq.gz",
    "rep2": "http://ftp.sra.ebi.ac.uk/vol1/fastq/SRR231/014/SRR23176514/SRR23176514_1.fastq.gz",
    "rep3": "http://ftp.sra.ebi.ac.uk/vol1/fastq/SRR231/012/SRR23176512/SRR23176512_1.fastq.gz",
}
# (strain_id, genome_relpath, rna_relpath, table1_16s_pct) — 8 bacterial strains (excludes 2 yeasts).
D6305_STRAINS: list[tuple[str, str, str, float]] = [
    ("Lactobacillus_fermentum", "Genomes/Lactobacillus_fermentum_complete_genome.fasta", "ssrRNAs/Lactobacillus_fermentum_16S_230307.fasta", 18.4),
    ("Bacillus_subtilis", "Genomes/Bacillus_subtilis_complete_genome.fasta", "ssrRNAs/Bacillus_subtilis_16S_170923.fasta", 17.4),
    ("Staphylococcus_aureus", "Genomes/Staphylococcus_aureus_complete_genome.fasta", "ssrRNAs/Staphylococcus_aureus_16S_170923.fasta", 15.5),
    ("Listeria_monocytogenes", "Genomes/Listeria_monocytogenes_complete_genome.fasta", "ssrRNAs/Listeria_monocytogenes_16S_170923.fasta", 14.1),
    ("Salmonella_enterica", "Genomes/Salmonella_enterica_complete_genome.fasta", "ssrRNAs/Salmonella_enterica_16S_170923.fasta", 10.4),
    ("Escherichia_coli", "Genomes/Escherichia_coli_complete_genome.fasta", "ssrRNAs/Escherichia_coli_16S_170923.fasta", 10.1),
    ("Enterococcus_faecalis", "Genomes/Enterococcus_faecalis_complete_genome.fasta", "ssrRNAs/Enterococcus_faecalis_16S_170923.fasta", 9.9),
    ("Pseudomonas_aeruginosa", "Genomes/Pseudomonas_aeruginosa_complete_genome.fasta", "ssrRNAs/Pseudomonas_aeruginosa_16S_170923.fasta", 4.2),
]

# ---------------------------------------------------------------------------
# Dataset 3: ATCC MSA-1003 20-Strain Staggered Mix (PacBio Kinnex-16S Revio)
# ---------------------------------------------------------------------------
_PACBIO_MSA1003_BASE = "https://downloads.pacbcloud.com/public/dataset/Kinnex-16S/DATA-ATCC-MSA1003-96plex-Revio/3-Demux/bcM0001/fastq_files"
ATCC_MSA1003_FASTQS: dict[str, str] = {
    "rep1": f"{_PACBIO_MSA1003_BASE}/m84028_231022_011753_s3.Kinnex16S_Fwd_01--Kinnex16S_Rev_13.hifi_reads.fastq.gz",
    "rep2": f"{_PACBIO_MSA1003_BASE}/m84028_231022_011753_s3.Kinnex16S_Fwd_01--Kinnex16S_Rev_14.hifi_reads.fastq.gz",
    "rep3": f"{_PACBIO_MSA1003_BASE}/m84028_231022_011753_s3.Kinnex16S_Fwd_01--Kinnex16S_Rev_15.hifi_reads.fastq.gz",
    "rep4": f"{_PACBIO_MSA1003_BASE}/m84028_231022_011753_s3.Kinnex16S_Fwd_01--Kinnex16S_Rev_16.hifi_reads.fastq.gz",
}
# (atcc_id, gcf_acc, asm_name, genome_copy_pct, true_16s_copies) — 20 verified RefSeq assemblies (4 tiers x 5 = 100.0%).
ATCC_MSA1003_STRAINS: list[tuple[str, str, str, float, int]] = [
    ("ATCC 700926", "GCF_000005845.2", "ASM584v2", 18.0, 7),
    ("ATCC 33277", "GCF_000010505.1", "ASM1050v1", 18.0, 4),
    ("ATCC 17029", "GCF_000015985.1", "ASM1598v1", 18.0, 4),
    ("ATCC 12228", "GCF_000007645.1", "ASM764v1", 18.0, 5),
    ("ATCC 700610", "GCF_000007465.2", "ASM746v2", 18.0, 5),
    ("ATCC 10987", "GCF_000008005.1", "ASM800v1", 1.8, 12),
    ("ATCC 35702", "GCF_000016965.1", "ASM1696v1", 1.8, 14),
    ("ATCC 9027", "GCF_001294675.1", "ASM129467v1", 1.8, 4),
    ("ATCC BAA-1556", "GCF_000013465.1", "ASM1346v1", 1.8, 5),
    ("ATCC BAA-611", "GCF_000007265.1", "ASM726v1", 1.8, 7),
    ("ATCC 17978", "GCF_004794235.2", "ASM479423v2", 0.18, 6),
    ("ATCC 11828", "GCF_000231215.1", "ASM23121v1", 0.18, 2),
    ("ATCC 700392", "GCF_000008525.1", "ASM852v1", 0.18, 2),
    ("ATCC 33323", "GCF_000014425.1", "ASM1442v1", 0.18, 6),
    ("ATCC BAA-335", "GCF_000008805.1", "ASM880v1", 0.18, 4),
    ("ATCC 8482", "GCF_000012825.1", "ASM1282v1", 0.02, 7),
    ("ATCC 15703", "GCF_000010425.1", "ASM1042v1", 0.02, 5),
    ("ATCC BAA-816", "GCF_000008565.1", "ASM856v1", 0.02, 3),
    ("ATCC 47077", "GCF_000172575.2", "ASM17257v2", 0.02, 4),
    ("ATCC 17982", "GCF_000154225.1", "ASM15422v1", 0.02, 2),
]


# ---------------------------------------------------------------------------
# Shared GTDB-Tk v2.9.0 whole-genome classifier & RefSeq/Zymo helpers
# ---------------------------------------------------------------------------

def parse_gtdbtk_summaries(gtdbtk_dir: Path) -> dict[str, tuple[str, str]]:
    """Parse GTDB-Tk bac120 + ar53 summary TSVs -> user_genome: (species, genus)."""
    labels: dict[str, tuple[str, str]] = {}
    candidates = [
        gtdbtk_dir / "gtdbtk.bac120.summary.tsv",
        gtdbtk_dir / "gtdbtk.ar53.summary.tsv",
        gtdbtk_dir / "classify" / "gtdbtk.bac120.summary.tsv",
        gtdbtk_dir / "classify" / "gtdbtk.ar53.summary.tsv",
    ]
    seen_real: set[Path] = set()
    for p in candidates:
        if not p.exists():
            continue
        rp = p.resolve()
        if rp in seen_real:
            continue
        seen_real.add(rp)
        with p.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                gid = (row.get("user_genome") or "").strip()
                cls = (row.get("classification") or "").strip()
                if not gid or not cls or cls == "Unclassified":
                    continue
                tax = dict(tok.strip().split("__", 1) for tok in cls.split(";") if "__" in tok)
                sp = normalize_taxon(tax.get("s", ""))
                genus = normalize_taxon(tax.get("g", "")) or "Unassigned"
                if sp:
                    labels[gid] = (sp, genus)
    return labels


def classify_genomes_gtdbtk(
    genomes_dir: Path,
    out_dir: Path,
    *,
    expected_ids: list[str],
    extension: str,
    gtdbtk_bin: str,
    gplace_max_memory: str,
    threads: int,
    force: bool,
) -> dict[str, tuple[str, str]]:
    """Run GTDB-Tk v2.9.0 `classify_wf` on staged prokaryotic genomes and return whole-genome GTDB labels."""
    if not force:
        cached = parse_gtdbtk_summaries(out_dir)
        if expected_ids and all(gid in cached for gid in expected_ids):
            print(f"[gtdbtk] Reusing cached classifications in {out_dir} ({len(expected_ids)} genomes)", flush=True)
            return cached

    if not shutil.which(gtdbtk_bin):
        raise RuntimeError(
            f"GTDB-Tk binary '{gtdbtk_bin}' not found on PATH. Install globally with:\n"
            "  pixi global install --channel conda-forge --channel bioconda gtdbtk=2.9.0"
        )
    data_path = os.environ.get("GTDBTK_DATA_PATH", "").strip()
    if not data_path or not Path(data_path).is_dir():
        raise RuntimeError(
            "GTDBTK_DATA_PATH is not set to a valid GTDB-Tk R232 reference directory. "
            "See scripts/README.md (Environment Setup) for download and export instructions."
        )

    if force and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[gtdbtk] Classifying {len(expected_ids)} genomes in {genomes_dir} (gplace_max_memory={gplace_max_memory}) ...", flush=True)
    subprocess.run(
        [
            gtdbtk_bin, "classify_wf",
            "--genome_dir", str(genomes_dir),
            "--out_dir", str(out_dir),
            "--extension", extension,
            "--gplace_max_memory", gplace_max_memory,
            "--cpus", str(threads),
        ],
        check=True,
    )
    labels = parse_gtdbtk_summaries(out_dir)
    missing = [gid for gid in expected_ids if gid not in labels]
    if missing:
        raise RuntimeError(f"GTDB-Tk failed to assign species-level taxonomy for: {missing}")
    return labels


def refseq_ftp_base(gcf_acc: str, asm_name: str) -> str:
    digits = gcf_acc.split("_", 1)[1].split(".", 1)[0]
    return f"https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/{digits[0:3]}/{digits[3:6]}/{digits[6:9]}/{gcf_acc}_{asm_name}/{gcf_acc}_{asm_name}"


def extract_16s_from_refseq_rna(rna_path: Path) -> list[str]:
    """Extract clean 16S rRNA gene sequences from an NCBI RefSeq `*_rna_from_genomic.fna(.gz)` file."""
    seqs: list[str] = []
    keep = False
    chunks: list[str] = []

    def flush() -> None:
        if keep and chunks:
            s = "".join(chunks).upper()
            if is_clean_dna(s, min_len=1200, max_len=2500):
                seqs.append(s)

    with open_text(rna_path) as fh:
        for line in fh:
            if line.startswith(">"):
                flush()
                keep = "[product=16S ribosomal RNA]" in line
                chunks = []
            elif keep:
                chunks.append(line.strip())
        flush()
    return seqs


def _read_zymo_fasta_quirks(path: Path) -> list[str]:
    """Read a Zymo ssrRNA FASTA normalizing CR/LF and inline `>hdr SEQ` formatting quirks."""
    text = path.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
    seqs: list[str] = []
    cur: list[str] | None = None
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        if ln.startswith(">"):
            if cur:
                seqs.append("".join(cur).upper())
            parts = ln[1:].split()
            cur = [parts[1]] if len(parts) == 2 and set(parts[1].upper()) <= set("ACGTN") else []
        elif cur is not None:
            cur.append(ln)
    if cur:
        seqs.append("".join(cur).upper())
    return [s for s in seqs if s]


def write_weighted_operons_and_gold(
    *,
    strain_weights: dict[str, float],
    strain_operons: dict[str, list[tuple[str, str]]],
    strain_tax: dict[str, tuple[str, str]],
    operons_fa: Path,
    dups_tsv: Path,
    gold_tsv: Path,
) -> tuple[int, int]:
    """Write deduplicated `trimmed_operons.fasta`, weighted `operon_dups.tsv`, and GTDB-Tk `gold_standard.tsv`."""
    surviving = {sid: w for sid, w in strain_weights.items() if w > 0.0 and strain_operons.get(sid)}
    if not surviving:
        raise RuntimeError("No reference operons survived V1-V9 primer trimming")
    tot_w = sum(surviving.values())

    # Deduplicate exact identical trimmed operon sequences while preserving exact relative weights.
    seq_to_entry: dict[str, list[object]] = {}
    sp_agg: dict[str, list[object]] = {}
    sp_unique_seqs: dict[str, set[str]] = defaultdict(set)

    for sid, w in surviving.items():
        norm_pct = 100.0 * w / tot_w
        ops = strain_operons[sid]
        sp, genus = strain_tax[sid]
        if sp not in sp_agg:
            sp_agg[sp] = [genus, norm_pct]
        else:
            sp_agg[sp][1] = float(sp_agg[sp][1]) + norm_pct  # type: ignore[arg-type]

        per_op_frac = (w / tot_w) / len(ops)
        for oid, seq in ops:
            sp_unique_seqs[sp].add(seq)
            if seq not in seq_to_entry:
                seq_to_entry[seq] = [oid, per_op_frac]
            else:
                seq_to_entry[seq][1] = float(seq_to_entry[seq][1]) + per_op_frac  # type: ignore[arg-type]

    ranked_ops = sorted(seq_to_entry.items(), key=lambda kv: (-float(kv[1][1]), str(kv[1][0])))  # type: ignore[arg-type]
    with operons_fa.open("w", encoding="utf-8") as ofa, dups_tsv.open("w", encoding="utf-8") as df:
        for seq, (oid, frac) in ranked_ops:
            ofa.write(f">{oid}\n{seq}\n")
            df.write(f"{max(1, int(round(100_000 * float(frac))))}\t{oid}\n")  # type: ignore[arg-type]

    with gold_tsv.open("w", encoding="utf-8", newline="") as gf:
        wtr = csv.writer(gf, delimiter="\t")
        wtr.writerow(["species", "genus", "expected_pct", "n_operons"])
        for sp, (genus, pct) in sorted(sp_agg.items(), key=lambda kv: (-float(kv[1][1]), kv[0])):  # type: ignore[arg-type]
            wtr.writerow([sp, genus, f"{float(pct):.6f}", len(sp_unique_seqs[sp])])
    return len(sp_agg), len(ranked_ops)


def _cap_reads(src_fq: Path, dst_fq: Path, max_reads: int, seed: int) -> None:
    if max_reads <= 0:
        src_fq.replace(dst_fq)
        return
    n_reads = int(subprocess.check_output(["bash", "-c", f"gzip -dc {shlex.quote(str(src_fq))} | awk 'END{{print NR/4}}'"], text=True).strip() or "0")
    if n_reads <= max_reads:
        src_fq.replace(dst_fq)
        return
    subprocess.run(
        ["bash", "-o", "pipefail", "-c", f"seqtk sample -s {seed} {shlex.quote(str(src_fq))} {max_reads} | gzip -1 > {shlex.quote(str(dst_fq))}"],
        check=True,
    )
    src_fq.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Shared Zymo reference builder (D6331 GutMock & D6305 Even)
# ---------------------------------------------------------------------------

def _prepare_zymo_reference(
    *,
    tag: str,
    ds_dir: Path,
    zip_url: str,
    zip_name: str,
    extracted_subdir: str,
    strains: list[tuple[str, str, str, float]],
    gtdbtk_bin: str,
    gplace_max_memory: str,
    threads: int,
    force: bool,
) -> None:
    ref_dir = ds_dir / "ref"
    ref_dir.mkdir(parents=True, exist_ok=True)
    operons_fa = ref_dir / "trimmed_operons.fasta"
    dups_tsv = ref_dir / "operon_dups.tsv"
    gold_tsv = ds_dir / "gold_standard.tsv"
    if not force and operons_fa.exists() and dups_tsv.exists() and gold_tsv.exists():
        print(f"[{tag}] Reusing prepared reference & gold_standard.tsv in {ds_dir}", flush=True)
        return

    zip_path = ref_dir / zip_name
    download_url(zip_url, zip_path)
    extracted = ref_dir / extracted_subdir
    if not extracted.exists():
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(ref_dir)

    genomes_dir = ref_dir / "genomes"
    genomes_dir.mkdir(parents=True, exist_ok=True)
    raw_fa = ref_dir / "_untrimmed_operons.fasta"
    trimmed_fq = ref_dir / "_trimmed_operons.fastq"

    strain_weights: dict[str, float] = {}
    with raw_fa.open("w", encoding="utf-8") as dst:
        for sid, g_rel, rna_rel, pct in strains:
            src_g = extracted / g_rel
            src_rna = extracted / rna_rel
            if not src_g.exists() or not src_rna.exists():
                raise FileNotFoundError(f"[{tag}] Missing expected Zymo file: {src_g} or {src_rna}")
            dst_g = genomes_dir / f"{sid}.fasta"
            if not dst_g.exists():
                shutil.copy2(src_g, dst_g)
            strain_weights[sid] = pct
            for op_i, seq in enumerate(_read_zymo_fasta_quirks(src_rna), start=1):
                dst.write(f">{sid}__op{op_i}\n{seq}\n")

    strain_tax = classify_genomes_gtdbtk(
        genomes_dir,
        ref_dir / "gtdbtk",
        expected_ids=[s[0] for s in strains],
        extension=".fasta",
        gtdbtk_bin=gtdbtk_bin,
        gplace_max_memory=gplace_max_memory,
        threads=threads,
        force=force,
    )

    trim_cmd = (
        f"seqtk seq -F I {shlex.quote(str(raw_fa))} "
        f"| primerpincer -i - -o {shlex.quote(str(trimmed_fq))} "
        f"-f {FWD_PRIMER} -r {REV_PRIMER} -e 0.15 -O 6 -w 200 -m 1300 -M 1600 -Q -t {threads}"
    )
    subprocess.run(["bash", "-o", "pipefail", "-c", trim_cmd], check=True)

    strain_ops: dict[str, list[tuple[str, str]]] = defaultdict(list)
    with trimmed_fq.open("r", encoding="utf-8") as fh:
        while h := fh.readline():
            seq = fh.readline().strip().upper()
            fh.readline()
            fh.readline()
            oid = h[1:].split()[0]
            sid = oid.split("__op", 1)[0]
            strain_ops[sid].append((oid, seq))
    raw_fa.unlink(missing_ok=True)
    trimmed_fq.unlink(missing_ok=True)

    n_sp, n_ops = write_weighted_operons_and_gold(
        strain_weights=strain_weights,
        strain_operons=strain_ops,
        strain_tax=strain_tax,
        operons_fa=operons_fa,
        dups_tsv=dups_tsv,
        gold_tsv=gold_tsv,
    )
    print(f"[{tag}] Wrote {n_sp} GTDB-Tk R232 species ({n_ops} unique operons) -> {gold_tsv}", flush=True)


# ---------------------------------------------------------------------------
# Dataset builders
# ---------------------------------------------------------------------------

def prepare_gutmock_ont(
    out_dir: Path,
    *,
    gtdbtk_bin: str,
    gplace_max_memory: str,
    max_reads_per_rep: int,
    threads: int,
    seed: int,
    force: bool,
) -> None:
    ds_dir = out_dir / "gutmock_ont"
    reads_dir = ds_dir / "reads"
    reads_dir.mkdir(parents=True, exist_ok=True)

    _prepare_zymo_reference(
        tag="gutmock_ont",
        ds_dir=ds_dir,
        zip_url=D6331_URL,
        zip_name="D6331.refseq.zip",
        extracted_subdir="D6331.refseq",
        strains=D6331_STRAINS,
        gtdbtk_bin=gtdbtk_bin,
        gplace_max_memory=gplace_max_memory,
        threads=threads,
        force=force,
    )

    for rep, url in GUTMOCK_REAL_BAMS.items():
        out_fq = reads_dir / f"{rep}.fastq.gz"
        if not force and out_fq.exists():
            print(f"[gutmock_ont] Reusing {out_fq}", flush=True)
            continue
        tmp_fq = reads_dir / f".{rep}.trimmed.fastq.gz"
        print(f"[gutmock_ont] Streaming & trimming {rep} -> {out_fq} ...", flush=True)
        cmd = (
            f"curl -fsSL {shlex.quote(url)} "
            f"| samtools fastq -@ 4 - "
            f"| primerpincer -i - -o {shlex.quote(str(tmp_fq))} "
            f"-f {FWD_PRIMER} -r {REV_PRIMER} -e 0.15 -O 6 -w 200 -m 1300 -M 1600 -q 15 -t {max(1, threads - 4)}"
        )
        subprocess.run(["bash", "-o", "pipefail", "-c", cmd], check=True)
        _cap_reads(tmp_fq, out_fq, max_reads_per_rep, seed)

    meta = {
        "name": "gutmock_ont",
        "kind": "real",
        "source": "ZymoBIOMICS D6331 (ONT R10.4.1 SUP v5.2.0 SQK-MAB114.24)",
        "error_profile": "sup",
        "n_samples": len(GUTMOCK_REAL_BAMS),
        "max_reads_per_rep": max_reads_per_rep,
    }
    (ds_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[gutmock_ont] Ready -> {ds_dir}", flush=True)


def prepare_zymo_d6305_ont(
    out_dir: Path,
    *,
    gtdbtk_bin: str,
    gplace_max_memory: str,
    max_reads_per_rep: int,
    threads: int,
    seed: int,
    force: bool,
) -> None:
    ds_dir = out_dir / "zymo_d6305_ont"
    ref_dir, reads_dir = ds_dir / "ref", ds_dir / "reads"
    reads_dir.mkdir(parents=True, exist_ok=True)

    _prepare_zymo_reference(
        tag="zymo_d6305_ont",
        ds_dir=ds_dir,
        zip_url=D6305_URL,
        zip_name="ZymoBIOMICS.STD.refseq.v2.zip",
        extracted_subdir="ZymoBIOMICS.STD.refseq.v2",
        strains=D6305_STRAINS,
        gtdbtk_bin=gtdbtk_bin,
        gplace_max_memory=gplace_max_memory,
        threads=threads,
        force=force,
    )

    for rep, url in D6305_FASTQS.items():
        out_fq = reads_dir / f"{rep}.fastq.gz"
        if not force and out_fq.exists():
            print(f"[zymo_d6305_ont] Reusing {out_fq}", flush=True)
            continue
        raw_dl = ref_dir / f".{rep}_raw.fastq.gz"
        tmp_filt = reads_dir / f".{rep}.filtered.fastq.gz"
        download_url(url, raw_dl)
        # PRJNA925180 deposited FASTQs are already 27F/1492R-trimmed & 5'->3' oriented (mean 1470 bp, Q33.4).
        print(f"[zymo_d6305_ont] Length-filtering {rep} (1300-1600 bp) -> {out_fq} ...", flush=True)
        subprocess.run(
            ["seqkit", "seq", "-m", "1300", "-M", "1600", "-j", str(threads), "-o", str(tmp_filt), str(raw_dl)],
            check=True,
        )
        raw_dl.unlink(missing_ok=True)
        _cap_reads(tmp_filt, out_fq, max_reads_per_rep, seed)

    meta = {
        "name": "zymo_d6305_ont",
        "kind": "real",
        "source": "ZymoBIOMICS D6305 Even (ONT R10.4.1 SUP, Zhang et al. 2023 AEM PRJNA925180)",
        "error_profile": "sup",
        "n_samples": len(D6305_FASTQS),
        "max_reads_per_rep": max_reads_per_rep,
    }
    (ds_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[zymo_d6305_ont] Ready -> {ds_dir}", flush=True)


def prepare_atcc_msa1003_hifi(
    out_dir: Path,
    *,
    gtdbtk_bin: str,
    gplace_max_memory: str,
    max_reads_per_rep: int,
    threads: int,
    seed: int,
    force: bool,
) -> None:
    ds_dir = out_dir / "atcc_msa1003_hifi"
    ref_dir, reads_dir = ds_dir / "ref", ds_dir / "reads"
    genomes_dir, rna_dir = ref_dir / "genomes", ref_dir / "rna"
    genomes_dir.mkdir(parents=True, exist_ok=True)
    rna_dir.mkdir(parents=True, exist_ok=True)
    reads_dir.mkdir(parents=True, exist_ok=True)

    operons_fa = ref_dir / "trimmed_operons.fasta"
    dups_tsv = ref_dir / "operon_dups.tsv"
    gold_tsv = ds_dir / "gold_standard.tsv"
    if force or not (operons_fa.exists() and dups_tsv.exists() and gold_tsv.exists()):
        raw_fa = ref_dir / "_atcc_raw_16s.fasta"
        trimmed_fa = ref_dir / "_atcc_trimmed_16s.fasta"
        strain_weights: dict[str, float] = {}

        with raw_fa.open("w", encoding="utf-8") as dst:
            for _, gcf_acc, asm_name, genome_pct, rrn_copies in ATCC_MSA1003_STRAINS:
                gid = f"atcc_{gcf_acc}"
                base = refseq_ftp_base(gcf_acc, asm_name)
                genome_gz = genomes_dir / f"{gid}.fna.gz"
                rna_gz = rna_dir / f"{gcf_acc}_rna_from_genomic.fna.gz"
                download_url(f"{base}_genomic.fna.gz", genome_gz)
                download_url(f"{base}_rna_from_genomic.fna.gz", rna_gz)

                seqs = extract_16s_from_refseq_rna(rna_gz)
                if not seqs:
                    raise RuntimeError(f"[atcc_msa1003_hifi] No 16S rRNA sequences found in {rna_gz}")
                strain_weights[gid] = genome_pct * rrn_copies
                for op_i, seq in enumerate(seqs, start=1):
                    dst.write(f">{gid}__op{op_i}\n{seq}\n")

        strain_tax = classify_genomes_gtdbtk(
            genomes_dir,
            ref_dir / "gtdbtk",
            expected_ids=[f"atcc_{s[1]}" for s in ATCC_MSA1003_STRAINS],
            extension=".fna.gz",
            gtdbtk_bin=gtdbtk_bin,
            gplace_max_memory=gplace_max_memory,
            threads=threads,
            force=force,
        )

        trim_operons_cutadapt(raw_fa, trimmed_fa, threads=threads)
        strain_ops: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for oid, seq in iter_fasta(trimmed_fa):
            gid = oid.split("__op", 1)[0]
            strain_ops[gid].append((oid, seq.upper()))
        raw_fa.unlink(missing_ok=True)
        trimmed_fa.unlink(missing_ok=True)

        n_sp, n_ops = write_weighted_operons_and_gold(
            strain_weights=strain_weights,
            strain_operons=strain_ops,
            strain_tax=strain_tax,
            operons_fa=operons_fa,
            dups_tsv=dups_tsv,
            gold_tsv=gold_tsv,
        )
        print(f"[atcc_msa1003_hifi] Wrote {n_sp} GTDB-Tk R232 species ({n_ops} unique operons) -> {gold_tsv}", flush=True)

    for rep, url in ATCC_MSA1003_FASTQS.items():
        out_fq = reads_dir / f"{rep}.fastq.gz"
        if not force and out_fq.exists():
            print(f"[atcc_msa1003_hifi] Reusing {out_fq}", flush=True)
            continue
        raw_dl = ref_dir / f".{rep}_raw.fastq.gz"
        tmp_trim = reads_dir / f".{rep}.trimmed.fastq.gz"
        download_url(url, raw_dl)
        print(f"[atcc_msa1003_hifi] Trimming primers on {rep} -> {out_fq} ...", flush=True)
        subprocess.run(
            [
                "primerpincer", "-i", str(raw_dl), "-o", str(tmp_trim),
                "-f", FWD_PRIMER, "-r", REV_PRIMER,
                "-e", "0.15", "-O", "6", "-w", "200", "-m", "1300", "-M", "1600", "-q", "20",
                "-t", str(threads),
            ],
            check=True,
        )
        raw_dl.unlink(missing_ok=True)
        _cap_reads(tmp_trim, out_fq, max_reads_per_rep, seed)

    meta = {
        "name": "atcc_msa1003_hifi",
        "kind": "real",
        "source": "ATCC MSA-1003 20-Strain Staggered Mix (PacBio Kinnex-16S Revio HiFi)",
        "error_profile": "hifi",
        "n_samples": len(ATCC_MSA1003_FASTQS),
        "max_reads_per_rep": max_reads_per_rep,
    }
    (ds_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[atcc_msa1003_hifi] Ready -> {ds_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Download and prepare real biological 16S mock datasets with GTDB-Tk v2.9.0 truth.")
    p.add_argument("--dataset", choices=["gutmock_ont", "zymo_d6305_ont", "atcc_msa1003_hifi", "all"], default="all")
    p.add_argument("-o", "--out-dir", type=Path, required=True, help="Output root directory")
    p.add_argument("--gtdbtk-bin", default="gtdbtk", help="GTDB-Tk v2.9.0 executable on PATH [gtdbtk]")
    p.add_argument("--gplace-max-memory", default="64G", help="GTDB-Tk v2.9.0 gPlace memory cap [64G]")
    p.add_argument("--max-reads-per-rep", type=int, default=50_000, help="Cap reads per replicate (0 = keep all) [50000]")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("-t", "--threads", type=int, default=16)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    common = dict(
        gtdbtk_bin=args.gtdbtk_bin,
        gplace_max_memory=args.gplace_max_memory,
        max_reads_per_rep=args.max_reads_per_rep,
        threads=args.threads,
        seed=args.seed,
        force=args.force,
    )
    if args.dataset in ("gutmock_ont", "all"):
        prepare_gutmock_ont(args.out_dir, **common)
    if args.dataset in ("zymo_d6305_ont", "all"):
        prepare_zymo_d6305_ont(args.out_dir, **common)
    if args.dataset in ("atcc_msa1003_hifi", "all"):
        prepare_atcc_msa1003_hifi(args.out_dir, **common)


if __name__ == "__main__":
    main()
