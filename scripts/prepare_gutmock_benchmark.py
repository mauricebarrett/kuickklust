#!/usr/bin/env python3
"""Prepare the GutMock benchmark suite (pure raxtax gold standard, Badread synthetic, and real ONT FASTQs)."""

from __future__ import annotations

import argparse
import csv
import gzip
import re
import shlex
import statistics
import subprocess
import sys
import threading
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid_search import parse_raxtax_tsv  # noqa: E402

D6331_URL = "https://s3.amazonaws.com/zymo-files/BioPool/D6331.refseq.zip"
FWD_PRIMER = "AGRGTTYGATYMTGGCTCAG"
REV_PRIMER = "RGYTACCTTGTTACGACTT"
TOTAL_READS = 100_000
MIN_SPECIES_CONF = 0.5
SEED = 42
_RE_BADREAD_ID = re.compile(rb"read_identity=([0-9.]+)%")

GUTMOCK_REAL_BAMS: dict[str, str] = {
    "rep1": "https://ont-open-data.s3.amazonaws.com/zymo_16s_2025.09/basecalls/GutMock/MAB114/sup/rep1/FBB38036_bam_pass_674d971e_5417eff2_0.bam",
    "rep2": "https://ont-open-data.s3.amazonaws.com/zymo_16s_2025.09/basecalls/GutMock/MAB114/sup/rep2/FBB38036_bam_pass_674d971e_5417eff2_0.bam",
    "rep3": "https://ont-open-data.s3.amazonaws.com/zymo_16s_2025.09/basecalls/GutMock/MAB114/sup/rep3/FBC30060_bam_pass_ca957908_9759ccf5_0.bam",
    "rep4": "https://ont-open-data.s3.amazonaws.com/zymo_16s_2025.09/basecalls/GutMock/MAB114/sup/rep4/FBC30060_bam_pass_ca957908_9759ccf5_0.bam",
}

# Archive filenames inside D6331.refseq.zip/ssrRNAs/ paired with Table 1 "16S Only" relative abundances (%).
D6331_16S_PCT: dict[str, float] = {
    "Faecalibacterium_prausnitzii_16S.fasta": 17.63,
    "Veillonella_rogosae_16S.fasta": 15.87,
    "Roseburia_hominis_16S.fasta": 9.89,
    "Bacteroides_fragilis_16S.fasta": 9.94,
    "Escherichia_coli_JM109_16S.fasta": 2.53,
    "Escherichia_coli_B-3008_16S.fasta": 2.53,
    "Escherichia_oli_B-2207_16S.fasta": 2.29,
    "Escherichia_coli_B-766_16S.fasta": 2.31,
    "Escherichia_coli_B-1109_16S.fasta": 2.46,
    "Prevotella_corporis.fasta": 4.98,
    "Bifidobacterium adolescentis_16S.fasta": 8.78,
    "Fusobacterium nucleatum_16S.fasta": 7.49,
    "Lactobacillus_fermentum_16S.fasta": 9.63,
    "Clostridioides_difficile_16S.fasta": 2.62,
    "Akkermansia_muciniphila_16S.fasta": 0.97,
    "Methanobrevibacter_smithii_16S.fasta": 0.066,
    "Salmonella_enterica_16S.fasta": 0.009,
    "Enterococcus_faecalis_16S.fasta": 0.0009,
    "Clostridium_perfringens_16S.fasta": 0.0002,
}


def prepare_reference_and_gold(
    extracted_root: Path,
    *,
    ref_dir: Path,
    perfect_fq: Path,
    gold_path: Path,
    raxtax_db: Path,
    threads: int,
) -> Path:
    clean_dir = ref_dir / "clean_ssrrnas"
    clean_dir.mkdir(parents=True, exist_ok=True)
    for old in clean_dir.glob("*.fasta"):
        old.unlink()

    weights = list(D6331_16S_PCT.values())
    total_w = sum(weights)
    exact = [(w / total_w) * TOTAL_READS for w in weights]
    counts = [int(x) for x in exact]
    for idx in sorted(range(len(weights)), key=lambda i: (-(exact[i] - counts[i]), i))[: TOTAL_READS - sum(counts)]:
        counts[idx] += 1

    raw_fasta = ref_dir / "untrimmed.raw.fasta"
    untrimmed_fasta = ref_dir / "untrimmed.fasta"
    raw_fasta.unlink(missing_ok=True)
    raw_q = shlex.quote(str(raw_fasta))

    for idx, (rna_fname, n_reads) in enumerate(zip(D6331_16S_PCT, counts), start=1):
        ref_id = f"ref_{idx:02d}"
        src_fa = extracted_root / "ssrRNAs" / rna_fname
        dst_fa = clean_dir / f"{ref_id}.fasta"
        clean_cmd = (
            f"tr '\\r' '\\n' < {shlex.quote(str(src_fa))} "
            r"| sed -E '/^$/d; s/^>([^[:space:]]+)[[:space:]]+([ACGTNacgtn]+)$/>\1\n\2/' "
            f"| seqkit seq -i -u "
            f"| seqkit replace -p '^.*$' -r {shlex.quote(f'{ref_id}__op{{nr}}')} "
            f"-o {shlex.quote(str(dst_fa))}"
        )
        subprocess.run(["bash", "-o", "pipefail", "-c", clean_cmd], check=True)

        fa_q = shlex.quote(str(dst_fa))
        n_ops = int(subprocess.check_output(["grep", "-c", "^>", str(dst_fa)], text=True))
        repeats, remainder = divmod(n_reads, n_ops)
        if repeats > 0:
            rep_cmd = f"for ((i=0; i<{repeats}; i++)); do printf '%s\\0' {fa_q}; done | xargs -0 cat >> {raw_q}"
            subprocess.run(["bash", "-o", "pipefail", "-c", rep_cmd], check=True)
        if remainder > 0:
            subprocess.run(["bash", "-o", "pipefail", "-c", f"seqkit head -n {remainder} {fa_q} >> {raw_q}"], check=True)

    subprocess.run(
        [
            "bash", "-o", "pipefail", "-c",
            f"seqkit rename {raw_q} | seqkit shuffle -s {SEED} -o {shlex.quote(str(untrimmed_fasta))}",
        ],
        check=True,
    )
    raw_fasta.unlink()

    perfect_fq.parent.mkdir(parents=True, exist_ok=True)
    print(f"Trimming Q40 perfect amplicons -> {perfect_fq} ...")
    trim_cmd = (
        f"seqtk seq -F I {shlex.quote(str(untrimmed_fasta))} "
        f"| primerpincer -i - -o {shlex.quote(str(perfect_fq))} "
        f"-f {FWD_PRIMER} -r {REV_PRIMER} -e 0.15 -O 6 -w 200 -m 1300 -M 1600 -Q -t {threads}"
    )
    subprocess.run(["bash", "-o", "pipefail", "-c", trim_cmd], check=True)

    operons_fasta = ref_dir / "trimmed_operons.fasta"
    dups_tsv = ref_dir / "operon_dups.tsv"
    subprocess.run(
        [
            "bash", "-o", "pipefail", "-c",
            f"seqkit fq2fa {shlex.quote(str(perfect_fq))} | seqkit rmdup -s -D {shlex.quote(str(dups_tsv))} -o {shlex.quote(str(operons_fasta))}",
        ],
        check=True,
    )

    rep_ids = subprocess.check_output(["seqkit", "seq", "-ni", str(operons_fasta)], text=True).splitlines()
    dup_counts = {}
    for line in dups_tsv.read_text(encoding="utf-8").splitlines():
        count_s, ids_s = line.split("\t", 1)
        dup_counts[ids_s.split(",", 1)[0].strip()] = int(count_s)
    operon_counts = [(rep_id, dup_counts.get(rep_id, 1)) for rep_id in rep_ids]
    total_reads = sum(cnt for _, cnt in operon_counts)
    print(f"PrimerPincer retained {total_reads} reads ({len(operon_counts)} unique amplicons)")

    raxtax_out = ref_dir / "raxtax_gold"
    subprocess.run(
        [
            "raxtax",
            "-d", str(raxtax_db),
            "-i", str(operons_fasta),
            "-o", str(raxtax_out),
            "-t", str(threads),
            "--tsv",
            "--redo",
        ],
        check=True,
    )
    hits = parse_raxtax_tsv(raxtax_out / "raxtax.tsv")

    species_agg: dict[str, dict[str, object]] = {}
    with (ref_dir / "operon_raxtax_audit.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["operon_id", "expected_pct", "assigned_species", "species_conf", "genus", "lineage"])
        for rep_id, cnt in operon_counts:
            hit = hits[rep_id]
            raw_sp = hit["species"]
            conf = hit["species_conf"]
            assigned = raw_sp if (raw_sp and conf >= MIN_SPECIES_CONF) else "Unassigned"
            pct = 100.0 * cnt / total_reads
            w.writerow([rep_id, f"{pct:.6f}", assigned, f"{conf:.4f}", hit["genus"], hit["lineage"]])

            entry = species_agg.setdefault(
                assigned,
                {"genus": "Unassigned" if assigned == "Unassigned" else (hit["genus"] or "Unassigned"), "expected_pct": 0.0, "n_operons": 0},
            )
            entry["expected_pct"] = float(entry["expected_pct"]) + pct
            entry["n_operons"] = int(entry["n_operons"]) + 1

    sorted_gold = sorted(species_agg.items(), key=lambda kv: (-float(kv[1]["expected_pct"]), kv[0]))
    with gold_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["species", "genus", "expected_pct", "n_operons"])
        for sp, info in sorted_gold:
            w.writerow([sp, info["genus"], f"{float(info['expected_pct']):.6f}", info["n_operons"]])
    print(f"Wrote {len(sorted_gold)} raxtax gold-standard taxa to {gold_path} (sum={sum(float(v['expected_pct']) for _, v in sorted_gold):.4f}%)")
    return clean_dir


def build_badread_reference(clean_dir: Path, out_fasta: Path) -> float:
    """Write unique operons with decimal `depth=` weights compensating for Badread's `depth * len` sampling."""
    entries: list[tuple[str, str, float, float]] = []
    for idx, pct in enumerate(D6331_16S_PCT.values(), start=1):
        recs: list[tuple[str, str]] = []
        header: str | None = None
        chunks: list[str] = []
        with (clean_dir / f"ref_{idx:02d}.fasta").open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line.startswith(">"):
                    if header is not None:
                        recs.append((header, "".join(chunks)))
                    header = line[1:].split()[0]
                    chunks = []
                elif line:
                    chunks.append(line)
        recs.append((header, "".join(chunks)))  # type: ignore[arg-type]

        per_op_pct = pct / len(recs)
        for rec_id, seq in recs:
            entries.append((rec_id, seq, per_op_pct / len(seq), per_op_pct))

    min_w = min(w for _, _, w, _ in entries)
    mean_len = sum(len(seq) * p for _, seq, _, p in entries) / sum(p for _, _, _, p in entries)
    with out_fasta.open("w", encoding="utf-8") as fh:
        for rec_id, seq, raw_w, _ in entries:
            fh.write(f">{rec_id} depth={raw_w / min_w:.6f}\n{seq}\n")
    print(f"Wrote {len(entries)} depth-weighted operons to {out_fasta} (mean_len={mean_len:.1f} bp)")
    return mean_len


def simulate_badread_tier(
    badread_ref: Path,
    out_fq: Path,
    *,
    mean_len_bp: float,
    oversample: float,
    model: str,
    identity: str,
    min_qual: int,
    seed: int,
    threads: int,
) -> None:
    out_fq.parent.mkdir(parents=True, exist_ok=True)
    if out_fq.exists():
        print(f"Skipping existing {out_fq}")
        return

    n_workers = min(max(1, threads - 4), 48)
    pin_threads = max(1, min(4, threads))
    total_bases = int(round(TOTAL_READS * oversample * mean_len_bp))
    bases_per_worker = max(10_000, (total_bases + n_workers - 1) // n_workers)
    trimmed_tmp = out_fq.parent / "trimmed_tmp.fastq.gz"

    print(f"Simulating {out_fq.parent.name} ({n_workers}x Badread model={model} identity={identity} -> primerpincer -q {min_qual}) -> {out_fq} ...")
    pin = subprocess.Popen(
        [
            "primerpincer", "-i", "-", "-o", str(trimmed_tmp),
            "-f", FWD_PRIMER, "-r", REV_PRIMER,
            "-e", "0.15", "-O", "6", "-w", "200", "-m", "1300", "-M", "1600", "-Q",
            "-q", str(min_qual), "-t", str(pin_threads),
        ],
        stdin=subprocess.PIPE,
    )

    write_lock = threading.Lock()
    identities: list[float] = []
    pump_errors: list[BaseException] = []

    def pump(proc: subprocess.Popen[bytes]) -> None:
        buf: list[bytes] = []
        local_ids: list[float] = []
        try:
            while h := proc.stdout.readline():  # type: ignore[union-attr]
                buf.extend((h, proc.stdout.readline(), proc.stdout.readline(), proc.stdout.readline()))  # type: ignore[union-attr]
                m = _RE_BADREAD_ID.search(h)
                if m:
                    local_ids.append(float(m.group(1)))
                if len(buf) >= 1024:
                    with write_lock:
                        pin.stdin.writelines(buf)  # type: ignore[union-attr]
                    buf.clear()
            if buf:
                with write_lock:
                    pin.stdin.writelines(buf)  # type: ignore[union-attr]
            with write_lock:
                identities.extend(local_ids)
        except BaseException as exc:
            with write_lock:
                pump_errors.append(exc)

    workers: list[subprocess.Popen[bytes]] = []
    pumps: list[threading.Thread] = []
    for idx in range(n_workers):
        proc = subprocess.Popen(
            [
                "badread", "simulate",
                "--reference", str(badread_ref),
                "--quantity", str(bases_per_worker),
                "--length", "5000,0",
                "--identity", identity,
                "--error_model", model,
                "--qscore_model", model,
                "--start_adapter", "0,0",
                "--end_adapter", "0,0",
                "--junk_reads", "0",
                "--random_reads", "0",
                "--chimeras", "0",
                "--glitches", "0,0,0",
                "--seed", str(seed + idx),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        workers.append(proc)
        t = threading.Thread(target=pump, args=(proc,), daemon=True)
        t.start()
        pumps.append(t)

    for t in pumps:
        t.join()
    pin.stdin.close()  # type: ignore[union-attr]

    bad_rcs = [p.wait() for p in workers]
    pin_rc = pin.wait()
    if pump_errors:
        raise pump_errors[0]
    if any(rc != 0 for rc in bad_rcs) or pin_rc != 0:
        raise RuntimeError(f"simulation failed (badread={bad_rcs}, primerpincer={pin_rc})")

    subprocess.run(["seqkit", "head", "-n", str(TOTAL_READS), str(trimmed_tmp), "-o", str(out_fq)], check=True)
    trimmed_tmp.unlink()

    with gzip.open(out_fq, "rb") as fh:
        n_trimmed = sum(1 for _ in fh) // 4
    if n_trimmed < TOTAL_READS:
        raise RuntimeError(f"{out_fq} only produced {n_trimmed}/{TOTAL_READS} reads; increase oversample")
    print(
        f"  -> {out_fq.parent.name}: {n_trimmed} trimmed reads "
        f"(simulated {len(identities)} raw reads: mean_id={statistics.mean(identities):.2f}%, "
        f"median_id={statistics.median(identities):.2f}%)"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare GutMock pure-raxtax gold standard, Badread synthetic, and trimmed real FASTQs.")
    p.add_argument("-o", "--out-dir", type=Path, required=True, help="Benchmark output directory")
    p.add_argument("-d", "--raxtax-db", type=Path, required=True, help="Path to raxtax reference DB")
    p.add_argument("-t", "--threads", type=int, default=24)
    args = p.parse_args()

    ref_dir = args.out_dir / "ref"
    ref_dir.mkdir(parents=True, exist_ok=True)
    zip_path = ref_dir / "D6331.refseq.zip"
    if not zip_path.exists():
        print(f"Downloading {D6331_URL} -> {zip_path} ...")
        urllib.request.urlretrieve(D6331_URL, zip_path)
    extracted_root = ref_dir / "D6331.refseq"
    if not extracted_root.exists():
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(ref_dir)

    clean_dir = prepare_reference_and_gold(
        extracted_root,
        ref_dir=ref_dir,
        perfect_fq=args.out_dir / "synthetic" / "perfect_0pct" / "gutmock_perfect_0pct.fastq.gz",
        gold_path=args.out_dir / "gold_standard.tsv",
        raxtax_db=args.raxtax_db,
        threads=args.threads,
    )
    badread_ref = ref_dir / "badread_operons.fasta"
    mean_len_bp = build_badread_reference(clean_dir, badread_ref)

    simulate_badread_tier(
        badread_ref,
        args.out_dir / "synthetic" / "sup_99pct" / "gutmock_sup_99pct.fastq.gz",
        mean_len_bp=mean_len_bp,
        oversample=1.35,
        model="nanopore2023",
        identity="20,2",
        min_qual=15,
        seed=SEED + 100,
        threads=args.threads,
    )
    simulate_badread_tier(
        badread_ref,
        args.out_dir / "synthetic" / "hifi_998pct" / "gutmock_hifi_998pct.fastq.gz",
        mean_len_bp=mean_len_bp,
        oversample=1.35,
        model="pacbio2021",
        identity="27,2",
        min_qual=20,
        seed=SEED + 200,
        threads=args.threads,
    )

    real_dir = args.out_dir / "real_trimmed"
    real_dir.mkdir(parents=True, exist_ok=True)
    for rep, url in GUTMOCK_REAL_BAMS.items():
        out_fq = real_dir / f"{rep}.fastq.gz"
        if out_fq.exists():
            print(f"Skipping existing {out_fq}")
            continue
        print(f"Streaming & trimming real GutMock {rep} -> {out_fq} ...")
        cmd = (
            f"curl -fsSL {shlex.quote(url)} "
            f"| samtools fastq -@ 4 - "
            f"| primerpincer -i - -o {shlex.quote(str(out_fq))} "
            f"-f {FWD_PRIMER} -r {REV_PRIMER} -e 0.15 -O 6 -w 200 -m 1300 -M 1600 -q 15 -t {max(1, args.threads - 4)}"
        )
        subprocess.run(["bash", "-o", "pipefail", "-c", cmd], check=True)

    print("\nAll GutMock benchmark inputs are ready.")


if __name__ == "__main__":
    main()
