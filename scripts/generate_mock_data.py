#!/usr/bin/env python3
"""Generate standalone GTDB r232 synthetic 16S mock datasets (ONT SUP / PacBio HiFi)."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
import re
import statistics
import subprocess
import sys
import threading
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_lib import (  # noqa: E402
    GTDB_DEFAULT_RELEASE,
    ensure_gtdb_r232,
    is_clean_dna,
    iter_fasta,
    normalize_taxon,
    open_text,
    orient_badread_record,
    strip_acc_prefix,
    trim_operons_cutadapt,
)

ERROR_PROFILES: dict[str, dict[str, str]] = {
    "sup": {"model": "nanopore2023", "identity": "20,2"},
    "hifi": {"model": "pacbio2021", "identity": "27,2"},
}
_RE_BADREAD_ID = re.compile(rb"read_identity=([0-9.]+)%")


def select_candidate_genomes(
    metadata_path: Path,
    *,
    n_species: int,
    sister_pairs: int,
    min_completeness: float,
    max_contamination: float,
    seed: int,
) -> dict[str, tuple[str, str]]:
    """Select an oversampled pool of RefSeq-preferred CheckM2-passing GTDB genomes (acc -> (genus, species))."""
    by_species: dict[str, tuple[tuple[int, int, int, float, float], str, str]] = {}
    with open_text(metadata_path) as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            tax = dict(t.strip().split("__", 1) for t in row["gtdb_taxonomy"].split(";") if "__" in t)
            genus, sp = normalize_taxon(tax.get("g", "")), normalize_taxon(tax.get("s", ""))
            if tax.get("d") != "Bacteria" or not genus or not sp:
                continue
            try:
                comp = float(row["checkm2_completeness"])
                cont = float(row["checkm2_contamination"])
            except (KeyError, ValueError):
                continue
            if comp < min_completeness or cont > max_contamination:
                continue
            if "ssu_count" in row:
                try:
                    if int(row["ssu_count"]) < 1:
                        continue
                except ValueError:
                    continue
            if "ssu_length" in row:
                try:
                    if float(row["ssu_length"]) < 1300:
                        continue
                except ValueError:
                    continue
            raw_acc = row["accession"]
            acc = strip_acc_prefix(raw_acc)
            is_rs = int(raw_acc.startswith("RS_"))
            is_rep = int(row.get("gtdb_representative") == "t")
            hq = int(comp >= 98.0 and cont <= 2.0)
            score = (is_rs, is_rep, hq, comp, -cont)
            prev = by_species.get(sp)
            if prev is None or score > prev[0]:
                by_species[sp] = (score, acc, genus)

    if len(by_species) < n_species:
        raise ValueError(f"Only {len(by_species)} passing GTDB species available, requested {n_species}")

    # Oversample so cutadapt V1-V9 primer-trimming losses still leave >= n_species and >= sister_pairs.
    rng = random.Random(seed)
    by_genus: dict[str, list[str]] = defaultdict(list)
    for sp, (_, _, genus) in by_species.items():
        by_genus[genus].append(sp)

    chosen_sp: list[str] = []
    chosen_set: set[str] = set()
    multi_genera = sorted(g for g, sps in by_genus.items() if len(sps) >= 2)
    rng.shuffle(multi_genera)
    for g in multi_genera[: sister_pairs * 4]:
        pair = rng.sample(sorted(by_genus[g]), 2)
        for sp in pair:
            if sp not in chosen_set:
                chosen_set.add(sp)
                chosen_sp.append(sp)

    target_pool = min(len(by_species), max(n_species * 4, n_species + 50))
    rem = sorted(sp for sp in by_species if sp not in chosen_set)
    if len(chosen_sp) < target_pool:
        chosen_sp.extend(rng.sample(rem, min(len(rem), target_pool - len(chosen_sp))))

    return {by_species[sp][1]: (by_species[sp][2], sp) for sp in chosen_sp}


def extract_trimmed_operons(
    ssu_path: Path,
    cand_acc: dict[str, tuple[str, str]],
    work_dir: Path,
    *,
    max_operons_per_genome: int,
    threads: int,
) -> dict[str, tuple[str, list[tuple[str, str]]]]:
    """Extract and cutadapt-trim V1-V9 operons; return species -> (genus, [(op_id, seq), ...])."""
    raw_fa = work_dir / "_raw_ssu.fasta"
    trimmed_fa = work_dir / "_trimmed_ssu.fasta"
    op_meta: dict[str, tuple[str, str]] = {}
    acc_cnt: dict[str, int] = defaultdict(int)

    with open_text(ssu_path) as src, raw_fa.open("w", encoding="utf-8") as dst:
        cur_acc: str | None = None
        chunks: list[str] = []
        op_num = 0

        def flush() -> None:
            nonlocal op_num
            if cur_acc is None:
                return
            seq = "".join(chunks).upper()
            if is_clean_dna(seq):
                op_num += 1
                acc_cnt[cur_acc] += 1
                oid = f"op_{op_num:06d}"
                op_meta[oid] = cand_acc[cur_acc]
                dst.write(f">{oid}\n{seq}\n")

        for line in src:
            if line.startswith(">"):
                flush()
                acc = strip_acc_prefix(line[1:].split("~", 1)[0].split()[0])
                cur_acc = acc if (acc in cand_acc and acc_cnt[acc] < max_operons_per_genome) else None
                chunks = []
            elif cur_acc is not None:
                chunks.append(line.strip())
        flush()

    if not op_meta:
        raise RuntimeError("No candidate 16S operons matched in GTDB SSU FASTA")

    trim_operons_cutadapt(raw_fa, trimmed_fa, threads=threads)
    raw_fa.unlink(missing_ok=True)

    sp_ops: dict[str, tuple[str, list[tuple[str, str]]]] = {}
    for oid, seq in iter_fasta(trimmed_fa):
        genus, sp = op_meta[oid]
        entry = sp_ops.setdefault(sp, (genus, []))
        entry[1].append((oid, seq.upper()))
    trimmed_fa.unlink(missing_ok=True)
    return sp_ops


def build_base_abundances(n: int, profile: str, dominant_frac: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if profile == "uniform":
        w = np.ones(n, dtype=np.float64)
    elif profile == "lognormal":
        w = np.sort(rng.lognormal(mean=0.0, sigma=1.8, size=n))[::-1]
    elif profile == "dominant":
        if n == 1:
            return np.array([1.0], dtype=np.float64)
        tail = np.sort(rng.lognormal(mean=0.0, sigma=1.5, size=n - 1))[::-1]
        tail = tail / tail.sum() * (1.0 - dominant_frac)
        return np.concatenate([[dominant_frac], tail])
    else:
        raise ValueError(f"Unknown abundance profile: {profile}")
    return w / w.sum()


def simulate_badread_sample(
    operon_weights: list[tuple[str, str, float]],
    out_fq: Path,
    *,
    n_reads: int,
    err_profile: str,
    seed: int,
    threads: int,
) -> None:
    """Simulate exact `n_reads` directly from trimmed V1-V9 operons using parallel Badread workers."""
    spec = ERROR_PROFILES[err_profile]
    ref_fa = out_fq.parent / f".{out_fq.stem}_badread_ref.fasta"
    raw_d = [w / len(seq) for _, seq, w in operon_weights]
    min_d = min(d for d in raw_d if d > 0.0)
    mean_len = sum(len(seq) * w for _, seq, w in operon_weights) / sum(w for _, _, w in operon_weights)
    with ref_fa.open("w", encoding="utf-8") as fh:
        for (oid, seq, _), d in zip(operon_weights, raw_d):
            if d > 0.0:
                fh.write(f">{oid} depth={d / min_d:.6f}\n{seq}\n")

    n_workers = min(max(1, threads), 32)
    bases_per_worker = max(10_000, int(round(n_reads * 1.15 * mean_len)) // n_workers + 1)
    lock = threading.Lock()
    written = 0
    identities: list[float] = []
    errors: list[BaseException] = []

    out_fq.parent.mkdir(parents=True, exist_ok=True)
    try:
        with gzip.open(out_fq, "wb", compresslevel=1) as gz:
            def pump(proc: subprocess.Popen[bytes]) -> None:
                nonlocal written
                buf: list[bytes] = []
                local_ids: list[float] = []
                try:
                    while h := proc.stdout.readline():  # type: ignore[union-attr]
                        h, seq, plus, qual = orient_badread_record(
                            h, proc.stdout.readline(), proc.stdout.readline(), proc.stdout.readline(),  # type: ignore[union-attr]
                        )
                        if m := _RE_BADREAD_ID.search(h):
                            local_ids.append(float(m.group(1)))
                        buf.append(h + seq + plus + qual)
                        if len(buf) >= 256:
                            with lock:
                                take = min(len(buf), n_reads - written)
                                if take > 0:
                                    gz.writelines(buf[:take])
                                    written += take
                            buf.clear()
                    if buf:
                        with lock:
                            take = min(len(buf), n_reads - written)
                            if take > 0:
                                gz.writelines(buf[:take])
                                written += take
                    with lock:
                        identities.extend(local_ids)
                except BaseException as exc:
                    with lock:
                        errors.append(exc)

            procs, pump_threads = [], []
            for idx in range(n_workers):
                p = subprocess.Popen(
                    [
                        "badread", "simulate",
                        "--reference", str(ref_fa),
                        "--quantity", str(bases_per_worker),
                        "--length", "5000,0",
                        "--identity", spec["identity"],
                        "--error_model", spec["model"],
                        "--qscore_model", spec["model"],
                        "--start_adapter", "0,0", "--end_adapter", "0,0",
                        "--junk_reads", "0", "--random_reads", "0",
                        "--chimeras", "0", "--glitches", "0,0,0",
                        "--seed", str(seed + idx),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                )
                procs.append(p)
                t = threading.Thread(target=pump, args=(p,), daemon=True)
                t.start()
                pump_threads.append(t)
            for t in pump_threads:
                t.join()
            rcs = [p.wait() for p in procs]
            if errors:
                raise errors[0]
            if any(rc != 0 for rc in rcs) or written < n_reads:
                raise RuntimeError(f"badread failed (rcs={rcs}, wrote={written}/{n_reads})")
    finally:
        ref_fa.unlink(missing_ok=True)

    print(
        f"  -> {out_fq.name}: {written:,} reads ({err_profile}, "
        f"mean_id={statistics.mean(identities):.2f}%, med_id={statistics.median(identities):.2f}%)",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Generate standalone GTDB r232 synthetic 16S mock datasets (sup / hifi).")
    p.add_argument("-o", "--out-dir", type=Path, required=True, help="Output root directory")
    p.add_argument("--name", default=None, help="Base dataset name (default: gtdb_<profile>_<n>sp)")
    p.add_argument("--gtdb-release", default=GTDB_DEFAULT_RELEASE)
    p.add_argument("--metadata", type=Path, default=None, help="Optional local GTDB metadata TSV(.gz) override")
    p.add_argument("--ssu-fasta", type=Path, default=None, help="Optional local GTDB SSU FASTA(.gz) override")
    p.add_argument("--n-species", type=int, default=30)
    p.add_argument("--profile", choices=["uniform", "lognormal", "dominant"], default="lognormal")
    p.add_argument("--dominant-frac", type=float, default=0.80, help="Top species share for --profile dominant [0.80]")
    p.add_argument("--sister-pairs", type=int, default=4, help="Congeneric species pairs to include [4]")
    p.add_argument("--error-profiles", nargs="+", choices=["sup", "hifi"], default=["sup", "hifi"])
    p.add_argument("--n-samples", type=int, default=1, help="Number of samples/replicates [1]")
    p.add_argument("--sample-conc", type=float, default=50.0, help="Dirichlet concentration across replicates [50.0]")
    p.add_argument("--reads-per-sample", type=int, default=50_000, help="Reads simulated per sample [50000]")
    p.add_argument("--max-operons-per-genome", type=int, default=8)
    p.add_argument("--min-completeness", type=float, default=95.0)
    p.add_argument("--max-contamination", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("-t", "--threads", type=int, default=16)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    if args.metadata and args.ssu_fasta:
        meta_path, ssu_path = args.metadata, args.ssu_fasta
    else:
        meta_path, ssu_path = ensure_gtdb_r232(args.out_dir / f"gtdb_r{args.gtdb_release}", args.gtdb_release)

    base_name = args.name or f"gtdb_{args.profile}_{args.n_species}sp"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cand_acc = select_candidate_genomes(
        meta_path,
        n_species=args.n_species,
        sister_pairs=args.sister_pairs,
        min_completeness=args.min_completeness,
        max_contamination=args.max_contamination,
        seed=args.seed,
    )
    sp_ops = extract_trimmed_operons(
        ssu_path,
        cand_acc,
        args.out_dir,
        max_operons_per_genome=args.max_operons_per_genome,
        threads=args.threads,
    )
    if len(sp_ops) < args.n_species:
        raise RuntimeError(f"Only {len(sp_ops)} species survived V1-V9 primer trimming, need {args.n_species}")

    # Pick final n_species preserving congeneric sister pairs.
    rng = random.Random(args.seed + 1)
    by_genus: dict[str, list[str]] = defaultdict(list)
    for sp, (genus, _) in sp_ops.items():
        by_genus[genus].append(sp)
    selected: list[str] = []
    seen: set[str] = set()
    for g in sorted(g for g, sps in by_genus.items() if len(sps) >= 2):
        if len(selected) + 2 > args.n_species or len(selected) >= args.sister_pairs * 2:
            break
        for sp in sorted(by_genus[g])[:2]:
            seen.add(sp)
            selected.append(sp)
    rem = sorted(sp for sp in sp_ops if sp not in seen)
    rng.shuffle(rem)
    selected.extend(rem[: args.n_species - len(selected)])
    rng.shuffle(selected)

    base_probs = build_base_abundances(len(selected), args.profile, args.dominant_frac, args.seed + 2)
    np_rng = np.random.default_rng(args.seed + 3)
    if args.n_samples == 1:
        sample_probs = [base_probs]
    else:
        alpha = np.maximum(base_probs * args.sample_conc, 1e-3)
        sample_probs = [np_rng.dirichlet(alpha) for _ in range(args.n_samples)]
    pooled_probs = np.mean(sample_probs, axis=0)
    pooled_probs = pooled_probs / pooled_probs.sum()

    for err_idx, err in enumerate(args.error_profiles):
        ds_name = f"{base_name}_{err}"
        ds_dir = args.out_dir / ds_name
        ref_dir, reads_dir = ds_dir / "ref", ds_dir / "reads"
        ref_dir.mkdir(parents=True, exist_ok=True)
        reads_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n=== Generating {ds_name} ({args.n_species} species, {args.n_samples} sample(s) x {args.reads_per_sample:,} reads) ===", flush=True)
        with (ref_dir / "trimmed_operons.fasta").open("w", encoding="utf-8") as ofa, (ref_dir / "operon_dups.tsv").open("w", encoding="utf-8") as odups:
            for sp, prob in zip(selected, pooled_probs):
                _, ops = sp_ops[sp]
                per_op_reads = max(1, int(round(prob * args.reads_per_sample * args.n_samples / len(ops))))
                for oid, seq in ops:
                    ofa.write(f">{oid}\n{seq}\n")
                    odups.write(f"{per_op_reads}\t{oid}\n")

        order = np.argsort(-pooled_probs)
        with (ds_dir / "gold_standard.tsv").open("w", encoding="utf-8", newline="") as gf:
            w = csv.writer(gf, delimiter="\t")
            w.writerow(["species", "genus", "expected_pct", "n_operons"])
            for i in order:
                sp = selected[int(i)]
                genus, ops = sp_ops[sp]
                w.writerow([sp, genus, f"{100.0 * float(pooled_probs[i]):.6f}", len(ops)])

        for s_idx, s_probs in enumerate(sample_probs, start=1):
            sname = f"sample_{s_idx:02d}" if args.n_samples > 1 else ds_name
            out_fq = reads_dir / f"{sname}.fastq.gz"
            if not args.force and out_fq.exists():
                print(f"  -> reusing {out_fq.name}", flush=True)
                continue
            op_wts = [
                (oid, seq, float(prob) / len(sp_ops[sp][1]))
                for sp, prob in zip(selected, s_probs)
                for oid, seq in sp_ops[sp][1]
            ]
            simulate_badread_sample(
                op_wts,
                out_fq,
                n_reads=args.reads_per_sample,
                err_profile=err,
                seed=args.seed + 1000 * (err_idx + 1) + 100 * s_idx,
                threads=args.threads,
            )

        meta_obj = {
            "name": ds_name,
            "kind": "mock",
            "source": f"gtdb_r{args.gtdb_release}",
            "error_profile": err,
            "abundance_profile": args.profile,
            "n_species": len(selected),
            "n_samples": args.n_samples,
            "reads_per_sample": args.reads_per_sample,
            "seed": args.seed,
        }
        (ds_dir / "dataset_meta.json").write_text(json.dumps(meta_obj, indent=2) + "\n", encoding="utf-8")
        print(f"Ready -> {ds_dir}", flush=True)


if __name__ == "__main__":
    main()
