#!/usr/bin/env python3
"""Calibrate post-POA --merge-identity on official GTDB r232 V1-V9 16S operons."""

from __future__ import annotations

import argparse
import csv
import os
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import isotonic_regression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_lib import (  # noqa: E402
    GTDB_DEFAULT_RELEASE,
    ensure_gtdb_r232,
    is_clean_dna,
    iter_fasta,
    open_text,
    strip_acc_prefix,
    trim_operons_cutadapt,
)

DEFAULT_HELPER_BIN = Path("target/release/examples/calibrate_pairs")
EDGE_DTYPE = np.dtype([("u", "<u4"), ("v", "<u4"), ("sim", "<f4"), ("is_knn", "<u4")])
MIN_COMPLETENESS = 95.0
MAX_CONTAMINATION = 5.0
MAX_GENOMES_PER_SPECIES = 2
MAX_OPERONS_PER_GENOME = 5


def fit_isotonic(dist: np.ndarray, diff_sp: np.ndarray, weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    w = np.ones(dist.size, dtype=np.float64) if weights is None else weights.astype(np.float64, copy=False)
    uniq_x, inv = np.unique(dist.astype(np.float64, copy=False), return_inverse=True)
    w_sum = np.bincount(inv, weights=w)
    y_mean = np.bincount(inv, weights=w * diff_sp) / w_sum
    res = isotonic_regression(y_mean, weights=w_sum, increasing=True)
    return uniq_x, np.clip(res.x, 0.0, 1.0)


def _cal_plot_theme(*, base_size: float, title_size: float, title_weight: str = "bold", title_color: str = "black", axis_size: float, legend_position: str = "none"):
    from plotnine import element_blank, element_line, element_text, theme, theme_minimal

    return theme_minimal(base_size=base_size) + theme(
        plot_title=element_text(size=title_size, weight=title_weight, color=title_color),
        axis_title=element_text(size=axis_size),
        axis_line=element_line(color="#333333", size=0.6),
        axis_ticks=element_line(color="#333333", size=0.5),
        panel_grid_minor=element_blank(),
        legend_position=legend_position,
    )


def _save_composed(comp, out_path: Path, *, title: str, subtitle: str, fig_size: tuple[float, float]) -> None:
    from plotnine import theme

    fig = (comp + theme(figure_size=fig_size, dpi=180)).draw()
    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.06)
    fig.text(0.5, 1.02, subtitle, ha="center", va="top", fontsize=10, color="#444444")
    fig.savefig(str(out_path), dpi=180, bbox_inches="tight", pad_inches=0.25)


def prepare_gtdb(
    *,
    metadata_path: Path | None,
    ssu_path: Path | None,
    gtdb_release: str,
    out_dir: Path,
    threads: int,
    force: bool,
) -> tuple[Path, Path, dict[str, tuple[str, str, str]]]:
    ref_dir = out_dir / "gtdb_ref"
    ref_dir.mkdir(parents=True, exist_ok=True)
    clean_fasta, meta_tsv = ref_dir / "clean_v1v9.fasta", ref_dir / "metadata.tsv"

    if not force and clean_fasta.exists() and meta_tsv.exists():
        print(f"[GTDB] Reusing cached V1-V9 references in {ref_dir}")
        meta = {r["op_id"]: (r["gtdb_accession"], r["genus"], r["species"]) for r in csv.DictReader(meta_tsv.open("r", encoding="utf-8", newline=""), delimiter="\t")}
        return clean_fasta, meta_tsv, meta

    if metadata_path is None or ssu_path is None:
        metadata_path, ssu_path = ensure_gtdb_r232(out_dir / f"gtdb_r{gtdb_release}", gtdb_release)

    print(f"[GTDB] Filtering CheckM2 bacterial genomes from {metadata_path} ...")
    by_species: dict[str, list[tuple[int, int, float, str, str]]] = defaultdict(list)
    with open_text(metadata_path) as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            tax = dict(t.strip().split("__", 1) for t in row["gtdb_taxonomy"].split(";") if "__" in t)
            if tax.get("d") != "Bacteria" or not tax.get("g") or not tax.get("s"):
                continue
            try:
                comp, cont = float(row["checkm2_completeness"]), float(row["checkm2_contamination"])
            except (KeyError, ValueError):
                continue
            if comp < MIN_COMPLETENESS or cont > MAX_CONTAMINATION:
                continue
            raw_acc = row["accession"]
            by_species[tax["s"]].append((int(row.get("gtdb_representative") == "t"), int(raw_acc.startswith("RS_")), comp, strip_acc_prefix(raw_acc), tax["g"]))

    acc_info: dict[str, tuple[str, str, int]] = {}
    for sp, genomes in by_species.items():
        genomes.sort(key=lambda g: (-g[0], -g[1], -g[2], g[3]))
        for is_rep, _, _, acc, genus in genomes[:MAX_GENOMES_PER_SPECIES]:
            acc_info[acc] = (genus, sp, is_rep)
    print(f"  -> selected {len(acc_info):,} genomes across {len(by_species):,} bacterial species")

    raw_ssu = ref_dir / "raw_ssu.fasta"
    op_raw: dict[str, tuple[str, str, str, int]] = {}
    acc_cnt: dict[str, int] = defaultdict(int)
    print(f"[GTDB] Extracting SSU operons from {ssu_path} ...")
    with open_text(ssu_path) as src, raw_ssu.open("w", encoding="utf-8") as dst:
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
                genus, sp, is_rep = acc_info[cur_acc]
                op_raw[oid] = (cur_acc, genus, sp, is_rep)
                dst.write(f">{oid}\n{seq}\n")

        for line in src:
            if line.startswith(">"):
                flush()
                acc = strip_acc_prefix(line[1:].split("~", 1)[0].split()[0])
                cur_acc = acc if (acc in acc_info and acc_cnt[acc] < MAX_OPERONS_PER_GENOME) else None
                chunks = []
            elif cur_acc is not None:
                chunks.append(line.strip())
        flush()

    print(f"  -> extracted {len(op_raw):,} raw SSU operons; trimming via cutadapt ...")
    trim_operons_cutadapt(raw_ssu, clean_fasta, threads=threads)
    raw_ssu.unlink(missing_ok=True)

    meta: dict[str, tuple[str, str, str]] = {}
    species_seen: set[str] = set()
    with meta_tsv.open("w", encoding="utf-8", newline="") as mf:
        w = csv.writer(mf, delimiter="\t")
        w.writerow(["op_id", "gtdb_accession", "genus", "species", "trimmed_len"])
        for oid, seq in iter_fasta(clean_fasta):
            acc, genus, sp, _ = op_raw[oid]
            meta[oid] = (acc, genus, sp)
            species_seen.add(sp)
            w.writerow([oid, acc, genus, sp, len(seq)])

    print(f"  -> retained {len(meta):,} operons across {len(species_seen):,} species")
    return clean_fasta, meta_tsv, meta


def run_merge_identity_calibration(
    *,
    helper_bin: Path,
    clean_fasta: Path,
    meta: dict[str, tuple[str, str, str]],
    out_dir: Path,
    processor: str,
    seed: int,
    threads: int,
    force: bool,
) -> None:
    work_dir = out_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    knn_nodes, knn_edges = work_dir / "clean_nodes.tsv", work_dir / "clean_edges.bin"
    pairs_tsv, aligned_tsv = work_dir / "candidate_pairs.tsv", work_dir / "aligned_pairs.tsv"
    rng = random.Random(seed + 17)

    if force or not (knn_nodes.exists() and knn_edges.exists()):
        print("[Merge-Identity] Running knn-pairs on clean V1-V9 operons ...")
        subprocess.run(
            [
                str(helper_bin), "knn-pairs", "--input", str(clean_fasta),
                "--nodes-out", str(knn_nodes), "--edges-out", str(knn_edges),
                "--kmer-weight", "8", "--min-df", "1", "--idf-mode", "dataset-sqrt",
                "--bg-pairs", "10000", "--processor", processor, "--seed", str(seed), "-t", str(threads),
            ],
            check=True,
        )

    uid_ops = [[tok.split(":", 1)[0] for tok in r["op_counts"].split(";")] for r in csv.DictReader(knn_nodes.open("r", encoding="utf-8", newline=""), delimiter="\t")]
    exact_pairs = {(o[i], o[j]) for ops in uid_ops if len(ops) > 1 for o in [sorted(ops)[:6]] for i in range(len(o)) for j in range(i + 1, len(o))}
    edges = np.fromfile(knn_edges, dtype=EDGE_DTYPE)
    knn_idx = np.flatnonzero(edges["is_knn"] == 1)
    bg_idx = np.flatnonzero(edges["is_knn"] == 0)

    sp_ids_map: dict[str, int] = {}
    uid_sp = np.empty(len(uid_ops), dtype=np.int32)
    sp_to_uid: dict[int, int] = {}
    for uid, ops in enumerate(uid_ops):
        sps = {meta[o][2] for o in ops}
        if len(sps) > 1:
            uid_sp[uid] = -1
            for sp in sps:
                sp_to_uid.setdefault(sp_ids_map.setdefault(sp, len(sp_ids_map)), uid)
        else:
            sid = sp_ids_map.setdefault(next(iter(sps)), len(sp_ids_map))
            uid_sp[uid] = sid
            sp_to_uid.setdefault(sid, uid)

    knn_e = edges[knn_idx]
    su, sv = uid_sp[knn_e["u"]], uid_sp[knn_e["v"]]
    diff_e = knn_e[(su != sv) | (su < 0) | (sv < 0)]
    src_all = np.concatenate([diff_e["u"], diff_e["v"]])
    dst_all = np.concatenate([diff_e["v"], diff_e["u"]])
    order = np.argsort(np.concatenate([diff_e["sim"], diff_e["sim"]]), kind="mergesort")
    best_nbr = np.full(len(uid_ops), -1, dtype=np.int32)
    best_nbr[src_all[order]] = dst_all[order]

    sister_exact = 0
    sister_pairs: list[tuple[str, str]] = []
    for u in rng.sample(list(sp_to_uid.values()), min(20_000, len(sp_to_uid))):
        if uid_sp[u] < 0:
            sister_exact += 1
        elif best_nbr[u] >= 0:
            a = uid_ops[u][0]
            b = next(o for o in uid_ops[int(best_nbr[u])] if meta[o][2] != meta[a][2])
            sister_pairs.append((a, b) if a < b else (b, a))

    if knn_idx.size > 40_000:
        knn_idx = np.sort(knn_idx[np.linspace(0, knn_idx.size - 1, 40_000, dtype=np.int64)])
    iso_pairs = set(exact_pairs)
    to_align = set(sister_pairs)
    for idx in np.concatenate([knn_idx, bg_idx]):
        a, b = uid_ops[int(edges["u"][idx])][0], uid_ops[int(edges["v"][idx])][0]
        p = (a, b) if a < b else (b, a)
        iso_pairs.add(p)
        to_align.add(p)

    by_genome: dict[str, list[str]] = defaultdict(list)
    by_species: dict[str, list[str]] = defaultdict(list)
    for oid, (acc, _, sp) in meta.items():
        by_genome[acc].append(oid)
        by_species[sp].append(oid)
    intra_pool = [(o[i], o[j]) for ops in by_genome.values() for o in [sorted(ops)] for i in range(len(o)) for j in range(i + 1, len(o))]
    inter_pool = [(o[i], o[j]) for ops in by_species.values() for o in [sorted(ops)] for i in range(len(o)) for j in range(i + 1, len(o)) if meta[o[i]][0] != meta[o[j]][0]]
    to_align.update(rng.sample(intra_pool, min(15_000, len(intra_pool))))
    to_align.update(rng.sample(inter_pool, min(15_000, len(inter_pool))))
    to_align -= exact_pairs

    if force or not aligned_tsv.exists():
        with pairs_tsv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(["seq_a", "seq_b"])
            w.writerows(sorted(to_align))
        print(f"[Merge-Identity] Aligning {len(to_align):,} clean V1-V9 pairs ...")
        subprocess.run([str(helper_bin), "align-pairs", "--fasta", str(clean_fasta), "--pairs", str(pairs_tsv), "--out", str(aligned_tsv), "-t", str(threads)], check=True)

    pair_ids: dict[tuple[str, str], float] = {p: 1.0 for p in exact_pairs}
    with aligned_tsv.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            val = float(r["identity"])
            if val > 0.0:
                a, b = r["seq_a"], r["seq_b"]
                pair_ids[(a, b) if a < b else (b, a)] = val

    intra, inter, iso_d, iso_y = [], [], [], []
    for pair, ident in pair_ids.items():
        acc_a, _, sp_a = meta[pair[0]]
        acc_b, _, sp_b = meta[pair[1]]
        same_sp = sp_a == sp_b
        if same_sp:
            (intra if acc_a == acc_b else inter).append(ident)
        if pair in iso_pairs:
            iso_d.append(max(0.0, 1.0 - ident))
            iso_y.append(0.0 if same_sp else 1.0)

    iso_d_arr, iso_y_arr = np.asarray(iso_d, dtype=np.float64), np.asarray(iso_y, dtype=np.float64)
    intra_arr, inter_arr = np.asarray(intra, dtype=np.float64), np.asarray(inter, dtype=np.float64)
    sister_arr = np.asarray([1.0] * sister_exact + [pair_ids[p] for p in sister_pairs if p in pair_ids], dtype=np.float64)
    cx, cy = fit_isotonic(iso_d_arr, iso_y_arr)

    with (out_dir / "merge_identity_curve.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["distance_1_minus_id", "align_identity", "p_diff_species"])
        for dx, py in zip(cx, cy):
            w.writerow([f"{dx:.6f}", f"{1.0 - dx:.6f}", f"{py:.6f}"])

    with (out_dir / "merge_identity_summary.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["merge_identity", "iso_p_diff_species", "intragenomic_recall", "intergenome_recall", "nearest_sister_false_merge"])
        for thr in (0.998, 0.995, 0.992, 0.990, 0.988, 0.985, 0.980, 0.975, 0.970):
            w.writerow([f"{thr:.3f}", f"{float(np.interp(1.0 - thr, cx, cy)):.4f}", f"{np.mean(intra_arr >= thr):.4f}", f"{np.mean(inter_arr >= thr):.4f}", f"{np.mean(sister_arr >= thr):.4f}"])

    os.environ["MPLBACKEND"] = "Agg"
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-kuickklust")
    from plotnine import aes, coord_cartesian, geom_line, geom_point, geom_vline, ggplot, labs, scale_color_manual, scale_linetype_manual

    id_grid = np.linspace(0.95, 1.0, 251)
    id_pct = id_grid * 100.0
    thr_labels = ["99.5%", "99.0%", "98.5%"]
    thr_df = pd.DataFrame({"thr": [99.5, 99.0, 98.5], "label": pd.Categorical(thr_labels, categories=thr_labels, ordered=True)})
    thr_colors = {"99.5%": "#d62728", "99.0%": "#ff7f0e", "98.5%": "#2ca02c"}
    thr_ltypes = {"99.5%": "dashed", "99.0%": "dashdot", "98.5%": "dotted"}

    iso_id = 1.0 - iso_d_arr
    bins = np.linspace(0.95, 1.0, 51)
    pts = [
        {"id_pct": 100.0 * float(np.mean(iso_id[m])), "val": float(np.mean(iso_y_arr[m]))}
        for i in range(len(bins) - 1)
        if (m := (iso_id >= bins[i]) & (iso_id <= bins[i + 1] if i == len(bins) - 2 else iso_id < bins[i + 1])).sum() >= 15
    ]
    pts_df = pd.DataFrame(pts) if pts else pd.DataFrame(columns=["id_pct", "val"])

    def _panel(ys: np.ndarray, *, color: str, p_title: str, y_label: str, show_legend: bool = False, extra_pts: pd.DataFrame | None = None):
        plt_p = (
            ggplot(pd.DataFrame({"id_pct": id_pct, "val": ys.astype(float)}), aes("id_pct", "val"))
            + geom_line(color=color, size=1.1)
            + geom_vline(aes(xintercept="thr", color="label", linetype="label"), data=thr_df, inherit_aes=False, size=0.7)
            + scale_color_manual(values=thr_colors, name="Identity threshold")
            + scale_linetype_manual(values=thr_ltypes, name="Identity threshold")
            + coord_cartesian(xlim=(95.0, 100.05), ylim=(-0.02, 1.03))
            + labs(x="Pairwise overlap alignment identity (%)", y=y_label, title=p_title)
            + _cal_plot_theme(base_size=10, title_size=10.5, axis_size=9.5, legend_position="right" if show_legend else "none")
        )
        if extra_pts is not None and not extra_pts.empty:
            plt_p = plt_p + geom_point(aes("id_pct", "val"), data=extra_pts, color=color, alpha=0.35, size=1.4, inherit_aes=False)
        return plt_p

    p_a = _panel(np.interp(1.0 - id_grid, cx, cy), color="#1f77b4", p_title="A. Probability of Different Species", y_label="Probability of different GTDB species", extra_pts=pts_df)
    p_b = _panel(np.array([float(np.mean(intra_arr >= t)) for t in id_grid]), color="#1f77b4", p_title=f"B. Intragenomic Operon Recall (n={intra_arr.size:,})", y_label="Proportion of intragenomic variants merged", show_legend=True)
    p_c = _panel(np.array([float(np.mean(inter_arr >= t)) for t in id_grid]), color="#17becf", p_title=f"C. Inter-Genome Same-Species Recall (n={inter_arr.size:,})", y_label="Proportion of inter-genome variants merged")
    p_d = _panel(np.array([float(np.mean(sister_arr >= t)) for t in id_grid]), color="#d62728", p_title=f"D. Nearest-Sister False-Merge Rate (n={sister_arr.size:,})", y_label="Proportion of nearest-sister species merged")

    n_species = len({sp for _, _, sp in meta.values()})
    _save_composed(
        (p_a | p_b) / (p_c | p_d),
        out_dir / "merge_identity_calibration.png",
        title="GTDB r232 Merge-Identity Calibration",
        subtitle=f"Clean V1–V9 16S pairwise alignment across {n_species:,} bacterial species ({len(meta):,} operons)",
        fig_size=(13.6, 8.8),
    )
    print(f"  -> Merge-identity calibration complete ({iso_d_arr.size:,} isotonic pairs)")


def main() -> None:
    p = argparse.ArgumentParser(description="GTDB r232 post-POA --merge-identity calibration.")
    p.add_argument("-o", "--out-dir", type=Path, required=True, help="Output directory")
    p.add_argument("--gtdb-release", default=GTDB_DEFAULT_RELEASE)
    p.add_argument("--metadata", type=Path, default=None, help="Optional local GTDB metadata TSV(.gz) override")
    p.add_argument("--ssu-fasta", type=Path, default=None, help="Optional local GTDB SSU FASTA(.gz) override")
    p.add_argument("--helper-bin", type=Path, default=DEFAULT_HELPER_BIN, help="Path to calibrate_pairs binary")
    p.add_argument("--processor", choices=["cpu", "gpu"], default="cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("-t", "--threads", type=int, default=32)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    clean_fasta, _, meta = prepare_gtdb(
        metadata_path=args.metadata,
        ssu_path=args.ssu_fasta,
        gtdb_release=args.gtdb_release,
        out_dir=args.out_dir,
        threads=args.threads,
        force=args.force,
    )
    run_merge_identity_calibration(
        helper_bin=args.helper_bin,
        clean_fasta=clean_fasta,
        meta=meta,
        out_dir=args.out_dir,
        processor=args.processor,
        seed=args.seed,
        threads=args.threads,
        force=args.force,
    )
    print(f"\nCalibration complete -> {args.out_dir}")


if __name__ == "__main__":
    main()
