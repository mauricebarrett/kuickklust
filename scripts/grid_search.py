#!/usr/bin/env python3
"""Dataset-agnostic parameter grid sweep for kuickklust with phylogenetic & minimap2 evaluation."""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import os
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_lib import (  # noqa: E402
    DatasetSpec,
    bray_curtis,
    classify_fasta_minimap2,
    ensure_minimap2_index,
    evaluate_dataset_phylogeny,
    load_dataset_spec,
    load_emu_db,
    load_gold_standard,
    load_truth_operons,
    normalize_profile,
    parse_counts_tsv,
    parse_kuickklust_log,
    save_stacked_barplot,
    write_tsv,
)

ALL_IDF_MODES = ["dataset", "dataset-sqrt", "none"]
DEFAULT_IDF_MODES = ["dataset-sqrt"]
DEFAULT_KMER_WEIGHTS = [8]
DEFAULT_RBF_BINS = [2]
DEFAULT_VECTOR_DIMS = [2048]
DEFAULT_MIN_SIMILARITIES = [0.65, 0.70, 0.75, 0.80, 0.85]
DEFAULT_RESOLUTIONS = [0.0003, 0.001, 0.003]
DEFAULT_MERGE_IDENTITIES = [0.995]
DEFAULT_CHIMERA_MIN_SCORES = [0.28]
_IDF_SHORT = {"dataset": "ds", "dataset-sqrt": "sqrt", "none": "none"}
_PHYLO_ROUND = {
    "pct_reads_in_tree": 2,
    "weighted_unifrac": 5, "weighted_unifrac_raw": 5, "unweighted_unifrac": 5,
    "true_pd": 4, "obs_pd": 4, "delta_pd": 4,
    "patristic_wmean": 5, "patristic_wmedian": 5, "patristic_wp95": 5, "patristic_max": 5,
    "msa_id_wmean_pct": 3, "msa_id_wmedian_pct": 3, "msa_id_min_pct": 3,
    "pct_reads_ge99p9_id": 2, "pct_reads_ge99p0_id": 2,
    "rep_mean_wunifrac": 5,
}


def build_grid_points(
    *,
    idf_modes: list[str],
    kmer_weights: list[int],
    rbf_bins: list[int],
    vector_dims: list[int],
    min_similarities: list[float],
    resolutions: list[float],
    merge_identities: list[float],
    chimera_min_scores: list[float],
) -> list[dict]:
    return [
        {
            "idf_mode": idf, "kmer_weight": w, "rbf_bins": b, "vector_dim": d,
            "min_similarity": s, "resolution": r, "merge_identity": m, "chimera_min_score": c,
        }
        for idf, w, b, d, s, r, m, c in itertools.product(
            idf_modes, kmer_weights, rbf_bins, vector_dims,
            min_similarities, resolutions, merge_identities, chimera_min_scores,
        )
    ]


def point_tag(pt: dict) -> str:
    return (
        f"w{pt['kmer_weight']}_b{pt['rbf_bins']}_d{pt['vector_dim']}_idf-{pt['idf_mode']}"
        f"_sim{pt['min_similarity']:g}_res{pt['resolution']:g}_id{pt['merge_identity']:g}_ch{pt['chimera_min_score']:g}"
    )


def point_label(pt: dict) -> str:
    return (
        f"{_IDF_SHORT[pt['idf_mode']]} w{pt['kmer_weight']} b{pt['rbf_bins']}\n"
        f"s{pt['min_similarity']:g} r{pt['resolution']:g} id{pt['merge_identity']:g}"
    )


def summarize_run(
    point: dict,
    tag: str,
    run_dir: Path,
    *,
    hits: dict[str, dict],
    mm_meta: dict,
    gold_norm: dict[str, float] | None,
) -> tuple[dict, dict[str, float], list[str], list[tuple[str, list[int]]]]:
    parsed = parse_kuickklust_log(run_dir / "kuickklust.log")
    hnsw_sec = float(parsed["hnsw_sec"])
    isolated_nodes = int(parsed["isolated_nodes"])
    leiden_sec = float(parsed["leiden_sec"])
    total_reads = int(parsed["total_reads"])
    chimeras_removed = int(parsed["chimeras_removed"])
    chimera_reads = int(parsed["chimera_reads"])
    kuickklust_sec = float(parsed["kuickklust_sec"])

    sample_names, count_rows = parse_counts_tsv(run_dir / "counts.tsv")

    species_reads: dict[str, float] = {}
    species_clusters: dict[str, int] = {}
    per_sample_species: dict[str, list[int]] = {}
    cluster_totals: list[int] = []
    identities: list[float] = []
    w_id_num = 0.0
    conf_species: set[str] = set()

    with (run_dir / "cluster_taxonomy.tsv").open("w", encoding="utf-8", newline="") as out_fh:
        w = csv.writer(out_fh, delimiter="\t")
        w.writerow(["cluster_id", "total_reads", "species", "identity", "consensus_frac", "n_top_hits", "genus", "lineage"])
        for cid, s_counts in count_rows:
            tot = sum(s_counts)
            cluster_totals.append(tot)
            h = hits.get(cid)
            if h is not None:
                sp, ident, cfrac, ntop, genus, lineage = (
                    h["species"], float(h["identity"]), float(h["consensus_frac"]), int(h["n_top_hits"]), h["genus"], h["lineage"],
                )
                conf_species.add(sp)
            else:
                sp, ident, cfrac, ntop, genus, lineage = "Unassigned", 0.0, 0.0, 0, "", ""
            identities.append(ident)
            w_id_num += ident * tot
            species_reads[sp] = species_reads.get(sp, 0.0) + tot
            species_clusters[sp] = species_clusters.get(sp, 0) + 1
            vec = per_sample_species.setdefault(sp, [0] * len(sample_names))
            for i, c in enumerate(s_counts):
                vec[i] += c
            w.writerow([cid, tot, sp, f"{ident:.4f}", f"{cfrac:.3f}", ntop, genus, lineage])

    clustered_reads = sum(cluster_totals)
    pct_clustered = 100.0 * clustered_reads / max(1, total_reads)
    n_clusters = len(cluster_totals)
    n_sp_conf = len(conf_species)
    cl_per_sp = n_clusters / n_sp_conf if n_sp_conf else 0.0

    with (run_dir / "species_counts.tsv").open("w", encoding="utf-8", newline="") as sf:
        w = csv.writer(sf, delimiter="\t")
        w.writerow(["species", "total_reads", "n_clusters", *sample_names])
        for sp, rds in sorted(species_reads.items(), key=lambda kv: (-kv[1], kv[0])):
            w.writerow([sp, int(rds), species_clusters[sp], *per_sample_species[sp]])

    obs_norm = normalize_profile(species_reads, drop_unassigned=True)
    if gold_norm:
        bc = bray_curtis(gold_norm, obs_norm)
        hits_gold = sum(1 for sp in gold_norm if sp in conf_species)
        recall_str = f"{hits_gold}/{len(gold_norm)}"
        fp_pct = 100.0 * sum(v for sp, v in obs_norm.items() if sp not in gold_norm)
    else:
        bc, recall_str, fp_pct = float("nan"), "NA", float("nan")

    col_labels = (["Expected\n(Gold)"] if gold_norm else []) + [s if len(s) <= 20 else s[:19] + "…" for s in sample_names]
    col_dicts = ([dict(gold_norm)] if gold_norm else []) + [
        {sp: vec[i] for sp, vec in per_sample_species.items() if vec[i] > 0}
        for i in range(len(sample_names))
    ]
    bc_lbl = f", BC={bc:.4f}" if not math.isnan(bc) else ""
    save_stacked_barplot(
        col_labels,
        col_dicts,
        run_dir / "species_barplot.png",
        title=f"{tag} ({n_clusters} cl, {n_sp_conf} sp, {pct_clustered:.1f}% rds{bc_lbl})",
    )

    row = {
        "tag": tag,
        **point,
        "total_reads": total_reads,
        "clustered_reads": clustered_reads,
        "pct_clustered": round(pct_clustered, 2),
        "isolated_nodes": isolated_nodes,
        "n_clusters": n_clusters,
        "chimeras_removed": chimeras_removed,
        "chimera_reads": chimera_reads,
        "n_species_conf": n_sp_conf,
        "clusters_per_species": round(cl_per_sp, 3),
        "bray_curtis": round(bc, 5) if not math.isnan(bc) else float("nan"),
        "gold_recall": recall_str,
        "false_positive_pct": round(fp_pct, 4) if not math.isnan(fp_pct) else float("nan"),
        "median_identity": round(statistics.median(identities), 4) if identities else 0.0,
        "read_weighted_identity": round(w_id_num / max(1, clustered_reads), 4),
        "tied_clusters": int(mm_meta.get("tied_clusters", 0)),
        "kuickklust_sec": round(kuickklust_sec, 2),
        "hnsw_sec": round(hnsw_sec, 2),
        "leiden_sec": round(leiden_sec, 2),
        "align_sec": round(float(mm_meta.get("align_sec", 0.0)), 2),
    }
    return row, species_reads, sample_names, count_rows


def _finite(val: object, default: float) -> float:
    return float(val) if isinstance(val, (int, float)) and math.isfinite(val) else default


def rank_key(kind: str, row: dict) -> tuple:
    if "weighted_unifrac" in row:
        total_reads = max(1, int(row["total_reads"]))
        bad_cap = ((int(row["clustered_reads"]) + int(row["chimera_reads"])) / total_reads) < 0.85
        wuf = _finite(row.get("weighted_unifrac"), 1.0)
        uuf = _finite(row.get("unweighted_unifrac"), 1.0)
        pat = _finite(row.get("patristic_wmean"), 1.0)
        msa_id = _finite(row.get("msa_id_wmedian_pct"), 0.0)
        return (bad_cap, round(wuf, 4), round(uuf, 3), round(pat, 5), -round(msa_id, 2), float(row["kuickklust_sec"]))

    recall_hits = int(row["gold_recall"].split("/", 1)[0]) if "/" in str(row["gold_recall"]) else row["n_species_conf"]
    fp = _finite(row["false_positive_pct"], 0.0)
    bc = _finite(row["bray_curtis"], 1.0)
    bad_fp = fp >= 0.5
    bad_cap = row["pct_clustered"] < 85.0
    excess_split = max(0.0, row["clusters_per_species"] - 1.0)
    if kind == "real":
        return (bad_fp, bad_cap, -recall_hits, round(fp, 2), round(excess_split, 2), -row["pct_clustered"], row["kuickklust_sec"])
    return (bad_fp, bad_cap, -recall_hits, round(bc + 0.005 * excess_split, 4), bc, row["kuickklust_sec"])


def plot_grid_phylo_summary(rows: list[dict], labels: list[str], out_path: Path, *, title: str) -> None:
    """Render a 4-panel phylogenetic grid-sweep summary via plotnine."""
    if not rows:
        return
    os.environ["MPLBACKEND"] = "Agg"
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-kuickklust")
    import pandas as pd
    from plotnine import (
        aes,
        element_blank,
        element_line,
        element_text,
        facet_wrap,
        geom_line,
        geom_point,
        ggplot,
        labs,
        theme,
        theme_minimal,
    )

    x_labels = labels if len(set(labels)) == len(labels) else [r["tag"] for r in rows]
    panels = [
        ("weighted_unifrac", "A. Weighted UniFrac (lower = better)"),
        ("unweighted_unifrac", "B. Unweighted UniFrac (lower = better)"),
        ("patristic_wmean", "C. Patristic Distance to Truth (lower = better)"),
        ("msa_id_wmedian_pct", "D. Median MSA Consensus Identity % (higher = better)"),
    ]
    recs = []
    for r, lbl in zip(rows, x_labels):
        for key, panel_lbl in panels:
            v = r.get(key)
            if isinstance(v, (int, float)) and math.isfinite(v):
                recs.append({"point": lbl, "metric": panel_lbl, "value": float(v)})
    if not recs:
        return

    df = pd.DataFrame(recs)
    df["point"] = pd.Categorical(df["point"], categories=x_labels, ordered=True)
    df["metric"] = pd.Categorical(df["metric"], categories=[lbl for _, lbl in panels], ordered=True)

    p = ggplot(df, aes("point", "value"))
    if len(rows) > 1:
        p = p + geom_line(aes(group=1), color="#1f77b4", alpha=0.55, size=0.8)
    p = (
        p
        + geom_point(color="#1f77b4", size=2.4)
        + facet_wrap("~metric", scales="free_y", ncol=2)
        + labs(x="", y="", title=title)
        + theme_minimal(base_size=10)
        + theme(
            axis_text_x=element_text(rotation=25, ha="right"),
            axis_line=element_line(color="#333333", size=0.6),
            axis_ticks=element_line(color="#333333", size=0.5),
            panel_grid_minor=element_blank(),
            figure_size=(max(10.5, min(32.0, 0.75 * len(rows) + 5.0)), 7.6),
        )
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    p.save(str(out_path), dpi=180, verbose=False, limitsize=False)


def run_dataset_sweep(
    ds: DatasetSpec,
    out_dir: Path,
    points: list[dict],
    *,
    mm_target: Path,
    tid_to_tax: dict[str, tuple[str, str, str]],
    args: argparse.Namespace,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    gold_norm = load_gold_standard(ds.gold_path) if ds.gold_path else None
    truth_recs, truth_weights = load_truth_operons(ds)
    rows: list[dict] = []
    arm_runs: dict[str, dict] = {}
    pooled_cols = [dict(gold_norm)] if gold_norm else []
    labels = ["Expected\n(Gold)"] if gold_norm else []
    pt_labels: list[str] = []

    print(f"\n=== [{ds.name}] {len(points)} point(s) -> {out_dir} (processor={args.processor}) ===", flush=True)
    for idx, pt in enumerate(points, start=1):
        tag = point_tag(pt)
        run_dir = out_dir / tag
        run_dir.mkdir(parents=True, exist_ok=True)
        print(f"  [{ds.name} {idx}/{len(points)}] {tag}", flush=True)

        if args.force or not all((run_dir / f).exists() for f in ("representatives.fasta", "chimeras.fasta", "counts.tsv", "kuickklust.log")):
            subprocess.run(
                [
                    str(args.binary), "-i", str(ds.reads_dir), "-o", str(run_dir),
                    "--idf-mode", pt["idf_mode"],
                    "--kmer-weight", str(pt["kmer_weight"]), "--rbf-bins", str(pt["rbf_bins"]),
                    "--vector-dim", str(pt["vector_dim"]), "--min-similarity", str(pt["min_similarity"]),
                    "--resolution", str(pt["resolution"]), "--merge-identity", str(pt["merge_identity"]),
                    "--chimera-min-score", str(pt["chimera_min_score"]),
                    "--processor", args.processor, "-t", str(args.threads),
                ],
                check=True,
            )

        hits, mm_meta = classify_fasta_minimap2(
            reps_fasta=run_dir / "representatives.fasta",
            target_path=mm_target,
            tid_to_tax=tid_to_tax,
            out_dir=run_dir,
            minimap2_bin=args.minimap2_bin,
            threads=args.threads,
            min_identity=args.min_identity,
            force=args.force,
        )

        row, pooled_sp, sample_names, count_rows = summarize_run(pt, tag, run_dir, hits=hits, mm_meta=mm_meta, gold_norm=gold_norm)
        rows.append(row)
        arm_runs[tag] = {"reps_fasta": run_dir / "representatives.fasta", "count_rows": count_rows, "samples": sample_names}
        pooled_cols.append(pooled_sp)
        lbl = point_label(pt)
        labels.append(lbl)
        pt_labels.append(lbl)

        ranked = sorted(rows, key=lambda r: rank_key(ds.kind, r))
        write_tsv(out_dir / "grid_summary.tsv", rows)
        write_tsv(out_dir / "grid_ranked.tsv", ranked)
        print(f"    -> BC={row['bray_curtis']} recall={row['gold_recall']} FP={row['false_positive_pct']}% cl={row['n_clusters']} cap={row['pct_clustered']}% t={row['kuickklust_sec']}s", flush=True)

    if truth_recs:
        print(f"  [{ds.name}] evaluating joint phylogeny ({len(arm_runs)} points, max_reps={args.max_phylo_reps}) ...", flush=True)
        phylo_by_arm, _ = evaluate_dataset_phylogeny(
            phylo_dir=out_dir / "phylo",
            truth_recs=truth_recs,
            truth_weights=truth_weights,
            arm_runs=arm_runs,
            max_phylo_reps=args.max_phylo_reps,
            mafft_bin=args.mafft_bin,
            fasttree_bin=args.fasttree_bin,
            threads=args.threads,
            force=args.force,
        )
        if phylo_by_arm:
            for r in rows:
                pm = phylo_by_arm.get(r["tag"])
                if pm:
                    r.update({k: (round(v, _PHYLO_ROUND.get(k, 5)) if math.isfinite(v) else float("nan")) for k, v in pm.items()})
            plot_grid_phylo_summary(
                rows,
                pt_labels,
                out_dir / "grid_phylo_summary.png",
                title=f"KuickKlust Grid Sweep ({ds.name}) — Phylogenetic Evaluation",
            )

    ranked = sorted(rows, key=lambda r: rank_key(ds.kind, r))
    write_tsv(out_dir / "grid_summary.tsv", rows)
    write_tsv(out_dir / "grid_ranked.tsv", ranked)

    anns = ["Gold"] if gold_norm else []
    for row in rows:
        wuf = row.get("weighted_unifrac")
        if isinstance(wuf, (int, float)) and math.isfinite(wuf):
            sub = f"\nwUF={wuf:.3f}"
        elif isinstance(row["bray_curtis"], (int, float)) and math.isfinite(row["bray_curtis"]):
            sub = f"\nBC={row['bray_curtis']:.3f}"
        else:
            sub = ""
        anns.append(f"{row['n_clusters']}c/{row['n_species_conf']}s{sub}")

    save_stacked_barplot(
        labels,
        pooled_cols,
        out_dir / "grid_species_barplot.png",
        title=f"KuickKlust Grid Sweep ({ds.name}) — Pooled Species Composition",
        top_annotations=anns,
    )
    best = ranked[0]
    phylo_txt = (
        f"wUF={best['weighted_unifrac']}, uUF={best['unweighted_unifrac']}, MSA={best['msa_id_wmedian_pct']}%, "
        if "weighted_unifrac" in best
        else ""
    )
    print(f"Top [{ds.name}]: {best['tag']} ({phylo_txt}BC={best['bray_curtis']}, recall={best['gold_recall']}, FP={best['false_positive_pct']}%)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Dataset-agnostic parameter grid sweep for kuickklust (phylogenetic + minimap2 vs. Emu DB).")
    p.add_argument("--datasets", type=Path, nargs="+", required=True, help="Prepared dataset directories (from generate_mock_data.py or download_real_data.py)")
    p.add_argument("-d", "--emu-db", type=Path, required=True, help="GTDB r232 Emu DB dir (species_taxid.fasta & taxonomy.tsv)")
    p.add_argument("-o", "--out-dir", type=Path, default=None, help="Output root directory")
    p.add_argument("--processor", choices=["cpu", "gpu"], default="cpu")
    p.add_argument("--binary", type=Path, default=Path("target/release/kuickklust"))
    p.add_argument("--minimap2-bin", default="minimap2")
    p.add_argument("--mafft-bin", default="mafft")
    p.add_argument("--fasttree-bin", default="FastTreeMP" if shutil.which("FastTreeMP") else "FastTree")
    p.add_argument("--max-phylo-reps", type=int, default=200)
    p.add_argument("--min-identity", type=float, default=0.97)
    p.add_argument("--idf-modes", choices=ALL_IDF_MODES, nargs="+", default=DEFAULT_IDF_MODES)
    p.add_argument("--kmer-weights", type=int, nargs="+", default=DEFAULT_KMER_WEIGHTS)
    p.add_argument("--rbf-bins", type=int, nargs="+", default=DEFAULT_RBF_BINS)
    p.add_argument("--vector-dims", type=int, nargs="+", default=DEFAULT_VECTOR_DIMS)
    p.add_argument("--min-similarities", type=float, nargs="+", default=DEFAULT_MIN_SIMILARITIES)
    p.add_argument("--resolutions", type=float, nargs="+", default=DEFAULT_RESOLUTIONS)
    p.add_argument("--merge-identities", type=float, nargs="+", default=DEFAULT_MERGE_IDENTITIES)
    p.add_argument("--chimera-min-scores", type=float, nargs="+", default=DEFAULT_CHIMERA_MIN_SCORES)
    p.add_argument("-t", "--threads", type=int, default=32)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    if len(args.datasets) > 1 and args.out_dir is None:
        p.error("--out-dir is required when sweeping multiple --datasets")

    emu_fasta, tid_to_tax = load_emu_db(args.emu_db)
    idx_root = args.out_dir if args.out_dir is not None else (load_dataset_spec(args.datasets[0]).root / "grid_search" / args.processor)
    mm_target = ensure_minimap2_index(emu_fasta, idx_root / "_emu_db.mmi", minimap2_bin=args.minimap2_bin, threads=args.threads, force=args.force)

    points = build_grid_points(
        idf_modes=args.idf_modes,
        kmer_weights=args.kmer_weights,
        rbf_bins=args.rbf_bins,
        vector_dims=args.vector_dims,
        min_similarities=args.min_similarities,
        resolutions=args.resolutions,
        merge_identities=args.merge_identities,
        chimera_min_scores=args.chimera_min_scores,
    )
    for ds_path in args.datasets:
        ds = load_dataset_spec(ds_path)
        ds_out = (args.out_dir / ds.name) if args.out_dir else (ds.root / "grid_search" / args.processor)
        run_dataset_sweep(ds, ds_out, points, mm_target=mm_target, tid_to_tax=tid_to_tax, args=args)


if __name__ == "__main__":
    main()
