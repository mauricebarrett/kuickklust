#!/usr/bin/env python3
"""Parameter grid search for kuickklust with pure raxtax classification and stacked barplots."""

import argparse
import csv
import itertools
import math
import re
import statistics
import subprocess
import time
from pathlib import Path

_RE_STAGE3 = re.compile(r"stage 3 .*?done in (?P<t>[0-9.]+)s:.*?isolated=(?P<iso>\d+)")
_RE_STAGE4 = re.compile(r"stage 4 .*?done in (?P<t>[0-9.]+)s:.*?clustered_reads=\d+/(?P<tot>\d+)")
_RE_CHIMERAS = re.compile(r"chimeras=(?P<n>\d+)\s+\((?P<reads>\d+)\s+reads")
_RE_FINISHED = re.compile(r"kuickklust finished in (?P<t>[0-9.]+)s")

_SPECIES_PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#aec7e8",
    "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5", "#9edae5",
    "#393b79",
]
_COLOR_OTHER = "#bdbdbd"
_COLOR_UNASSIGNED = "#525252"

DEFAULT_KMER_WEIGHTS: list[int] = [8]
DEFAULT_RBF_BINS: list[int] = [2, 4]
DEFAULT_VECTOR_DIMS: list[int] = [2048]
DEFAULT_MIN_SIMILARITIES: list[float] = [0.60, 0.65, 0.70]
DEFAULT_RESOLUTIONS: list[float] = [0.0003, 0.001]
DEFAULT_MERGE_IDENTITIES: list[float] = [0.985, 0.99, 0.995]
DEFAULT_CHIMERA_MIN_SCORES: list[float] = [0.28]

TIER_INPUTS: dict[str, str] = {
    "sup_99pct": "synthetic/sup_99pct",
    "real_trimmed": "real_trimmed",
    "hifi_998pct": "synthetic/hifi_998pct",
    "perfect_0pct": "synthetic/perfect_0pct",
}


def parse_raxtax_tsv(tsv_path: Path) -> dict[str, dict]:
    """Parse `raxtax --tsv` (`id, (rank, conf)..., local_sig, global_sig, seq`) into `cluster_id -> best hit`."""
    hits: dict[str, dict] = {}
    with tsv_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            cols = line.rstrip("\r\n").split("\t")
            cluster_id = cols[0].split(";")[0]
            local_sig, global_sig = float(cols[-3]), float(cols[-2])
            ranks = [(cols[i], float(cols[i + 1])) for i in range(1, len(cols) - 3, 2)]
            genus = next((n[3:] for n, _ in ranks if n.startswith("g__")), "")
            species, species_conf = next(((n[3:], c) for n, c in ranks if n.startswith("s__")), ("", 0.0))
            prev = hits.get(cluster_id)
            if prev is None or (species_conf, local_sig) > (prev["species_conf"], prev["local_signal"]):
                hits[cluster_id] = {
                    "lineage": ";".join(n for n, _ in ranks),
                    "genus": genus,
                    "species": species,
                    "species_conf": species_conf,
                    "local_signal": local_sig,
                    "global_signal": global_sig,
                }
    return hits


def save_stacked_barplot(
    col_labels: list[str],
    counts_by_column: list[dict],
    out_path: Path,
    *,
    title: str,
    top_annotations: list[str] | None = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    norm_cols = []
    totals: dict[str, float] = {}
    has_unassigned = False
    for col in counts_by_column:
        col_sum = sum(col.values())
        col_pct = {sp: 100.0 * v / col_sum for sp, v in col.items() if v > 0}
        norm_cols.append(col_pct)
        for sp, pct in col_pct.items():
            if sp == "Unassigned":
                has_unassigned = True
            else:
                totals[sp] = totals.get(sp, 0.0) + pct

    ranked = sorted(totals, key=lambda s: (-totals[s], s))
    other_species = set(ranked[16:])
    taxa_order = list(ranked[:16])
    if other_species:
        taxa_order.append("Other")
    if has_unassigned:
        taxa_order.append("Unassigned")

    pct_series = {t: [0.0] * len(col_labels) for t in taxa_order}
    for col_idx, col_pct in enumerate(norm_cols):
        for sp, pct in col_pct.items():
            bucket = "Unassigned" if sp == "Unassigned" else ("Other" if sp in other_species else sp)
            pct_series[bucket][col_idx] += pct

    fig_w = max(7.5, min(38.0, 0.68 * len(col_labels) + 4.5))
    fig, ax = plt.subplots(figsize=(fig_w, 5.5))
    x = list(range(len(col_labels)))
    bottoms = [0.0] * len(col_labels)

    color_idx = 0
    for taxon in taxa_order:
        if taxon == "Other":
            color = _COLOR_OTHER
        elif taxon == "Unassigned":
            color = _COLOR_UNASSIGNED
        else:
            color = _SPECIES_PALETTE[color_idx % len(_SPECIES_PALETTE)]
            color_idx += 1
        vals = pct_series[taxon]
        ax.bar(x, vals, bottom=bottoms, width=0.72, label=taxon, color=color, edgecolor="white", linewidth=0.3)
        bottoms = [b + v for b, v in zip(bottoms, vals)]

    ann_fs = 6.0 if len(col_labels) > 40 else 7.5
    if top_annotations:
        for xi, note in zip(x, top_annotations):
            ax.text(xi, 101.2, note, ha="center", va="bottom", fontsize=ann_fs, color="#333333")

    ax.set_xticks(x)
    rotation = 0 if len(col_labels) <= 8 and max(len(lbl) for lbl in col_labels) <= 10 else 35
    ax.set_xticklabels(
        col_labels,
        rotation=rotation,
        ha="center" if rotation == 0 else "right",
        fontsize=7.0 if len(col_labels) > 40 else 8.5,
    )
    ax.set_ylim(0, 108 if top_annotations else 102)
    ax.set_ylabel("Relative abundance (%)")
    ax.set_title(title, fontsize=10.5, pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=8, title="Species", title_fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def summarize_run(
    point: dict,
    tag: str,
    run_dir: Path,
    *,
    min_species_conf: float,
    raxtax_sec: float,
    gold: dict[str, float],
) -> tuple[dict, dict[str, int]]:
    log_text = (run_dir / "kuickklust.log").read_text(encoding="utf-8")
    m3 = _RE_STAGE3.search(log_text)
    m4 = _RE_STAGE4.search(log_text)
    m_chim = _RE_CHIMERAS.search(log_text)
    m_fin = _RE_FINISHED.search(log_text)

    hnsw_sec = float(m3.group("t"))
    isolated_nodes = int(m3.group("iso"))
    leiden_sec = float(m4.group("t"))
    total_reads = int(m4.group("tot"))
    chimeras_removed = int(m_chim.group("n")) if m_chim else 0
    chimera_reads = int(m_chim.group("reads")) if m_chim else 0
    kuickklust_sec = float(m_fin.group("t"))

    with (run_dir / "counts.tsv").open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh, delimiter="\t")
        sample_names = next(reader)[1:]
        count_rows = [(row[0], [int(x) for x in row[1:]]) for row in reader]

    tax_hits = parse_raxtax_tsv(run_dir / "raxtax" / "raxtax.tsv")

    species_by_sample: dict[str, list[int]] = {}
    species_clusters: dict[str, int] = {}
    species_reads: dict[str, int] = {}
    all_species: set[str] = set()
    conf_species: set[str] = set()
    cluster_totals: list[int] = []
    species_confs: list[float] = []
    weighted_conf_num = 0.0
    clustered_reads = 0

    with (run_dir / "cluster_taxonomy.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["cluster_id", "total_reads", "species", "species_conf", "genus", "lineage", "local_signal", "global_signal", *sample_names])
        for cluster_id, per_sample in count_rows:
            total = sum(per_sample)
            clustered_reads += total
            cluster_totals.append(total)

            hit = tax_hits[cluster_id]
            raw_sp = hit["species"]
            conf = hit["species_conf"]
            if raw_sp:
                all_species.add(raw_sp)
            species_confs.append(conf)
            weighted_conf_num += conf * total

            assigned = raw_sp if (raw_sp and conf >= min_species_conf) else "Unassigned"
            if assigned != "Unassigned":
                conf_species.add(assigned)

            acc = species_by_sample.setdefault(assigned, [0] * len(sample_names))
            for idx, cnt in enumerate(per_sample):
                acc[idx] += cnt
            species_clusters[assigned] = species_clusters.get(assigned, 0) + 1
            species_reads[assigned] = species_reads.get(assigned, 0) + total

            w.writerow([
                cluster_id, total, assigned, f"{conf:.4f}", hit["genus"], hit["lineage"],
                f"{hit['local_signal']:.4f}", f"{hit['global_signal']:.4f}", *per_sample,
            ])

    sorted_species = sorted(species_by_sample.items(), key=lambda item: (-sum(item[1]), item[0]))
    with (run_dir / "species_counts.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["species", "n_clusters", "total_reads", *sample_names])
        for sp_name, per_sample in sorted_species:
            w.writerow([sp_name, species_clusters[sp_name], sum(per_sample), *per_sample])

    n_clusters = len(count_rows)
    n_species_conf = len(conf_species)
    pct_clustered = 100.0 * clustered_reads / total_reads
    clusters_per_species = n_clusters / n_species_conf
    pct_top_n = 100.0 * sum(sorted(cluster_totals, reverse=True)[:n_species_conf]) / total_reads

    obs_sp_pct = {sp: 100.0 * cnt / clustered_reads for sp, cnt in species_reads.items()}
    bc_keys = set(obs_sp_pct) | set(gold)
    bray_curtis = round(
        sum(abs(obs_sp_pct.get(k, 0.0) - gold.get(k, 0.0)) for k in bc_keys)
        / sum(obs_sp_pct.get(k, 0.0) + gold.get(k, 0.0) for k in bc_keys),
        4,
    )
    fp_reads = sum(cnt for sp, cnt in species_reads.items() if sp != "Unassigned" and sp not in gold)
    false_positive_pct = round(100.0 * fp_reads / clustered_reads, 3)
    gold_recall = f"{len(conf_species & set(gold))}/{len(gold)}"

    per_sample_dicts = [
        dict(gold),
        *[
            {sp: counts[i] for sp, counts in species_by_sample.items() if counts[i] > 0}
            for i in range(len(sample_names))
        ],
    ]
    sample_labels = [s if len(s) <= 20 else s[:19] + "…" for s in sample_names]
    save_stacked_barplot(
        ["Expected\n(Gold)", *sample_labels],
        per_sample_dicts,
        run_dir / "species_barplot.png",
        title=f"{tag}  ({n_clusters} clusters, {n_species_conf} species, {pct_clustered:.1f}% reads, BC={bray_curtis:.4f})",
    )

    cluster_shannon = -sum((c / clustered_reads) * math.log(c / clustered_reads) for c in cluster_totals)
    species_shannon = -sum((c / clustered_reads) * math.log(c / clustered_reads) for c in species_reads.values())
    breakdown = "; ".join(f"{sp}({species_clusters[sp]}:{species_reads[sp]})" for sp, _ in sorted_species[:15])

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
        "n_species_total": len(all_species),
        "n_species_conf": n_species_conf,
        "clusters_per_species": round(clusters_per_species, 3),
        "pct_reads_in_top_n_species": round(pct_top_n, 2),
        "bray_curtis": bray_curtis,
        "gold_recall": gold_recall,
        "false_positive_pct": false_positive_pct,
        "cluster_shannon": round(cluster_shannon, 4),
        "species_shannon": round(species_shannon, 4),
        "median_species_conf": round(statistics.median(species_confs), 4),
        "read_weighted_species_conf": round(weighted_conf_num / clustered_reads, 4),
        "kuickklust_sec": round(kuickklust_sec, 2),
        "hnsw_sec": round(hnsw_sec, 2),
        "leiden_sec": round(leiden_sec, 2),
        "raxtax_sec": round(raxtax_sec, 2),
        "species_breakdown": breakdown,
    }
    return row, species_reads


def rank_key(tier: str, row: dict) -> tuple:
    recall_hits = int(row["gold_recall"].split("/", 1)[0])
    bad_fp = row["false_positive_pct"] >= 0.5
    bad_capture = row["pct_clustered"] < 85.0
    excess_split = max(0.0, row["clusters_per_species"] - 1.0)
    if tier == "real_trimmed":
        return (
            bad_fp,
            bad_capture,
            -recall_hits,
            round(row["false_positive_pct"], 2),
            round(excess_split, 2),
            -row["pct_clustered"],
            row["kuickklust_sec"],
        )
    composite = round(row["bray_curtis"] + 0.005 * excess_split, 4)
    return (bad_fp, bad_capture, -recall_hits, composite, row["bray_curtis"], row["kuickklust_sec"])


def main() -> None:
    p = argparse.ArgumentParser(description="Run a resumable kuickklust parameter grid search across GutMock tiers.")
    p.add_argument("-i", "--input", type=Path, required=True, help="Output directory from prepare_gutmock_benchmark.py")
    p.add_argument("-d", "--raxtax-db", type=Path, required=True, help="Path to raxtax reference DB")
    p.add_argument("-o", "--out-dir", type=Path, default=None, help="Output root directory (default: <input>/grid_search/<processor>)")
    p.add_argument("-t", "--threads", type=int, default=32)
    p.add_argument("--processor", choices=["cpu", "gpu"], default="cpu")
    p.add_argument("--binary", type=Path, default=Path("target/release/kuickklust"))
    p.add_argument("--min-species-conf", type=float, default=0.5)
    p.add_argument("--force", action="store_true", help="Re-run even if outputs already exist")
    p.add_argument("--kmer-weights", type=int, nargs="+", default=DEFAULT_KMER_WEIGHTS)
    p.add_argument("--rbf-bins", type=int, nargs="+", default=DEFAULT_RBF_BINS)
    p.add_argument("--vector-dims", type=int, nargs="+", default=DEFAULT_VECTOR_DIMS)
    p.add_argument("--min-similarities", type=float, nargs="+", default=DEFAULT_MIN_SIMILARITIES)
    p.add_argument("--resolutions", type=float, nargs="+", default=DEFAULT_RESOLUTIONS)
    p.add_argument("--merge-identities", type=float, nargs="+", default=DEFAULT_MERGE_IDENTITIES)
    p.add_argument("--chimera-min-scores", type=float, nargs="+", default=DEFAULT_CHIMERA_MIN_SCORES)
    args = p.parse_args()

    out_root = args.out_dir or (args.input / "grid_search" / args.processor)

    raw_gold: dict[str, float] = {}
    with (args.input / "gold_standard.tsv").open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            raw_gold[r["species"]] = raw_gold.get(r["species"], 0.0) + float(r["expected_pct"])
    gold_sum = sum(raw_gold.values())
    gold = {k: 100.0 * v / gold_sum for k, v in raw_gold.items()}

    points = [
        {
            "kmer_weight": w,
            "rbf_bins": bins,
            "vector_dim": vdim,
            "min_similarity": min_sim,
            "resolution": res,
            "merge_identity": merge_id,
            "chimera_min_score": chim_score,
        }
        for w, bins, vdim, min_sim, res, merge_id, chim_score in itertools.product(
            args.kmer_weights,
            args.rbf_bins,
            args.vector_dims,
            args.min_similarities,
            args.resolutions,
            args.merge_identities,
            args.chimera_min_scores,
        )
    ]

    for tier, rel_input in TIER_INPUTS.items():
        tier_in = args.input / rel_input
        tier_out = out_root / tier
        tier_out.mkdir(parents=True, exist_ok=True)
        summary_path = tier_out / "grid_summary.tsv"
        ranked_path = tier_out / "grid_ranked.tsv"

        rows: list[dict] = []
        pooled_by_point: list[dict] = [dict(gold)]
        labels_by_point: list[str] = ["Expected\n(Gold)"]
        annotations_by_point: list[str] = ["Gold\nBC=0.000"]

        print(f"\n=== [{tier}] {len(points)} grid point(s) -> {tier_out} (processor={args.processor}) ===", flush=True)

        for idx, point in enumerate(points, start=1):
            tag = (
                f"w{point['kmer_weight']}_b{point['rbf_bins']}_d{point['vector_dim']}"
                f"_sim{point['min_similarity']:g}_res{point['resolution']:g}"
                f"_id{point['merge_identity']:g}_ch{point['chimera_min_score']:g}"
            )
            print(f"\n[{tier} {idx}/{len(points)}] {tag}", flush=True)

            run_dir = tier_out / tag
            run_dir.mkdir(parents=True, exist_ok=True)
            reps_fasta = run_dir / "representatives.fasta"
            if args.force or not all((run_dir / f).exists() for f in ("representatives.fasta", "chimeras.fasta", "counts.tsv", "kuickklust.log")):
                subprocess.run(
                    [
                        str(args.binary),
                        "-i", str(tier_in),
                        "-o", str(run_dir),
                        "--kmer-weight", str(point["kmer_weight"]),
                        "--rbf-bins", str(point["rbf_bins"]),
                        "--vector-dim", str(point["vector_dim"]),
                        "--min-similarity", str(point["min_similarity"]),
                        "--resolution", str(point["resolution"]),
                        "--merge-identity", str(point["merge_identity"]),
                        "--chimera-min-score", str(point["chimera_min_score"]),
                        "--processor", args.processor,
                        "--threads", str(args.threads),
                    ],
                    check=True,
                )

            raxtax_dir = run_dir / "raxtax"
            raxtax_sec = 0.0
            if args.force or not (raxtax_dir / "raxtax.tsv").exists():
                t0 = time.perf_counter()
                subprocess.run(
                    [
                        "raxtax",
                        "-d", str(args.raxtax_db),
                        "-i", str(reps_fasta),
                        "-o", str(raxtax_dir),
                        "-t", str(args.threads),
                        "--tsv",
                        "--redo",
                    ],
                    check=True,
                )
                raxtax_sec = time.perf_counter() - t0

            row, pooled_species = summarize_run(
                point,
                tag,
                run_dir,
                min_species_conf=args.min_species_conf,
                raxtax_sec=raxtax_sec,
                gold=gold,
            )
            rows.append(row)
            pooled_by_point.append(pooled_species)
            labels_by_point.append(
                f"w{point['kmer_weight']} b{point['rbf_bins']} d{point['vector_dim']}\n"
                f"s{point['min_similarity']:g} r{point['resolution']:g} id{point['merge_identity']:g} c{point['chimera_min_score']:g}"
            )
            annotations_by_point.append(f"{row['n_clusters']}c/{row['n_species_conf']}s\nBC={row['bray_curtis']:.3f}")

            ranked_rows = sorted(rows, key=lambda r: rank_key(tier, r))
            for out_tsv, data in ((summary_path, rows), (ranked_path, ranked_rows)):
                with out_tsv.open("w", encoding="utf-8", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(data[0].keys()), delimiter="\t")
                    w.writeheader()
                    w.writerows(data)

            print(
                f"  -> BC={row['bray_curtis']} recall={row['gold_recall']} FP={row['false_positive_pct']}% "
                f"clusters={row['n_clusters']} chim={row['chimeras_removed']}({row['chimera_reads']}r) "
                f"species(conf)={row['n_species_conf']} ({row['clusters_per_species']} cl/sp) "
                f"clustered={row['pct_clustered']}% time={row['kuickklust_sec']}s+{row['raxtax_sec']}s",
                flush=True,
            )

        grid_plot = tier_out / "grid_species_barplot.png"
        save_stacked_barplot(
            labels_by_point,
            pooled_by_point,
            grid_plot,
            title=f"KuickKlust Grid Search ({tier}) — Pooled Species Composition",
            top_annotations=annotations_by_point,
        )
        best = ranked_rows[0]
        print(
            f"Top [{tier}]: {best['tag']} "
            f"(BC={best['bray_curtis']}, recall={best['gold_recall']}, FP={best['false_positive_pct']}%, "
            f"clustered={best['pct_clustered']}%, {best['clusters_per_species']} cl/sp)\n"
            f"Wrote {len(rows)} grid result(s) to {summary_path}, {ranked_path}, and {grid_plot}",
            flush=True,
        )


if __name__ == "__main__":
    main()
