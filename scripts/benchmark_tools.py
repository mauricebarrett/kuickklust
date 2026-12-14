#!/usr/bin/env python3
"""Dataset-agnostic phylogenetic clustering (Axis 1) & 3-way species benchmark (Axis 2): KuickKlust vs. VSEARCH vs. Emu."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_lib import (  # noqa: E402
    NON_TAXON_LABELS,
    DatasetSpec,
    Node,
    classify_fasta_minimap2,
    compute_detection_metrics,
    compute_ecological_metrics,
    ensure_minimap2_index,
    evaluate_dataset_phylogeny,
    iter_fasta,
    list_fastqs,
    load_dataset_spec,
    load_emu_db,
    load_gold_standard,
    load_truth_operons,
    normalize_profile,
    normalize_taxon,
    parse_counts_tsv,
    parse_kuickklust_log,
    replicate_consistency_bc,
    run_timed,
    save_stacked_barplot,
    write_tsv,
)

CLUSTER_ARMS = ("kuickklust", "vsearch_97", "vsearch_99")
ARM_LABELS = {
    "kuickklust": "KuickKlust",
    "vsearch_97": "VSEARCH (97%)",
    "vsearch_99": "VSEARCH (99%)",
    "emu": "Emu",
}
ARM_COLORS = {
    "kuickklust": "#1f77b4",
    "vsearch_97": "#2ca02c",
    "vsearch_99": "#ff7f0e",
    "emu": "#d62728",
}


# ---------------------------------------------------------------------------
# Tool runners: KuickKlust, VSEARCH, minimap2 classifier, and Emu
# ---------------------------------------------------------------------------

def run_kuickklust(
    *,
    reads_dir: Path,
    run_dir: Path,
    kuickklust_bin: Path,
    processor: str,
    preset: str,
    threads: int,
    force: bool,
) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    meta_path = run_dir / "cluster_meta.json"
    ready = all((run_dir / f).exists() for f in ("representatives.fasta", "counts.tsv", "kuickklust.log", "cluster_meta.json"))

    if force or not ready:
        sec, rss = run_timed(
            [str(kuickklust_bin), "-i", str(reads_dir), "-o", str(run_dir), "--preset", preset, "--processor", processor, "-t", str(threads)]
        )
        parsed = parse_kuickklust_log(run_dir / "kuickklust.log")
        meta = {
            "cluster_sec": round(sec, 4),
            "cluster_rss_mb": round(rss, 2),
            "chimeras_removed": parsed["chimeras_removed"],
            "chimera_reads": parsed["chimera_reads"],
            "sample_totals": parsed["sample_totals"],
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    else:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    samples, count_rows = parse_counts_tsv(run_dir / "counts.tsv")
    return {**meta, "samples": samples, "count_rows": count_rows, "reps_fasta": run_dir / "representatives.fasta"}


def _stream_fastqs_to_labeled_fasta(fastqs: list[tuple[str, Path]], out_fa: Path) -> dict[str, int]:
    totals: dict[str, int] = {}
    with out_fa.open("w", encoding="utf-8") as dst:
        for s_idx, (s_name, fpath) in enumerate(fastqs):
            n = 0
            opener = (lambda p: gzip.open(p, "rt", encoding="utf-8")) if fpath.name.endswith(".gz") else (lambda p: p.open("r", encoding="utf-8"))
            with opener(fpath) as src:
                first = src.readline()
                if not first:
                    totals[s_name] = 0
                    continue
                if first.startswith("@"):
                    seq = src.readline().strip()
                    src.readline()
                    src.readline()
                    n += 1
                    dst.write(f">s{s_idx}_{n}\n{seq}\n")
                    while src.readline():
                        seq = src.readline().strip()
                        src.readline()
                        src.readline()
                        n += 1
                        dst.write(f">s{s_idx}_{n}\n{seq}\n")
                else:
                    chunks: list[str] = []
                    for line in src:
                        if line.startswith(">"):
                            n += 1
                            dst.write(f">s{s_idx}_{n}\n{''.join(chunks)}\n")
                            chunks = []
                        else:
                            chunks.append(line.strip())
                    if chunks:
                        n += 1
                        dst.write(f">s{s_idx}_{n}\n{''.join(chunks)}\n")
            totals[s_name] = n
    return totals


def run_vsearch(
    *,
    reads_dir: Path,
    run_dir: Path,
    identity: float,
    vsearch_bin: str,
    threads: int,
    force: bool,
) -> dict:
    """VSEARCH pipeline: derep_fulllength -> cluster_size --consout --uc -> sortbysize --minsize 3 -> uchime_denovo."""
    run_dir.mkdir(parents=True, exist_ok=True)
    meta_path, reps_fa, counts_tsv = run_dir / "cluster_meta.json", run_dir / "representatives.fasta", run_dir / "counts.tsv"

    if force or not all(p.exists() for p in (reps_fa, counts_tsv, meta_path)):
        fastqs = list_fastqs(reads_dir)
        sample_names = [s for s, _ in fastqs]
        n_samples = len(sample_names)
        all_fa = run_dir / "_all_reads.fasta"
        derep_fa, derep_uc = run_dir / "_derep.fasta", run_dir / "_derep.uc"
        raw_cons_fa, clust_uc = run_dir / "_raw_cons.fasta", run_dir / "_clust.uc"
        filt_fa, nonchim_fa, chim_fa = run_dir / "_filt.fasta", run_dir / "_nonchim.fasta", run_dir / "_chim.fasta"

        t0 = time.perf_counter()
        sample_totals = _stream_fastqs_to_labeled_fasta(fastqs, all_fa)
        prep_sec = time.perf_counter() - t0

        d_sec, d_rss = run_timed([vsearch_bin, "--derep_fulllength", str(all_fa), "--output", str(derep_fa), "--uc", str(derep_uc), "--sizeout", "--quiet"])
        c_sec, c_rss = run_timed([
            vsearch_bin, "--cluster_size", str(derep_fa), "--id", f"{identity:.4f}", "--iddef", "2", "--strand", "plus",
            "--sizein", "--sizeout", "--consout", str(raw_cons_fa), "--uc", str(clust_uc), "--threads", str(threads), "--quiet",
        ])
        s_sec, s_rss = run_timed([vsearch_bin, "--sortbysize", str(raw_cons_fa), "--minsize", "3", "--sizein", "--sizeout", "--output", str(filt_fa), "--quiet"])
        if filt_fa.exists() and filt_fa.stat().st_size > 0:
            u_sec, u_rss = run_timed([
                vsearch_bin, "--uchime_denovo", str(filt_fa), "--sizein", "--sizeout",
                "--nonchimeras", str(nonchim_fa), "--chimeras", str(chim_fa), "--quiet",
            ])
        else:
            u_sec, u_rss = 0.0, 0.0
            nonchim_fa.write_text("", encoding="utf-8")
            chim_fa.write_text("", encoding="utf-8")

        derep_counts: dict[str, list[int]] = {}
        with derep_uc.open("r", encoding="utf-8") as fh:
            for ln in fh:
                if ln.startswith(("S\t", "H\t")):
                    cols = ln.rstrip("\r\n").split("\t")
                    s_idx = int(cols[8][1 : cols[8].index("_")])
                    seed = cols[8] if cols[0] == "S" else cols[9]
                    vec = derep_counts.get(seed)
                    if vec is None:
                        vec = [0] * n_samples
                        derep_counts[seed] = vec
                    vec[s_idx] += 1

        cluster_counts: dict[str, list[int]] = {}
        with clust_uc.open("r", encoding="utf-8") as fh:
            for ln in fh:
                if ln.startswith(("S\t", "H\t")):
                    cols = ln.rstrip("\r\n").split("\t")
                    member = cols[8].split(";", 1)[0]
                    seed = member if cols[0] == "S" else cols[9].split(";", 1)[0]
                    c_vec = cluster_counts.setdefault(seed, [0] * n_samples)
                    m_vec = derep_counts.get(member)
                    if m_vec is not None:
                        for i in range(n_samples):
                            c_vec[i] += m_vec[i]

        def extract_centroid(hdr: str) -> str:
            return hdr.split(";", 1)[0].removeprefix("centroid=")

        nonchim_recs = iter_fasta(nonchim_fa) if nonchim_fa.exists() else []
        chim_recs = iter_fasta(chim_fa) if chim_fa.exists() else []
        chim_reads = sum(sum(cluster_counts.get(extract_centroid(h), [])) for h, _ in chim_recs)
        ranked_otus = sorted(
            [
                (sum(vec), extract_centroid(hdr), vec, seq)
                for hdr, seq in nonchim_recs
                for vec in [cluster_counts.get(extract_centroid(hdr), [0] * n_samples)]
                if sum(vec) >= 3
            ],
            key=lambda x: (-x[0], x[1]),
        )
        with reps_fa.open("w", encoding="utf-8") as rf, counts_tsv.open("w", encoding="utf-8", newline="") as cf:
            w = csv.writer(cf, delimiter="\t")
            w.writerow(["cluster_id", *sample_names])
            for idx, (tot, _, vec, seq) in enumerate(ranked_otus, start=1):
                oid = f"otu_{idx:05d}"
                rf.write(f">{oid};size={tot}\n{seq}\n")
                w.writerow([oid, *vec])

        for tmp in (all_fa, derep_fa, derep_uc, raw_cons_fa, clust_uc, filt_fa, nonchim_fa, chim_fa):
            tmp.unlink(missing_ok=True)

        meta = {
            "cluster_sec": round(prep_sec + d_sec + c_sec + s_sec + u_sec, 4),
            "cluster_rss_mb": round(max(d_rss, c_rss, s_rss, u_rss), 2),
            "chimeras_removed": len(chim_recs),
            "chimera_reads": chim_reads,
            "sample_totals": sample_totals,
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    else:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    samples, count_rows = parse_counts_tsv(counts_tsv)
    return {**meta, "samples": samples, "count_rows": count_rows, "reps_fasta": reps_fa}


def classify_reps_minimap2(
    *,
    reps_fasta: Path,
    count_rows: list[tuple[str, list[int]]],
    samples: list[str],
    sample_totals: dict[str, int],
    target_path: Path,
    tid_to_tax: dict[str, tuple[str, str, str]],
    out_dir: Path,
    minimap2_bin: str,
    threads: int,
    force: bool,
) -> dict:
    """Strict CIGAR minimap2 classification against `emu_db/species_taxid.fasta` (or prebuilt `.mmi`)."""
    hits, mm_meta = classify_fasta_minimap2(
        reps_fasta=reps_fasta,
        target_path=target_path,
        tid_to_tax=tid_to_tax,
        out_dir=out_dir,
        minimap2_bin=minimap2_bin,
        threads=threads,
        force=force,
    )
    per_sample: dict[str, dict[str, float]] = {s: defaultdict(float) for s in samples}
    for cid, vec in count_rows:
        sp = hits[cid]["species"] if cid in hits else "Unassigned"
        for s_name, cnt in zip(samples, vec):
            if cnt > 0:
                per_sample[s_name][sp] += float(cnt)
    for s_name in samples:
        dropped = max(0.0, sample_totals.get(s_name, int(sum(per_sample[s_name].values()))) - sum(per_sample[s_name].values()))
        if dropped > 0.0:
            per_sample[s_name]["Unassigned"] += dropped

    return {**mm_meta, "per_sample_species": {s: dict(d) for s, d in per_sample.items()}, "sample_totals": sample_totals}


def parse_emu_tsv(tsv_path: Path) -> tuple[dict[str, float], int]:
    sp_counts: dict[str, float] = {}
    unassigned = 0.0
    with tsv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            tid = (row.get("tax_id") or "").strip()
            cnt_s = (row.get("estimated counts") or "").strip()
            cnt = float(cnt_s) if cnt_s and cnt_s != "-" else 0.0
            if tid in ("unmapped", "mapped_filtered", "mapped_unclassified"):
                unassigned += cnt
                continue
            sp = normalize_taxon(row.get("species") or "")
            if sp and cnt > 0.0:
                sp_counts[sp] = sp_counts.get(sp, 0.0) + cnt
    total = int(round(sum(sp_counts.values()) + unassigned))
    if unassigned > 0.0:
        sp_counts["Unassigned"] = unassigned
    return sp_counts, total


def run_emu(
    *,
    reads_dir: Path,
    run_dir: Path,
    emu_db: Path,
    emu_bin: str,
    emu_type: str,
    min_abundance: float,
    threads: int,
    force: bool,
) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    fastqs = list_fastqs(reads_dir)
    samples = [s for s, _ in fastqs]
    meta_path = run_dir / "emu_meta.json"

    if force or not meta_path.exists() or not all((run_dir / f"{s}_rel-abundance.tsv").exists() for s in samples):
        emu_sec, peak_rss = 0.0, 0.0
        for s_name, fq_path in fastqs:
            sec, rss = run_timed([
                emu_bin, "abundance", "--type", emu_type, "--db", str(emu_db),
                "--min-abundance", str(min_abundance), "--keep-counts",
                "--threads", str(threads), "--output-dir", str(run_dir), "--output-basename", s_name, str(fq_path),
            ])
            emu_sec += sec
            peak_rss = max(peak_rss, rss)
        combine_sec = 0.0
        if len(fastqs) > 1:
            c_sec, c_rss = run_timed([emu_bin, "combine-outputs", str(run_dir), "species", "--counts"])
            combine_sec, peak_rss = c_sec, max(peak_rss, c_rss)
        meta = {"emu_sec": round(emu_sec, 4), "combine_sec": round(combine_sec, 4), "total_sec": round(emu_sec + combine_sec, 4), "peak_rss_mb": round(peak_rss, 2)}
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    else:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    per_sample, sample_totals = {}, {}
    for s_name in samples:
        thresh_tsv = run_dir / f"{s_name}_rel-abundance-threshold-{min_abundance}.tsv"
        sp_map, tot = parse_emu_tsv(thresh_tsv if thresh_tsv.exists() else run_dir / f"{s_name}_rel-abundance.tsv")
        per_sample[s_name] = sp_map
        sample_totals[s_name] = tot
    return {**meta, "samples": samples, "per_sample_species": per_sample, "sample_totals": sample_totals}


# ---------------------------------------------------------------------------
# Declarative plotnine figures (zero direct matplotlib calls)
# ---------------------------------------------------------------------------

def _plot_metric_grid(rows: list[dict], arms: list[str], panels: list[tuple[str, str]], title: str, out_path: Path) -> None:
    if not rows:
        return
    os.environ["MPLBACKEND"] = "Agg"
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-kuickklust")
    from plotnine import aes, element_blank, element_line, element_text, facet_wrap, geom_col, ggplot, labs, position_dodge, scale_fill_manual, theme, theme_minimal

    ds_order = list(dict.fromkeys(r["dataset"] for r in rows))
    panel_order = [lbl for _, lbl in panels]
    arm_labels = [ARM_LABELS[a] for a in arms]
    color_map = {ARM_LABELS[a]: ARM_COLORS[a] for a in arms}

    recs = []
    for r in rows:
        if r["arm"] not in arms:
            continue
        for key, lbl in panels:
            v = r.get(key)
            if v is not None and not (isinstance(v, float) and math.isnan(v)):
                recs.append({"dataset": r["dataset"], "arm": ARM_LABELS[r["arm"]], "metric": lbl, "value": float(v)})
    if not recs:
        return

    df = pd.DataFrame(recs)
    df["dataset"] = pd.Categorical(df["dataset"], categories=ds_order, ordered=True)
    df["arm"] = pd.Categorical(df["arm"], categories=arm_labels, ordered=True)
    df["metric"] = pd.Categorical(df["metric"], categories=panel_order, ordered=True)

    p = (
        ggplot(df, aes("dataset", "value", fill="arm"))
        + geom_col(position=position_dodge(width=0.78), width=0.72)
        + scale_fill_manual(values=color_map, name="Method")
        + facet_wrap("~metric", scales="free_y", ncol=2)
        + labs(x="", y="", title=title)
        + theme_minimal(base_size=10)
        + theme(
            axis_text_x=element_text(rotation=20, ha="right"),
            axis_line=element_line(color="#333333", size=0.6),
            axis_ticks=element_line(color="#333333", size=0.5),
            panel_grid_minor=element_blank(),
            legend_position="top",
            figure_size=(max(10.5, 1.8 * len(ds_order) + 6.5), 7.6),
        )
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    p.save(str(out_path), dpi=180, verbose=False, limitsize=False)


def plot_phylo_tree(root: Node, out_path: Path, title: str) -> None:
    """Render midpoint-rooted joint 16S phylogeny via plotnine geom_segment + geom_point."""
    os.environ["MPLBACKEND"] = "Agg"
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-kuickklust")
    from plotnine import aes, element_blank, element_line, geom_point, geom_segment, ggplot, labs, scale_color_manual, scale_shape_manual, theme, theme_minimal

    x_pos: dict[int, float] = {}
    y_pos: dict[int, float] = {}
    order: list[Node] = []
    stk: list[tuple[Node, float]] = [(root, 0.0)]
    while stk:
        nd, x = stk.pop()
        x_pos[id(nd)] = x
        order.append(nd)
        for ch in reversed(nd.children):
            stk.append((ch, x + max(0.0, ch.length)))

    y_next = 0
    for nd in reversed(order):
        if nd.is_leaf:
            y_pos[id(nd)] = float(y_next)
            y_next += 1
        else:
            ys = [y_pos[id(c)] for c in nd.children]
            y_pos[id(nd)] = 0.5 * (min(ys) + max(ys))

    segs, tips = [], []
    counts: dict[str, int] = defaultdict(int)
    for nd in order:
        px, py = x_pos[id(nd)], y_pos[id(nd)]
        if nd.children:
            cys = [y_pos[id(c)] for c in nd.children]
            segs.append({"x": px, "y": min(cys), "xend": px, "yend": max(cys)})
            for c in nd.children:
                segs.append({"x": px, "y": y_pos[id(c)], "xend": x_pos[id(c)], "yend": y_pos[id(c)]})
        elif nd.name:
            grp = "truth" if nd.name.startswith("T__") else nd.name.split("__", 1)[0].removeprefix("A_")
            counts[grp] += 1
            tips.append({"x": px, "y": py, "grp": grp})

    grp_order = ["truth", "kuickklust", "vsearch_97", "vsearch_99"]
    lbl_map = {
        "truth": f"True operons (n={counts['truth']})",
        "kuickklust": f"{ARM_LABELS['kuickklust']} (n={counts['kuickklust']})",
        "vsearch_97": f"VSEARCH 97% (n={counts['vsearch_97']})",
        "vsearch_99": f"VSEARCH 99% (n={counts['vsearch_99']})",
    }
    present = [lbl_map[g] for g in grp_order if counts[g] > 0]
    color_map = {lbl_map["truth"]: "#111111", **{lbl_map[a]: ARM_COLORS[a] for a in CLUSTER_ARMS}}
    shape_map = {lbl_map["truth"]: "D", lbl_map["kuickklust"]: "o", lbl_map["vsearch_97"]: "^", lbl_map["vsearch_99"]: "s"}

    seg_df = pd.DataFrame(segs)
    tip_df = pd.DataFrame([{**t, "group": lbl_map[t["grp"]]} for t in tips if t["grp"] in lbl_map])
    tip_df["group"] = pd.Categorical(tip_df["group"], categories=present, ordered=True)

    fig_h = max(7.0, min(20.0, 0.014 * max(1, y_next) + 4.5))
    p = (
        ggplot()
        + geom_segment(aes("x", "y", xend="xend", yend="yend"), data=seg_df, color="#999999", size=0.25)
        + geom_point(aes("x", "y", color="group", shape="group"), data=tip_df, size=1.4, alpha=0.85)
        + scale_color_manual(values=color_map, name="")
        + scale_shape_manual(values=shape_map, name="")
        + labs(x="Substitutions / site (midpoint-rooted FastTree GTR)", y="", title=title)
        + theme_minimal(base_size=10)
        + theme(
            axis_text_y=element_blank(),
            axis_line_x=element_line(color="#333333", size=0.6),
            axis_ticks_major_x=element_line(color="#333333", size=0.5),
            panel_grid_major_y=element_blank(),
            panel_grid_minor=element_blank(),
            legend_position="top",
            figure_size=(11.0, fig_h),
        )
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    p.save(str(out_path), dpi=180, verbose=False, limitsize=False)


# ---------------------------------------------------------------------------
# Main benchmark orchestrator
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Dataset-agnostic phylogenetic & 3-way species benchmark (KuickKlust vs. VSEARCH vs. Emu).")
    p.add_argument("--datasets", type=Path, nargs="+", required=True, help="Prepared dataset directories")
    p.add_argument("--emu-db", type=Path, required=True, help="GTDB r232 Emu DB dir (species_taxid.fasta & taxonomy.tsv)")
    p.add_argument("-o", "--out-dir", type=Path, required=True, help="Output directory")
    p.add_argument("--processor", choices=["cpu", "gpu"], default="cpu", help="KuickKlust processor backend [cpu]")
    p.add_argument("--binary", type=Path, default=Path("target/release/kuickklust"))
    p.add_argument("--vsearch-bin", default="vsearch")
    p.add_argument("--minimap2-bin", default="minimap2")
    p.add_argument("--emu-bin", default="emu")
    p.add_argument("--mafft-bin", default="mafft")
    p.add_argument("--fasttree-bin", default="FastTreeMP" if shutil.which("FastTreeMP") else "FastTree")
    p.add_argument("--emu-min-abundance", type=float, default=0.0001)
    p.add_argument("--max-phylo-reps", type=int, default=2500)
    p.add_argument("-t", "--threads", type=int, default=os.cpu_count() or 16)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    ARM_LABELS["kuickklust"] = f"KuickKlust ({args.processor.upper()})"
    out_dir = args.out_dir
    runs_dir = out_dir / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)

    emu_fasta, tid_to_tax = load_emu_db(args.emu_db)
    mm_target = ensure_minimap2_index(emu_fasta, out_dir / "_emu_db.mmi", minimap2_bin=args.minimap2_bin, threads=args.threads, force=args.force)

    phylo_rows: list[dict] = []
    species_rows: list[dict] = []
    per_sp_rows: list[dict] = []
    tree_for_fig3: tuple[str, Node] | None = None

    for ds_path in args.datasets:
        ds: DatasetSpec = load_dataset_spec(ds_path)
        preset = "hifi" if ds.error_profile == "hifi" else "ont-sup"
        emu_type = "map-hifi" if ds.error_profile == "hifi" else "map-ont"
        gold_norm = load_gold_standard(ds.gold_path) if ds.gold_path else None
        truth_recs, truth_weights = load_truth_operons(ds)

        print(f"\n=== [{ds.name}] ({ds.kind}, {ds.error_profile}) {ds.reads_dir} ===", flush=True)
        arm_runs: dict[str, dict] = {}
        arm_species_pooled: dict[str, dict[str, float]] = {}

        # 1. Run clustering arms
        for arm in CLUSTER_ARMS:
            rdir = runs_dir / ds.name / arm
            if arm == "kuickklust":
                arm_runs[arm] = run_kuickklust(reads_dir=ds.reads_dir, run_dir=rdir, kuickklust_bin=args.binary, processor=args.processor, preset=preset, threads=args.threads, force=args.force)
            else:
                ident = 0.97 if arm == "vsearch_97" else 0.99
                arm_runs[arm] = run_vsearch(reads_dir=ds.reads_dir, run_dir=rdir, identity=ident, vsearch_bin=args.vsearch_bin, threads=args.threads, force=args.force)

        # 2. Axis 1 — Phylogenetic sequence-level evaluation (if truth operons exist)
        if truth_recs:
            phylo_by_arm, rooted = evaluate_dataset_phylogeny(
                phylo_dir=out_dir / "phylo" / ds.name,
                truth_recs=truth_recs, truth_weights=truth_weights, arm_runs=arm_runs,
                max_phylo_reps=args.max_phylo_reps, mafft_bin=args.mafft_bin, fasttree_bin=args.fasttree_bin,
                threads=args.threads, force=args.force,
            )
            ds_phylo = []
            for arm, run in arm_runs.items():
                if arm not in phylo_by_arm:
                    continue
                tot_reads = sum(run["sample_totals"].values())
                cl_reads = sum(sum(v) for _, v in run["count_rows"])
                ds_phylo.append({
                    "dataset": ds.name,
                    "arm": arm,
                    "total_reads": tot_reads,
                    "clustered_reads": cl_reads,
                    "pct_clustered": 100.0 * cl_reads / max(1, tot_reads),
                    "n_clusters": len(run["count_rows"]),
                    "chimeras_removed": run["chimeras_removed"],
                    "chimera_reads": run["chimera_reads"],
                    **phylo_by_arm[arm],
                    "cluster_sec": run["cluster_sec"],
                    "cluster_rss_mb": run["cluster_rss_mb"],
                })
            phylo_rows.extend(ds_phylo)
            for pr in ds_phylo:
                print(
                    f"  [Phylo/{pr['arm']}] wUF={pr['weighted_unifrac']:.4f} uUF={pr['unweighted_unifrac']:.4f} "
                    f"pat={pr['patristic_wmean']:.5f} msa={pr['msa_id_wmedian_pct']:.2f}% dPD={pr['delta_pd']:+.3f} cl={pr['n_clusters']} t={pr['cluster_sec']:.1f}s",
                    flush=True,
                )
            if rooted is not None and (tree_for_fig3 is None or ds.error_profile == "sup"):
                tree_for_fig3 = (ds.name, rooted)

        # 3. Axis 2 — 3-way matched-aligner species classification
        def record_species_arm(arm: str, per_sample: dict[str, dict[str, float]], sample_totals: dict[str, int], *, tied: int, c_sec: float, a_sec: float, rss: float) -> None:
            pooled: dict[str, float] = defaultdict(float)
            for d in per_sample.values():
                for sp, v in d.items():
                    pooled[sp] += v
            obs_norm = normalize_profile(pooled, drop_unassigned=True)
            arm_species_pooled[arm] = dict(pooled)
            det = compute_detection_metrics(gold_norm, obs_norm) if gold_norm else {"tp": 0, "fp": 0, "fn": 0, "precision": float("nan"), "recall": float("nan"), "f1": float("nan"), "fp_read_pct": float("nan")}
            eco = compute_ecological_metrics(gold_norm, obs_norm) if gold_norm else {k: float("nan") for k in ("bray_curtis", "aitchison_truth", "aitchison_union", "spearman_rho", "log10_rmse", "delta_richness", "delta_shannon")}
            tot_r = sum(sample_totals.values())
            assigned = sum(v for k, v in pooled.items() if k not in NON_TAXON_LABELS)
            species_rows.append({
                "dataset": ds.name, "arm": arm, "total_reads": tot_r,
                "read_retention_pct": 100.0 * assigned / max(1, tot_r), "tied_clusters": tied,
                **det, **eco, "rep_mean_bc": replicate_consistency_bc(list(per_sample.values())),
                "cluster_sec": c_sec, "align_or_em_sec": a_sec, "total_sec": c_sec + a_sec, "peak_rss_mb": rss,
            })
            f1_s = f"F1={det['f1']:.3f} ({det['tp']}/{len(gold_norm)}) FP={det['fp_read_pct']:.2f}% BC={eco['bray_curtis']:.4f}" if gold_norm else f"species={len(obs_norm)}"
            print(f"  [3Way/{arm}] {f1_s} t={c_sec + a_sec:.1f}s RSS={rss:.0f}MB", flush=True)

        for arm in CLUSTER_ARMS:
            run = arm_runs[arm]
            cls = classify_reps_minimap2(
                reps_fasta=run["reps_fasta"], count_rows=run["count_rows"], samples=run["samples"],
                sample_totals=run["sample_totals"], target_path=mm_target, tid_to_tax=tid_to_tax,
                out_dir=runs_dir / ds.name / arm, minimap2_bin=args.minimap2_bin, threads=args.threads, force=args.force,
            )
            record_species_arm(arm, cls["per_sample_species"], cls["sample_totals"], tied=cls["tied_clusters"], c_sec=float(run["cluster_sec"]), a_sec=float(cls["align_sec"]), rss=max(float(run["cluster_rss_mb"]), float(cls["align_rss_mb"])))

        emu_res = run_emu(
            reads_dir=ds.reads_dir, run_dir=runs_dir / ds.name / "emu", emu_db=args.emu_db,
            emu_bin=args.emu_bin, emu_type=emu_type, min_abundance=args.emu_min_abundance, threads=args.threads, force=args.force,
        )
        record_species_arm("emu", emu_res["per_sample_species"], emu_res["sample_totals"], tied=0, c_sec=0.0, a_sec=float(emu_res["total_sec"]), rss=float(emu_res["peak_rss_mb"]))

        all_arms = [*CLUSTER_ARMS, "emu"]
        all_sps = sorted(
            (set(gold_norm) if gold_norm else set()) | {sp for a in all_arms for sp in normalize_profile(arm_species_pooled[a])},
            key=lambda s: (-(gold_norm.get(s, 0.0) if gold_norm else 0.0), s),
        )
        for sp in all_sps:
            row = {"dataset": ds.name, "species": sp, "expected_pct": 100.0 * gold_norm.get(sp, 0.0) if gold_norm else float("nan")}
            for a in all_arms:
                row[f"{a}_pct"] = 100.0 * normalize_profile(arm_species_pooled[a], drop_unassigned=True).get(sp, 0.0)
            per_sp_rows.append(row)

        bar_labels = (["Expected\n(Gold)"] if gold_norm else []) + [ARM_LABELS[a] if a == "emu" else f"{ARM_LABELS[a]}\n+ minimap2" for a in all_arms]
        bar_dicts = ([dict(gold_norm)] if gold_norm else []) + [normalize_profile(arm_species_pooled[a], drop_unassigned=True) for a in all_arms]
        save_stacked_barplot(bar_labels, bar_dicts, out_dir / f"composition_{ds.name}.png", title=f"{ds.name} — 3-Way Species Composition (GTDB r232 Emu DB)")

        # Flush summaries incrementally after every dataset so partial runs are preserved.
        write_tsv(out_dir / "phylo_clustering_summary.tsv", phylo_rows)
        write_tsv(out_dir / "species_3way_summary.tsv", species_rows)
        write_tsv(out_dir / "per_species_abundance.tsv", per_sp_rows)

    _plot_metric_grid(
        phylo_rows, list(CLUSTER_ARMS),
        [
            ("weighted_unifrac", "A. Weighted UniFrac (lower = better)"),
            ("unweighted_unifrac", "B. Unweighted UniFrac (lower = better)"),
            ("patristic_wmean", "C. Patristic Distance to Truth (lower = better)"),
            ("msa_id_wmedian_pct", "D. Median MSA Consensus Identity % (higher = better)"),
        ],
        "Axis 1 — Sequence-Level Phylogenetic Clustering Evaluation",
        out_dir / "fig1_phylo_sequence_eval.png",
    )
    _plot_metric_grid(
        species_rows, [*CLUSTER_ARMS, "emu"],
        [
            ("bray_curtis", "A. Species Bray-Curtis (lower = better)"),
            ("aitchison_truth", "B. Aitchison Distance on Truth Taxa (lower = better)"),
            ("f1", "C. Species Detection F1 (higher = better)"),
            ("total_sec", "D. Total Wall-Clock Runtime s (lower = better)"),
        ],
        "Axis 2 — 3-Way Matched-Aligner Species Classification (GTDB r232 Emu DB)",
        out_dir / "fig2_species_3way_eval.png",
    )
    if tree_for_fig3 is not None:
        plot_phylo_tree(tree_for_fig3[1], out_dir / "fig3_joint_phylogeny.png", title=f"Joint 16S Phylogeny ({tree_for_fig3[0]}) — True Operons vs. Cluster Consensuses")

    print(f"\nBenchmark complete -> {out_dir}")


if __name__ == "__main__":
    main()
