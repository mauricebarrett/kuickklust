#!/usr/bin/env python3
"""Shared library for kuickklust benchmarking: GTDB r232 cache, dataset I/O, phylo/eco metrics, and plotnine charts."""

from __future__ import annotations

import csv
import gzip
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence, TextIO

import numpy as np
from scipy.stats import spearmanr

GTDB_DEFAULT_RELEASE = "232"
GTDB_BASE_URL = "https://data.ace.uq.edu.au/public/gtdb/data/releases"
FWD_PRIMER = "AGRGTTYGATYMTGGCTCAG"
REV_PRIMER = "RGYTACCTTGTTACGACTT"
LINKED_PRIMER_27F_1492R = "AGRGTTYGATYMTGGCTCAG...AAGTCGTAACAAGGTARCY"

NON_TAXON_LABELS = frozenset({"", "Unassigned", "unmapped", "mapped_filtered", "mapped_unclassified"})
_RE_RANK_PREFIX = re.compile(r"^[dkpcofgs](?:__|:)")
_RE_KK_STAGE3 = re.compile(r"stage 3 .*?done in (?P<t>[0-9.]+)s:.*?isolated=(?P<iso>\d+)")
_RE_KK_STAGE4 = re.compile(r"stage 4 .*?done in (?P<t>[0-9.]+)s:.*?clustered_reads=\d+/(?P<tot>\d+)")
_RE_KK_CHIMERAS = re.compile(r"chimeras=(?P<n>\d+)\s+\((?P<reads>\d+)\s+reads")
_RE_KK_FINISHED = re.compile(r"kuickklust finished in (?P<t>[0-9.]+)s")
_GAP_BYTE = ord("-")
_VALID_DNA = frozenset("ACGT")
_RC_BYTES = bytes.maketrans(b"ACGTacgtNn", b"TGCAtgcaNn")

SPECIES_PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#aec7e8",
    "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5", "#9edae5",
    "#393b79",
]
COLOR_OTHER = "#bdbdbd"
COLOR_UNASSIGNED = "#525252"


# ---------------------------------------------------------------------------
# Web downloads, GTDB r232 cache, and standard dataset I/O
# ---------------------------------------------------------------------------

def open_text(path: Path) -> TextIO:
    return gzip.open(path, "rt", encoding="utf-8") if path.name.endswith(".gz") else path.open("r", encoding="utf-8")


def _gzip_ok(path: Path) -> bool:
    return not path.name.endswith(".gz") or subprocess.run(["gzip", "-t", str(path)], stderr=subprocess.DEVNULL).returncode == 0


def download_url(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        if _gzip_ok(dest):
            print(f"Using cached {dest}", flush=True)
            return dest
        print(f"Removing corrupt cached {dest}; re-downloading ...", flush=True)
        dest.unlink(missing_ok=True)
    print(f"Downloading {url} -> {dest} ...", flush=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, 4):
        try:
            subprocess.run(
                ["curl", "-fSL", "--retry", "5", "--retry-delay", "2", "--retry-all-errors", "-C", "-", "-o", str(part), url],
                check=True,
            )
            if not _gzip_ok(part):
                raise RuntimeError(f"Truncated/corrupt gzip download from {url}")
            part.replace(dest)
            return dest
        except Exception:
            part.unlink(missing_ok=True)
            if attempt == 3:
                raise
            print(f"  -> retry {attempt + 1}/3 for {dest.name} ...", flush=True)
    return dest


def ensure_gtdb_r232(dest_dir: Path, release: str = GTDB_DEFAULT_RELEASE) -> tuple[Path, Path]:
    """Download official GTDB bacterial metadata and all-SSU FASTA (.gz) into `dest_dir` if absent."""
    rel_url = f"{GTDB_BASE_URL}/release{release}/{release}.0"
    meta_gz = dest_dir / f"bac120_metadata_r{release}.tsv.gz"
    ssu_gz = dest_dir / f"ssu_all_r{release}.fna.gz"
    download_url(f"{rel_url}/bac120_metadata_r{release}.tsv.gz", meta_gz)
    download_url(f"{rel_url}/genomic_files_all/ssu_all_r{release}.fna.gz", ssu_gz)
    return meta_gz, ssu_gz


def trim_operons_cutadapt(raw_fasta: Path, out_fasta: Path, *, threads: int = 8) -> None:
    """Trim 27F/1492R primers and orient 5'->3' on reference 16S operons."""
    out_fasta.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "cutadapt", "-j", str(threads), "--revcomp",
            "-g", LINKED_PRIMER_27F_1492R,
            "-e", "0.15", "-O", "12",
            "--discard-untrimmed", "-m", "1200", "-M", "1700",
            "-o", str(out_fasta), str(raw_fasta),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )


def strip_acc_prefix(raw: str) -> str:
    return raw.removeprefix("RS_").removeprefix("GB_")


def is_clean_dna(seq: str, *, min_len: int = 1300, max_len: int = 2500) -> bool:
    n = len(seq)
    return min_len <= n <= max_len and sum(c not in _VALID_DNA for c in seq) * 100 <= n


def orient_badread_record(h: bytes, seq: bytes, plus: bytes, qual: bytes) -> tuple[bytes, bytes, bytes, bytes]:
    """Reverse-complement Badread `-strand` reads to forward 5'->3' amplicon orientation."""
    if b",-strand," in h:
        seq = (seq[:-1].translate(_RC_BYTES)[::-1] + b"\n") if seq.endswith(b"\n") else seq.translate(_RC_BYTES)[::-1]
        qual = (qual[:-1][::-1] + b"\n") if qual.endswith(b"\n") else qual[::-1]
        h = h.replace(b",-strand,", b",+strand,", 1)
    return h, seq, plus, qual


@dataclass
class DatasetSpec:
    name: str
    root: Path
    reads_dir: Path
    error_profile: str  # "sup" | "hifi"
    kind: str           # "mock" | "real"
    meta: dict = field(default_factory=dict)
    gold_path: Path | None = None
    operons_fasta: Path | None = None
    operon_dups_tsv: Path | None = None


def load_dataset_spec(dataset_dir: Path) -> DatasetSpec:
    root = dataset_dir.resolve()
    meta_path = root / "dataset_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing dataset_meta.json in {root}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    reads_dir = root / "reads"
    if not reads_dir.is_dir():
        raise FileNotFoundError(f"Missing reads/ directory in {root}")
    err = meta.get("error_profile", "sup")
    if err not in ("sup", "hifi"):
        raise ValueError(f"Invalid error_profile {err!r} in {meta_path} (expected 'sup' or 'hifi')")
    gold = root / "gold_standard.tsv"
    ops = root / "ref" / "trimmed_operons.fasta"
    dups = root / "ref" / "operon_dups.tsv"
    return DatasetSpec(
        name=str(meta.get("name") or root.name),
        root=root,
        reads_dir=reads_dir,
        error_profile=err,
        kind=str(meta.get("kind", "mock")),
        meta=meta,
        gold_path=gold if gold.exists() else None,
        operons_fasta=ops if ops.exists() else None,
        operon_dups_tsv=dups if dups.exists() else None,
    )


def sample_stem(path: Path) -> str:
    name = path.name
    for suf in (".fastq.gz", ".fq.gz", ".fasta.gz", ".fa.gz", ".fna.gz", ".fastq", ".fq", ".fasta", ".fa", ".fna"):
        if name.endswith(suf):
            return name[: -len(suf)]
    return path.stem


def list_fastqs(reads_dir: Path) -> list[tuple[str, Path]]:
    exts = (".fastq.gz", ".fq.gz", ".fastq", ".fq", ".fasta.gz", ".fa.gz", ".fasta", ".fa")
    files = sorted(p for p in reads_dir.iterdir() if p.is_file() and any(p.name.endswith(e) for e in exts))
    if not files:
        raise FileNotFoundError(f"No FASTQ/FASTA files found in {reads_dir}")
    return [(sample_stem(p), p) for p in files]


def iter_fasta(path: Path) -> list[tuple[str, str]]:
    recs: list[tuple[str, str]] = []
    hdr: str | None = None
    chunks: list[str] = []
    with open_text(path) as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if s.startswith(">"):
                if hdr is not None:
                    recs.append((hdr, "".join(chunks)))
                hdr = s[1:].split()[0]
                chunks = []
            else:
                chunks.append(s)
        if hdr is not None:
            recs.append((hdr, "".join(chunks)))
    return recs


def parse_counts_tsv(path: Path) -> tuple[list[str], list[tuple[str, list[int]]]]:
    if not path.exists():
        return [], []
    with path.open("r", encoding="utf-8", newline="") as fh:
        rdr = csv.reader(fh, delimiter="\t")
        hdr = next(rdr, None)
        if not hdr:
            return [], []
        return hdr[1:], [(r[0], [int(x) for x in r[1:]]) for r in rdr if r]


def parse_kuickklust_log(log_path: Path) -> dict[str, Any]:
    """Parse stage timings, chimera stats, and per-sample totals from `kuickklust.log`."""
    log_txt = log_path.read_text(encoding="utf-8")
    m3, m4 = _RE_KK_STAGE3.search(log_txt), _RE_KK_STAGE4.search(log_txt)
    mch, mf = _RE_KK_CHIMERAS.search(log_txt), _RE_KK_FINISHED.search(log_txt)
    sample_totals: dict[str, int] = {}
    in_tbl = False
    for ln in log_txt.splitlines():
        if ln.startswith("sample\ttotal_reads\t"):
            in_tbl = True
            continue
        if in_tbl:
            if not ln.strip() or "\t" not in ln:
                in_tbl = False
                continue
            cols = ln.split("\t")
            if len(cols) >= 2 and cols[1].isdigit():
                sample_totals[cols[0]] = int(cols[1])
    return {
        "hnsw_sec": float(m3.group("t")) if m3 else 0.0,
        "isolated_nodes": int(m3.group("iso")) if m3 else 0,
        "leiden_sec": float(m4.group("t")) if m4 else 0.0,
        "total_reads": int(m4.group("tot")) if m4 else sum(sample_totals.values()),
        "chimeras_removed": int(mch.group("n")) if mch else 0,
        "chimera_reads": int(mch.group("reads")) if mch else 0,
        "kuickklust_sec": float(mf.group("t")) if mf else 0.0,
        "sample_totals": sample_totals,
    }


def load_emu_db(emu_db: Path) -> tuple[Path, dict[str, tuple[str, str, str]]]:
    """Load `species_taxid.fasta` and `taxonomy.tsv` from an Emu GTDB DB into `tax_id -> (species, genus, lineage)`."""
    emu_fasta, emu_tax_tsv = emu_db / "species_taxid.fasta", emu_db / "taxonomy.tsv"
    if not emu_fasta.exists() or not emu_tax_tsv.exists():
        raise FileNotFoundError(f"Expected species_taxid.fasta and taxonomy.tsv in {emu_db}")
    tid_to_tax: dict[str, tuple[str, str, str]] = {}
    ranks = ("superkingdom", "phylum", "class", "order", "family", "genus", "species")
    with emu_tax_tsv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            tid = (row.get("tax_id") or "").strip()
            sp = normalize_taxon(row.get("species") or "")
            if not tid or not sp:
                continue
            genus = normalize_taxon(row.get("genus") or "")
            lineage = ";".join(normalize_taxon(row.get(r) or "") for r in ranks if normalize_taxon(row.get(r) or ""))
            tid_to_tax[tid] = (sp, genus, lineage)
    return emu_fasta, tid_to_tax


def ensure_minimap2_index(
    ref_fasta: Path,
    mmi_path: Path,
    *,
    minimap2_bin: str = "minimap2",
    threads: int = 16,
    force: bool = False,
) -> Path:
    """Build (or reuse) a `minimap2 -x map-ont` index once per sweep."""
    if force or not (mmi_path.exists() and mmi_path.stat().st_size > 0):
        mmi_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [minimap2_bin, "-x", "map-ont", "-t", str(threads), "-d", str(mmi_path), str(ref_fasta)],
            check=True,
        )
    return mmi_path


def classify_fasta_minimap2(
    *,
    reps_fasta: Path,
    target_path: Path,
    tid_to_tax: Mapping[str, tuple[str, str, str]],
    out_dir: Path,
    minimap2_bin: str = "minimap2",
    threads: int = 16,
    min_identity: float = 0.97,
    min_cov: float = 0.80,
    top_band: float = 0.0,
    force: bool = False,
) -> tuple[dict[str, dict], dict]:
    """Classify representative FASTA via CIGAR minimap2 with majority consensus among top-scoring hits."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paf_path, meta_path = out_dir / "reps_vs_emu_db.paf", out_dir / "minimap2_meta.json"
    if force or not (paf_path.exists() and meta_path.exists()):
        if reps_fasta.exists() and reps_fasta.stat().st_size > 0:
            sec, rss = run_timed(
                [minimap2_bin, "-x", "map-ont", "-c", "-f", "0", "-N", "20", "-t", str(threads), str(target_path), str(reps_fasta)],
                stdout_path=paf_path,
            )
        else:
            paf_path.write_text("", encoding="utf-8")
            sec, rss = 0.0, 0.0
        mm_meta = {"align_sec": round(sec, 4), "align_rss_mb": round(rss, 2)}
        meta_path.write_text(json.dumps(mm_meta, indent=2) + "\n", encoding="utf-8")
    else:
        mm_meta = json.loads(meta_path.read_text(encoding="utf-8"))

    hits_by_q: dict[str, list[tuple[float, float, int, str, str, str]]] = defaultdict(list)
    with paf_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) < 12:
                continue
            qid, qlen = cols[0].split(";", 1)[0], int(cols[1])
            tax = tid_to_tax.get(cols[5].split(":", 1)[0])
            if tax is None:
                continue
            matches, aln_len = int(cols[9]), int(cols[10])
            if aln_len > 0 and aln_len >= int(min_cov * qlen):
                ident = matches / aln_len
                if ident >= min_identity:
                    score = matches / max(qlen, aln_len)
                    hits_by_q[qid].append((score, ident, aln_len, tax[0], tax[1], tax[2]))

    hits: dict[str, dict] = {}
    tied_clusters = 0
    for qid, hlist in hits_by_q.items():
        max_score = max(h[0] for h in hlist)
        band = [h for h in hlist if h[0] >= max_score - top_band - 1e-9]
        if top_band == 0.0:
            max_ident = max(h[1] for h in band)
            band = [h for h in band if h[1] >= max_ident - 1e-9]
        votes: dict[str, int] = defaultdict(int)
        for h in band:
            votes[h[3]] += 1
        if len(votes) > 1:
            tied_clusters += 1
        best = max(band, key=lambda h: (votes[h[3]], h[0], h[1], h[2]))
        hits[qid] = {
            "species": best[3],
            "genus": best[4],
            "lineage": best[5],
            "identity": best[1],
            "consensus_frac": votes[best[3]] / len(band),
            "n_top_hits": len(band),
        }

    return hits, {**mm_meta, "tied_clusters": tied_clusters}


def load_gold_standard(gold_path: Path) -> dict[str, float]:
    raw: dict[str, float] = {}
    with gold_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            sp = normalize_taxon(row["species"])
            raw[sp] = raw.get(sp, 0.0) + float(row["expected_pct"])
    return normalize_profile(raw, drop_unassigned=True)


def load_truth_operons(ds: DatasetSpec) -> tuple[list[tuple[str, str]], dict[str, float]]:
    if ds.operons_fasta is None:
        return [], {}
    recs = iter_fasta(ds.operons_fasta)
    dups: dict[str, float] = {}
    if ds.operon_dups_tsv is not None and ds.operon_dups_tsv.exists():
        for line in ds.operon_dups_tsv.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            cnt_s, ids_s = line.split("\t", 1)
            dups[ids_s.split(",", 1)[0].strip()] = float(cnt_s)
    weights = {f"T__{oid}": dups.get(oid, 1.0) for oid, _ in recs}
    return recs, weights


def write_tsv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for r in rows:
            out = {}
            for k in fields:
                v = r.get(k, "")
                out[k] = "NA" if isinstance(v, float) and math.isnan(v) else (f"{v:.5f}" if isinstance(v, float) else v)
            w.writerow(out)


def run_timed(cmd: list[str], *, stdout_path: Path | None = None) -> tuple[float, float]:
    """Run command under `/usr/bin/time` and return `(wall_sec, peak_rss_mb)`."""
    time_bin = shutil.which("/usr/bin/time") or shutil.which("gtime")
    if time_bin:
        with tempfile.NamedTemporaryFile(prefix="kk_time_", suffix=".txt", delete=False) as tf:
            tf_path = Path(tf.name)
        try:
            full_cmd = [time_bin, "-f", "%e\t%M", "-o", str(tf_path), *cmd]
            if stdout_path is not None:
                with stdout_path.open("w", encoding="utf-8") as out_fh:
                    subprocess.run(full_cmd, stdout=out_fh, check=True)
            else:
                subprocess.run(full_cmd, check=True)
            parts = tf_path.read_text(encoding="utf-8").strip().splitlines()[-1].split("\t")
            return float(parts[0]), float(parts[1]) / 1024.0
        finally:
            tf_path.unlink(missing_ok=True)
    t0 = time.perf_counter()
    if stdout_path is not None:
        with stdout_path.open("w", encoding="utf-8") as out_fh:
            subprocess.run(cmd, stdout=out_fh, check=True)
    else:
        subprocess.run(cmd, check=True)
    return time.perf_counter() - t0, 0.0


# ---------------------------------------------------------------------------
# Phylogenetic (UniFrac, Faith's PD, patristic DP), MSA & ecological metrics
# ---------------------------------------------------------------------------

@dataclass
class Node:
    name: str = ""
    length: float = 0.0
    children: list["Node"] = field(default_factory=list)

    @property
    def is_leaf(self) -> bool:
        return not self.children


def parse_newick(text: str) -> Node:
    """Iterative stack-based Newick parser (handles multifurcations, quotes, support values)."""
    s = text.strip().rstrip(";")
    n, pos = len(s), 0

    def skip_ws() -> None:
        nonlocal pos
        while pos < n and s[pos].isspace():
            pos += 1

    def read_label() -> str:
        nonlocal pos
        skip_ws()
        if pos >= n:
            return ""
        if s[pos] in ("'", '"'):
            q, pos, buf = s[pos], pos + 1, []
            while pos < n:
                if s[pos] == q:
                    if pos + 1 < n and s[pos + 1] == q:
                        buf.append(q)
                        pos += 2
                    else:
                        pos += 1
                        break
                else:
                    buf.append(s[pos])
                    pos += 1
            return "".join(buf)
        start = pos
        while pos < n and s[pos] not in ",():;":
            pos += 1
        return s[start:pos].strip()

    def read_length() -> float:
        nonlocal pos
        skip_ws()
        if pos < n and s[pos] == ":":
            pos += 1
            start = pos
            while pos < n and s[pos] not in ",();":
                pos += 1
            raw = s[start:pos].strip()
            return max(0.0, float(raw)) if raw else 0.0
        return 0.0

    root = Node()
    stack, cur = [root], root
    skip_ws()
    while pos < n:
        ch = s[pos]
        if ch == "(":
            child = Node()
            cur.children.append(child)
            stack.append(cur)
            cur, pos = child, pos + 1
        elif ch == ",":
            sib = Node()
            stack[-1].children.append(sib)
            cur, pos = sib, pos + 1
        elif ch == ")":
            cur, pos = stack.pop(), pos + 1
            cur.name = read_label()
            cur.length = read_length()
        elif ch == ":":
            cur.length = read_length()
        elif ch.isspace():
            pos += 1
        else:
            cur.name = read_label()
            cur.length = read_length()
    return root


def midpoint_root(root: Node) -> Node:
    """Root tree at the midpoint of its longest tip-to-tip patristic path."""
    nodes: list[Node] = []
    adj: list[list[tuple[int, float]]] = []
    stack: list[tuple[Node, int | None]] = [(root, None)]
    while stack:
        nd, pid = stack.pop()
        uid = len(nodes)
        nodes.append(nd)
        adj.append([])
        if pid is not None:
            w = max(0.0, float(nd.length))
            adj[uid].append((pid, w))
            adj[pid].append((uid, w))
        for ch in nd.children:
            stack.append((ch, uid))
    if len(nodes) <= 2:
        return root
    if len(adj[0]) == 2 and not nodes[0].name:
        (a, wa), (b, wb) = adj[0]
        adj[a] = [(nb, w) for nb, w in adj[a] if nb != 0] + [(b, wa + wb)]
        adj[b] = [(nb, w) for nb, w in adj[b] if nb != 0] + [(a, wa + wb)]
        adj[0] = []
    leaves = [i for i, nbrs in enumerate(adj) if len(nbrs) == 1]
    if len(leaves) < 2:
        return root

    def farthest_from(start: int) -> tuple[int, list[float], list[int]]:
        dist, parent = [-1.0] * len(nodes), [-1] * len(nodes)
        dist[start], best_u, q = 0.0, start, deque([start])
        while q:
            u = q.popleft()
            if dist[u] > dist[best_u] and len(adj[u]) == 1:
                best_u = u
            for v, w in adj[u]:
                if dist[v] < 0.0:
                    dist[v], parent[v] = dist[u] + w, u
                    q.append(v)
        return best_u, dist, parent

    end_a, _, _ = farthest_from(leaves[0])
    end_b, dist_a, parent_a = farthest_from(end_a)
    path, cur = [], end_b
    while cur != -1:
        path.append(cur)
        cur = parent_a[cur]
    path.reverse()

    half = 0.5 * dist_a[end_b]
    edge_u, edge_v, d_u, d_v = path[0], path[1], 0.0, 0.0
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        if dist_a[v] >= half or i == len(path) - 2:
            d_u = max(0.0, half - dist_a[u])
            d_v = max(0.0, (dist_a[v] - dist_a[u]) - d_u)
            edge_u, edge_v = u, v
            break

    def build_subtree(u: int, blocked: int, edge_len: float) -> Node:
        nd = Node(name=nodes[u].name if len(adj[u]) == 1 else "", length=edge_len)
        stk = [(u, blocked, nd)]
        while stk:
            cu, pu, cn = stk.pop()
            for nb, w in adj[cu]:
                if nb != pu:
                    child = Node(name=nodes[nb].name if len(adj[nb]) == 1 else "", length=w)
                    cn.children.append(child)
                    stk.append((nb, cu, child))
        return nd

    return Node(children=[build_subtree(edge_u, edge_v, d_u), build_subtree(edge_v, edge_u, d_v)])


def _postorder(root: Node) -> list[Node]:
    order, stack = [], [(root, False)]
    while stack:
        nd, seen = stack.pop()
        if seen:
            order.append(nd)
        else:
            stack.append((nd, True))
            for ch in reversed(nd.children):
                stack.append((ch, False))
    return order


def unifrac_distances(root: Node, weights_a: Mapping[str, float], weights_b: Mapping[str, float]) -> dict[str, float]:
    """Exact Lozupone & Knight (2005) normalized/raw Weighted & Unweighted UniFrac."""
    order = _postorder(root)
    leaves = {nd.name for nd in order if nd.is_leaf}
    na = normalize_profile({k: v for k, v in weights_a.items() if k in leaves}, drop_unassigned=False)
    nb = normalize_profile({k: v for k, v in weights_b.items() if k in leaves}, drop_unassigned=False)
    if not na or not nb:
        return {"weighted_unifrac": float("nan"), "weighted_unifrac_raw": float("nan"), "unweighted_unifrac": float("nan")}
    ps, qs = {}, {}
    wn = wd = un = ud = 0.0
    for nd in order:
        nid = id(nd)
        p = na.get(nd.name, 0.0) if nd.is_leaf else sum(ps[id(c)] for c in nd.children)
        q = nb.get(nd.name, 0.0) if nd.is_leaf else sum(qs[id(c)] for c in nd.children)
        ps[nid], qs[nid] = p, q
        if nd is not root and nd.length > 0.0:
            wn += nd.length * abs(p - q)
            wd += nd.length * (p + q)
            if (p > 0.0) or (q > 0.0):
                ud += nd.length
                if (p > 0.0) != (q > 0.0):
                    un += nd.length
    return {
        "weighted_unifrac": wn / wd if wd > 0.0 else 0.0,
        "weighted_unifrac_raw": wn,
        "unweighted_unifrac": un / ud if ud > 0.0 else 0.0,
    }


def faith_pd(root: Node, present_tips: Iterable[str]) -> float:
    present, has_tip, total = set(present_tips), {}, 0.0
    for nd in _postorder(root):
        hit = (nd.name in present) if nd.is_leaf else any(has_tip[id(c)] for c in nd.children)
        has_tip[id(nd)] = hit
        if nd is not root and hit:
            total += nd.length
    return total


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    idx = np.argsort(values)
    v, w = values[idx], weights[idx]
    cdf = np.cumsum(w) / np.sum(w)
    return float(v[min(int(np.searchsorted(cdf, q, side="left")), v.size - 1)])


def patristic_nearest_truth(root: Node, query_weights: Mapping[str, float], truth_tips: Iterable[str]) -> dict[str, float]:
    """O(|V|) two-pass tree DP: patristic distance from each query tip to nearest truth tip."""
    tset, order, down = set(truth_tips), _postorder(root), {}
    for nd in order:
        down[id(nd)] = (0.0 if nd.name in tset else math.inf) if nd.is_leaf else min((down[id(c)] + c.length for c in nd.children), default=math.inf)
    best = {id(root): down[id(root)]}
    for nd in reversed(order):
        if not nd.children:
            continue
        m1, m1_id, m2 = math.inf, -1, math.inf
        for ch in nd.children:
            d = down[id(ch)] + ch.length
            if d < m1:
                m2, m1, m1_id = m1, d, id(ch)
            elif d < m2:
                m2 = d
        up_u = best[id(nd)]
        for ch in nd.children:
            cid = id(ch)
            best[cid] = min(down[cid], min(up_u, m2 if cid == m1_id else m1) + ch.length)
    vals, wts = [], []
    for nd in order:
        if nd.is_leaf and query_weights.get(nd.name, 0.0) > 0.0 and math.isfinite(best[id(nd)]):
            vals.append(best[id(nd)])
            wts.append(float(query_weights[nd.name]))
    if not vals:
        return {k: float("nan") for k in ("patristic_wmean", "patristic_wmedian", "patristic_wp95", "patristic_max")}
    va, wa = np.asarray(vals, dtype=np.float64), np.asarray(wts, dtype=np.float64)
    return {
        "patristic_wmean": float(np.sum(va * wa) / np.sum(wa)),
        "patristic_wmedian": _weighted_quantile(va, wa, 0.50),
        "patristic_wp95": _weighted_quantile(va, wa, 0.95),
        "patristic_max": float(np.max(va)),
    }


def msa_nearest_truth_identity(aligned_seqs: Mapping[str, str], query_weights: Mapping[str, float], truth_ids: Iterable[str]) -> dict[str, float]:
    """Gap/overhang-aware pairwise identity (%) from joint MAFFT MSA to nearest truth operon."""
    t_ids = [t for t in truth_ids if t in aligned_seqs]
    q_items = [(q, float(w)) for q, w in query_weights.items() if w > 0.0 and q in aligned_seqs]
    if not t_ids or not q_items:
        return {k: float("nan") for k in ("msa_id_wmean_pct", "msa_id_wmedian_pct", "msa_id_min_pct", "pct_reads_ge99p9_id", "pct_reads_ge99p0_id")}

    def to_row(seq: str) -> tuple[np.ndarray, int, int, int]:
        arr = np.frombuffer(seq.upper().encode("ascii"), dtype=np.uint8)
        nz = np.flatnonzero(arr != _GAP_BYTE)
        return (arr, int(nz[0]), int(nz[-1]) + 1, int(nz.size)) if nz.size else (arr, 0, 0, 0)

    t_rows = [to_row(aligned_seqs[t]) for t in t_ids]
    q_ids_out, q_wts_out = [], []
    for qid, wt in q_items:
        qa, qs, qe, qb = to_row(aligned_seqs[qid])
        best_id = 0.0
        for ta, ts, te, tb in t_rows:
            lo, hi = max(qs, ts), min(qe, te)
            if hi <= lo:
                continue
            q_sl, t_sl = qa[lo:hi], ta[lo:hi]
            q_ng = q_sl != _GAP_BYTE
            denom = int(np.count_nonzero(q_ng | (t_sl != _GAP_BYTE)))
            if denom == 0 or denom < 0.5 * min(qb, tb):
                continue
            ident = int(np.count_nonzero((q_sl == t_sl) & q_ng)) / denom
            if ident > best_id:
                best_id = ident
        q_ids_out.append(100.0 * best_id)
        q_wts_out.append(wt)
    va, wa = np.asarray(q_ids_out, dtype=np.float64), np.asarray(q_wts_out, dtype=np.float64)
    w_sum = float(np.sum(wa))
    return {
        "msa_id_wmean_pct": float(np.sum(va * wa) / w_sum),
        "msa_id_wmedian_pct": _weighted_quantile(va, wa, 0.50),
        "msa_id_min_pct": float(np.min(va)),
        "pct_reads_ge99p9_id": float(100.0 * np.sum(wa[va >= 99.9]) / w_sum),
        "pct_reads_ge99p0_id": float(100.0 * np.sum(wa[va >= 99.0]) / w_sum),
    }


def normalize_taxon(raw: str) -> str:
    val = raw.strip()
    while _RE_RANK_PREFIX.match(val):
        val = _RE_RANK_PREFIX.sub("", val, count=1).strip()
    return re.sub(r"\s+", "_", val)


def normalize_profile(counts: Mapping[str, float], *, drop_unassigned: bool = True) -> dict[str, float]:
    kept = {k: float(v) for k, v in counts.items() if float(v) > 0.0 and (not drop_unassigned or k not in NON_TAXON_LABELS)}
    tot = sum(kept.values())
    return {k: v / tot for k, v in kept.items()} if tot > 0.0 else {}


def bray_curtis(p: Mapping[str, float], q: Mapping[str, float]) -> float:
    keys = set(p) | set(q)
    den = sum(p.get(k, 0.0) + q.get(k, 0.0) for k in keys)
    return 0.0 if den <= 0.0 else float(sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys) / den)


def aitchison_distance(p: Mapping[str, float], q: Mapping[str, float], *, pseudocount: float = 1e-6, keys: Iterable[str] | None = None) -> float:
    vocab = sorted(set(p) | set(q)) if keys is None else sorted(set(keys))
    if len(vocab) < 2:
        return 0.0
    vp = np.array([max(0.0, float(p.get(k, 0.0))) + pseudocount for k in vocab], dtype=np.float64)
    vq = np.array([max(0.0, float(q.get(k, 0.0))) + pseudocount for k in vocab], dtype=np.float64)
    return float(np.linalg.norm((np.log(vp) - np.mean(np.log(vp))) - (np.log(vq) - np.mean(np.log(vq)))))


def shannon_diversity(p: Mapping[str, float]) -> float:
    norm = normalize_profile(p)
    return float(-sum(v * math.log(v) for v in norm.values() if v > 0.0))


def compute_detection_metrics(truth_norm: Mapping[str, float], obs_norm: Mapping[str, float]) -> dict[str, float | int]:
    t_set = {k for k, v in truth_norm.items() if v > 0.0 and k not in NON_TAXON_LABELS}
    obs_kept = {k: v for k, v in obs_norm.items() if v > 0.0 and k not in NON_TAXON_LABELS}
    o_set = set(obs_kept)
    tp, fp, fn = len(t_set & o_set), len(o_set - t_set), len(t_set - o_set)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    obs_sum = sum(obs_kept.values())
    fp_pct = 100.0 * sum(v for k, v in obs_kept.items() if k not in t_set) / obs_sum if obs_sum else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1, "fp_read_pct": fp_pct}


def compute_ecological_metrics(truth_norm: Mapping[str, float], obs_norm: Mapping[str, float], *, pseudocount: float = 1e-6) -> dict[str, float]:
    t_keys = sorted(k for k, v in truth_norm.items() if v > 0.0 and k not in NON_TAXON_LABELS)
    if len(t_keys) >= 2:
        tv = np.array([truth_norm[k] for k in t_keys], dtype=np.float64)
        ov = np.array([obs_norm.get(k, 0.0) for k in t_keys], dtype=np.float64)
        r = 0.0 if (np.ptp(tv) == 0.0 or np.ptp(ov) == 0.0) else spearmanr(tv, ov).statistic
        rho = 0.0 if (r is None or math.isnan(r)) else float(r)
        log_rmse = float(np.sqrt(np.mean((np.log10(ov + pseudocount) - np.log10(tv + pseudocount)) ** 2)))
    else:
        rho, log_rmse = float("nan"), float("nan")
    obs_rich = sum(1 for k, v in obs_norm.items() if v > 0.0 and k not in NON_TAXON_LABELS)
    return {
        "bray_curtis": bray_curtis(truth_norm, obs_norm),
        "aitchison_truth": aitchison_distance(truth_norm, obs_norm, pseudocount=pseudocount, keys=t_keys),
        "aitchison_union": aitchison_distance(truth_norm, obs_norm, pseudocount=pseudocount),
        "spearman_rho": rho,
        "log10_rmse": log_rmse,
        "delta_richness": float(obs_rich - len(t_keys)),
        "delta_shannon": shannon_diversity(obs_norm) - shannon_diversity(truth_norm),
    }


def replicate_consistency_bc(profiles: Sequence[Mapping[str, float]]) -> float:
    if len(profiles) < 2:
        return float("nan")
    normed = [normalize_profile(p) for p in profiles]
    vals = [bray_curtis(normed[i], normed[j]) for i in range(len(normed)) for j in range(i + 1, len(normed))]
    return float(np.mean(vals)) if vals else float("nan")


def replicate_consistency_unifrac(root: Node, cluster_profiles: Sequence[Mapping[str, float]]) -> float:
    if len(cluster_profiles) < 2:
        return float("nan")
    vals = [
        unifrac_distances(root, cluster_profiles[i], cluster_profiles[j])["weighted_unifrac"]
        for i in range(len(cluster_profiles))
        for j in range(i + 1, len(cluster_profiles))
    ]
    clean = [v for v in vals if not math.isnan(v)]
    return float(np.mean(clean)) if clean else float("nan")


def evaluate_dataset_phylogeny(
    *,
    phylo_dir: Path,
    truth_recs: list[tuple[str, str]],
    truth_weights: Mapping[str, float],
    arm_runs: Mapping[str, Mapping[str, Any]],
    max_phylo_reps: int = 200,
    mafft_bin: str = "mafft",
    fasttree_bin: str = "FastTree",
    threads: int = 16,
    force: bool = False,
) -> tuple[dict[str, dict[str, float]], Node | None]:
    """Build one joint MAFFT + FastTree phylogeny over truth operons and all arms/grid points.

    Each `arm_runs[arm_id]` needs `reps_fasta`, `count_rows`, and `samples`.
    Tip labels use `T__<oid>` and `A_<arm_id>__<cid>`. Rebuilds automatically if the
    joint unaligned FASTA content changes (e.g. arms or grid points added/modified).
    """
    phylo_dir.mkdir(parents=True, exist_ok=True)
    joint_fa = phylo_dir / "joint_unaligned.fasta"
    aligned_fa = phylo_dir / "joint_aligned.fasta"
    tree_nwk = phylo_dir / "joint_tree.nwk"

    arm_tip_weights: dict[str, dict[str, float]] = {}
    arm_per_sample_tips: dict[str, list[dict[str, float]]] = {}
    arm_tree_coverage: dict[str, float] = {}
    joint_records: list[tuple[str, str]] = [(f"T__{oid}", seq) for oid, seq in truth_recs]

    for arm, run in arm_runs.items():
        seqs = {hdr.split(";", 1)[0]: seq for hdr, seq in iter_fasta(run["reps_fasta"])}
        ranked = sorted([(cid, sum(vec), vec) for cid, vec in run["count_rows"] if cid in seqs], key=lambda x: (-x[1], x[0]))
        total_clustered = sum(x[1] for x in ranked)
        kept = ranked[:max_phylo_reps]
        arm_tree_coverage[arm] = 100.0 * sum(x[1] for x in kept) / max(1, total_clustered) if total_clustered else 0.0
        tip_w: dict[str, float] = {}
        n_s = len(run["samples"])
        per_s: list[dict[str, float]] = [{} for _ in range(n_s)]
        for cid, tot, vec in kept:
            tid = f"A_{arm}__{cid}"
            joint_records.append((tid, seqs[cid]))
            tip_w[tid] = float(tot)
            for si in range(n_s):
                if vec[si] > 0:
                    per_s[si][tid] = float(vec[si])
        arm_tip_weights[arm] = tip_w
        arm_per_sample_tips[arm] = per_s

    if len(joint_records) < 3:
        return {}, None

    joint_text = "".join(f">{tid}\n{seq}\n" for tid, seq in joint_records)
    inputs_changed = force or not (joint_fa.exists() and joint_fa.read_text(encoding="utf-8") == joint_text)
    if inputs_changed or not (aligned_fa.exists() and aligned_fa.stat().st_size > 0):
        joint_fa.write_text(joint_text, encoding="utf-8")
        cmd = [mafft_bin, "--thread", str(threads), "--retree", "2" if len(joint_records) <= 800 else "1", "--maxiterate", "0", "--quiet", str(joint_fa)]
        tmp_aln = aligned_fa.with_suffix(".tmp")
        with tmp_aln.open("w", encoding="utf-8") as out_fh:
            subprocess.run(cmd, stdout=out_fh, check=True)
        tmp_aln.replace(aligned_fa)
        inputs_changed = True

    if inputs_changed or not (tree_nwk.exists() and tree_nwk.stat().st_size > 0):
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(min(threads, 16))
        tmp_nwk = tree_nwk.with_suffix(".tmp")
        with tmp_nwk.open("w", encoding="utf-8") as out_fh:
            subprocess.run([fasttree_bin, "-nt", "-gtr", "-nosupport", "-quiet", str(aligned_fa)], stdout=out_fh, env=env, check=True)
        tmp_nwk.replace(tree_nwk)

    rooted = midpoint_root(parse_newick(tree_nwk.read_text(encoding="utf-8")))
    aligned_seqs = dict(iter_fasta(aligned_fa))
    truth_tips = list(truth_weights.keys())
    true_pd = faith_pd(rooted, truth_tips)

    metrics_by_arm: dict[str, dict[str, float]] = {}
    for arm in arm_runs:
        tip_w = arm_tip_weights[arm]
        uf = unifrac_distances(rooted, truth_weights, tip_w)
        obs_pd = faith_pd(rooted, tip_w.keys()) if tip_w else float("nan")
        pat = patristic_nearest_truth(rooted, tip_w, truth_tips)
        msa = msa_nearest_truth_identity(aligned_seqs, tip_w, truth_tips)
        metrics_by_arm[arm] = {
            "pct_reads_in_tree": arm_tree_coverage[arm],
            **uf,
            "true_pd": true_pd,
            "obs_pd": obs_pd,
            "delta_pd": obs_pd - true_pd if not math.isnan(obs_pd) else float("nan"),
            **pat,
            **msa,
            "rep_mean_wunifrac": replicate_consistency_unifrac(rooted, arm_per_sample_tips[arm]),
        }
    return metrics_by_arm, rooted


# ---------------------------------------------------------------------------
# Declarative plotnine plotting
# ---------------------------------------------------------------------------

def save_stacked_barplot(
    col_labels: list[str],
    counts_by_column: list[dict],
    out_path: Path,
    *,
    title: str,
    top_annotations: list[str] | None = None,
) -> None:
    """Render a stacked relative-abundance barplot via plotnine (top 16 species + Other/Unassigned)."""
    os.environ["MPLBACKEND"] = "Agg"
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-kuickklust")
    import pandas as pd
    from plotnine import (
        aes,
        coord_cartesian,
        element_blank,
        element_line,
        element_text,
        geom_col,
        geom_text,
        ggplot,
        labs,
        position_stack,
        scale_fill_manual,
        theme,
        theme_minimal,
    )

    totals: dict[str, float] = {}
    norm_cols: list[dict[str, float]] = []
    has_unassigned = False
    for col in counts_by_column:
        s = sum(col.values())
        pcts = {sp: 100.0 * v / s for sp, v in col.items() if v > 0} if s > 0 else {}
        norm_cols.append(pcts)
        for sp, pct in pcts.items():
            if sp == "Unassigned":
                has_unassigned = True
            else:
                totals[sp] = totals.get(sp, 0.0) + pct

    ranked = sorted(totals, key=lambda k: (-totals[k], k))
    other_set = set(ranked[16:])
    taxa_order = list(ranked[:16]) + (["Other"] if other_set else []) + (["Unassigned"] if has_unassigned else [])
    colors = {t: (COLOR_OTHER if t == "Other" else COLOR_UNASSIGNED if t == "Unassigned" else SPECIES_PALETTE[i % len(SPECIES_PALETTE)]) for i, t in enumerate(taxa_order)}

    rows = []
    for lbl, pcts in zip(col_labels, norm_cols):
        agg: dict[str, float] = {}
        for sp, pct in pcts.items():
            b = "Unassigned" if sp == "Unassigned" else ("Other" if sp in other_set else sp)
            agg[b] = agg.get(b, 0.0) + pct
        for t in taxa_order:
            if agg.get(t, 0.0) > 0.0:
                rows.append({"col": lbl, "species": t, "pct": agg[t]})

    if not rows:
        return
    df = pd.DataFrame(rows)
    df["col"] = pd.Categorical(df["col"], categories=col_labels, ordered=True)
    df["species"] = pd.Categorical(df["species"], categories=taxa_order, ordered=True)

    y_top = 113.0 if top_annotations else 102.0
    p = (
        ggplot(df, aes("col", "pct", fill="species"))
        + geom_col(position=position_stack(reverse=True), width=0.72, color="white", size=0.2)
        + scale_fill_manual(values=colors, name="Species")
        + coord_cartesian(ylim=(0, y_top))
        + labs(x="", y="Relative abundance (%)", title=title)
        + theme_minimal(base_size=10)
        + theme(
            axis_text_x=element_text(rotation=25, ha="right"),
            axis_line=element_line(color="#333333", size=0.6),
            axis_ticks=element_line(color="#333333", size=0.5),
            panel_grid_minor=element_blank(),
            legend_key_size=10,
            figure_size=(max(7.5, min(32.0, 0.85 * len(col_labels) + 4.5)), 5.4),
        )
    )
    if top_annotations:
        ann_df = pd.DataFrame({"col": pd.Categorical(col_labels, categories=col_labels, ordered=True), "pct": 102.5, "label": top_annotations})
        p = p + geom_text(aes("col", "pct", label="label"), data=ann_df, inherit_aes=False, va="bottom", size=7)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    p.save(str(out_path), dpi=180, verbose=False, limitsize=False)
