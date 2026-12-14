#!/usr/bin/env python3
"""Unit and live end-to-end smoke tests for the 5-script kuickklust benchmarking suite."""

from __future__ import annotations

import csv
import gzip
import json
import math
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))

import bench_lib as bl  # noqa: E402
import download_real_data as drd  # noqa: E402
import generate_mock_data as gmd  # noqa: E402
import grid_search as gs  # noqa: E402

FWD_CONCRETE = "AGAGTTTGATCATGGCTCAG"
REV_RC_CONCRETE = "AAGTCGTAACAAGGTAGCC"


def _rand_dna(length: int, rng: random.Random) -> str:
    return "".join(rng.choice("ACGT") for _ in range(length))


def _mutate(seq: str, rate: float, rng: random.Random) -> str:
    bases = "ACGT"
    out = []
    for ch in seq:
        u = rng.random()
        if u < rate * 0.15:
            continue
        if u < rate * 0.30:
            out.append(ch)
            out.append(rng.choice(bases))
        elif u < rate:
            out.append(rng.choice([b for b in bases if b != ch]))
        else:
            out.append(ch)
    return "".join(out)


class TestBenchLib(unittest.TestCase):
    def test_phylo_and_msa_metrics(self) -> None:
        tree = bl.midpoint_root(bl.parse_newick("((T__a:0.1,A_kk__1:0.0):0.2,(T__b:0.1,A_kk__2:0.05):0.2);"))
        uf = bl.unifrac_distances(tree, {"T__a": 50, "T__b": 50}, {"A_kk__1": 50, "A_kk__2": 50})
        self.assertAlmostEqual(uf["weighted_unifrac"], 5.0 / 21.0, places=6)
        self.assertAlmostEqual(bl.faith_pd(tree, ["T__a", "T__b"]), 0.6, places=6)

        h, s, p, q = bl.orient_badread_record(b"@r1 op1,-strand,0-4\n", b"ACGTT\n", b"+\n", b"12345\n")
        self.assertIn(b",+strand,", h)
        self.assertEqual(s, b"AACGT\n")
        self.assertEqual(q, b"54321\n")

        pat = bl.patristic_nearest_truth(tree, {"A_kk__1": 80, "A_kk__2": 20}, ["T__a", "T__b"])
        self.assertAlmostEqual(pat["patristic_wmedian"], 0.10, places=6)
        self.assertAlmostEqual(pat["patristic_max"], 0.15, places=6)

        # Shared gaps and terminal overhangs must not penalize MSA identity.
        msa = {
            "T__a": "---ACGT--ACGTACGT---",
            "A_kk__1": "GGGACGT--ACGTACGTCCC",
        }
        res = bl.msa_nearest_truth_identity(msa, {"A_kk__1": 10}, ["T__a"])
        self.assertAlmostEqual(res["msa_id_wmean_pct"], 100.0, places=6)

    def test_taxon_normalization_and_eco(self) -> None:
        self.assertEqual(bl.normalize_taxon("s__Escherichia coli"), "Escherichia_coli")
        self.assertEqual(bl.normalize_taxon("Faecalibacterium prausnitzii_E"), "Faecalibacterium_prausnitzii_E")
        truth = {"Sp_A": 0.7, "Sp_B": 0.3}
        obs = {"Sp_A": 0.65, "Sp_B": 0.30, "Sp_FP": 0.05}
        det = bl.compute_detection_metrics(truth, obs)
        self.assertEqual((det["tp"], det["fp"], det["fn"]), (2, 1, 0))
        self.assertAlmostEqual(det["fp_read_pct"], 5.0, places=5)
        eco = bl.compute_ecological_metrics(truth, obs)
        self.assertAlmostEqual(eco["bray_curtis"], 0.05, places=6)

    def test_plotnine_stacked_barplot(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kk_plt_") as td:
            out_png = Path(td) / "bar.png"
            bl.save_stacked_barplot(
                ["Gold", "KK"],
                [{"Sp_A": 0.6, "Sp_B": 0.4}, {"Sp_A": 0.55, "Sp_B": 0.45}],
                out_png,
                title="Plotnine Bar Test",
                top_annotations=["Gold", "2c/2s"],
            )
            self.assertTrue(out_png.exists() and out_png.stat().st_size > 1000)
            wide_png = Path(td) / "wide.png"
            bl.save_stacked_barplot(
                [f"pt_{i}" for i in range(30)],
                [{"Sp_A": 0.6, "Sp_B": 0.4} for _ in range(30)],
                wide_png,
                title="Wide Grid Bar Test",
            )
            self.assertTrue(wide_png.exists() and wide_png.stat().st_size > 1000)

    def test_grid_search_default_grid_and_unique_labels(self) -> None:
        pts = gs.build_grid_points(
            idf_modes=gs.DEFAULT_IDF_MODES,
            kmer_weights=gs.DEFAULT_KMER_WEIGHTS,
            rbf_bins=gs.DEFAULT_RBF_BINS,
            vector_dims=gs.DEFAULT_VECTOR_DIMS,
            min_similarities=gs.DEFAULT_MIN_SIMILARITIES,
            resolutions=gs.DEFAULT_RESOLUTIONS,
            merge_identities=gs.DEFAULT_MERGE_IDENTITIES,
            chimera_min_scores=gs.DEFAULT_CHIMERA_MIN_SCORES,
        )
        self.assertEqual(len(pts), 15)
        self.assertEqual({p["idf_mode"] for p in pts}, {"dataset-sqrt"})
        tags = [gs.point_tag(p) for p in pts]
        labels = [gs.point_label(p) for p in pts]
        self.assertEqual(len(set(tags)), len(pts))
        self.assertEqual(len(set(labels)), len(pts))
        self.assertTrue(all("_idf-" in t for t in tags))

        # Multi-mode sweep keeps all tags and labels unique too.
        multi = gs.build_grid_points(
            idf_modes=gs.ALL_IDF_MODES, kmer_weights=[8], rbf_bins=[2], vector_dims=[2048],
            min_similarities=[0.65, 0.70], resolutions=[0.001], merge_identities=[0.995], chimera_min_scores=[0.28],
        )
        self.assertEqual(len({gs.point_tag(p) for p in multi}), 6)
        self.assertEqual(len({gs.point_label(p) for p in multi}), 6)

    def test_parse_kuickklust_log_and_phylo_rank_key(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kk_log_") as td:
            log_path = Path(td) / "kuickklust.log"
            log_path.write_text(
                "[   2.50s] stage 3 (cuVS CAGRA k-NN graph) done in 1.25s: nodes=1000, edges=20000, mean_deg=40.0, max_deg=500, isolated=12\n"
                "[   2.70s] stage 4 (CPM Leiden) done in 0.20s: raw_clusters=20, retained=8, dropped=12 (12 reads), clustered_reads=988/1000 (98.80%)\n"
                "[   4.00s] stage 5 (consensus & write outputs) done in 1.30s: align_merge=8->8 (1 pairs), chimeras=2 (450 reads, 10 pairs), wrote 6 clusters\n"
                "\nper_sample_summary:\nsample\ttotal_reads\tclustered_reads\tpct_clustered\tclusters_present\n"
                "s1\t600\t330\t55.00\t6\n"
                "s2\t400\t208\t52.00\t6\n"
                "[   4.00s] kuickklust finished in 4.00s\n",
                encoding="utf-8",
            )
            parsed = bl.parse_kuickklust_log(log_path)
            self.assertAlmostEqual(parsed["hnsw_sec"], 1.25, places=6)
            self.assertEqual(parsed["isolated_nodes"], 12)
            self.assertAlmostEqual(parsed["leiden_sec"], 0.20, places=6)
            self.assertEqual(parsed["total_reads"], 1000)
            self.assertEqual(parsed["chimeras_removed"], 2)
            self.assertEqual(parsed["chimera_reads"], 450)
            self.assertAlmostEqual(parsed["kuickklust_sec"], 4.00, places=6)
            self.assertEqual(parsed["sample_totals"], {"s1": 600, "s2": 400})

        # Legitimate chimera removal counts toward capture so heavy-chimera mocks aren't penalized.
        base = {
            "total_reads": 1000, "clustered_reads": 530, "chimera_reads": 450,
            "weighted_unifrac": 0.0120, "unweighted_unifrac": 0.050, "patristic_wmean": 0.0010,
            "msa_id_wmedian_pct": 99.90, "kuickklust_sec": 3.0,
        }
        worse_wuf = {**base, "clustered_reads": 980, "chimera_reads": 0, "weighted_unifrac": 0.0250}
        low_cap = {**base, "clustered_reads": 700, "chimera_reads": 0, "weighted_unifrac": 0.0050}
        self.assertLess(gs.rank_key("real", base), gs.rank_key("real", worse_wuf))
        self.assertLess(gs.rank_key("real", base), gs.rank_key("real", low_cap))

    def test_minimap2_exact_match_and_tie_consensus(self) -> None:
        rng = random.Random(515)
        base = _rand_dna(1500, rng)
        # 1-bp and 2-bp sister variants must NOT outvote a unique 100% exact match; exact ties still vote.
        sis_v1 = base[:200] + ("A" if base[200] != "A" else "C") + base[201:]
        sis_v2 = sis_v1[:400] + ("G" if sis_v1[400] != "G" else "T") + sis_v1[401:]
        tied_q = "".join(("T" if c != "T" else "A") if i % 100 == 0 else c for i, c in enumerate(base))
        with tempfile.TemporaryDirectory(prefix="kk_mm2_") as td:
            root = Path(td)
            emu_db = root / "emu_db"
            emu_db.mkdir()
            (emu_db / "species_taxid.fasta").write_text(
                f">1:exact_sp\n{base}\n>2:sis_a\n{sis_v1}\n>2:sis_b\n{sis_v2}\n"
                f">3:tie_a\n{tied_q}\n>3:tie_b\n{tied_q}\n>4:contam\n{tied_q}\n",
                encoding="utf-8",
            )
            (emu_db / "taxonomy.tsv").write_text(
                "tax_id\tspecies\tgenus\tfamily\torder\tclass\tphylum\tsuperkingdom\n"
                "1\tExact_sp\tGenA\tF\tO\tC\tP\tBacteria\n"
                "2\tSister_sp\tGenA\tF\tO\tC\tP\tBacteria\n"
                "3\tMajority_sp\tGenB\tF\tO\tC\tP\tBacteria\n"
                "4\tContam_sp\tGenC\tF\tO\tC\tP\tBacteria\n",
                encoding="utf-8",
            )
            reps = root / "reps.fasta"
            reps.write_text(f">c1;size=100\n{base}\n>c2;size=20\n{tied_q}\n", encoding="utf-8")
            emu_fa, tid_to_tax = bl.load_emu_db(emu_db)
            mmi = bl.ensure_minimap2_index(emu_fa, root / "db.mmi", threads=2)
            hits, meta = bl.classify_fasta_minimap2(
                reps_fasta=reps, target_path=mmi, tid_to_tax=tid_to_tax, out_dir=root / "out", threads=2,
            )
            self.assertEqual(hits["c1"]["species"], "Exact_sp")
            self.assertEqual(hits["c1"]["n_top_hits"], 1)
            self.assertEqual(hits["c2"]["species"], "Majority_sp")
            self.assertAlmostEqual(hits["c2"]["consensus_frac"], 2.0 / 3.0, places=5)
            self.assertEqual(meta["tied_clusters"], 1)

    def test_select_candidate_genomes_filters_missing_and_short_ssu(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kk_meta_") as td:
            meta_tsv = Path(td) / "meta.tsv"
            with meta_tsv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh, delimiter="\t")
                w.writerow(["accession", "gtdb_taxonomy", "gtdb_representative", "checkm2_completeness", "checkm2_contamination", "ssu_count", "ssu_length"])
                # Sp1 has a 16S-less MAG with higher completeness and a full-length 16S genome; must pick the latter.
                w.writerow(["GB_GCA_000000001.1", "d__Bacteria;g__GenA;s__GenA sp1", "t", "99.9", "0.0", "0", "none"])
                w.writerow(["GB_GCA_000000002.1", "d__Bacteria;g__GenA;s__GenA sp1", "f", "96.0", "1.0", "2", "1520"])
                # Sp2 only has a truncated 16S fragment (<1300 bp); must be excluded.
                w.writerow(["RS_GCF_000000003.1", "d__Bacteria;g__GenB;s__GenB sp2", "t", "99.5", "0.1", "1", "900"])
                # Sp3 has a full-length 16S; must be kept.
                w.writerow(["RS_GCF_000000004.1", "d__Bacteria;g__GenC;s__GenC sp3", "t", "99.0", "0.2", "4", "1540"])
            cands = gmd.select_candidate_genomes(
                meta_tsv, n_species=2, sister_pairs=0, min_completeness=95.0, max_contamination=5.0, seed=42,
            )
            self.assertEqual(set(cands), {"GCA_000000002.1", "GCF_000000004.1"})

    def test_no_direct_matplotlib_imports(self) -> None:
        for py in sorted(SCRIPTS_DIR.glob("*.py")):
            if py.name == Path(__file__).name:
                continue
            txt = py.read_text(encoding="utf-8")
            self.assertNotIn("import matplotlib", txt, f"Found direct matplotlib import in {py.name}")
            self.assertNotIn("from matplotlib", txt, f"Found direct matplotlib import in {py.name}")


class TestDownloadRealHelpers(unittest.TestCase):
    def test_real_mock_manifests(self) -> None:
        self.assertEqual(len(drd.D6331_STRAINS), 19)
        self.assertAlmostEqual(sum(x[3] for x in drd.D6331_STRAINS), 100.0, delta=0.1)
        self.assertEqual(len(drd.D6305_STRAINS), 8)
        self.assertAlmostEqual(sum(x[3] for x in drd.D6305_STRAINS), 100.0, places=6)
        self.assertEqual(len(drd.ATCC_MSA1003_STRAINS), 20)
        self.assertAlmostEqual(sum(x[3] for x in drd.ATCC_MSA1003_STRAINS), 100.0, places=6)
        self.assertEqual(len({x[1] for x in drd.ATCC_MSA1003_STRAINS}), 20)
        self.assertNotIn("ensure_gtdb_r232", (SCRIPTS_DIR / "download_real_data.py").read_text(encoding="utf-8"))

    def test_parse_gtdbtk_summaries_bac_and_ar(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kk_gtdbtk_") as td:
            root = Path(td)
            (root / "gtdbtk.bac120.summary.tsv").write_text(
                "user_genome\tclassification\n"
                "GCF_000005845.2\td__Bacteria;p__Pseudomonadota;c__Gammaproteobacteria;o__Enterobacterales;f__Enterobacteriaceae;g__G047199095;s__G047199095 sp047199095\n"
                "GCF_000015985.1\td__Bacteria;p__Pseudomonadota;c__Alphaproteobacteria;o__Rhodobacterales;f__Rhodobacteraceae;g__Cereibacter_A;s__Cereibacter_A sphaeroides\n",
                encoding="utf-8",
            )
            (root / "gtdbtk.ar53.summary.tsv").write_text(
                "user_genome\tclassification\n"
                "Methanobrevibacter_smithii\td__Archaea;p__Methanobacteriota;c__Methanobacteria;o__Methanobacteriales;f__Methanobacteriaceae;g__Methanobrevibacter_A;s__Methanobrevibacter_A smithii\n",
                encoding="utf-8",
            )
            parsed = drd.parse_gtdbtk_summaries(root)
            self.assertEqual(parsed["GCF_000005845.2"], ("G047199095_sp047199095", "G047199095"))
            self.assertEqual(parsed["GCF_000015985.1"], ("Cereibacter_A_sphaeroides", "Cereibacter_A"))
            self.assertEqual(parsed["Methanobrevibacter_smithii"], ("Methanobrevibacter_A_smithii", "Methanobrevibacter_A"))

    def test_extract_16s_and_weighted_gold(self) -> None:
        rng = random.Random(77)
        s16_a = _rand_dna(1500, rng)
        s16_b = _rand_dna(1480, rng)
        s23 = _rand_dna(2900, rng)
        with tempfile.TemporaryDirectory(prefix="kk_rna_") as td:
            root = Path(td)
            rna_gz = root / "rna.fna.gz"
            with gzip.open(rna_gz, "wt", encoding="utf-8") as fh:
                fh.write(f">lcl|c1_rrna_1 [product=16S ribosomal RNA] [gbkey=rRNA]\n{s16_a}\n")
                fh.write(f">lcl|c1_rrna_2 [product=23S ribosomal RNA] [gbkey=rRNA]\n{s23}\n")
                fh.write(f">lcl|c1_trna_1 [product=tRNA-Ala] [gbkey=tRNA]\nACGTACGT\n")
            extracted = drd.extract_16s_from_refseq_rna(rna_gz)
            self.assertEqual(extracted, [s16_a])

            # Verify draft ATCC 9027 weighting uses true rrn_copies=4 even when only 1 contig operon is present.
            n_sp, n_ops = drd.write_weighted_operons_and_gold(
                strain_weights={"GCF_A": 18.0 * 4, "GCF_B": 1.8 * 4},
                strain_operons={"GCF_A": [("GCF_A__op1", s16_a), ("GCF_A__op2", s16_a)], "GCF_B": [("GCF_B__op1", s16_b)]},
                strain_tax={"GCF_A": ("Species_A", "Genus_A"), "GCF_B": ("Species_B", "Genus_B")},
                operons_fa=root / "trimmed_operons.fasta",
                dups_tsv=root / "operon_dups.tsv",
                gold_tsv=root / "gold_standard.tsv",
            )
            self.assertEqual((n_sp, n_ops), (2, 2))
            gold = bl.load_gold_standard(root / "gold_standard.tsv")
            self.assertAlmostEqual(gold["Species_A"], 10.0 / 11.0, places=5)
            self.assertAlmostEqual(gold["Species_B"], 1.0 / 11.0, places=5)


class TestGenerateMockAndBenchmarkSmoke(unittest.TestCase):
    def test_generate_mock_and_benchmark_tools_end_to_end(self) -> None:
        kk_bin = REPO_ROOT / "target" / "release" / "kuickklust"
        if not kk_bin.exists():
            self.skipTest(f"Release binary not built: {kk_bin}")

        rng = random.Random(123)
        with tempfile.TemporaryDirectory(prefix="kk_e2e_") as td:
            root = Path(td)
            # Build a compact GTDB fixture (6 species across 5 genera, incl. 1 sister pair).
            meta_gz = root / "meta.tsv.gz"
            ssu_gz = root / "ssu.fna.gz"
            emu_db = root / "emu_db"
            emu_db.mkdir()

            base_a = _rand_dna(1450, rng)
            sister_a = "".join(("G" if ch != "G" else "T") if i % 40 == 0 else ch for i, ch in enumerate(base_a))
            seqs = [base_a, sister_a] + [_rand_dna(1450, rng) for _ in range(4)]
            taxa = [
                ("GenusA", "GenusA alpha"),
                ("GenusA", "GenusA beta"),
                ("GenusB", "GenusB gamma"),
                ("GenusC", "GenusC delta"),
                ("GenusD", "GenusD epsilon"),
                ("GenusE", "GenusE zeta"),
            ]
            with gzip.open(meta_gz, "wt", encoding="utf-8", newline="") as mf, gzip.open(ssu_gz, "wt", encoding="utf-8") as sf, (emu_db / "species_taxid.fasta").open("w", encoding="utf-8") as ef, (emu_db / "taxonomy.tsv").open("w", encoding="utf-8", newline="") as tf:
                mw = csv.writer(mf, delimiter="\t")
                mw.writerow(["accession", "gtdb_taxonomy", "gtdb_representative", "checkm2_completeness", "checkm2_contamination"])
                tw = csv.writer(tf, delimiter="\t")
                tw.writerow(["tax_id", "species", "genus", "family", "order", "class", "phylum", "superkingdom"])
                for idx, ((g, sp), seq) in enumerate(zip(taxa, seqs), start=1):
                    acc = f"RS_GCF_{idx:09d}.1"
                    mw.writerow([acc, f"d__Bacteria;p__P;c__C;o__O;f__F;g__{g};s__{sp}", "t", "99.5", "0.1"])
                    sf.write(f">{acc}~ctg1 d__Bacteria;g__{g};s__{sp}\nAAAAA{FWD_CONCRETE}{seq}{REV_RC_CONCRETE}TTTTT\n")
                    ef.write(f">{idx}:{acc}~ctg1\n{seq}\n")
                    tw.writerow([idx, sp, g, "F", "O", "C", "P", "Bacteria"])

            mocks_out = root / "mocks"
            subprocess.run(
                [
                    sys.executable, str(SCRIPTS_DIR / "generate_mock_data.py"),
                    "-o", str(mocks_out), "--name", "smoke",
                    "--metadata", str(meta_gz), "--ssu-fasta", str(ssu_gz),
                    "--n-species", "4", "--profile", "dominant", "--dominant-frac", "0.70",
                    "--sister-pairs", "1", "--error-profiles", "hifi", "sup",
                    "--n-samples", "2", "--reads-per-sample", "120",
                    "--seed", "42", "-t", "2",
                ],
                check=True,
            )
            ds_hifi = mocks_out / "smoke_hifi"
            ds_sup = mocks_out / "smoke_sup"
            for ds in (ds_hifi, ds_sup):
                spec = bl.load_dataset_spec(ds)
                self.assertEqual(len(bl.list_fastqs(spec.reads_dir)), 2)
                gold = bl.load_gold_standard(spec.gold_path)  # type: ignore[arg-type]
                self.assertEqual(len(gold), 4)
                self.assertAlmostEqual(sum(gold.values()), 1.0, places=4)

            # Run benchmark_tools.py end-to-end on both generated datasets.
            bench_out = root / "bench_out"
            subprocess.run(
                [
                    sys.executable, str(SCRIPTS_DIR / "benchmark_tools.py"),
                    "--datasets", str(ds_hifi), str(ds_sup),
                    "--emu-db", str(emu_db),
                    "-o", str(bench_out),
                    "--processor", "cpu",
                    "--binary", str(kk_bin),
                    "-t", "2",
                ],
                check=True,
            )

            for fname in (
                "phylo_clustering_summary.tsv",
                "species_3way_summary.tsv",
                "per_species_abundance.tsv",
                "fig1_phylo_sequence_eval.png",
                "fig2_species_3way_eval.png",
                "fig3_joint_phylogeny.png",
                "composition_smoke_hifi.png",
                "composition_smoke_sup.png",
            ):
                p = bench_out / fname
                self.assertTrue(p.exists() and p.stat().st_size > 0, f"Missing expected output: {fname}")

            with (bench_out / "species_3way_summary.tsv").open("r", encoding="utf-8", newline="") as fh:
                srows = list(csv.DictReader(fh, delimiter="\t"))
            self.assertEqual(len(srows), 8)  # 2 datasets x 4 arms
            kk_hifi = next(r for r in srows if r["dataset"] == "smoke_hifi" and r["arm"] == "kuickklust")
            self.assertGreaterEqual(float(kk_hifi["f1"]), 0.75)
            self.assertLess(float(kk_hifi["bray_curtis"]), 0.25)

            # Verify incremental meta & JSON error_profile detection.
            self.assertEqual(json.loads((ds_hifi / "dataset_meta.json").read_text())["error_profile"], "hifi")

            # Run grid_search.py end-to-end (1 point, then add a 2nd point without --force to verify tree cache invalidation).
            grid_out = root / "grid_out"
            grid_base_cmd = [
                sys.executable, str(SCRIPTS_DIR / "grid_search.py"),
                "--datasets", str(ds_hifi),
                "--emu-db", str(emu_db),
                "-o", str(grid_out),
                "--processor", "cpu",
                "--binary", str(kk_bin),
                "--resolutions", "0.001",
                "-t", "2",
            ]
            subprocess.run([*grid_base_cmd, "--min-similarities", "0.70"], check=True)
            ds_grid = grid_out / "smoke_hifi"
            for fname in ("grid_summary.tsv", "grid_ranked.tsv", "grid_phylo_summary.png", "grid_species_barplot.png", "phylo/joint_tree.nwk"):
                p = ds_grid / fname
                self.assertTrue(p.exists() and p.stat().st_size > 0, f"Missing grid output: {fname}")
            with (ds_grid / "grid_ranked.tsv").open("r", encoding="utf-8", newline="") as fh:
                grows_1 = list(csv.DictReader(fh, delimiter="\t"))
            self.assertEqual(len(grows_1), 1)
            for col in ("weighted_unifrac", "unweighted_unifrac", "patristic_wmean", "msa_id_wmedian_pct", "bray_curtis"):
                self.assertTrue(math.isfinite(float(grows_1[0][col])), f"Non-finite {col} in grid_ranked.tsv")

            # Adding a second grid point without --force must rebuild the joint phylogeny cleanly.
            subprocess.run([*grid_base_cmd, "--min-similarities", "0.70", "0.75"], check=True)
            with (ds_grid / "grid_ranked.tsv").open("r", encoding="utf-8", newline="") as fh:
                grows_2 = list(csv.DictReader(fh, delimiter="\t"))
            self.assertEqual(len(grows_2), 2)
            joint_txt = (ds_grid / "phylo" / "joint_unaligned.fasta").read_text(encoding="utf-8")
            for r in grows_2:
                self.assertTrue(math.isfinite(float(r["weighted_unifrac"])))
                self.assertIn(f">A_{r['tag']}__", joint_txt)

    def test_calibrate_gtdb_merge_identity_end_to_end(self) -> None:
        helper_bin = REPO_ROOT / "target" / "release" / "examples" / "calibrate_pairs"
        if not helper_bin.exists():
            self.skipTest(f"Helper binary not built: {helper_bin}")

        rng = random.Random(321)
        with tempfile.TemporaryDirectory(prefix="kk_cal_") as td:
            root = Path(td)
            meta_gz = root / "meta.tsv.gz"
            ssu_gz = root / "ssu.fna.gz"
            cal_out = root / "cal_out"

            # 4 species (1 sister pair), 2 genomes/species, 2 operons/genome so intra, inter & sister pools are populated.
            base_a = _rand_dna(1450, rng)
            sister_a = _mutate(base_a, 0.025, rng)
            sp_bases = [
                ("GenusA", "GenusA alpha", base_a),
                ("GenusA", "GenusA beta", sister_a),
                ("GenusB", "GenusB gamma", _rand_dna(1450, rng)),
                ("GenusC", "GenusC delta", _rand_dna(1450, rng)),
            ]
            with gzip.open(meta_gz, "wt", encoding="utf-8", newline="") as mf, gzip.open(ssu_gz, "wt", encoding="utf-8") as sf:
                mw = csv.writer(mf, delimiter="\t")
                mw.writerow(["accession", "gtdb_taxonomy", "gtdb_representative", "checkm2_completeness", "checkm2_contamination"])
                g_idx = 0
                for g, sp, bseq in sp_bases:
                    for gi in range(2):
                        g_idx += 1
                        acc = f"RS_GCF_{g_idx:09d}.1"
                        mw.writerow([acc, f"d__Bacteria;p__P;c__C;o__O;f__F;g__{g};s__{sp}", "t" if gi == 0 else "f", "99.5", "0.1"])
                        for oi in range(2):
                            seq = bseq if (gi == 0 and oi == 0) else _mutate(bseq, 0.004, rng)
                            sf.write(f">{acc}~ctg{oi} d__Bacteria;g__{g};s__{sp}\nAAAAA{FWD_CONCRETE}{seq}{REV_RC_CONCRETE}TTTTT\n")

            subprocess.run(
                [
                    sys.executable, str(SCRIPTS_DIR / "calibrate_gtdb.py"),
                    "-o", str(cal_out),
                    "--metadata", str(meta_gz), "--ssu-fasta", str(ssu_gz),
                    "--helper-bin", str(helper_bin),
                    "--processor", "cpu", "-t", "2",
                ],
                check=True,
            )
            for fname in ("merge_identity_curve.tsv", "merge_identity_summary.tsv", "merge_identity_calibration.png"):
                p = cal_out / fname
                self.assertTrue(p.exists() and p.stat().st_size > 0, f"Missing calibration output: {fname}")
            with (cal_out / "merge_identity_summary.tsv").open("r", encoding="utf-8", newline="") as fh:
                srows = list(csv.DictReader(fh, delimiter="\t"))
            self.assertEqual(len(srows), 9)
            row_995 = next(r for r in srows if r["merge_identity"] == "0.995")
            for col in ("iso_p_diff_species", "intragenomic_recall", "intergenome_recall", "nearest_sister_false_merge"):
                v = float(row_995[col])
                self.assertTrue(0.0 <= v <= 1.0, f"Unexpected {col}={v} at merge_identity=0.995")


if __name__ == "__main__":
    unittest.main()
