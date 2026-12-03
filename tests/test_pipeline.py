"""Small deterministic checks for input identity and the biological counting rules."""

import csv
import tempfile
import unittest
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pysam

from gvaebin.abundance import calculate_abundance, validate_bam
from gvaebin.features import calculate_tnf
from gvaebin.inputs import prepare_reference, read_samples
from gvaebin.markers import load_markers
from gvaebin.pipeline import stage


def fixture_bam(path):
    header = {"HD": {"VN": "1.6"}, "SQ": [{"SN": "B", "LN": 200}, {"SN": "A", "LN": 200}]}
    # Same read, repeated target, secondary and supplementary mappings, plus CIGAR D.
    with pysam.AlignmentFile(str(path), "wb", header=header) as bam:
        for name, target, flag, cigar, seq in [
            ("r1", 1, 0, "20M", "A" * 20), ("r1", 0, 256, "10M", "A" * 10),
            ("r1", 1, 256, "15M", "A" * 15), ("r2", 0, 0, "5M3D4M", "A" * 9),
            ("r3", 1, 2048, "8M", "A" * 8),
        ]:
            read = pysam.AlignedSegment()
            read.query_name, read.query_sequence = name, seq
            read.flag, read.reference_id, read.reference_start = flag, target, 0
            read.cigarstring, read.mapping_quality = cigar, 60
            bam.write(read)


class PipelineTests(unittest.TestCase):
    def test_kmer_order_and_ambiguous_bases(self):
        rng = np.random.default_rng(42)
        for k in (4, 5):
            for seq in ("", "NNNNN", "ATCGATCG", "atcgnatcg", "".join(rng.choice(list("ATCGN"), 10000))):
                kmers = ["".join(x) for x in product("ATCG", repeat=k)]
                counts = dict.fromkeys(kmers, 0)
                upper = seq.upper()
                for i in range(len(seq) - k + 1):
                    window = upper[i:i+k]
                    if window in counts:
                        counts[window] += 1
                total = sum(counts.values())
                expected = np.array([counts[x] / total if total else 0 for x in kmers])
                np.testing.assert_array_equal(calculate_tnf(seq, k), expected)

    def test_abundance_rules_and_header_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref, bam = root / "ref.fa", root / "sample.bam"
            ref.write_text(">A\n" + "A" * 200 + "\n>B\n" + "A" * 200 + "\n")
            fixture_bam(bam)
            calculate_abundance([{"sample": "s"}], [bam], ref, root)
            depth = pd.read_csv(root / "coverage.tsv", sep="\t").set_index("contig")
            rpkm = pd.read_csv(root / "rpkm.tsv", sep="\t").set_index("contig")
            self.assertAlmostEqual(depth.loc["A", "coverage_depth"], 10 / 200)
            self.assertAlmostEqual(depth.loc["B", "coverage_depth"], 17 / 200)
            self.assertAlmostEqual(rpkm.loc["A", "rpkm_normalized"], 1.5e9 / (3 * 200), places=7)
            self.assertAlmostEqual(rpkm.loc["B", "rpkm_normalized"], 1.5e9 / (3 * 200), places=7)
            with self.assertRaises(ValueError):
                validate_bam(bam, {"A": 200})

    def test_duplicate_original_ids_are_namespaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            samples = []
            for name in ("s1", "s2"):
                fasta = root / f"{name}.fa"
                fasta.write_text(">contig\nATCG\n")
                samples.append({"sample": name, "contigs": str(fasta)})
            mapping = prepare_reference(samples, root / "prepared", min_length=4)
            self.assertEqual([x[2] for x in mapping], ["s1__contig", "s2__contig"])
            with self.assertRaises(ValueError):
                prepare_reference(samples, root / "bad", contig_ids="original")

    def test_nested_qc_and_relative_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            assemblies, qc = root / "assemblies", root / "qc"
            assemblies.mkdir()
            reads = qc / "123/host_removal/nonhuman.fastq"
            reads.parent.mkdir(parents=True)
            reads.write_text("@r\nATCG\n+\nIIII\n")
            (assemblies / "123.fna").write_text(">c\nATCG\n")
            samples = read_samples(contigs_dir=assemblies, reads_dir=qc)
            self.assertEqual(samples[0]["sample"], "123")
            self.assertEqual(samples[0]["reads"], str(reads.resolve()))
            (root / "samples.tsv").write_text("sample\tcontigs\treads\n123\tassemblies/123.fna\tqc/123/host_removal/nonhuman.fastq\n")
            self.assertEqual(read_samples(manifest=root / "samples.tsv")[0]["contigs"], str((assemblies / "123.fna").resolve()))

    def test_marker_suffix_threshold_and_duplicate_hits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "bac120.tbl").write_text("# header\nshort_1 - m1 - 1e-11\nshort_2 - m1 - 1e-12\nshort_3 - m2 - 1e-10\ns__contig_7_1 - m3 - 1e-20\n")
            (root / "ar53.tbl").write_text("# no hits\n")
            markers = load_markers(root)
            self.assertEqual(markers["short"]["bacteria"], ["m1"])
            self.assertEqual(markers["s__contig_7"]["bacteria"], ["m3"])

    def test_resume_checks_output_and_parameters(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, output = root / "input", root / "output"
            source.write_text("input")
            calls = []

            def action():
                calls.append(1)
                output.write_text("output")

            stage(root, "example", [source], [output], [1], action)
            stage(root, "example", [source], [output], [1], action)
            self.assertEqual(len(calls), 1)
            with self.assertRaises(ValueError):
                stage(root, "example", [source], [output], [2], action)
            output.write_text("changed")
            with self.assertRaises(ValueError):
                stage(root, "example", [source], [output], [1], action)


if __name__ == "__main__":
    unittest.main()
