"""Synthetic reads and supplied-BAM end-to-end checks. No production data.

python tools/smoke_test.py --markers-dir /path/to/markers --work validation_work/smoke
"""

import argparse
import csv
import hashlib
import itertools
import json
import os
import random
import subprocess
import sys
from pathlib import Path


p = argparse.ArgumentParser()
p.add_argument("--markers-dir", required=True)
p.add_argument("--work", required=True)
args = p.parse_args()
root = Path(args.work).resolve()
if root.exists():
    raise SystemExit("Use a fresh smoke-test directory")
inputs = root / "inputs"
inputs.mkdir(parents=True)
rng = random.Random(81)
codons = ["".join(x) for x in itertools.product("ATCG", repeat=3) if "".join(x) not in ("TAA", "TGA", "TAG")]
rows = []
for sample in ["test_one", "test_two"]:
    fasta, fastq = inputs / f"{sample}.fa", inputs / f"{sample}.fastq"
    with fasta.open("w") as assembly, fastq.open("w") as reads:
        for i in range(12):
            seq = "ATG" + "".join(rng.choices(codons, k=999)) + "TAA"
            assembly.write(f">contig_{i}\n{seq}\n")
            for j, start in enumerate([0, 1000]):
                read = seq[start:start+2000]
                reads.write(f"@r{i}_{j}\n{read}\n+\n" + "I" * len(read) + "\n")
    rows.append([sample, str(fasta), str(fastq), "", "hifi"])
manifest = inputs / "samples.tsv"
with manifest.open("w") as f:
    writer = csv.writer(f, delimiter="\t")
    writer.writerow(["sample", "contigs", "reads", "bam", "read_type"])
    writer.writerows(rows)
env = os.environ.copy()
env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
env["PYTHONHASHSEED"] = "42"
common = ["--markers-dir", args.markers_dir, "--threads", "1", "--device", "cpu",
          "--pca-components", "8", "--pca-batch-size", "24", "--epochs", "2",
          "--adapt-epochs", "2", "--rounds", "1"]


def run(manifest, out):
    subprocess.run([sys.executable, "-m", "gvaebin", "run", "--samples", str(manifest),
                    "--out", str(out), *common], env=env, check=True)


qc_out = root / "from_reads"
run(manifest, qc_out)
states = {p.name: p.read_bytes() for p in (qc_out / ".state").glob("*.json")}
run(manifest, qc_out)
assert states == {p.name: p.read_bytes() for p in (qc_out / ".state").glob("*.json")}
print("PASS: QC reads pipeline and exact checkpoint resume")

bam_manifest = inputs / "bams.tsv"
with bam_manifest.open("w") as f:
    writer = csv.writer(f, delimiter="\t")
    writer.writerow(["sample", "contigs", "reads", "bam", "read_type"])
    writer.writerows([s, fasta, "", str(qc_out / "bam" / f"{s}.sorted.bam"), typ]
                     for s, fasta, reads, bam, typ in rows)
bam_out = root / "from_bam"
run(bam_manifest, bam_out)
for name in ["rpkm.tsv", "coverage.tsv", "sequence.csv"]:
    assert (qc_out / "features" / name).read_bytes() == (bam_out / "features" / name).read_bytes()
assert not list((bam_out / "bam").glob("*.bam"))
for sample in ("test_one", "test_two"):
    assert (qc_out / "bins" / sample / "bin_quality.tsv").read_bytes() == (bam_out / "bins" / sample / "bin_quality.tsv").read_bytes()
    assert (qc_out / "bins" / sample / "membership.tsv").read_bytes() == (bam_out / "bins" / sample / "membership.tsv").read_bytes()
print("PASS: provided-BAM mode skips mapping and matches QC-derived features and retained bins")

# Exercise positive retention and the all-nodes-removed boundary with synthetic markers.
import logging
import dgl
import torch
from gvaebin.markers import MarkerIndex
from gvaebin.model import set_seed
from gvaebin.runner import bin_sample
logger_level = logging.root.manager.disable
logging.disable(logging.CRITICAL)
positive = root / "positive"
graphs = positive / "graphs"
graphs.mkdir(parents=True)
reference = positive / "reference.fa"
names = [f"positive__c_{i}" for i in range(12)]
reference.write_text("".join(f">{n}\n" + "ATCG" * 300 + "\n" for n in names))
graph = dgl.graph((list(range(12)), [(i+1) % 12 for i in range(12)]), num_nodes=12)
graph.edata["etype"] = torch.tensor([i % 2 for i in range(12)])
graph.edata["weight"] = torch.ones(12)
graph.ndata["abundance_feat"] = torch.ones(12, 2)
graph.ndata["seq_feat"] = torch.randn(12, 8)
dgl.save_graphs(str(graphs / "positive_graph.bin"), [graph])
(graphs / "positive_contigs.json").write_text(json.dumps(names))
marker_index = MarkerIndex({n: {"bacteria": [f"m{10*i+j}" for j in range(10)]} for i, n in enumerate(names)})
torch.set_num_threads(1)
set_seed(42)
bin_sample("positive", graphs, reference, marker_index, positive / "bins/positive", epochs=2, adapt_epochs=2, rounds=1)
with (positive / "bins/positive/bin_quality.tsv").open() as f:
    retained = list(csv.DictReader(f, delimiter="\t"))
assert len(retained) == 1 and float(retained[0]["marker_completeness"]) == 100
assert (positive / "bins/positive/unbinned.fasta").stat().st_size == 0
assert not (positive / "bins/positive/hq_bins").exists()
assert (positive / "bins/positive" / (retained[0]["bin"] + ".fasta")).is_file()
logging.disable(logger_level)
print("PASS: positive marker-selected bin export and empty remaining graph")
(root / "result.json").write_text(json.dumps({"qc_pipeline": "passed", "resume": "passed",
    "bam_pipeline": "passed", "positive_retention": "passed", "samples": 2, "contigs_per_sample": 12,
    "training_limits": {"pretrain": 2, "adapt": 2, "rounds": 1}}, indent=2))
