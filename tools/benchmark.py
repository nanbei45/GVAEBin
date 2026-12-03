"""Synthetic microbenchmarks; these are not whole-pipeline speed claims."""

import importlib.util
import json
import logging
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from Bio import SeqIO

from gvaebin.features import calculate_tnf
from gvaebin.model import sequence_index
from gvaebin import model as new_model
from gvaebin.markers import MarkerIndex

spec = importlib.util.spec_from_file_location("original_features", Path(sys.argv[1]) / "extract_tnf.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
rng = np.random.default_rng(81)
sequence = "".join(rng.choice(list("ATCGN"), 1000000))


def timed(function, repeats=3):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


np.testing.assert_array_equal(old.calculate_tnf(sequence), calculate_tnf(sequence))
result = {"scope": "synthetic microbenchmarks only", "kmer_bases": len(sequence)}
result["kmer_old_seconds"] = timed(lambda: old.calculate_tnf(sequence))
result["kmer_new_seconds"] = timed(lambda: calculate_tnf(sequence))
with tempfile.TemporaryDirectory() as tmp:
    fasta = Path(tmp) / "reference.fa"
    fasta.write_text("".join(f">c{i}\n" + "ATCG" * 500 + "\n" for i in range(1000)))

    def old_lookup():
        for i in range(20):
            with fasta.open() as handle:
                records = SeqIO.to_dict(SeqIO.parse(handle, "fasta"))
            assert len(records[f"c{i}"]) == 2000

    def new_lookup():
        records = sequence_index(str(fasta))
        for i in range(20):
            assert len(records[f"c{i}"]) == 2000

    result["fasta_old_seconds"] = timed(old_lookup)
    result["fasta_new_seconds"] = timed(new_lookup)
    sequence_index(str(fasta)).close()
    sequence_index.cache_clear()
spec = importlib.util.spec_from_file_location("original_model", Path(sys.argv[1]) / "model.py")
old_model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old_model)
logging.disable(logging.CRITICAL)
logger = logging.getLogger("benchmark")
names = [f"s__c_{i}" for i in range(500)]
markers = MarkerIndex({name: {"bacteria": [f"m{i}" for i in range(120)]} for name in names})
scales = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 18, 20, 25, 30]
trials = [{"min_cluster_size": scale, "labels": np.arange(len(names))} for scale in scales]
levels = [.05, .1, .15, .2, .25, .3, .35, .4]
before = old_model.integrate_multiscale_clusters(logger, trials, names, markers, "s", 90, levels)
after = new_model.integrate_multiscale_clusters(logger, trials, names, markers, "s", 90, levels)
np.testing.assert_array_equal(before[0], after[0])
assert before[1:] == after[1:]
result["candidate_bins"] = len(names) * len(scales)
result["candidate_old_seconds"] = timed(lambda: old_model.integrate_multiscale_clusters(logger, trials, names, markers, "s", 90, levels))
result["candidate_new_seconds"] = timed(lambda: new_model.integrate_multiscale_clusters(logger, trials, names, markers, "s", 90, levels))
labels = np.repeat(np.arange(1000), 2)
points = np.ones((2000, 8), dtype=np.float32)
before = old_model.merge_small_clusters(logger, labels, points, verbose=False)
after = new_model.merge_small_clusters(logger, labels, points, verbose=False)
np.testing.assert_array_equal(before, after)
result["merge_clusters"] = 1000
result["merge_old_seconds"] = timed(lambda: old_model.merge_small_clusters(logger, labels, points, verbose=False))
result["merge_new_seconds"] = timed(lambda: new_model.merge_small_clusters(logger, labels, points, verbose=False))
print(json.dumps(result, indent=2))
