"""Same-seed CPU training regression against the original 500-epoch adaptation path."""

import importlib.util
import logging
import sys
import tempfile
import time
from pathlib import Path

import dgl
import numpy as np
import torch

from gvaebin import model as new
from gvaebin.markers import MarkerIndex

spec = importlib.util.spec_from_file_location("original_model", Path(sys.argv[1]) / "model.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
torch.set_num_threads(1)
logging.disable(logging.CRITICAL)
names = [f"s__contig_{i}" for i in range(40)]
g = dgl.graph((list(range(40)), [(i+1) % 40 for i in range(40)]), num_nodes=40)
g.edata["etype"] = torch.tensor([i % 2 for i in range(40)])
g.edata["weight"] = torch.ones(40, 1)
torch.manual_seed(3)
ab, seq = torch.rand(40, 3), torch.rand(40, 8)
captured = []
network = old.GraphVAE


def record_network(*args, **kwargs):
    obj = network(*args, **kwargs)
    captured.append(obj)
    return obj


old.GraphVAE = record_network
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    fasta = root / "all.fa"
    fasta.write_text("".join(f">{n}\n" + "ATCG" * 300 + "\n" for n in names))
    old.set_seed(42)
    start = time.perf_counter()
    old.train_with_quality_guided_graph_fast(g, ab, seq, names, str(fasta), root / "old", "s",
        torch.device("cpu"), {}, pretrain_epochs=2, max_iter_rounds=2)
    old_time = time.perf_counter() - start
    old_weights = captured[-1].state_dict()
    new.set_seed(42)
    start = time.perf_counter()
    new.train_with_quality_guided_graph_fast(g, ab, seq, names, str(fasta), root / "new", "s",
        torch.device("cpu"), MarkerIndex({}), pretrain_epochs=2, max_iter_rounds=2)
    new_time = time.perf_counter() - start
    weights = torch.load(root / "new/model.pt", weights_only=True)
    for key in old_weights:
        torch.testing.assert_close(old_weights[key], weights[key], rtol=0, atol=0)
    print(f"PASS: all final weights and BatchNorm state identical; old={old_time:.3f}s new={new_time:.3f}s")
