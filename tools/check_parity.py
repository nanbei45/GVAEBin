"""Compare a supplied original four-script directory with the packaged implementation.

Run: python tools/check_parity.py /path/to/original
No production datasets are read or modified.
"""

import importlib.util
import logging
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import dgl

from gvaebin import model as new
from gvaebin.features import extract_features
from gvaebin.graph import build_knn_graph_auto
from gvaebin.markers import MarkerIndex


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


root = Path(sys.argv[1])
old = load(root / "model.py", "original_model")
old_tnf = load(root / "extract_tnf.py", "original_features")
old_graph = load(root / "create_graph.py", "original_graph")
logger = logging.getLogger("parity")
logger.addHandler(logging.NullHandler())
torch.set_num_threads(1)
rng = np.random.default_rng(81)

# Network, loss and gradient equivalence with identical weights and random draws.
g = dgl.graph(([0, 1, 2, 3], [1, 2, 3, 0]), num_nodes=4)
g.edata["etype"] = torch.tensor([0, 1, 0, 1])
g.edata["weight"] = torch.ones(4, 1)
a, s = torch.softmax(torch.randn(4, 3), 1), torch.randn(4, 7)
old_net, new_net = old.GraphVAE(3, 7, dropout=0.4), new.GraphVAE(3, 7, dropout=0.4)
new_net.load_state_dict(old_net.state_dict())
torch.manual_seed(123)
old_out = old_net(g, a, s)
old_loss = old.vae_loss(a, old_out[0], s, *old_out[1:])[0]
old_loss.backward()
torch.manual_seed(123)
new_out = new_net(g, a, s)
new_loss = new.vae_loss(a, new_out[0], s, *new_out[1:])[0]
new_loss.backward()
for x, y in zip(old_out, new_out):
    torch.testing.assert_close(x, y, rtol=0, atol=0)
for x, y in zip(old_net.parameters(), new_net.parameters()):
    if x.grad is not None:
        torch.testing.assert_close(x.grad, y.grad, rtol=0, atol=0)
print("PASS: network, VAE loss and gradients are identical")

contigs = [f"s__contig_{i}" for i in range(80)]
markers = MarkerIndex({name: {"bacteria": [f"m{i % 120}"]} for i, name in enumerate(contigs)})
emb = rng.normal(size=(80, 8))
emb /= np.linalg.norm(emb, axis=1, keepdims=True)
for mode in ("hifi", "no_hifi"):
    before = old.multi_scale_full_binning_pipeline(logger, emb, [2, 4, 6], False, mode)
    after = new.multi_scale_full_binning_pipeline(logger, emb, [2, 4, 6], False, mode)
    for x, y in zip(before, after):
        np.testing.assert_array_equal(x["labels"], y["labels"])
    x = old.integrate_multiscale_clusters(logger, before, contigs, markers, "s", hq_comp_thresh=5)
    y = new.integrate_multiscale_clusters(logger, after, contigs, markers, "s", hq_comp_thresh=5)
    np.testing.assert_array_equal(x[0], y[0])
    assert x[1:] == y[1:]
print("PASS: both clustering modes and greedy multiscale selection")

# Dense connectivity, no-connectivity and ties in target size use identical components.
for threshold in (0., 0.3, 0.95):
    points = rng.normal(size=(600, 8))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    labs = np.repeat(np.arange(300), 2)
    for mode in ("hifi", "no_hifi"):
        x = old.merge_small_clusters(logger, labs, points, merge_cos_thr=threshold, data_type=mode, verbose=False)
        y = new.merge_small_clusters(logger, labs, points, merge_cos_thr=threshold, data_type=mode, verbose=False)
        np.testing.assert_array_equal(x, y)
print("PASS: exact connected components, merge ties and noise labels at three thresholds")

# Many overlapping candidates, tied marker scores and several contamination allowances.
trial_markers = MarkerIndex({name: {"bacteria": rng.choice([f"m{i}" for i in range(120)], 30, replace=False).tolist()} for name in contigs})
trials = [{"min_cluster_size": scale, "labels": rng.integers(0, 20, len(contigs))} for scale in (2, 3, 4, 5)]
for threshold in (5., 50., 90.):
    levels = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]
    x = old.integrate_multiscale_clusters(logger, trials, contigs, trial_markers, "s", threshold, levels)
    y = new.integrate_multiscale_clusters(logger, trials, contigs, trial_markers, "s", threshold, levels)
    np.testing.assert_array_equal(x[0], y[0])
    assert x[1:] == y[1:]
print("PASS: stable greedy selection for overlaps, tied scores and threshold sweeps")

seq, ab = rng.normal(size=(20, 10)), rng.random((20, 3))
x = old_graph.build_knn_graph_auto(seq, ab, K=3)
y = build_knn_graph_auto(seq, ab, K=3)
assert x == y
print("PASS: graph edges, relation types, order and weights")

with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    fasta = tmp / "reference.fasta"
    fasta.write_text("".join(f">{name}\n" + "".join(rng.choice(list("ATCG"), 200)) + "\n" for name in contigs))
    old_tnf.extract_tnf_features_incremental(fasta, tmp / "old.csv", k=5, n_components=8, batch_size=40)
    extract_features(fasta, tmp, k=5, components=8, batch_size=40)
    x, y = pd.read_csv(tmp / "old.csv", index_col=0), pd.read_csv(tmp / "sequence.csv", index_col=0)
    np.testing.assert_allclose(x.values, y.values, rtol=1e-10, atol=1e-12)
    print("PASS: IncrementalPCA, whitening, Z-score and GC features")

    # Also check the actual default 512-component / 5000-batch configuration.
    default_fasta = tmp / "default.fa"
    default_fasta.write_text("".join(f">c{i}\n" + "".join(rng.choice(list("ATCG"), 400)) + "\n" for i in range(520)))
    default_out = tmp / "default_features"
    default_out.mkdir()
    old_tnf.extract_tnf_features_incremental(default_fasta, tmp / "default_old.csv")
    extract_features(default_fasta, default_out)
    x = pd.read_csv(tmp / "default_old.csv", index_col=0)
    y = pd.read_csv(default_out / "sequence.csv", index_col=0)
    np.testing.assert_allclose(x.values, y.values, rtol=1e-10, atol=1e-12)
    print("PASS: original default 512-component IncrementalPCA features")

    # Original FASTA-based candidate assessment vs direct membership assessment.
    labels = np.array([0] * 40 + [1] * 39 + [-1])
    bins, split = tmp / "bins", tmp / "split"
    old.save_bins_fasta_from_labels(labels, contigs, fasta, bins, "s", logger)
    for split_mode in (False, True):
        x = old.run_scg_assessment_fast(bins, split, markers, "s", logger, split_mode)
        y = new.assess_labels(labels, contigs, markers, "s", logger, split_mode)
        assert x == y
    print("PASS: candidate/single-contig marker assessment and names")

    # Exercise removal-index remapping without changing inherited quality estimates.
    labels = np.arange(80) // 4
    quality = {f"s_bin_cluster_{i}": (80., 7., "bacteria") for i in range(20)}
    current = list(range(1, 80, 2))
    x = old.remap_checkm_results_after_removal(labels, quality, emb, current, list(range(80)), "s")
    y = new.remap_checkm_results_after_removal(labels, quality, emb, current, list(range(80)), "s")
    np.testing.assert_array_equal(x[0], y[0])
    assert x[1] == y[1]
    np.testing.assert_array_equal(x[2], y[2])
    print("PASS: post-removal labels, quality and embeddings")
