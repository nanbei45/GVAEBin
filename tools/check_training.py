"""Same-seed CPU reproducibility check for the current two-layer model."""
import logging
import tempfile
from pathlib import Path
import dgl
import torch
from gvaebin import model
from gvaebin.markers import MarkerIndex

torch.set_num_threads(1)
logging.disable(logging.CRITICAL)
names = [f"s__contig_{i}" for i in range(40)]
graph = dgl.graph((list(range(40)), [(i + 1) % 40 for i in range(40)]), num_nodes=40)
graph.edata["etype"] = torch.tensor([i % 2 for i in range(40)])
graph.edata["weight"] = torch.ones(40, 1)
torch.manual_seed(3)
ab, seq = torch.rand(40, 3), torch.rand(40, 8)
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    fasta = root / "reference.fa"
    fasta.write_text("".join(f">{n}\n" + "ATCG" * 300 + "\n" for n in names))
    states = []
    for name in ["first", "second"]:
        model.set_seed(42)
        model.train_with_quality_guided_graph_fast(graph, ab, seq, names, fasta, root / name, "s",
            torch.device("cpu"), MarkerIndex({}), pretrain_epochs=2, dec_finetune_epochs=2, max_iter_rounds=2)
        states.append(torch.load(root / name / "model.pt", weights_only=True))
    for key in states[0]:
        torch.testing.assert_close(states[0][key], states[1][key], rtol=0, atol=0)
print("PASS: current two-layer model weights and BatchNorm state are reproducible at the same seed")
