"""Adapt the preserved training core to per-sample graphs and inspectable outputs."""

import csv
import json
import logging
import random
import shutil
from pathlib import Path

import dgl
import numpy as np
import torch
from Bio import SeqIO

from .model import assess_bin_quality_from_markers, sequence_index, train_with_quality_guided_graph_fast


def bin_sample(sample, graphs, reference, marker_index, output, device="cpu", epochs=9999999,
               adapt_epochs=500, rounds=5, clustering_mode="no_hifi"):
    output = Path(output).resolve()
    # Only this generated, per-sample result directory is ever replaced.
    if output.name != sample or output.parent.name != "bins" or not output.is_relative_to(Path(graphs).resolve().parent):
        raise ValueError(f"Unexpected sample output path: {output}")
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    graph = dgl.load_graphs(str(Path(graphs) / f"{sample}_graph.bin"))[0][0]
    contigs = json.loads((Path(graphs) / f"{sample}_contigs.json").read_text())
    if len(contigs) != graph.num_nodes() or len(set(contigs)) != len(contigs):
        raise ValueError(f"{sample}: graph nodes and contig IDs are inconsistent")
    graph.edata["weight"] = graph.edata["weight"].float().reshape(-1, 1)
    logger = logging.getLogger("gvaebin.outputs")
    if len(contigs) >= 2:
        train_with_quality_guided_graph_fast(
            graph, graph.ndata["abundance_feat"], graph.ndata["seq_feat"], contigs,
            str(reference), output, sample, torch.device(device), marker_index,
            pretrain_epochs=epochs, dec_finetune_epochs=adapt_epochs,
            max_iter_rounds=rounds, data_type=clustering_mode,
        )
    else:
        # The original neural network cannot train BatchNorm on a single node.
        comp, cont, domain = assess_bin_quality_from_markers(contigs, marker_index, logger)
        if comp >= 90 and cont <= 5:
            folder = output / "hq_bins"
            folder.mkdir()
            SeqIO.write(sequence_index(str(reference))[contigs[0]], folder / f"{sample}_single.fasta", "fasta")
    assigned = set()
    with (output / "membership.tsv").open("w") as members, (output / "bin_quality.tsv").open("w") as quality:
        mw, qw = csv.writer(members, delimiter="\t"), csv.writer(quality, delimiter="\t")
        mw.writerow(["sample", "bin", "contig"])
        qw.writerow(["sample", "bin", "n_contigs", "length", "marker_completeness", "marker_contamination", "domain"])
        for path in sorted((output / "hq_bins").glob("*.fasta")):
            records = list(SeqIO.parse(path, "fasta"))
            names = [r.id for r in records]
            comp, cont, domain = assess_bin_quality_from_markers(names, marker_index, logger)
            qw.writerow([sample, path.stem, len(names), sum(map(len, records)), comp, cont, domain])
            mw.writerows((sample, path.stem, name) for name in names)
            assigned.update(names)
    index = sequence_index(str(reference))
    SeqIO.write((index[name] for name in contigs if name not in assigned), output / "unbinned.fasta", "fasta")
    torch.save({"python": random.getstate(), "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []},
               output / "rng_state.pt")
