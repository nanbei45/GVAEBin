"""Two-relation graph construction; original HNSW and edge ordering retained."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import hnswlib
import dgl
import torch

def adaptive_k_longread(n):
    k = int(np.log2(n) / 2)
    k = max(3, k)
    k = min(20, k)
    return k

def safe_knn_neighbors_hnsw_with_threshold(features, k, space='cosine', lambda_std=0.5, min_degree=2):
    n, dim = features.shape
    k = min(k, n - 1)
    if k < 1:
        return [[] for _ in range(n)], [[] for _ in range(n)]
    index = hnswlib.Index(space=space, dim=dim)
    index.init_index(max_elements=n, ef_construction=200, M=16)
    index.add_items(features)
    index.set_ef(max(50, k * 3))
    labels, dists = index.knn_query(features, k=k + 1)
    neighbors = []
    sims = []
    isolated_nodes = 0
    for i in range(n):
        nbr = labels[i][1:]
        dst = dists[i][1:]
        sim = 1 - dst
        sim = np.nan_to_num(sim, nan=0, posinf=0, neginf=0)
        mu = np.mean(sim)
        sigma = np.std(sim)
        threshold = mu + lambda_std * sigma
        mask = sim >= threshold
        valid_nbr = nbr[mask]
        valid_sim = sim[mask]
        if len(valid_nbr) < min_degree:
            idx = np.argsort(sim)[::-1]
            valid_nbr = nbr[idx[:min_degree]]
            valid_sim = sim[idx[:min_degree]]
            isolated_nodes += 1
        neighbors.append(valid_nbr.tolist())
        sims.append(valid_sim.tolist())
    print(f'补充连接节点数={isolated_nodes}')
    return (neighbors, sims)

def build_knn_graph_auto(seq_features, abundance_features, K=2, mutual=True):
    n = seq_features.shape[0]
    abundance_dim = abundance_features.shape[1]
    k_seq = 1
    k_ab = K - k_seq
    print(f'\nAdaptive K={K}')
    print(f'TNF K={k_seq}')
    print(f'Abundance K={k_ab}')
    if abundance_dim >= 1:
        seq_neighbors, seq_sims = safe_knn_neighbors_hnsw_with_threshold(seq_features, k_seq)
        ab_neighbors, ab_sims = safe_knn_neighbors_hnsw_with_threshold(abundance_features, k_ab)


        src_nodes, dst_nodes, edge_types, weights = ([], [], [], [])
        for i in range(n):
            for k, j in enumerate(seq_neighbors[i]):
                if not mutual or i in seq_neighbors[j]:
                    src_nodes.append(i)
                    dst_nodes.append(j)
                    edge_types.append(1)
                    weights.append(seq_sims[i][k])
            for k, j in enumerate(ab_neighbors[i]):
                if not mutual or i in ab_neighbors[j]:
                    src_nodes.append(i)
                    dst_nodes.append(j)
                    edge_types.append(0)
                    weights.append(ab_sims[i][k])
    else:
        k_seq = K
        seq_neighbors, seq_sims = safe_knn_neighbors_hnsw_with_threshold(seq_features, k_seq)
        src_nodes, dst_nodes, edge_types, weights = ([], [], [], [])
        for i in range(n):
            for k, j in enumerate(seq_neighbors[i]):
                if not mutual or i in seq_neighbors[j]:
                    src_nodes.append(i)
                    dst_nodes.append(j)
                    edge_types.append(1)
                    weights.append(seq_sims[i][k])
    total_edges = len(src_nodes)
    seq_edges = edge_types.count(1)
    ab_edges = edge_types.count(0)
    print(f'图构建完成: 总边数={total_edges}, 序列边={seq_edges}, 丰度边={ab_edges}')
    print(f'平均每个节点的边数: {total_edges / n:.2f}')
    return (src_nodes, dst_nodes, edge_types, weights)

def build_dgl_graph(src_nodes, dst_nodes, edge_types, weights, num_nodes, abundance_features, seq_features):
    print('构建DGL图...')
    src_tensor = torch.tensor(src_nodes, dtype=torch.int64)
    dst_tensor = torch.tensor(dst_nodes, dtype=torch.int64)
    weights_array = np.array(weights)
    weights_array = np.nan_to_num(weights_array, nan=0.0, posinf=0.0, neginf=0.0)
    weights_tensor = torch.tensor(weights_array, dtype=torch.float32)
    g = dgl.graph((src_tensor, dst_tensor), num_nodes=num_nodes)
    g.edata['etype'] = torch.tensor(edge_types, dtype=torch.int64)
    g.edata['weight'] = weights_tensor
    g.ndata['abundance_feat'] = torch.tensor(abundance_features, dtype=torch.float32)
    g.ndata['seq_feat'] = torch.tensor(seq_features, dtype=torch.float32)
    print(f'Graph built: {g}')
    return g


def build_graphs(samples, prepared, features, output, abundance="coverage", fixed_k=None):
    """Use all samples as abundance dimensions, then build one graph per assembly."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    feature_file, value = ("coverage.tsv", "coverage_depth") if abundance == "coverage" else ("rpkm.tsv", "rpkm_normalized")
    abundance_frame = pd.read_csv(Path(features) / feature_file, sep="\t", dtype={"sample": str, "contig": str}).pivot(
        index="contig", columns="sample", values=value)
    sequence = pd.read_csv(Path(features) / "sequence.csv", index_col=0, dtype={"contig": str})
    abundance_frame = abundance_frame.replace([np.inf, -np.inf], 0).fillna(0)
    sequence = sequence.replace([np.inf, -np.inf], 0).fillna(0)
    contigs = pd.read_csv(Path(prepared) / "contigs.tsv", sep="\t", dtype={"sample": str, "contig": str})
    for sample in samples:
        names = contigs.loc[contigs["sample"].eq(sample["sample"]) & contigs["model_input"].eq(1), "contig"].tolist()
        if not names:
            print(f"Graph: {sample['sample']} has no contigs meeting the length threshold")
            continue
        seq = sequence.loc[names].values
        ab = abundance_frame.loc[names].values
        k = fixed_k if fixed_k is not None else adaptive_k_longread(len(names))
        src, dst, types, weights = build_knn_graph_auto(seq, ab, K=k, mutual=True)
        graph = build_dgl_graph(src, dst, types, weights, len(names), ab, seq)
        dgl.save_graphs(str(output / f"{sample['sample']}_graph.bin"), [graph])
        (output / f"{sample['sample']}_contigs.json").write_text(json.dumps(names))
