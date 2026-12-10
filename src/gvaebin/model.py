"""Two-layer gated GVAEBin with five clustering scales and marker-guided recovery."""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import csv
import hashlib
import json
import logging
import random
import shutil
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import dgl
import hdbscan
import numpy as np
from scipy.sparse import csr_matrix, triu
from scipy.sparse.csgraph import connected_components
import torch
from torch import nn
from torch.nn import functional as F
from dgl.nn.pytorch import RelGraphConv
from Bio import SeqIO


@lru_cache(maxsize=1)
def sequence_index(path):
    """Index offsets once instead of parsing the full FASTA for every bin export."""
    return SeqIO.index(str(path), "fasta")


def assess_bin_quality_from_markers(bin_contigs, marker_index, logger):
    key = tuple(bin_contigs)
    cache = getattr(marker_index, "quality_cache", None)
    if cache is None:
        return _assess_bin_uncached(bin_contigs, marker_index, logger)
    if key not in cache:
        if len(cache) >= 50000:
            cache.clear()
        cache[key] = _assess_bin_uncached(bin_contigs, marker_index, logger)
    return cache[key]


def assess_labels(labels, contigs, marker_index, sample, logger, split_mode=False):
    """Same bin/split names and membership order as the original FASTA staging."""
    results = {}
    clusters = sorted(set(labels) - {-1})
    if -1 in labels:
        clusters.append(-1)
    for cluster in clusters:
        names = [contigs[i] for i in np.where(labels == cluster)[0]]
        name = f"{sample}_bin_cluster_{cluster}" if cluster != -1 else f"{sample}_bin_noise"
        if split_mode and len(names) > 1:
            for contig in names:
                results[f"{name}_Split_{contig}"] = assess_bin_quality_from_markers([contig], marker_index, logger)
        results[name] = assess_bin_quality_from_markers(names, marker_index, logger)
    return results


def setup_logger(log_file, sample_name):
    logger = logging.getLogger(f'{sample_name}_train_log')
    logger.setLevel(logging.INFO)
    if logger.handlers:
        for h in logger.handlers[:]:
            logger.removeHandler(h)
    fh = logging.FileHandler(log_file, mode='w')
    fh.setLevel(logging.INFO)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

class GraphVAE(nn.Module):

    def __init__(self, abundance_dim, seq_dim, hidden_dim=256, latent_dim=128, dropout=0.2, num_rels=2, student_t_alpha=1.0):
        super().__init__()
        self.student_t_alpha = student_t_alpha
        self.cluster_centers = None
        proj_dim = hidden_dim // 2
        self.ab_proj = nn.Sequential(nn.Linear(abundance_dim, proj_dim), nn.BatchNorm1d(proj_dim), nn.ReLU(inplace=True))
        self.seq_proj = nn.Sequential(nn.Linear(seq_dim, proj_dim), nn.BatchNorm1d(proj_dim), nn.ReLU(inplace=True))
        self.gate = nn.Sequential(nn.Linear(proj_dim * 2, 2), nn.Softmax(dim=1))
        in_feat = proj_dim * 2
        self.rel1 = RelGraphConv(in_feat, hidden_dim, num_rels=num_rels, regularizer='basis', num_bases=None)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.rel2 = RelGraphConv(hidden_dim, hidden_dim, num_rels=num_rels, regularizer='basis', num_bases=None)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.mu_layer = nn.Linear(hidden_dim, latent_dim)
        self.logvar_layer = nn.Linear(hidden_dim, latent_dim)
        self.decoder_fc = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.ReLU(inplace=True), nn.Dropout(dropout))
        self.abundance_head = nn.Linear(hidden_dim, abundance_dim)
        self.seq_head = nn.Linear(hidden_dim, seq_dim)

    def encode(self, g, ab_feat, seq_feat):
        ab = self.ab_proj(ab_feat)
        seq = self.seq_proj(seq_feat)
        fusion_input = torch.cat([ab, seq], dim=1)
        weights = self.gate(fusion_input)
        h = torch.cat([ab * weights[:, 0:1], seq * weights[:, 1:2]], dim=1)
        etypes = g.edata['etype']
        edge_weight = g.edata['weight']
        x1 = self.rel1(g, h, etypes, edge_weight)
        x1 = F.relu(self.bn1(x1))
        x1 = self.dropout(x1)
        x2 = self.rel2(g, x1, etypes, edge_weight)
        x2 = F.relu(self.bn2(x2))
        x2 = self.dropout(x2)
        mu = self.mu_layer(x2)
        logvar = self.logvar_layer(x2)
        return (mu, logvar)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        x = self.decoder_fc(z)
        ab_logits = self.abundance_head(x)
        ab_logprob = F.log_softmax(ab_logits, dim=1)
        seq_recon = self.seq_head(x)
        return (ab_logprob, seq_recon)

    @torch.no_grad()
    def init_centers_from_labels(self, z_mu, labels, device):
        if isinstance(labels, torch.Tensor):
            labs = labels.detach().cpu().numpy()
        else:
            labs = np.asarray(labels)
        uniq = [u for u in np.unique(labs) if u >= 0]
        centers_list = []
        if len(uniq) == 0:
            centers_list.append(z_mu.mean(dim=0, keepdim=True))
        else:
            for k in uniq:
                idx = np.where(labs == k)[0]
                if len(idx) == 0:
                    centers_list.append(z_mu.mean(dim=0, keepdim=True))
                else:
                    idx_t = torch.as_tensor(idx, dtype=torch.long, device=z_mu.device)
                    centers_list.append(z_mu[idx_t].mean(dim=0, keepdim=True))
        centers = torch.cat(centers_list, dim=0).to(device)
        self.cluster_centers = centers

    def forward(self, g, ab_feat, seq_feat):
        mu, logvar = self.encode(g, ab_feat, seq_feat)
        z = self.reparameterize(mu, logvar)
        ab_logprob, seq_recon = self.decode(z)
        return (ab_logprob, seq_recon, mu, logvar)

def _assess_bin_uncached(bin_contigs, marker_index, logger):
    """根据预计算的标记基因索引评估bin的质量"""
    bac_markers = set()
    arc_markers = set()
    bac_total_hits = 0
    arc_total_hits = 0
    for contig in bin_contigs:
        if contig in marker_index:
            if 'bacteria' in marker_index[contig]:
                for marker in marker_index[contig]['bacteria']:
                    bac_markers.add(marker)
                    bac_total_hits += 1
            if 'archaea' in marker_index[contig]:
                for marker in marker_index[contig]['archaea']:
                    arc_markers.add(marker)
                    arc_total_hits += 1
    bac_unique = len(bac_markers)
    bac_completeness = bac_unique / 120 * 100 if bac_unique > 0 else 0
    bac_contamination = (bac_total_hits - bac_unique) / bac_total_hits * 100 if bac_total_hits > 0 else 0
    arc_unique = len(arc_markers)
    arc_completeness = arc_unique / 53 * 100 if arc_unique > 0 else 0
    arc_contamination = (arc_total_hits - arc_unique) / arc_total_hits * 100 if arc_total_hits > 0 else 0
    domain = 'unknown'
    completeness = 0
    contamination = 0
    if bac_unique > 0 and arc_unique == 0:
        domain = 'bacteria'
        completeness = bac_completeness
        contamination = bac_contamination
    elif arc_unique > 0 and bac_unique == 0:
        domain = 'archaea'
        completeness = arc_completeness
        contamination = arc_contamination
    elif bac_unique > 0 and arc_unique > 0:
        if bac_completeness >= arc_completeness:
            domain = 'bacteria'
            completeness = bac_completeness
            contamination = bac_contamination
            logger.debug(f'[BinAssessment] Both bacterial and archaeal markers found, selecting bacteria (higher completeness)')
        else:
            domain = 'archaea'
            completeness = arc_completeness
            contamination = arc_contamination
            logger.debug(f'[BinAssessment] Both bacterial and archaeal markers found, selecting archaea (higher completeness)')
    else:
        domain = 'unknown'
        completeness = 0
        contamination = 100
    logger.debug(f'[BinAssessment] Domain: {domain}')
    logger.debug(f'[BinAssessment] Bacterial markers: {bac_unique}/120 unique, {bac_total_hits} total')
    logger.debug(f'[BinAssessment] Archaeal markers: {arc_unique}/53 unique, {arc_total_hits} total')
    logger.debug(f'[BinAssessment] Final: completeness={completeness:.2f}%, contamination={contamination:.2f}%')
    return (completeness, contamination, domain)

def unique_bin_name(sample_name, cluster_id, contigs):
    concat = sample_name + '_' + str(cluster_id) + '_' + '_'.join(sorted(contigs))
    h = hashlib.md5(concat.encode()).hexdigest()[:8]
    return f'{sample_name}_bin_{h}'

def _to_numpy(x):
    try:
        import torch as _t
        if isinstance(x, _t.Tensor):
            return x.detach().cpu().numpy()
    except Exception:
        pass
    return np.asarray(x)

def recursive_hdbscan_split(logger, emb_norm, min_cluster_size=2, max_cluster_size=None, noise_max_depth=3, verbose=True):
    E = _to_numpy(emb_norm)
    N = E.shape[0]
    labels = np.full(N, -1, dtype=int)
    counter = [0]
    if max_cluster_size is None:
        if N <= 5000:
            max_cluster_size = 30
        elif N <= 10000:
            max_cluster_size = 40
        elif N <= 20000:
            max_cluster_size = 50
        elif N <= 30000:
            max_cluster_size = 60
        elif N <= 40000:
            max_cluster_size = 65
        elif N <= 50000:
            max_cluster_size = 70
        elif N <= 50000:
            max_cluster_size = 75
        else:
            max_cluster_size = 80

    def assign_cluster(indices):
        cid = counter[0]
        labels[indices] = cid
        counter[0] += 1

    def split(indices, depth=0, force_hdbscan=False):
        if len(indices) == 0:
            return
        if not force_hdbscan and (len(indices) <= max_cluster_size or len(indices) < min_cluster_size):
            assign_cluster(indices)
            return
        clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=None, metric='euclidean')
        sub_labels = clusterer.fit_predict(E[indices])
        uniq = set(sub_labels.tolist())
        if uniq == {-1}:
            if depth < noise_max_depth and len(indices) >= min_cluster_size:
                split(indices, depth=depth + 1, force_hdbscan=True)
                if np.all(labels[indices] == -1):
                    for i in indices:
                        assign_cluster([i])
                return
            else:
                for i in indices:
                    assign_cluster([i])
                return
        for l in sorted([x for x in uniq if x != -1]):
            child_idx = indices[sub_labels == l]
            split(child_idx, depth=0, force_hdbscan=False)
        if -1 in uniq:
            noise_idx = indices[sub_labels == -1]
            if depth < noise_max_depth and len(noise_idx) >= min_cluster_size:
                split(noise_idx, depth=depth + 1, force_hdbscan=True)
                if np.all(labels[noise_idx] == -1):
                    for i in noise_idx:
                        assign_cluster([i])
            else:
                for i in noise_idx:
                    assign_cluster([i])
    split(np.arange(N), depth=0, force_hdbscan=False)
    if verbose:
        total = len(set(labels[labels >= 0]))
        logger.info(f'[RecursiveHDBSCAN] total clusters: {total}')
    return labels

def detect_noise_points(labels, E, cluster_idx, centers, intra_cluster_cos_thr, noise_ratio_thr):
    """检测每个簇中的噪声点"""
    noise_indices = []
    for cid, idxs in cluster_idx.items():
        if len(idxs) < 2:
            continue
        center = centers[cid]
        center_norm = center / (np.linalg.norm(center) + 1e-12)
        points = E[idxs]
        points_norm = points / (np.linalg.norm(points, axis=1, keepdims=True) + 1e-12)
        similarities = points_norm @ center_norm
        low_sim_mask = similarities < intra_cluster_cos_thr
        low_sim_indices = np.array(idxs)[low_sim_mask]
        if len(low_sim_indices) / len(idxs) > noise_ratio_thr:
            n_noise = min(5, max(1, int(len(idxs) * 0.1)))
            worst_indices = np.array(idxs)[np.argsort(similarities)[:n_noise]]
            noise_indices.extend(worst_indices)
        else:
            noise_indices.extend(low_sim_indices)
    return noise_indices

def detect_noise_points_hifi(labels, E, cluster_idx, centers, intra_cluster_cos_thr=0.95, noise_ratio_thr=0.2, min_cluster_size=3):
    """改进的噪声点检测：专门用于长读长宏基因组数据"""
    noise_indices = []
    for cid, idxs in cluster_idx.items():
        if len(idxs) < min_cluster_size:
            continue
        center = centers[cid]
        center_norm = center / (np.linalg.norm(center) + 1e-12)
        points = E[idxs]
        points_norm = points / (np.linalg.norm(points, axis=1, keepdims=True) + 1e-12)
        similarities = points_norm @ center_norm
        mean_sim = np.mean(similarities)
        std_sim = np.std(similarities)
        if std_sim < 1e-06:
            continue
        z_scores = (similarities - mean_sim) / std_sim
        z_noise_mask = z_scores < -2.0
        abs_noise_mask = similarities < intra_cluster_cos_thr
        combined_mask = z_noise_mask | abs_noise_mask
        candidate_noise_indices = np.array(idxs)[combined_mask]
        noise_ratio = len(candidate_noise_indices) / len(idxs)
        if noise_ratio > noise_ratio_thr:
            worst_indices = np.array(idxs)[np.argsort(similarities)[:max(1, int(len(idxs) * 0.1))]]
            noise_indices.extend(worst_indices)
        else:
            noise_indices.extend(candidate_noise_indices)
    return noise_indices

def merge_small_clusters(logger, labels, emb_norm, size_thresh=100, merge_cos_thr=0.9, max_iterations=5, intra_cluster_cos_thr=0.6, noise_ratio_thr=0.2, data_type='hifi', verbose=True):
    """改进版本：解决中心向量更新、孤立小簇合并和循环合并问题"""
    import numpy as np
    from collections import defaultdict
    import heapq
    E = _to_numpy(emb_norm)
    labels = labels.copy()

    def update_cluster_info(labels, E):
        """更新簇信息：索引、中心、大小"""
        uniq = [u for u in np.unique(labels) if u >= 0]
        cluster_idx = {cid: list(np.where(labels == cid)[0]) for cid in uniq}
        centers = {}
        sizes = {}
        for cid, idxs in cluster_idx.items():
            if len(idxs) > 0:
                centers[cid] = E[idxs].mean(axis=0)
                sizes[cid] = len(idxs)
        return (cluster_idx, centers, sizes)
    cluster_idx, centers, sizes = update_cluster_info(labels, E)
    iteration = 0
    while iteration < max_iterations:
        iteration += 1
        small_ids = [cid for cid, s in sizes.items() if s > 0 and s < size_thresh]
        non_small_ids = [cid for cid, s in sizes.items() if s >= size_thresh]
        if len(small_ids) <= 1:
            if verbose:
                logger.info(f'[Merge] No small clusters to merge after {iteration - 1} iterations')
            break
        if verbose:
            logger.info(f'[Merge] Iteration {iteration}: {len(small_ids)} small clusters, {len(non_small_ids)} large clusters')
        if len(small_ids) > 1:
            small_centers = np.stack([centers[cid] for cid in small_ids])
            norms = np.linalg.norm(small_centers, axis=1, keepdims=True) + 1e-12
            small_centers_normed = small_centers / norms
            cos_mat = small_centers_normed @ small_centers_normed.T
            M = len(small_ids)
            adj_bool = cos_mat >= merge_cos_thr
            # Same upper-triangle connectivity as the original union-find loop.
            _, component_labels = connected_components(triu(csr_matrix(adj_bool), k=1), directed=False)
            comps_map = defaultdict(list)
            for i, cid in enumerate(small_ids):
                comps_map[int(component_labels[i])].append(cid)
            components = [comp for comp in comps_map.values() if len(comp) > 1]
            for comp in components:
                target = max(comp, key=lambda cid: sizes[cid])
                if verbose:
                    logger.info(f'[DirectMerge] component {comp} -> {target}')
                for c in comp:
                    if c != target and c in cluster_idx and cluster_idx[c]:
                        labels[np.array(cluster_idx[c])] = target
            cluster_idx, centers, sizes = update_cluster_info(labels, E)
        remaining_small = [cid for cid, s in sizes.items() if s > 0 and s < size_thresh]
        if verbose:
            logger.info(f'[Merge] After iteration {iteration}: {len(remaining_small)} small clusters remaining')
        if not remaining_small:
            break
    if verbose:
        logger.info('[Merge] Performing final noise cleanup')
    if data_type == 'hifi':
        noise_indices = detect_noise_points_hifi(labels, E, cluster_idx, centers, intra_cluster_cos_thr, noise_ratio_thr)
    else:
        noise_indices = detect_noise_points(labels, E, cluster_idx, centers, intra_cluster_cos_thr, noise_ratio_thr)
    if noise_indices:
        current_labels = labels[labels >= 0]
        if len(current_labels) > 0:
            max_label = np.max(current_labels)
        else:
            max_label = -1
        for i, noise_idx in enumerate(noise_indices):
            labels[noise_idx] = max_label + 1 + i
        if verbose:
            logger.info(f'[NoiseReassignment] Reassigned {len(noise_indices)} noise points as individual clusters')
    if verbose:
        final_clusters = len(set(labels[labels >= 0]))
        final_noise = np.sum(labels == -1)
        cluster_sizes = [len(np.where(labels == cid)[0]) for cid in set(labels) if cid >= 0]
        single_contig_clusters = len([size for size in cluster_sizes if size == 1])
        logger.info(f'[Merge] Final: {final_clusters} clusters total, {single_contig_clusters} single-contig clusters after {iteration} iterations')
    return labels

def multi_scale_full_binning_pipeline(logger, emb_norm, min_cluster_sizes=[2, 4, 6, 8, 10], verbose=True, data_type='hifi'):
    """多尺度聚类管道，使用不同的min_cluster_size参数"""
    if data_type == 'hifi':
        size_thresh = 100
        merge_cos_thr = 0.9
        max_iterations = 5
        intra_cluster_cos_thr = 0.9
        noise_ratio_thr = 0.2
    else:
        size_thresh = 100
        merge_cos_thr = 0.9
        max_iterations = 5
        intra_cluster_cos_thr = 0.6
        noise_ratio_thr = 0.2
    emb_norm = _to_numpy(emb_norm)
    all_labels_results = []
    for min_size in min_cluster_sizes:
        logger.info(f'[MultiScale] Running clustering with min_cluster_size={min_size}')
        labels = recursive_hdbscan_split(logger, emb_norm, min_cluster_size=min_size, noise_max_depth=3, verbose=False)
        labels = merge_small_clusters(logger, labels, emb_norm, size_thresh=size_thresh, merge_cos_thr=merge_cos_thr, max_iterations=max_iterations, intra_cluster_cos_thr=intra_cluster_cos_thr, noise_ratio_thr=noise_ratio_thr, data_type=data_type, verbose=False)
        result = {'min_cluster_size': min_size, 'labels': labels, 'num_clusters': len(set(labels[labels >= 0]))}
        all_labels_results.append(result)
        logger.info(f"[MultiScale] min_size={min_size}: found {result['num_clusters']} clusters")
    return all_labels_results

def integrate_multiscale_clusters(logger, all_clustering_results, contigs_list, marker_index, sample_name, hq_comp_thresh=90.0, contamination_levels=[0.05, 0.1, 0.15]):
    """整合多尺度聚类结果，使用贪心算法选择最佳bin"""
    contig_positions = {name: i for i, name in enumerate(contigs_list)}
    all_bins_info = []
    remaining_contigs = set(contigs_list)
    for i, result in enumerate(all_clustering_results):
        labels = result['labels']
        min_size = result['min_cluster_size']
        unique_clusters = np.unique(labels)
        unique_clusters = unique_clusters[unique_clusters != -1]
        for cluster_id in unique_clusters:
            indices = np.where(labels == cluster_id)[0]
            cluster_contigs = [contigs_list[idx] for idx in indices]
            if len(cluster_contigs) == 0:
                continue
            completeness, contamination, domain = assess_bin_quality_from_markers(cluster_contigs, marker_index, logger)
            recall = completeness / 100.0
            precision = 1 - contamination / 100.0 if contamination < 100 else 0
            if precision + recall == 0:
                f1_score = 0
            else:
                f1_score = 2 * precision * recall / (precision + recall)
            bin_info = {'cluster_id': f'{min_size}_{cluster_id}', 'labels_index': (min_size, cluster_id), 'contigs': set(cluster_contigs), 'contigs_list': cluster_contigs, 'completeness': completeness, 'contamination': contamination, 'domain': domain, 'f1_score': f1_score, 'size': len(cluster_contigs), 'source_scale': min_size, 'quality_level': determine_quality_level(completeness, contamination)}
            all_bins_info.append(bin_info)
    logger.info(f'[MultiScale] Collected {len(all_bins_info)} candidate bins from all scales')
    selected_hq_bins = []
    hq_contigs_set = set()
    # Stable ranking is independent of the contamination threshold. Reuse it.
    ranked_bins = sorted(all_bins_info, key=lambda x: x['f1_score'], reverse=True)
    for cont_thresh in contamination_levels:
        cont_thresh_percent = cont_thresh * 100
        for best_bin in ranked_bins:
            if (best_bin['contamination'] <= cont_thresh_percent
                    and best_bin['completeness'] >= hq_comp_thresh
                    and not (best_bin['contigs'] & hq_contigs_set)):
                selected_hq_bins.append(best_bin)
                hq_contigs_set.update(best_bin['contigs'])
                logger.info(f"[MultiScale-HQ] Selected HQ bin: scale={best_bin['source_scale']}, size={best_bin['size']}, comp={best_bin['completeness']:.1f}%, cont={best_bin['contamination']:.1f}%, f1={best_bin['f1_score']:.3f}")
    logger.info(f'[MultiScale] Selected {len(selected_hq_bins)} HQ bins, covering {len(hq_contigs_set)} contigs')
    min_scale_result = None
    for result in all_clustering_results:
        if min_scale_result is None or result['min_cluster_size'] < min_scale_result['min_cluster_size']:
            min_scale_result = result
    if min_scale_result is None:
        logger.error('[MultiScale] No clustering results found!')
        return (None, None, None)
    final_labels = np.full(len(contigs_list), -1, dtype=int)
    for bin_idx, bin_info in enumerate(selected_hq_bins):
        for contig in bin_info['contigs']:
            if contig in contig_positions:
                idx = contig_positions[contig]
                final_labels[idx] = bin_idx
    min_scale_labels = min_scale_result['labels']
    hq_offset = len(selected_hq_bins)
    for idx, contig in enumerate(contigs_list):
        if contig not in hq_contigs_set:
            label = min_scale_labels[idx]
            if label != -1:
                final_labels[idx] = label + hq_offset
    unique_labels = np.unique(final_labels)
    unique_labels = unique_labels[unique_labels != -1]
    label_mapping = {}
    for new_label, old_label in enumerate(unique_labels):
        label_mapping[old_label] = new_label
    for idx in range(len(final_labels)):
        if final_labels[idx] != -1:
            final_labels[idx] = label_mapping[final_labels[idx]]
    final_hq_count = len(selected_hq_bins)
    final_mq_lq_count = len(set(final_labels[final_labels >= 0])) - final_hq_count
    logger.info(f'[MultiScale] Final result: {final_hq_count} HQ bins, {final_mq_lq_count} MQ/LQ bins, {np.sum(final_labels == -1)} noise contigs')
    scg_results = {}
    for bin_idx, bin_info in enumerate(selected_hq_bins):
        if bin_idx < len(selected_hq_bins):
            bin_name = f'{sample_name}_bin_cluster_{bin_idx}'
            scg_results[bin_name] = (bin_info['completeness'], bin_info['contamination'], bin_info['domain'])
    remaining_clusters = np.unique(final_labels)
    remaining_clusters = remaining_clusters[remaining_clusters >= len(selected_hq_bins)]
    for cluster_id in remaining_clusters:
        indices = np.where(final_labels == cluster_id)[0]
        if len(indices) == 0:
            continue
        cluster_contigs = [contigs_list[idx] for idx in indices]
        completeness, contamination, domain = assess_bin_quality_from_markers(cluster_contigs, marker_index, logger)
        bin_name = f'{sample_name}_bin_cluster_{cluster_id}'
        scg_results[bin_name] = (completeness, contamination, domain)
        quality_level = determine_quality_level(completeness, contamination)
        logger.info(f'[MultiScale-MQ/LQ] Cluster {cluster_id}: comp={completeness:.1f}%, cont={contamination:.1f}%, domain={domain}, quality={quality_level}')
    return (final_labels, scg_results, selected_hq_bins)

def determine_quality_level(completeness, contamination):
    """根据完整度和污染度确定bin的质量等级"""
    if completeness >= 90 and contamination <= 5:
        return 'HQ'
    elif completeness >= 50 and contamination <= 10:
        return 'MQ'
    elif completeness >= 30:
        return 'LQ'
    else:
        return 'VLQ'

def vae_loss(ab_true, ab_logprob, seq_true, seq_recon, mu, logvar, beta=1.0):
    kl_fn = torch.nn.KLDivLoss(reduction='batchmean')
    E_ab = kl_fn(ab_logprob, ab_true)
    E_seq = F.mse_loss(seq_recon, seq_true, reduction='mean')
    KLD = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    total = E_ab + 0.2 * E_seq + beta * KLD
    return (total, E_ab, E_seq, KLD)

def identify_hq_clusters(logger, labels, scg_results, sample_name, contigs_list, all_contigs_fasta_path, final_hq_dir, split_mode=False, comp_thresh=90.0, cont_thresh=5.0):
    """识别高质量簇"""
    hq_clusters = []
    hq_contigs = []
    unique_clusters = np.unique(labels)
    for cluster_id in unique_clusters:
        if cluster_id == -1:
            continue
        bin_name = f'{sample_name}_bin_cluster_{cluster_id}'
        result = scg_results.get(bin_name, (0.0, 100.0, 'unknown'))
        if len(result) == 3:
            comp, cont, domain = result
        else:
            comp, cont = result
            domain = 'unknown'
        if comp >= comp_thresh and cont <= cont_thresh:
            hq_clusters.append(cluster_id)
            logger.info(f'[HQ_Cluster] Cluster {cluster_id}: domain={domain}, completeness={comp:.2f}%, contamination={cont:.2f}%')
    if split_mode:
        logger.info(f'[HQ_BIN] Split mode enabled, checking single contig bins')
        hq_bin_contigs = set()
        for cluster_id in hq_clusters:
            indices = np.where(labels == cluster_id)[0]
            for idx in indices:
                hq_bin_contigs.add(contigs_list[idx])
        for bin_name, (comp, cont, domain) in scg_results.items():
            if '_Split_' in bin_name and comp >= comp_thresh and (cont <= cont_thresh):
                parts = bin_name.split('_Split_')
                if len(parts) == 2:
                    contig_name = parts[1]
                    if contig_name in hq_bin_contigs:
                        logger.info(f'[HQ_SKIP] Skipping contig {contig_name}, already in HQ bin')
                        continue
                    cluster_id = parts[0]
                    hq_contigs.append({'contig': contig_name, 'original_cluster': cluster_id, 'comp': comp, 'cont': cont, 'domain': domain})
    logger.info(f'[HQ_RESULT] Total HQ bins: {len(hq_clusters)}, Total HQ single contigs: {len(hq_contigs)}')
    return (hq_clusters, hq_contigs)

def remove_and_save_hq_contigs(current_indices, labels, hq_clusters, hq_contigs, current_contigs, all_contigs_fasta_path, final_hq_dir, sample_name, logger):
    """移除高质量bin并保存，同时处理单个contig的情况"""
    saved_bins = []
    remove_indices = set()
    contig_seq_dict = sequence_index(all_contigs_fasta_path)
    for cluster_id in hq_clusters:
        indices = np.where(labels == cluster_id)[0]
        global_indices = [current_indices[i] for i in indices]
        cluster_contigs = [current_contigs[i] for i in indices]
        fname = unique_bin_name(sample_name, cluster_id, cluster_contigs)
        out_fasta = final_hq_dir / f'{fname}.fasta'
        with open(out_fasta, 'w') as out_handle:
            for contig_name in cluster_contigs:
                if contig_name in contig_seq_dict:
                    SeqIO.write(contig_seq_dict[contig_name], out_handle, 'fasta')
        logger.info(f'[HQ_SAVE] Saved HQ cluster {cluster_id} ({len(cluster_contigs)} contigs) -> {out_fasta}')
        saved_bins.append(str(out_fasta))
        remove_indices.update(global_indices)
    for hq_contig_info in hq_contigs:
        contig_name = hq_contig_info['contig']
        original_cluster = hq_contig_info['original_cluster']
        try:
            idx = current_contigs.index(contig_name)
            global_idx = current_indices[idx]
            fname = f'{sample_name}_single_contig_{contig_name}_from_cluster_{original_cluster}'
            out_fasta = final_hq_dir / f'{fname}.fasta'
            with open(out_fasta, 'w') as out_handle:
                if contig_name in contig_seq_dict:
                    SeqIO.write(contig_seq_dict[contig_name], out_handle, 'fasta')
            logger.info(f'[HQ_SINGLE_SAVE] Saved single HQ contig {contig_name} (from cluster {original_cluster}) -> {out_fasta}')
            saved_bins.append(str(out_fasta))
            remove_indices.add(global_idx)
        except ValueError:
            logger.warning(f'[HQ_SINGLE_SAVE] Contig {contig_name} not found in current contigs')
    return (remove_indices, saved_bins)

def map_bin_quality_to_contigs_with_split(labels, contigs_list, scg_results, sample_name, hq_contigs_info, comp_thresh=90.0, cont_thresh=5.0):
    """修改后的质量映射函数，支持拆分后的单个contig"""
    N = len(labels)
    out_bin = np.zeros(N, dtype=int)
    out_comp = np.zeros(N, dtype=float)
    out_cont = np.zeros(N, dtype=float)
    hq_contig_dict = {info['contig']: info for info in hq_contigs_info}
    uniq = [u for u in np.unique(labels) if u >= 0]
    bin_info = {}
    for c in uniq:
        bin_name = f'{sample_name}_bin_cluster_{c}'
        comp, cont, domain = scg_results.get(bin_name, (None, None, None))
        if comp is None:
            for k, v in scg_results.items():
                if str(c) in k or bin_name in k:
                    comp, cont = v[:2]
                    break
        if comp is None:
            comp, cont, domain = (0.0, 100.0, 'unknown')
        bin_info[c] = {'comp': comp, 'cont': cont, 'is_hq_full': comp >= comp_thresh and cont <= cont_thresh}
    for i, lbl in enumerate(labels):
        contig_name = contigs_list[i]
        if contig_name in hq_contig_dict:
            info = hq_contig_dict[contig_name]
            out_bin[i] = 1
            out_comp[i] = info['comp']
            out_cont[i] = info['cont']
        else:
            info = bin_info.get(lbl, {'comp': 0.0, 'cont': 100.0, 'is_hq_full': False})
            out_bin[i] = 1 if info['is_hq_full'] else 0
            out_comp[i] = info['comp']
            out_cont[i] = info['cont']
    return (out_bin, out_comp, out_cont)

def remap_checkm_results_after_removal(old_labels, old_scg_results, old_embeddings, current_indices, original_indices, sample_name):
    """在移除节点后，重新映射CheckM结果，使其与新的图结构匹配"""
    original_positions = {index: i for i, index in enumerate(original_indices)}
    current_index_set = set(current_indices)
    old_to_new = {}
    for new_idx, global_idx in enumerate(current_indices):
        if global_idx in original_positions:
            old_idx = original_positions[global_idx]
            old_to_new[old_idx] = new_idx
    new_labels = np.full(len(current_indices), -1, dtype=int)
    for new_idx, global_idx in enumerate(current_indices):
        if global_idx in original_positions:
            old_idx = original_positions[global_idx]
            if old_idx < len(old_labels):
                new_labels[new_idx] = old_labels[old_idx]
    new_embeddings = []
    for new_idx, global_idx in enumerate(current_indices):
        if global_idx in original_positions:
            old_idx = original_positions[global_idx]
            if old_idx < len(old_embeddings):
                new_embeddings.append(old_embeddings[old_idx])
            else:
                new_embeddings.append(np.zeros(old_embeddings.shape[1]))
        else:
            new_embeddings.append(np.zeros(old_embeddings.shape[1]))
    new_embeddings = np.array(new_embeddings)
    new_scg_results = {}
    unique_old_labels = np.unique(old_labels)
    unique_old_labels = unique_old_labels[unique_old_labels != -1]
    for cluster_id in unique_old_labels:
        old_cluster_indices = np.where(old_labels == cluster_id)[0]
        remaining_in_cluster = []
        for old_idx in old_cluster_indices:
            if old_idx < len(original_indices):
                global_idx = original_indices[old_idx]
                if global_idx in current_index_set:
                    remaining_in_cluster.append(old_idx)
        if len(remaining_in_cluster) > 0:
            old_bin_name = f'{sample_name}_bin_cluster_{cluster_id}'
            if old_bin_name in old_scg_results:
                comp, cont, domain = old_scg_results[old_bin_name]
                new_scg_results[old_bin_name] = (comp, cont, domain)
            else:
                print(f'[BinAssessment] No CheckM results found for {old_bin_name}')
                new_scg_results[old_bin_name] = (0.0, 100.0, 'unknown')
    return (new_labels, new_scg_results, new_embeddings)

def save_integrated_bins(selected_bins_info, current_contigs, current_indices, all_contigs_fasta_path, final_hq_dir, sample_name, logger):
    """保存整合后的bin"""
    saved_bins = []
    remove_indices = set()
    contig_positions = {name: i for i, name in enumerate(current_contigs)}
    contig_seq_dict = sequence_index(all_contigs_fasta_path)
    for bin_idx, bin_info in enumerate(selected_bins_info):
        cluster_contigs = bin_info['contigs_list']
        global_indices = []
        for contig in cluster_contigs:
            if contig in contig_positions:
                local_idx = contig_positions[contig]
                global_idx = current_indices[local_idx]
                global_indices.append(global_idx)
        fname = unique_bin_name(sample_name, bin_idx, cluster_contigs)
        out_fasta = final_hq_dir / f'{fname}.fasta'
        with open(out_fasta, 'w') as out_handle:
            for contig_name in cluster_contigs:
                if contig_name in contig_seq_dict:
                    SeqIO.write(contig_seq_dict[contig_name], out_handle, 'fasta')
        logger.info(f"[MultiScaleSave] Saved bin {bin_idx} (size={len(cluster_contigs)}, comp={bin_info['completeness']:.1f}%, cont={bin_info['contamination']:.1f}%)")
        saved_bins.append(str(out_fasta))
        remove_indices.update(global_indices)
    return (remove_indices, saved_bins)

def remove_hq_contigs_only(hq_contigs_info, current_indices, current_contigs, all_contigs_fasta_path, final_hq_dir, sample_name, logger):
    """专门移除单个高质量contig"""
    saved_bins = []
    remove_indices = set()
    contig_seq_dict = sequence_index(all_contigs_fasta_path)
    for hq_contig_info in hq_contigs_info:
        contig_name = hq_contig_info['contig']
        original_cluster = hq_contig_info['original_cluster']
        try:
            idx = current_contigs.index(contig_name)
            global_idx = current_indices[idx]
            fname = f'{sample_name}_single_contig_{contig_name}_from_cluster_{original_cluster}'
            out_fasta = final_hq_dir / f'{fname}.fasta'
            with open(out_fasta, 'w') as out_handle:
                if contig_name in contig_seq_dict:
                    SeqIO.write(contig_seq_dict[contig_name], out_handle, 'fasta')
            logger.info(f'[HQ_SINGLE_REMOVE] Removed single HQ contig {contig_name} (from cluster {original_cluster}) -> {out_fasta}')
            saved_bins.append(str(out_fasta))
            remove_indices.add(global_idx)
        except ValueError:
            logger.warning(f'[HQ_SINGLE_REMOVE] Contig {contig_name} not found in current contigs')
    logger.info(f'[HQ_SINGLE_REMOVE] Removed {len(remove_indices)} single HQ contigs')
    return (remove_indices, saved_bins)

def finalize_sample_bins(output_dir, sample_name, reference, contigs, selected_bins,
                         remaining_contigs, remaining_labels, logger):
    """Export one disjoint partition: selected bins first, then remaining clusters."""
    output_dir = Path(output_dir)
    expected = set(contigs)
    if len(expected) != len(contigs) or len(remaining_contigs) != len(remaining_labels):
        raise ValueError("Contig IDs or final clustering labels are inconsistent")
    staging = output_dir / '.samples_bins_final'
    staging.mkdir()
    index = sequence_index(str(reference))
    assigned, conflicts, paths = {}, [], []

    def write_bin(name, records):
        kept = []
        for record in records:
            if record.id not in expected:
                raise ValueError(f"Unexpected contig in final bins: {record.id}")
            if record.id in assigned:
                conflicts.append((record.id, assigned[record.id], name))
                continue
            assigned[record.id] = name
            kept.append(record)
        if kept:
            path = staging / f'{name}.fasta'
            if path.exists():
                raise ValueError(f"Final bin name collision: {name}")
            SeqIO.write(kept, path, 'fasta')
            paths.append(path.name)

    # Keep the original extraction order; later bins cannot reuse an assigned contig.
    for path in dict.fromkeys(map(str, selected_bins)):
        path = Path(path)
        with path.open() as handle:
            write_bin(path.stem, SeqIO.parse(handle, 'fasta'))
    groups = defaultdict(list)
    for name, label in zip(remaining_contigs, remaining_labels):
        label = int(label)
        # A noise label does not define a shared genome: retain each as a singleton.
        key = ('noise', name) if label < 0 else ('cluster', label)
        groups[key].append(name)
    for number, names in enumerate(groups.values(), 1):
        write_bin(f'{sample_name}_remaining_{number:06d}', (index[name] for name in names))
    missing = expected - assigned.keys()
    if missing:
        raise ValueError(f"Final bins are missing {len(missing)} contigs: {sorted(missing)[:3]}")
    with (output_dir / 'assignment_conflicts.tsv').open('w') as handle:
        writer = csv.writer(handle, delimiter='\t')
        writer.writerow(['contig', 'retained_bin', 'skipped_bin'])
        writer.writerows(conflicts)
    bins_dir = output_dir / 'samples_bins'
    if bins_dir.exists():
        shutil.rmtree(bins_dir)
    staging.rename(bins_dir)
    hq_dir = output_dir / 'hq_bins'
    if hq_dir.exists():
        shutil.rmtree(hq_dir)
    logger.info(f'[FinalBins] Saved {len(paths)} bins, {len(assigned)} unique contigs; '
                f'resolved {len(conflicts)} repeated assignments')
    return [str(bins_dir / name) for name in paths]


def train_with_quality_guided_graph_fast(g, abundance_feat, seq_feat, contigs_list, all_contigs_fasta_path, output_dir, sample_name, device, marker_index, pretrain_epochs=9999999, dec_finetune_epochs=500, center_update_every=50, max_iter_rounds=5, lr=0.001, hq_comp_thresh=90.0, hq_cont_thresh=5, data_type='nanopore'):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = output_dir / f'log'
    log_dir.mkdir(parents=True, exist_ok=True)
    final_hq_dir = output_dir / 'hq_bins'
    final_hq_dir.mkdir(parents=True, exist_ok=True)
    tmp_bin_dir = output_dir / f'samples_bins'
    tmp_bin_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(log_dir / f'{sample_name}_train.log', sample_name)
    logger.info(f'[MAIN] Starting sample {sample_name} with fast SCG quality-guided graph')
    g_original = g.to(device)
    ab_original = abundance_feat.to(device).float()
    seq_original = seq_feat.to(device).float()
    seq_original = F.normalize(seq_original, p=2, dim=1)
    ab_original = ab_original + 1e-09
    ab_original = ab_original / ab_original.sum(dim=1, keepdim=True)
    current_indices = list(range(len(contigs_list)))
    all_hq_bins_saved = []
    round_no = 0
    no_hq_count = 0
    current_g = dgl.node_subgraph(g_original, current_indices)
    current_ab = ab_original[current_indices].clone()
    current_seq = seq_original[current_indices].clone()
    current_contigs = [contigs_list[i] for i in current_indices]
    model = GraphVAE(abundance_dim=ab_original.shape[1], seq_dim=seq_original.shape[1], hidden_dim=256, latent_dim=128, dropout=0.4, num_rels=2, student_t_alpha=1.0).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    patience = 50
    min_delta = 0.0001
    best_loss = float('inf')
    wait = 0
    logger.info(f'[Round {round_no}] Training model')
    for epoch in range(pretrain_epochs):
        model.train()
        opt.zero_grad()
        ab_recon, seq_recon, mu, logvar = model(current_g, current_ab, current_seq)
        loss_vae, E_ab, E_seq, KLD = vae_loss(current_ab, ab_recon, current_seq, seq_recon, mu, logvar)
        loss_vae.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        current_loss = loss_vae.item()
        if current_loss < best_loss - min_delta:
            best_loss = current_loss
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                logger.info(f'[Pretrain] Early stopping at epoch {epoch + 1}, loss no improvement for {patience} epochs.')
                break
        if (epoch + 1) % 100 == 0:
            logger.info(f'[Pretrain] {epoch + 1}/{pretrain_epochs} VAE={loss_vae.item():.4f}')
    e = -1
    while round_no < max_iter_rounds:
        round_no += 1
        logger.info(f'\n=== ROUND {round_no} (剩余节点: {len(current_indices)}) ===')
        round_tmp_bin_dir = tmp_bin_dir / f'{sample_name}_round_{round_no}_tmp_bins'
        if round_no == 1:
            round_tmp_bin_split_dir = tmp_bin_dir / f'{sample_name}_round_1_tmp_bin_split'
            round_tmp_bin_split_dir.mkdir(parents=True, exist_ok=True)
        if round_no == 2:
            if round_tmp_bin_split_dir.exists():
                shutil.rmtree(round_tmp_bin_split_dir)
        round_start_indices = current_indices.copy()
        if no_hq_count >= 1 and round_no >= 3:
            logger.info('[Stop] No HQ bins found in last 1 rounds. Stopping.')
            break
        else:
            last_tmp_bin_dir = tmp_bin_dir / f'{sample_name}_round_{round_no - 1}_tmp_bins'
            if last_tmp_bin_dir.exists():
                shutil.rmtree(last_tmp_bin_dir)
        model.eval()
        with torch.no_grad():
            mu_enc, _ = model.encode(current_g, current_ab, current_seq)
        mu_np = F.normalize(mu_enc, p=2, dim=1).cpu().numpy()
        current_embeddings = mu_np.copy()
        contamination_levels = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]
        if round_no == 1:
            logger.info('[LABEL] Using full_binning_pipeline for initialization (first round)')
            all_clustering_results = multi_scale_full_binning_pipeline(logger, mu_np, min_cluster_sizes=[2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 25, 30], verbose=True, data_type=data_type)
            labels, scg_results, selected_bins_info = integrate_multiscale_clusters(logger, all_clustering_results, current_contigs, marker_index, sample_name, hq_comp_thresh=hq_comp_thresh, contamination_levels=contamination_levels)
            model.init_centers_from_labels(mu_enc.detach(), labels, current_g.device)
        else:
            contamination_levels.append(0.4 + 0.025 * (round_no - 1))
            all_clustering_results = multi_scale_full_binning_pipeline(logger, mu_np, min_cluster_sizes=[2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 25, 30], verbose=True, data_type=data_type)
            labels, scg_results, selected_bins_info = integrate_multiscale_clusters(logger, all_clustering_results, current_contigs, marker_index, sample_name, hq_comp_thresh=hq_comp_thresh, contamination_levels=contamination_levels)
            model.init_centers_from_labels(mu_enc.detach(), labels, current_g.device)
        round_tmp_bin_dir.mkdir(parents=True, exist_ok=True)
        split_mode = round_no == 1 and data_type.lower() == 'hifi'
        scg_results = assess_labels(labels, current_contigs, marker_index, sample_name, logger, split_mode)
        hq_clusters, hq_contigs = identify_hq_clusters(logger, labels, scg_results, sample_name, current_contigs, all_contigs_fasta_path, final_hq_dir, split_mode=split_mode, comp_thresh=hq_comp_thresh, cont_thresh=hq_cont_thresh)
        if round_no == 1:
            len_selected_bins_info = len(selected_bins_info)
        else:
            len_selected_bins_info = 0
        logger.info(f'[Round {round_no}] Selected bins: {len_selected_bins_info}')
        bin_labels_np, comp_vals_np, cont_vals_np = map_bin_quality_to_contigs_with_split(labels, current_contigs, scg_results, sample_name, hq_contigs, comp_thresh=hq_comp_thresh, cont_thresh=hq_cont_thresh)
        n_hq = int((bin_labels_np == 1).sum())
        logger.info(f'[Round {round_no}] HQ contigs flagged: {n_hq}/{len(bin_labels_np)}')
        if model.cluster_centers is None:
            model.init_centers_from_labels(mu_enc.detach(), labels, current_g.device)
        if n_hq > 0 or len_selected_bins_info > 0:
            if round_no == 1 or n_hq == 0:
                remove_indices1, saved_hq_bins1 = save_integrated_bins(selected_bins_info, current_contigs, current_indices, all_contigs_fasta_path, final_hq_dir, sample_name, logger)
                remove_indices2 = set()
                saved_hq_bins2 = []
                if hq_contigs:
                    remove_indices2, saved_hq_bins2 = remove_hq_contigs_only(hq_contigs, current_indices, current_contigs, all_contigs_fasta_path, final_hq_dir, sample_name, logger)
                remove_indices = remove_indices1.union(remove_indices2)
                saved_hq_bins = saved_hq_bins1 + saved_hq_bins2
            else:
                remove_indices, saved_hq_bins = remove_and_save_hq_contigs(current_indices, labels, hq_clusters, hq_contigs, current_contigs, all_contigs_fasta_path, final_hq_dir, sample_name, logger)
            no_hq_count = 0
            all_hq_bins_saved.extend(saved_hq_bins)
            current_indices = [i for i in current_indices if i not in remove_indices]
            logger.info(f'[Round {round_no}] Removed {len(remove_indices)} contigs, {len(current_indices)} remaining')
            current_indices = [i for i in current_indices if i not in remove_indices]
            logger.info(f'[Round {round_no}] Removed {len(remove_indices)} contigs, {len(current_indices)} remaining')
            logger.info('[GraphUpdate] Updating graph with quality information')
            current_g = dgl.node_subgraph(g_original, current_indices)
            current_ab = ab_original[current_indices].clone()
            current_seq = seq_original[current_indices].clone()
            current_contigs = [contigs_list[i] for i in current_indices]
            labels, scg_results, current_embeddings = remap_checkm_results_after_removal(labels, scg_results, current_embeddings, current_indices, round_start_indices, sample_name)
            logger.info(f'[LabelUpdate] Updated labels: {len(np.unique(labels))} clusters remaining')
        else:
            no_hq_count += 1
            logger.info(f'[Round {round_no}] No HQ clusters to remove this round.')
            if round_no >= 2 and no_hq_count >= 1:
                break
        if len(current_indices) < 2:
            logger.info('[Stop] Fewer than two nodes remain; no further BatchNorm training')
            break
        if round_no >= 1 and len(contigs_list) > 0:
            logger.info(f'[ContaminationSplit] Starting high contamination cluster splitting before VAE adapt...')
            model.eval()
            with torch.no_grad():
                mu_after_hq_removal, _ = model.encode(current_g, current_ab, current_seq)
            mu_after_hq_removal_np = F.normalize(mu_after_hq_removal, p=2, dim=1).cpu().numpy()
            high_contam_clusters = []
            current_clusters = np.unique(labels)
            current_clusters = [c for c in current_clusters if c >= 0]
            for cluster_id in current_clusters:
                bin_name = f'{sample_name}_bin_cluster_{cluster_id}'
                comp, cont, _ = scg_results.get(bin_name, (0.0, 100.0, 'unknown'))
                if cont > hq_cont_thresh:
                    high_contam_clusters.append(cluster_id)
                    logger.info(f'[ContaminationSplit] Cluster {cluster_id} marked for splitting: cont={cont:.2f}%, comp={comp:.2f}%')
            if high_contam_clusters:
                max_existing_label = np.max(labels[labels >= 0]) if np.any(labels >= 0) else -1
                new_labels = labels.copy()
                for cluster_id in high_contam_clusters:
                    indices = np.where(labels == cluster_id)[0]
                    for i, idx in enumerate(indices):
                        new_labels[idx] = max_existing_label + 1 + i
                    max_existing_label += len(indices)
                    logger.info(f'[ContaminationSplit] Split cluster {cluster_id}: {len(indices)} contigs assigned new individual labels')
                reassigned_labels = merge_small_clusters(logger, new_labels, mu_after_hq_removal_np)
                original_clusters = len(np.unique(labels[labels >= 0]))
                new_clusters = len(np.unique(reassigned_labels[reassigned_labels >= 0]))
                reassigned_count = np.sum(labels != reassigned_labels)
                logger.info(f'[ContaminationSplit] Reassignment completed: original {original_clusters} clusters -> {new_clusters} clusters, {reassigned_count} contigs reassigned')
                model.init_centers_from_labels(mu_after_hq_removal.detach(), reassigned_labels, current_g.device)
            else:
                logger.info('[ContaminationSplit] No high contamination clusters found to split')
        patience = 25
        min_delta = 0.0001
        min_epochs = 50
        best_loss = float('inf')
        wait = 0
        for e in range(dec_finetune_epochs):
            model.train()
            opt.zero_grad()
            ab_logprob, seq_recon, mu_f, logvar = model(current_g, current_ab, current_seq)
            loss_vae, _, _, _ = vae_loss(current_ab, ab_logprob, current_seq, seq_recon, mu_f, logvar)
            loss_vae.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            current_loss = loss_vae.item()
            if e + 1 >= min_epochs:
                if current_loss < best_loss - min_delta:
                    best_loss = current_loss
                    wait = 0
                else:
                    wait += 1
                    if wait >= patience:
                        logger.info(f'[Round {round_no}] Early stopping at epoch {e + 1}, loss no improvement for {patience} epochs.')
                        break
    if (e + 1) % 100 == 0:
        logger.info(f'[Round {round_no}] Adapt Epoch {e + 1}: loss_vae={loss_vae.item():.4f}')
        logger.info(f'[Round {round_no}] Post-removal VAE adapt done, remaining nodes={current_g.num_nodes()}')
    logger.info(f'[MAIN] Finished. HQ bins saved: {len(all_hq_bins_saved)}')
    logger.info(f'[MAIN] Remaining contigs: {len(current_indices)}')
    torch.save(model.state_dict(), output_dir / 'model.pt')
    (output_dir / 'remaining_nodes.tsv').write_text('contig\n' + ''.join((name + '\n' for name in current_contigs)))
    return finalize_sample_bins(output_dir, sample_name, all_contigs_fasta_path,
                                contigs_list, all_hq_bins_saved, current_contigs, labels, logger)
