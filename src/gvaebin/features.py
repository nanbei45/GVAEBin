"""Exact A/T/C/G k-mer counting and the original whitened PCA features."""

from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO
from sklearn.decomposition import IncrementalPCA, PCA
from sklearn.preprocessing import StandardScaler

_BASE_CODES = np.full(256, 4, dtype=np.int16)
for _i, _base in enumerate(b"ATCG"):
    _BASE_CODES[_base] = _i


def calculate_tnf(seq, k=5):
    """Same k-mer order and ambiguous-base exclusion as product('ATCG', repeat=k)."""
    codes = _BASE_CODES[np.frombuffer(seq.upper().encode("ascii"), dtype=np.uint8)]
    size = len(codes) - k + 1
    if size <= 0:
        return np.zeros(4 ** k, dtype=float)
    values = np.zeros(size, dtype=np.int64)
    valid = np.ones(size, dtype=bool)
    for pos in range(k):
        base = codes[pos:pos + size]
        values = values * 4 + np.minimum(base, 3)
        valid &= base < 4
    counts = np.bincount(values[valid], minlength=4 ** k)
    return counts / counts.sum() if counts.sum() else counts.astype(float)


def extract_features(reference, output, k=5, components=512, batch_size=5000, method="incremental"):
    """Cache k-mers on disk: IncrementalPCA no longer counts every sequence twice."""
    output = Path(output)
    ids, gc = [], []
    for record in SeqIO.parse(reference, "fasta"):
        seq = str(record.seq).upper()
        ids.append(record.id)
        gc.append((seq.count("G") + seq.count("C")) / len(seq))
    if not ids:
        raise ValueError("No contigs available for sequence features")
    matrix = np.lib.format.open_memmap(output / "kmers.npy", mode="w+", dtype="float64", shape=(len(ids), 4 ** k))
    for i, record in enumerate(SeqIO.parse(reference, "fasta")):
        matrix[i] = calculate_tnf(str(record.seq), k)
    matrix.flush()
    if method == "full":
        transformed = PCA(n_components=0.95, whiten=True, random_state=42).fit_transform(matrix)
    else:
        n_components = min(components, len(ids), 4 ** k)
        if batch_size < n_components:
            raise ValueError("--pca-batch-size must be at least --pca-components")
        if n_components != components:
            print(f"Small input: using {n_components} PCA components instead of {components}")
        # Only change batch boundaries when the original final partial_fit would fail.
        batches = []
        start = 0
        while start < len(ids):
            stop = min(start + batch_size, len(ids))
            if 0 < len(ids) - stop < n_components:
                stop = len(ids)
            batches.append(slice(start, stop))
            start = stop
        pca = IncrementalPCA(n_components=n_components, batch_size=batch_size, whiten=True)
        for batch in batches:
            pca.partial_fit(matrix[batch])
        transformed = np.vstack([pca.transform(matrix[b]) for b in batches])
    scaled = StandardScaler().fit_transform(transformed)
    frame = pd.DataFrame(scaled, index=ids, columns=[f"PC{i+1}" for i in range(scaled.shape[1])])
    frame["gc_content"] = gc
    frame.index.name = "contig"
    frame.to_csv(output / "sequence.csv")
    return frame
