# Algorithm preservation and runtime changes

The reference is the four scripts supplied in the author's `codes/github` directory. Their SHA-256 hashes are recorded in `source_hashes.json`. The active path was used, rather than inferring defaults from commented dataset experiments.

## Preserved calculations

- Reads map to the combined assembly reference; minimap2 retains secondary alignments with `-N 20`.
- RPKM allocates each mapped read name equally across its distinct reference targets, including supplementary alignments, then divides by total fractional read counts and contig length.
- Depth excludes supplementary alignments, retains the maximum `reference_length` per read/contig, allocates 1/n across its valid targets, and divides by contig length. `reference_length` includes CIGAR deletions/skips. This is an aligned-reference-span measure, not samtools per-base pileup depth.
- K-mer order is the Cartesian product of A,T,C,G. Ambiguous windows are excluded. The active feature default is whitened IncrementalPCA with 512 components and batch size 5000, followed by StandardScaler and GC concatenation. The older full-PCA function is an explicit alternative, not the default.
- Graph relation 1 uses sequence features; relation 0 uses abundance. HNSW construction, adaptive thresholds, mutual-neighbor rule, edge weights and edge order are retained. The active graph uses one sequence neighbor and the remaining K budget for abundance.
- The GraphVAE retains the abundance/sequence projections, learned gate, single active relational convolution, BatchNorm, dropout, latent dimensions, decoder, loss weights, Adam updates and gradient clipping. The unused second convolution parameters remain to preserve model initialization and parameter order.
- Pretraining and adaptation keep the original early stopping. Adaptation now uses the public argument `--adapt-epochs`; at its default 500 this equals the original hard-coded limit. It retains the original behavior when this is explicitly shortened for testing.
- All 17 clustering scales `[2,3,4,5,6,7,8,9,10,11,12,14,16,18,20,25,30]`, recursive HDBSCAN, cluster merging/noise rules, marker estimates, greedy F1 ordering and contamination sweeps are preserved.
- Quality-guided node removal, inherited quality remapping, re-encoding and adaptation follow the original order. Unused quality-edge/attraction helpers from the source are not activated. The original active path never called those helpers; adding them would alter the algorithm.

## Runtime changes that do not replace these rules

1. SAM streams directly into samtools sort. A separate SAM and unsorted BAM are no longer written.
2. Each BAM is scanned once for both RPKM and depth. Reference IDs are stored as integers. This still retains per-read dictionaries, so RAM scales with mapped read names; it does not introduce approximate counting or drop multimapping.
3. NumPy counts k-mers with the same index order and normalization. K-mer vectors are cached in a memory-mapped file and reused for both IncrementalPCA passes.
4. FASTA records are accessed through an offset index shared by a process. Export no longer reparses the whole merged FASTA on every call.
5. Candidate marker assessment uses the exact contig memberships directly. It no longer writes, copies, splits and rereads candidate FASTA files solely to recover those memberships. Only retained bins are exported.
6. Repeated marker assessments for the same ordered membership are memoized against an immutable per-run marker index. Detailed per-candidate messages move to debug level.
7. Position dictionaries replace repeated linear `.index()` lookups after quality-guided node removal and during label assignment. Candidate ranking and tie order stay unchanged.
8. Parameter-aware checkpoints replace "a log exists, so skip". RNG state is saved after each sample and restored on resume in the same sample order.
9. Candidate F1 scores are stably sorted once, then scanned in that order for each contamination allowance. A skipped overlapping candidate cannot become eligible later in the same allowance, so this produces the same greedy choices without repeatedly sorting after every selection.
10. The Python union-find loop for small-cluster merging is replaced with SciPy connected components on the exact same upper-triangle adjacency. The cosine matrix, threshold, component membership order and largest-cluster tie rule are retained. Dense matrix construction itself is unchanged.

No mixed precision, approximate clustering, reduced default epochs, fewer scales, altered thresholds or GPU nearest-neighbor replacement is claimed as a transparent optimization. HDBSCAN and dense cluster-centroid similarity remain potential bottlenecks. A faster matrix/clustering implementation should only replace them after separate numerical and boundary testing.

## Input and boundary repairs

These cases were unsupported or inconsistent in the source scripts; they are reported separately from performance changes:

- Sample names and FASTA extensions are configurable; node-order JSON contains the actual selected contigs, rather than the larger pre-intersection list.
- Arbitrary valid contig names use a reversible sample namespace. Prodigal gene-to-contig mapping removes its final gene-number suffix; the old parser incorrectly required several underscore-separated parts.
- Contigs below the model length threshold stay in the mapping/PCA reference but are excluded consistently from graph nodes and marker prediction. The old graph path did not enforce its advertised threshold, while the model separately filtered FASTA.
- K is capped at the number of available neighbors for tiny graphs. An assembly with one eligible contig receives marker-only assessment; it cannot train BatchNorm. Fewer than two remaining nodes stop adaptation. The old code could fail in these cases.
- IncrementalPCA components are reduced for fewer-than-512 inputs. A too-small final fitting batch is merged with the previous batch; the old partial_fit call failed in that case. Valid original batch boundaries are retained.
- Missing quality fallbacks consistently use a three-value tuple; adaptation logging does not access an undefined epoch counter.
- Remaining eligible contigs are written to `unbinned.fasta` rather than disappearing when they are not retained.

These changes preserve the intended input correspondence and keep the training/selection formulas. They do not imply byte-identical outputs across library versions, devices or floating-point thread schedules. The sparse graph uses approximate HNSW with its original settings; keep versions and execution conditions fixed for comparisons.
