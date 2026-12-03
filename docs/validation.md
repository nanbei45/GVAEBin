# Validation record

Validation was performed on 3 December 2026 using the author's existing Linux environment. Production metagenome assemblies, BAMs and bin results were not rerun or modified. The four original source files were retained separately and checked by SHA-256.

## Environment used

- Python 3.12.11; NumPy 1.26.4; pandas 2.3.3; SciPy 1.16.3.
- scikit-learn 1.6.1; hdbscan 0.8.41; hnswlib 0.8.0.
- Biopython 1.85; pysam 0.23.3.
- PyTorch 2.4.0+cu121; DGL 2.4.0+cu124.
- Minimap2 2.30; samtools 1.23; Prodigal 2.6.3; HMMER 3.4.

The CUDA package suffixes are reported as installed, not as a recommendation to mix builds. A fresh environment solve/install was not performed. The installation example uses matching cu124 packages; users should confirm the appropriate DGL/PyTorch wheels for their driver.

## Checks

| Check | Scope |
|---|---|
| K-mer equivalence | Exact equality with A/T/C/G Cartesian-product counting, including lower case, short input and ambiguous bases |
| Abundance | Fractional read counts, secondary/supplementary handling, maximum reference span, CIGAR deletions, and different BAM header order |
| Input identity | Duplicate original contig IDs across samples are namespaced; ambiguous original-mode IDs are rejected |
| Sample discovery | Nested QC files, relative manifest paths and numeric sample IDs |
| Marker parsing | Final Prodigal suffix removal, strict E-value boundary, and per-contig marker deduplication |
| Stage checkpoints | Reuse unchanged outputs; reject changed parameters or modified output files |
| Original/new network | CPU forward outputs, VAE loss and parameter gradients exactly equal for the same weights and random draws |
| CUDA operations | Four-node graph forward, loss and backward pass; original/new values agree at rtol=1e-6, atol=1e-7 |
| Feature equivalence | Whitened IncrementalPCA, Z-score and GC agree at rtol=1e-10, atol=1e-12; actual 512-component default also checked |
| Graph equivalence | Same node inputs produce identical edge endpoints, ordering, relation types and weights on the synthetic fixture |
| Clustering | Both original modes; connected components, merge ties and noise labels agree at three cosine thresholds |
| Candidate integration | Same labels, quality records and chosen memberships across overlapping candidates, tied scores and contamination sweeps |
| Candidate quality | In-memory full/split membership assessment matches the original FASTA-based evaluation |
| Node removal | Remaining labels, inherited quality and embeddings match the original remapping |
| Training regression | Two pretraining epochs and up to two extraction rounds, retaining the original 500-epoch adaptation cap: final CPU weights and BatchNorm state exactly equal |
| QC-to-bin pipeline | Two synthetic assemblies, 12 contigs per sample, real minimap2/samtools/Prodigal/HMMER, CPU training |
| BAM-to-bin pipeline | Reuses the synthetic QC-derived BAMs, skips mapping, and yields identical abundance/sequence features and retained-bin tables |
| Resume | Unchanged synthetic run reuses stage checkpoints without altering them |
| Positive retention | Injected synthetic bac120 marker memberships produce a retained complete bin; removing all nodes exits cleanly |
| Packaging | Wheel built without dependency resolution, installed into a temporary directory, and both the Python module and generated executable tested; active environment unchanged |

The synthetic end-to-end run uses explicit caps of two pretraining epochs, two adaptation epochs and one extraction round to test wiring. Those limits are not release defaults and do not validate biological bin quality. Its random ORFs produce no marker-selected bins; a separate positive synthetic marker fixture exercises actual retained-bin export.

Six unit tests passed. The generated executable could not run directly from the NAS-mounted test target despite executable mode bits; temporary installation under `/tmp` passed. `python -m gvaebin` does not require executing an entry-point script on that mount. Normal conda installation places the entry point in the environment's `bin` directory.

Exported quality values are the original model's marker estimates, and its historical `hq_bins` directory is not a certification of MIMAG high quality.

## Synthetic runtime measurements

Median of three repeats with one BLAS/OpenMP thread. The old and new outputs were checked before timing. These measure individual operations, not total binning time.

| Operation | Original | New | Scope |
|---|---:|---:|---|
| 5-mer counting | 0.299 s | 0.0192 s | 1,000,000 synthetic bases, including ambiguous windows; about 15.6x |
| Candidate integration | 1.072 s | 0.0538 s | 8,500 candidates from 17 scales and 500 contigs; about 19.9x |
| Small-cluster merging | 0.255 s | 0.0415 s | 1,000 highly connected small clusters; about 6.1x |
| Repeated FASTA access | 0.189 s | 0.000246 s | 20 accesses to a 1,000-contig FASTA; new timing uses the warmed offset index |

Hardware contention, candidate overlap, graph size and marker content affect these numbers. Initial FASTA indexing and disk-cache cold starts are not included in the warmed access figure. No whole-dataset speedup or peak-memory reduction percentage is claimed. HDBSCAN and dense centroid similarity can still dominate large samples.

Reproduce with `tools/benchmark.py /path/to/original`, `tools/check_parity.py /path/to/original`, `tools/check_training.py /path/to/original`, and `tools/smoke_test.py --markers-dir /path/to/markers --work NEW_DIRECTORY`.

## Remaining release decisions

The author must supply the repository URL, license, and manuscript citation before public release. The combined marker databases are external inputs. The original source snapshots, test work directories and research data are excluded from the public archive.
