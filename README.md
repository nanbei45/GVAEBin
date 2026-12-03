# GVAEBin

GVAEBin bins long-read metagenomic assemblies using sequence composition, cross-sample abundance and relational graph variational learning. Supply **one contig FASTA per sample**, plus QC long reads or BAM alignments for each sample. Samples contribute abundance dimensions to a common reference; graphs and bins are produced separately for each assembly.

The packaged training core preserves the supplied network, loss, multiscale clustering, marker scoring, selection order and early-stopping rules. Runtime improvements concern repeated I/O, feature counting and candidate evaluation. See [algorithm and performance notes](docs/algorithm.md).

## Installation

Linux is the supported pipeline platform. Minimap2, samtools, Prodigal and HMMER must be on `PATH`. GPU use additionally requires a compatible NVIDIA driver, PyTorch and DGL build. DGL is installed separately because its CPU/CUDA wheels differ.

```bash
conda env create -f environment.yml
conda activate gvaebin
# Example GPU combination corresponding to the tested DGL generation:
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install dgl==2.4.0 -f https://data.dgl.ai/wheels/torch-2.4/cu124/repo.html
python -m pip install -e . --no-deps
python -c "import torch,dgl; print(torch.__version__,dgl.__version__,torch.cuda.is_available())"
gvaebin --help
```

The conda file specifies dependencies but was not solved in a fresh environment during development. Validation used an existing Python 3.12 environment with PyTorch 2.4.0+cu121 and DGL 2.4.0+cu124; CPU tests passed there. Consult the [DGL wheel index](https://data.dgl.ai/wheels/torch-2.4/cu124/repo.html) and [PyTorch installation guidance](https://pytorch.org/get-started/previous-versions/) for your driver. Do not install an arbitrary latest DGL alongside a different PyTorch release. A CPU-only configuration can use PyTorch 2.1.x and DGL 1.1.3; that separate environment has not been validated here.

Provide the combined **bac120 (120 models)** and **ar53 (53 models)** HMM files. They are not redistributed. `--markers-dir` expects `bac120_hmm/bac120_*_all.hmm` and `ar53_hmm/ar53_*_all.hmm`; use `--bac120` and `--ar53` for other layouts.

## Run from QC reads

For matching filenames, put `sample1.fa`, `sample2.fasta`, etc. in one directory, and `sample1.fastq.gz`, `sample2.fastq.gz`, etc. in another:

```bash
PYTHONHASHSEED=42 gvaebin run \
  --contigs-dir assemblies --reads-dir qc \
  --read-type hifi --markers-dir /path/to/markers \
  --threads 16 --device cuda:0 --out results/run1
```

Use `--read-type ont` for Nanopore or `clr` for PacBio CLR. Each sample's reads are mapped against **all assemblies combined**, with secondary mappings retained. SAM is piped into samtools sort instead of written as an intermediate file.

`--qc-dir` is an alias of `--reads-dir`. A nested QC layout is also accepted when each `qc/SAMPLE/` contains exactly one FASTQ/FASTA reads file, including a path such as `qc/SAMPLE/host_removal/nonhuman.fastq`. If that directory contains several reads files, supply their intended paths in the TSV instead of relying on discovery.

For custom paths or mixed input modes, use [a tab-separated sample sheet](examples/samples_reads.tsv):

```bash
PYTHONHASHSEED=42 gvaebin run --samples samples.tsv \
  --markers-dir /path/to/markers --threads 16 --out results/run1
```

Required columns are `sample`, `contigs`, and exactly one non-empty `reads` or `bam` field per row. `read_type` is optional and defaults to the command-line value. Relative paths are relative to the TSV. One reads file per row is supported; concatenate lanes first if necessary. FASTQ/FASTA reads may be gzipped. Contig files may have `.fasta`, `.fa`, `.fna` or `.fas` extensions. Gzipped contigs can be specified explicitly in the TSV. Sample names must be unique and cannot contain spaces, slashes or double underscores.

## Run from existing BAMs

```bash
PYTHONHASHSEED=42 gvaebin run \
  --contigs-dir assemblies --bam-dir bam \
  --contig-ids original --markers-dir /path/to/markers \
  --threads 16 --out results/from_bam
```

BAMs must contain alignments of each sample against the **same complete combined reference**, including the reference sequences of the other samples. BAM `@SQ` names and lengths are checked. Supply `sample.bam` or `sample.sorted.bam`, or give explicit paths in [a BAM sample sheet](examples/samples_bam.tsv). BAM order need not be coordinate-sorted for abundance counting; no index is needed when supplying BAMs. Prefer BAMs retaining secondary mappings. Filtering them out changes fractional abundance and cannot be undone by this pipeline.

The default contig naming is `sample__original_contig`, with a reversible mapping in `prepared/contigs.tsv`. If an existing combined reference already has globally unique IDs, `--contig-ids original` keeps them. Do not use sample-only BAMs or rename BAM targets merely to pass validation: matching names and lengths cannot prove sequence identity.

To construct the exact reference for external mapping:

```bash
gvaebin prepare --contigs-dir assemblies --out results/run1
# Map every sample to results/run1/prepared/reference.fasta.
# List those BAMs in samples_bam.tsv, retaining the same assembly/sample order.
gvaebin run --samples samples_bam.tsv --out results/run1 \
  --markers-dir /path/to/markers --threads 16
```

## Separate stages and resume

Available commands are `prepare`, `features`, `graph`, `markers`, `bin`, and `run` (all stages). They take the same input/output options. `features` prepares the reference if necessary; `graph`, `markers`, and `bin` require their corresponding upstream files. For example:

```bash
gvaebin features --samples samples.tsv --out results/run1
gvaebin graph --samples samples.tsv --out results/run1
gvaebin markers --samples samples.tsv --out results/run1 --markers-dir /path/to/markers
gvaebin bin --samples samples.tsv --out results/run1 --device cuda:0
```

Repeat a command to resume. A stage is skipped only when its successful checkpoint, input paths/sizes/mtimes, code, parameters and expected outputs still match. An interrupted stage is rerun. Changed configurations require a new output directory or explicit `--force`. Force replaces generated outputs, including the affected sample's bins, but never input data. Do not modify an output directory while a run is active. For changes to the sample list, use a fresh output directory. Input fingerprinting uses file metadata rather than hashing full BAM contents; replacing a file while preserving size and mtime defeats this check.

`--bin-samples sample1 sample2` limits training/export, while all supplied samples still contribute abundance features. Use the same sample order, seed, dependency versions and device for reproducible runs. The Python hash seed should be set before launching Python, as in the examples. Saved RNG states support resuming an uninterrupted sample order; changing `--bin-samples` changes the random stream entering later samples.

## Parameters

| Option | Default | Meaning |
|---|---:|---|
| `--min-contig-length` | 1000 | Minimum model/marker contig length; composition PCA and abundance include all input contigs |
| `--abundance` | coverage | Original aligned-reference-span depth; `rpkm` selects fractional read-count RPKM |
| `--kmer` | 5 | Composition uses A,T,C,G product order, without reverse-complement collapsing |
| `--pca-method` | incremental | Whitened IncrementalPCA, followed by Z-score and appended GC; `full` is the separate original 95%-variance PCA alternative |
| `--pca-components` | 512 | IncrementalPCA components; reduced only when the input cannot support this many |
| `--pca-batch-size` | 5000 | Original IncrementalPCA batch size |
| `--fixed-k` | unset | Otherwise adaptive `min(20, max(3, int(log2(n)/2)))` |
| `--clustering-mode` | no_hifi | Preserves the active original training default; `hifi` switches to its alternate merge/noise branch and first-round single-contig checks |
| `--epochs` | 9999999 | Pretraining ceiling; original patience 50 and minimum improvement 1e-4 stop training |
| `--adapt-epochs` | 500 | Adaptation ceiling; original patience 25, minimum 50 epochs and improvement 1e-4 apply |
| `--rounds` | 5 | Maximum extraction/adaptation rounds |
| `--device` | auto | `cuda:0` when available, otherwise CPU |
| `--seed` | 42 | Python/NumPy/PyTorch seed; deterministic CUDA settings retained |

Mapping read type and clustering mode are separate parameters. Selecting `--read-type hifi` does **not** silently change the active original clustering default. Reducing epoch limits, changing modes, PCA, graph K, or abundance type can change results; those are user choices, not claimed speed optimizations. All default cluster scales and contamination levels are retained.

`--threads` controls mapper/HMM/PyTorch CPU work. HNSW retains its original library threading behavior; changing the construction thread schedule can affect approximate neighbors. On a filesystem that blocks script execution, use `python -m gvaebin` in place of the `gvaebin` executable after installation.

## Outputs

```text
run_config.json             resolved inputs and options
.state/                     successful stage checkpoints and timings
prepared/reference.fasta    combined mapping reference
prepared/model_reference.fasta
prepared/contigs.tsv        source sample, original ID, unique ID, length
features/                  RPKM, depth, k-mer cache, PCA/GC features
graphs/                    one graph and node-order JSON per sample
markers/                   Prodigal proteins and raw HMM tables
bins/SAMPLE/hq_bins/        bins retained by the original selection routine
bins/SAMPLE/bin_quality.tsv marker estimates for each exported bin
bins/SAMPLE/membership.tsv  sample/bin/contig rows using unique IDs
bins/SAMPLE/unbinned.fasta  contigs not exported into retained bins
bins/SAMPLE/model.pt        final model weights, when neural training ran
bins/SAMPLE/rng_state.pt    trusted local resume state, not a model for third-party loading
bins/SAMPLE/log/            training log
```

`hq_bins` retains its historical name for compatibility. **It does not certify that every file meets a 90%/5% genome-quality standard.** The supplied first-round selection sweeps contamination allowances from 5% through 40%, and later rounds append a higher allowance. The final retention logic is preserved; inspect `bin_quality.tsv` and use independent genome-quality assessment before reporting high-quality MAG counts. Marker estimates retain the original formula: completeness = distinct markers / 120 or 53; contamination = (total contig-level marker hits − distinct markers) / total hits. Repeated hits for the same marker within one contig are collapsed, exactly as in the source. These estimates are not CheckM/CheckM2 results and do not establish all MIMAG high-quality criteria.

## Validation

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python tools/check_parity.py /path/to/original_four_scripts
```

The parity script checks model outputs/gradients, features, graph edges, both clustering branches, greedy selection, candidate assessment, and removal remapping. Development validation and limits are listed in `docs/validation.md`. The source snapshots are kept outside the public package; the parity command needs your own reference copy. No large production run is started by these tests.

License selection, manuscript citation and repository URL remain for the authors to supply before public release. No database or research data are included.
