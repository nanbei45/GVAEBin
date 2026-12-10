"""Public command-line interface; no server-specific paths."""

import argparse
import os

from . import __version__


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def parser():
    root = argparse.ArgumentParser(prog="gvaebin", description="Long-read metagenomic binning from per-sample contigs and reads/BAMs")
    root.add_argument("--version", action="version", version=__version__)
    commands = root.add_subparsers(dest="command", required=True)
    for command in ("run", "prepare", "features", "graph", "markers", "bin"):
        p = commands.add_parser(command)
        inputs = p.add_mutually_exclusive_group(required=True)
        inputs.add_argument("--samples", help="TSV: sample, contigs, reads or bam, optional read_type")
        inputs.add_argument("--contigs-dir", help="Directory containing one .fa/.fna/.fasta/.fas file per sample")
        alignment = p.add_mutually_exclusive_group()
        alignment.add_argument("--reads-dir", "--qc-dir", dest="reads_dir", help="QC reads named sample.fastq[.gz] or one reads file under each sample/; custom layouts use --samples")
        alignment.add_argument("--bam-dir", help="BAMs named sample.bam or sample.sorted.bam against the common reference")
        p.add_argument("--out", required=True)
        p.add_argument("--read-type", choices=["hifi", "ont", "clr"], default="hifi")
        p.add_argument("--contig-ids", choices=["prefixed", "original"], default="prefixed")
        p.add_argument("--min-contig-length", type=positive, default=1000)
        p.add_argument("--threads", type=positive, default=8)
        p.add_argument("--markers-dir", help="Directory containing bac120_hmm/ and ar53_hmm/")
        p.add_argument("--bac120", help="Combined 120-model bacterial HMM")
        p.add_argument("--ar53", help="Combined 53-model archaeal HMM")
        p.add_argument("--abundance", choices=["rpkm", "coverage"], default="rpkm",
                       help="Abundance feature: rpkm_normalized (default) or coverage_depth")
        p.add_argument("--kmer", type=int, choices=[4, 5], default=5)
        p.add_argument("--pca-method", choices=["incremental", "full"], default="incremental")
        p.add_argument("--pca-components", type=positive, default=512)
        p.add_argument("--pca-batch-size", type=positive, default=5000)
        p.add_argument("--fixed-k", type=positive, help="Override original adaptive K; must be at least 2")
        p.add_argument("--device", default="auto", help="auto, cpu, cuda:0, cuda:1, ...")
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--epochs", type=positive, default=9999999, help="Pretraining cap; original patience=50 and delta=1e-4 remain active")
        p.add_argument("--adapt-epochs", type=positive, default=500)
        p.add_argument("--rounds", type=positive, default=5)
        p.add_argument("--clustering-mode", choices=["nanopore", "hifi"], default="nanopore",
                       help="Original model defaults to nanopore, independently of mapping read type")
        p.add_argument("--bin-samples", nargs="+", help="Bin only these assemblies; retain all samples for feature construction")
        p.add_argument("--force", action="store_true", help="Recompute generated stage outputs; never changes input files")
    return root


def main():
    args = parser().parse_args()
    if args.fixed_k is not None and args.fixed_k < 2:
        raise SystemExit("--fixed-k must be at least 2 for the two original relations")
    if args.samples and (args.reads_dir or args.bam_dir):
        raise SystemExit("Use reads/bam columns in --samples, or use --contigs-dir with --reads-dir/--bam-dir")
    os.environ.setdefault("DGLBACKEND", "pytorch")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(args.threads))
    from .pipeline import run
    run(args)
