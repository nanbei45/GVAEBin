"""Fractional RPKM and aligned-reference-depth, retaining the original definitions."""

import csv
import subprocess
from pathlib import Path

import pysam
from Bio import SeqIO


def map_reads(sample, reference, output, threads=8):
    """Pipe SAM to coordinate-sorted BAM; keep secondary alignments (-N 20)."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    preset = {"hifi": "map-hifi", "ont": "map-ont", "clr": "map-pb"}[sample["read_type"]]
    sort_threads = min(4, threads // 4)
    map_threads = max(1, threads - sort_threads - 1)
    with output.with_suffix(".mapping.log").open("w") as log:
        mapper = subprocess.Popen([
            "minimap2", "-t", str(map_threads), "-a", "-x", preset,
            "--secondary=yes", "-N", "20", "--split-prefix", str(output) + ".split",
            str(reference), sample["reads"],
        ], stdout=subprocess.PIPE, stderr=log)
        sorter = subprocess.Popen([
            "samtools", "sort", "-@", str(sort_threads), "-o", str(output), "-",
        ], stdin=mapper.stdout, stderr=log)
        mapper.stdout.close()
        sort_code, map_code = sorter.wait(), mapper.wait()
    if map_code or sort_code:
        raise RuntimeError(f"Mapping failed for {sample['sample']}; see {output.with_suffix('.mapping.log')}")
    subprocess.run(["samtools", "index", str(output)], check=True)
    return output


def validate_bam(path, lengths):
    """BAMs must use the complete common reference, not sample-only assemblies."""
    with pysam.AlignmentFile(str(path), "rb") as bam:
        observed = dict(zip(bam.references, bam.lengths))
    if observed != lengths:
        missing = sorted(set(lengths) - set(observed))[:3]
        extra = sorted(set(observed) - set(lengths))[:3]
        raise ValueError(f"BAM reference mismatch: {path}; missing={missing}, extra={extra}. "
                         "Map every sample against prepared/reference.fasta. "
                         "For pre-existing globally unique reference IDs use --contig-ids original.")


def calculate_abundance(samples, bam_paths, reference, output):
    """One BAM pass for both features. RPKM includes supplementary alignments;
    depth excludes them and keeps the longest reference span per read/contig.
    Reference span intentionally includes CIGAR D/N, matching the supplied code.
    """
    with open(reference) as handle:
        lengths = {r.id: len(r) for r in SeqIO.parse(handle, "fasta")}
    names = list(lengths)
    output = Path(output)
    with (output / "rpkm.tsv").open("w") as rfile, (output / "coverage.tsv").open("w") as dfile:
        rw, dw = csv.writer(rfile, delimiter="\t"), csv.writer(dfile, delimiter="\t")
        rw.writerow(["sample", "contig", "rpkm_normalized"])
        dw.writerow(["sample", "contig", "coverage_depth"])
        for sample, path in zip(samples, bam_paths):
            validate_bam(path, lengths)
            reads = {}
            with pysam.AlignmentFile(str(path), "rb") as bam:
                for read in bam:
                    if read.is_unmapped:
                        continue
                    # Integer reference IDs reduce the per-read dictionary footprint.
                    matches, spans = reads.setdefault(read.query_name, (set(), {}))
                    target = read.reference_id
                    matches.add(target)
                    span = read.reference_length
                    if not read.is_supplementary and span is not None and span > 0:
                        spans[target] = max(spans.get(target, 0), span)
            counts, bases = [0.0] * len(names), [0.0] * len(names)
            # BAM header order need not match FASTA order.
            with pysam.AlignmentFile(str(path), "rb") as bam:
                targets = list(bam.references)
            order = {name: i for i, name in enumerate(names)}
            for matches, spans in reads.values():
                for target in matches:
                    counts[order[targets[target]]] += 1.0 / len(matches)
                for target, span in spans.items():
                    bases[order[targets[target]]] += span / len(spans)
            total = sum(counts)
            for i, name in enumerate(names):
                rpkm = counts[i] * 1e9 / (total * lengths[name]) if total else 0.0
                rw.writerow([sample["sample"], name, f"{rpkm:.8f}"])
                dw.writerow([sample["sample"], name, f"{bases[i] / lengths[name]:.8f}"])
            print(f"Abundance: {sample['sample']}, {len(reads):,} mapped read names", flush=True)
