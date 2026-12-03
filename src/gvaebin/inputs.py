"""Read sample manifests and prepare an unambiguous common reference."""

import csv
import gzip
import re
from pathlib import Path

from Bio import SeqIO

FASTA_SUFFIXES = (".fasta", ".fa", ".fna", ".fas")
READ_SUFFIXES = (".fastq", ".fq", ".fastq.gz", ".fq.gz", ".fasta", ".fa", ".fasta.gz", ".fa.gz")


def open_text(path):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)


def sample_stem(path):
    name = Path(path).name
    for suffix in sorted((*READ_SUFFIXES, *FASTA_SUFFIXES), key=len, reverse=True):
        if name.lower().endswith(suffix):
            return name[:-len(suffix)]
    return Path(name).stem


def read_samples(manifest=None, contigs_dir=None, reads_dir=None, bam_dir=None, read_type="hifi", require_alignments=True):
    """Return sample records; paths in a TSV are relative to that TSV."""
    if manifest:
        manifest = Path(manifest).resolve()
        with manifest.open() as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        base = manifest.parent
    else:
        base = Path.cwd()
        rows = []
        for path in sorted(Path(contigs_dir).iterdir()):
            if path.is_file() and path.suffix.lower() in FASTA_SUFFIXES:
                sample = sample_stem(path)
                row = {"sample": sample, "contigs": str(path.resolve()), "read_type": read_type}
                if reads_dir:
                    candidates = [p for p in Path(reads_dir).iterdir()
                                  if p.is_file() and sample_stem(p) == sample
                                  and any(p.name.lower().endswith(s) for s in READ_SUFFIXES)]
                    nested = Path(reads_dir) / sample
                    if nested.is_dir():
                        candidates.extend(p for p in nested.rglob("*") if p.is_file()
                                          and any(p.name.lower().endswith(s) for s in READ_SUFFIXES))
                    if len(candidates) != 1:
                        raise ValueError(f"{sample}: expected one reads file, found {len(candidates)}; use a TSV for custom layouts")
                    row["reads"] = str(candidates[0].resolve())
                if bam_dir:
                    candidates = [p for p in Path(bam_dir).glob("*.bam")
                                  if p.name in (f"{sample}.bam", f"{sample}.sorted.bam")]
                    if len(candidates) != 1:
                        raise ValueError(f"{sample}: expected one BAM, found {len(candidates)}")
                    row["bam"] = str(candidates[0].resolve())
                rows.append(row)
    if not rows:
        raise ValueError("No samples found")
    seen = set()
    for row in rows:
        sample = row["sample"].strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", sample) or "__" in sample:
            raise ValueError(f"Invalid sample ID: {sample}; use letters, digits, dot, dash or single underscore")
        if sample in seen:
            raise ValueError(f"Duplicate sample ID: {sample}")
        seen.add(sample)
        row["sample"] = sample
        for name in ("contigs", "reads", "bam"):
            value = (row.get(name) or "").strip()
            row[name] = str((base / value).resolve()) if value else ""
            if value and not Path(row[name]).is_file():
                raise FileNotFoundError(row[name])
        if not row["contigs"] or (row["reads"] and row["bam"]) or (require_alignments and not (row["reads"] or row["bam"])):
            raise ValueError(f"{sample}: provide contigs and exactly one of reads or bam")
        row["read_type"] = (row.get("read_type") or read_type).strip()
        if row["read_type"] not in ("hifi", "ont", "clr"):
            raise ValueError(f"{sample}: read_type must be hifi, ont or clr")
    return rows


def prepare_reference(samples, out, contig_ids="prefixed", min_length=1000):
    """Keep all contigs for abundance/PCA; length-filter only the model input."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    seen = set()
    mapping = []
    with (out / "reference.fasta").open("w") as merged, (out / "model_reference.fasta").open("w") as filtered:
        for sample in samples:
            local_seen = set()
            with open_text(sample["contigs"]) as handle:
                for record in SeqIO.parse(handle, "fasta"):
                    old = record.id
                    if old in local_seen:
                        raise ValueError(f"Duplicate contig ID in {sample['sample']}: {old}")
                    local_seen.add(old)
                    name = f"{sample['sample']}__{old}" if contig_ids == "prefixed" else old
                    if name in seen:
                        raise ValueError(f"Contig ID is not globally unique: {name}; use --contig-ids prefixed")
                    seen.add(name)
                    if not len(record):
                        raise ValueError(f"Empty contig: {name}")
                    record.id = record.name = name
                    record.description = ""
                    SeqIO.write(record, merged, "fasta")
                    keep = len(record) >= min_length
                    if keep:
                        SeqIO.write(record, filtered, "fasta")
                    mapping.append((sample["sample"], old, name, len(record), int(keep)))
            if not local_seen:
                raise ValueError(f"Empty assembly: {sample['contigs']}")
    with (out / "contigs.tsv").open("w") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["sample", "original_contig", "contig", "length", "model_input"])
        writer.writerows(mapping)
    return mapping
