"""Run the original meta-mode Prodigal and bac120/ar53 HMM searches once."""

import logging
import subprocess
from collections import defaultdict
from pathlib import Path


class MarkerIndex(dict):
    """Immutable during binning; cache repeated candidate memberships."""

    def __init__(self, data):
        super().__init__(data)
        self.quality_cache = {}


def find_databases(directory=None, bac120=None, ar53=None):
    paths = []
    for label, explicit in [("bac120", bac120), ("ar53", ar53)]:
        if explicit:
            path = Path(explicit).resolve()
        else:
            if not directory:
                raise ValueError("Provide --markers-dir or both --bac120 and --ar53")
            candidates = sorted(Path(directory).glob(f"{label}_hmm/{label}_*_all.hmm"))
            if len(candidates) != 1:
                raise ValueError(f"Expected one combined {label} HMM in {directory}; specify --{label} explicitly")
            path = candidates[0].resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open() as handle:
            models = [line.split()[1] for line in handle if line.startswith("NAME ")]
        expected = 120 if label == "bac120" else 53
        if len(models) != expected or len(set(models)) != expected:
            raise ValueError(f"{path}: expected {expected} distinct HMM models, found {len(models)}")
        paths.append(path)
    return paths


def predict_markers(reference, output, databases, threads=8):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    genes = output / "genes.faa"
    with (output / "prodigal.log").open("w") as log:
        subprocess.run(["prodigal", "-i", str(reference), "-a", str(genes), "-p", "meta", "-q"],
                       stdout=log, stderr=log, check=True)
    for label, database in zip(["bac120", "ar53"], databases):
        with (output / f"{label}.log").open("w") as log:
            subprocess.run(["hmmsearch", "--cpu", str(threads), "--tblout", str(output / f"{label}.tbl"),
                            str(database), str(genes)], stdout=log, stderr=log, check=True)


def load_markers(output):
    """Keep one hit per marker/contig, E-value < 1e-10, as in the original."""
    data = defaultdict(lambda: defaultdict(list))
    for label, domain in [("bac120", "bacteria"), ("ar53", "archaea")]:
        with (Path(output) / f"{label}.tbl").open() as handle:
            for line in handle:
                if not line.strip() or line.startswith("#"):
                    continue
                fields = line.split()
                if float(fields[4]) < 1e-10:
                    contig = fields[0].rsplit("_", 1)[0]
                    marker = fields[2]
                    if marker not in data[contig][domain]:
                        data[contig][domain].append(marker)
    return MarkerIndex({contig: dict(domains) for contig, domains in data.items()})
