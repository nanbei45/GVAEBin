"""Stage orchestration and parameter-aware resume; biological calculations live elsewhere."""

import hashlib
import json
import shutil
import time
from pathlib import Path

from . import __version__


def fingerprint(paths):
    return [(str(Path(p).resolve()), Path(p).stat().st_size, Path(p).stat().st_mtime_ns) for p in paths]


def stage(root, name, inputs, outputs, settings, action, force=False):
    """Only a successful stage with unchanged inputs/settings is reusable."""
    state_dir = root / ".state"
    state_dir.mkdir(exist_ok=True)
    stamp = state_dir / f"{name}.json"
    code = hashlib.sha256(b"".join(p.read_bytes() for p in sorted(Path(__file__).parent.glob("*.py")))).hexdigest()
    signature = json.dumps([__version__, code, fingerprint(inputs), settings], sort_keys=True)
    if stamp.exists() and not force:
        old = json.loads(stamp.read_text())
        saved_outputs = [Path(row[0]) for row in old["outputs"]]
        if old["signature"] == signature and all(p.exists() for p in [*outputs, *saved_outputs]) and old["outputs"] == json.loads(json.dumps(fingerprint(saved_outputs))):
            print(f"Resume: {name}", flush=True)
            return
        raise ValueError(f"{name}: inputs, code, parameters or outputs changed; use a new output directory or --force")
    if stamp.exists():
        stamp.unlink()
    print(f"Start: {name}", flush=True)
    start = time.perf_counter()
    action()
    if not all(p.exists() for p in outputs):
        raise RuntimeError(f"{name}: expected outputs were not produced")
    if name.startswith("bin_"):
        outputs = [*outputs, *sorted((outputs[0].parent / "samples_bins").glob("*.fasta"))]
        model_file = outputs[0].parent / "model.pt"
        if model_file.exists():
            outputs.append(model_file)
    stamp.write_text(json.dumps({"signature": signature, "seconds": time.perf_counter() - start,
                                 "outputs": fingerprint(outputs)}, indent=2))
    print(f"Done: {name} ({time.perf_counter() - start:.1f} s)", flush=True)


def run(args):
    from .inputs import prepare_reference, read_samples

    root = Path(args.out).resolve()
    root.mkdir(parents=True, exist_ok=True)
    sentinel = root / ".gvaebin"
    if not sentinel.exists() and any(root.iterdir()):
        raise ValueError("Use a new/empty output directory; unrelated files will not be overwritten")
    sentinel.touch()
    samples = read_samples(args.samples, args.contigs_dir, args.reads_dir, args.bam_dir,
                           args.read_type, require_alignments=args.command in ("run", "features"))
    tools = []
    if args.command in ("run", "features") and any(s["reads"] for s in samples):
        tools += ["minimap2", "samtools"]
    if args.command in ("run", "markers"):
        tools += ["prodigal", "hmmsearch"]
    missing = [name for name in tools if shutil.which(name) is None]
    if missing:
        raise FileNotFoundError(f"Executables not found on PATH: {', '.join(missing)}")
    if args.command in ("run", "graph", "bin"):
        import torch
        import dgl
        if args.device.startswith("cuda"):
            device = torch.device(args.device)
            if not torch.cuda.is_available() or (device.index or 0) >= torch.cuda.device_count():
                raise ValueError(f"CUDA device is unavailable: {args.device}")
    # Generated output must not contain any input that --force could overwrite.
    for sample in samples:
        for name in ("contigs", "reads", "bam"):
            if sample[name] and Path(sample[name]).is_relative_to(root):
                raise ValueError(f"Input files must be outside the output directory: {sample[name]}")
    config = {key: value for key, value in vars(args).items() if key not in ("force",)}
    (root / "run_config.json").write_text(json.dumps({"version": __version__, "arguments": config, "samples": samples}, indent=2))
    prepared, features, graphs, markers = [root / name for name in ("prepared", "features", "graphs", "markers")]
    for folder in (prepared, features, graphs, markers):
        folder.mkdir(exist_ok=True)
    reference = prepared / "reference.fasta"
    model_reference = prepared / "model_reference.fasta"
    contig_map = prepared / "contigs.tsv"

    if args.command in ("run", "prepare", "features"):
        stage(root, "prepare", [s["contigs"] for s in samples], [reference, model_reference, contig_map],
              [args.contig_ids, args.min_contig_length, [s["sample"] for s in samples]],
              lambda: prepare_reference(samples, prepared, args.contig_ids, args.min_contig_length), args.force)
    elif not all(p.exists() for p in (reference, model_reference, contig_map)):
        raise ValueError("Run gvaebin prepare first, or use gvaebin run")
    else:
        # Direct downstream commands must still use the same assemblies and IDs.
        stage(root, "prepare", [s["contigs"] for s in samples], [reference, model_reference, contig_map],
              [args.contig_ids, args.min_contig_length, [s["sample"] for s in samples]],
              lambda: prepare_reference(samples, prepared, args.contig_ids, args.min_contig_length), args.force)
    if args.command == "prepare":
        return

    databases = None
    if args.command in ("run", "markers"):
        from .markers import find_databases
        databases = find_databases(args.markers_dir, args.bac120, args.ar53)

    if args.command in ("run", "features"):
        from .abundance import calculate_abundance, map_reads
        from .features import extract_features
        bam_dir = root / "bam"
        bam_dir.mkdir(exist_ok=True)
        bams = []
        for sample in samples:
            if sample["bam"]:
                bams.append(Path(sample["bam"]))
            else:
                bam = bam_dir / f"{sample['sample']}.sorted.bam"
                stage(root, f"mapping_{sample['sample']}", [reference, sample["reads"]], [bam, Path(str(bam) + ".bai")],
                      [sample["read_type"], args.threads, "secondary=yes,N=20"],
                      lambda s=sample, p=bam: map_reads(s, reference, p, args.threads), args.force)
                bams.append(bam)
        stage(root, "abundance", [reference, *bams], [features / "rpkm.tsv", features / "coverage.tsv"],
              [s["sample"] for s in samples],
              lambda: calculate_abundance(samples, bams, reference, features), args.force)
        stage(root, "sequence", [reference], [features / "sequence.csv"],
              [args.kmer, args.pca_components, args.pca_batch_size, args.pca_method],
              lambda: extract_features(reference, features, args.kmer, args.pca_components,
                                       args.pca_batch_size, args.pca_method), args.force)
    if args.command == "features":
        return

    if args.command in ("run", "graph"):
        from .graph import build_graphs
        import pandas as pd
        eligible = pd.read_csv(contig_map, sep="\t", dtype={"sample": str, "contig": str}).query("model_input == 1")["sample"].unique()
        outputs = [graphs / f"{s}_{suffix}" for s in eligible for suffix in ("graph.bin", "contigs.json")]
        stage(root, "graphs", [contig_map, features / "sequence.csv", features / f"{args.abundance}.tsv"], outputs,
              [args.abundance, args.fixed_k],
              lambda: build_graphs(samples, prepared, features, graphs, args.abundance, args.fixed_k), args.force)
    if args.command == "graph":
        return

    if model_reference.stat().st_size == 0:
        print("No contigs meet the model length threshold; nothing to bin")
        return

    from .markers import find_databases, load_markers, predict_markers
    if args.command in ("run", "markers"):
        stage(root, "markers", [model_reference, *databases], [markers / "genes.faa", markers / "bac120.tbl", markers / "ar53.tbl"],
              [args.threads, "prodigal-meta,hmmsearch-default"],
              lambda: predict_markers(model_reference, markers, databases, args.threads), args.force)
    if args.command == "markers":
        return

    import torch
    from .model import set_seed
    from .runner import bin_sample
    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    marker_index = load_markers(markers)
    device = "cuda:0" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device
    unknown = set(args.bin_samples or []) - {s["sample"] for s in samples}
    if unknown:
        raise ValueError(f"Unknown --bin-samples: {sorted(unknown)}")
    for sample in samples:
        if args.bin_samples and sample["sample"] not in args.bin_samples:
            continue
        sample_name = sample["sample"]
        graph = graphs / f"{sample_name}_graph.bin"
        if not graph.exists():
            print(f"Skip binning {sample_name}: no eligible contigs")
            continue
        result_dir = root / "bins" / sample_name
        stage(root, f"bin_{sample_name}", [graph, graphs / f"{sample_name}_contigs.json", model_reference,
                                           markers / "bac120.tbl", markers / "ar53.tbl"],
              [result_dir / "bin_quality.tsv", result_dir / "membership.tsv", result_dir / "assignment_conflicts.tsv", result_dir / "rng_state.pt"],
              [args.seed, device, args.threads, args.epochs, args.adapt_epochs, args.rounds, args.clustering_mode],
              lambda s=sample_name, p=result_dir: bin_sample(s, graphs, model_reference, marker_index, p,
                  device, args.epochs, args.adapt_epochs, args.rounds, args.clustering_mode), args.force)
        # A resumed sample must consume exactly the RNG stream of its completed run.
        # Load only the state file generated locally in this trusted output directory.
        import random
        import numpy as np
        rng = torch.load(result_dir / "rng_state.pt", map_location="cpu", weights_only=False)
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        if torch.cuda.is_available() and rng["cuda"]:
            torch.cuda.set_rng_state_all(rng["cuda"])
    print(f"Results: {root / 'bins'}", flush=True)
