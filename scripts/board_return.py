"""Offline validation of the frozen UmeTrack float CPU experiment on a named board."""

import json
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np

import canonical_crops
from check_onnx_parity import compare
from common import REPO, load_config, rel, sha256_file

sys.path.insert(0, str(REPO / "src"))
from umetrack_rb5.raw_exchange import import_outputs, validate_package


def require(condition, message):
    if not condition:
        raise ValueError(message)


def analysis_copy(source, destination):
    """Only the observed SNPE alias may be dereferenced in the new analysis view."""
    require(source.is_dir() and not source.is_symlink(), "Invalid output directory")
    for path in source.rglob("*"):
        if path.is_symlink():
            target = source / "SNPEDiag_0.log"
            require(path == source / "SNPEDiag.log" and os.readlink(path) == target.name
                    and target.is_file() and not target.is_symlink(), f"Unexpected output link: {path}")
        else:
            require(path.is_file() or path.is_dir(), f"Unexpected output entry: {path}")
    shutil.copytree(source, destination)
    for path in source.rglob("*"):
        if path.is_file():
            require(sha256_file(path) == sha256_file(destination / path.relative_to(source)),
                    f"Analysis copy differs: {path}")


def verify_layers(diag, backend):
    require(backend["backend_verified"], backend["reason"])
    _, separator, table = diag.partition("Per-Layer Execution Times:")
    require(separator and "Per-Layer Execution Times:" not in table, "Missing or repeated layer table")
    rows = [line.strip() for line in table.splitlines() if line.strip() and line.strip("- ")]
    # This diagnostic format and graph were verified for the delivered float CPU model.
    require(len(rows) == 67 and rows == backend["evidence"], "Expected 67 CPU layer records")
    for index, row in enumerate(rows):
        require(re.fullmatch(rf"{index}:\s*\S+\s*:\s*\d+(?:\.\d+)?\s*us\s*:\s*CPU", row),
                f"Unexpected diagnostic layer at index {index}: {row}")


def frozen_reference(returned, purpose, package, smoke_refs, reference_bundle):
    rows = package["inputs"]
    if purpose == "smoke":
        require(smoke_refs is not None, "Smoke requires --reference-raw-dir")
        refs = canonical_crops.verify_references(returned, purpose, smoke_refs, 10368)
        require([r["crop_id"] for r in refs] == [r["crop_id"] for r in rows], "Smoke crop mismatch")
        return np.stack([np.fromfile(smoke_refs / r["file"], dtype="<f4").reshape(72, 6, 6)
                         for r in refs]), smoke_refs
    require(smoke_refs is None, "Formal uses the Mac reference bundle")
    manifest, records = validate_package(reference_bundle, returned)
    crops = manifest["crops"]
    require([r["crop_id"] for r in crops] == [r["crop_id"] for r in rows], "Formal crop mismatch")
    return np.stack([records[r["frame_key"]]["features"][r["crop_index"]] for r in crops]), reference_bundle


def validate(args):
    from read_snpe_outputs import backend_check, read_outputs, snpe_diag_logs

    returned = args.board_return.resolve()
    out = Path(args.out_dir).resolve()
    require(not out.exists() and not out.is_relative_to(returned), "Choose a new separate analysis directory")
    require(args.target in ("rb5", "eb5") and args.purpose in ("smoke", "formal"),
            "Board return requires a board target and smoke or formal purpose")
    require(args.device and args.device.strip() and args.target in args.device.lower(),
            "Supply the observed board description matching --target")
    require(not args.fixture or args.purpose == "smoke", "Synthetic fixtures use the smoke protocol")
    if args.target == "eb5":
        require((returned / "device.txt").read_text().strip() == args.device.strip(),
                "Device description differs from the captured EB5 run")
    package = canonical_crops.verify_extracted(returned, args.purpose)
    for name in ("net_run.exit", "diag.exit"):
        require((returned / name).read_text().strip() == "0", f"Failed status in {name}")
    log, diag = returned / "net_run.log", returned / "diag.txt"
    processed = re.findall(r"^Processing DNN input\(s\):\s*\n([^\n]+)$", log.read_text(), re.M)
    require(processed == [r["input_file"] for r in package["inputs"]], "Logged crop order/count mismatch")
    diag_text = diag.read_text()
    backend = backend_check(log, "cpu", diag)
    verify_layers(diag_text, backend)
    handoff = json.loads(args.handoff.read_text())
    build = handoff["sdk"]["converter_version_output"].split()[-1]
    require(re.findall(r"^Software library version: (\S+)$", diag_text, re.M) == [build],
            "Runtime diagnostic build differs from conversion handoff")
    model_hash = handoff["float_dlc"]["sha256"]
    require(args.dlc and sha256_file(args.dlc) == model_hash, "Local DLC differs from handoff")
    model_check = (returned / "dlc-check.log").read_text().strip()
    require(model_check.endswith("/" + args.dlc.name + ": OK") or model_check == args.dlc.name + ": OK",
            "Missing board DLC hash-check success")
    # New returns record the digest itself. Archived returns have the corresponding checksum command.
    if args.target == "eb5" or (returned / "model.sha256").exists():
        digest_line = (returned / "model.sha256").read_text().strip()
        require(re.fullmatch(r"[0-9a-f]{64}  [^\n]+", digest_line) and
                digest_line == model_hash + "  " + model_check.removesuffix(": OK"), "Board DLC digest mismatch")
    io = handoff["io"]
    require(io["batch_size"] == 1 and io["input"]["shape"] == [1, 96, 96, 1]
            and io["input"]["layout"] == "NHWC" and io["input"]["dtype"] == "float32",
            "Review changed float model input contract")
    output = io["output"]
    require(output["shape"] == [1, 6, 6, 72] and output["layout"] == "NHWC" and output["dtype"] == "float32",
            "Review changed float model output contract")
    filename = output["raw_output_filename"]
    require(Path(filename).name == filename and filename.endswith(".raw"), "Unexpected output filename")
    reference, source = frozen_reference(returned, args.purpose, package, args.reference_raw_dir, args.reference_bundle)
    require(np.isfinite(reference).all() and np.all(np.any(reference != 0, axis=(1, 2, 3))),
            "Nonfinite reference or undefined relative error")
    out.mkdir(parents=True, exist_ok=False)
    view = out / "output-view"
    analysis_copy(returned / "output", view)
    binary_logs = snpe_diag_logs(view)
    require(any(row["name"] in ("SNPEDiag.log", "SNPEDiag_0.log") for row in binary_logs),
            "Missing original binary diagnostic")
    candidate = read_outputs(view, len(reference), filename, output["shape"], output["layout"])
    require(reference.shape == candidate.shape and np.isfinite(candidate).all(), "Invalid returned feature tensor")
    cfg = load_config(REPO / args.config)
    require(handoff["source"]["checkpoint_sha256"] == cfg["upstream"]["checkpoint_sha256"], "Checkpoint mismatch")
    limits = cfg["tolerances"]["rb5_cpu_vs_reference"]
    result = compare(reference, candidate, limits)
    for row, crop in zip(result["per_crop"], package["inputs"]):
        row["crop_id"] = crop["crop_id"]
    names = ["command.txt", "net_run.log", "net_run.exit", "diag.txt", "diag.exit", "dlc-check.log"]
    names.extend(name for name in ("model.sha256", "device.txt") if (returned / name).is_file())
    evidence = [{"file": name, "sha256": sha256_file(returned / name)} for name in names]
    execution = {
        "execution_kind": "synthetic-fixture" if args.fixture else "board", "device": args.device, "sdk_version": build, "conversion_sdk_version": build,
        "model_format": "dlc", "model_sha256": model_hash, "source_checkpoint_sha256": handoff["source"]["checkpoint_sha256"],
        "requested_backend": "CPU", "reported_backend": backend["actual_runtime"], "output_layout": output["layout"],
        "output_dtype": "<f4", "output_file": filename, "package_sha256": package["pinned"]["package_manifest_sha256"],
        "input_list_sha256": package["pinned"]["input_list_sha256"], "command": (returned / "command.txt").read_text().strip(),
        "evidence": evidence,
    }
    summary = {**result, "target": args.target, "purpose": args.purpose, "device": args.device,
               "n_crops": len(candidate), "reference": rel(source), "backend_verified": not args.fixture, "backend": backend,
               "diagnostic_logs": binary_logs, "execution": execution, "handoff_sha256": sha256_file(args.handoff), "layer_count": 67}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    verdict = "PASS" if result["pass"] else "FAIL"
    report = (f"# {args.target.upper()} float CPU {args.purpose} feature check\n\n"
              f"{verdict} on {len(candidate)} crops for {args.device}. All 67 layers reported CPU.\n\n"
              f"Evidence kind: {execution['execution_kind']}.\n\n"
              f"Frozen Mac reference: {rel(source)}. Output mapping: NHWC to NCHW.\n\n"
              f"Worst max_abs {result['overall']['max_abs']:.12g}, worst rel_l2 {result['checks']['rel_l2_per_crop']['worst']:.12g}.\n")
    (out / "summary.md").write_text(report)
    require(result["pass"], "Feature acceptance failed")
    if args.purpose == "formal":
        for name in names:
            shutil.copyfile(returned / name, view / name)
        (view / "execution.json").write_text(json.dumps(execution, indent=2) + "\n")
        import_outputs(args.reference_bundle, returned, view, out / "imported")
    print(report)
