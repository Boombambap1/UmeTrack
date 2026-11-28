"""INT8 host sanity check: read snpe-net-run outputs of encoder_int8.dlc on the x86_64 conversion-host CPU.

"Host sanity check, NOT a DSP accuracy estimate." Checks only what configs/experiment.yaml
tolerances.int8_host_sanity declares (exit 0, one output file per Result_<i>, its byte size, finite values,
CPU backend verified from snpe-diagview per-layer runtimes, and for --mode fxp positive evidence of CPU
fixed-point mode). It first records the ACTUAL byte size of every output file, so a native uint8 output
(2,592 bytes) is reported as such instead of being silently misread. Feature differences vs the float ONNX
reference (explicit NHWC -> NCHW) are diagnostics only: no limit, no pass/fail.

Modes: dequant = default CPU runtime (dequantizes the parameters, float math);
       fxp     = snpe-net-run --enable_cpu_fxp (CPU fixed-point execution).
"""

import argparse
import csv
import json
import re

import numpy as np

from common import REPO, load_config, rel, sha256_file
from read_snpe_outputs import (
    NEGATIVE_PATTERN, backend_check, match_inputs, read_outputs, reference_rows, snpe_diag_logs,
)

LABEL = "host sanity check, NOT a DSP accuracy estimate"
FXP_MODE = r"(?:fixed[ _-]?point|fxp)"
FXP_MENTION = re.compile(rf"\b{FXP_MODE}\b", re.I)
FXP_NEGATIVE = re.compile(
    r"\b(?:disabled?|off|not|never|no|inactive|false|unsupported|unavailable|failed|cannot|unable)\b"
    r"|[:=]\s*0\s*[.!]?$",
    re.I,
)
FXP_EXECUTION = re.compile(
    rf"(?:\[(?:INFO|DEBUG)\]\s*|(?:INFO|DEBUG):\s*)?"
    rf"(?:"
    rf"(?:CPU\s+)?{FXP_MODE}\s+(?:execution|inference)\s+(?:has\s+)?(?:completed|ran)(?: successfully)?"
    rf"|(?:CPU\s+)?(?:executed|ran)(?:\s+inference)?\s+(?:using|in|with)\s+"
    rf"(?:CPU\s+)?{FXP_MODE}(?:\s+(?:mode|arithmetic))?"
    rf")",
    re.I,
)


def fixed_point_evidence(*logs):
    """Require an execution statement and reject contradictory runtime evidence."""
    positive, negative = [], []
    for log in logs:
        for raw in log.splitlines():
            line = raw.strip()
            if NEGATIVE_PATTERN.search(line) or (FXP_MENTION.search(line) and FXP_NEGATIVE.search(line)):
                negative.append(line)
            elif FXP_EXECUTION.fullmatch(line.rstrip(".!")):
                positive.append(line)
    return {"evidence_lines": positive[:20], "negative_lines": negative[:20],
            "confirmed": bool(positive) and not negative}


def metrics(ref, cand):
    d = cand.astype(np.float64) - ref.astype(np.float64)
    return {"max_abs": float(np.abs(d).max()), "mean_abs": float(np.abs(d).mean()),
            "rmse": float(np.sqrt((d ** 2).mean())), "rel_l2": float(np.linalg.norm(d) / np.linalg.norm(ref))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--run-dir", required=True, help="dir with output/, net_run.log, net_run.exit, diag.txt")
    ap.add_argument("--mode", required=True, choices=["dequant", "fxp"])
    ap.add_argument("--output-file", default="features.raw")
    ap.add_argument("--output-dims", required=True, help="as reported by snpe-dlc-info, e.g. 1,6,6,72")
    ap.add_argument("--output-layout", required=True, choices=["NCHW", "NHWC"])
    ap.add_argument("--input-list", default="artifacts/snpe_inputs/d6_host_dev/input_list.txt")
    ap.add_argument("--roundtrip-manifest", default="manifests/crops_d6_host_dev_roundtrip.csv")
    ap.add_argument("--reference-manifest", default="manifests/crops_d5.csv")
    ap.add_argument("--reference", default="artifacts/reference/onnx_features.npy")
    ap.add_argument("--out-dir", default=None, help="default results/int8/host_sanity/<mode>")
    args = ap.parse_args()

    cfg = load_config(REPO / args.config)
    if "int8_host_sanity" not in cfg["tolerances"]:
        raise SystemExit("tolerances.int8_host_sanity is not declared; declare it before reading")
    run = REPO / args.run_dir
    dims = [int(d) for d in args.output_dims.split(",")]
    float_bytes = int(np.prod(dims)) * 4

    exit_text = (run / "net_run.exit").read_text().strip() if (run / "net_run.exit").exists() else "missing"
    with (REPO / args.roundtrip_manifest).open() as f:
        rt = list(csv.DictReader(f))
    ids = match_inputs(rt, REPO / args.input_list)
    sizes = {}
    for i in range(len(ids)):
        d = run / "output" / f"Result_{i}"
        sizes[f"Result_{i}"] = {p.name: p.stat().st_size for p in sorted(d.iterdir())} if d.is_dir() else None

    checks = {"exit_0": exit_text == "exit=0"}
    size_set = {s for v in sizes.values() if v for s in v.values()}
    checks["one_float32_output_per_result"] = all(v and list(v) == [args.output_file] and v[args.output_file] == float_bytes
                                                  for v in sizes.values())
    feats = None
    if checks["one_float32_output_per_result"]:
        feats = read_outputs(run / "output", len(ids), args.output_file, dims, args.output_layout)  # strict, NHWC->NCHW
        checks["finite"] = bool(np.isfinite(feats).all())
    else:
        checks["finite"] = False
    bk = backend_check(run / "net_run.log", "cpu", run / "diag.txt")
    checks["backend_verified_cpu"] = bk["backend_verified"]
    fxp = None
    if args.mode == "fxp":
        log_path = run / "net_run.log"
        log = log_path.read_text(errors="replace") if log_path.exists() else ""
        diag = (run / "diag.txt").read_text(errors="replace") if (run / "diag.txt").exists() else ""
        fxp = fixed_point_evidence(log, diag)
        checks["fxp_confirmed"] = fxp["confirmed"]

    diag = None
    if feats is not None:
        ref = np.load(REPO / args.reference)[reference_rows(REPO / args.reference_manifest, ids)]
        per = [{"idx": i, "crop_id": c, **metrics(ref[i], feats[i])} for i, c in enumerate(ids)]
        diag = {"overall": metrics(ref, feats), "per_crop": per,
                "worst_rel_l2": max(p["rel_l2"] for p in per), "reference": args.reference,
                "reference_sha256": sha256_file(REPO / args.reference)}

    passed = all(checks.values())
    summary = {"label": LABEL, "mode": args.mode, "tolerance_key": "int8_host_sanity",
               "criteria": cfg["tolerances"]["int8_host_sanity"], "checks": checks, "sanity_pass": passed,
               "output_file_sizes_bytes": sizes, "distinct_output_sizes": sorted(size_set),
               "float32_expected_bytes": float_bytes, "native_uint8_would_be_bytes": int(np.prod(dims)),
               "snpe_diag_logs_in_outputs_dir": snpe_diag_logs(run / "output"),
               "net_run_exit": exit_text, "backend": bk, "fxp": fxp, "diagnostics_vs_float_onnx": diag,
               "raw_sha256": {rel(p): sha256_file(p) for p in sorted(run.rglob("*")) if p.is_file()}}
    out = REPO / (args.out_dir or f"results/int8/host_sanity/{args.mode}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = [f"# INT8 {args.mode}: {LABEL}", "",
             f"- Sanity checks (`tolerances.int8_host_sanity`, declared before the run): **{'PASS' if passed else 'FAIL'}**",
             *[f"  - {k}: {v}" for k, v in checks.items()],
             f"- Output file sizes: {sorted(size_set)} bytes (float32 NHWC {dims} = {float_bytes}; native uint8 would be {int(np.prod(dims))})",
             f"- Backend: actual {bk['actual_runtime']} from {bk['source']}; {bk['reason']}",
             "- snpe-net-run diag logs in output/ (tolerated, not read for numbers): "
             + ("; ".join((f"`{d['name']}` -> `{d['symlink_to']}` (target sha256 `{d['sha256']}`)" if d.get("symlink_to")
                           else f"`{d['name']}` sha256 `{d['sha256']}`") for d in summary["snpe_diag_logs_in_outputs_dir"]) or "none")]
    if fxp is not None:
        lines.append(f"- CPU fixed-point evidence: {'confirmed' if fxp['confirmed'] else 'NOT confirmed'}")
        for label, key in (("Execution", "evidence_lines"), ("Contradiction", "negative_lines")):
            if fxp[key]:
                lines.append(f"  - {label}: `{fxp[key][0]}`")
    if diag:
        o = diag["overall"]
        lines += ["", "## Diagnostics vs float ONNX (no limit, no pass/fail; NOT a DSP accuracy estimate)", "",
                  f"Overall max_abs {o['max_abs']:.3e}, rel_l2 {o['rel_l2']:.3e}, MAE {o['mean_abs']:.3e}, RMSE {o['rmse']:.3e}; "
                  f"worst per-crop rel_l2 {diag['worst_rel_l2']:.3e}.", "",
                  "| idx | crop_id | max_abs | rel_l2 | MAE | RMSE |", "| --- | --- | --- | --- | --- | --- |"]
        lines += [f"| {p['idx']} | `{p['crop_id']}` | {p['max_abs']:.3e} | {p['rel_l2']:.3e} | {p['mean_abs']:.3e} | {p['rmse']:.3e} |"
                  for p in diag["per_crop"]]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"[sanity] {args.mode}: {LABEL}")
    print(f"[sanity] checks {checks} -> {'PASS' if passed else 'FAIL'}; output sizes {sorted(size_set)} bytes")
    if diag:
        print(f"[sanity] diagnostics vs ONNX: max_abs {diag['overall']['max_abs']:.3e}, rel_l2 {diag['overall']['rel_l2']:.3e}, "
              f"worst crop rel_l2 {diag['worst_rel_l2']:.3e}")
    for p in ("summary.json", "summary.md"):
        print(f"[sanity] wrote {rel(out / p)}  sha256 {sha256_file(out / p)}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
