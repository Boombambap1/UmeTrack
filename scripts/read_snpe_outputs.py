"""Read snpe-net-run outputs, convert to NCHW explicitly, and compare with ONNX reference features.

Output dims and layout are NOT assumed: pass --output-dims and --output-layout exactly as
snpe-dlc-info reports them. Result_<i> is matched to line i of input_list.txt, whose order must equal
the round-trip manifest written by write_snpe_inputs.py; reference features are then looked up by
crop_id, not by position. Compares against tolerances.board_cpu_vs_onnx (never changed here).

--purpose dev (default) uses Part B's regenerated development crops and is labelled "development only".
--purpose formal|smoke requires --canonical-inputs: a directory made by scripts/canonical_crops.py whose
raw inputs, input list and package manifest are re-verified against Part A's pinned sha256 values; crop
IDs then come from that verified package, and anything that does not verify is refused.
--reference-raw-dir (formal/smoke only) compares against Part A's own NCHW reference features instead of Part
B's ONNX features: every file is re-verified against expected_sha256 in the same pinned package manifest,
matched by crop_id in the verified order, and refused on any mismatch, missing/extra file or wrong size.

For a frozen CPU return use --target eb5 (or rb5) with --board-return. See docs/eb5-cpu.md.

Two separate verdicts:
  numeric_match    - every check within tolerance
  backend_verified - the ACTUAL runtime parsed from the snpe-net-run log equals the requested one
Overall PASS only if both are true. backend_verified needs POSITIVE evidence of the runtime that
executed: per-layer runtimes from --diag-log (snpe-diagview output) when given, else explicit runtime lines
in the snpe-net-run log. Request-only text (flags such as --use_gpu, echoed commands, "requested runtime")
is never evidence, and any fallback / unavailable / not supported / failed-to-create / error line makes it
false whatever else appears. The snpe-diagview per-layer format ("0: <layer> : <t> us : <RUNTIME>") was
confirmed on the conversion host's x86_64 log; it and the stdout patterns must be re-confirmed on the first RB5 log.
"""

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

from check_onnx_parity import compare
import canonical_crops
from common import REPO, crop_id, load_config, rel, sha256_file
from write_snpe_inputs import LAYOUTS, parse_dims

RUNTIMES = ("CPU", "GPU", "GPU_FLOAT16", "DSP", "AIP", "HTP")
_RT = "|".join(sorted(RUNTIMES, key=len, reverse=True))
# Positive evidence that a runtime EXECUTED. NOT yet confirmed against QAIRT 2.33.2 output: confirm and
# tighten on the first real board log. Every rule below can only fail toward backend_verified = false.
RUNTIME_PATTERNS = [
    re.compile(rf"\bruntime\s*(?:selected|used|in use)?\s*[:=]\s*({_RT})\b", re.I),
    re.compile(rf"\busing\s+(?:the\s+)?({_RT})\s+runtime\b", re.I),
    re.compile(rf"\b({_RT})\s+runtime\s+(?:selected|is used|in use)\b", re.I),
]
# Per-layer runtime in snpe-diagview text output of SNPEDiag.log (preferred evidence when given).
# Real format (QAIRT 2.33.2 snpe-diagview, under "Per-Layer Execution Times:"), confirmed on the conversion
# host's x86_64 log results/raw/conversion/host_dev/diag.txt; re-confirm on the first RB5 log:
#     "    0: _node_Conv_102 : 1919 us : CPU"
# The runtime must be the whole last field of the line. The earlier generic form is kept as a fallback.
# DSP-runtime form (QAIRT 2.33.2 snpe-diagview of an eb5-1 V66 DSP run, tests/part_b/fixtures/eb5_1_dsp_int8_diag.txt):
#     "    0: node_Conv_102:OpId_0 (us) : 0 us : DSP"
DIAG_LAYER_PATTERNS = [
    re.compile(rf"^\s*\d+:\s*\S+\s*:\s*\d+(?:\.\d+)?\s*us\s*:\s*({_RT})\s*$", re.I),
    re.compile(rf"^\s*\d+:\s*\S+:OpId_\d+\s*\(us\)\s*:\s*\d+(?:\.\d+)?\s*us\s*:\s*({_RT})\s*$", re.I),
    re.compile(rf"\blayer\b.*?\bruntime\s*[:=]?\s*({_RT})\b", re.I),
]
ROUTE_B_DSP_LAYER = re.compile(
    r"^\s*(\d+):\s*(\S+):OpId_(\d+)\s*\(us\)\s*:\s*\d+(?:\.\d+)?\s*us\s*:\s*(\S+)\s*$",
    re.I,
)
ROUTE_B_DSP_LAYER_IDS = list(range(67))
ROUTE_B_PD_NOTE = "DspTransport.createUnsignedPD unsigned PD or DSPRPC_GET_DSP_INFO not supported by DSP"
# Any of these anywhere in the evidence -> not verified, whatever else appears (deliberately broad).
NEGATIVE_PATTERN = re.compile(
    r"fall(?:ing|s)?[\s_-]*back|unavailable|not available|not supported|unsupported|"
    r"(?:failed|unable|could not|cannot)\s+(?:to\s+)?(?:create|initiali[sz]e|init|load|open|set\s*up|build)|"
    r"\berror\b",
    re.I,
)


def _request_only(line: str) -> bool:
    """Text that only states what was requested (flags, echoed commands, 'requested ...') is never evidence."""
    l = line.strip()
    return (
        "request" in l.lower()
        or "snpe-net-run" in l
        or l.startswith(("$", "+ ", ">", "#"))
        or re.search(r"(?:^|\s)--?[A-Za-z_]", l) is not None
    )


def parse_runtime(log_text):
    """Return (runtime, evidence_lines) from stdout text; runtime is None unless all evidence agrees."""
    found, evidence = set(), []
    for line in (log_text or "").splitlines():
        if _request_only(line):
            continue
        for pat in RUNTIME_PATTERNS:
            m = pat.search(line)
            if m:
                found.add(m.group(1).upper())
                evidence.append(line.strip())
                break
    return (found.pop() if len(found) == 1 else None), evidence


def parse_diag(diag_text):
    """Return (runtime, layer_lines) from per-layer diag output; None unless every layer names the same runtime."""
    found, evidence = set(), []
    for line in (diag_text or "").splitlines():
        if _request_only(line):
            continue
        for pat in DIAG_LAYER_PATTERNS:
            m = pat.search(line)
            if m:
                found.add(m.group(1).upper())
                evidence.append(line.strip())
                break
    return (found.pop() if len(found) == 1 else None), evidence


def negative_lines(*texts):
    return [l.strip() for t in texts for l in (t or "").splitlines() if NEGATIVE_PATTERN.search(l)]


def backend_check(run_log: Path, requested: str, diag_log: Path = None):
    """backend_verified only with positive evidence of the runtime that executed and no negative line."""
    out = {"backend_verified": False, "actual_runtime": None, "source": None, "evidence": [], "negative": []}
    log_text = run_log.read_text(errors="replace") if run_log is not None and run_log.exists() else None
    diag_text = diag_log.read_text(errors="replace") if diag_log is not None and diag_log.exists() else None
    if diag_log is not None and diag_text is None:
        return {**out, "reason": f"diag log {diag_log} not found"}
    if log_text is None and diag_text is None:
        return {**out, "reason": "no snpe-net-run log"}
    out["negative"] = negative_lines(log_text, diag_text)
    if diag_text is not None:
        runtime, evidence = parse_diag(diag_text)
        out.update(source="diag", evidence=evidence)
        if runtime is None:
            reason = "diag layers name different runtimes" if evidence else "no per-layer runtime in diag log"
            return {**out, "reason": reason}
    else:
        runtime, evidence = parse_runtime(log_text)
        out.update(source="stdout", evidence=evidence)
        if runtime is None:
            reason = "conflicting runtime lines in log" if evidence else "no execution-runtime line in log"
            return {**out, "reason": reason}
    out["actual_runtime"] = runtime
    if out["negative"]:
        return {**out, "reason": f"log reports fallback/unavailable/error: {out['negative'][0]!r}"}
    if runtime != requested.upper():
        return {**out, "reason": f"requested {requested.upper()}, {out['source']} says {runtime}"}
    return {**out, "backend_verified": True, "reason": f"{out['source']} runtime matches request"}


def route_b_dsp_check(run_log: Path, diag_log: Path):
    """Verify the pinned Route B graph's complete layer table before considering a PD note."""
    result = backend_check(run_log, "dsp", diag_log)
    result["pd_mode"] = "unverified"
    if not run_log.is_file() or diag_log is None or not diag_log.is_file():
        return {**result, "backend_verified": False, "reason": "Route B DSP requires runner and diagnostic logs"}

    diag_text = diag_log.read_text(errors="replace")
    header = "Per-Layer Execution Times:"
    _, _, table = diag_text.partition(header)
    rows = [ROUTE_B_DSP_LAYER.fullmatch(line) for line in table.splitlines() if line.strip(" -\t")]
    if (diag_text.count(header) != 1 or len(rows) != len(ROUTE_B_DSP_LAYER_IDS)
            or any(row is None for row in rows)
            or [int(row.group(1)) for row in rows] != ROUTE_B_DSP_LAYER_IDS
            or [int(row.group(3)) for row in rows] != ROUTE_B_DSP_LAYER_IDS
            or len({row.group(2) for row in rows}) != len(ROUTE_B_DSP_LAYER_IDS)):
        return {**result, "backend_verified": False, "actual_runtime": None,
                "reason": "Route B DSP layer table is incomplete, malformed, or has duplicate layer IDs or names"}
    if any(row.group(4).upper() != "DSP" for row in rows) or result["actual_runtime"] != "DSP":
        return {**result, "backend_verified": False, "reason": "Route B requires DSP evidence for every layer"}

    run_lines = [line.strip() for line in run_log.read_text(errors="replace").splitlines()]
    if result["negative"] == [ROUTE_B_PD_NOTE] and run_lines.count(ROUTE_B_PD_NOTE) == 1:
        result.update(backend_verified=True, negative=[], pd_note=ROUTE_B_PD_NOTE,
                      reason="complete Route B DSP layer table, exact PD-mode note recorded")
    return result


def to_nchw(arr: np.ndarray, layout: str) -> np.ndarray:
    if layout == "NCHW":
        return np.ascontiguousarray(arr)
    if layout == "NHWC":
        return np.ascontiguousarray(arr.transpose(0, 3, 1, 2))
    raise ValueError(f"unknown layout {layout}")


SNPE_DIAG_LOG = re.compile(r"^SNPEDiag[^/]*\.log$")


SNPE_DIAG_LINK = "SNPEDiag.log"
SNPE_DIAG_LINK_TARGET = re.compile(r"^SNPEDiag_[0-9]+\.log$")


def _diag_link_target(p: Path):
    """The ONE tolerated symlink: top-level 'SNPEDiag.log' -> relative same-folder regular 'SNPEDiag_<digits>.log'.

    snpe-net-run (x86_64 host and RB5 runner alike) writes SNPEDiag_0.log and links SNPEDiag.log to it.
    Returns the target name, or None for every other symlink: absolute or '..'/'/' targets, a missing target,
    a target not named SNPEDiag_<digits>.log, or a target that is itself a symlink (chain)."""
    if p.name != SNPE_DIAG_LINK or not p.is_symlink():
        return None
    target = os.readlink(p)
    if os.path.isabs(target) or "/" in target or "\\" in target or target in (".", ".."):
        return None
    if not SNPE_DIAG_LINK_TARGET.match(target):
        return None
    t = p.parent / target
    if t.is_symlink() or not t.is_file():
        return None
    return target


def snpe_diag_logs(outputs_dir: Path) -> list:
    """snpe-net-run's own SNPEDiag*.log files at the TOP LEVEL of the outputs dir.

    Tolerated: regular files named SNPEDiag*.log, plus exactly one symlink pattern, SNPEDiag.log ->
    SNPEDiag_<digits>.log (relative, same folder, regular-file target; see _diag_link_target). They are never
    read for the numeric checks and are recorded in the summary (name, sha256, and for the link its target and
    the target's sha256). Every other entry, including any other symlink, is refused by read_outputs."""
    if not outputs_dir.is_dir():
        return []
    out = []
    for p in sorted(outputs_dir.iterdir()):
        if not SNPE_DIAG_LOG.match(p.name):
            continue
        if p.is_symlink():
            target = _diag_link_target(p)
            if target is not None:
                out.append({"name": p.name, "symlink_to": target, "sha256": sha256_file(p.parent / target)})
        elif p.is_file():
            out.append({"name": p.name, "sha256": sha256_file(p)})
    return out


def read_outputs(outputs_dir: Path, n: int, output_file: str, dims, layout: str) -> np.ndarray:
    """Read Result_<i>/<output_file> for i in [0, n); return float32 [n, C, H, W].

    Rejects: a missing or extra Result_* directory, any other entry in the outputs dir or a Result dir,
    and any output whose byte size is not exactly prod(dims) * 4. The only tolerated extra entries are
    snpe-net-run's SNPEDiag*.log regular files at the top level and the SNPEDiag.log -> SNPEDiag_<digits>.log
    link (see snpe_diag_logs); they are not read here.
    """
    expected_bytes = int(np.prod(dims)) * 4
    want_dirs = {f"Result_{i}" for i in range(n)}
    have = {p.name for p in outputs_dir.iterdir()} if outputs_dir.is_dir() else set()
    have -= {d["name"] for d in snpe_diag_logs(outputs_dir)}
    if have != want_dirs:
        raise SystemExit(
            f"{outputs_dir}: expected exactly {sorted(want_dirs)}; missing {sorted(want_dirs - have)}, "
            f"unexpected {sorted(have - want_dirs)}"
        )
    feats = []
    for i in range(n):
        d = outputs_dir / f"Result_{i}"
        entries = sorted(p.name for p in d.iterdir())
        if entries != [output_file]:
            raise SystemExit(f"{d}: expected only {output_file}, found {entries}")
        path = d / output_file
        size = path.stat().st_size
        if size != expected_bytes:
            raise SystemExit(f"{path}: {size} bytes, expected exactly {expected_bytes} for float32 dims {dims}")
        raw = np.fromfile(path, dtype="<f4")
        feats.append(to_nchw(raw.reshape(dims), layout))
    return np.concatenate(feats).astype(np.float32)


def match_inputs(rt_rows, input_list: Path):
    """Check input_list.txt order equals the round-trip manifest; return crop_ids in Result_<i> order."""
    lines = [l for l in input_list.read_text().splitlines() if l.strip()]
    names = [Path(l).name for l in lines]
    want = [r["raw_file"] for r in sorted(rt_rows, key=lambda r: int(r["idx"]))]
    if [int(r["idx"]) for r in rt_rows] != list(range(len(rt_rows))):
        raise SystemExit("round-trip manifest idx column is not 0..n-1 in order")
    if names != want:
        raise SystemExit(f"{input_list}: order/content differs from the round-trip manifest")
    ids = [r["crop_id"] for r in rt_rows]
    if len(set(ids)) != len(ids) or not all(ids):
        raise SystemExit("round-trip manifest crop_ids are missing or not unique")
    return ids


def reference_rows(ref_manifest: Path, ids):
    """Map crop_ids to rows of the reference feature array via its crop manifest (crop_id column or derived)."""
    with ref_manifest.open() as f:
        by_id = {
            (r.get("crop_id") or crop_id(r["recording"], r["frame"], r["hand_idx"], r["cam_idx"])): int(r["row"])
            for r in csv.DictReader(f)
        }
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise SystemExit(f"crop_ids not in {ref_manifest}: {missing[:3]}")
    return [by_id[i] for i in ids]


def verdict_line(s: dict) -> str:
    if s["pass"]:
        return "PASS"
    return f"NOT PASS (numeric_match={s['numeric_match']}, backend_verified={s['backend_verified']})"


TARGETS = {
    "rb5": {"title": "D6 — RB5 vs ONNX Runtime encoder features", "who": "Board", "note": None},
    # eb5-tester-1, route B: our SNPE 2.33.2 aarch64-ubuntu-gcc9.4 runtime through a private focal glibc 2.31 loader
    # (docs/eb5-1-readiness.md). Used with --purpose smoke|formal and --reference-raw-dir (Part A's references).
    "eb5-1-route-b": {
        "title": "eb5-tester-1 CPU smoke via private glibc (route B) — snpe-net-run vs Part A's reference features",
        "who": "Board",
        "note": "eb5-tester-1 CPU smoke via private glibc (route B): SNPE 2.33.2 aarch64-ubuntu-gcc9.4 runtime started "
                "through a private Ubuntu focal glibc 2.31 loader on the board's glibc 2.27 image, Part A's frozen crops "
                "and reference features. Not the RB5 board.",
    },
    "conversion-host": {
        "title": "Development check on the conversion host — x86_64 snpe-net-run vs ONNX Runtime encoder features",
        "who": "Host",
        "note": "Development check on the conversion host, not the RB5 experiment: x86_64 host runtime, "
                "Part B development crops. Says nothing about RB5 CPU accuracy or timing.",
    },
}
# Conversion host on Part A's frozen crops vs Part A's reference features (--reference-raw-dir).
HOST_CANONICAL = {
    "title": "Smoke check on the conversion host (x86_64 CPU), not the RB5 experiment — snpe-net-run vs Part A's reference features",
    "who": "Host",
    "note": "Smoke check on the conversion host (x86_64 CPU), not the RB5 experiment: Part A's frozen crops and "
            "reference features, x86_64 host runtime. Says nothing about RB5 CPU accuracy or timing; the RB5 CPU run is Part A's.",
}


def target_info(target: str, purpose: str, runtime: str = "CPU") -> dict:
    if target == "eb5-1-route-b":
        label = {"formal": "formal set", "smoke": "smoke", "dev": "development check"}[purpose]
        t = dict(TARGETS[target])
        t["title"] = t["title"].replace("CPU smoke", f"{runtime.upper()} {label}")
        t["note"] = t["note"].replace("CPU smoke", f"{runtime.upper()} {label}")
        return t
    if target == "conversion-host" and purpose != "dev":
        t = dict(HOST_CANONICAL)
        if purpose == "formal":
            t["title"] = t["title"].replace("Smoke check", "Formal-set check")
            t["note"] = t["note"].replace("Smoke check", "Formal-set check")
        return t
    return TARGETS[target]


def _markdown(s: dict) -> str:
    c, o, b = s["checks"], s["overall"], s["backend"]
    t = target_info(s["target"], s["purpose"], s["requested_runtime"])
    lines = [
        f"# {t['title']}",
        "",
        *([f"**{t['note']}**", ""] if t["note"] else []),
        f"**Purpose: {s['purpose_label']}**",
        "",
        f"**Result: {verdict_line(s)}** on {s['n_crops']} crops.",
        "",
        f"- numeric_match: **{s['numeric_match']}** (tolerances `tolerances.{s['tolerance_key']}`, declared before this run, unchanged)",
        f"- backend_verified: **{s['backend_verified']}** — requested `{s['requested_runtime']}`, "
        f"actual from log `{b['actual_runtime']}` ({b['reason']})",
        *([f"- DSP process-domain mode: {b['pd_mode']}."] if "pd_mode" in b else []),
        *([f"- DSP process-domain note: `{b['pd_note']}`"] if b.get("pd_note") else []),
        "",
        "| Check | Limit | Measured (worst) | Within |",
        "| --- | --- | --- | --- |",
        f"| max_abs over all crops | {c['max_abs']['limit']:.1e} | {c['max_abs']['worst']:.3e} | {c['max_abs']['pass']} |",
        f"| rel_l2 per crop | {c['rel_l2_per_crop']['limit']:.1e} | {c['rel_l2_per_crop']['worst']:.3e} "
        f"(idx {o['worst_crop_rel_l2']['row']}) | {c['rel_l2_per_crop']['pass']} |",
        "",
        f"Overall: max_abs {o['max_abs']:.3e}, mean_abs (MAE) {o['mean_abs']:.3e}, RMSE {o['rmse']:.3e}, rel_l2 {o['rel_l2']:.3e}.",
        (f"Diagnostic, {t['who'].lower()} vs PyTorch: max_abs {s['vs_torch']['max_abs']:.3e}, rel_l2 {s['vs_torch']['rel_l2']:.3e}."
         if s["vs_torch"] else "No PyTorch diagnostic: Part B's PyTorch features come from regenerated crops, not Part A's frozen ones."),
        "",
        f"{t['who']} output: `{s['output_file']}` dims {s['output_dims']} layout {s['output_layout']} "
        "-> explicit transpose to NCHW [1,72,6,6]. Result_<i> matched to input_list line i, reference by crop_id.",
        (f"Reference: Part A's features `{s['reference']}` (NCHW), {len(s['reference_files'])} files, each sha256 verified "
         f"against the pinned package manifest (sha256 `{s['canonical']['package_manifest_sha256']}`, pinned by "
         f"`{s['canonical']['manifest']}`); matched by crop_id in the verified order."
         if s.get("reference_files") else f"Reference: `{s['reference']}` sha256 `{s['reference_sha256']}`."),
        f"Run log: `{s['run_log']}` sha256 `{s['run_log_sha256']}`.",
        "snpe-net-run SNPEDiag*.log in the outputs dir (tolerated, not used for numeric checks): "
        + ("; ".join((f"`{d['name']}` -> `{d['symlink_to']}` (target sha256 `{d['sha256']}`)" if d.get("symlink_to")
                      else f"`{d['name']}` sha256 `{d['sha256']}`") for d in s.get("snpe_diag_logs_in_outputs_dir") or []) or "none"),
        f"Runtime evidence (source: {b['source']}): " + ("; ".join(f"`{e}`" for e in b["evidence"][:5]) if b["evidence"] else "none"),
        "Negative lines: " + ("; ".join(f"`{e}`" for e in b["negative"][:5]) if b["negative"] else "none"),
        "",
        "## Per crop",
        "",
        "| idx | crop_id | reference row | max_abs | mean_abs (MAE) | RMSE | rel_l2 | within |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in s["per_crop"]:
        lines.append(
            f"| {r['row']} | `{r['crop_id']}` | {r['reference_row']} | {r['max_abs']:.3e} | {r['mean_abs']:.3e} "
            f"| {r['rmse']:.3e} | {r['rel_l2']:.3e} | {r['pass']} |"
        )
    return "\n".join(lines) + "\n"


def board_main():
    from board_return import validate

    ap = argparse.ArgumentParser(description="Validate a returned, frozen board CPU run and prepare formal replay.")
    ap.add_argument("--board-return", type=Path, required=True, help="returned case, including inputs, outputs and logs")
    ap.add_argument("--target", choices=["rb5", "eb5"], required=True)
    ap.add_argument("--device", required=True, help="observed device and OS description")
    ap.add_argument("--purpose", choices=["smoke", "formal"], required=True)
    ap.add_argument("--fixture", action="store_true", help="label a synthetic smoke test for offline verification")
    ap.add_argument("--handoff", type=Path, default=REPO / "results/conversion/handoff.json")
    ap.add_argument("--dlc", type=Path, required=True, help="local copy of the deployed float DLC")
    ap.add_argument("--reference-raw-dir", type=Path, help="verified NCHW files for the smoke case")
    ap.add_argument("--reference-bundle", type=Path, default=REPO / "artifacts/reference-bundle")
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--out-dir", required=True, help="fresh local analysis directory")
    try:
        validate(ap.parse_args())
    except (ValueError, OSError, KeyError, canonical_crops.CanonicalError) as exc:
        ap.exit(1, f"Board return refused: {exc}\n")


def main():
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--board-return")
    selector.add_argument("--target")
    selected, _ = selector.parse_known_args()
    if selected.board_return is not None or selected.target == "eb5":
        return board_main()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--outputs-dir", default="results/raw/board_cpu_d6/output")
    ap.add_argument("--output-file", default=None, help="raw file name inside Result_<i>/ (default <output name>.raw)")
    ap.add_argument("--output-dims", required=True, help="as reported by snpe-dlc-info, e.g. 1,6,6,72")
    ap.add_argument("--output-layout", required=True, choices=LAYOUTS)
    ap.add_argument("--input-list", default="artifacts/snpe_inputs/d6/input_list.txt", help="the list given to snpe-net-run")
    ap.add_argument("--roundtrip-manifest", default="manifests/crops_d6_roundtrip.csv")
    ap.add_argument("--reference-manifest", default="manifests/crops_d5.csv")
    ap.add_argument("--reference", default="artifacts/reference/onnx_features.npy")
    ap.add_argument("--torch-reference", default="artifacts/reference/torch_features.npy")
    ap.add_argument("--requested-runtime", default="cpu")
    ap.add_argument("--run-log", required=True, help="snpe-net-run log; the actual runtime is parsed from it")
    ap.add_argument("--diag-log", default=None, help="snpe-diagview text output of SNPEDiag.log (preferred runtime evidence)")
    ap.add_argument("--out-dir", default="results/board_cpu_d6")
    ap.add_argument("--features-out", default="artifacts/reference/board_cpu_d6_features.npy")
    ap.add_argument("--purpose", choices=["dev", "formal", "smoke"], default="dev")
    ap.add_argument("--target", choices=sorted(TARGETS), default="rb5",
                    help="where snpe-net-run ran; conversion-host labels the run a development check, not the RB5 experiment")
    ap.add_argument("--tolerance-key", default="board_cpu_vs_onnx", help="key under tolerances: in the config")
    ap.add_argument("--canonical-inputs", default=None, help="for formal/smoke: dir made by scripts/canonical_crops.py")
    ap.add_argument("--reference-raw-dir", default=None,
                    help="formal/smoke only: Part A's reference features (made by canonical_crops.py --references); "
                         "every file is re-verified against expected_sha256 in the pinned package manifest, matched by "
                         "crop_id in the verified order; replaces --reference/--reference-manifest/--torch-reference")
    args = ap.parse_args()
    if args.reference_raw_dir and args.purpose == "dev":
        raise SystemExit("--reference-raw-dir requires --purpose formal|smoke (Part A's verified frozen crops)")

    cfg = load_config(REPO / args.config)
    output_file = args.output_file or f"{cfg['encoder']['output']['name']}.raw"
    dims = parse_dims(args.output_dims)
    canonical = None
    if args.purpose == "dev":
        with (REPO / args.roundtrip_manifest).open() as f:
            rt_rows = list(csv.DictReader(f))
        ids = match_inputs(rt_rows, REPO / args.input_list)
        input_list = REPO / args.input_list
        purpose_label = "development only - Part B regenerated crops, not a formal comparison"
    else:
        if not args.canonical_inputs:
            raise SystemExit(f"--purpose {args.purpose} requires --canonical-inputs (Part A's verified frozen crops)")
        pkg = REPO / args.canonical_inputs
        try:
            canonical = canonical_crops.verify_extracted(pkg, args.purpose)
        except canonical_crops.CanonicalError as e:
            raise SystemExit(f"refusing --purpose {args.purpose}: {e}")
        input_list = pkg / "input_list.txt"
        ids = [r["crop_id"] for r in canonical["inputs"]]
        purpose_label = f"{args.purpose} - Part A frozen crops verified against {canonical['pinned']['manifest']}"
    board = read_outputs(REPO / args.outputs_dir, len(ids), output_file, dims, args.output_layout)
    out_shape = cfg["encoder"]["output"]["shape"]  # canonical NCHW [1, 72, 6, 6]
    ref_files = None
    if args.reference_raw_dir:
        ref_dir = REPO / args.reference_raw_dir
        try:
            ref_files = canonical_crops.verify_references(
                REPO / args.canonical_inputs, args.purpose, ref_dir, int(np.prod(out_shape)) * 4)
        except canonical_crops.CanonicalError as e:
            raise SystemExit(f"refusing reference features: {e}")
        if [r["crop_id"] for r in ref_files] != ids:
            raise SystemExit("reference crop_ids/order differ from the verified inputs")
        # Part A's files are NCHW (pinned expected_layout); read as such, no transpose.
        ref = np.concatenate([np.fromfile(ref_dir / r["file"], dtype="<f4").reshape(out_shape) for r in ref_files])
        ref_rows = [r["idx"] for r in ref_files]
    else:
        ref_rows = reference_rows(REPO / args.reference_manifest, ids)
        ref = np.load(REPO / args.reference)[ref_rows]
    want = [len(ids), *cfg["encoder"]["output"]["shape"][1:]]
    if list(board.shape) != want or list(ref.shape) != want:
        raise SystemExit(f"shape mismatch: board {list(board.shape)}, reference {list(ref.shape)}, want {want}")

    if args.tolerance_key not in cfg["tolerances"]:
        raise SystemExit(f"tolerances.{args.tolerance_key} is not declared in {args.config}; declare it before comparing")
    tol = cfg["tolerances"][args.tolerance_key]
    result = compare(ref, board, tol)
    vs_torch = None
    if ref_files is None:  # Part B's PyTorch features are for Part B's crops only
        torch_ref = np.load(REPO / args.torch_reference)[ref_rows].astype(np.float64)
        vs_torch = {
            "max_abs": float(np.abs(board - torch_ref).max()),
            "rel_l2": float(np.linalg.norm(board - torch_ref) / np.linalg.norm(torch_ref)),
        }
    run_log = REPO / args.run_log
    diag_log = REPO / args.diag_log if args.diag_log else None
    if args.target == "eb5-1-route-b" and args.requested_runtime.upper() == "DSP":
        backend = route_b_dsp_check(run_log, diag_log)
    else:
        backend = backend_check(run_log, args.requested_runtime, diag_log)
    target = target_info(args.target, args.purpose, args.requested_runtime)
    numeric_match = bool(result["pass"])
    summary = {
        "pass": numeric_match and backend["backend_verified"],
        "numeric_match": numeric_match,
        "backend_verified": backend["backend_verified"],
        "backend": backend,
        "n_crops": len(ids),
        "requested_runtime": args.requested_runtime.upper(),
        "output_file": output_file,
        "output_dims": dims,
        "output_layout": args.output_layout,
        "purpose": args.purpose,
        "purpose_label": purpose_label,
        "canonical": None if canonical is None else canonical["pinned"],
        "input_list": rel(input_list),
        "input_list_sha256": sha256_file(input_list),
        "reference": rel(REPO / (args.reference_raw_dir or args.reference)),
        "reference_sha256": None if ref_files else sha256_file(REPO / args.reference),
        "reference_files": ref_files,
        "snpe_diag_logs_in_outputs_dir": snpe_diag_logs(REPO / args.outputs_dir),
        "run_log": rel(run_log),
        "run_log_sha256": sha256_file(run_log) if run_log.exists() else None,
        "diag_log": rel(diag_log) if diag_log else None,
        "diag_log_sha256": sha256_file(diag_log) if diag_log and diag_log.exists() else None,
        "target": args.target,
        "target_note": target["note"],
        "tolerance_key": args.tolerance_key,
        "tolerances": tol,
        "vs_torch": vs_torch,
        **{k: v for k, v in result.items() if k != "pass"},
    }
    for r in summary["per_crop"]:
        r["crop_id"] = ids[r["row"]]
        r["reference_row"] = ref_rows[r["row"]]

    out_dir = REPO / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sj, sm = out_dir / "summary.json", out_dir / "summary.md"
    sj.write_text(json.dumps(summary, indent=2) + "\n")
    sm.write_text(_markdown(summary))
    feats = REPO / args.features_out
    feats.parent.mkdir(parents=True, exist_ok=True)
    np.save(feats, board)

    c, o = result["checks"], result["overall"]
    if target["note"]:
        print(f"[board] {target['note']}")
    print(f"[board] purpose: {purpose_label}")
    print(f"[board] {verdict_line(summary)}: {len(ids)} crops")
    print(f"[board] numeric_match {numeric_match}: max_abs worst {c['max_abs']['worst']:.3e} (limit {c['max_abs']['limit']:.1e}); "
          f"rel_l2 worst crop {c['rel_l2_per_crop']['worst']:.3e} (limit {c['rel_l2_per_crop']['limit']:.1e})")
    print(f"[board] backend_verified {backend['backend_verified']}: requested {summary['requested_runtime']}, "
          f"log {backend['actual_runtime']} ({backend['reason']})")
    print(f"[board] overall max_abs {o['max_abs']:.3e}, mean_abs {o['mean_abs']:.3e}, rmse {o['rmse']:.3e}, rel_l2 {o['rel_l2']:.3e}")
    for p in (sj, sm, feats):
        print(f"[board] wrote {rel(p)}  sha256 {sha256_file(p)}")
    sys.exit(0 if summary["pass"] else 1)


if __name__ == "__main__":
    main()
