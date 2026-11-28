"""ORT INT8 proxy, not SNPE/DSP — no pass/fail.

Statically quantizes artifacts/encoder.onnx with onnxruntime.quantization.quantize_static (QDQ format,
int8 activations and weights, per-channel weights, MinMax calibration) using ONLY the calibration
crops from make_calibration_set.py, then compares float ONNX vs INT8 ONNX features at batch 1 on the
ORT CPU provider on the 60 D5 dev crops and (with --smoke-dir) Part A's 7 frozen smoke crops, which are
loaded only after scripts/canonical_crops.verify_extracted re-checks them against the pinned chain.
Evaluation crops are never used for calibration (asserted by frame). Per crop it also reports mean
brightness and the fraction of pixels at 0 and at 255, and the Pearson/Spearman correlation of
rel_l2 and max_abs with each, to see whether INT8 error depends on brightness/saturation. This is a characterisation of how much INT8 rounding moves
the features, to set expectations before SNPE/DSP quantization (D8). It is not a DSP result and
has no tolerance or pass/fail; the SNPE quantizer and DSP arithmetic will differ.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static

from scipy import stats as sstats

from check_onnx_parity import preprocess
from common import REPO, load_config, rel, sha256_file

PIXEL_FEATURES = ("mean_brightness", "frac_0", "frac_255")
ERROR_METRICS = ("rel_l2", "max_abs")


def pixel_features(x_nchw01: np.ndarray) -> list:
    """Per crop: mean brightness on the 0-255 scale and fraction of pixels exactly at 0 / at 255."""
    out = []
    for c in x_nchw01:
        out.append({"mean_brightness": float(c.mean() * 255.0), "frac_0": float((c == 0.0).mean()),
                    "frac_255": float((c == 1.0).mean())})
    return out


def load_smoke(smoke_dir: Path):
    """Part A's 7 smoke crops, NHWC float32 raws, re-verified from the pinned chain every time."""
    from canonical_crops import verify_extracted

    v = verify_extracted(smoke_dir, "smoke")
    xs, ids = [], []
    for r in v["inputs"]:
        a = np.fromfile(smoke_dir / r["input_file"], dtype="<f4")
        if a.size != 96 * 96:
            raise SystemExit(f"{r['input_file']}: {a.size} floats, expected {96 * 96}")
        xs.append(a.reshape(1, 96, 96, 1).transpose(0, 3, 1, 2))  # explicit NHWC -> NCHW (C=1)
        ids.append(r["crop_id"])
    return np.ascontiguousarray(np.concatenate(xs)), ids, v


def correlations(per_crop: list) -> dict:
    out = {}
    for m in ERROR_METRICS:
        for f in PIXEL_FEATURES:
            a = np.array([r[m] for r in per_crop]); b = np.array([r[f] for r in per_crop])
            if np.ptp(b) == 0:
                out[f"{m}~{f}"] = {"pearson_r": None, "pearson_p": None, "spearman_rho": None, "spearman_p": None}
                continue
            pr, pp = sstats.pearsonr(a, b); sr, sp = sstats.spearmanr(a, b)
            out[f"{m}~{f}"] = {"pearson_r": float(pr), "pearson_p": float(pp), "spearman_rho": float(sr), "spearman_p": float(sp)}
    return out

LABEL = "ORT INT8 proxy, not SNPE/DSP — no pass/fail"


class CropReader(CalibrationDataReader):
    def __init__(self, x: np.ndarray, input_name: str):
        self._it = iter([{input_name: np.ascontiguousarray(x[i : i + 1])} for i in range(x.shape[0])])

    def get_next(self):
        return next(self._it, None)


def run(model_path: Path, x: np.ndarray, input_name: str, output_name: str) -> np.ndarray:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])
    assert sess.get_providers() == ["CPUExecutionProvider"], sess.get_providers()
    return np.concatenate(
        [sess.run([output_name], {input_name: np.ascontiguousarray(x[i : i + 1])})[0] for i in range(x.shape[0])]
    )


def metrics(ref: np.ndarray, cand: np.ndarray) -> dict:
    d = cand.astype(np.float64) - ref.astype(np.float64)
    return {
        "max_abs": float(np.abs(d).max()),
        "mean_abs": float(np.abs(d).mean()),
        "rmse": float(np.sqrt((d**2).mean())),
        "rel_l2": float(np.linalg.norm(d) / np.linalg.norm(ref.astype(np.float64))),
    }


def markdown(s: dict) -> str:
    o, fr = s["overall"], s["float_feature_range"]
    lines = [
        f"# {LABEL}",
        "",
        f"Float ONNX vs ONNX Runtime static INT8 (QDQ) encoder features on {s['n_eval_crops']} evaluation crops "
        f"({', '.join(f'{k}: {v}' for k, v in s['eval_sets'].items())}). Characterisation only: "
        "no tolerance, no pass/fail. The SNPE quantizer and Hexagon DSP arithmetic are different, so these numbers "
        "do not predict the D8 DSP result exactly.",
        "",
        "## Setup",
        "",
        f"- Float model: `{s['float_model']}` sha256 `{s['float_model_sha256']}`",
        f"- INT8 model (not in git): `{s['int8_model']}` sha256 `{s['int8_model_sha256']}`",
        f"- Quantization: onnxruntime {s['onnxruntime']} `quantize_static`, {s['quant']['format']}, activations "
        f"{s['quant']['activation_type']}, weights {s['quant']['weight_type']}, per_channel={s['quant']['per_channel']}, "
        f"calibration {s['quant']['calibrate_method']}",
        f"- Calibration: {s['calibration']['n_crops']} crops from `{s['calibration']['manifest']}` (training users "
        f"{', '.join(s['calibration']['users'])}; no overlap with evaluation), crops sha256 `{s['calibration']['crops_sha256']}`",
        f"- Evaluation: {s['n_eval_crops']} crops, batch 1, ORT CPU provider, 1 thread. D5 dev crops `{s['eval_crops']}` "
        f"sha256 `{s['eval_crops_sha256']}`" + (f"; Part A smoke crops from `{s['smoke']['dir']}`, verified against the "
        f"pinned chain (package manifest `{s['smoke']['package_manifest']}`)" if s.get("smoke") else ""),
        f"- Quantized graph: {s['int8_ops']}",
        "",
        "## Overall",
        "",
        "| max_abs | mean_abs (MAE) | RMSE | rel_l2 |",
        "| --- | --- | --- | --- |",
        f"| {o['max_abs']:.4e} | {o['mean_abs']:.4e} | {o['rmse']:.4e} | {o['rel_l2']:.4e} |",
        "",
        f"Float feature range: min {fr['min']:.4f}, max {fr['max']:.4f}, mean {fr['mean']:.4f}, std {fr['std']:.4f} "
        f"(span {fr['max'] - fr['min']:.4f}). Worst max_abs is {o['max_abs'] / (fr['max'] - fr['min']):.2%} of the span.",
        "",
        "Per-crop spread: "
        + ", ".join(f"{k} median {v['median']:.3e} / worst {v['worst']:.3e}" for k, v in s["per_crop_stats"].items()),
        "",
        "## Per crop",
        "",
        "| set | row | crop_id | max_abs | mean_abs (MAE) | RMSE | rel_l2 | mean brightness | frac at 0 | frac at 255 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in s["per_crop"]:
        lines.append(f"| {r['set']} | {r['row']} | `{r['crop_id']}` | {r['max_abs']:.3e} | {r['mean_abs']:.3e} | {r['rmse']:.3e} | "
                     f"{r['rel_l2']:.3e} | {r['mean_brightness']:.1f} | {r['frac_0']:.4f} | {r['frac_255']:.4f} |")
    lines += ["", f"## Error vs brightness / saturation ({s['n_eval_crops']} crops)", "",
              "| pair | Pearson r (p) | Spearman rho (p) |", "| --- | --- | --- |"]
    for k, c in s["correlations"].items():
        lines.append(f"| {k} | " + ("n/a (constant)" if c["pearson_r"] is None else
                     f"{c['pearson_r']:+.3f} ({c['pearson_p']:.2g}) | {c['spearman_rho']:+.3f} ({c['spearman_p']:.2g})") + " |")
    for name, o in s["overall_by_set"].items():
        lines.insert(lines.index("## Per crop") - 1, f"- {name}: max_abs {o['max_abs']:.4e}, rel_l2 {o['rel_l2']:.4e}, "
                     f"worst per-crop rel_l2 {o['worst_rel_l2']:.4e}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--onnx", default="artifacts/encoder.onnx")
    ap.add_argument("--calib-crops", default="artifacts/calibration/crops_uint8.npy")
    ap.add_argument("--calib-manifest", default="manifests/calibration.csv")
    ap.add_argument("--eval-crops", default="artifacts/crops/crops_uint8.npy")
    ap.add_argument("--eval-manifest", default="manifests/crops_d5.csv")
    ap.add_argument("--smoke-dir", default="artifacts/canonical/smoke-2026-11-21",
                    help="extracted Part A smoke package (evaluation only); '' to skip")
    ap.add_argument("--int8-out", default="artifacts/int8_preview/encoder_int8_qdq.onnx")
    ap.add_argument("--out-dir", default="results/int8_preview")
    ap.add_argument("--per-tensor", action="store_true",
                    help="per-tensor weights (SNPE snpe-dlc-quantize default) instead of per-channel")
    args = ap.parse_args()

    from common import crop_id

    cfg = load_config(REPO / args.config)
    enc = cfg["encoder"]
    in_name, out_name = enc["input"]["name"], enc["output"]["name"]
    float_model = REPO / args.onnx

    with (REPO / args.calib_manifest).open() as f:
        calib_rows = list(csv.DictReader(f))
    calib = np.load(REPO / args.calib_crops)
    if calib.shape[0] != len(calib_rows):
        raise SystemExit("calibration crops and manifest disagree on N")
    with (REPO / args.eval_manifest).open() as f:
        eval_rows = list(csv.DictReader(f))
    eval_crops = np.load(REPO / args.eval_crops)
    eval_ids = [crop_id(r["recording"], r["frame"], r["hand_idx"], r["cam_idx"]) for r in eval_rows]
    smoke = None
    if args.smoke_dir:
        sx, sids, sv = load_smoke(REPO / args.smoke_dir)
        smoke = {"dir": args.smoke_dir, "package_manifest": sv["package_manifest"], "crop_ids": sids}
    calib_frames = {r["crop_id"].rsplit(":", 2)[0] for r in calib_rows}
    eval_frames = {i.rsplit(":", 2)[0] for i in eval_ids + (smoke["crop_ids"] if smoke else [])}
    if calib_frames & eval_frames:
        raise SystemExit("calibration crops overlap evaluation crops")

    int8_model = REPO / args.int8_out
    int8_model.parent.mkdir(parents=True, exist_ok=True)
    quant = {
        "format": "QDQ",
        "activation_type": "QInt8",
        "weight_type": "QInt8",
        "per_channel": not args.per_tensor,
        "calibrate_method": "MinMax",
    }
    quantize_static(
        str(float_model),
        str(int8_model),
        CropReader(preprocess(calib), in_name),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=not args.per_tensor,
        calibrate_method=CalibrationMethod.MinMax,
    )
    ops = {}
    for n in onnx.load(str(int8_model)).graph.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1

    x = preprocess(eval_crops)
    sets = ["dev"] * x.shape[0]
    ids = list(eval_ids)
    if smoke:
        x = np.ascontiguousarray(np.concatenate([x, sx]))
        sets += ["smoke"] * sx.shape[0]
        ids += smoke["crop_ids"]
    f32 = run(float_model, x, in_name, out_name)
    i8 = run(int8_model, x, in_name, out_name)
    if f32.shape != i8.shape or f32.shape[1:] != tuple(enc["output"]["shape"][1:]):
        raise SystemExit(f"shape mismatch {f32.shape} vs {i8.shape}")

    pix = pixel_features(x)
    per_crop = [{"set": sets[i], "row": i if sets[i] == "dev" else i - sets.index("smoke"), "crop_id": ids[i],
                 **metrics(f32[i], i8[i]), **pix[i]} for i in range(x.shape[0])]
    overall_by_set = {}
    for name in dict.fromkeys(sets):
        m = np.array([sv_ == name for sv_ in sets])
        overall_by_set[name] = {**metrics(f32[m], i8[m]), "worst_rel_l2": float(max(r["rel_l2"] for r in per_crop if r["set"] == name))}
    summary = {
        "label": LABEL,
        "pass_fail": None,
        "onnxruntime": ort.__version__,
        "float_model": rel(float_model),
        "float_model_sha256": sha256_file(float_model),
        "int8_model": rel(int8_model),
        "int8_model_sha256": sha256_file(int8_model),
        "int8_ops": ", ".join(f"{k} {v}" for k, v in sorted(ops.items())),
        "quant": quant,
        "calibration": {
            "manifest": args.calib_manifest,
            "n_crops": int(calib.shape[0]),
            "users": sorted({Path(r["recording"]).parts[-2] for r in calib_rows}),
            "crops_sha256": sha256_file(REPO / args.calib_crops),
        },
        "eval_crops": args.eval_crops,
        "eval_crops_sha256": sha256_file(REPO / args.eval_crops),
        "n_eval_crops": int(x.shape[0]),
        "eval_sets": {k: sets.count(k) for k in dict.fromkeys(sets)},
        "smoke": smoke,
        "overall": metrics(f32, i8),
        "overall_by_set": overall_by_set,
        "correlations": correlations(per_crop),
        "float_feature_range": {
            "min": float(f32.min()), "max": float(f32.max()), "mean": float(f32.mean()), "std": float(f32.std()),
        },
        "per_crop_stats": {
            k: {"median": float(np.median([r[k] for r in per_crop])), "worst": float(max(r[k] for r in per_crop))}
            for k in ("max_abs", "mean_abs", "rmse", "rel_l2")
        },
        "per_crop": per_crop,
    }
    out_dir = REPO / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sm = out_dir / "summary.md"
    sm.write_text(markdown(summary))
    sj = int8_model.parent / "summary.json"
    sj.write_text(json.dumps(summary, indent=2) + "\n")

    o = summary["overall"]
    print(f"[int8] {LABEL}")
    print(f"[int8] overall max_abs {o['max_abs']:.4e}, mean_abs {o['mean_abs']:.4e}, rmse {o['rmse']:.4e}, rel_l2 {o['rel_l2']:.4e}")
    print(f"[int8] float range [{summary['float_feature_range']['min']:.4f}, {summary['float_feature_range']['max']:.4f}]")
    print(f"[int8] per crop: {summary['per_crop_stats']}")
    print(f"[int8] quantized ops: {summary['int8_ops']}")
    for k, v in overall_by_set.items():
        print(f"[int8] {k}: max_abs {v['max_abs']:.4e} rel_l2 {v['rel_l2']:.4e} worst per-crop rel_l2 {v['worst_rel_l2']:.4e}")
    for k, c in summary["correlations"].items():
        print(f"[int8] corr {k}: pearson {c['pearson_r']}, spearman {c['spearman_rho']}")
    for p in (int8_model, sm, sj):
        print(f"[int8] wrote {rel(p)}  sha256 {sha256_file(p)}")


if __name__ == "__main__":
    main()
