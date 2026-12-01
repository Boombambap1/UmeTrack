"""Write float32 .raw input files + input_list.txt for snpe-net-run from selected D5 crops.

Preprocessing follows the encoder contract (uint8 / 255 -> float32 [1,1,96,96] NCHW). The raw
layout is NOT assumed: pass --input-layout and --input-dims exactly as snpe-dlc-info reports them.
For C=1, NHWC [1,96,96,1] and NCHW [1,1,96,96] have identical bytes, but the transpose is still
done explicitly so the code stays correct if the reported layout ever differs.

DEVELOPMENT OR CALIBRATION ONLY. These inputs are regenerated from Part B's own crops. Formal and smoke
comparisons must use Part A's frozen raw files as-is: verify and extract them with
scripts/canonical_crops.py.

--purpose calibration writes EVERY row of the INT8 calibration set (manifests/calibration.csv, all rows
must say purpose=calibration) for snpe-dlc-quantize --input_list, and records the input list's sha256
and each raw file's sha256 in manifests/calibration_raw.sha256 (shasum format).
The published array and CSV are verified against manifests/hashes.txt before writing. Calibration
variants need a separate CSV, --hashes record pinning both files, and --calibration-hashes output.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from check_onnx_parity import preprocess
from common import REPO, crop_id, load_config, rel, sha256_file, update_hashes

LAYOUTS = ("NCHW", "NHWC")
PUBLISHED_HASHES = "manifests/hashes.txt"
PUBLISHED_CALIBRATION_RAWS = "manifests/calibration_raw.sha256"
CALIBRATION_DEFAULTS = {
    "crops": "artifacts/calibration/crops_uint8.npy",
    "crop_manifest": "manifests/calibration.csv",
    "out_dir": "artifacts/snpe_inputs/calibration",
}


def parse_dims(s: str):
    return [int(d) for d in s.replace("x", ",").split(",") if d.strip()]


def to_layout(x_nchw: np.ndarray, layout: str) -> np.ndarray:
    """[N,C,H,W] float32 -> the requested layout, C-contiguous."""
    if layout == "NCHW":
        return np.ascontiguousarray(x_nchw)
    if layout == "NHWC":
        return np.ascontiguousarray(x_nchw.transpose(0, 2, 3, 1))
    raise ValueError(f"unknown layout {layout}")


def select_rows(n_total: int, n: int):
    """Deterministic, evenly spaced rows across the crop set (covers both hands and several frames)."""
    return sorted({int(round(v)) for v in np.linspace(0, n_total - 1, n)})


def write_inputs(crops_uint8, rows, layout, dims, out_dir: Path, board_prefix: str):
    """Write one raw per row and input_list.txt. Returns list of (raw_path, row)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    lines = []
    for i, row in enumerate(rows):
        x = preprocess(crops_uint8[row : row + 1])  # [1,1,96,96] NCHW float32
        arr = to_layout(x, layout)
        if list(arr.shape) != list(dims):
            raise SystemExit(f"row {row}: {layout} shape {list(arr.shape)} != --input-dims {dims}")
        name = f"crop_{i:03d}_row{row:04d}.raw"
        path = out_dir / name
        arr.astype("<f4", copy=False).tofile(path)
        assert path.stat().st_size == arr.size * 4
        written.append((path, row))
        lines.append(f"{board_prefix.rstrip('/')}/{name}" if board_prefix else name)
    (out_dir / "input_list.txt").write_text("\n".join(lines) + "\n")
    return written


def read_hashes(path: Path) -> dict[str, str]:
    hashes = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        if name in hashes:
            raise SystemExit(f"Duplicate hash for {name} in {rel(path)}")
        hashes[name] = digest
    return hashes


def verify_calibration(args):
    manifest = REPO / args.crop_manifest
    crops = REPO / args.crops
    manifest_sha = sha256_file(manifest)
    published = read_hashes(REPO / PUBLISHED_HASHES)
    canonical = CALIBRATION_DEFAULTS["crop_manifest"]
    if rel(manifest) == canonical or manifest_sha == published[canonical]:
        pins = published
        manifest_key = canonical
        crops_key = CALIBRATION_DEFAULTS["crops"]
    else:
        registry = REPO / args.hashes
        if rel(registry) == PUBLISHED_HASHES or rel(REPO / args.calibration_hashes) == PUBLISHED_CALIBRATION_RAWS:
            raise SystemExit("Calibration variants need their own manifest, --hashes record and --calibration-hashes output")
        pins = read_hashes(registry)
        manifest_key = rel(manifest)
        crops_key = rel(crops)

    if pins.get(manifest_key) != manifest_sha:
        raise SystemExit(f"Calibration manifest SHA256 missing or mismatch: {rel(manifest)}")
    crops_sha = sha256_file(crops)
    if pins.get(crops_key) != crops_sha:
        raise SystemExit(f"Calibration crop array SHA256 missing or mismatch: {rel(crops)}")
    return manifest_sha, crops_sha


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--crops", default=None, help="default: D5 dev crops, or the calibration crops")
    ap.add_argument("--crop-manifest", default=None, help="default: manifests/crops_d5.csv or manifests/calibration.csv")
    ap.add_argument("--input-layout", required=True, choices=LAYOUTS, help="as reported by snpe-dlc-info")
    ap.add_argument("--input-dims", required=True, help="as reported by snpe-dlc-info, e.g. 1,96,96,1")
    ap.add_argument("--n", type=int, default=8, help="number of crops (evenly spaced rows)")
    ap.add_argument("--rows", default=None, help="explicit comma-separated manifest rows (overrides --n)")
    ap.add_argument("--out-dir", default=None, help="default: artifacts/snpe_inputs/d6 or .../calibration")
    ap.add_argument("--board-prefix", default="inputs", help="path prefix used in input_list.txt on the board")
    ap.add_argument("--roundtrip-manifest", default="manifests/crops_d6_roundtrip.csv")
    ap.add_argument("--hashes", default=PUBLISHED_HASHES)
    ap.add_argument("--calibration-hashes", default=PUBLISHED_CALIBRATION_RAWS)
    ap.add_argument("--purpose", choices=["dev", "calibration", "formal", "smoke"], default="dev")
    args = ap.parse_args()
    if args.purpose in ("formal", "smoke"):
        raise SystemExit(
            f"refusing --purpose {args.purpose}: formal/smoke inputs are Part A's frozen raw files, never "
            "regenerated. Verify and extract them with scripts/canonical_crops.py --set "
            f"{args.purpose} --archive <zip> --out-dir <new dir>"
        )

    calibration = args.purpose == "calibration"
    if calibration and (args.rows or args.n != ap.get_default("n")):
        raise SystemExit("--purpose calibration writes every calibration row; --rows/--n are not allowed")
    defaults = CALIBRATION_DEFAULTS if calibration else {
        "crops": "artifacts/crops/crops_uint8.npy", "crop_manifest": "manifests/crops_d5.csv",
        "out_dir": "artifacts/snpe_inputs/d6"}
    for k, v in defaults.items():
        if getattr(args, k) is None:
            setattr(args, k, v)

    cfg = load_config(REPO / args.config)
    if calibration:
        manifest_sha, crops_sha = verify_calibration(args)
    crops = np.load(REPO / args.crops)
    with (REPO / args.crop_manifest).open() as f:
        manifest = {int(r["row"]): r for r in csv.DictReader(f)}
    if len(manifest) != crops.shape[0]:
        raise SystemExit("crop manifest and crops array disagree on N")

    if calibration:
        bad = sorted(r for r, m in manifest.items() if m.get("purpose") != "calibration")
        if bad:
            raise SystemExit(f"--purpose calibration: manifest rows {bad[:5]} are not purpose=calibration")
        rows = sorted(manifest)
        if rows != list(range(crops.shape[0])):
            raise SystemExit("calibration manifest rows must be 0..N-1")
    else:
        rows = [int(r) for r in args.rows.split(",")] if args.rows else select_rows(crops.shape[0], args.n)
    dims = parse_dims(args.input_dims)
    out_dir = REPO / args.out_dir
    if calibration and out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{rel(out_dir)} is not empty; calibration inputs are written into a new directory")
    written = write_inputs(crops, rows, args.input_layout, dims, out_dir, args.board_prefix)
    input_list = out_dir / "input_list.txt"

    if calibration:
        cal = REPO / args.calibration_hashes
        entries = [(sha256_file(input_list), "input_list.txt")]
        entries += [(sha256_file(path), f"{args.board_prefix.rstrip('/')}/{path.name}" if args.board_prefix else path.name)
                    for path, _ in written]
        cal.write_text("".join(f"{d}  {n}\n" for d, n in entries))
        meta = {
            "purpose": "INT8 calibration only (snpe-dlc-quantize --input_list); never evaluation",
            "input_name": cfg["encoder"]["input"]["name"],
            "input_layout": args.input_layout,
            "input_dims": dims,
            "dtype": "float32 little-endian",
            "preprocessing": "uint8 / 255 -> float32, NCHW [1,1,96,96], then explicit transpose to input_layout",
            "n_crops": len(written),
            "crop_manifest": rel(REPO / args.crop_manifest),
            "crop_manifest_sha256": manifest_sha,
            "crops_sha256": crops_sha,
            "board_prefix": args.board_prefix,
            "input_list_sha256": entries[0][0],
            "hash_manifest": rel(cal),
        }
        (out_dir / "inputs_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        update_hashes(REPO / args.hashes, {rel(cal): sha256_file(cal)})
        print(f"[inputs] calibration: {len(written)} crops, layout {args.input_layout} dims {dims} -> {rel(out_dir)}")
        print(f"[inputs] wrote {rel(input_list)}  sha256 {entries[0][0]}")
        print(f"[inputs] per-file sha256 in {rel(cal)}  sha256 {sha256_file(cal)}")
        print(f"[inputs] wrote {rel(out_dir / 'inputs_meta.json')}  sha256 {sha256_file(out_dir / 'inputs_meta.json')}")
        return

    rt = REPO / args.roundtrip_manifest
    rt.parent.mkdir(parents=True, exist_ok=True)
    with rt.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["idx", "raw_file", "row", "recording", "frame", "hand_idx", "cam_idx", "crop_id", "raw_sha256", "purpose"])
        for i, (path, row) in enumerate(written):
            m = manifest[row]
            cid = crop_id(m["recording"], m["frame"], m["hand_idx"], m["cam_idx"])
            w.writerow([i, path.name, row, m["recording"], m["frame"], m["hand_idx"], m["cam_idx"], cid, sha256_file(path), "development"])

    meta = {
        "purpose": "development only - not a formal comparison (formal/smoke use Part A's frozen crops)",
        "input_name": cfg["encoder"]["input"]["name"],
        "input_layout": args.input_layout,
        "input_dims": dims,
        "dtype": "float32 little-endian",
        "preprocessing": "uint8 / 255 -> float32, NCHW [1,1,96,96], then explicit transpose to input_layout",
        "rows": rows,
        "board_prefix": args.board_prefix,
        "crops_sha256": sha256_file(REPO / args.crops),
    }
    (out_dir / "inputs_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    update_hashes(REPO / args.hashes, {rel(rt): sha256_file(rt)})

    print(f"[inputs] {len(written)} crops, rows {rows}, layout {args.input_layout} dims {dims}")
    for path, row in written:
        print(f"[inputs] wrote {rel(path)}  (row {row})  sha256 {sha256_file(path)}")
    print(f"[inputs] wrote {rel(input_list)}  sha256 {sha256_file(input_list)}")
    print(f"[inputs] wrote {rel(rt)}  sha256 {sha256_file(rt)}")


if __name__ == "__main__":
    main()
