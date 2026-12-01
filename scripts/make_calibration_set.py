"""Make the INT8 calibration crop set (D8 prep) from TRAINING recordings of users in no testing split.

Recordings (real/separate_hand/training, pinned UmeTrack_data commit):
- user_15, user_16 recording_00: left hand only (hand_confidences[:, 1] == 0); all crops kept.
- user_17 rec_02, user_18 rec_08, user_20 rec_00, user_22 rec_06: both hands confident on all 451 frames;
  only hand1 (right, mirrored by upstream crop placement) crops are kept, to balance left/right.
At that commit the testing splits (real and synthetic, hand_hand and separate_hand) contain users
05, 07, 09, 12, 19, 23, 29, 34, 39, and no training user appears in any testing split.

--download fetches each mp4 from its Git LFS media URL and each label json from the pinned git tree,
verifying the LFS sha256/size (mp4) or git blob hash (json) before keeping it. Crops come from
make_crops.extract_crops (same placement and upstream cross-check as D5), every --frame-stride frames,
with a per-recording frame stride, crop cap and hand filter (RECORDINGS). Every kept frame is still
cross-checked against upstream _make_inputs before any hand filtering. The script then asserts zero
overlap with our 60 dev crops (manifests/crops_d5.csv), Part A's 7 smoke crops
(manifests/smoke-exchange.json crop_ids) and Part A's formal/paired frames (manifests/reference-clips.json:
user_19/user_23 recording_00 frames 0-49), and that no calibration user is a testing user (also checked
against Part A's manifests/separate-hand-test.json). It reports coverage by user/hand/camera and pixel
statistics against the dev crops.
"""

import argparse
import csv
import hashlib
import json
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

import pytorch3d_shim
import upstream_compat
from common import REPO, crop_id, load_config, load_model, rel, sha256_file, update_hashes
from make_crops import extract_crops

PURPOSE = "calibration"
PURPOSE_NOTE = (
    "INT8 calibration only - never evaluation or formal comparison. " + 'Part A audit of a21a692: "Crop IDs match, but the decoding stacks produce different pixels from the same video. The first decoded frame differed by up to two intensity levels. The geometry shim also introduced small additional crop differences. Formal hardware comparisons must use the frozen canonical crop files, rather than independently regenerating crops on each machine."'
)

DATA_REPO = "facebookresearch/UmeTrack_data"
DATA_COMMIT = "355df534a1c761ac416427925485b311f22ce50e"
TEST_USERS = {"user_05", "user_07", "user_09", "user_12", "user_19", "user_23", "user_29", "user_34", "user_39"}

HAND_NAMES = {0: "left", 1: "right"}
LEFT_SAMPLING = {"frame_stride": 10, "max_crops": 100, "hands": (0, 1)}  # unchanged from the 184-crop set
RIGHT_SAMPLING = {"frame_stride": 20, "max_crops": None, "hands": (1,)}  # whole recording, right hand only

# Expected identities from the pinned tree: LFS pointer oid/size for mp4, git blob sha1/size for json.
RECORDINGS = {
    "raw_data/real/separate_hand/training/user_15/recording_00": {
        "mp4": {"sha256": "5a75165e3dd98d515b0960be4a30bd24f21150348bbace02b46c38f03923c2d4", "size": 74122290},
        "json": {"git_blob": "e5cae0007bfdf6588d563d80ead1fb09a989dfd9", "size": 3196955},
        "sampling": LEFT_SAMPLING,
    },
    "raw_data/real/separate_hand/training/user_16/recording_00": {
        "mp4": {"sha256": "20423449fc49e2d7e5f2299d042f49f7cdfc29a4f62d0c6027c19fa84bd1c5cd", "size": 81460979},
        "json": {"git_blob": "8892576062fd478f819e3f16cc8883b0f56d660d", "size": 3192617},
        "sampling": LEFT_SAMPLING,
    },
    "raw_data/real/separate_hand/training/user_17/recording_02": {
        "mp4": {"sha256": "736a2a0c9522a77e22d5bfea0b083d295c67a36be4da41bd2a49f6acd3afa053", "size": 77818100},
        "json": {"git_blob": "bb6d0b22cb4ae9da4c03c6668984c1e122073d8a", "size": 3421230},
        "sampling": RIGHT_SAMPLING,
    },
    "raw_data/real/separate_hand/training/user_18/recording_08": {
        "mp4": {"sha256": "6fa50a11c5cac67e8d952afebf73c0e4bf32aaa03c059005cb7d08fe28c62bb2", "size": 84557501},
        "json": {"git_blob": "ff922e986f8b5124a24a187be27e5d81d877c157", "size": 3424315},
        "sampling": RIGHT_SAMPLING,
    },
    "raw_data/real/separate_hand/training/user_20/recording_00": {
        "mp4": {"sha256": "977b0e3cd7b80d3da719b61480990eae6a024999d3f3191d2ed0cab20c3ad4c4", "size": 83662057},
        "json": {"git_blob": "7d37cf8c3748796ec8ee345a9e6ed90e7f357c9b", "size": 3420416},
        "sampling": RIGHT_SAMPLING,
    },
    "raw_data/real/separate_hand/training/user_22/recording_06": {
        "mp4": {"sha256": "f99f401194f68218147eac0d779f44b24b655432d31b46f73580520a18141fd6", "size": 79145044},
        "json": {"git_blob": "08f6931c8bfedc9f719c8d66fa434545bbe753fb", "size": 3416262},
        "sampling": RIGHT_SAMPLING,
    },
}


def git_blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def verify(path: Path, kind: str, want: dict) -> bool:
    if not path.exists() or path.stat().st_size != want["size"]:
        return False
    if kind == "mp4":
        return sha256_file(path) == want["sha256"]
    return git_blob_sha1(path) == want["git_blob"]


def fetch(url: str, dest: Path, kind: str, want: dict) -> None:
    """Download to <dest>.part, verify, then rename. Never overwrites a file that fails verification."""
    if dest.exists():
        if verify(dest, kind, want):
            print(f"[calib] already present and verified: {rel(dest)}")
            return
        raise SystemExit(f"{rel(dest)} exists but does not match the pinned identity; inspect it, not overwriting")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    if part.exists():
        raise SystemExit(f"leftover partial download {rel(part)}; inspect/remove it first")
    print(f"[calib] GET {url}")
    with urllib.request.urlopen(url) as r, part.open("wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    if not verify(part, kind, want):
        raise SystemExit(f"{rel(part)} failed verification against the pinned identity (kept for inspection)")
    part.rename(dest)
    print(f"[calib] downloaded and verified {rel(dest)}")


def download(data_dir: Path, recording: str, ident: dict) -> None:
    mp4 = data_dir / f"{recording}.mp4"
    fetch(f"https://media.githubusercontent.com/media/{DATA_REPO}/{DATA_COMMIT}/{recording}.mp4", mp4, "mp4", ident["mp4"])
    pointer = data_dir / "lfs_pointers" / f"{recording}.mp4"  # same layout as the D5 pointer
    if not pointer.exists():
        pointer.parent.mkdir(parents=True, exist_ok=True)
        pointer.write_text(
            f"version https://git-lfs.github.com/spec/v1\noid sha256:{ident['mp4']['sha256']}\nsize {ident['mp4']['size']}\n"
        )
    fetch(f"https://raw.githubusercontent.com/{DATA_REPO}/{DATA_COMMIT}/{recording}.json",
          data_dir / f"{recording}.json", "json", ident["json"])


def excluded_frames():
    """(clip_id:frame) keys that calibration must not touch: our dev crops and Part A's paired/formal frames."""
    dev, formal = set(), set()
    with (REPO / "manifests/crops_d5.csv").open() as f:
        for r in csv.DictReader(f):
            dev.add(crop_id(r["recording"], r["frame"], 0, 0).rsplit(":", 2)[0])
    clips = json.loads((REPO / "manifests/reference-clips.json").read_text())["clips"]
    for c in clips:
        for fr in range(c["start_frame"], c["start_frame"] + c["frames"]):
            formal.add(f"{c['id']}:{fr:06d}")
    return dev, formal


def smoke_crop_ids():
    return set(json.loads((REPO / "manifests/smoke-exchange.json").read_text())["crop_ids"])


def pixel_stats(a):
    a = np.asarray(a, dtype=np.float64)
    p1, p50, p99 = np.percentile(a, [1, 50, 99])
    return {"n_crops": int(a.shape[0]), "mean": float(a.mean()), "std": float(a.std()), "min": int(a.min()),
            "p1": float(p1), "p50": float(p50), "p99": float(p99), "max": int(a.max()),
            "frac_zero": float((a == 0).mean()), "frac_255": float((a == 255).mean())}


def part_a_test_users():
    m = json.loads((REPO / "manifests/separate-hand-test.json").read_text())
    return {Path(r["source_path"]).parts[-2] for r in m["recordings"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--download", action="store_true", help="fetch missing recordings (verified) before cropping")
    ap.add_argument("--dev-crops", default="artifacts/crops/crops_uint8.npy",
                    help="our 60 dev crops (D5), for pixel-statistics comparison only")
    ap.add_argument("--out", default="artifacts/calibration/crops_uint8.npy")
    ap.add_argument("--manifest", default="manifests/calibration.csv")
    ap.add_argument("--meta", default="artifacts/calibration/calibration_meta.json")
    ap.add_argument("--hashes", default="manifests/hashes.txt")
    args = ap.parse_args()

    cfg = load_config(REPO / args.config)
    data_root = REPO / cfg["data"]["recordings_dir"]

    users = {Path(r).parts[-2] for r in RECORDINGS}
    if users & TEST_USERS or users & part_a_test_users():
        raise SystemExit(f"calibration users {sorted(users)} overlap testing users")
    if any("/training/" not in r for r in RECORDINGS):
        raise SystemExit("calibration recordings must come from a training split")

    for recording, ident in RECORDINGS.items():
        if args.download:
            download(data_root, recording, ident)
        for kind in ("mp4", "json"):
            p = data_root / f"{recording}.{kind}"
            if not verify(p, kind, ident[kind]):
                raise SystemExit(f"{rel(p)} missing or not the pinned file; run with --download")

    using_shim = pytorch3d_shim.install()
    model, _, _ = load_model(cfg)
    patches = upstream_compat.apply()

    all_crops, all_rows, per_rec = [], [], {}
    for recording, ident in RECORDINGS.items():
        smp = ident["sampling"]
        crops, rows, counts, scanned = extract_crops(
            model, data_root / f"{recording}.mp4", recording,
            frame_stride=smp["frame_stride"], max_crops=smp["max_crops"],
        )
        keep = [i for i, r in enumerate(rows) if r[3] in smp["hands"]]  # after the upstream cross-check
        if not keep:
            raise SystemExit(f"{recording}: no crops for hands {smp['hands']}")
        rows = [rows[i] for i in keep]
        crops = crops[keep]
        base = len(all_rows)
        all_rows.extend((base + j, *r[1:]) for j, r in enumerate(rows))
        all_crops.append(crops)
        frames = sorted({r[2] for r in rows})
        per_rec[recording] = {"crops": int(crops.shape[0]), "frames_with_kept_crops": len(frames),
                              "frames_considered": scanned, "frame_range": [frames[0], frames[-1]],
                              "sampling": {**smp, "hands": list(smp["hands"])},
                              "crops_per_hand": {HAND_NAMES[h]: sum(r[3] == h for r in rows) for h in (0, 1)},
                              "crops_per_camera": {str(c): sum(r[4] == c for r in rows) for c in sorted({r[4] for r in rows})}}
    crops = np.concatenate(all_crops)

    ids = [crop_id(rec, fr, h, c) for _, rec, fr, h, c in all_rows]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate calibration crop ids")
    keys = {i.rsplit(":", 2)[0] for i in ids}
    dev_frames, formal_frames = excluded_frames()
    overlap = {
        "dev_crops_d5_frames": sorted(keys & dev_frames),
        "part_a_smoke_crop_ids": sorted(set(ids) & smoke_crop_ids()),
        "part_a_smoke_frames": sorted(keys & {i.rsplit(":", 2)[0] for i in smoke_crop_ids()}),
        "part_a_formal_frames_user19_user23_rec00_0_49": sorted(keys & formal_frames),
    }
    if any(overlap.values()):
        raise SystemExit(f"calibration overlaps excluded crops/frames: { {k: v[:5] for k, v in overlap.items() if v} }")

    dev_path = REPO / args.dev_crops
    dev = np.load(dev_path)
    hand_arr = np.array([r[3] for r in all_rows])
    stats = {"calibration_all": pixel_stats(crops), "calibration_left": pixel_stats(crops[hand_arr == 0]),
             "calibration_right": pixel_stats(crops[hand_arr == 1]), "dev_crops_d5": pixel_stats(dev)}

    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, crops)
    manifest = REPO / args.manifest
    with manifest.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["row", "recording", "frame", "hand_idx", "cam_idx", "crop_id", "purpose", "hand",
                    "data_commit", "source_mp4_sha256"])
        for row, cid in zip(all_rows, ids):
            w.writerow([*row, cid, PURPOSE, HAND_NAMES[row[3]], DATA_COMMIT, RECORDINGS[row[1]]["mp4"]["sha256"]])

    hashes = {rel(out): sha256_file(out), rel(manifest): sha256_file(manifest)}
    for recording in RECORDINGS:
        for kind in ("mp4", "json"):
            p = data_root / f"{recording}.{kind}"
            hashes[rel(p)] = sha256_file(p)
    update_hashes(REPO / args.hashes, hashes)

    meta = {
        "purpose": PURPOSE,
        "purpose_note": PURPOSE_NOTE,
        "data_commit": DATA_COMMIT,
        "recordings": per_rec,
        "users": sorted(users),
        "testing_users_at_data_commit": sorted(TEST_USERS),
        "excluded": ["manifests/crops_d5.csv frames (60 dev crops)", "manifests/smoke-exchange.json crop_ids (7)",
                     "manifests/reference-clips.json frames (Part A formal/paired: user_19, user_23 recording_00 0-49)"],
        "overlap": overlap,
        "overlap_check": "none: no shared users, no shared crop id, no shared (clip, frame)",
        "n_crops": int(crops.shape[0]),
        "crops_per_hand": {HAND_NAMES[h]: int((hand_arr == h).sum()) for h in (0, 1)},
        "crops_per_camera": {str(c): sum(1 for r in all_rows if r[4] == c) for c in sorted({r[4] for r in all_rows})},
        "crops_per_user_hand_camera": {
            f"{Path(rec).parts[-2]}/{HAND_NAMES[h]}/camera{c}": n
            for (rec, h, c), n in sorted(Counter((r[1], r[3], r[4]) for r in all_rows).items())},
        "pixel_range": [int(crops.min()), int(crops.max())],
        "pixel_mean": float(crops.mean()),
        "pixel_stats": stats,
        "dev_crops_sha256": sha256_file(dev_path),
        "pytorch3d": "scripts/pytorch3d_shim.py (so3_exp_map stand-in)" if using_shim else "real package",
        "upstream_runtime_patches": patches,
        "sha256": hashes,
    }
    meta_path = REPO / args.meta
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    print(f"[calib] users {sorted(users)}; testing users {sorted(TEST_USERS)}: no overlap")
    for r, d in per_rec.items():
        print(f"[calib] {r}: {d['crops']} crops from {d['frames_with_kept_crops']} frames (range {d['frame_range']}, "
              f"stride {d['sampling']['frame_stride']}, hands {d['sampling']['hands']}); per hand {d['crops_per_hand']}, "
              f"per camera {d['crops_per_camera']}")
    print(f"[calib] N={crops.shape[0]}; per hand {meta['crops_per_hand']}, per camera {meta['crops_per_camera']}")
    for k, v in meta["crops_per_user_hand_camera"].items():
        print(f"[calib]   {k}: {v}")
    for k, v in stats.items():
        print(f"[calib] pixels {k}: " + ", ".join(f"{a}={b:.3f}" if isinstance(b, float) else f"{a}={b}" for a, b in v.items()))
    print("[calib] overlap with dev crops, Part A smoke crops (ids and frames), Part A formal frames: none")
    for p, d in hashes.items():
        print(f"[calib] {p}  sha256 {d}")
    print(f"[calib] wrote {rel(meta_path)}  sha256 {sha256_file(meta_path)}")


if __name__ == "__main__":
    main()
