"""Labels-only screen for edge crops (crops that extend past the source image) in TRAINING recordings.

Crop placement is upstream's own (HandTracker.gen_crop_cameras(min_num_crops=1) -> _warp_image, as in
make_crops.extract_crops), but each view's image is replaced by a constant 255 image of the real size,
so a warped pixel is 0 exactly where the crop samples outside the source image (zero padding). No video
is needed: only the label json (cameras, camera_to_world, poses, confidences). A crop is an "edge
crop" when its padded fraction is > --threshold (default 0.05).

Purpose: set the target share of edge crops in the INT8 calibration set from the NATURAL rate in
training recordings, and pick which recordings to download. Dev crops (user_19 frames 0-19) and Part A's
smoke crops are inside the formal evaluation set, so they are never used for this decision.

--validate-against-video re-runs the same screen on recordings whose mp4 is present and compares the
padded fraction with the fraction of zero pixels in the real warped crops (expected: same edge set).

--download fetches each label json from the pinned git tree and verifies its git blob sha1 + size.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

import pytorch3d_shim
import upstream_compat
from common import REPO, crop_id, load_config, load_model, rel, sha256_file
from make_calibration_set import DATA_COMMIT, DATA_REPO, TEST_USERS, fetch, part_a_test_users, verify

# recording_00 of 10 training users not used for calibration (deterministic choice: first recording,
# independent of json size, so the estimate isn't biased toward one-hand or two-hand recordings).
CANDIDATES = {
    "raw_data/real/separate_hand/training/user_24/recording_00": {"git_blob": "cd4318a2270bd5dbd823ed9268163837478265d9", "size": 3189663},
    "raw_data/real/separate_hand/training/user_25/recording_00": {"git_blob": "1ee1f605638bd8cf80d036ded0ddfce936cfbd47", "size": 3421473},
    "raw_data/real/separate_hand/training/user_26/recording_00": {"git_blob": "a583578dc1b1c76a81234de5c027b61955c4af2d", "size": 3422188},
    "raw_data/real/separate_hand/training/user_27/recording_00": {"git_blob": "278b90c3750e6623a72bcfb31b7b988100fe75ff", "size": 3418010},
    "raw_data/real/separate_hand/training/user_28/recording_00": {"git_blob": "f92d3ae0bf9e5a13b1d40b6a37d7628362a0649a", "size": 3421392},
    "raw_data/real/separate_hand/training/user_30/recording_00": {"git_blob": "3cb71aab40c242d5c5bc578aac1a1a97ef5063cc", "size": 3419377},
    "raw_data/real/separate_hand/training/user_31/recording_00": {"git_blob": "35690405897c1084b69cd4fb9472a5221595e478", "size": 3410342},
    "raw_data/real/separate_hand/training/user_32/recording_00": {"git_blob": "4df6c21e8756439227b743a00404d35ff71ad69e", "size": 3197451},
    "raw_data/real/separate_hand/training/user_33/recording_00": {"git_blob": "0cf2757a589fb4cd1310005cfbce50658a67abf6", "size": 3420061},
    "raw_data/real/separate_hand/training/user_35/recording_00": {"git_blob": "18e4f94066ce0c4e9192ee6a96be306ecb5cabf6", "size": 3422303},
}


def labels_only_stream(json_path: Path):
    """SyncedImagePoseStream with each frame replaced by a constant 255 image of the real size."""
    from lib.tracker.video_pose_data import SyncedImagePoseStream, _load_hand_pose_labels

    labels = _load_hand_pose_labels(str(json_path))
    cams = labels.cameras
    h = {c.height for c in cams}
    if len(h) != 1:
        raise SystemExit(f"{json_path}: cameras differ in height {h}")
    frame = np.full((h.pop(), sum(c.width for c in cams)), 255, np.uint8)
    if len({c.width for c in cams}) != 1:
        raise SystemExit(f"{json_path}: cameras differ in width")

    class _Const:
        def __len__(self):
            return len(labels)

        def __iter__(self):
            for _ in range(len(labels)):
                yield frame

    s = SyncedImagePoseStream.__new__(SyncedImagePoseStream)
    s._hand_pose_labels = labels
    s._image_stream = _Const()
    return s


def screen(model, json_path: Path, recording: str, frame_stride: int, threshold: float, video=None):
    """Per crop (frame, hand, cam): padded fraction; with video=<mp4>, also the real crop's fraction of 0s."""
    from lib.tracker.tracker import HandTracker, HandTrackerOpts, _warp_image
    from lib.tracker.video_pose_data import SyncedImagePoseStream

    tracker = HandTracker(model, HandTrackerOpts())
    stream = labels_only_stream(json_path)
    labels = stream._hand_pose_labels
    real = iter(SyncedImagePoseStream(str(video))) if video else None
    out = []
    with torch.no_grad():
        for frame_idx, (input_frame, gt) in enumerate(stream):
            real_frame = next(real)[0] if real else None
            if frame_idx % frame_stride:
                continue
            cc = tracker.gen_crop_cameras([v.camera for v in input_frame.views], labels.camera_angles,
                                          labels.hand_model, gt, min_num_crops=1)
            for hand_idx, per_hand in cc.items():
                for cam_idx, crop_camera in per_hand.items():
                    v = input_frame.views[cam_idx]
                    pad = float((_warp_image(v.camera, crop_camera, v.image) == 0).mean())
                    rec = {"crop_id": crop_id(recording, frame_idx, hand_idx, cam_idx), "frame": frame_idx,
                           "hand_idx": hand_idx, "cam_idx": cam_idx, "pad_frac": pad, "edge": pad > threshold}
                    if real_frame is not None:
                        rv = real_frame.views[cam_idx]
                        rec["video_frac_0"] = float((_warp_image(rv.camera, crop_camera, rv.image) == 0).mean())
                    out.append(rec)
    return out, len(labels)


def summarize(crops, n_frames):
    edge = [c for c in crops if c["edge"]]
    by = lambda rows, h, c: sum(1 for r in rows if r["hand_idx"] == h and r["cam_idx"] == c)
    cams = sorted({c["cam_idx"] for c in crops})
    return {
        "frames": n_frames, "crops": len(crops), "edge_crops": len(edge),
        "edge_rate": len(edge) / len(crops) if crops else 0.0,
        "crops_by_hand_cam": {f"hand{h}/camera{c}": by(crops, h, c) for h in (0, 1) for c in cams},
        "edge_by_hand_cam": {f"hand{h}/camera{c}": by(edge, h, c) for h in (0, 1) for c in cams},
        "edge_frames": sorted({c["frame"] for c in edge}),
        "max_pad_frac": max((c["pad_frac"] for c in crops), default=0.0),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--download", action="store_true", help="fetch missing label jsons (verified)")
    ap.add_argument("--frame-stride", type=int, default=5)
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--validate-against-video", nargs="*", default=[],
                    help="recordings (dataset-relative, no extension) whose mp4 is present, to check the method")
    ap.add_argument("--out", default="results/int8/edge_screen.json", help="summary (no per-crop detail)")
    ap.add_argument("--detail-out", default="results/raw/int8/edge_screen_detail.json", help="per-crop detail (raw)")
    args = ap.parse_args()

    cfg = load_config(REPO / args.config)
    data_root = REPO / cfg["data"]["recordings_dir"]
    users = {Path(r).parts[-2] for r in CANDIDATES}
    if users & (TEST_USERS | part_a_test_users()) or any("/training/" not in r for r in CANDIDATES):
        raise SystemExit("screen candidates must be training recordings of non-test users")

    for rec, ident in CANDIDATES.items():
        p = data_root / f"{rec}.json"
        if args.download:
            fetch(f"https://raw.githubusercontent.com/{DATA_REPO}/{DATA_COMMIT}/{rec}.json", p, "json", ident)
        if not verify(p, "json", ident):
            raise SystemExit(f"{rel(p)} missing or not the pinned file; run with --download")

    pytorch3d_shim.install()
    model, _, _ = load_model(cfg)
    patches = upstream_compat.apply()

    result = {"purpose": "labels-only edge-crop screen of TRAINING recordings (never dev/smoke/formal)",
              "data_commit": DATA_COMMIT, "frame_stride": args.frame_stride, "threshold_pad_frac": args.threshold,
              "method": "upstream gen_crop_cameras + _warp_image on a constant 255 image; pad_frac = fraction of 0 pixels",
              "upstream_runtime_patches": patches, "recordings": {}, "validation": {}}
    all_crops = []
    for rec in CANDIDATES:
        p = data_root / f"{rec}.json"
        crops, n = screen(model, p, rec, args.frame_stride, args.threshold)
        s = summarize(crops, n)
        s["json_sha256"] = sha256_file(p)
        s["crops_detail"] = crops
        result["recordings"][rec] = s
        all_crops += crops
        print(f"[screen] {rec}: {s['crops']} crops, {s['edge_crops']} edge ({s['edge_rate']:.1%}), "
              f"crops {s['crops_by_hand_cam']}, edge {s['edge_by_hand_cam']}, max pad {s['max_pad_frac']:.3f}", flush=True)
    tot = summarize(all_crops, sum(r["frames"] for r in result["recordings"].values()))
    result["pooled"] = {k: v for k, v in tot.items() if k != "edge_frames"}
    print(f"[screen] pooled: {tot['crops']} crops, {tot['edge_crops']} edge = natural edge rate {tot['edge_rate']:.2%}; "
          f"edge by hand/cam {tot['edge_by_hand_cam']}")

    for rec in args.validate_against_video:
        mp4, js = data_root / f"{rec}.mp4", data_root / f"{rec}.json"
        crops, _ = screen(model, js, rec, args.frame_stride, args.threshold, video=mp4)
        a = np.array([c["pad_frac"] for c in crops]); b = np.array([c["video_frac_0"] for c in crops])
        ea, eb = a > args.threshold, b > args.threshold
        v = {"crops": len(crops), "edge_labels_only": int(ea.sum()), "edge_video": int(eb.sum()),
             "edge_sets_agree": bool((ea == eb).all()), "disagreeing_crop_ids": [c["crop_id"] for c, x, y in zip(crops, ea, eb) if x != y],
             "max_abs_diff_frac": float(np.abs(a - b).max()) if len(a) else 0.0,
             "video_minus_labels_frac_mean": float((b - a).mean()) if len(a) else 0.0}
        result["validation"][rec] = v
        print(f"[screen] validate {rec}: labels-only edge {v['edge_labels_only']} vs video edge {v['edge_video']}, "
              f"agree {v['edge_sets_agree']}, max |diff| {v['max_abs_diff_frac']:.4f}", flush=True)

    detail = REPO / args.detail_out
    detail.parent.mkdir(parents=True, exist_ok=True)
    detail.write_text(json.dumps(result, indent=1) + "\n")
    summary = {**result, "detail": rel(detail), "detail_sha256": sha256_file(detail),
               "recordings": {r: {k: v for k, v in d.items() if k != "crops_detail"} for r, d in result["recordings"].items()}}
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1) + "\n")
    print(f"[screen] wrote {rel(detail)}  sha256 {summary['detail_sha256']}")
    print(f"[screen] wrote {rel(out)}  sha256 {sha256_file(out)}")


if __name__ == "__main__":
    main()
