"""write_snpe_inputs.py --purpose calibration: all rows, purpose check, hash manifest, refusals."""

import csv
import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "write_snpe_inputs.py"


def make_set(tmp_path, n=5, purpose="calibration"):
    rng = np.random.default_rng(0)
    crops = rng.integers(0, 256, size=(n, 96, 96), dtype=np.uint8)
    npy = tmp_path / "crops.npy"
    np.save(npy, crops)
    man = tmp_path / "calibration.csv"
    with man.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["row", "recording", "frame", "hand_idx", "cam_idx", "crop_id", "purpose"])
        for i in range(n):
            rec = "raw_data/real/separate_hand/training/user_17/recording_02"
            w.writerow([i, rec, i * 20, 1, 1, f"user_17-recording_02:{i*20:06d}:hand1:camera1", purpose])
    return crops, npy, man


def run(tmp_path, npy, man, *extra):
    out = tmp_path / "out"
    hashes = tmp_path / "hashes.txt"
    hashes.write_text(f"{sha(npy)}  {npy.resolve()}\n{sha(man)}  {man.resolve()}\n")
    cmd = [sys.executable, str(SCRIPT), "--purpose", "calibration", "--input-layout", "NHWC",
           "--input-dims", "1,96,96,1", "--crops", str(npy), "--crop-manifest", str(man),
           "--out-dir", str(out), "--calibration-hashes", str(tmp_path / "calibration_raw.sha256"),
           "--hashes", str(hashes), *extra]
    return subprocess.run(cmd, capture_output=True, text=True), out


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_calibration_writes_every_row_and_hashes(tmp_path):
    crops, npy, man = make_set(tmp_path)
    r, out = run(tmp_path, npy, man)
    assert r.returncode == 0, r.stderr
    lines = (out / "input_list.txt").read_text().split()
    assert len(lines) == crops.shape[0] and all(l.startswith("inputs/crop_") for l in lines)
    entries = [l.split("  ", 1) for l in (tmp_path / "calibration_raw.sha256").read_text().splitlines()]
    assert entries[0] == [sha(out / "input_list.txt"), "input_list.txt"]
    assert len(entries) == crops.shape[0] + 1
    for i, (digest, name) in enumerate(entries[1:]):
        raw = out / Path(name).name
        assert digest == sha(raw)
        x = np.fromfile(raw, dtype="<f4").reshape(1, 96, 96, 1)  # NHWC
        np.testing.assert_array_equal(x[0, :, :, 0], crops[i].astype(np.float32) / 255.0)


def test_calibration_refuses_non_calibration_rows(tmp_path):
    crops, npy, man = make_set(tmp_path)
    text = man.read_text().splitlines()
    text[-1] = text[-1].rsplit(",", 1)[0] + ",development"
    man.write_text("\n".join(text) + "\n")
    r, _ = run(tmp_path, npy, man)
    assert r.returncode != 0 and "not purpose=calibration" in r.stderr


@pytest.mark.parametrize("extra", [["--rows", "0,1"], ["--n", "3"]])
def test_calibration_refuses_subsets(tmp_path, extra):
    _, npy, man = make_set(tmp_path)
    r, _ = run(tmp_path, npy, man, *extra)
    assert r.returncode != 0 and "every calibration row" in r.stderr


def test_calibration_refuses_non_empty_out_dir(tmp_path):
    _, npy, man = make_set(tmp_path)
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "stale.raw").write_bytes(b"x")
    r, _ = run(tmp_path, npy, man)
    assert r.returncode != 0 and "not empty" in r.stderr


@pytest.mark.parametrize("purpose", ["smoke", "formal"])
def test_smoke_and_formal_still_refused(tmp_path, purpose):
    r = subprocess.run([sys.executable, str(SCRIPT), "--purpose", purpose, "--input-layout", "NHWC",
                        "--input-dims", "1,96,96,1"], capture_output=True, text=True)
    assert r.returncode != 0 and "refusing --purpose" in r.stderr


def test_published_calibration_refuses_same_sized_zero_array(tmp_path):
    manifest = REPO / "manifests/calibration.csv"
    with manifest.open() as stream:
        count = sum(1 for _ in csv.DictReader(stream))
    npy = tmp_path / "all_zero.npy"
    np.save(npy, np.zeros((count, 96, 96), dtype=np.uint8))
    # A custom registry can define a variant but cannot change the published manifest's array.
    result, out = run(tmp_path, npy, manifest)
    assert result.returncode != 0 and "Calibration crop array SHA256" in result.stderr
    assert not out.exists()
    assert not (tmp_path / "calibration_raw.sha256").exists()


def test_variant_refuses_an_array_changed_after_hash_record(tmp_path):
    crops, npy, manifest = make_set(tmp_path)
    pins = tmp_path / "pins.txt"
    pins.write_text(f"{sha(npy)}  {npy.resolve()}\n{sha(manifest)}  {manifest.resolve()}\n")
    np.save(npy, np.zeros_like(crops))
    result, out = run(tmp_path, npy, manifest, "--hashes", str(pins))
    assert result.returncode != 0 and "Calibration crop array SHA256" in result.stderr
    assert not out.exists()
    assert not (tmp_path / "calibration_raw.sha256").exists()
