"""Layout handling for SNPE raw inputs/outputs, using synthetic data in a temp dir (no board needed)."""

import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")
pytest.importorskip("onnxruntime")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from read_snpe_outputs import read_outputs, to_nchw  # noqa: E402
from write_snpe_inputs import parse_dims, select_rows, to_layout, write_inputs  # noqa: E402


def test_layout_round_trip():
    x = np.random.default_rng(0).normal(size=(2, 72, 6, 6)).astype(np.float32)
    for layout in ("NCHW", "NHWC"):
        np.testing.assert_array_equal(to_nchw(to_layout(x, layout), layout), x)


def test_nhwc_input_bytes_equal_nchw_when_c_is_1():
    x = np.random.default_rng(1).random((1, 1, 96, 96), dtype=np.float32)
    assert to_layout(x, "NHWC").tobytes() == x.tobytes()


def test_write_inputs(tmp_path):
    crops = np.random.default_rng(2).integers(0, 256, size=(10, 96, 96), dtype=np.uint8)
    rows = [0, 3, 9]
    written = write_inputs(crops, rows, "NHWC", [1, 96, 96, 1], tmp_path, "inputs")
    assert [r for _, r in written] == rows
    lst = (tmp_path / "input_list.txt").read_text().splitlines()
    assert lst == [f"inputs/{p.name}" for p, _ in written]
    for path, row in written:
        raw = np.fromfile(path, dtype="<f4").reshape(1, 96, 96, 1)
        np.testing.assert_array_equal(raw[0, :, :, 0], crops[row].astype(np.float32) / 255.0)


def test_write_inputs_rejects_wrong_dims(tmp_path):
    crops = np.zeros((2, 96, 96), dtype=np.uint8)
    with pytest.raises(SystemExit):
        write_inputs(crops, [0], "NHWC", [1, 1, 96, 96], tmp_path, "inputs")


def test_read_outputs_nhwc(tmp_path):
    feats = np.random.default_rng(3).normal(size=(3, 72, 6, 6)).astype(np.float32)
    for i in range(3):
        d = tmp_path / f"Result_{i}"
        d.mkdir()
        to_layout(feats[i : i + 1], "NHWC").astype("<f4").tofile(d / "features.raw")
    got = read_outputs(tmp_path, 3, "features.raw", [1, 6, 6, 72], "NHWC")
    np.testing.assert_array_equal(got, feats)
    # Reading NHWC bytes as if NCHW must NOT silently match.
    wrong = read_outputs(tmp_path, 3, "features.raw", [1, 72, 6, 6], "NCHW")
    assert not np.array_equal(wrong, feats)


def test_read_outputs_wrong_size(tmp_path):
    (tmp_path / "Result_0").mkdir()
    np.zeros(10, dtype="<f4").tofile(tmp_path / "Result_0" / "features.raw")
    with pytest.raises(SystemExit):
        read_outputs(tmp_path, 1, "features.raw", [1, 6, 6, 72], "NHWC")


def test_helpers():
    assert parse_dims("1,96,96,1") == [1, 96, 96, 1]
    assert parse_dims("1x6x6x72") == [1, 6, 6, 72]
    assert select_rows(60, 8) == [0, 8, 17, 25, 34, 42, 51, 59]


REPO = Path(__file__).resolve().parents[2]
D5_CROPS = REPO / "artifacts/crops/crops_uint8.npy"


@pytest.mark.skipif(not D5_CROPS.exists(), reason="D5 crops not generated (artifacts/ is ignored)")
def test_real_crops_nhwc_raw_round_trip(tmp_path):
    """Real D5 crops -> NHWC .raw -> read back -> NCHW must equal uint8/255 exactly."""
    from check_onnx_parity import preprocess

    crops = np.load(D5_CROPS)
    rows = list(range(crops.shape[0]))
    written = write_inputs(crops, rows, "NHWC", [1, 96, 96, 1], tmp_path, "inputs")
    for path, row in written:
        back = to_nchw(np.fromfile(path, dtype="<f4").reshape(1, 96, 96, 1), "NHWC")
        want = preprocess(crops[row : row + 1])
        assert back.shape == (1, 1, 96, 96) and back.dtype == np.float32
        np.testing.assert_array_equal(back, want)
        np.testing.assert_array_equal(back[0, 0], crops[row].astype(np.float32) / 255.0)


def test_crop_id_matches_part_a_format():
    from common import crop_id

    rec = "raw_data/real/separate_hand/testing/user_19/recording_00"
    assert crop_id(rec, 0, 0, 1) == "user_19-recording_00:000000:hand0:camera1"
    assert crop_id(rec, "123", "1", "2") == "user_19-recording_00:000123:hand1:camera2"
    with pytest.raises(ValueError):
        crop_id("recording_00", 0, 0, 0)


def test_crop_id_agrees_with_steven_smoke_set():
    """Our first D5 rows (user_19 frame 0) must give exactly Part A's smoke-set IDs for that frame."""
    import csv
    import json

    from common import crop_id

    smoke = json.loads((REPO / "manifests/smoke-exchange.json").read_text())["crop_ids"]
    with (REPO / "manifests/crops_d5.csv").open() as f:
        ours = [
            crop_id(r["recording"], r["frame"], r["hand_idx"], r["cam_idx"])
            for r in csv.DictReader(f)
            if r["frame"] == "0"
        ]
    assert ours == [s for s in smoke if s.startswith("user_19-recording_00:000000:")]
    assert len(ours) == 3


# --- Phase 1 audit fixes: exact sizes, exact Result dirs, backend evidence, two verdicts -----------

def _write_results(d, feats, layout="NHWC"):
    for i in range(feats.shape[0]):
        r = d / f"Result_{i}"
        r.mkdir(parents=True)
        to_layout(feats[i : i + 1], layout).astype("<f4").tofile(r / "features.raw")


def test_read_outputs_rejects_trailing_byte(tmp_path):
    feats = np.zeros((2, 72, 6, 6), np.float32)
    _write_results(tmp_path, feats)
    with (tmp_path / "Result_1" / "features.raw").open("ab") as f:
        f.write(b"\x00")
    with pytest.raises(SystemExit, match="bytes, expected exactly"):
        read_outputs(tmp_path, 2, "features.raw", [1, 6, 6, 72], "NHWC")


def test_read_outputs_rejects_extra_and_missing_result_dirs(tmp_path):
    feats = np.zeros((2, 72, 6, 6), np.float32)
    _write_results(tmp_path, feats)
    (tmp_path / "Result_2").mkdir()
    with pytest.raises(SystemExit, match="unexpected"):
        read_outputs(tmp_path, 2, "features.raw", [1, 6, 6, 72], "NHWC")
    with pytest.raises(SystemExit, match="missing"):
        read_outputs(tmp_path, 4, "features.raw", [1, 6, 6, 72], "NHWC")


def test_read_outputs_rejects_extra_file_in_result_dir(tmp_path):
    _write_results(tmp_path, np.zeros((1, 72, 6, 6), np.float32))
    (tmp_path / "Result_0" / "other.raw").write_bytes(b"")
    with pytest.raises(SystemExit, match="expected only"):
        read_outputs(tmp_path, 1, "features.raw", [1, 6, 6, 72], "NHWC")


def test_parse_runtime():
    from read_snpe_outputs import backend_check, parse_runtime

    assert parse_runtime("") == (None, [])
    assert parse_runtime("loading model\nRuntime: CPU\ndone")[0] == "CPU"
    assert parse_runtime("Using DSP runtime")[0] == "DSP"
    assert parse_runtime("Runtime: CPU\nRuntime: DSP")[0] is None  # conflicting -> unverified
    assert parse_runtime("--runtime_order cpu")[0] is None  # command-line flags are not evidence
    assert backend_check(None, "cpu")["backend_verified"] is False


def _synthetic_run(tmp_path, log_text=None, requested="cpu", extra=()):
    """Full read_snpe_outputs.main() on synthetic data that matches the reference exactly."""
    import csv as _csv

    import read_snpe_outputs
    from common import crop_id

    rec = "raw_data/real/separate_hand/testing/user_19/recording_00"
    feats = np.random.default_rng(7).normal(size=(3, 72, 6, 6)).astype(np.float32)
    np.save(tmp_path / "ref.npy", feats)
    with (tmp_path / "ref.csv").open("w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["row", "recording", "frame", "hand_idx", "cam_idx"])
        for i in range(3):
            w.writerow([i, rec, i, 0, 1])
    order = [2, 0, 1]  # board order differs from reference order: must match by crop_id
    with (tmp_path / "rt.csv").open("w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["idx", "raw_file", "row", "recording", "frame", "hand_idx", "cam_idx", "crop_id", "raw_sha256"])
        for i, row in enumerate(order):
            w.writerow([i, f"crop_{i:03d}.raw", row, rec, row, 0, 1, crop_id(rec, row, 0, 1), ""])
    (tmp_path / "input_list.txt").write_text("".join(f"inputs/crop_{i:03d}.raw\n" for i in range(3)))
    _write_results(tmp_path / "out", feats[order])
    log = tmp_path / "net-run.log"
    if log_text is not None:
        log.write_text(log_text)
    argv = [
        "read_snpe_outputs.py", "--outputs-dir", str(tmp_path / "out"), "--output-dims", "1,6,6,72",
        "--output-layout", "NHWC", "--input-list", str(tmp_path / "input_list.txt"),
        "--roundtrip-manifest", str(tmp_path / "rt.csv"), "--reference-manifest", str(tmp_path / "ref.csv"),
        "--reference", str(tmp_path / "ref.npy"), "--torch-reference", str(tmp_path / "ref.npy"),
        "--requested-runtime", requested, "--run-log", str(log), "--out-dir", str(tmp_path / "summary"),
        "--features-out", str(tmp_path / "board.npy"), *extra,
    ]
    old = sys.argv
    sys.argv = argv
    try:
        with pytest.raises(SystemExit) as e:
            read_snpe_outputs.main()
    finally:
        sys.argv = old
    import json as _json

    summary = tmp_path / "summary" / "summary.json"
    return e.value.code, (_json.loads(summary.read_text()) if summary.exists() else None)


def test_main_no_log_is_not_verified(tmp_path):
    code, s = _synthetic_run(tmp_path, log_text=None)
    assert s["numeric_match"] is True and s["backend_verified"] is False and s["pass"] is False
    assert s["backend"]["reason"] == "no snpe-net-run log" and code == 1


def test_main_unparseable_log_is_not_verified(tmp_path):
    _, s = _synthetic_run(tmp_path, log_text="snpe-net-run --runtime_order cpu\nfinished\n")
    assert s["numeric_match"] is True and s["backend_verified"] is False and s["pass"] is False


def test_main_wrong_runtime_is_not_verified(tmp_path):
    _, s = _synthetic_run(tmp_path, log_text="Runtime: DSP\n", requested="cpu")
    assert s["backend_verified"] is False and s["pass"] is False and s["backend"]["actual_runtime"] == "DSP"


def test_main_both_verdicts_true_passes(tmp_path):
    code, s = _synthetic_run(tmp_path, log_text="Runtime: CPU\n")
    assert s["numeric_match"] and s["backend_verified"] and s["pass"] and code == 0
    assert [r["crop_id"].split(":")[1] for r in s["per_crop"]] == ["000002", "000000", "000001"]


def test_main_default_target_is_rb5_and_reports_rmse(tmp_path):
    _, s = _synthetic_run(tmp_path, log_text="Runtime: CPU\n")
    md = (tmp_path / "summary" / "summary.md").read_text()
    assert s["target"] == "rb5" and s["tolerance_key"] == "board_cpu_vs_onnx" and s["overall"]["rmse"] == 0.0
    assert md.startswith("# D6 — RB5 vs ONNX") and "RMSE" in md


def test_main_conversion_host_target_is_labelled_development_check(tmp_path):
    _, s = _synthetic_run(tmp_path, log_text="Runtime: CPU\n",
                          extra=["--target", "conversion-host", "--tolerance-key", "host_cpu_vs_onnx_dev"])
    md = (tmp_path / "summary" / "summary.md").read_text()
    assert s["target"] == "conversion-host" and s["tolerance_key"] == "host_cpu_vs_onnx_dev"
    assert "Development check on the conversion host" in md.splitlines()[0]
    assert "not the RB5 experiment" in md and "RB5 vs ONNX" not in md and "development only" in md


def test_main_undeclared_tolerance_key_refused(tmp_path):
    code, s = _synthetic_run(tmp_path, log_text="Runtime: CPU\n", extra=["--tolerance-key", "made_up_key"])
    assert s is None and "tolerances.made_up_key is not declared" in str(code)


# --- Steven's re-check of ec34f61: runtime evidence must show what EXECUTED -----------------------

def _verified(text, requested, diag=None, tmp_path=None):
    from read_snpe_outputs import backend_check

    log = tmp_path / "net-run.log"
    log.write_text(text)
    diag_path = None
    if diag is not None:
        diag_path = tmp_path / "diag.txt"
        diag_path.write_text(diag)
    return backend_check(log, requested, diag_path) if diag is not None else backend_check(log, requested)


def test_bypass_selected_then_fallback_is_not_verified(tmp_path):
    r = _verified("Runtime selected: GPU\nGPU unavailable; falling back to CPU\n", "gpu", tmp_path=tmp_path)
    assert r["backend_verified"] is False


def test_bypass_command_line_only_is_not_verified(tmp_path):
    r = _verified("snpe-net-run --container encoder.dlc --input_list input_list.txt --use_gpu\n", "gpu", tmp_path=tmp_path)
    assert r["backend_verified"] is False


def test_bypass_request_only_text_is_not_verified(tmp_path):
    for text in ("Requested runtime: GPU\n", "requested runtime = DSP\n", "$ snpe-net-run --runtime_order dsp\n",
                 "+ snpe-net-run --container m.dlc --use_dsp   # runtime: DSP\n"):
        requested = "dsp" if "DSP" in text.upper() else "gpu"
        r = _verified(text, requested, tmp_path=tmp_path)
        assert r["backend_verified"] is False, text


def test_negative_lines_override_positive_evidence(tmp_path):
    for bad in ("DSP runtime not supported", "Failed to create DSP runtime", "error: could not initialize GPU",
                "Runtime DSP is not available", "fallback to CPU enabled"):
        r = _verified(f"Runtime: DSP\n{bad}\n", "dsp", tmp_path=tmp_path)
        assert r["backend_verified"] is False, bad


def test_positive_stdout_evidence_still_verifies(tmp_path):
    r = _verified("Loading model\nRuntime: CPU\nFinished executing 8 inputs\n", "cpu", tmp_path=tmp_path)
    assert r["backend_verified"] is True and r["source"] == "stdout"


def test_diag_runtime_preferred_over_stdout(tmp_path):
    diag = "Layer 0 (conv1) Runtime: CPU\nLayer 1 (relu1) Runtime: CPU\n"
    r = _verified("Runtime: GPU\n", "gpu", diag=diag, tmp_path=tmp_path)
    assert r["backend_verified"] is False and r["actual_runtime"] == "CPU" and r["source"] == "diag"
    r = _verified("", "cpu", diag=diag, tmp_path=tmp_path)
    assert r["backend_verified"] is True and r["source"] == "diag"


def test_diag_mixed_layers_not_verified(tmp_path):
    diag = "Layer 0 (conv1) Runtime: DSP\nLayer 1 (relu1) Runtime: CPU\n"
    r = _verified("Runtime: DSP\n", "dsp", diag=diag, tmp_path=tmp_path)
    assert r["backend_verified"] is False


# --- Real snpe-diagview per-layer format (first real log: conversion host x86_64, QAIRT 2.33.2) -------
# Lines copied from results/raw/conversion/host_dev/diag.txt; re-confirm on the first RB5 log.
REAL_DIAG_HEAD = (
    "Software library version: 2.33.2.250410134701_117956\n"
    "SNPE Execute Statistics (Averaged):\n"
    "----------------------------------------\n"
    "  Total Inference Time: 36222 us\n"
    "  Per-Subnet Execution Times: \n"
    "  ------------------------------\n"
    "    Subnet 0 (CPU) : 36137 us\n"
    "  Per-Layer Execution Times: \n"
    "  ------------------------------\n"
)
REAL_DIAG_LAYERS = [
    "    0: _node_Conv_102 : 1919 us : CPU",
    "    1: _node_relu : 293 us : CPU",
    "    2: _node_max_pool2d : 355 us : CPU",
    "    65: _node_relu_24 : 206 us : CPU",
    "    66: _node_conv2d_28 : 112 us : CPU",
]


def _real_diag(layers):
    return REAL_DIAG_HEAD + "\n".join(layers) + "\n"


def test_real_diag_all_cpu_verified(tmp_path):
    r = _verified("Successfully executed graph encoder_float\n", "cpu", diag=_real_diag(REAL_DIAG_LAYERS), tmp_path=tmp_path)
    assert r["backend_verified"] is True and r["actual_runtime"] == "CPU" and r["source"] == "diag"
    assert len(r["evidence"]) == len(REAL_DIAG_LAYERS)


def test_real_diag_one_gpu_layer_when_cpu_requested_not_verified(tmp_path):
    layers = REAL_DIAG_LAYERS[:2] + ["    2: _node_max_pool2d : 355 us : GPU"] + REAL_DIAG_LAYERS[3:]
    r = _verified("Successfully executed graph encoder_float\n", "cpu", diag=_real_diag(layers), tmp_path=tmp_path)
    assert r["backend_verified"] is False and r["reason"] == "diag layers name different runtimes"


def test_real_diag_with_fallback_line_not_verified(tmp_path):
    diag = _real_diag(REAL_DIAG_LAYERS) + "  GPU runtime unavailable, falling back to CPU\n"
    r = _verified("Successfully executed graph encoder_float\n", "cpu", diag=diag, tmp_path=tmp_path)
    assert r["backend_verified"] is False and r["actual_runtime"] == "CPU" and "fallback" in r["reason"]


def test_real_diag_request_only_text_is_not_evidence(tmp_path):
    diag = REAL_DIAG_HEAD + "    $ snpe-net-run --runtime_order cpu : 0 us : CPU\n"
    r = _verified("", "cpu", diag=diag, tmp_path=tmp_path)
    assert r["backend_verified"] is False and r["evidence"] == []


def test_per_crop_rmse_reported():
    from check_onnx_parity import compare

    ref = np.zeros((2, 72, 6, 6), np.float32)
    cand = ref.copy()
    cand[1, 0, 0, 0] = 2.0
    r = compare(ref + 1, cand + 1, {"max_abs": 1.0, "rel_l2": 1.0})["per_crop"]
    assert r[0]["rmse"] == 0.0 and abs(r[1]["rmse"] - 2.0 / np.sqrt(72 * 36)) < 1e-12


# --- snpe-net-run always writes SNPEDiag*.log into --output_dir: tolerate ONLY those, at top level -------------

def _two_results(d):
    feats = np.random.default_rng(5).normal(size=(2, 72, 6, 6)).astype(np.float32)
    _write_results(d, feats)
    return feats


def test_snpe_diag_logs_at_top_level_accepted(tmp_path):
    from read_snpe_outputs import snpe_diag_logs

    feats = _two_results(tmp_path)
    (tmp_path / "SNPEDiag.log").write_bytes(b"diag")
    (tmp_path / "SNPEDiag_0.log").write_bytes(b"diag")
    got = read_outputs(tmp_path, 2, "features.raw", parse_dims("1,6,6,72"), "NHWC")
    assert np.array_equal(got, feats)
    assert [d["name"] for d in snpe_diag_logs(tmp_path)] == ["SNPEDiag.log", "SNPEDiag_0.log"]


@pytest.mark.parametrize("stray", ["notes.txt", "SNPEDiag.txt", "SNPEDiag.log.bak", "xSNPEDiag.log"])
def test_other_stray_top_level_file_still_refused(tmp_path, stray):
    _two_results(tmp_path)
    (tmp_path / "SNPEDiag.log").write_bytes(b"diag")
    (tmp_path / stray).write_bytes(b"x")
    with pytest.raises(SystemExit, match="unexpected"):
        read_outputs(tmp_path, 2, "features.raw", parse_dims("1,6,6,72"), "NHWC")


def test_snpe_diag_named_directory_refused(tmp_path):
    _two_results(tmp_path)
    (tmp_path / "SNPEDiag.log").mkdir()
    with pytest.raises(SystemExit, match="unexpected"):
        read_outputs(tmp_path, 2, "features.raw", parse_dims("1,6,6,72"), "NHWC")


def test_snpe_diag_log_inside_result_dir_refused(tmp_path):
    _two_results(tmp_path)
    (tmp_path / "Result_0" / "SNPEDiag.log").write_bytes(b"diag")
    with pytest.raises(SystemExit, match="expected only features.raw"):
        read_outputs(tmp_path, 2, "features.raw", parse_dims("1,6,6,72"), "NHWC")


def test_main_records_snpe_diag_logs(tmp_path):
    import hashlib

    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "SNPEDiag.log").write_bytes(b"diag-bytes")
    _, s = _synthetic_run(tmp_path, log_text="Runtime: CPU\n")
    assert s["pass"] and s["snpe_diag_logs_in_outputs_dir"] == [
        {"name": "SNPEDiag.log", "sha256": hashlib.sha256(b"diag-bytes").hexdigest()}]
    assert "`SNPEDiag.log` sha256" in (tmp_path / "summary" / "summary.md").read_text()


def test_snpe_diag_name_rule_is_exact_and_case_sensitive():
    from read_snpe_outputs import SNPE_DIAG_LOG

    assert SNPE_DIAG_LOG.match("SNPEDiag.log") and SNPE_DIAG_LOG.match("SNPEDiag_0.log")
    for bad in ("snpediag.log", "SNPEDIAG.log", "SNPEDiag.log.bak", "xSNPEDiag.log", "SNPEDiag.txt"):
        assert not SNPE_DIAG_LOG.match(bad)


# --- the ONE tolerated symlink: SNPEDiag.log -> SNPEDiag_<digits>.log (x86_64 host and RB5 runner both write it) ---

def _read(d):
    return read_outputs(d, 2, "features.raw", parse_dims("1,6,6,72"), "NHWC")


def test_snpe_diag_link_to_same_folder_numbered_log_accepted(tmp_path):
    import hashlib
    import os

    from read_snpe_outputs import snpe_diag_logs

    feats = _two_results(tmp_path)
    (tmp_path / "SNPEDiag_0.log").write_bytes(b"diag-zero")
    os.symlink("SNPEDiag_0.log", tmp_path / "SNPEDiag.log")
    assert np.array_equal(_read(tmp_path), feats)
    digest = hashlib.sha256(b"diag-zero").hexdigest()
    assert snpe_diag_logs(tmp_path) == [
        {"name": "SNPEDiag.log", "symlink_to": "SNPEDiag_0.log", "sha256": digest},
        {"name": "SNPEDiag_0.log", "sha256": digest},
    ]


def _link_case(tmp_path, case):
    """Build one refused symlink layout next to two valid Result dirs."""
    import os

    _two_results(tmp_path)
    (tmp_path / "SNPEDiag_0.log").write_bytes(b"diag")
    if case == "absolute":
        os.symlink(str((tmp_path / "SNPEDiag_0.log").resolve()), tmp_path / "SNPEDiag.log")
    elif case == "dotdot":
        (tmp_path.parent / "SNPEDiag_9.log").write_bytes(b"outside")
        os.symlink("../SNPEDiag_9.log", tmp_path / "SNPEDiag.log")
    elif case == "subdir_target":
        (tmp_path / "Result_0" / "SNPEDiag_1.log").write_bytes(b"x")
        os.symlink("Result_0/SNPEDiag_1.log", tmp_path / "SNPEDiag.log")
    elif case == "missing_target":
        os.symlink("SNPEDiag_7.log", tmp_path / "SNPEDiag.log")
    elif case == "non_snpediag_target":
        (tmp_path / "notes.log").write_bytes(b"x")
        os.symlink("notes.log", tmp_path / "SNPEDiag.log")
    elif case == "unnumbered_target":
        (tmp_path / "SNPEDiag_x.log").write_bytes(b"x")
        os.symlink("SNPEDiag_x.log", tmp_path / "SNPEDiag.log")
    elif case == "chain":
        (tmp_path / "SNPEDiag_1.log").unlink(missing_ok=True)
        os.symlink("SNPEDiag_0.log", tmp_path / "SNPEDiag_1.log")
        os.symlink("SNPEDiag_1.log", tmp_path / "SNPEDiag.log")
    elif case == "target_is_dir":
        (tmp_path / "SNPEDiag_2.log").mkdir()
        os.symlink("SNPEDiag_2.log", tmp_path / "SNPEDiag.log")
    elif case == "other_link_name":
        os.symlink("SNPEDiag_0.log", tmp_path / "SNPEDiag_5.log")
    elif case == "nested_link":
        os.symlink("../SNPEDiag_0.log", tmp_path / "Result_0" / "SNPEDiag.log")
    elif case == "non_diag_link":
        os.symlink("SNPEDiag_0.log", tmp_path / "extra.log")
    else:
        raise AssertionError(case)


@pytest.mark.parametrize("case", ["absolute", "dotdot", "subdir_target", "missing_target", "non_snpediag_target",
                                  "unnumbered_target", "chain", "target_is_dir", "other_link_name", "nested_link",
                                  "non_diag_link"])
def test_every_other_symlink_refused(tmp_path, case):
    from read_snpe_outputs import snpe_diag_logs

    _link_case(tmp_path, case)
    with pytest.raises(SystemExit, match="unexpected|expected only features.raw"):
        _read(tmp_path)
    assert not any(d.get("symlink_to") for d in snpe_diag_logs(tmp_path))


def test_main_records_link_name_target_and_target_sha(tmp_path):
    import hashlib
    import os

    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "SNPEDiag_0.log").write_bytes(b"diag-bytes")
    os.symlink("SNPEDiag_0.log", tmp_path / "out" / "SNPEDiag.log")
    _, s = _synthetic_run(tmp_path, log_text="Runtime: CPU\n")
    digest = hashlib.sha256(b"diag-bytes").hexdigest()
    assert s["pass"] and s["snpe_diag_logs_in_outputs_dir"] == [
        {"name": "SNPEDiag.log", "symlink_to": "SNPEDiag_0.log", "sha256": digest},
        {"name": "SNPEDiag_0.log", "sha256": digest}]
    md = (tmp_path / "summary" / "summary.md").read_text()
    assert "`SNPEDiag.log` -> `SNPEDiag_0.log`" in md and f"`SNPEDiag_0.log` sha256 `{digest}`" in md


def test_eb5_route_b_target_is_labelled_as_eb5_not_rb5():
    from read_snpe_outputs import target_info

    t = target_info("eb5-1-route-b", "smoke")
    assert t["title"].startswith("eb5-tester-1 CPU smoke via private glibc (route B)")
    assert "Not the RB5 board" in t["note"]
    assert target_info("eb5-1-route-b", "formal")["title"].startswith("eb5-tester-1 CPU formal set via private glibc")


# --- DSP-runtime diag format, from the real eb5-1 INT8 DSP diagnostic run (QAIRT 2.33.2 snpe-diagview) -----------

EB5_DSP_DIAG = Path(__file__).resolve().parent / "fixtures" / "eb5_1_dsp_int8_diag.txt"
CLEAN_DSP_LOG = "Processing graph : encoder_float\nSuccessfully executed graph encoder_float\n"


def _dsp_case(tmp_path, diag_text, log_text=CLEAN_DSP_LOG):
    from read_snpe_outputs import backend_check

    (tmp_path / "net_run.log").write_text(log_text)
    (tmp_path / "diag.txt").write_text(diag_text)
    return backend_check(tmp_path / "net_run.log", "dsp", tmp_path / "diag.txt")


def test_real_dsp_diag_format_parsed_all_67_layers():
    from read_snpe_outputs import parse_diag

    runtime, evidence = parse_diag(EB5_DSP_DIAG.read_text())
    assert runtime == "DSP" and len(evidence) == 67
    assert evidence[0] == "0: node_Conv_102:OpId_0 (us) : 0 us : DSP"


def test_all_dsp_layers_verified(tmp_path):
    b = _dsp_case(tmp_path, EB5_DSP_DIAG.read_text())
    assert b["backend_verified"] is True and b["actual_runtime"] == "DSP"


def test_one_layer_on_cpu_is_not_verified(tmp_path):
    text = EB5_DSP_DIAG.read_text().replace(
        "5: node_Conv_106:OpId_5 (us) : 43 us : DSP", "5: node_Conv_106:OpId_5 (us) : 43 us : CPU")
    assert "OpId_5 (us) : 43 us : CPU" in text
    b = _dsp_case(tmp_path, text)
    assert b["backend_verified"] is False and b["actual_runtime"] is None


def test_dsp_layers_plus_fallback_line_is_not_verified(tmp_path):
    b = _dsp_case(tmp_path, EB5_DSP_DIAG.read_text(),
                  CLEAN_DSP_LOG + "Falling back to CPU runtime for layer node_add_3\n")
    assert b["backend_verified"] is False and b["negative"]


def test_unsigned_pd_line_still_negates_until_a_rule_is_agreed(tmp_path):
    """Current rule (unchanged): the real run's unsigned-PD line matches the negative pattern.
    A narrower exact-match rule is PROPOSED in docs/eb5-1-route-b.md and not implemented."""
    line = "DspTransport.createUnsignedPD unsigned PD or DSPRPC_GET_DSP_INFO not supported by DSP"
    b = _dsp_case(tmp_path, EB5_DSP_DIAG.read_text(), CLEAN_DSP_LOG + line + "\n")
    assert b["backend_verified"] is False and b["negative"] == [line]


def _route_b_dsp_case(tmp_path, diag_text, log_text):
    from read_snpe_outputs import route_b_dsp_check

    run_log = tmp_path / "run.log"
    diag_log = tmp_path / "dsp-diag.txt"
    run_log.write_text(log_text)
    diag_log.write_text(diag_text)
    return route_b_dsp_check(run_log, diag_log)


def test_route_b_exact_pd_line_is_retained_as_a_note(tmp_path):
    from read_snpe_outputs import ROUTE_B_PD_NOTE, target_info

    result = _route_b_dsp_case(tmp_path, EB5_DSP_DIAG.read_text(), CLEAN_DSP_LOG + ROUTE_B_PD_NOTE + "\n")
    assert result["backend_verified"] and result["actual_runtime"] == "DSP"
    assert result["pd_note"] == ROUTE_B_PD_NOTE and result["pd_mode"] == "unverified"
    assert result["negative"] == []
    assert "DSP smoke" in target_info("eb5-1-route-b", "smoke", "DSP")["title"]
    assert "DSP formal set" in target_info("eb5-1-route-b", "formal", "dsp")["note"]


@pytest.mark.parametrize("fault", ["missing", "duplicate", "unknown_runtime", "cpu_layer", "wrong_opid"])
def test_route_b_pd_exception_requires_complete_dsp_table(tmp_path, fault):
    from read_snpe_outputs import ROUTE_B_PD_NOTE

    diag = EB5_DSP_DIAG.read_text()
    layer = "    5: node_Conv_106:OpId_5 (us) : 43 us : DSP\n"
    changes = {
        "missing": "",
        "duplicate": "    4: node_relu_1:OpId_4 (us) : 65 us : DSP\n",
        "unknown_runtime": layer.replace("DSP", "UNKNOWN"),
        "cpu_layer": layer.replace("DSP", "CPU"),
        "wrong_opid": layer.replace("OpId_5", "OpId_4"),
    }
    assert layer in diag
    result = _route_b_dsp_case(tmp_path, diag.replace(layer, changes[fault]), CLEAN_DSP_LOG + ROUTE_B_PD_NOTE + "\n")
    assert not result["backend_verified"] and "pd_note" not in result
    assert ROUTE_B_PD_NOTE in result["negative"]


@pytest.mark.parametrize("fault", [
    "Falling back to CPU runtime\n",
    "another feature is not supported\n",
    "DSP runtime error\n",
])
def test_route_b_other_negative_lines_still_fail(tmp_path, fault):
    from read_snpe_outputs import ROUTE_B_PD_NOTE

    result = _route_b_dsp_case(tmp_path, EB5_DSP_DIAG.read_text(), CLEAN_DSP_LOG + ROUTE_B_PD_NOTE + "\n" + fault)
    assert not result["backend_verified"] and "pd_note" not in result


def test_route_b_pd_exception_requires_whole_line(tmp_path):
    from read_snpe_outputs import ROUTE_B_PD_NOTE

    result = _route_b_dsp_case(tmp_path, EB5_DSP_DIAG.read_text(), CLEAN_DSP_LOG + "additional failure: " + ROUTE_B_PD_NOTE + "\n")
    assert not result["backend_verified"] and "pd_note" not in result


@pytest.mark.parametrize("kind", ["missing", "duplicate", "mixed", "unknown", "fallback"])
def test_board_protocol_refuses_incomplete_layer_evidence(tmp_path, kind):
    from board_return import verify_layers
    from read_snpe_outputs import backend_check

    rows = [f"{i}: conv : 1 us : CPU" for i in range(67)]
    log = tmp_path / "net_run.log"
    log.write_text("fallback to CPU" if kind == "fallback" else "Finished")
    if kind == "missing":
        rows.pop()
    if kind == "duplicate":
        rows[1] = rows[0]
    if kind == "mixed":
        rows[2] = rows[2].replace("CPU", "GPU")
    if kind == "unknown":
        rows.append("67: op : 1 us : UNKNOWN")
    diag = tmp_path / "diag.txt"
    diag.write_text("Per-Layer Execution Times:\n" + "\n".join(rows))
    with pytest.raises(ValueError):
        verify_layers(diag.read_text(), backend_check(log, "cpu", diag))


def test_board_copy_preserves_known_alias_and_refuses_other_links(tmp_path):
    from board_return import analysis_copy

    output = tmp_path / "output"
    output.mkdir()
    (output / "SNPEDiag_0.log").write_bytes(b"real target")
    alias = output / "SNPEDiag.log"
    alias.symlink_to("SNPEDiag_0.log")
    analysis_copy(output, tmp_path / "view")
    copied = tmp_path / "view" / alias.name
    assert alias.is_symlink() and not copied.is_symlink() and copied.read_bytes() == b"real target"
    (output / "other").symlink_to("SNPEDiag_0.log")
    with pytest.raises(ValueError, match="Unexpected output link"):
        analysis_copy(output, tmp_path / "second")
