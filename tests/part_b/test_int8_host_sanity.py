"""Fixed-point execution evidence and host sanity CLI verdicts."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("yaml")
pytest.importorskip("torch")
pytest.importorskip("onnxruntime")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
from int8_host_sanity import fixed_point_evidence


@pytest.mark.parametrize("line", [
    "CPU fixed-point mode is disabled",
    "CPU FXP mode: off",
    "CPU fixed-point execution is not supported",
    "CPU FXP execution is unavailable",
    "CPU fixed-point mode = 0",
    "Falling back to floating-point CPU execution",
])
def test_negative_log_overrides_affirmative_evidence(line):
    evidence = fixed_point_evidence("CPU fixed-point execution completed", line)
    assert evidence["confirmed"] is False
    assert evidence["negative_lines"] == [line]
    assert fixed_point_evidence(line)["confirmed"] is False


@pytest.mark.parametrize("line", [
    "",
    "CPU fixed-point mode is enabled",
    "Requested CPU fixed-point execution",
    "snpe-net-run --enable_cpu_fxp",
])
def test_request_or_configuration_does_not_confirm_execution(line):
    assert fixed_point_evidence(line)["confirmed"] is False


@pytest.mark.parametrize("line", [
    "CPU fixed-point execution completed successfully.",
    "Executed inference using CPU FXP mode.",
])
def test_affirmative_execution_is_confirmed(line):
    evidence = fixed_point_evidence(line)
    assert evidence == {"evidence_lines": [line], "negative_lines": [], "confirmed": True}


@pytest.mark.parametrize(("mode", "log", "net_exit", "status"), [
    ("dequant", "", "exit=0", 0),
    ("dequant", "", "exit=1", 1),
    ("fxp", "CPU fixed-point mode is disabled", "exit=0", 1),
    ("fxp", "", "exit=0", 1),
    ("fxp", "CPU fixed-point execution completed", "exit=0", 0),
])
def test_cli_reports_verdict_and_matches_exit_status(tmp_path, mode, log, net_exit, status):
    run = tmp_path / "run"
    result = run / "output" / "Result_0"
    result.mkdir(parents=True)
    features = np.ones((1, 72, 6, 6), dtype="<f4")
    features.tofile(result / "features.raw")
    np.save(tmp_path / "ref.npy", features)
    (run / "net_run.log").write_text(log)
    (run / "net_run.exit").write_text(net_exit)
    (run / "diag.txt").write_text("0: layer_0 : 1 us : CPU\n")
    (tmp_path / "list.txt").write_text("inputs/crop.raw\n")
    (tmp_path / "rows.csv").write_text("idx,raw_file,crop_id\n0,crop.raw,test-crop\n")
    (tmp_path / "ref.csv").write_text("row,crop_id\n0,test-crop\n")
    out = tmp_path / "report"
    process = subprocess.run([
        sys.executable, str(REPO / "scripts/int8_host_sanity.py"), "--run-dir", str(run),
        "--mode", mode, "--output-dims", "1,6,6,72",
        "--output-layout", "NHWC", "--input-list", str(tmp_path / "list.txt"),
        "--roundtrip-manifest", str(tmp_path / "rows.csv"), "--reference-manifest", str(tmp_path / "ref.csv"),
        "--reference", str(tmp_path / "ref.npy"), "--out-dir", str(out),
    ], capture_output=True, text=True)
    assert process.returncode == status, process.stderr
    report = json.loads((out / "summary.json").read_text())
    assert report["sanity_pass"] == (status == 0)
    if mode == "fxp":
        assert report["fxp"]["confirmed"] == (status == 0)
