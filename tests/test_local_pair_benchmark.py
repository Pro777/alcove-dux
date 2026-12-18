import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_TEXT = "Garden volunteers recorded every native bee that visited the lavender beds."
TOPIC_MIRROR = "Researchers compared the nesting behavior of several bumblebee species."


def _write_pairs(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("source_doc", "susp_doc", "label", "plagiarism_type", "genre"))
        writer.writerows(rows)


def test_local_pair_benchmark_reports_rates_without_document_text(tmp_path):
    pair_path = tmp_path / "pairs.csv"
    _write_pairs(
        pair_path,
        [
            (SOURCE_TEXT, SOURCE_TEXT, "yes", "verbatim", "private topic"),
            (SOURCE_TEXT, TOPIC_MIRROR, "no", "topic_mirror", "private topic"),
        ],
    )
    output = tmp_path / "report.json"
    result = subprocess.run(
        [
            sys.executable,
            ROOT / "scripts/threshold_sweep.py",
            "--local-pairs",
            pair_path,
            "--threshold",
            "0.5",
            "--out",
            output,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads(output.read_text())
    dataset = report["datasets"][0]
    assert dataset["dataset_id"] == "local-pairs"
    metrics = dataset["results"][0]["metrics"]
    assert (metrics["tp"], metrics["tn"], metrics["fp"], metrics["fn"]) == (1, 1, 0, 0)
    assert metrics["false_positive_rate"] == 0
    assert set(dataset["results"][0]["group_metrics"]["plagiarism_type"]) == {
        "verbatim",
        "topic_mirror",
    }
    for text in (SOURCE_TEXT, TOPIC_MIRROR, "private topic", str(pair_path)):
        assert text not in result.stdout
        assert text not in output.read_text()


def test_local_pair_benchmark_rejects_authorship_labels(tmp_path):
    pair_path = tmp_path / "pairs.csv"
    _write_pairs(pair_path, [(SOURCE_TEXT, TOPIC_MIRROR, "AI", "revision", "ignored")])
    result = subprocess.run(
        [
            sys.executable,
            ROOT / "scripts/live_fire.py",
            "--local-pairs",
            pair_path,
            "--out-dir",
            tmp_path,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "yes/no reuse label" in result.stderr
    assert TOPIC_MIRROR not in result.stderr
    assert not (tmp_path / "local-pairs.json").exists()
