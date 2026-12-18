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
    conditions = dataset["results"][0]["group_metrics"]["plagiarism_type"]
    assert set(conditions) == {"verbatim", "topic_mirror"}
    assert conditions["verbatim"]["false_positive_rate"] is None
    assert conditions["verbatim"]["true_positive_rate"] == 1
    assert conditions["topic_mirror"]["true_positive_rate"] is None
    assert conditions["topic_mirror"]["precision"] is None
    assert conditions["topic_mirror"]["f1"] is None
    assert conditions["topic_mirror"]["false_positive_rate"] == 0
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


def test_local_pair_limit_samples_ordered_labels_and_conditions(tmp_path):
    pair_path = tmp_path / "pairs.csv"
    _write_pairs(
        pair_path,
        [
            (SOURCE_TEXT, SOURCE_TEXT, "yes", "verbatim", "ignored"),
            (SOURCE_TEXT, SOURCE_TEXT, "yes", "verbatim", "ignored"),
            (SOURCE_TEXT, SOURCE_TEXT, "yes", "revision", "ignored"),
            (SOURCE_TEXT, TOPIC_MIRROR, "no", "topic_mirror", "ignored"),
            (SOURCE_TEXT, TOPIC_MIRROR, "no", "unrelated", "ignored"),
        ],
    )
    result = subprocess.run(
        [
            sys.executable,
            ROOT / "scripts/live_fire.py",
            "--local-pairs",
            pair_path,
            "--out-dir",
            tmp_path,
            "--limit",
            "4",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    dataset = json.loads(result.stdout)["datasets"][0]
    assert [example["label"] for example in dataset["examples"]] == ["yes", "no", "yes", "no"]
    assert {example["plagiarism_type"] for example in dataset["examples"]} == {
        "verbatim", "revision", "topic_mirror", "unrelated",
    }


def test_local_pair_benchmark_rejects_conflicting_condition(tmp_path):
    pair_path = tmp_path / "pairs.csv"
    _write_pairs(pair_path, [(SOURCE_TEXT, TOPIC_MIRROR, "yes", "unrelated", "ignored")])
    result = subprocess.run(
        [sys.executable, ROOT / "scripts/live_fire.py", "--local-pairs", pair_path],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "Reuse label contradicts the condition" in result.stderr
    assert TOPIC_MIRROR not in result.stderr
