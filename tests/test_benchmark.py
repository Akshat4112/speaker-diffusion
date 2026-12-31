import csv
import hashlib
import json
import subprocess
import sys
from xml.etree import ElementTree as ET

import pytest
import torch

from speakerdiff.benchmark import (TrainBaselines, covariance, frechet_distance, joint_pca,
                                   mmd_squared, train_bandwidth_squared, train_neighbors)
from speakerdiff.training import FixtureConfig, FixtureTrainer


def test_known_covariance_frechet_mmd_and_neighbors():
    x = torch.tensor([[0., 0.], [2., 0.], [0., 2.], [2., 2.]], dtype=torch.float64)
    torch.testing.assert_close(covariance(x), torch.eye(2, dtype=torch.float64) * 4 / 3)
    y = x + torch.tensor([3., 4.], dtype=torch.float64)
    assert frechet_distance(x, y) == pytest.approx(25.0)
    assert frechet_distance(x, x) == pytest.approx(0.0, abs=1e-7)
    bandwidth = train_bandwidth_squared(x)
    assert bandwidth > 0
    assert mmd_squared(x, x, bandwidth) == pytest.approx(0, abs=1e-12)
    assert mmd_squared(x, y, bandwidth) > 0
    assert train_neighbors(x, x) == {"nearest_train_mean_l2": 0.0, "exact_train_match_rows": 4}
    assert train_neighbors(y, x)["exact_train_match_rows"] == 0
    with pytest.raises(ValueError):
        mmd_squared(x, y, 0)
    with pytest.raises(ValueError):
        frechet_distance(x, y[:, :1])


def test_train_baseline_and_projection():
    trainer = FixtureTrainer(FixtureConfig())
    baseline = TrainBaselines(trainer.fixture, trainer.split, trainer.scaler)
    assert len(baseline.train) == len(trainer.split.train)
    torch.testing.assert_close(baseline.mean, baseline.train.mean(0))
    for name in ("gaussian", "empirical"):
        a = baseline.sample(name, 4, 1)
        b = baseline.sample(name, 4, 1)
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        assert a.shape == (4, 64)
    sampled = baseline.sample("empirical", 4, 2)
    assert train_neighbors(sampled, baseline.train)["exact_train_match_rows"] == 4
    projected = joint_pca({"a": sampled, "b": sampled})
    assert projected["a"] == projected["b"]
    with pytest.raises(ValueError, match="equal"):
        joint_pca({"a": sampled, "b": sampled[:3]})


def test_actual_matched_fixture_cli_bundle(tmp_path):
    out = tmp_path / "bench"
    result = subprocess.run([sys.executable, "-m", "speakerdiff", "benchmark-fixture",
                             "--output-dir", str(out)], check=True, capture_output=True, text=True)
    response = json.loads(result.stdout)
    assert response["fixture_only"] is True and response["runs"] == 15
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest == response["manifest"]
    assert set(manifest["sha256"]) == {"benchmark.json", "per-seed.csv", "joint-pca.svg"}
    for name, digest in manifest["sha256"].items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    receipt = json.loads((out / "benchmark.json").read_text())
    assert receipt["fixture_only"] is True and len(receipt["records"]) == 15
    assert len(receipt["summary"]) == 5
    for row in receipt["records"]:
        assert row["sample_count"] == 4 and row["training_rows"] == 12
        assert row["mmd2_biased_rbf"] >= 0 and row["frechet_embedding_distance"] >= 0
        if row["method"] == "Empirical":
            assert row["exact_train_match_rows"] == row["sample_count"]
    with (out / "per-seed.csv").open(newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 15
    root = ET.parse(out / "joint-pca.svg").getroot()
    ns = {"s": "http://www.w3.org/2000/svg"}
    assert len(root.findall("s:circle", ns)) == 30  # 24 common-fit points + six legend dots
    retry = subprocess.run([sys.executable, "-m", "speakerdiff", "benchmark-fixture",
                            "--output-dir", str(out)], capture_output=True)
    assert retry.returncode != 0
