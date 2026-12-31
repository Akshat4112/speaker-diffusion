import json
import subprocess
import sys
import pytest
import torch

from speakerdiff.checkpoint import read_checkpoint, save_checkpoint
from speakerdiff.data import load_json
from speakerdiff.training import FixtureConfig, FixtureTrainer


@pytest.mark.parametrize("architecture", ["mlp", "unet"])
def test_resume_matches_continuous(architecture, tmp_path):
    config = FixtureConfig(seed=5, architecture=architecture)
    full = FixtureTrainer(config)
    full.train_to(4)
    interrupted = FixtureTrainer(config)
    interrupted.train_to(2)
    checkpoint = tmp_path / "partial.json"
    digest = interrupted.save(checkpoint)
    restored = FixtureTrainer.restore(checkpoint, expected_sha256=digest)
    restored.train_to(4)
    assert restored.losses == full.losses
    for name, value in full.model.state_dict().items():
        torch.testing.assert_close(restored.model.state_dict()[name], value, atol=0, rtol=0)
        torch.testing.assert_close(restored.ema.shadow[name], full.ema.shadow[name], atol=0, rtol=0)
    assert torch.equal(restored.generator.get_state(), full.generator.get_state())
    assert restored.save(tmp_path / "restored.json") == full.save(tmp_path / "full.json")
    torch.testing.assert_close(restored.generate(seed=8), full.generate(seed=8), atol=0, rtol=0)
    with pytest.raises(ValueError, match="rewind"):
        restored.train_to(3)


def test_integrity_refuses_changed_bytes_and_schema(tmp_path):
    trainer = FixtureTrainer(FixtureConfig())
    trainer.train_to(1)
    checkpoint = tmp_path / "checkpoint.json"
    digest = trainer.save(checkpoint)
    with pytest.raises(FileExistsError):
        trainer.save(checkpoint)
    with pytest.raises(ValueError, match="integrity"):
        FixtureTrainer.restore(checkpoint, expected_sha256="0" * 64)
    state = trainer.state()
    state["optimizer"]["state"].pop(0)
    corrupt = tmp_path / "incomplete.json"
    forged_digest = save_checkpoint(corrupt, state)
    with pytest.raises(ValueError, match="incomplete"):
        FixtureTrainer.restore(corrupt, expected_sha256=forged_digest)
    state = trainer.state()
    state["runtime"]["torch"] = "changed"
    changed = tmp_path / "changed.json"
    forged_digest = save_checkpoint(changed, state)
    with pytest.raises(ValueError, match="runtime"):
        FixtureTrainer.restore(changed, expected_sha256=forged_digest)
    envelope = json.loads(checkpoint.read_text())
    envelope["payload"]["values"][0][1] = False
    checkpoint.write_text(json.dumps(envelope))
    with pytest.raises(ValueError, match="integrity"):
        read_checkpoint(checkpoint, expected_sha256=digest)
    with pytest.raises(ValueError, match="JSON"):
        read_checkpoint(tmp_path / "unknown.pt", expected_sha256=digest)


def test_checkpoint_unsupported_objects_and_tensors(tmp_path):
    with pytest.raises(ValueError, match="unsupported"):
        save_checkpoint(tmp_path / "not-safe.json", {"obj": object()})
    with pytest.raises(ValueError, match="nonfinite"):
        save_checkpoint(tmp_path / "invalid.json", {"tensor": torch.tensor([float("nan")])})
    with pytest.raises(ValueError, match="unsupported"):
        save_checkpoint(tmp_path / "unsupported.json", {"tensor": torch.zeros(1, dtype=torch.float16)})


def _cli(*args):
    result = subprocess.run([sys.executable, "-m", "speakerdiff", *map(str, args)],
                            check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def test_fresh_process_resume_and_generation(tmp_path):
    first = tmp_path / "first.json"
    a = _cli("train-fixture", "--steps", 2, "--checkpoint", first)
    digest = a["checkpoint_payload_sha256"]
    resumed = tmp_path / "resumed.json"
    b = _cli("train-fixture", "--steps", 4, "--checkpoint", resumed,
             "--resume", first, "--resume-sha256", digest)
    continuous = tmp_path / "continuous.json"
    c = _cli("train-fixture", "--steps", 4, "--checkpoint", continuous)
    assert b["losses"] == c["losses"]
    assert b["checkpoint_payload_sha256"] == c["checkpoint_payload_sha256"]
    out = tmp_path / "vectors.json"
    generated = _cli("generate-fixture", "--checkpoint", resumed, "--sha256",
                     b["checkpoint_payload_sha256"], "--method", "ddim", "--sampling-steps", 4,
                     "--output", out)
    independent = _cli("generate-fixture", "--checkpoint", continuous, "--sha256",
                       c["checkpoint_payload_sha256"], "--method", "ddim", "--sampling-steps", 4)
    assert generated["vectors_sha256"] == independent["vectors_sha256"]
    data = load_json(out, expected_sha256=generated["vectors_sha256"], authorized=True)
    assert data.dimension == 64 and len(data.vectors) == 4 and data.speaker_ids is None
