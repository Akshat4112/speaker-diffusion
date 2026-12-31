import hashlib
import json
import subprocess
import sys
import pytest
from speakerdiff.data import Embeddings, Normalizer, Split, load_json, split_dataset, synthetic


def test_import_does_not_load_torch():
    result = subprocess.run([sys.executable, "-c",
        "import sys; import speakerdiff; assert 'torch' not in sys.modules"], check=True,
        capture_output=True)
    assert result.stdout == b"" and result.stderr == b""


@pytest.mark.parametrize("dimension", [64, 128, 704])
def test_fixture_dimensions(dimension):
    data = synthetic(seed=1, dimension=dimension, groups=4, per_group=2)
    assert data.dimension == dimension
    assert data.fingerprint == synthetic(seed=1, dimension=dimension, groups=4, per_group=2).fingerprint
    assert data.fingerprint != synthetic(seed=2, dimension=dimension, groups=4, per_group=2).fingerprint


@pytest.mark.parametrize("rows", [[], [[]], [[True]], [[float("inf")]], [[float("nan")]],
                                   [[1], [1, 2]], [[1], "x"], [[10**400]]])
def test_invalid_vectors(rows):
    with pytest.raises(ValueError):
        Embeddings(rows, None)


def test_loader_refuses_wrong_hash_pickle_and_unauthorized(tmp_path):
    payload = {"schema": "speakerdiff.embeddings.v1", "vectors": [[1, 2], [3, 4]],
               "speaker_ids": ["one", "two"]}
    raw = json.dumps(payload).encode()
    file = tmp_path / "synthetic.json"
    file.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError, match="authorization"):
        load_json(file, expected_sha256=digest)
    with pytest.raises(ValueError, match="SHA-256"):
        load_json(file, expected_sha256="0" * 64, authorized=True)
    result = load_json(file, expected_sha256=digest, authorized=True)
    assert result.vectors == ((1.0, 2.0), (3.0, 4.0))
    bogus = tmp_path / "synthetic.pt"
    bogus.write_bytes(raw)
    with pytest.raises(ValueError, match="pickle"):
        load_json(bogus, expected_sha256=digest, authorized=True)


@pytest.mark.parametrize("raw", [
    b'{"schema":"speakerdiff.embeddings.v1","vectors":[[1]],"vectors":[[2]],"speaker_ids":null}',
    b'{"schema":"speakerdiff.embeddings.v1","vectors":[[NaN]],"speaker_ids":null}',
    b'{"schema":"speakerdiff.embeddings.v1","vectors":[[1]],"speaker_ids":[""]}',
    b'{"schema":"wrong","vectors":[[1]],"speaker_ids":null}',
    b"not-json",
])
def test_loader_rejects_bad_schema(tmp_path, raw):
    file = tmp_path / "fixture.json"
    file.write_bytes(raw)
    with pytest.raises(ValueError):
        load_json(file, expected_sha256=hashlib.sha256(raw).hexdigest(), authorized=True)


def test_group_split_manifest_and_scaler(tmp_path):
    data = synthetic(seed=2, dimension=3, groups=10, per_group=2)
    split = split_dataset(data, seed=3)
    split.validate(data)
    assert split.group_disjoint
    sets = [{data.speaker_ids[i] for i in part}
            for part in (split.train, split.validation, split.test)]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert split == split_dataset(data, seed=3)
    assert split != split_dataset(data, seed=4)
    manifest = tmp_path / "split.json"
    manifest.write_text(split.to_json())
    assert json.loads(manifest.read_text())["speaker_disjoint"]
    scaler = Normalizer.fit_training(data, split)
    expected = [sum(data.vectors[i][j] for i in split.train) / len(split.train)
                for j in range(data.dimension)]
    assert scaler.mean == pytest.approx(expected)
    scaler_file = tmp_path / "scaler.json"
    scaler_file.write_text(scaler.to_json())
    reloaded = Normalizer.from_json(scaler_file.read_text())
    assert reloaded == scaler
    for part in (split.train, split.validation, split.test):
        rows = [data.vectors[i] for i in part]
        for original, restored in zip(rows, reloaded.inverse(reloaded.transform(rows))):
            assert restored == pytest.approx(original)


def test_no_labels_explicit_limit_and_constant_dimension():
    data = Embeddings([(x, 7) for x in range(10)], None)
    split = split_dataset(data)
    assert not split.group_disjoint
    assert json.loads(split.to_json())["speaker_disjoint"] is False
    scaler = Normalizer.fit_training(data, split)
    assert scaler.scale[1] == 1
    assert scaler.transform([(10000, 7)])[0][1] == 0
    assert scaler.inverse(scaler.transform([(10000, 7)]))[0] == pytest.approx((10000, 7))
    with pytest.raises(ValueError):
        scaler.transform([(1, 2, 3)])


def test_split_tamper_and_invalid_fraction():
    data = synthetic(dimension=2)
    split = split_dataset(data)
    forged = Split(split.fingerprint, split.seed, True, split.train, split.train, split.test)
    with pytest.raises(ValueError, match="overlap"):
        forged.validate(data)
    with pytest.raises(ValueError, match="belong"):
        split.validate(synthetic(seed=9, dimension=2))
    with pytest.raises(ValueError, match="fractions"):
        split_dataset(data, validation_fraction=0.6, test_fraction=0.4)
