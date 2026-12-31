"""Versioned JSON fixtures; never deserialize historical pickle-backed files."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random

MAX_BYTES = 32 * 1024 * 1024
MAX_DIM = 4096
MAX_ROWS = 100_000


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(_):
    raise ValueError("nonfinite JSON value")


def _number(value):
    if type(value) not in (int, float):
        raise ValueError("embedding values must be numeric")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError("embedding value overflows float") from exc
    if not math.isfinite(result):
        raise ValueError("embedding values must be finite")
    return result


def _matrix(rows):
    if not isinstance(rows, (list, tuple)) or not 1 <= len(rows) <= MAX_ROWS:
        raise ValueError("invalid row count")
    if not isinstance(rows[0], (list, tuple)) or not 1 <= len(rows[0]) <= MAX_DIM:
        raise ValueError("invalid embedding dimension")
    dimension = len(rows[0])
    result = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) != dimension:
            raise ValueError("inconsistent embedding shape")
        result.append(tuple(_number(x) for x in row))
    return tuple(result)


@dataclass(frozen=True)
class Embeddings:
    vectors: tuple
    speaker_ids: tuple | None

    def __post_init__(self):
        object.__setattr__(self, "vectors", _matrix(self.vectors))
        if self.speaker_ids is not None:
            if not isinstance(self.speaker_ids, (list, tuple)):
                raise ValueError("speaker_ids must be an array or null")
            ids = tuple(self.speaker_ids)
            if len(ids) != len(self.vectors) or any(
                type(x) is not str or not x.strip() or len(x) > 256 for x in ids
            ):
                raise ValueError("invalid speaker IDs")
            object.__setattr__(self, "speaker_ids", ids)

    @property
    def dimension(self):
        return len(self.vectors[0])

    @property
    def fingerprint(self):
        # Local-only data binding; not proof of provenance or anonymous data.
        payload = json.dumps(
            [self.vectors, self.speaker_ids], separators=(",", ":"), allow_nan=False
        ).encode()
        return hashlib.sha256(payload).hexdigest()


def load_json(path, *, expected_sha256, authorized=False):
    """Load an authorized local JSON file with a preverified SHA-256, never .pt."""
    if authorized is not True:
        raise ValueError("explicit dataset authorization required")
    if type(expected_sha256) is not str or len(expected_sha256) != 64 or any(
        c not in "0123456789abcdef" for c in expected_sha256
    ):
        raise ValueError("expected_sha256 must be a lowercase SHA-256")
    path = Path(path)
    if path.suffix.lower() != ".json" or path.is_symlink() or not path.is_file():
        raise ValueError("expected a regular local JSON file; pickle formats refused")
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES or hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("dataset size limit or SHA-256 mismatch")
    try:
        payload = json.loads(raw, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
    except (UnicodeDecodeError, RecursionError, json.JSONDecodeError) as exc:
        raise ValueError("invalid dataset JSON") from exc
    if type(payload) is not dict or set(payload) != {"schema", "vectors", "speaker_ids"} or (
        payload["schema"] != "speakerdiff.embeddings.v1"
    ):
        raise ValueError("unsupported dataset schema")
    return Embeddings(payload["vectors"], payload["speaker_ids"])


def audit_json(path, *, expected_sha256, authorized=False):
    """Return counts only for a separately authorized, byte-verified JSON corpus."""
    data = load_json(path, expected_sha256=expected_sha256, authorized=authorized)
    counts = Counter(data.vectors)
    conflicting = 0
    if data.speaker_ids is not None:
        identities = defaultdict(set)
        for vector, group in zip(data.vectors, data.speaker_ids):
            identities[vector].add(group)
        conflicting = sum(len(groups) > 1 for groups in identities.values())
    return {
        "schema": "speakerdiff.json-data-audit.v1",
        "file_sha256": expected_sha256, "rows": len(data.vectors),
        "dimension": data.dimension, "numeric_representation": "JSON numbers converted to Python float",
        "distinct_vectors": len(counts),
        "duplicate_vector_rows": sum(n - 1 for n in counts.values()),
        "duplicate_vector_groups": sum(n > 1 for n in counts.values()),
        "speaker_labels_present": data.speaker_ids is not None,
        "distinct_speaker_labels": len(set(data.speaker_ids)) if data.speaker_ids is not None else None,
        "duplicate_vectors_with_conflicting_speaker_labels": conflicting if data.speaker_ids is not None else None,
        "limitations": "Byte/shape/count audit only; source rights, consent, label identity and near-duplicates not verified.",
    }


def synthetic(*, seed=42, dimension=64, groups=10, per_group=3):
    """Invented non-speech numeric fixture, with grouped labels for regression only."""
    if type(seed) is not int or any(type(x) is not int for x in (dimension, groups, per_group)):
        raise ValueError("fixture settings must be integers")
    if not 1 <= dimension <= MAX_DIM or not 3 <= groups or not 1 <= per_group or (
        groups * per_group > MAX_ROWS or dimension * groups * per_group > 1_000_000
    ):
        raise ValueError("invalid synthetic fixture size")
    rng = random.Random(seed)
    vectors, ids = [], []
    for group in range(groups):
        center = [rng.gauss(0, 1) for _ in range(dimension)]
        for _ in range(per_group):
            vectors.append([value + rng.gauss(0, 0.1) for value in center])
            ids.append(f"fixture-{group}")
    return Embeddings(vectors, ids)

def _validate_vector_labels(data):
    if data.speaker_ids is not None:
        identities = defaultdict(set)
        for vector, group in zip(data.vectors, data.speaker_ids):
            identities[vector].add(group)
        if any(len(groups) > 1 for groups in identities.values()):
            raise ValueError("identical vectors assigned to different speaker labels; audit before splitting")


@dataclass(frozen=True)
class Split:
    fingerprint: str
    seed: int
    group_disjoint: bool
    train: tuple
    validation: tuple
    test: tuple

    def validate(self, data):
        if self.fingerprint != data.fingerprint or self.group_disjoint != (data.speaker_ids is not None):
            raise ValueError("split does not belong to dataset")
        parts = (self.train, self.validation, self.test)
        if any(not x for x in parts):
            raise ValueError("empty split partition")
        all_indices = [i for part in parts for i in part]
        if any(type(i) is not int for i in all_indices) or sorted(all_indices) != list(range(len(data.vectors))):
            raise ValueError("partition overlap, missing or invalid indices")
        vector_sets = [{data.vectors[i] for i in part} for part in parts]
        if any(vector_sets[i] & vector_sets[j] for i in range(3) for j in range(i)):
            raise ValueError("exact duplicate vector overlap between partitions")
        _validate_vector_labels(data)
        if data.speaker_ids is not None:
            groups = [{data.speaker_ids[i] for i in part} for part in parts]
            if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
                raise ValueError("speaker overlap between partitions")

    def to_json(self):
        return json.dumps({
            "schema": "speakerdiff.split.v1", "dataset_sha256": self.fingerprint,
            "seed": self.seed, "speaker_disjoint": self.group_disjoint,
            "train": self.train, "validation": self.validation, "test": self.test,
        }, sort_keys=True, indent=2)


def split_dataset(data, *, seed=42, validation_fraction=0.2, test_fraction=0.2):
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    v, t = _number(validation_fraction), _number(test_fraction)
    if v <= 0 or t <= 0 or v + t >= 1:
        raise ValueError("fractions must leave positive training partition")
    grouped = {}
    _validate_vector_labels(data)
    for i, vector in enumerate(data.vectors):
        # Without speaker labels, only exact vector duplicates can be grouped.
        # This is NOT a speaker-disjoint split.
        group = data.speaker_ids[i] if data.speaker_ids is not None else vector
        grouped.setdefault(group, []).append(i)
    keys = sorted(grouped)
    if len(keys) < 3:
        raise ValueError("at least three speaker groups or distinct-vector groups required")
    nv, nt = max(1, int(len(keys) * v)), max(1, int(len(keys) * t))
    if nv + nt >= len(keys):
        raise ValueError("fractions create an empty training partition")
    random.Random(seed).shuffle(keys)
    def rows(group_keys):
        return tuple(sorted(i for key in group_keys for i in grouped[key]))
    result = Split(data.fingerprint, seed, data.speaker_ids is not None,
                   rows(keys[nv + nt:]), rows(keys[:nv]), rows(keys[nv:nv + nt]))
    result.validate(data)
    return result


@dataclass(frozen=True)
class Normalizer:
    mean: tuple
    scale: tuple
    train_binding: str

    def __post_init__(self):
        mean = tuple(_number(x) for x in self.mean)
        scale = tuple(_number(x) for x in self.scale)
        if not mean or len(mean) != len(scale) or any(x <= 0 for x in scale):
            raise ValueError("invalid scaler")
        if type(self.train_binding) is not str or len(self.train_binding) != 64 or any(
            x not in "0123456789abcdef" for x in self.train_binding
        ):
            raise ValueError("invalid training binding")
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "scale", scale)

    @classmethod
    def fit_training(cls, data, split):
        split.validate(data)
        columns = list(zip(*(data.vectors[i] for i in split.train)))
        mean = tuple(math.fsum(col) / len(col) for col in columns)
        variance = tuple(math.fsum((x - m) ** 2 for x in col) / len(col)
                         for col, m in zip(columns, mean))
        scale = tuple(math.sqrt(x) if x > 0 else 1.0 for x in variance)
        binding = hashlib.sha256(split.to_json().encode()).hexdigest()
        return cls(mean, scale, binding)

    def _apply(self, vectors, inverse):
        rows = _matrix(vectors)
        if len(rows[0]) != len(self.mean):
            raise ValueError("scaler dimension mismatch")
        if inverse:
            return _matrix([[x * s + m for x, m, s in zip(row, self.mean, self.scale)]
                            for row in rows])
        return _matrix([[(x - m) / s for x, m, s in zip(row, self.mean, self.scale)]
                        for row in rows])

    def transform(self, vectors):
        return self._apply(vectors, False)

    def inverse(self, vectors):
        return self._apply(vectors, True)

    def to_json(self):
        return json.dumps({
            "schema": "speakerdiff.normalizer.v1", "mean": self.mean,
            "scale": self.scale, "train_binding": self.train_binding,
        }, sort_keys=True, allow_nan=False)

    @classmethod
    def from_json(cls, raw):
        value = json.loads(raw, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
        if type(value) is not dict or set(value) != {"schema", "mean", "scale", "train_binding"} or (
            value["schema"] != "speakerdiff.normalizer.v1"
        ):
            raise ValueError("invalid scaler schema")
        if not isinstance(value["mean"], list) or not isinstance(value["scale"], list):
            raise ValueError("invalid scaler arrays")
        return cls(value["mean"], value["scale"], value["train_binding"])
