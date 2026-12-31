"""Synthetic-only matched baseline/metric/projection engineering benchmark."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
from time import perf_counter
from xml.etree import ElementTree as ET

import torch

from .data import Normalizer
from .training import FixtureConfig, FixtureTrainer


def _matrix(x):
    if not isinstance(x, torch.Tensor) or x.device.type != "cpu" or not x.is_floating_point() or (
        x.ndim != 2 or not 2 <= x.shape[0] <= 128 or not 1 <= x.shape[1] <= 704
    ) or not bool(torch.isfinite(x).all()):
        raise ValueError("expected bounded finite CPU float matrix, at least two rows")
    return x.detach().to(torch.float64)


def _paired(a, b):
    a, b = _matrix(a), _matrix(b)
    if a.shape[1] != b.shape[1]:
        raise ValueError("embedding dimensions differ")
    return a, b


def covariance(x):
    x = _matrix(x)
    centered = x - x.mean(dim=0)
    return centered.T @ centered / (len(x) - 1)


def _psd_sqrt(matrix):
    matrix = (matrix + matrix.T) / 2
    eigenvalues, eigenvectors = torch.linalg.eigh(matrix)
    scale = max(1.0, float(eigenvalues.abs().max()))
    if float(eigenvalues.min()) < -1e-9 * scale:
        raise ValueError("matrix is not numerically PSD")
    return (eigenvectors * eigenvalues.clamp(min=0).sqrt()) @ eigenvectors.T


def frechet_distance(a, b):
    a, b = _paired(a, b)
    ca, cb = covariance(a), covariance(b)
    root = _psd_sqrt(ca)
    middle = _psd_sqrt(root @ cb @ root)
    value = float((a.mean(0) - b.mean(0)).square().sum() + torch.trace(ca + cb - 2 * middle))
    if value < -1e-7 * max(1.0, float(torch.trace(ca + cb))):
        raise ValueError("Frechet estimate outside numerical tolerance")
    return max(0.0, value)


def train_bandwidth_squared(train):
    train = _matrix(train)
    differences = torch.pdist(train).square()
    positive = differences[differences > 0]
    return float(positive.median()) if positive.numel() else 1.0


def mmd_squared(a, b, bandwidth_squared):
    """Biased nonnegative empirical RBF MMD²; bandwidth frozen from train."""
    a, b = _paired(a, b)
    if not math.isfinite(bandwidth_squared) or bandwidth_squared <= 0:
        raise ValueError("positive finite kernel bandwidth required")

    def kernel(x, y):
        return torch.exp(-torch.cdist(x, y).square() / (2 * bandwidth_squared)).mean()

    value = float(kernel(a, a) + kernel(b, b) - 2 * kernel(a, b))
    return max(0.0, value)


def train_neighbors(generated, train):
    generated, train = _paired(generated, train)
    distances = torch.cdist(generated, train).min(dim=1).values
    # Explicit equality rather than distance rounding, deliberately separate.
    exact = (generated[:, None, :] == train[None, :, :]).all(dim=2).any(dim=1)
    return {"nearest_train_mean_l2": float(distances.mean()),
            "exact_train_match_rows": int(exact.sum())}


class TrainBaselines:
    """Gaussian covariance and empirical resampling fit to a verified train split."""
    def __init__(self, dataset, split, scaler):
        split.validate(dataset)
        if scaler != Normalizer.fit_training(dataset, split):
            raise ValueError("scaler does not match training partition")
        self.train = _matrix(torch.tensor(scaler.transform([dataset.vectors[i] for i in split.train]),
                                          dtype=torch.float32))
        self.mean = self.train.mean(dim=0)
        self.root = _psd_sqrt(covariance(self.train))

    def sample(self, method, count, seed):
        if type(count) is not int or not 2 <= count <= 128 or type(seed) is not int:
            raise ValueError("invalid baseline count or seed")
        generator = torch.Generator(device="cpu").manual_seed(seed)
        if method == "gaussian":
            noise = torch.randn((count, self.train.shape[1]), dtype=torch.float64, generator=generator)
            return self.mean + noise @ self.root.T
        if method == "empirical":
            indices = torch.randint(0, len(self.train), (count,), generator=generator)
            return self.train[indices].clone()
        raise ValueError("unknown baseline")


def joint_pca(groups):
    """Fit one common two-dimensional linear projection to equally-sized groups."""
    if len(groups) < 2:
        raise ValueError("need at least two projection groups")
    names = sorted(groups)
    matrices = [_matrix(groups[name]) for name in names]
    if len({tuple(x.shape) for x in matrices}) != 1 or matrices[0].shape[1] < 2:
        raise ValueError("joint projection requires equal sample counts and dimensions >=2")
    combined = torch.cat(matrices)
    centered = combined - combined.mean(dim=0)
    _, _, vectors = torch.linalg.svd(centered, full_matrices=False)
    basis = vectors[:2].T
    # Canonicalize signs; repeated singular values can still rotate a subspace.
    for i in range(2):
        pivot = basis[:, i].abs().argmax()
        if basis[pivot, i] < 0:
            basis[:, i] = -basis[:, i]
    projected = centered @ basis
    count = len(matrices[0])
    return {name: projected[i * count:(i + 1) * count].tolist() for i, name in enumerate(names)}


def _svg(projected):
    colors = ("#1e3a8a", "#b45309", "#0f766e", "#8b5cf6", "#9d174d", "#64748b")
    all_points = [point for values in projected.values() for point in values]
    xmin, xmax = min(x[0] for x in all_points), max(x[0] for x in all_points)
    ymin, ymax = min(x[1] for x in all_points), max(x[1] for x in all_points)
    def tag(root, name, **attrs):
        return ET.SubElement(root, name, attrs)
    svg = ET.Element("svg", {"xmlns": "http://www.w3.org/2000/svg", "viewBox": "0 0 760 420",
                             "role": "img"})
    tag(svg, "title").text = "Joint PCA of invented numeric embedding fixture"
    tag(svg, "desc").text = "All groups fitted together; no evidence of real speaker similarity or privacy."
    tag(svg, "rect", x="0", y="0", width="760", height="420", fill="#ffffff")
    tag(svg, "text", x="30", y="28", fill="#0f172a", **{"font-size": "17"}).text = (
        "Invented fixture: one common PCA, equal sample counts"
    )
    tag(svg, "rect", x="42", y="60", width="455", height="310", fill="#f1f5f9", stroke="#94a3b8")
    for idx, (name, points) in enumerate(sorted(projected.items())):
        color = colors[idx]
        for x, y in points:
            cx = 62 + 415 * (x - xmin) / max(1e-12, xmax - xmin)
            cy = 350 - 270 * (y - ymin) / max(1e-12, ymax - ymin)
            tag(svg, "circle", cx=f"{cx:.3f}", cy=f"{cy:.3f}", r="4", fill=color, **{"fill-opacity": "0.75"})
        tag(svg, "circle", cx="525", cy=str(80 + idx * 35), r="5", fill=color)
        tag(svg, "text", x="540", y=str(85 + idx * 35), fill="#334155",
            **{"font-size": "14"}).text = name
    tag(svg, "text", x="175", y="392", fill="#334155").text = "PC1 (common fit)"
    tag(svg, "text", x="28", y="258", transform="rotate(-90 28 258)", fill="#334155").text = "PC2"
    return ET.tostring(svg, encoding="unicode")


def _measure(generated, heldout, train, bandwidth):
    generated, heldout = _paired(generated, heldout)
    result = {
        "mmd2_biased_rbf": mmd_squared(generated, heldout, bandwidth),
        "frechet_embedding_distance": frechet_distance(generated, heldout),
        "mean_l2_norm": float(generated.norm(dim=1).mean()),
        "covariance_trace": float(torch.trace(covariance(generated))),
        **train_neighbors(generated, train),
    }
    return result


def compare_fixture(seeds=(42, 43, 44)):
    """Run equal-count matched synthetic comparisons; not a scientific benchmark."""
    if not 3 <= len(seeds) <= 5 or len(set(seeds)) != len(seeds):
        raise ValueError("choose three to five distinct seeds")
    records, projection = [], None
    for seed in seeds:
        trainer = FixtureTrainer(FixtureConfig(seed=seed))
        trainer.train_to(4)
        baseline = TrainBaselines(trainer.fixture, trainer.split, trainer.scaler)
        hold = torch.tensor(trainer.scaler.transform([
            trainer.fixture.vectors[i] for i in trainer.split.test
        ]), dtype=torch.float32)
        count = len(hold)
        sample_seed = seed + 100
        bandwidth = train_bandwidth_squared(baseline.train)
        runners = {
            "Gaussian": lambda: baseline.sample("gaussian", count, sample_seed),
            "Empirical": lambda: baseline.sample("empirical", count, sample_seed),
            "Raw DDPM": lambda: trainer.schedule.sample(trainer.model, count, trainer.config.dimension, seed=sample_seed),
            "EMA DDPM": lambda: trainer.generate(count, seed=sample_seed),
            "EMA DDIM": lambda: trainer.generate(count, seed=sample_seed, method="ddim", sampling_steps=4),
        }
        groups = {"Held-out fixture": hold}
        for name, run in runners.items():
            start = perf_counter()
            vectors = run()
            elapsed = perf_counter() - start
            groups[name] = vectors
            records.append({"seed": seed, "method": name, "sample_count": count,
                            "training_rows": len(trainer.x), "kernel_bandwidth_squared": bandwidth,
                            "generation_seconds": elapsed,
                            **_measure(vectors, hold, baseline.train, bandwidth)})
        if projection is None:
            projection = joint_pca(groups)
    metrics = [k for k in records[0] if k not in (
        "seed", "method", "sample_count", "training_rows", "kernel_bandwidth_squared"
    )]
    summaries = []
    for method in sorted({r["method"] for r in records}):
        rows = [r for r in records if r["method"] == method]
        summaries.append({
            "method": method, "seed_count": len(rows),
            "metrics": {key: {"mean": statistics.mean(r[key] for r in rows),
                              "sample_std": statistics.stdev(r[key] for r in rows)} for key in metrics},
        })
    return {
        "schema": "speakerdiff.synthetic-benchmark.v1", "fixture_only": True,
        "seeds": list(seeds), "sample_space": "train-standardized invented numeric vectors",
        "projection": {"method": "joint PCA", "seed": seeds[0], "groups": projection},
        "records": records, "summary": summaries,
        "limitations": "Toy groups, tiny samples and shared CPU timing. No real distribution or privacy claims.",
    }


def write_bundle(path, receipt):
    """Create new local bundle; manifest is written last and binds emitted bytes."""
    path = Path(path)
    path.mkdir()
    raw = json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False).encode()
    report = path / "benchmark.json"
    report.write_bytes(raw)
    csv_path = path / "per-seed.csv"
    with csv_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(receipt["records"][0]))
        writer.writeheader()
        writer.writerows(receipt["records"])
    figure = path / "joint-pca.svg"
    figure.write_text(_svg(receipt["projection"]["groups"]), encoding="utf-8")
    manifest = {"schema": "speakerdiff.synthetic-bundle.v1", "fixture_only": True,
                "sha256": {file.name: hashlib.sha256(file.read_bytes()).hexdigest()
                           for file in (report, csv_path, figure)}}
    (path / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2), encoding="utf-8")
    return manifest
