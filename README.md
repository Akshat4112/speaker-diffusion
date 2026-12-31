# SpeakerDiff

**Diffusion-based speaker embedding generation for speech privacy research.**

A research prototype for numeric speaker-embedding diffusion. This repository does **not** establish speaker anonymization, intelligibility preservation, or resistance to speaker verification attacks. It does not generate speech waveforms. The supported development path uses invented numeric vectors; no pretrained weights, real speaker embeddings or speech are needed.

## Development path

| Component | Status in this development slice |
| --- | --- |
| Source package and CLI | Import-safe; bounded synthetic commands |
| Group-disjoint splits and train-only scaler | Implemented for validated vectors; real-source clearance pending |
| Epsilon-conditioned MLP and shape-safe 1-D U-Net | Synthetic architecture checks |
| DDPM fixed posterior variance / DDIM | Reference equations and CPU smoke tests; not a trained scientific model |
| EMA | Copy-only sampling and state validation |
| Synthetic local checkpoint/resume and inference SDK/CLI | Verified by fresh-process CPU tests |
| Matched Gaussian/empirical/diffusion fixture comparison, metrics and common PCA | Invented-vector engineering benchmark only |
| Real checkpoint training, independent EER/WER and anonymization | Not demonstrated |
| Dataset/model licensing, publication and deployment | Pending owner and rights review |

## Quickstart (source-only)

Use a sparse checkout to avoid acquiring the unverified legacy binaries:

```bash
git clone --filter=blob:none --no-checkout https://github.com/Akshat4112/speaker-diffusion.git
cd speaker-diffusion
git sparse-checkout init --no-cone
git sparse-checkout set /src/ /tests/ /docs/ /README.md /pyproject.toml /requirements/ /.gitignore
git checkout main
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: --no-deps -r requirements/dev.lock
python -m pip install --no-build-isolation --no-deps -e .
speakerdiff fixture --dimension 64 --seed 42
```

The core runtime has no third-party dependencies. For the optional CPU training smoke, use the [official PyTorch CPU wheel index](https://download.pytorch.org/whl/cpu) and the [PyTorch 2.16 release](https://pytorch.org/blog/pytorch-2-16-release-blog/):

```bash
python -m pip install --only-binary=:all: --no-deps --index-url https://download.pytorch.org/whl/cpu -r requirements/cpu-linux-py312.lock
python -m pip check
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 speakerdiff smoke --dimension 64 --architecture mlp
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 speakerdiff smoke --dimension 64 --architecture unet
```

The CLI reports numeric fixture training losses, counts, parameter count and output shapes. These are engineering checks only. The optional PyTorch install uses an exact version lock including transitive dependencies resolved and tested on Linux x86_64 / CPython 3.12. This is a version lock, not a byte-authenticity claim. Linux x86_64 CPU is the intended CI target; no CUDA/MPS or native macOS claims. The standard library core has Python 3.11/3.12 test targets. PyTorch can emit a NumPy-unavailable warning; the bounded fixture path does not use NumPy.

## Synthetic checkpoint and resume

The optional CPU path can now persist a bounded **invented-data** training
checkpoint, resume its exact optimizer/EMA/RNG state, and generate vectors
from the selected local checkpoint. This is a private local engineering
utility, not real trained speaker weights. Choose a new ignored output
directory and do not commit generated files.

```bash
mkdir -p checkpoints
speakerdiff train-fixture --steps 2 --checkpoint checkpoints/first.json
# Replace HASH with checkpoint_payload_sha256 returned by the first command.
speakerdiff train-fixture --steps 4 --resume checkpoints/first.json \
  --resume-sha256 HASH --checkpoint checkpoints/resumed.json
# Replace NEW_HASH with the second command's checkpoint_payload_sha256.
speakerdiff generate-fixture --checkpoint checkpoints/resumed.json --sha256 NEW_HASH \
  --method ddim --sampling-steps 4 --count 4 --output checkpoints/fixture-vectors.json
```

Set `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` consistently for these CPU commands.
The SDK also exposes `FixtureTrainer` and `FixtureConfig`. Only the explicit
synthetic checkpoint format is accepted; legacy pickle files and real-corpus
checkpoints are refused. See [checkpoint protocol](docs/SYNTHETIC_CHECKPOINTS.md)
for exact state, validation and reproducibility limits.

## Synthetic comparison bundle

After the locked CPU install, run one local bounded comparison:

```bash
mkdir -p outputs
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 speakerdiff benchmark-fixture \
  --output-dir outputs/synthetic-comparison
```

This produces a new local JSON and CSV metric bundle, one jointly fitted
PCA SVG for equal-count groups, and a manifest of exact file hashes. The
five methods (Gaussian, empirical, raw DDPM, EMA DDPM, EMA DDIM) are
compared across three synthetic seeds with matched inputs and sample
counts. See [benchmark definitions](docs/SYNTHETIC_BENCHMARK.md). These are
tiny invented numeric fixtures, not a basis for a scientific performance
claim, speaker anonymization or privacy. No generated files need be committed.

## Architecture and protocol

```mermaid
flowchart LR
  A[Authorized JSON or invented fixture] --> B[Validated vectors]
  B --> C[Grouped train / validation / test split]
  C --> D[Train-only scaler]
  D --> E[Forward diffusion]
  E --> F[Timestep-conditioned epsilon model]
  F --> G[Training MSE]
  F --> H[EMA copy]
  H --> I[DDPM or DDIM sampler]
  I --> J[Numeric embeddings]
```

See [mathematics and data contracts](docs/MODERN_PIPELINE.md) for formulas, dimension and dtype checks, split limitations and migration. No model or dataset files are required by the package. The legacy experiment under `code/` and historical figures are retained unchanged for provenance, not as the supported entry point. Do not execute legacy `code/main.py` or load serialized `.pt` data before source and rights review.

## Historical assets and limitations

See [historical asset inventory and metadata-only manifest](docs/HISTORICAL_ASSETS.md). The optional `audit-json` command accepts only an explicitly authorized regular JSON file and preverified SHA-256; it returns aggregate counts, not raw vectors or labels. The nominal 64D and 128D files have the same Git blob identity; this does not prove a separate 128D dataset. Shapes, provenance, speaker IDs and rights for all historical embeddings remain unverified. Historical t-SNE plots used separate fits and separately normalized vectors, so they cannot establish shared-space similarity or privacy.

Future research requires an approved speaker-disjoint corpus, pinned source/encoder, matched baselines, independent privacy and utility metrics, and artifact/release rights. No public model, package, deployment or release is being made here.

## Responsible use and rights

No code license or historical data/model redistribution permission is established. Public availability is not permission. Do not make privacy guarantees or use the system to impersonate real people. Retain all real derived artifacts privately until provenance and rights are verified.

## References

- Ho et al. [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239), 2020.
- Song et al. [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502), 2021.
- Nichol and Dhariwal. [Improved Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2102.09672), 2021.
