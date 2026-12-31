# Synthetic research development protocol

This is not a measured real-speaker experiment. The optional PyTorch path trains an
epsilon estimator on a bounded, invented numeric fixture on CPU. It neither reads
nor reproduces any real speaker or waveform. All existing research assets and
legacy scripts remain unchanged, and no new rights are granted.

## Data and normalization

A separate versioned JSON input API supports only a local, authorized regular
JSON file with a preverified lowercase SHA-256, capped at 32 MiB. Required keys:
`schema` (`speakerdiff.embeddings.v1`), `vectors` (nonempty finite rectangular
numeric array), `speaker_ids` (same-length array of nonblank strings, or null).
See `speakerdiff.data.load_json`. The loader refuses pickle formats and unknown
schemas and checks the actual bytes before parsing. It does not verify rights.
No legacy converter is provided. Unknown serialized data are never loaded.
The `audit-json` CLI reports only file-bound aggregate shape/count/duplicate
statistics for separately authorized JSON, never raw vectors or labels.

The deterministic split shuffles sorted speaker groups (or equal-vector groups when
labels are unavailable), assigns whole groups to nonempty partitions and binds
the index manifest to the exact normalized data fingerprint. Split fractions apply to **groups**, not rows (speaker groups or exact-vector groups). No speaker-disjoint claim is made without labels; group IDs must themselves be
trustworthy. Exact duplicates across partitions are rejected, and an identical
vector assigned different speaker labels blocks splitting until audited. This does
not detect near-duplicates or prove label identity.
Save `split.to_json()` in your private workspace. `Normalizer.fit_training`
validates that split, fits dimension-wise population mean and standard
deviation only on train, and uses scale 1 for constant dimensions. Its versioned
JSON stores statistics and a training split hash. Reload via
`Normalizer.from_json`, then transform validation/test/generated data with the
same fitted scaler and inverse-transform generated values as necessary.
Neither the split manifest nor scaler is necessarily safe to publish.

## Mathematics (zero-based indexing)

For beta[t] in (0,1), alpha[t] = 1-beta[t], A[t] = product(alpha[0:t+1]).
The forward transition marginal is
`x_t = sqrt(A[t])*x0 + sqrt(1-A[t])*eps`, eps standard Gaussian. Minimize
mean squared error between eps and the timestep-conditioned epsilon estimator.
The cosine schedule uses the offset 0.008 from Nichol and Dhariwal (2021)
and caps beta at 0.999. If terminal signal A[T-1] exceeds 0.01, the sampler
refuses standard Gaussian initialization.

For DDPM with fixed-small posterior variance, define A[-1] = 1:

- mean = (x_t - beta[t]/sqrt(1-A[t])*eps_theta)/sqrt(alpha[t])
- variance = beta[t]*(1-A[t-1])/(1-A[t])
- x_(t-1) = mean + sqrt(variance)*z, z standard Gaussian.

At t=0 variance is exactly zero; there is no final-step noise. This intentionally
changes the unsafe legacy final-step stochastic behavior. Timesteps, dtype,
device, shape and finiteness are checked. Schedule coefficients are created in
float64 by default and extracted to match the model tensor. Only CPU tests are
in scope.

For DDIM (Song et al., 2021), use decreasing selected indices t>s, with s=-1
denoting the clean sample. Estimate x0 = (x_t-sqrt(1-A[t])*eps)/sqrt(A[t]).
sigma² = eta²*(1-A[s])/(1-A[t])*(1-A[t]/A[s]).
The update is sqrt(A[s])*x0 + sqrt(1-A[s]-sigma²)*eps + sigma*z.
With eta=0 the same checkpoint and seed produces the same synthetic output.
No comparative scientific speed or generation-quality claim is made.

The MLP retains the multiplicative timestep embeddings of the legacy model;
its new parameter names are not checkpoint-compatible. The alternative 1-D
U-Net uses convolutional downsampling, exact target-size upsampling, skip
connections and learned timestep conditioning rather than the old hardcoded
11-channel architecture. Tests establish shape and conditioning for 64/128/704
numeric dimensions, not genuine verified source dimensions. Convolution over
adjacent embedding coordinates is only an architecture hypothesis. The
synthetic CLI reports actual parameter counts and both samplers' output shape.

EMA tracks detached floating state via decay, copies nonfloating buffers and
never modifies training weights when sampling. Its in-memory state round-trip
and CPU float32/64 are tested. The [synthetic local checkpoint protocol](SYNTHETIC_CHECKPOINTS.md) additionally
binds complete Adam/EMA/RNG state for the bounded CPU fixture; no real corpus
or general checkpoint is authorized.

## Migration and remaining gates

The original `code/` scripts and archived `docs/requirements-legacy.txt.archive` are historical only.
Do not install that old environment as a supported stack; it contains the
sklearn shim and unreviewed stale pins, W&B, and unsafe serialization. The
source package has a separate CPU path, no remote logging, and no training on
import. The CPU, development and advisory-tool third-party package versions are
pinned to the actual resolved versions in separate version locks. No source
builds, package publishing or model acquisition are needed. PyTorch's NumPy
warning is expected for this optional-dependency-free tensor smoke; no NumPy
operations are used. CI uses
source-only checkout, verifies a wheel's contents, runs pytest and lint, and
attempts advisory review of resolved external packages. This is not a security
certification or branch-protection change.

Still required: exact source/license and safe dataset audit; genuine authorized
data extraction/validation; controlled real benchmark and durable CPU/GPU compute;
real-run checkpoint provenance, resource/resume validation; statistical
benchmarks, shared projections, speech encoders/synthesis, privacy/utility
evaluation; deployment/release and explicit rights review. Real-data or
scientific acceptance criteria remain open rather than treating fixture
checks as research results.
