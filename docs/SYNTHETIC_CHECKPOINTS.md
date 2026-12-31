# Synthetic checkpoint/resume protocol

All inputs are invented numeric vectors; no real speech, legacy data, pretrained
weights or model quality claims. This is engineering evidence for the
checkpoint and CLI issues, not a released model artifact.

The supported CPU fixture fixes the architecture configuration (64, 128 or
704 dimensions; MLP or U-Net), seed, synthetic dataset, grouped split,
train-only scaler, cosine 8-step schedule, Adam learning rate, EMA decay
and full-batch training. Up to 50 optimizer steps are permitted. A resumed
training call takes the **total target step** rather than an extra step count.

The `speakerdiff.checkpoint.v1` envelope contains a canonical typed JSON
payload and SHA-256 of that payload (not the whole file). It represents
tensors as bounded shape/dtype/numeric arrays, dictionaries as unique typed
key/value pairs, tuples/lists distinctly, and finite primitives. Only a
small CPU tensor dtype allowlist and 16 MiB checkpoint size are permitted.
No `torch.load`, pickle, arbitrary callable or object constructor is used.
The reader requires a separately recorded expected payload hash, and no
overwrites are allowed by the atomic local save. This provides corruption
detection and bounded type validation, not an authenticity certificate; a
checksum alone cannot establish trustworthy origin or model provenance.

State contains the exact fixture configuration, corpus/split binding, scaler,
schedule, completed loss history, model parameters, all Adam moment tensors
and step counters, EMA state, and the explicit CPU generator state. It records
the actual PyTorch/Python/platform/thread count and a digest over the
training/normalization/model/checkpoint/CLI source files. A restore refuses
mismatched runtime, configuration, source or data, incomplete optimizer state,
unexpected shape/dtype or invalid counters. No mixed precision or gradient
scaler is used for this float32 CPU-only protocol. The experiment is not a
general-purpose checkpoint format for uncontrolled external weights.

Generation samples only from a successfully restored synthetic EMA copy.
The SDK returns a tensor; the CLI prints a receipt with count/shape, method
and SHA-256 of the generated JSON bytes. Optional `--output` creates a new
local `speakerdiff.embeddings.v1` file with invented vectors and no speaker
IDs. Generated vectors are separate from weights and optimizer state.

Regression tests include two actual architectures with continuous four-step
training versus two steps, persisted checkpoint, restored state and two more
steps. They require exact same loss history, model and EMA tensors, RNG
state, final checkpoint payload SHA and generated values. A fresh-process
CLI test independently starts, resumes and generates from files, checks
the same final checkpoint digest and generated file hash, and reloads the
output through the bounded JSON data API. Invalid checksum, changed runtime,
incomplete optimizer state, unrecognized object/tensor types, nonfinite
values and attempted overwrite are rejected.

These tests are limited to the exact CPU package environment and invented
data. Do not equate reproducible fixture optimization with actual scientific
performance, speaker privacy, synthesis, licensed model availability,
native GPU/MPS support or real dataset approval.
