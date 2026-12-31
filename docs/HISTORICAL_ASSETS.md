# Historical research assets and repository hygiene

This document records which existing research artifacts are intentionally kept
while cleaning machine-generated files from the version-controlled project.
This is a preservation inventory, **not** an endorsement of the data's
provenance, accuracy, redistribution rights, or anonymity properties.

## Kept in version control

- `dataset/embedding_vectors_as_list64.pt`: serialized legacy embeddings used
  by the historical training script. Treat as trusted-only PyTorch serialization;
  its contents, speaker metadata, consent, and license require the SD-006 audit.
- `dataset/embedding_vectors_as_list128.pt`: intentionally retained for
  provenance, but has the **same Git blob SHA** as the nominal 64D file. It is
  not evidence of an independently validated 128-dimensional dataset.
- `dataset/704dim_embeds.pt`: legacy serialized embedding asset; shape, source,
  rights, and compatibility remain unverified.
- `figures/`: historical experiment plots and architectural illustrations.
  Existing tracked images are preserved exactly. The old real/generated t-SNE
  comparison was made from separate projections and is not a valid shared-space
  comparison or a demonstrated speaker-privacy result.
- `references/`: historical literature attachment retained unchanged;
  permission to redistribute this attachment has not been independently
  established and must be reviewed under SD-005/SD-006.

## Removed from the current branch

- Tracked `code/__pycache__/*.pyc`: Python interpreter bytecode that is
  reproducible locally and must not be part of source control.
- `.idea/.gitignore`: editor-local JetBrains project configuration.

No dataset, historical plot, source script, or literature attachment is
removed by this cleanup. No history rewrite is performed. The removed files
remain recoverable from earlier Git revisions, and the repository's existing
Git history stays intact.

## Future generated outputs

The root `.gitignore` now excludes Python caches, local environments,
editor-specific files, generated sampling trajectories under
`GeneratedEmbeddings/`, W&B run directories, and new training plots with
`before*`, `after*`, and `After DDM Both *` names under `figures/`.

**Important:** `.gitignore` does not untrack already committed files. The
historical plots therefore remain visible in Git, even when their filenames
match a newly added ignore pattern. New research figures intended for
publication should be explicitly reviewed and added deliberately.

## Verification

After merging SD-002, verify the tracked tree with:

```bash
git ls-files | grep -E '(^|/)__pycache__/|\.py[co]$|^\.idea/'
# Expected: no output (exit status 1 from grep)

git check-ignore -v code/__pycache__/example.pyc .idea/workspace.xml \
  GeneratedEmbeddings/generated.pt figures/before-run.png
# Expected: all four paths match the new ignore rules.
```

The historical dependency file was preserved byte-for-byte as
`docs/requirements-legacy.txt`; the root requirements file now explicitly
directs users to the supported source package and CPU lock. Legacy scripts
remain untouched, unsupported and explicitly excluded from the modern path.
Do not execute the historical workflow or load any serialized historical data
without verified provenance and rights.
