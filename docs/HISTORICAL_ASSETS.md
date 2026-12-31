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
`docs/requirements-legacy.txt.archive` (an archival text artifact, not an
installable dependency manifest); the root requirements file now explicitly
directs users to the supported source package and CPU lock. Legacy scripts
remain untouched, unsupported and explicitly excluded from the modern path.
Do not execute the historical workflow or load any serialized historical data
without verified provenance and rights.

## Metadata-only audit

See [historical asset metadata](historical-asset-manifest.json) for exact
tracked Git object IDs and byte counts at the preserved source revision.
This is tree metadata only; no dataset, image, reference or binary bytes were
opened or rehosted. Identical Git object ID for nominal 64D and 128D files is
conclusive duplicate-file metadata, not confirmation of their dimensions.
All three pickle-backed historical embedding paths are retired from the
supported execution path but preserved unchanged in Git pending an owner
rights/retention decision. Do not claim that they have been safely inspected
or removed from historical public references.

To audit a separately authorized **JSON** corpus (not those historical
files) with a preverified file-byte SHA-256:

```bash
speakerdiff audit-json /private/authorized-example.json --sha256 HASH --authorized
```

The output includes actual loaded counts and dimension, exact vector
duplicate groups and conflicts between duplicate vectors and supplied speaker
labels. It excludes embeddings and speaker IDs. Keep this aggregate local
until rights/publication clearance. For data without labels no speaker-disjoint
claim is possible. Exact duplicate-vector grouping prevents identical decoded numeric vectors across test/train partitions; it does not assess near-duplicates,
true identity or consent. No real corpus has been audited here.
