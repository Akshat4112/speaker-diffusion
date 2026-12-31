# Synthetic matched comparison protocol

This benchmark is deliberately confined to invented numeric vectors, not
real speech, speaker identity, privacy or utility evaluation. The CLI
`benchmark-fixture` runs three distinct seeds by default (42, 43, 44),
each with 20 invented vectors of 64 dimensions and ten invented groups.
A seeded group-disjoint split has 12 train, four validation and four test
rows. All methods use the same train-only normalization, seed, sample
count (four), and held-out reference for a given run. The same fixture
MLP trains for four fixed optimizer steps; there is no tuning or selection.

- **Gaussian:** sample standard Gaussian noise and map through estimated
  training mean and symmetric PSD square root of the unbiased train
  covariance. Rank deficiency is permitted. This is a Gaussian assumption,
  not a fitted model of speech identity.
- **Empirical:** seeded resampling with replacement of train rows; expected
  exact training matches are an intentional baseline limitation.
- **Raw DDPM:** samples the fixture's final non-EMA weights.
- **EMA DDPM:** same initial sampling seed and full schedule, using copy-only EMA.
- **EMA DDIM:** same initial sampling seed, EMA weights and four selected
  steps, eta=0. Only fixture speed and statistical metric differences are
  reported, not evidence that DDIM improves real generation quality.

Metrics are computed in the **train-standardized** numeric vector space.
Definitions and known-value tests:

- Biased empirical RBF MMD²: average of K(x,x) plus average of K(y,y)
  minus twice average of K(x,y), including diagonals. The bandwidth squared
  is the median positive pairwise squared distance among train rows, or 1
  for a degenerate constant training set. K(a,b)=exp(-||a-b||²/(2 bandwidth²)).
- Fréchet embedding distance: squared difference in means plus
  tr(Cx+Cy-2 sqrt(sqrt(Cx) Cy sqrt(Cx))), using sample covariance (n-1),
  symmetric eigenvalue decomposition with bounded tolerance and nonnegative
  roundoff handling. The samples are tiny and rank deficient; this plug-in
  estimate is not a robust population-quality metric.
- Mean Euclidean norm and sample covariance trace are descriptive statistics.
  Nearest training row mean Euclidean distance and exact-vector equality
  are separate diagnostics, not a speaker-verification attack.
- Generation latency is measured using elapsed wall clock around each
  method's sampling call, including method-specific overhead but not
  baseline fitting/training or metric evaluation. Shared CPU timing is
  noisy, order is fixed, and there is no throughput/production claim.
- Across three to five distinct seeds, report mean and **sample standard
  deviation** of each metric (not a confidence interval or significance claim).

Only the first seed has a visualization. One PCA is fit to all six equal-size
groups (held-out fixture and five generated methods) using a common centered
matrix, with two shared singular vectors and fixed sign convention. All
points are projected using that same basis, not separately fitted. Tied
singular values can be unstable across implementations. The SVG is generated
from the actual projected fixture coordinates; it carries a fixture label.
No t-SNE/UMAP or real-data plot is claimed.

The output directory must be absent initially. A report JSON, per-seed CSV,
and PCA SVG are written there, followed by a manifest with each file's
SHA-256. A successful CLI receipt binds all files; an interrupted partial
bundle without manifest is not a completed run. Keep artifacts local.
Regression tests verify known metrics, baselines, equal sample counts,
the actual multi-seed CLI run and row/plot/hash consistency.

Outstanding scientific work includes rights-cleared original embeddings,
verified dimensions/speakers/extractor, frozen splits and independent
held-out metrics, much larger sample counts, uncertainty suitable for the
study, baseline tuning discipline, verified real checkpoints, joint t-SNE
if justified, and real speech verification/synthesis/privacy assessment.
Do not declare those complete based on this fixture benchmark.
