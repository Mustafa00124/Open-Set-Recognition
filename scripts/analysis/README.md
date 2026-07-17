# Post-evaluation Analysis Tools

These one-off research utilities are organized by question rather than by the
temporary output directory they write to. They expect existing dashboard cache
snapshots and/or experiment results; they do not train models.

- `pool_similarity/` measures the relationship between known-class-pool
  similarity and OSR performance for CIFAR-10 and MNIST. Run the base analysis
  before `cifar10_followup.py`, which consumes the base CIFAR output.
- `post_eval/` contains cross-run correlation analyses, MNIST known/unknown
  similarity ranking, and pair-to-trio intervention analysis.

All generated CSV, HTML, plot, and log artifacts are written under
`.tmp_analysis/` and intentionally ignored by Git. The directories are created
automatically by the base scripts. Run these tools from the repository root,
for example: `python scripts/analysis/pool_similarity/cifar10.py`.
