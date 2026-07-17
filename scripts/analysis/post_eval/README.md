# Cross-run and MNIST Post-evaluation Tools

- `main_correlations.py`: broad cross-run performance/similarity correlations.
- `rank_unknown_similarity_pairs.py`: ranks custom-embedding unknown-class
  similarity pairs.
- `mnist_digit_similarity_rankings.py`: produces MNIST digit-to-unknown
  rankings from cached semantic-pair data.
- `mnist_pair_to_trio_interventions.py`: compares MNIST pair-to-trio pool
  interventions.

These utilities write their artifacts to `.tmp_analysis/post_eval_main_correlations/`.
