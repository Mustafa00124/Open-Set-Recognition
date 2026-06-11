# Dashboard Cache

This folder stores disposable derived artifacts for dashboard views. The source
of truth remains the experiment output under `results/`, especially
`result_json/results_seed_*.json`.

Generated cache files are intentionally ignored by Git. They can be deleted at
any time; the dashboard will rebuild them when the relevant view is opened or
when the Results cache maintenance page recomputes stale entries.

## Results Cache

Runtime files live under `dashboard/cache/results/`.

- `average_graphs/`: averaged Results graph PNGs generated from `train_loss`
  and `val_history` in result JSON files.
- `insights/`: cached JSON payloads for expensive Results insight tables.
- `fingerprints/`: cache registry and source-result snapshots.

## Fingerprint Intent

The fingerprint registry records which source result JSON files produced each
derived cache file. For every registered cache entry it stores:

- derivative cache path,
- cache kind and parameters,
- linked source result JSON paths,
- source file size and modification time,
- source fingerprint hash.

When source result JSON files change, the Results cache page can identify which
derived cache entries are stale. Averaged graph caches can be regenerated from
their registered source paths. Stale JSON table/insight caches are removed so
the owning Results view recomputes them from current source data on next use.
