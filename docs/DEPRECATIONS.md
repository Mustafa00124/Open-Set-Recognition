# Deprecations and Compatibility

Compatibility exists only to support deliberate historical use cases. New experiments should use the current pool-based layouts and current method names. Remove a compatibility path once its source artifacts have been inventoried and are no longer needed.

## Legacy known-preset result layout

Earlier grouped known-class experiments used a result path shaped like:

```text
<dataset>/<N_known>/variantX/Known_<class_ids>/
```

The canonical grouped layout removed the redundant `Known_<class_ids>` path segment, and current large experiments now use pool-oriented conditions such as `pool_A1` or ImageNet pool/version labels. Exact known classes belong in result JSON metadata.

The normal `results/` tree was audited on 2026-07-17: 8,086 result JSON files used no old `Known_*` or `variantX` result path. The normal-result fallback was removed. `geometry_results/diversity/` still contains historical `Known_*` artifact paths and must be handled independently until those artifacts are retired or migrated.

## Retained legacy method options

| Option or format | Why it remains | Preferred replacement |
|---|---|---|
| `p_legacy`, `p_original` | Reproduces the original single-view RandAugment positive ablation. | `pos` or `p_ra` for paired RandAugment. |
| `openmix` / `openmix_og` | Reference on-the-fly OpenMix path for reproducing older behavior; slower than bank-backed training. | `openmix_bank` or `openmix_bank_ra`. |
| Old OpenMix bank roots and 3-type bank files | Allows re-evaluation of historical banks. | Six-type banks in the current bank location. |
| Legacy result method-name normalization | Supports historical flat method folders where suffixes were encoded differently. | Current workspace result layout. |

## Dashboard runtime migrations

The Data page still maps historical Streamlit session labels and root-level similarity job files into current runtime state. These migrations can be removed after all users have restarted the dashboard and no old root-level job files remain.

## Removal checklist

Before removing a legacy path:

1. Inventory the relevant artifact tree, not just source code.
2. Confirm current readers and CLI tools no longer need the format.
3. Remove the fallback and update the relevant docs.
4. Run a representative smoke test using the canonical format.
