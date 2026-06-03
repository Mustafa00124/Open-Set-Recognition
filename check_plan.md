# ML codebase verification plan

This document tracks a **file-by-file** pass over the machine-learning path (excluding the dashboard) to find logic bugs—especially **label/index mismatches**, **wrong tensor shapes**, and **metric definitions that disagree with training**.

It also includes a **cross-cutting checklist** (data → training loop → loss curves → visualization → train/eval labels → metrics → baselines) for what to verify and what signals suggest problems.

A global CLI flag **`--debug_invariants`** exists (default: off). As each file is reviewed, we add optional asserts / one-shot traces gated on that flag. Until then, the flag does nothing.

---

## End-to-end expected flow (reference)

1. **Config** (`main.py`): Resolve `known_classes`, `k`, `integration_mode` (none / k / k+1 / kk / contrastive / openmix), `out_dim` (k, k+1, or 2k).
2. **Data** (`dataloader.py`): Train loader = **only known** images; labels **remapped to 0…k−1**. Test loader = **full** test set; labels stay **dataset-native** class indices.
3. **Training** (`algorithms.py`, `Baselines/*`): Map batch labels to **CE targets** (e.g. k+1: `y+1` for positives, `0` for negatives). Forward produces logits of shape `(N, out_dim)`.
4. **Evaluation** (`evaluation.py`): Build `known_mask` from **original** test labels vs `known_classes`; compute CS/OS/AUROC/BLS/EVT with the **same** head semantics as training.

Any break in the chain (remap vs argmax space, unknown head index, MLS slice) shows up as “absurd” metrics or silent wrong subsets.

---

## Cross-cutting checklist (what to verify and how to get signal)

Use this **throughout** the file-by-file review—not only inside `dataloader.py`. It complements per-file notes below.

### A. Data loading and transforms (before / beside training)

| What to verify | Why it matters | How to get confidence |
|----------------|----------------|------------------------|
| Train set is known-only, correct size | Unknowns in train would invalidate OSR | Compare `len(train_ds)` to expected count from `known_classes`; assert non-empty. |
| Train labels after remap are `0…k−1` | Wrong range → CE nonsense | Histogram or `min`/`max`/`unique` on one full epoch or scripted pass. |
| Test set is full test split; labels stay **native** | Eval masks depend on original IDs | Spot-check `test_loader` batch: mix of known + unknown classes. |
| Transforms match intent (aug, normalize, spatial size) | Silent shape / domain mismatch | Compare tensor shape after `transform` to model input; doc expected resolution per dataset. |
| **Random visualization of batch samples** | Catches wrong pairs, wrong aug, grayscale/RGB confusion | Save or show a few `(image, label)` grids per run (fixed seed); labels should match visible class. |

### B. Training loop (epochs, forward, backward)

| What to verify | Why it matters | How to get confidence |
|----------------|----------------|------------------------|
| Every epoch runs when expected | Skipped epochs → wrong curves, wrong early stop | Log `epoch` each step; `total_epochs` matches CLI; `eval_every` doesn’t skip the final epoch unintentionally. |
| `len(dataloader)` × epochs matches expectations | Incomplete passes | Optional counter of optimizer steps vs formula. |
| Forward and backward each step | “No grad” or forgotten `loss.backward()` → flat wrong behavior | `loss.requires_grad` on first batch; one step with `grad` non-None on head; no accidental `torch.no_grad()` in train path. |
| Loss is finite and not NaN/Inf | Broken data or numerics | Assert or log in `debug` mode; clip/grad issues show up here too. |

### C. Loss curves (post-hoc and during runs)

| Signal | Possible interpretation |
|--------|-------------------------|
| Flat from start | Wrong labels, no grad, LR too small, or frozen backbone by mistake. |
| Sudden spike / NaN | LR, exploding grad, bad batch, or dtype mismatch. |
| Train ↓ but val CS/OS flat or random | Wrong eval split, label mismatch eval vs train, or wrong `known_classes` in eval. |
| Pos vs neg loss (if logged separately) | If one branch never moves, negative pipeline or weight may be wrong. |

Saved plots (`loss_and_scores_seed_*.png`, etc.) are a good **first pass** sanity check before diving into code.

### D. Label consistency: training ↔ evaluation

| What to verify | Why it matters | How to get confidence |
|----------------|----------------|------------------------|
| Same `known_classes` and `k` in train and eval | Classic source of “good train, absurd test” | Single source of truth (e.g. `args` / JSON) in `main`; no duplicate recomputation with different order. |
| **Train:** `y` in 0…k−1 vs **CE target** (e.g. `y+1` for k+1) | Same bug class as fixed BLS | Trace one batch: `y`, `y_pos`, `logits.shape[1]`, `argmax` vs `y_pos`. |
| **Eval:** test labels are **original** dataset IDs; masks use `known_classes` | Dataloader contract | Assert eval never sees remapped train-only labels. |
| OpenMix / negatives: rows align with labels | Concatenation bugs | Shape checks on stacked batches. |

### E. Evaluation metrics (formulas and subsets)

| What to verify | Why it matters | How to get confidence |
|----------------|----------------|------------------------|
| CS / OS / unknown-only use the correct subsets | Wrong subset → misleading tables | Read `evaluation.py` + docstrings; cross-check one toy tensor. |
| AUROC / AUPR / FPR95: score direction, scale 0–1 vs 0–100 | Already partially audited | Spot-check vs `sklearn` on tiny synthetic scores; document scale in JSON. |
| BLS / EVT on MLS (k+1) | Fixed in code; re-verify after changes | Threshold train vs test use same MLS definition. |
| OSCR definition matches paper / project convention | Easy to mis-wire | Compare one manual example. |

### F. Baselines and methods (implementation vs performance)

| What to verify | Why it matters | How to get confidence |
|----------------|----------------|------------------------|
| “None” / positive-only vs negative methods order roughly as expected | Wildly inverted ranking → wrong integration | Compare runs with same `hparams` and seed where possible. |
| Loss components (CE, neg, contrastive) scale sensibly | Missing λ or double-counting | If logged separately, they should move; sum matches total. |
| OpenMix vs standard k+1 negatives | Different pipelines | Separate checklist per method; don’t mix metrics across incompatible configs. |

**Performance and loss alone are not proofs**, but they are **fast red flags** when something is disconnected (e.g. loss drops but AUROC stays ~0.5).

---

## Recommended file order

| Order | File(s) | Why this order |
|-------|---------|----------------|
| **1** | `dataloader.py` | **Source of truth** for train vs test label spaces; mistakes here poison everything downstream. |
| **2** | `main.py` (+ `experiments/known_layouts.py`) | Wires `out_dim`, `integration_mode`, `known_classes`; must match dataloader `k`. |
| **3** | `algorithms.py` | Loss targets vs logits (`y+1`, negative class 0, kk offsets); highest risk after data. |
| **4** | `Baselines/custom_negatives.py`, `Baselines/openmix_train.py` | Negative/OpenMix batches and label pairing. |
| **5** | `evaluation.py` | Metrics, masks, BLS/EVT/MLS (partially fixed already). |
| **6** | `models.py` (or wherever `build_model` lives) | `out_dim` vs actual linear head size. |
| **7** | `latent_visualization.py`, `latent_metrics_utils.py` | Embeddings and auxiliary metrics (if used for research claims). |
| **8** | `result_reader.py` | **Read-only**: JSON keys and fallbacks—wrong keys look like “missing metrics,” not training bugs. |

---

## Per-file: logic, risks, and planned debug checks

### 1. `dataloader.py`

- **Role:** Build `train_loader` (known-only, remapped labels) and `test_loader` (full classes, original labels).
- **Expected flow:** `known_classes` → filter train → `class_to_idx` remap → `y_train ∈ {0,…,k−1}`. Test: `y_test` ∈ original dataset range; eval uses `known_classes` set for masks.
- **Potential problems:** Off-by-one remap; unknown classes accidentally in train; `drop_last` / batch size hiding empty batches; inconsistent handling across datasets (CIFAR vs MNIST vs TinyImageNet).
- **Debug checks (TBD when we visit this file):** Assert train label range; assert train labels never outside `0..k-1`; optional count of train per remapped class; test batch: split counts known vs unknown vs `known_classes`.

---

### 2. `main.py` + `experiments/known_layouts.py`

- **Role:** Parse CLI; set `known_classes`, `k`, `integration_mode`, `out_dim`, OpenMix vs negatives; call loaders and training.
- **Expected flow:** Single consistent `k = len(known_classes)`; `out_dim` matches `integration_mode` (k / k+1 / 2k); `args` passed through to train/eval.
- **Potential problems:** OpenMix forces k+1 while another path assumes `k`; `use_kplus1` vs `neg_integration` disagree; `eval_train_loader` for BLS uses same train distribution as training.
- **Debug checks (TBD):** Log resolved `out_dim`, `integration_mode`, `k` once at startup when `--debug_invariants`.

---

### 3. `algorithms.py`

- **Role:** `train_osr_centralized`: CE targets, negative losses, validation hooks, `evaluate_centralized_osr` during training.
- **Expected flow:** Positives: `y_pos = y+1` if k+1 else `y`; negatives: class `0` for k+1 unknown head; kk: `y_neg = y_rep + k`; row counts `out_pos`/`out_neg` aligned with `y_*`.
- **Potential problems:** Same class of bug as fixed BLS: comparing dataset `y` to logits without `+1`; wrong `criterion` input shape; contrastive branch using wrong slice.
- **Debug checks (TBD):** Per-batch assert on target range vs `out_dim`; assert `loss` finite; first batch trace optional.

---

### 4. `Baselines/custom_negatives.py`

- **Role:** Generate negative tensors and possibly labels for negative-based methods.
- **Potential problems:** Batch size mismatch with `y`; wrong device/dtype; permutation/grid inconsistent with train image size.
- **Debug checks (TBD):** Shape alignment with `x`/`y`; no NaNs after transform.

---

### 5. `Baselines/openmix_train.py`

- **Role:** OpenMix augmentations and k+1 CE (unknown = 0, known = 1…k).
- **Potential problems:** Label tensor for mixed batches misaligned with concatenated images; GrabCut subset vs batch indices.
- **Debug checks (TBD):** Target range; match batch rows to augmented stacks.

---

### 6. `evaluation.py`

- **Role:** CS/OS accuracy, AUROC, FPR95, AUPR, OSCR, BLS/EVT, confusion matrix; `_get_unknownness_scores` per `integration_mode`.
- **Expected flow:** Test labels original IDs; `known_mask` from `known_classes`; k+1: unknown = argmax 0; MLS/AUROC slices consistent.
- **Potential problems:** Any remaining mismatch between train BLS stats and test MLS; kk vs k+1 branch divergence; AUROC knownness direction.
- **Debug checks (TBD):** Optional sklearn AUROC cross-check on a subsample; assert `known_mask` sums.

---

### 7. `models.py` (and model constructors)

- **Role:** Architectures; final linear `out_dim`.
- **Potential problems:** Hard-coded class count; wrong `out_dim` still runs until eval or loss fails.
- **Debug checks (TBD):** After first forward: `logits.shape[1] == out_dim`.

---

### 8. `latent_visualization.py` / `latent_metrics_utils.py`

- **Role:** Embeddings, t-SNE, optional metrics for visualization runs.
- **Potential problems:** Label leakage; different subset than main eval; wrong known/unknown coloring.
- **Debug checks (TBD):** Align label source with `get_osr_centralized_loaders` semantics.

---

### 9. `result_reader.py`

- **Role:** Load experiment JSON; metric key fallbacks.
- **Potential problems:** Legacy key names; not a training bug but can hide missing metrics.
- **Debug checks:** Usually none in training loop; optional schema validation script later.

---

## CLI: `--debug_invariants`

- Defined in `main.py` (`get_args`).
- **Default:** disabled (no behavior change).
- **When enabled (future):** Code paths we touch during this audit may `assert` or log invariants. Until those are implemented, the flag is a no-op.

---

## Progress log

| File | Status | Notes |
|------|--------|--------|
| `dataloader.py` | Not started | |
| `main.py` / `known_layouts.py` | Not started | Flag added here |
| `algorithms.py` | Not started | |
| `Baselines/*` | Not started | |
| `evaluation.py` | Partial | BLS/EVT + MLS fixes applied earlier |
| `models.py` | Not started | |
| `latent_*` | Not started | |
| `result_reader.py` | Not started | |

_Update this table as files are completed._
