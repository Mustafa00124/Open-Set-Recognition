# Development Guide

## Code organization

Keep training and research logic reusable. Page modules render Streamlit UI; reusable dashboard behavior belongs in `dashboard/services/` and should not require Streamlit imports.

When adding a new experimental condition, update the CLI/configuration path, saved metadata, result loading, and documentation together.

## Verification

At minimum, run syntax compilation and `git diff --check` after a focused change. For behavior changes, run the narrowest relevant smoke test: a one-run CLI invocation, a queue creation check, a result-loading check, or a geometry rerun.

The repository currently lacks a complete root dependency manifest and automated test suite. Avoid assuming that an import smoke test is meaningful unless the required PyTorch, torchvision, dashboard, and analysis dependencies are installed.

## Documentation expectations

Add a short module docstring to important entry points and reusable modules. Document non-obvious research decisions, artifact layouts, and compatibility behavior; avoid comments that merely restate the code.

## Runtime files

Do not treat logs, caches, queue progress, generated job files, data, results, or model weights as source code. Keep generated runtime artifacts out of review unless the artifact itself is intentionally versioned.
