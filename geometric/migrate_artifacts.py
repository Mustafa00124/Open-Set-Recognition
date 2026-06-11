"""Copy existing geometry-related artifacts into the canonical geometry_results tree."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from geometric.storage import append_manifest_rows, copy_artifact, geometry_results_root


ARTIFACT_PATTERNS: tuple[tuple[str, str], ...] = (
    ("geometry", "results/**/geometric/geometric_seed_*.json"),
)


def discover_artifacts(project_root: Path, include_diversity: bool = True) -> list[tuple[str, Path]]:
    rows: list[tuple[str, Path]] = []
    for artifact_type, pattern in ARTIFACT_PATTERNS:
        if artifact_type == "diversity_cache" and not include_diversity:
            continue
        for path in sorted(project_root.glob(pattern)):
            if path.is_file():
                rows.append((artifact_type, path))
    return rows


def migrate(project_root: Path, *, dry_run: bool = False, include_diversity: bool = True) -> list[dict]:
    discovered = discover_artifacts(project_root, include_diversity=include_diversity)
    copied_rows = []
    for artifact_type, source_path in discovered:
        copied_rows.append(copy_artifact(project_root, artifact_type, source_path, dry_run=dry_run))
    if not dry_run and copied_rows:
        append_manifest_rows(project_root, copied_rows)
    return copied_rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-diversity", action="store_true")
    parser.add_argument("--summary-json", type=Path, default=None)
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    rows = migrate(project_root, dry_run=args.dry_run, include_diversity=not args.skip_diversity)
    counts = Counter(row["artifact_type"] for row in rows)
    statuses = Counter(row["status"] for row in rows)
    summary = {
        "project_root": str(project_root),
        "geometry_results_root": str(geometry_results_root(project_root)),
        "dry_run": bool(args.dry_run),
        "total": len(rows),
        "by_artifact_type": dict(sorted(counts.items())),
        "by_status": dict(sorted(statuses.items())),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        with args.summary_json.open("w", encoding="utf-8") as f:
            json.dump({"summary": summary, "artifacts": rows}, f, indent=2, sort_keys=True)
    return 0 if not statuses.get("conflict") else 2


if __name__ == "__main__":
    raise SystemExit(main())
