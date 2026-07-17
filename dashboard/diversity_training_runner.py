from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

DASHBOARD_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DASHBOARD_DIR.parent


def _read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _merge_json(path: Path, **updates) -> dict:
    cur = _read_json(path)
    cur.update(updates)
    _write_json(path, cur)
    return cur


def _stamp() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _emit(text: str, log_fh=None, flush: bool = True) -> None:
    sys.stdout.write(text)
    if flush:
        sys.stdout.flush()
    if log_fh is not None:
        log_fh.write(text)
        if flush:
            log_fh.flush()


def _queue_cancel_requested(state_path: Path) -> bool:
    return bool(_read_json(state_path).get("cancel_requested"))


def _safe_job_label(job: dict, index: int) -> str:
    return str(job.get("label") or f"Job {index + 1}")[:220]


def _build_training_cmd(job: dict, progress_path: Path) -> list[str]:
    cfg = dict(job.get("config") or {})
    if not cfg and job.get("argv"):
        return [str(x) for x in job["argv"]]
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "geometric.utils.custom_diversity_training",
        "--dataset",
        str(cfg.get("dataset") or "cifar10+cifar100"),
        "--model",
        str(cfg["model"]),
        "--method",
        str(cfg.get("method") or "none"),
        "--init_seed",
        str(int(cfg.get("seed") or 1)),
        "--known_classes",
        str(cfg.get("known_classes") or "110"),
        "--datadir",
        str(cfg.get("datadir") or "./data"),
        "--result_dir",
        str(cfg.get("result_root") or "geometry_results/diversity"),
        "--device",
        str(cfg.get("device") or "cpu"),
        "--batch-size",
        str(int(cfg.get("batch_size") or 128)),
        "--cd_lr",
        str(float(cfg.get("lr") or 0.01)),
        "--epochs_classifier",
        str(int(cfg.get("epochs") or 100)),
        "--optimizer",
        str(cfg.get("optimizer") or "sgd"),
        "--momentum",
        str(float(cfg.get("momentum") or 0.9)),
        "--weight_decay",
        str(float(cfg.get("weight_decay") or 0.0)),
        "--dropout",
        str(float(cfg.get("dropout") or 0.0)),
        "--label_smoothing",
        str(float(cfg.get("label_smoothing") or 0.0)),
        "--sampling_mode",
        str(cfg.get("sampling_mode") or "uniform"),
        "--use_batchnorm",
        str(int(cfg.get("use_batchnorm") if cfg.get("use_batchnorm") is not None else 1)),
        "--grid_size",
        str(int(cfg.get("grid_size") or 2)),
        "--neg_integration",
        str(cfg.get("neg_integration") or "kplus1"),
        "--openmix_bank_active_augs",
        str(cfg.get("openmix_bank_active_augs") or "0,1,2,3"),
        "--progress_file",
        str(progress_path),
    ]
    if str(cfg.get("pool") or "").strip():
        cmd.extend(["--pool", str(cfg.get("pool"))])
    if str(cfg.get("pool_version") or "").strip():
        cmd.extend(["--pool_version", str(cfg.get("pool_version"))])
    if int(cfg.get("max_train_samples_per_known_class") or 0) > 0:
        cmd.extend(["--max_train_samples_per_known_class", str(int(cfg.get("max_train_samples_per_known_class")))])
    if int(cfg.get("max_test_samples_per_known_class") or 0) > 0:
        cmd.extend(["--max_test_samples_per_known_class", str(int(cfg.get("max_test_samples_per_known_class")))])
    ssl_method = str(cfg.get("ssl_method") or "none")
    if ssl_method and ssl_method != "none":
        cmd.extend(
            [
                "--ssl_method",
                ssl_method,
                "--ssl_epochs",
                str(int(cfg.get("ssl_epochs") or cfg.get("epochs") or 10)),
                "--ssl_lr",
                str(float(cfg.get("ssl_lr") or 1e-3)),
                "--ssl_weight_decay",
                str(float(cfg.get("ssl_weight_decay") or 1e-5)),
                "--ssl_temperature",
                str(float(cfg.get("ssl_temperature") or 0.2)),
                "--ssl_eval_every",
                str(int(cfg.get("ssl_eval_every") or 5)),
                "--ssl_patience",
                str(int(cfg.get("ssl_patience") or 10)),
                "--ssl_min_delta",
                str(float(cfg.get("ssl_min_delta") or 1e-4)),
                "--ssl_monitor",
                str(cfg.get("ssl_monitor") or "neighborhood_purity_k10"),
                "--ssl_eval_max_samples",
                str(int(cfg.get("ssl_eval_max_samples") or 4096)),
            ]
        )
    return cmd


def _run_one_job(cmd: list[str], state_path: Path, log_fh) -> tuple[bool, str]:
    proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env={**os.environ, "KMP_DUPLICATE_LIB_OK": "TRUE", "PYTHONUNBUFFERED": "1"},
    )
    captured: list[str] = []
    capture_limit = 20000

    def _stream_reader() -> None:
        stream = proc.stdout
        if stream is None:
            return
        while True:
            ch = stream.read(1)
            if ch == "":
                break
            _emit(ch, log_fh=log_fh, flush=(ch in ("\r", "\n")))
            if len(captured) < capture_limit:
                captured.append(ch)

    reader_t = threading.Thread(target=_stream_reader, daemon=True)
    reader_t.start()

    while True:
        if _queue_cancel_requested(state_path):
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
            reader_t.join(timeout=2)
            return False, "(cancelled)"
        rc = proc.poll()
        if rc is not None:
            reader_t.join(timeout=3)
            return rc == 0, "".join(captured)
        time.sleep(0.15)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one Data training queue.")
    parser.add_argument("--state_path", required=True)
    parser.add_argument("--progress_path", required=True)
    parser.add_argument("--log_path", required=True)
    args = parser.parse_args()

    state_path = Path(args.state_path)
    progress_path = Path(args.progress_path)
    log_path = Path(args.log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    state = _read_json(state_path)
    jobs = list(state.get("pending_jobs") or state.get("jobs") or [])
    if not jobs:
        _merge_json(
            state_path,
            status="failed",
            ended_at=_stamp(),
            runner_pid=None,
            error="No queued diversity training jobs found.",
        )
        return 1

    start_index = max(0, int(state.get("current_index") or 0))
    completed = list(state.get("completed") or [])
    failed = list(state.get("failed") or [])
    _merge_json(
        state_path,
        status="running",
        runner_pid=os.getpid(),
        pid=os.getpid(),
        current_index=start_index,
        current_job_label=_safe_job_label(jobs[start_index], start_index) if start_index < len(jobs) else None,
        started_at=state.get("started_at") or _stamp(),
        ended_at=None,
        cancel_requested=False,
        progress_file=str(progress_path),
        log_path=str(log_path),
        job_count=len(jobs),
        completed=completed,
        completed_jobs=completed,
        failed=failed,
        failed_jobs=failed,
        error=None,
    )

    exit_code = 0
    with open(log_path, "w", encoding="utf-8") as log_fh:
        _emit(f"=== Data training queue started { _stamp() } ===\n", log_fh=log_fh)
        _emit(f"{len(jobs)} job(s)\n", log_fh=log_fh)
        for idx in range(start_index, len(jobs)):
            if _queue_cancel_requested(state_path):
                _merge_json(
                    state_path,
                    status="cancelled",
                    current_index=idx,
                    current_job_label=None,
                    runner_pid=None,
                    pid=None,
                    ended_at=_stamp(),
                    cancel_requested=False,
                )
                _emit("\n[Stopped from dashboard.]\n", log_fh=log_fh)
                return 2

            job = jobs[idx]
            label = _safe_job_label(job, idx)
            try:
                progress_path.unlink(missing_ok=True)
            except Exception:
                pass
            _merge_json(
                state_path,
                status="running",
                current_index=idx,
                current_job_label=label,
                completed=completed,
                completed_jobs=completed,
                failed=failed,
                failed_jobs=failed,
                pending_jobs=jobs,
                job_count=len(jobs),
            )
            _write_json(
                progress_path,
                {
                    "task": "diversity_custom_train",
                    "stage": "training",
                    "stage_label": "Training",
                    "job_index": idx + 1,
                    "job_total": len(jobs),
                    "current": idx + 1,
                    "total": len(jobs),
                    "current_label": label,
                    "completed": len(completed),
                    "failed": len(failed),
                },
            )
            _emit(f"\n>>> Diversity training {idx + 1}/{len(jobs)}: {label}\n", log_fh=log_fh)
            cmd = _build_training_cmd(job, progress_path)
            _emit(subprocess.list2cmdline(cmd) + "\n", log_fh=log_fh)
            t0 = time.perf_counter()
            ok, log = _run_one_job(cmd, state_path, log_fh)
            wall_s = round(time.perf_counter() - t0, 3)
            record = dict(job)
            record["wall_seconds"] = wall_s
            record["finished_at"] = _stamp()
            record["log_snippet"] = (log[-1000:] if log else "")
            if ok:
                completed.append(record)
                _emit(f"<<< Completed {idx + 1}/{len(jobs)} | {wall_s:.2f}s\n", log_fh=log_fh)
            else:
                failed.append(record)
                _emit(f"<<< Failed {idx + 1}/{len(jobs)} | {wall_s:.2f}s\n", log_fh=log_fh)
            _merge_json(
                state_path,
                current_index=idx + 1,
                current_job_label=None,
                completed=completed,
                completed_jobs=completed,
                failed=failed,
                failed_jobs=failed,
                progress_file=None,
            )

        final_status = "completed" if not failed else "completed_with_failures"
        _merge_json(
            state_path,
            status=final_status,
            current_index=len(jobs),
            current_job_label=None,
            completed=completed,
            completed_jobs=completed,
            failed=failed,
            failed_jobs=failed,
            runner_pid=None,
            pid=None,
            ended_at=_stamp(),
            cancel_requested=False,
            progress_file=None,
            error=None if not failed else f"{len(failed)} job(s) failed.",
            exit_code=0,
        )
        _write_json(
            progress_path,
            {
                "task": "diversity_custom_train",
                "stage": final_status,
                "stage_label": "Completed" if not failed else "Completed with failures",
                "job_index": len(jobs),
                "job_total": len(jobs),
                "current": len(jobs),
                "total": len(jobs),
                "completed": len(completed),
                "failed": len(failed),
            },
        )
        _emit(f"\nQueue finished. Completed: {len(completed)}, Failed: {len(failed)}\n", log_fh=log_fh)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
