"""
Queue runner: runs one queue's experiments sequentially.
Invoked as: python runner.py --queue_id=<id>
Multiple queues can run in parallel (one process per queue).
Uses SQLite (via data layer); completed/failed stored by ref.
"""
import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

DASHBOARD_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DASHBOARD_DIR.parent
# Launched with cwd=dashboard/ (see home.py); Python only puts that dir on sys.path, so
# `dashboard` and top-level `experiments` are not importable unless project root is added.
_root = str(PROJECT_ROOT)
if _root not in sys.path:
    sys.path.insert(0, _root)

try:
    from dashboard import data
except ImportError:
    import data


def queue_cancel_requested(queue_id):
    q = data.get_queue(queue_id)
    return q and q.get("cancel_requested") is True


def _emit(text, log_fh=None, flush=True):
    sys.stdout.write(text)
    if flush:
        sys.stdout.flush()
    if log_fh is not None:
        log_fh.write(text)
        if flush:
            log_fh.flush()


def _is_progress_bar_line(line):
    s = (line or "").strip()
    if not s:
        return False
    if ("it/s" in s and "|" in s and "%" in s) or ("<" in s and "[" in s and "]" in s and "it/s" in s):
        return True
    if re.search(r"\b\d+/\d+\b", s) and "ETA" in s:
        return True
    return False


def build_cmd(config, project_root, progress_file=None):
    cmd = [
        sys.executable,
        str(project_root / "main.py"),
        "--init_seed", str(config["init_seed"]),
        "--dataset", config["dataset"],
        "--known_classes", config["known_classes"],
        "--method", config["method"],
        "--batch-size", str(config["batch_size"]),
        "--cd_lr", str(config["cd_lr"]),
        "--epochs_classifier", str(config["epochs_classifier"]),
        "--model", config["model"],
        "--optimizer", config["optimizer"],
        "--momentum", str(config["momentum"]),
        "--grid_size", str(config["grid_size"]),
        "--device", config["device"],
        "--datadir", config["datadir"],
        "--neg_integration", config.get("neg_integration", "kplus1"),
        "--contrastive_lambda", str(config.get("contrastive_lambda", 0.2)),
        "--contrastive_margin", str(config.get("contrastive_margin", 0.0)),
        "--ssl_method", str(config.get("ssl_method", "none")),
        "--ssl_epochs", str(config.get("ssl_epochs", 10)),
        "--ssl_lr", str(config.get("ssl_lr", 1e-3)),
        "--ssl_weight_decay", str(config.get("ssl_weight_decay", 1e-5)),
        "--ssl_temperature", str(config.get("ssl_temperature", 0.2)),
        "--ssl_mask_ratio", str(config.get("ssl_mask_ratio", 0.4)),
        "--ssl_mask_block_size", str(config.get("ssl_mask_block_size", 4)),
    ]
    if config.get("ssl_freeze_backbone", False):
        cmd.append("--ssl_freeze_backbone")
    if config.get("save_results", True):
        if config.get("save_classifier"):
            cmd.append("--save_classifier")
        cmd.extend(["--result_dir", config.get("result_dir", "results/main_experiments")])
    else:
        cmd.append("--no_save_results")
    if config.get("save_sample_images"):
        cmd.append("--save_sample_images")
    if not config.get("compute_bls_evt", True):
        cmd.append("--no_bls_evt")
    if progress_file:
        cmd.extend(["--progress_file", str(progress_file)])
    return cmd


def run_one_experiment(config, project_root, progress_file=None, cancel_check=None, log_fh=None):
    cmd = build_cmd(config, project_root, progress_file=progress_file)
    proc = subprocess.Popen(
        cmd,
        cwd=str(project_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env={**os.environ, "KMP_DUPLICATE_LIB_OK": "TRUE", "PYTHONUNBUFFERED": "1"},
    )
    captured = []

    while True:
        line = proc.stdout.readline() if proc.stdout else ""
        if line:
            # Live terminal output.
            _emit(line, log_fh=None, flush=True)
            # Filter noisy progress bars from persisted logs.
            if log_fh is not None and not _is_progress_bar_line(line):
                log_fh.write(line)
                log_fh.flush()
            if len(captured) < 200:
                captured.append(line)

        if cancel_check and cancel_check():
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            return False, "(cancelled)"

        ret = proc.poll()
        if ret is not None:
            if proc.stdout:
                for trailing in proc.stdout.readlines():
                    _emit(trailing, log_fh=None, flush=True)
                    if log_fh is not None and not _is_progress_bar_line(trailing):
                        log_fh.write(trailing)
                        log_fh.flush()
                    if len(captured) < 200:
                        captured.append(trailing)
            return ret == 0, "".join(captured)

        time.sleep(0.1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue_id", required=True, help="Queue ID to run")
    args = parser.parse_args()
    queue_id = args.queue_id

    log_path = os.environ.get("OSR_QUEUE_LOG_PATH", str(DASHBOARD_DIR / "queue_logs" / f"runner_{queue_id}.log"))
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    delete_success_log = str(os.environ.get("OSR_DELETE_SUCCESS_LOG", "1")).lower() in ("1", "true", "yes", "y")

    queue = data.get_queue(queue_id)
    exit_code = 0

    with open(log_path, "w", encoding="utf-8") as log_fh:
        _emit(f"=== Queue runner started {datetime.now().isoformat()} | queue_id={queue_id} ===\n", log_fh=log_fh)

        if not queue:
            _emit(f"Queue {queue_id} not found.\n", log_fh=log_fh)
            exit_code = 1
        elif queue.get("status") != "running":
            _emit(f"Queue {queue_id} is not in running state.\n", log_fh=log_fh)
            exit_code = 1
        else:
            experiments = data.get_queue_experiments_for_runner(queue_id)
            current_index = queue.get("current_index", 0)
            total = len(experiments)
            progress_file = DASHBOARD_DIR / f"current_progress_{queue_id}.json"

            data.update_queue(queue_id, runner_pid=os.getpid())

            completed_count = 0
            failed_count = 0

            _emit(f"OSR Queue Runner - queue_id={queue_id} - {total} experiments.\n", log_fh=log_fh)
            _emit("=" * 60 + "\n", log_fh=log_fh)

            for i in range(current_index, total):
                if queue_cancel_requested(queue_id):
                    data.update_queue(
                        queue_id,
                        status="cancelled",
                        current_index=i,
                        current=None,
                        ended_at=datetime.now().isoformat(),
                        cancel_requested=False,
                    )
                    if progress_file.exists():
                        try:
                            progress_file.unlink()
                        except Exception:
                            pass
                    data.append_history(
                        queue_id, queue.get("name", queue_id), queue.get("started_at"),
                        datetime.now().isoformat(), total, completed_count, failed_count, "cancelled",
                    )
                    _emit("\n[Stopped from dashboard.]\n", log_fh=log_fh)
                    exit_code = 2
                    break

                item = experiments[i]
                config = item["config"]
                sweep_id = item["sweep_id"]
                exp_index = item["exp_index"]

                data.update_queue(
                    queue_id,
                    current_index=i,
                    current_sweep_id=sweep_id,
                    current_exp_index=exp_index,
                    current=config,
                    progress_file=str(progress_file),
                )
                if progress_file.exists():
                    try:
                        progress_file.unlink()
                    except Exception:
                        pass

                _emit(
                    f"\n>>> Experiment {i + 1}/{total}: method={config.get('method')} dataset={config.get('dataset')} "
                    f"known={config.get('known_classes')} seed={config.get('init_seed')}\n",
                    log_fh=log_fh,
                )
                ok, log = run_one_experiment(
                    config,
                    PROJECT_ROOT,
                    progress_file=progress_file,
                    cancel_check=lambda: queue_cancel_requested(queue_id),
                    log_fh=log_fh,
                )
                if progress_file.exists():
                    try:
                        progress_file.unlink()
                    except Exception:
                        pass

                log_snippet = (log[-500:] if log else "") if ok else (log[-1000:] if log else "Check queue log for output.")
                data.append_queue_result(queue_id, sweep_id, exp_index, "completed" if ok else "failed", log_snippet)
                if ok:
                    completed_count += 1
                else:
                    failed_count += 1

                data.update_queue(queue_id, current_index=i + 1, current=None, progress_file=None)
            else:
                # No break: all experiments finished — queue is done (success or some failed runs).
                data.update_queue(
                    queue_id,
                    status="done",
                    current=None,
                    current_index=total,
                    ended_at=datetime.now().isoformat(),
                    progress_file=None,
                    cancel_requested=False,
                )
                if progress_file.exists():
                    try:
                        progress_file.unlink()
                    except Exception:
                        pass

                final_status = "completed" if failed_count == 0 else "completed_with_failures"
                data.append_history(
                    queue_id, queue.get("name", queue_id), queue.get("started_at"),
                    datetime.now().isoformat(), total, completed_count, failed_count, final_status,
                )
                _emit(f"\nQueue finished. Completed: {completed_count}, Failed: {failed_count}\n", log_fh=log_fh)
                exit_code = 0

    # If everything passed, remove queue log to avoid clutter.
    if delete_success_log:
        try:
            with open(log_path, "r", encoding="utf-8") as fh:
                content = fh.read()
            if "Failed: 0" in content:
                Path(log_path).unlink(missing_ok=True)
        except Exception:
            pass

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
