"""
Queue runner: runs one queue's experiments sequentially.
Invoked as: python runner.py --queue_id=<id>
Multiple queues can run in parallel (one process per queue).

Local queues: SQLite via data layer; subprocess main.py per experiment.

Cloud queues (id prefix cloud-): training runs on a remote Ubuntu GPU host over SSH
(see dashboard/cloud_ssh.py). Results are pulled with scp, then main.py --eval_only
runs locally unless OSR_REMOTE_EVAL_LOCALLY=0. Set OSR_SSH_DELETE_REMOTE_AFTER_SUCCESS=1
to remove the remote job folder after a successful pull and (if applicable) local eval.
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path, PurePosixPath
from datetime import datetime

import shutil

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

DASHBOARD_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DASHBOARD_DIR.parent
# Launched with cwd=dashboard/ (see home.py); Python only puts that dir on sys.path, so
# `dashboard` and top-level `experiments` are not importable unless project root is added.
_root = str(PROJECT_ROOT)
if _root not in sys.path:
    sys.path.insert(0, _root)

try:
    from dashboard import cloud_queues_local as cloud_q
    from dashboard import data
    from dashboard.cloud_ssh import (
        CloudSSHError,
        SSHConfig,
        build_remote_exec_argv,
        build_remote_shell_command,
        delete_remote_run_dir,
        find_leaf_run_dir_with_model_weights,
        scp_pull_dir,
    )
except ImportError:
    import cloud_queues_local as cloud_q
    import data
    from cloud_ssh import (
        CloudSSHError,
        SSHConfig,
        build_remote_exec_argv,
        build_remote_shell_command,
        delete_remote_run_dir,
        find_leaf_run_dir_with_model_weights,
        scp_pull_dir,
    )


def queue_cancel_requested(queue_id):
    if cloud_q.is_cloud_queue_id(queue_id):
        return cloud_q.cloud_queue_cancel_requested(queue_id)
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
        "--num_workers", str(config.get("num_workers", 8)),
        "--cd_lr", str(config["cd_lr"]),
        "--epochs_classifier", str(config["epochs_classifier"]),
        "--model", config["model"],
        "--optimizer", config["optimizer"],
        "--weight_decay", str(config.get("weight_decay", 0.0)),
        "--dropout", str(config.get("dropout", 0.0)),
        "--label_smoothing", str(config.get("label_smoothing", 0.0)),
        "--sampling_mode", str(config.get("sampling_mode", "uniform")),
        "--use_batchnorm", str(int(config.get("use_batchnorm", 1))),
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
    pool = str(config.get("pool", "") or "").strip()
    pool_version = str(config.get("pool_version", "") or "").strip()
    if pool:
        cmd.extend(["--pool", pool])
    if pool_version:
        cmd.extend(["--pool_version", pool_version])
    max_per_class = int(config.get("max_train_samples_per_known_class", 0) or 0)
    if max_per_class > 0:
        cmd.extend(["--max_train_samples_per_known_class", str(max_per_class)])
    max_test_per_class = int(config.get("max_test_samples_per_known_class", 0) or 0)
    if max_test_per_class > 0:
        cmd.extend(["--max_test_samples_per_known_class", str(max_test_per_class)])
    m_run = str(config.get("method", "")).strip()
    if m_run in ("openmix", "openmix_og", "openmix_bank", "openmix_bank_ra"):
        cmd.extend(["--openmix_max_grabcut", str(int(config.get("openmix_max_grabcut", 32)))])
    if m_run in ("openmix_bank", "openmix_bank_ra"):
        oa = config.get("openmix_bank_active_augs")
        if oa is not None and str(oa).strip():
            cmd.extend(["--openmix_bank_active_augs", str(oa).strip()])
    return cmd


def _json_safe_config(config):
    try:
        return json.loads(json.dumps(config, default=str))
    except Exception:
        return {str(k): str(v) for k, v in dict(config).items()}


def _ssh_delete_remote_after_success(scfg, remote_dir_pull: str, log_fh) -> None:
    """If OSR_SSH_DELETE_REMOTE_AFTER_SUCCESS is set, rm -rf the remote job tree (best-effort log on failure)."""
    if str(os.environ.get("OSR_SSH_DELETE_REMOTE_AFTER_SUCCESS", "0")).lower() not in (
        "1",
        "true",
        "yes",
        "y",
    ):
        return
    try:
        delete_remote_run_dir(scfg, remote_dir_pull)
        _emit(
            "[SSH remote] Deleted remote run directory (OSR_SSH_DELETE_REMOTE_AFTER_SUCCESS).\n",
            log_fh=log_fh,
        )
    except CloudSSHError as exc:
        _emit(f"[SSH remote] Warning: remote cleanup failed: {exc}\n", log_fh=log_fh)


def build_eval_only_cmd(config, project_root, run_dir: Path):
    return [
        sys.executable,
        str(project_root / "main.py"),
        "--eval_only",
        "--run_dir",
        str(run_dir.resolve()),
        "--init_seed",
        str(config["init_seed"]),
        "--datadir",
        str(config.get("datadir", "./data")),
        "--device",
        str(config.get("device", "cpu")),
    ]


def run_one_experiment_remote(
    queue_id,
    sweep_id,
    exp_index,
    config,
    project_root,
    progress_file=None,
    cancel_check=None,
    log_fh=None,
):
    """
    Run training on the remote GPU host via SSH, pull the result directory with scp, then
    optionally run main.py --eval_only locally (OSR_REMOTE_EVAL_LOCALLY, default on).
    """
    _emit("\n[SSH remote] Preparing run...\n", log_fh=log_fh)
    try:
        scfg = SSHConfig.from_env()
    except CloudSSHError as exc:
        return False, str(exc)

    safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", f"{queue_id}_{sweep_id}_{exp_index}")[:100]
    run_tag = f"{safe}_{uuid.uuid4().hex[:8]}"
    forced_rel = f"results/ssh_queue_runs/{run_tag}".replace("\\", "/")

    cfg = _json_safe_config(config)
    cfg["result_dir"] = forced_rel

    remote_root = PurePosixPath(scfg.remote_root)
    remote_prog = str(remote_root / forced_rel / "progress.json")

    local_cmd = build_cmd(cfg, project_root, progress_file=remote_prog)
    rem_argv = build_remote_exec_argv(local_cmd, scfg)
    remote_shell = build_remote_shell_command(rem_argv, scfg)

    poll_s = float(os.environ.get("OSR_REMOTE_POLL_INTERVAL", "5"))
    stop_ev = threading.Event()
    rpq = shlex.quote(remote_prog)

    def _poll_remote_progress():
        while not stop_ev.wait(poll_s):
            if cancel_check and cancel_check():
                break
            try:
                poll_cmd = [
                    *scfg.ssh_base(),
                    "bash",
                    "-lc",
                    f"test -f {rpq} && cat {rpq} || true",
                ]
                cp = subprocess.run(
                    poll_cmd,
                    capture_output=True,
                    text=True,
                    timeout=45,
                    check=False,
                )
                if progress_file and cp.stdout and cp.returncode == 0:
                    pf = Path(progress_file) if not isinstance(progress_file, Path) else progress_file
                    txt = cp.stdout.strip()
                    if txt:
                        pf.write_text(txt + "\n", encoding="utf-8")
            except Exception:
                pass

    poller = threading.Thread(target=_poll_remote_progress, daemon=True)
    poller.start()

    _emit(f"[SSH remote] Training on {scfg.target()} (remote {forced_rel})...\n", log_fh=log_fh)
    proc = subprocess.Popen(
        [*scfg.ssh_base(), remote_shell],
        cwd=str(project_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env={**os.environ, "KMP_DUPLICATE_LIB_OK": "TRUE", "PYTHONUNBUFFERED": "1"},
    )
    captured_chars = []
    capture_limit = 32000

    def _stream_reader():
        stream = proc.stdout
        if stream is None:
            return
        while True:
            ch = stream.read(1)
            if ch == "":
                break
            _emit(ch, log_fh=log_fh, flush=(ch in ("\r", "\n")))
            if len(captured_chars) < capture_limit:
                captured_chars.append(ch)

    reader_t = threading.Thread(target=_stream_reader, daemon=True)
    reader_t.start()

    while True:
        if cancel_check and cancel_check():
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            stop_ev.set()
            poller.join(timeout=3)
            reader_t.join(timeout=2)
            return False, "(cancelled)"

        ret = proc.poll()
        if ret is not None:
            reader_t.join(timeout=3)
            stop_ev.set()
            poller.join(timeout=3)
            log = "".join(captured_chars)
            if ret != 0:
                return False, f"ssh remote training failed rc={ret}\n{log[-6000:]}"
            break

        time.sleep(0.12)

    remote_dir_pull = str(PurePosixPath(scfg.remote_root) / forced_rel)
    local_pull_root = (Path(project_root) / forced_rel).resolve()
    _emit("[SSH remote] Pulling results (scp -r)...\n", log_fh=log_fh)
    try:
        scp_pull_dir(scfg, remote_dir_pull, local_pull_root)
    except CloudSSHError as exc:
        return False, str(exc)

    try:
        run_dir = find_leaf_run_dir_with_model_weights(local_pull_root)
    except CloudSSHError as exc:
        return False, str(exc)

    do_eval = str(os.environ.get("OSR_REMOTE_EVAL_LOCALLY", "1")).lower() in ("1", "true", "yes", "y")
    if not do_eval:
        _emit("[SSH remote] Skipping local eval (OSR_REMOTE_EVAL_LOCALLY=0).\n", log_fh=log_fh)
        _ssh_delete_remote_after_success(scfg, remote_dir_pull, log_fh)
        return True, f"remote_ok run_dir={run_dir}"

    _emit("[SSH remote] Running local eval_only...\n", log_fh=log_fh)
    cmd = build_eval_only_cmd(config, project_root, run_dir)
    proc = subprocess.Popen(
        cmd,
        cwd=str(project_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env={**os.environ, "KMP_DUPLICATE_LIB_OK": "TRUE", "PYTHONUNBUFFERED": "1"},
    )
    captured_chars = []
    capture_limit = 16000

    def _stream_reader():
        stream = proc.stdout
        if stream is None:
            return
        while True:
            ch = stream.read(1)
            if ch == "":
                break
            _emit(ch, log_fh=log_fh, flush=(ch in ("\r", "\n")))
            if len(captured_chars) < capture_limit:
                captured_chars.append(ch)

    reader_t = threading.Thread(target=_stream_reader, daemon=True)
    reader_t.start()

    while True:
        if cancel_check and cancel_check():
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            reader_t.join(timeout=2)
            return False, "(cancelled during eval_only)"

        ret = proc.poll()
        if ret is not None:
            reader_t.join(timeout=2)
            log = "".join(captured_chars)
            ok = ret == 0
            if ok:
                _ssh_delete_remote_after_success(scfg, remote_dir_pull, log_fh)
            return ok, (log if ok else f"eval_only failed rc={ret}\n{log}")

        time.sleep(0.1)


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
    captured_chars = []
    capture_limit = 16000

    def _stream_reader():
        stream = proc.stdout
        if stream is None:
            return
        while True:
            ch = stream.read(1)
            if ch == "":
                break
            # Preserve carriage returns so tqdm can overwrite in-place in the queue terminal.
            _emit(ch, log_fh=log_fh, flush=(ch in ("\r", "\n")))
            if len(captured_chars) < capture_limit:
                captured_chars.append(ch)

    reader_t = threading.Thread(target=_stream_reader, daemon=True)
    reader_t.start()

    while True:

        if cancel_check and cancel_check():
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            reader_t.join(timeout=2)
            return False, "(cancelled)"

        ret = proc.poll()
        if ret is not None:
            reader_t.join(timeout=2)
            return ret == 0, "".join(captured_chars)

        time.sleep(0.1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue_id", required=True, help="Queue ID to run")
    args = parser.parse_args()
    queue_id = args.queue_id

    log_path = os.environ.get("OSR_QUEUE_LOG_PATH", str(DASHBOARD_DIR / "queue_logs" / f"runner_{queue_id}.log"))
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    delete_success_log = str(os.environ.get("OSR_DELETE_SUCCESS_LOG", "1")).lower() in ("1", "true", "yes", "y")

    is_cloud = cloud_q.is_cloud_queue_id(queue_id)
    if is_cloud:
        queue = cloud_q.get_cloud_queue(queue_id)

        def uq(**kwargs):
            return cloud_q.update_cloud_queue(queue_id, **kwargs)
    else:
        queue = data.get_queue(queue_id)

        def uq(**kwargs):
            return data.update_queue(queue_id, **kwargs)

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
            if is_cloud:
                experiments = cloud_q.get_cloud_queue_experiments_for_runner(queue_id, data.get_sweep_experiments)
            else:
                experiments = data.get_queue_experiments_for_runner(queue_id)
            current_index = queue.get("current_index", 0)
            total = len(experiments)
            progress_file = DASHBOARD_DIR / f"current_progress_{queue_id}.json"

            uq(runner_pid=os.getpid())

            completed_count = 0
            failed_count = 0

            _emit(f"OSR Queue Runner - queue_id={queue_id} - {total} experiments.\n", log_fh=log_fh)
            _emit("=" * 60 + "\n", log_fh=log_fh)

            for i in range(current_index, total):
                if queue_cancel_requested(queue_id):
                    uq(
                        status="cancelled",
                        current_index=i,
                        current=None,
                        current_sweep_id=None,
                        current_exp_index=None,
                        ended_at=datetime.now().isoformat(),
                        cancel_requested=False,
                        runner_pid=None,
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

                uq(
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
                t0 = time.perf_counter()
                if is_cloud:
                    ok, log = run_one_experiment_remote(
                        queue_id,
                        sweep_id,
                        exp_index,
                        config,
                        PROJECT_ROOT,
                        progress_file=progress_file,
                        cancel_check=lambda: queue_cancel_requested(queue_id),
                        log_fh=log_fh,
                    )
                else:
                    ok, log = run_one_experiment(
                        config,
                        PROJECT_ROOT,
                        progress_file=progress_file,
                        cancel_check=lambda: queue_cancel_requested(queue_id),
                        log_fh=log_fh,
                    )
                wall_s = time.perf_counter() - t0
                if progress_file.exists():
                    try:
                        progress_file.unlink()
                    except Exception:
                        pass

                log_snippet = (log[-500:] if log else "") if ok else (log[-1000:] if log else "Check queue log for output.")
                status_word = "completed" if ok else "failed"
                _emit(
                    f"<<< Experiment {i + 1}/{total} {status_word} | wall clock {wall_s:.2f}s\n",
                    log_fh=log_fh,
                )
                data.append_queue_result(
                    queue_id, sweep_id, exp_index, status_word, log_snippet, wall_seconds=wall_s,
                )
                if is_cloud:
                    cloud_q.append_cloud_queue_finished(
                        queue_id, sweep_id, exp_index, ok, log_snippet, config,
                    )
                if ok:
                    completed_count += 1
                else:
                    failed_count += 1

                uq(
                    current_index=i + 1,
                    current=None,
                    current_sweep_id=None,
                    current_exp_index=None,
                    progress_file=None,
                )
            else:
                # No break: all experiments finished — queue is done (success or some failed runs).
                uq(
                    status="done",
                    current=None,
                    current_index=total,
                    current_sweep_id=None,
                    current_exp_index=None,
                    ended_at=datetime.now().isoformat(),
                    progress_file=None,
                    cancel_requested=False,
                    runner_pid=None,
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
