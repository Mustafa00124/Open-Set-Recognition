@echo off
setlocal enabledelayedexpansion

REM Avoid OpenMP duplicate runtime crash (PyTorch + NumPy on Windows)
set KMP_DUPLICATE_LIB_OK=TRUE

REM ------------------------------------------------------------------
REM Batch circuit analysis over all saved runs + seeds.
REM It scans model checkpoints under selected results roots and runs:
REM   python circuit_analysis.py --run_dir <run> --seed <seed> ...
REM ------------------------------------------------------------------

REM Roots to scan (relative to repo root)
set result_roots=results/main_experiments/small results/hp_ablation results/negative_ablation results/ssl_ablation

REM Runtime settings
set device=cuda:0
set "datadir=%~dp0data"

REM Circuit analysis hyperparameters
set train_bs=128
set test_bs=256
set dbscan_eps=0.25
set dbscan_min_samples=20
set dense_min_cluster_size=50
set save_raw_gates=False

set flags=
if /I "%save_raw_gates%"=="True" set flags=!flags! --save_raw_gates

set total=0
set ok=0
set failed=0

for %%R in (%result_roots%) do (
    set "root_abs=%~dp0%%R"
    if not exist "!root_abs!" (
        echo [skip] Result root not found: %%R
    ) else (
        echo [scan] %%R
        for /r "!root_abs!" %%F in (model_seed_*.pt) do (
            set /a total+=1
            set "seed_name=%%~nF"
            set "seed_val=!seed_name:model_seed_=!"

            REM Parent of model_weights is the run_dir expected by circuit_analysis.py
            for %%D in ("%%~dpF..") do set "run_dir=%%~fD"

            echo [run] root=%%R seed=!seed_val! run=!run_dir!
            python "%~dp0circuit_analysis.py" ^
                --run_dir "!run_dir!" ^
                --seed !seed_val! ^
                --result_dir "%%R" ^
                --datadir "!datadir!" ^
                --device "%device%" ^
                --train_bs %train_bs% ^
                --test_bs %test_bs% ^
                --dbscan_eps %dbscan_eps% ^
                --dbscan_min_samples %dbscan_min_samples% ^
                --dense_min_cluster_size %dense_min_cluster_size% ^
                !flags!

            if errorlevel 1 (
                set /a failed+=1
                echo [fail] !run_dir! seed=!seed_val!
            ) else (
                set /a ok+=1
            )
        )
    )
)

echo.
echo Circuit batch complete. total=%total% ok=%ok% failed=%failed%
endlocal

