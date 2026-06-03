@echo off
setlocal enabledelayedexpansion

REM Avoid OMP Error #15 when multiple Python runs load OpenMP (e.g. PyTorch + NumPy)
set KMP_DUPLICATE_LIB_OK=TRUE

REM ========== Class similarity (test_similarity.py): edit lists to sweep ==========
REM Supported datasets: mnist fashion-mnist cifar10 svhn cifar10+cifar100
REM   (cifar100 tiny-imagenet are NOT wired in test_similarity.py — omit or they are skipped / fail.)
REM For CIFAR-10 vs CIFAR-100 cross rankings (110-way train), include cifar10+cifar100.
REM   Outputs go under result_dir\cifar10+cifar100\<model>\ (PNG heatmaps + JSON rankings).
REM   If you run ONLY cifar10+cifar100 via python with default --result_dir, results use similarity_result_cifar10+100.
REM   This .bat sets result_dir=similarity_result below, so outputs are <repo>\similarity_result\...
set dataset_list=fashion-mnist mnist svhn cifar10

REM Models: names must match SUPPORTED_MODELS in test_similarity.py (SimpleCNN*, vgg*, resnet*)
set model_list=SimpleCNN2

REM All seeds in ONE run so per-model aggregates (mean/std) are computed.
REM List space-separated values; do not quote (each seed must be a separate CLI token).
set seeds=1 2 3

set batchsize_list=64
set eval_batchsize_list=256
REM Epochs / lr: one value per run; omit overrides by using a single placeholder if you add logic — here we pass every combo
set epochs_list=50
set lr_list=0.001
set optimizer_list=sgd
set momentum_list=0.9
set weight_decay=1e-5
set device=cuda:0
set "datadir=%~dp0data"
set result_dir=similarity_result
REM If True: run ONLY dataset-level model-averaged consensus (skip training/similarity generation)
set build_consensus=False

REM Optional: set to True to append --save_model_weights
set save_weights=True
REM Optional: set to True to always retrain (ignore existing summary / checkpoint resume)
set force_train=False

set flags=
if "%save_weights%"=="True" set flags=!flags! --save_model_weights
if "%force_train%"=="True" set flags=!flags! --force_train

if "%build_consensus%"=="True" (
    echo build_consensus=True: skipping training/similarity runs.
    echo Building dataset-level similarity consensus for: %dataset_list%
    python "%~dp0build_similarity_consensus.py" ^
        --result_dir "%~dp0!result_dir!" ^
        --datasets "%dataset_list%" ^
        --models "%model_list%"
    goto :done
)

for %%b in (%dataset_list%) do (
    for %%j in (%model_list%) do (
        for %%d in (%batchsize_list%) do (
            for %%v in (%eval_batchsize_list%) do (
                for %%g in (%epochs_list%) do (
                    for %%e in (%lr_list%) do (
                        for %%o in (%optimizer_list%) do (
                            for %%p in (%momentum_list%) do (
                                echo Running similarity: dataset=%%b model=%%j seeds=%seeds% epochs=%%g lr=%%e optimizer=%%o
                                python "%~dp0test_similarity.py" ^
                                    --datasets %%b ^
                                    --models %%j ^
                                    --seeds %seeds% ^
                                    --datadir "!datadir!" ^
                                    --result_dir "%~dp0!result_dir!" ^
                                    --device=%device% ^
                                    --batch_size=%%d ^
                                    --eval_batch_size=%%v ^
                                    --epochs=%%g ^
                                    --lr=%%e ^
                                    --optimizer=%%o ^
                                    --momentum=%%p ^
                                    --weight_decay=%weight_decay% ^
                                    !flags!
                            )
                        )
                    )
                )
            )
        )
    )
)

:done
endlocal
