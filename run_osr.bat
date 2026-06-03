@echo off
setlocal enabledelayedexpansion

REM Avoid OMP Error #15 when multiple Python runs load OpenMP (e.g. PyTorch + NumPy)
set KMP_DUPLICATE_LIB_OK=TRUE

REM ========== Centralized OSR: edit these to select configuration ==========
REM Methods: none | pos | n_<types> | b_<types>  (e.g. n_sh, b_cp_f). Types: cp, f, fup, sh, ssh
set method_list=b_cp

REM Dataset and OSR partition
set dataset_list=cifar10
REM Known-class configs: space-separated. Use underscore between classes (e.g. 2_3_4), or single number for first N (e.g. 5).
set known_classes_list=1 2 3 4 5 6 7 8 9

REM Training
set init_seed_list=1 2 3
set batchsize_list=64
set cd_lr_list=0.001
set epochs_classifier_list=100
set model_list=SimpleCNN2
REM Optimizer: adam, sgd (loop over multiple if listed). For SGD, momentum_list is used (e.g. 0.9).
set optimizer_list=adam
set momentum_list=0.1
set device=cuda:0
set "datadir=%~dp0data"

REM Optional: FGSM/shuffle params (used when negative method includes fgsm or shuffle)
set grid_size_list=2

REM Optional: k-heads + zero-logit loss for negatives (use with negative methods). Set no_kplus1=True and neg_loss_lambda (e.g. 1.0).
set no_kplus1=True
set neg_loss_lambda=1.0

REM Output flags (results: result_dir/method/dataset/Known_*/model/optimizer/epochs_*/; optional model save)
set save_classifier=True
set result_dir=results
REM Save positive+negative sample pairs from first epoch first batch to augmentations/sample_images/<method>/
set save_sample_images=True

set flags=
if "%save_classifier%"=="True" set flags=!flags! --save_classifier
set flags=!flags! --result_dir=%result_dir%
if "%save_sample_images%"=="True" set flags=!flags! --save_sample_images
if "%no_kplus1%"=="True" set flags=!flags! --no_kplus1 --neg_loss_lambda=%neg_loss_lambda%

for %%a in (%init_seed_list%) do (
    for %%b in (%dataset_list%) do (
        for %%k in (%known_classes_list%) do (
            set "kc=%%k"
            set "kc=!kc:_=,!"
            for %%m in (%method_list%) do (
                for %%d in (%batchsize_list%) do (
                    for %%e in (%cd_lr_list%) do (
                        for %%g in (%epochs_classifier_list%) do (
                            for %%j in (%model_list%) do (
                                for %%o in (%optimizer_list%) do (
                                    for %%p in (%momentum_list%) do (
                                        for %%q in (%grid_size_list%) do (
                                            echo Running: method=%%m dataset=%%b known_classes=!kc! seed=%%a optimizer=%%o momentum=%%p
                                            python main.py --init_seed=%%a --dataset=%%b --known_classes=!kc! --method=%%m --batch-size=%%d --cd_lr=%%e --epochs_classifier=%%g --model=%%j --optimizer=%%o --momentum=%%p --grid_size=%%q --device=%device% --datadir="%datadir%" !flags!
                                        )
                                    )
                                )
                            )
                        )
                    )
                )
            )
        )
    )
)

endlocal
