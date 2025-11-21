@echo off
REM Test script for fresh clone reproducibility (Windows)
REM This script should be run in a fresh clone to verify everything works

echo ============================================================
echo Fresh Clone Reproducibility Test for Task 3
echo ============================================================
echo.

REM Set PYTHONPATH
set PYTHONPATH=%CD%

echo Step 1: Checking required files...
if exist "task3\modules.py" (echo   [OK] Found: task3\modules.py) else (echo   [FAIL] Missing: task3\modules.py & exit /b 1)
if exist "task3\dataset.py" (echo   [OK] Found: task3\dataset.py) else (echo   [FAIL] Missing: task3\dataset.py & exit /b 1)
if exist "task3\train.py" (echo   [OK] Found: task3\train.py) else (echo   [FAIL] Missing: task3\train.py & exit /b 1)
if exist "task3\predict.py" (echo   [OK] Found: task3\predict.py) else (echo   [FAIL] Missing: task3\predict.py & exit /b 1)
if exist "task3\README.md" (echo   [OK] Found: task3\README.md) else (echo   [FAIL] Missing: task3\README.md & exit /b 1)
if exist "task3\requirements.txt" (echo   [OK] Found: task3\requirements.txt) else (echo   [FAIL] Missing: task3\requirements.txt & exit /b 1)

echo.
echo Step 2: Installing dependencies...
pip install -q -r task3\requirements.txt
if %ERRORLEVEL% EQU 0 (echo   [OK] Dependencies installed) else (echo   [FAIL] Dependency installation failed & exit /b 1)

echo.
echo Step 3: Testing imports...
python -c "from task3 import modules, dataset, train, predict; print('  [OK] All modules import successfully')"
if %ERRORLEVEL% EQU 0 (echo   [OK] Imports successful) else (echo   [FAIL] Import failed & exit /b 1)

echo.
echo Step 4: Checking dataset structure...
if exist "task3\keras_slices_data\keras_slices_train" (
    echo   [OK] Dataset structure looks correct
) else (
    echo   [WARNING] Dataset not found (expected if testing without data)
    echo   [INFO] This is OK - dataset should be excluded from git
)

echo.
echo Step 5: Testing predict.py argument parsing...
python task3\predict.py --help >nul 2>&1
if %ERRORLEVEL% EQU 0 (echo   [OK] predict.py --help works) else (echo   [FAIL] predict.py --help failed & exit /b 1)

echo.
echo Step 6: Testing train.py argument parsing...
python task3\train.py --help >nul 2>&1
if %ERRORLEVEL% EQU 0 (echo   [OK] train.py --help works) else (echo   [FAIL] train.py --help failed & exit /b 1)

echo.
echo ============================================================
echo All basic tests passed!
echo ============================================================
echo.
echo To run full tests (requires dataset and model checkpoint):
echo   python task3\train.py --data_dir task3\keras_slices_data --epochs 1 --checkpoint_dir test_checkpoints
echo   python task3\predict.py --model_path test_checkpoints\best_model.pth --data_dir task3\keras_slices_data --split test --save_dir test_predictions --num_samples 5

