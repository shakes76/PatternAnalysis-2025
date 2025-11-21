#!/bin/bash
# Test script for fresh clone reproducibility
# This script should be run in a fresh clone to verify everything works

set -e  # Exit on error

echo "============================================================"
echo "Fresh Clone Reproducibility Test for Task 3"
echo "============================================================"
echo ""

# Set PYTHONPATH
export PYTHONPATH="$(pwd)"

echo "Step 1: Checking required files..."
REQUIRED_FILES=("modules.py" "dataset.py" "train.py" "predict.py" "README.md" "requirements.txt")
for file in "${REQUIRED_FILES[@]}"; do
    if [ -f "task3/$file" ]; then
        echo "  [OK] Found: task3/$file"
    else
        echo "  [FAIL] Missing: task3/$file"
        exit 1
    fi
done

echo ""
echo "Step 2: Installing dependencies..."
pip install -q -r task3/requirements.txt
echo "  [OK] Dependencies installed"

echo ""
echo "Step 3: Testing imports..."
python -c "from task3 import modules, dataset, train, predict; print('  [OK] All modules import successfully')" || {
    echo "  [FAIL] Import failed"
    exit 1
}

echo ""
echo "Step 4: Checking dataset structure..."
if [ -d "task3/keras_slices_data/keras_slices_train" ] && [ -d "task3/keras_slices_data/keras_slices_seg_train" ]; then
    echo "  [OK] Dataset structure looks correct"
else
    echo "  [WARNING] Dataset not found (expected if testing without data)"
    echo "  [INFO] This is OK - dataset should be excluded from git"
fi

echo ""
echo "Step 5: Testing predict.py argument parsing..."
python task3/predict.py --help > /dev/null 2>&1 && echo "  [OK] predict.py --help works" || {
    echo "  [FAIL] predict.py --help failed"
    exit 1
}

echo ""
echo "Step 6: Testing train.py argument parsing..."
python task3/train.py --help > /dev/null 2>&1 && echo "  [OK] train.py --help works" || {
    echo "  [FAIL] train.py --help failed"
    exit 1
}

echo ""
echo "============================================================"
echo "All basic tests passed!"
echo "============================================================"
echo ""
echo "To run full tests (requires dataset and model checkpoint):"
echo "  python task3/train.py --data_dir task3/keras_slices_data --epochs 1 --checkpoint_dir test_checkpoints"
echo "  python task3/predict.py --model_path test_checkpoints/best_model.pth --data_dir task3/keras_slices_data --split test --save_dir test_predictions --num_samples 5"

