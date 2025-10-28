## Learning Rate / Weight Decay Sweep

Run short grid sweeps on Rangpur:

```bash
git pull
bash submit_lr_wd_grid.sh
```

Override defaults when needed:

```bash
LR_VALUES="3e-4 2e-4 1e-4" WD_VALUES="1e-4 5e-5" EPOCHS=6 bash submit_lr_wd_grid.sh
```

Each job uses `train_adni_grid.slurm` and writes outputs to `runs/lr_wd_sweep/<run_id>`.
