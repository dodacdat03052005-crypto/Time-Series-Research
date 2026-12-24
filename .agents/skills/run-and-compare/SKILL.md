---
name: run-and-compare
description: >-
  Use this skill when the user wants to run experiments on Google Colab, configure Weights & Biases (W&B) or Google Drive checkpoint archiving, or compare MSE/MAE results across branches and baselines.
---

# Run & Compare Workflow

## 1. Running on Google Colab
Open `notebooks/colab_runner.ipynb` on Colab and edit ONLY **Cell 1 (Config)**:
- `REPO_URL`: user's GitHub HTTPS URL (`https://github.com/<user>/<repo>.git`)
- `BRANCH`: e.g., `"main"` for baselines or `"idea/<slug>"` for an idea
- `DRIVE_ROOT`: `"/content/drive/MyDrive/TS_Research"`
- `CONFIG_PATH`: e.g., `"configs/baselines/dlinear_etth1.yaml"` or `"configs/ideas/<slug>.yaml"`
- `USE_WANDB`: `True` (reads `WANDB_API_KEY` from Colab Secrets) or `False`
- `SAVE_CKPT_TO_DRIVE`: `True` (trains fast on Colab SSD `/content/checkpoints`, then copies best `checkpoint.pth` ONCE to `MyDrive/TS_Research/checkpoints/<branch>/<setting>/`)
- `COPY_DATA_TO_LOCAL`: `False` for small CSVs (`ETT`, `Weather`); `True` if training feels I/O-bound on large files (`Traffic`, `Electricity`).

Then run Cells 2 → 5 in order.

## 2. Comparing Results
Locally (pointing to Drive Desktop):
```powershell
.venv\Scripts\python.exe tools\compare_results.py --csv "G:\My Drive\TS_Research\results\experiments.csv"
```
With filters:
```powershell
.venv\Scripts\python.exe tools\compare_results.py --csv "G:\My Drive\TS_Research\results\experiments.csv" --data ETTh1 --pred_len 96
```
On Colab (using symlinked `./results`):
```bash
python tools/compare_results.py --data ETTh1 --pred_len 96
```

## 3. Verifying Fair Comparison
Before declaring an idea better than a baseline, verify in `experiments.csv`:
- Same `data`, `features`, `seq_len`, `pred_len`, and `eval` split.
- No edits to `data_provider/` or `utils/metrics.py` between branches (`git diff main -- data_provider utils/metrics.py` must be empty).
- Check `params_m` and `train_time_sec` alongside `mse`/`mae`.
