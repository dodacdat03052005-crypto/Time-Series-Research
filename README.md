# Time Series Forecasting Research Framework

Lean **Long-Term Time Series Forecasting** framework built on top of [`thuml/Time-Series-Library`](https://github.com/thuml/Time-Series-Library) (Apache-2.0, see [LICENSE](LICENSE)).

## Quick Links
- **[GUIDE.md](GUIDE.md)** — Hướng dẫn chi tiết tiếng Việt từ A–Z (Git/GitHub, tải dataset lên Drive, W&B, Colab, sổ tay lệnh).
- **[AGENTS.md](AGENTS.md)** — Rules & architecture map for AI coding agents (Antigravity).
- **[notebooks/colab_runner.ipynb](notebooks/colab_runner.ipynb)** — Single reusable Google Colab runner for any Git branch & YAML config.

## Key Enhancements over Upstream TSLib
- **Focused on Long-Term Forecasting**: pruned unused task code (`sktime`, `patool`, `M4`, `UEA`, etc.) for fast Colab startup.
- **Safe Drive + Colab I/O**: trains on fast Colab SSD (`/content/checkpoints`) and copies only the best `checkpoint.pth` once to your Google Drive archive (`--drive_ckpt_dir`). Fixed upstream hardcoded `./checkpoints/` test bug & pandas 2+/3+ compatibility.
- **Structured Experiment Tracking**: auto-logs `timestamp, branch, commit, model, data, pred_len, mse, mae, params_m, train_time_sec` to `results/experiments.csv` + optional **Weights & Biases** (`--use_wandb`).
- **Fast Local Verification**: `tools/smoke_test.py` checks shapes, NaN/Inf, gradients, and parameter counts on CPU before using Colab GPU.
- **YAML Config Sweeps**: `tools/run_config.py` runs single or multi-horizon (`pred_lens: [96, 192, 336, 720]`) configs cleanly.
- **Result Comparison**: `tools/compare_results.py` prints a sorted Markdown leaderboard from `experiments.csv`.

## Quick Local Check
```powershell
.venv\Scripts\python.exe tools\smoke_test.py --model DLinear
.venv\Scripts\python.exe tools\compare_results.py --csv "G:\My Drive\TS_Research\results\experiments.csv"
```
