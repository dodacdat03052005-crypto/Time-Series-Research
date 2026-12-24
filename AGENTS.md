# Workspace Rules — Time Series Forecasting Research Framework

This repository is a lean **Long-Term Time Series Forecasting** framework derived from `thuml/Time-Series-Library` (TSLib), optimized for fast idea iteration across **Local (CPU smoke test) → GitHub (`idea/*` branches) → Google Colab (GPU) → Google Drive (5TB data/results/checkpoints) + Weights & Biases (W&B)**.

## Default Automatic Workflow (Applies in Every New Chat)
This file is auto-loaded in every conversation opened in this workspace. Whenever the user proposes a new forecasting model, architectural tweak, loss function, or experiment (even if they do **NOT** mention any skill name), follow this pipeline automatically:
1. **Collaborative Brainstorm, Plan Artifact & Approval Loop (MANDATORY for new ideas — STOP before coding)**:
   - **Constructive Brainstorm (never dismiss prematurely)**: act as a co-researcher; clarify the intuition, key equations/tensor flow, and complexity; surface practical watch-outs/risks (e.g., scale/gradient stability, distribution shift, overfitting on small ETT splits, relation to `DLinear`/`PatchTST`/`iTransformer`) as helpful notes plus suggestions to strengthen the idea — do **NOT** reject or talk the user out of trying an idea.
   - **Plan Artifact & Comment Loop**: once brainstorm aligns, write a concise `implementation_plan.md` artifact (`UserFacing: true`, `RequestFeedback: true`) with 4 short sections: (1) Core idea + math/tensor flow, (2) Files to create/edit (`models/<ModelName>.py`, `configs/ideas/<slug>.yaml`, branch `idea/<slug>`), (3) Fast sanity-check config & baseline to compare against, (4) Key watch-outs/ablation knobs. Let the user comment and iterate on the plan until they explicitly approve it.
   - **Only code after agreement**: do **NOT** run `git checkout -b` or edit repo files until the user approves the plan.
   - **Escape hatch**: skip the brainstorm/plan loop only when the user explicitly asks (e.g., `"khỏi bàn, code luôn"`), or for small bugfixes/hyperparameter tweaks on an already-approved `idea/*` branch.
2. **Stay lean — never waste tokens or local disk**:
   - Do **NOT** scan the entire repo (use the Repository Map below).
   - Do **NOT** download datasets locally or rewrite training/data pipelines. The local machine is strictly for editing code, running `tools/smoke_test.py`, and inspecting `G:\My Drive\TS_Research\results\experiments.csv` via `tools/compare_results.py`.
3. **Branch isolation**:
   - Check `git status -sb` and `git branch --show-current`.
   - For a **new idea**, ensure a clean tree on `main` and create `idea/<short-slug>` (`git checkout main; git checkout -b idea/<short-slug>`). Never commit experimental models directly to `main`.
   - **Follow-up iteration rule**: if the user is already on an `idea/<slug>` branch and asks to tweak/debug/improve that same idea, stay on the current branch (do not create a new branch unless they ask for a separate idea).
4. **Code only in the Editable Zone**:
   - Write models in `models/<ModelName>.py` (auto-loaded via `LazyModelDict`, no need to edit `exp/exp_basic.py`), shared blocks in `layers/`, and configs in `configs/ideas/<slug>.yaml`.
   - Strictly do **NOT** touch `data_provider/` or `utils/metrics.py`.
5. **Mandatory local verification**:
   - Run `.venv\Scripts\python.exe tools\smoke_test.py --model <ModelName>` (plus at least one alternate shape if dependent on `seq_len`/`pred_len`/`enc_in`) until it prints `PASS`.
   - Run `.venv\Scripts\python.exe tools\run_config.py --config configs/ideas/<slug>.yaml --dry_run` to confirm valid CLI flags.
6. **Exact User Handoff Block**:
   - Always finish by giving the user:
     - Exact copy-paste Git commands (`git add ...`, `git commit -m "..."`, `git push -u origin idea/<slug>` — or `git push` when iterating on an existing branch).
     - Exact 2 lines to paste into Colab Config cell of `notebooks/colab_runner.ipynb` (`REPO_URL` is already prefilled):
       - `BRANCH = "idea/<slug>"`
       - `CONFIG_PATH = "configs/ideas/<slug>.yaml"` *(ALWAYS forward slashes `/`, NEVER Windows backslashes `\`, because `\t` becomes a tab in Python and Colab runs Linux).*
     - When iterating on the same branch, remind them to re-run the setup cell and training cell on Colab so it pulls the latest commit.
     - Exact command to compare results afterward:
       `.venv\Scripts\python.exe tools\compare_results.py --csv "G:\My Drive\TS_Research\results\experiments.csv"`

## Repository Map (Do NOT scan the whole repo)

| Path | Purpose |
| :--- | :--- |
| `models/<Name>.py` | Forecasting model classes (auto-discovered by `LazyModelDict` in `exp/exp_basic.py`) |
| `layers/` | Reusable neural blocks (Attention, Decomposition, Embeddings, etc.) |
| `configs/baselines/` | Standard YAML configs for baseline models (`DLinear`, `PatchTST`, `iTransformer`) |
| `configs/ideas/` | YAML configs for new experimental ideas |
| `scripts/long_term_forecast/` | Original TSLib reference shell scripts |
| `scripts/ideas/` | Custom shell scripts for new ideas (optional) |
| `data_provider/` | **FROZEN** — dataset classes (`ETTh1`, `ETTh2`, `ETTm1`, `ETTm2`, `custom`) & DataLoader |
| `utils/metrics.py` | **FROZEN** — evaluation metrics (`MAE`, `MSE`, `RMSE`, `MAPE`, `MSPE`) |
| `utils/exp_logger.py` | Structured CSV logger (`results/experiments.csv`) + optional W&B logger |
| `exp/exp_basic.py` | Base experiment class + `LazyModelDict` auto-registration |
| `exp/exp_long_term_forecasting.py` | Train/Val/Test loop, AMP, local checkpoints + Drive archive copy |
| `run.py` | CLI entrypoint for training & evaluation |
| `tools/smoke_test.py` | Fast local CPU/GPU shape, NaN/Inf, gradient, and parameter check |
| `tools/run_config.py` | YAML config runner supporting `pred_lens` sweeps and Colab overrides |
| `tools/compare_results.py` | Prints sorted Markdown comparison table from `results/experiments.csv` |
| `notebooks/colab_runner.ipynb` | Single reusable Google Colab notebook to run any branch & config |
| `GUIDE.md` | Step-by-step Vietnamese handbook for the user (Git, Drive datasets, W&B, Colab) |

## Frozen Zone (DO NOT modify on `idea/*` branches)
To keep all experiments strictly comparable against baselines:
- `data_provider/` (train/val/test borders, `StandardScaler` fit strictly on train split, time feature encoding)
- `utils/metrics.py`
- Default seeding/split conventions in `run.py`

Never touch the Frozen Zone unless the user explicitly asks to upgrade the benchmark pipeline on `main`.

## Editable Zone (for new ideas)
- `models/<NewModel>.py` — add new architectures here (auto-registered, no need to edit `exp_basic.py`)
- `layers/` — add reusable blocks here (avoid breaking existing baseline imports)
- `configs/ideas/<idea_name>.yaml` — experiment configs
- `scripts/ideas/` — optional helper scripts
- Only when strictly required (e.g., new CLI hyperparameters or new loss function): `run.py` and `exp/exp_long_term_forecasting.py`

## Model Interface Contract
Every model file `models/<ModelName>.py` must define `class Model(nn.Module)`:
- `__init__(self, configs)` reads attributes from `argparse.Namespace` (e.g., `seq_len`, `label_len`, `pred_len`, `enc_in`, `dec_in`, `c_out`, `d_model`, `n_heads`, `e_layers`, `d_layers`, `d_ff`, `dropout`, `moving_avg`, `patch_len`, `use_norm`).
- `forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None)`:
  - `x_enc`: `[B, seq_len, enc_in]`
  - `x_mark_enc`: `[B, seq_len, T_mark]` (typically `4` for hourly/daily `timeF`)
  - `x_dec`: `[B, label_len + pred_len, dec_in]` (future `pred_len` filled with zeros)
  - `x_mark_dec`: `[B, label_len + pred_len, T_mark]`
  - Return: `[B, pred_len, c_out]` (or last `pred_len` steps along dim=1)
- No manual registration needed: `LazyModelDict` imports `models/<ModelName>.py` when `--model <ModelName>` is passed.

## Mandatory Verification Before Finishing Model Changes
Always run the local smoke test (prefer `.venv\Scripts\python.exe` if present):
```powershell
.venv\Scripts\python.exe tools\smoke_test.py --model <ModelName>
```
Do not ask the user to push to GitHub or run on Colab until the smoke test prints `PASS`.

## Available Workspace Skills
- `.agents/skills/new-idea/SKILL.md` — creating a new idea branch, model, config, and smoke test
- `.agents/skills/run-and-compare/SKILL.md` — running on Colab, W&B, Drive checkpoints, comparing `experiments.csv`
- `.agents/skills/git-colab-workflow/SKILL.md` — step-by-step Git/GitHub/Colab/W&B guide for the user

## User Communication Rule
The user is less experienced with Git/GitHub commands and dislikes ambiguity. When finishing an implementation or proposing next actions, ALWAYS provide exact, numbered, copy-pasteable commands (Git branch/commit/push and Colab cell settings).
