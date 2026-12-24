---
name: new-idea
description: >-
  Use this skill when the user wants to evaluate, brainstorm, plan, prototype, or test a new time series forecasting model or idea in this repository. Guides collaborative brainstorming and plan artifact review before coding, branching, coding with the template, config creation, local smoke testing, and clear Git/Colab handoff commands.
---

# New Idea Workflow

Follow these steps strictly in order:

## 0. Brainstorm & Plan Review Loop (Mandatory Gate — Do NOT Code Yet)
1. **Constructive Brainstorm**: act as a co-researcher to flesh out the intuition, equations/tensor flow, and complexity. Note practical watch-outs/risks (e.g., scale/gradient stability, distribution shift, overfitting on small ETT splits, relation to `DLinear`/`PatchTST`/`iTransformer`) as helpful guidance plus suggestions to strengthen the idea — never dismiss or talk the user out of trying an idea prematurely.
2. **Plan Artifact**: once brainstorm aligns, create or update a concise `implementation_plan.md` artifact (`UserFacing: true`, `RequestFeedback: true`) with 4 short sections: (1) Core idea + math/tensor flow, (2) Files to create/edit (`models/<ModelName>.py`, `configs/ideas/<slug>.yaml`, branch `idea/<slug>`), (3) Fast sanity-check config & baseline to compare against, (4) Key watch-outs/ablation knobs.
3. **Comment & Approval Loop**: iterate on the plan as the user comments until they explicitly approve it. Do **NOT** run `git checkout -b` or edit repo files until approved (unless the user explicitly said to skip discussion and code immediately).

## 1. Check Git State & Create Branch
1. Run `git status -sb` and `git branch --show-current`.
2. Make sure the working tree is clean (or ask the user how to handle uncommitted edits).
3. Create a dedicated branch from `main`:
   ```powershell
   git checkout main
   git checkout -b idea/<short-slug>
   ```
   Use lowercase alphanumeric + hyphens for `<short-slug>` (e.g., `idea/freq-gated-linear`).

## 2. Implement the Model
1. Read [model_template.py](./references/model_template.py) to match the repository's exact tensor interface.
2. Create `models/<ModelName>.py` with `class Model(nn.Module)`.
   - You do **NOT** need to edit `exp/exp_basic.py`; `LazyModelDict` auto-discovers `models/*.py`.
   - Put reusable blocks under `layers/<block_name>.py` if shared across ideas.
   - Do **NOT** modify `data_provider/` or `utils/metrics.py` (Frozen Zone).
   - Avoid modifying `run.py` unless strictly required for a new CLI hyperparameter; prefer reusing existing TSLib args (`d_model`, `d_ff`, `n_heads`, `e_layers`, `moving_avg`, `patch_len`, `dropout`, `use_norm`, etc.).

## 3. Create Experiment Config
Create `configs/ideas/<slug>.yaml` based on `configs/baselines/dlinear_etth1.yaml`.
- Set `model: <ModelName>`
- Set `pred_lens: [96, 192, 336, 720]` (or `[96]` for fast sanity runs)
- Keep `root_path: ./dataset/ETT-small/` and `data_path: ETTh1.csv` for standard ETT comparisons.

## 4. Run Local Smoke Test (Mandatory)
Use the local virtualenv Python:
```powershell
.venv\Scripts\python.exe tools\smoke_test.py --model <ModelName>
```
Also validate the config parses and generates valid CLI flags:
```powershell
.venv\Scripts\python.exe tools\run_config.py --config configs/ideas/<slug>.yaml --dry_run
```
Test at least one extra shape if the model depends on `seq_len`/`pred_len`/`enc_in` (e.g., `--seq_len 96 --pred_len 192 --enc_in 21`).
Fix any shape mismatch, NaN/Inf, or missing gradient error until it prints `PASS`.

## 5. Give Exact Handoff Commands to the User
Return concise, copy-pasteable commands:
1. Commit & push the idea branch:
   ```powershell
   git add models/<ModelName>.py configs/ideas/<slug>.yaml
   git commit -m "feat(<slug>): add <ModelName> prototype"
   git push -u origin idea/<short-slug>
   ```
2. Exact 2 lines to paste into the Config cell of `notebooks/colab_runner.ipynb` (`REPO_URL` is already configured):
   ```python
   BRANCH = "idea/<short-slug>"
   CONFIG_PATH = "configs/ideas/<slug>.yaml"
   ```
   Always use forward slashes `/` in `CONFIG_PATH` (never Windows backslashes `\`, which escape characters like `\t` on Colab Linux).
3. Command to compare results on Drive after Colab finishes:
   ```powershell
   .venv\Scripts\python.exe tools\compare_results.py --csv "G:\My Drive\TS_Research\results\experiments.csv"
   ```

## Iterating on an Existing Idea Branch
When the user is already on `idea/<short-slug>` and asks to refine the same idea:
- Minor bugfixes/hyperparameter tweaks proceed directly on the current branch; major architectural/theoretical pivots should still go through a quick brainstorm + plan check first.
1. Stay on the same branch (do not branch again unless requested).
2. Edit code/config → re-run `tools\smoke_test.py` and `--dry_run` until `PASS`.
3. Provide `git add ...`, `git commit -m "..."`, `git push`, and remind the user to re-run the setup cell (pulls latest commit) and training cell on Colab.
