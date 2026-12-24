---
name: git-colab-workflow
description: >-
  Use this skill whenever the user asks how to use Git, GitHub, branches, push/pull/merge/rollback, Google Colab, Drive symlink, or W&B setup, or says they forgot a command.
---

# Git, GitHub & Colab Runbook (Zero-Ambiguity Guide)

When answering the user about Git/GitHub/Colab commands, always give **numbered, exact, copy-pasteable commands** and state briefly what each command does.

## Common Scenarios

### Check where you are & what changed
```powershell
git status -sb
git branch -a
```

### Start a new idea branch from `main`
```powershell
git checkout main
git pull origin main
git checkout -b idea/<ten-y-tuong>
```

### Save & push changes on current branch
```powershell
git add .
git commit -m "mo ta ngan gon thay doi"
git push -u origin HEAD
```
(Subsequent pushes on the same branch only need `git push`.)

### Switch back to `main` or another branch
```powershell
git checkout main
```
If Git complains about uncommitted files, either commit them or stash them:
```powershell
git stash
git checkout main
```

### Discard local uncommitted changes to a file
```powershell
git checkout -- <path/to/file>
```

### Keep a winning idea (merge into `main` later — optional)
Only merge into `main` if the user explicitly wants the idea to become part of the permanent framework:
```powershell
git checkout main
git merge idea/<ten-y-tuong>
git push origin main
```

### Delete a failed idea branch (code stays clean, Drive logs remain)
```powershell
git checkout main
git branch -D idea/<ten-y-tuong>
git push origin --delete idea/<ten-y-tuong>
```

### Safety Checklist Before Answering
- Never commit `dataset/`, `checkpoints/`, `results/`, `.venv/`, or `*.pth` files (already ignored in `.gitignore`).
- Never leave `WANDB_API_KEY` or GitHub Personal Access Token hardcoded inside `.py`, `.yaml`, or `.ipynb` files.
- Remind the user that if they pushed a fix to Colab's current branch, re-running Cell 2 of `notebooks/colab_runner.ipynb` automatically fetches & resets to the latest commit of `BRANCH`.
