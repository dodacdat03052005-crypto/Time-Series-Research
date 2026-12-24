"""Run one or more Long-Term Forecasting experiments from a YAML config file.

Usage:
    python tools/run_config.py --config configs/baselines/dlinear_etth1.yaml
    python tools/run_config.py --config configs/baselines/patchtst_etth1.yaml --use_wandb --drive_ckpt_dir /content/drive/MyDrive/TS_Research/checkpoints
"""

import argparse
import os
import subprocess
import sys
import yaml

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build_cli_flags(cfg):
    flags = []
    for key, val in cfg.items():
        if val is None or val == '':
            continue
        flag = f'--{key}'
        if isinstance(val, bool):
            if key == 'use_gpu':
                flags.append('--use_gpu' if val else '--no_use_gpu')
            elif key == 'distil':
                # In run.py, --distil disables distilling (default True)
                if not val:
                    flags.append('--distil')
            elif val:
                flags.append(flag)
        elif isinstance(val, list):
            flags.append(flag)
            flags.extend(str(item) for item in val)
        else:
            flags.extend([flag, str(val)])
    return flags


def main():
    parser = argparse.ArgumentParser(description='YAML config runner for run.py')
    parser.add_argument('--config', type=str, required=True, help='Path to YAML config file')
    parser.add_argument('--checkpoints', type=str, default=None, help='Override checkpoints dir')
    parser.add_argument('--results_dir', type=str, default=None, help='Override results dir')
    parser.add_argument('--root_path', type=str, default=None, help='Override dataset root_path')
    parser.add_argument('--drive_ckpt_dir', type=str, default=None, help='Override Drive checkpoint archive dir')
    parser.add_argument('--train_epochs', type=int, default=None, help='Override train_epochs')
    parser.add_argument('--batch_size', type=int, default=None, help='Override batch_size')
    parser.add_argument('--num_workers', type=int, default=None, help='Override num_workers')
    parser.add_argument('--use_amp', action='store_true', default=False, help='Enable AMP')
    parser.add_argument('--use_wandb', action='store_true', default=False, help='Enable W&B logging')
    parser.add_argument('--wandb_project', type=str, default=None, help='Override W&B project')
    parser.add_argument('--wandb_entity', type=str, default=None, help='Override W&B entity')
    parser.add_argument('--save_preds', action='store_true', default=False, help='Save pred.npy and true.npy')
    parser.add_argument('--save_vis', action='store_true', default=False, help='Save prediction PDF plots')
    parser.add_argument('--dry_run', action='store_true', default=False, help='Print commands without executing')
    args = parser.parse_args()

    config_path = args.config if os.path.isabs(args.config) else os.path.join(ROOT_DIR, args.config)
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f) or {}

    # Extract sweep list (pred_lens) and optional per-horizon overrides
    pred_lens = cfg.pop('pred_lens', None)
    horizon_overrides = cfg.pop('horizon_overrides', {}) or {}
    if pred_lens is None:
        pred_lens = [cfg.get('pred_len', 96)]

    # Apply CLI overrides
    override_keys = [
        'checkpoints', 'results_dir', 'root_path', 'drive_ckpt_dir',
        'train_epochs', 'batch_size', 'num_workers', 'wandb_project', 'wandb_entity',
    ]
    for k in override_keys:
        v = getattr(args, k)
        if v is not None:
            cfg[k] = v

    for bool_key in ['use_amp', 'use_wandb', 'save_preds', 'save_vis']:
        if getattr(args, bool_key):
            cfg[bool_key] = True

    base_model_id = cfg.get('model_id', f"{cfg.get('data', 'exp')}_{cfg.get('seq_len', 96)}")

    for pl in pred_lens:
        run_cfg = dict(cfg)
        run_cfg['pred_len'] = pl
        if pl in horizon_overrides:
            run_cfg.update(horizon_overrides[pl])
        elif str(pl) in horizon_overrides:
            run_cfg.update(horizon_overrides[str(pl)])

        if len(pred_lens) > 1 or 'model_id' not in cfg:
            run_cfg['model_id'] = f"{base_model_id}_{pl}"

        cmd = [sys.executable, '-u', 'run.py'] + build_cli_flags(run_cfg)
        print('\n=== Running ===')
        print(' '.join(cmd))
        if not args.dry_run:
            subprocess.run(cmd, cwd=ROOT_DIR, check=True)


if __name__ == '__main__':
    main()
