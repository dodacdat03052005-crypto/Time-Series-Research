import csv
import datetime
import os
import subprocess

CSV_COLUMNS = [
    'timestamp',
    'branch',
    'commit',
    'model',
    'model_id',
    'data',
    'features',
    'seq_len',
    'label_len',
    'pred_len',
    'mse',
    'mae',
    'rmse',
    'mape',
    'mspe',
    'train_time_sec',
    'params_m',
    'des',
    'setting',
]


def get_git_info():
    """Return (branch, short_commit) safely even outside a git checkout."""
    def _run(cmd):
        return subprocess.check_output(
            cmd, stderr=subprocess.DEVNULL, text=True
        ).strip()

    try:
        branch = _run(['git', 'rev-parse', '--abbrev-ref', 'HEAD'])
    except Exception:
        branch = 'unknown'

    try:
        commit = _run(['git', 'rev-parse', '--short', 'HEAD'])
    except Exception:
        commit = 'unknown'

    return branch, commit


def count_parameters(model):
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def sanitize_name(name):
    return str(name).replace('/', '__').replace('\\', '__').replace(' ', '_')


class ExperimentLogger:
    """Logs metrics to a structured CSV file and optionally to Weights & Biases."""

    def __init__(self, args, setting, model):
        self.args = args
        self.setting = setting
        self.branch, self.commit = get_git_info()
        self.total_params, self.trainable_params = count_parameters(model)
        self.params_m = self.total_params / 1e6

        self.csv_path = os.path.join(args.results_dir, 'experiments.csv')
        self.wandb = None
        self.run = None

        if getattr(args, 'use_wandb', False):
            self._init_wandb()

    def _init_wandb(self):
        try:
            import wandb
        except ImportError as exc:
            raise ImportError(
                "Flag --use_wandb is set, but `wandb` is not installed. "
                "Install it with: pip install wandb"
            ) from exc

        self.wandb = wandb
        default_name = f"{self.branch}_{self.args.model}_{self.args.data}_pl{self.args.pred_len}"
        run_name = getattr(self.args, 'wandb_name', '') or default_name

        tags = [self.branch, self.args.model, self.args.data]
        extra_tags = getattr(self.args, 'wandb_tags', '')
        if extra_tags:
            tags.extend([t.strip() for t in extra_tags.split(',') if t.strip()])

        config = {}
        for k, v in vars(self.args).items():
            config[k] = str(v) if k == 'device' else v
        config.update({
            'git_branch': self.branch,
            'git_commit': self.commit,
            'total_params': self.total_params,
            'trainable_params': self.trainable_params,
            'setting': self.setting,
        })

        entity = getattr(self.args, 'wandb_entity', '') or None
        project = getattr(self.args, 'wandb_project', 'ts-research') or 'ts-research'
        self.run = wandb.init(
            project=project,
            entity=entity,
            name=run_name,
            tags=tags,
            config=config,
            reinit=True,
        )

    def log_epoch(self, epoch, train_loss, vali_loss, test_loss, lr, epoch_time):
        if self.run is not None:
            self.run.log({
                'epoch': epoch,
                'train_loss': float(train_loss),
                'vali_loss': float(vali_loss),
                'test_loss': float(test_loss),
                'lr': float(lr),
                'epoch_time_sec': float(epoch_time),
            })

    def log_test(self, mae, mse, rmse, mape, mspe, dtw, train_time_sec):
        os.makedirs(os.path.dirname(self.csv_path) or '.', exist_ok=True)
        write_header = not os.path.exists(self.csv_path) or os.path.getsize(self.csv_path) == 0

        row = {
            'timestamp': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'branch': self.branch,
            'commit': self.commit,
            'model': self.args.model,
            'model_id': self.args.model_id,
            'data': self.args.data,
            'features': self.args.features,
            'seq_len': self.args.seq_len,
            'label_len': self.args.label_len,
            'pred_len': self.args.pred_len,
            'mse': f'{float(mse):.6f}',
            'mae': f'{float(mae):.6f}',
            'rmse': f'{float(rmse):.6f}',
            'mape': f'{float(mape):.6f}',
            'mspe': f'{float(mspe):.6f}',
            'train_time_sec': f'{float(train_time_sec):.2f}',
            'params_m': f'{self.params_m:.4f}',
            'des': self.args.des,
            'setting': self.setting,
        }

        with open(self.csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        print(f"Logged experiment row to: {self.csv_path}")

        if self.run is not None:
            summary = {
                'test/mse': float(mse),
                'test/mae': float(mae),
                'test/rmse': float(rmse),
                'test/mape': float(mape),
                'test/mspe': float(mspe),
                'train_time_sec': float(train_time_sec),
                'params_m': float(self.params_m),
            }
            if isinstance(dtw, (int, float)):
                summary['test/dtw'] = float(dtw)
            self.run.log(summary)
            for k, v in summary.items():
                self.run.summary[k] = v
            self.run.finish()
            self.run = None

    def close(self):
        if self.run is not None:
            self.run.finish()
            self.run = None
