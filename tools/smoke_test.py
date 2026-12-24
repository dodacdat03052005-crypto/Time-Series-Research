"""Local CPU/GPU smoke test for any model under models/<Name>.py.

Usage:
    python tools/smoke_test.py --model DLinear
    python tools/smoke_test.py --model PatchTST --seq_len 96 --pred_len 96 --enc_in 7 --d_model 64
"""

import argparse
import os
import sys
import time
import torch
import torch.nn as nn

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from exp.exp_basic import LazyModelDict


def build_default_args(cli_args):
    return argparse.Namespace(
        task_name='long_term_forecast',
        is_training=1,
        model_id='smoke_test',
        model=cli_args.model,
        data='ETTh1',
        root_path='./dataset/ETT-small/',
        data_path='ETTh1.csv',
        features='M',
        target='OT',
        freq='h',
        seq_len=cli_args.seq_len,
        label_len=cli_args.label_len,
        pred_len=cli_args.pred_len,
        inverse=False,
        expand=2,
        d_conv=4,
        tv_dt=0,
        tv_B=0,
        tv_C=0,
        use_D=0,
        top_k=5,
        num_kernels=6,
        enc_in=cli_args.enc_in,
        dec_in=cli_args.dec_in if cli_args.dec_in is not None else cli_args.enc_in,
        c_out=cli_args.c_out if cli_args.c_out is not None else cli_args.enc_in,
        d_model=cli_args.d_model,
        n_heads=cli_args.n_heads,
        e_layers=cli_args.e_layers,
        d_layers=cli_args.d_layers,
        d_ff=cli_args.d_ff,
        moving_avg=25,
        factor=3,
        distil=True,
        dropout=0.1,
        embed='timeF',
        activation='gelu',
        channel_independence=1,
        decomp_method='moving_avg',
        use_norm=1,
        down_sampling_layers=0,
        down_sampling_window=1,
        down_sampling_method=None,
        seg_len=96,
        p_hidden_dims=[128, 128],
        p_hidden_layers=2,
        patch_len=cli_args.patch_len,
        node_dim=10,
        gcn_depth=2,
        gcn_dropout=0.3,
        propalpha=0.3,
        conv_channel=32,
        skip_channel=32,
        individual=False,
        alpha=0.1,
        top_p=0.5,
        pos=1,
        use_gpu=(cli_args.device == 'cuda'),
        gpu=0,
        gpu_type='cuda',
        use_multi_gpu=False,
        devices='0',
    )


def scan_models(models_dir):
    model_map = {}
    for filename in os.listdir(models_dir):
        if filename.endswith('.py') and filename != '__init__.py':
            name = filename[:-3]
            model_map[name] = f'models.{name}'
    return model_map


def main():
    parser = argparse.ArgumentParser(description='Fast smoke test for Long-Term Forecasting models')
    parser.add_argument('--model', type=str, required=True, help='Model name matching models/<Name>.py')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--seq_len', type=int, default=96)
    parser.add_argument('--label_len', type=int, default=48)
    parser.add_argument('--pred_len', type=int, default=96)
    parser.add_argument('--enc_in', type=int, default=7)
    parser.add_argument('--dec_in', type=int, default=None)
    parser.add_argument('--c_out', type=int, default=None)
    parser.add_argument('--d_model', type=int, default=64)
    parser.add_argument('--d_ff', type=int, default=128)
    parser.add_argument('--n_heads', type=int, default=4)
    parser.add_argument('--e_layers', type=int, default=2)
    parser.add_argument('--d_layers', type=int, default=1)
    parser.add_argument('--patch_len', type=int, default=16)
    cli_args = parser.parse_args()

    os.chdir(ROOT_DIR)
    device = torch.device(cli_args.device if (cli_args.device == 'cpu' or torch.cuda.is_available()) else 'cpu')
    args = build_default_args(cli_args)

    print(f'[Smoke Test] Model={args.model} | Device={device} | B={cli_args.batch_size}, '
          f'L={args.seq_len}, label={args.label_len}, pred={args.pred_len}, C={args.enc_in}')

    model_dict = LazyModelDict(scan_models(os.path.join(ROOT_DIR, 'models')))
    model_cls = model_dict[args.model]
    model = model_cls(args).float().to(device)
    model.train()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    B = cli_args.batch_size
    x_enc = torch.randn(B, args.seq_len, args.enc_in, device=device)
    x_mark_enc = torch.randn(B, args.seq_len, 4, device=device)
    x_dec = torch.cat([
        torch.randn(B, args.label_len, args.dec_in, device=device),
        torch.zeros(B, args.pred_len, args.dec_in, device=device),
    ], dim=1)
    x_mark_dec = torch.randn(B, args.label_len + args.pred_len, 4, device=device)
    target = torch.randn(B, args.pred_len, args.c_out, device=device)

    t0 = time.perf_counter()
    out = model(x_enc, x_mark_enc, x_dec, x_mark_dec)

    if out is None or not isinstance(out, torch.Tensor):
        print(f'FAIL: model returned {type(out)} instead of torch.Tensor')
        sys.exit(1)

    if out.ndim != 3:
        print(f'FAIL: expected 3D output [B, pred_len, C], got shape {tuple(out.shape)}')
        sys.exit(1)

    pred = out[:, -args.pred_len:, :]
    expected_shape = (B, args.pred_len, args.c_out)
    if tuple(pred.shape) != expected_shape:
        print(f'FAIL: expected output slice shape {expected_shape}, got {tuple(pred.shape)}')
        sys.exit(1)

    if not torch.isfinite(pred).all():
        print('FAIL: output contains NaN or Inf')
        sys.exit(1)

    loss = nn.MSELoss()(pred, target)
    loss.backward()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    grad_ok = False
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            if not torch.isfinite(p.grad).all():
                print(f'FAIL: non-finite gradient in parameter "{name}"')
                sys.exit(1)
            grad_ok = True

    if trainable_params > 0 and not grad_ok:
        print('FAIL: no parameter received gradients after backward()')
        sys.exit(1)

    print(f'PASS: out={tuple(out.shape)} | loss={loss.item():.6f} | '
          f'params={total_params:,} (trainable={trainable_params:,}) | time={elapsed_ms:.1f} ms')
    sys.exit(0)


if __name__ == '__main__':
    main()
