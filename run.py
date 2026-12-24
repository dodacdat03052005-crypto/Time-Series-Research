import argparse
import random
import numpy as np
import torch
from utils.print_args import print_args


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_setting(args, ii):
    return (
        f'{args.task_name}_{args.model_id}_{args.model}_{args.data}'
        f'_ft{args.features}_sl{args.seq_len}_ll{args.label_len}_pl{args.pred_len}'
        f'_dm{args.d_model}_nh{args.n_heads}_el{args.e_layers}_dl{args.d_layers}'
        f'_df{args.d_ff}_expand{args.expand}_dc{args.d_conv}_fc{args.factor}'
        f'_eb{args.embed}_dt{args.distil}_{args.des}_{ii}'
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Long-Term Time Series Forecasting Research Framework (TSLib-based)')

    # basic config
    parser.add_argument('--task_name', type=str, default='long_term_forecast',
                        help='task name (focused on long_term_forecast)')
    parser.add_argument('--is_training', type=int, default=1, help='1: train+test, 0: test only')
    parser.add_argument('--model_id', type=str, required=True, default='test', help='experiment/model id')
    parser.add_argument('--model', type=str, required=True, default='DLinear',
                        help='model name matching models/<Name>.py')

    # data loader
    parser.add_argument('--data', type=str, required=True, default='ETTh1',
                        help='dataset key: [ETTh1, ETTh2, ETTm1, ETTm2, custom]')
    parser.add_argument('--root_path', type=str, default='./dataset/ETT-small/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file name')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting mode: [M, S, MS]')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding: [s, t, h, d, b, w, m]')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/',
                        help='local directory for fast training checkpoints')
    parser.add_argument('--results_dir', type=str, default='./results/',
                        help='directory to save metrics.npy and experiments.csv')
    parser.add_argument('--drive_ckpt_dir', type=str, default='',
                        help='optional Drive path to copy best checkpoint.pth once after training')
    parser.add_argument('--save_preds', action='store_true', default=False,
                        help='save pred.npy and true.npy in results_dir')
    parser.add_argument('--save_vis', action='store_true', default=False,
                        help='save test prediction PDF plots in ./test_results/')

    # forecasting task
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
    parser.add_argument('--inverse', action='store_true', help='inverse output data', default=False)

    # model define (kept compatible with TSLib baselines)
    parser.add_argument('--expand', type=int, default=2, help='expansion factor for Mamba')
    parser.add_argument('--d_conv', type=int, default=4, help='conv kernel size for Mamba')
    parser.add_argument('--tv_dt', type=int, default=0, help='time variant dt for MambaSL')
    parser.add_argument('--tv_B', type=int, default=0, help='time variant B for MambaSL')
    parser.add_argument('--tv_C', type=int, default=0, help='time variant C for MambaSL')
    parser.add_argument('--use_D', type=int, default=0, help='use D for MambaSL')
    parser.add_argument('--top_k', type=int, default=5, help='for TimesBlock')
    parser.add_argument('--num_kernels', type=int, default=6, help='for Inception')
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size')
    parser.add_argument('--d_model', type=int, default=512, help='dimension of model')
    parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='disable distilling in encoder', default=True)
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding: [timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--channel_independence', type=int, default=1,
                        help='0: channel dependence, 1: channel independence')
    parser.add_argument('--decomp_method', type=str, default='moving_avg',
                        help='series decomposition method: [moving_avg, dft_decomp]')
    parser.add_argument('--use_norm', type=int, default=1, help='whether to use normalize: 1 True, 0 False')
    parser.add_argument('--down_sampling_layers', type=int, default=0, help='num of down sampling layers')
    parser.add_argument('--down_sampling_window', type=int, default=1, help='down sampling window size')
    parser.add_argument('--down_sampling_method', type=str, default=None,
                        help='down sampling method: [avg, max, conv]')
    parser.add_argument('--seg_len', type=int, default=96,
                        help='segment length for SegRNN')

    # optimization
    parser.add_argument('--num_workers', type=int, default=2, help='data loader num workers (Colab-safe default)')
    parser.add_argument('--itr', type=int, default=1, help='experiment iterations')
    parser.add_argument('--train_epochs', type=int, default=10, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size')
    parser.add_argument('--patience', type=int, default=3, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
    parser.add_argument('--des', type=str, default='test', help='experiment description')
    parser.add_argument('--loss', type=str, default='MSE', help='loss function')
    parser.add_argument('--prec_mode', type=str, default='pure_nll',
                        choices=['pure_nll', 'mse_nll', 'decoupled'],
                        help='banded precision loss mode: pure_nll, mse_nll, or decoupled')
    parser.add_argument('--prec_band_k', type=int, default=2, help='banded precision off-diagonal width K')
    parser.add_argument('--prec_lags', type=int, nargs='+', default=None,
                        help='optional explicit sparse lag offsets for banded precision, e.g. 1 2 24')
    parser.add_argument('--prec_lambda', type=float, default=0.2, help='weight for decoupled Mahalanobis term')
    parser.add_argument('--prec_gamma', type=float, default=0.5, help='regularization weight anchoring L near I')
    parser.add_argument('--prec_warmup', type=int, default=2, help='warmup epochs before enabling Mahalanobis term')
    parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate schedule')
    parser.add_argument('--use_amp', action='store_true', default=False,
                        help='use automatic mixed precision training on CUDA')

    # GPU
    parser.add_argument('--use_gpu', action='store_true', default=True, help='use gpu (default: on)')
    parser.add_argument('--no_use_gpu', action='store_false', dest='use_gpu', help='force cpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu id')
    parser.add_argument('--gpu_type', type=str, default='cuda', help='gpu type: [cuda, mps]')
    parser.add_argument('--use_multi_gpu', action='store_true', default=False, help='use multiple gpus')
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multiple gpus')

    # Weights & Biases
    parser.add_argument('--use_wandb', action='store_true', default=False, help='enable W&B logging')
    parser.add_argument('--wandb_project', type=str, default='ts-research', help='W&B project name')
    parser.add_argument('--wandb_entity', type=str, default='', help='W&B entity/team (optional)')
    parser.add_argument('--wandb_name', type=str, default='', help='custom W&B run name')
    parser.add_argument('--wandb_tags', type=str, default='', help='comma-separated W&B tags')

    # de-stationary projector params
    parser.add_argument('--p_hidden_dims', type=int, nargs='+', default=[128, 128],
                        help='hidden layer dimensions of projector (List)')
    parser.add_argument('--p_hidden_layers', type=int, default=2, help='number of hidden layers in projector')

    # metrics (dtw)
    parser.add_argument('--use_dtw', action='store_true', default=False,
                        help='enable dtw metric (slow; default: off)')

    # augmentation
    parser.add_argument('--augmentation_ratio', type=int, default=0, help='augmentation multiplier')
    parser.add_argument('--seed', type=int, default=2021, help='random seed')
    parser.add_argument('--jitter', default=False, action='store_true')
    parser.add_argument('--scaling', default=False, action='store_true')
    parser.add_argument('--permutation', default=False, action='store_true')
    parser.add_argument('--randompermutation', default=False, action='store_true')
    parser.add_argument('--magwarp', default=False, action='store_true')
    parser.add_argument('--timewarp', default=False, action='store_true')
    parser.add_argument('--windowslice', default=False, action='store_true')
    parser.add_argument('--windowwarp', default=False, action='store_true')
    parser.add_argument('--rotation', default=False, action='store_true')
    parser.add_argument('--spawner', default=False, action='store_true')
    parser.add_argument('--dtwwarp', default=False, action='store_true')
    parser.add_argument('--shapedtwwarp', default=False, action='store_true')
    parser.add_argument('--wdba', default=False, action='store_true')
    parser.add_argument('--discdtw', default=False, action='store_true')
    parser.add_argument('--discsdtw', default=False, action='store_true')
    parser.add_argument('--extra_tag', type=str, default='', help='extra tag')

    # TimeXer / PatchTST
    parser.add_argument('--patch_len', type=int, default=16, help='patch length')

    # GCN
    parser.add_argument('--node_dim', type=int, default=10)
    parser.add_argument('--gcn_depth', type=int, default=2)
    parser.add_argument('--gcn_dropout', type=float, default=0.3)
    parser.add_argument('--propalpha', type=float, default=0.3)
    parser.add_argument('--conv_channel', type=int, default=32)
    parser.add_argument('--skip_channel', type=int, default=32)

    parser.add_argument('--individual', action='store_true', default=False,
                        help='DLinear: separate linear layer per variate')

    # TimeFilter
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--top_p', type=float, default=0.5)
    parser.add_argument('--pos', type=int, choices=[0, 1], default=1)

    args = parser.parse_args()
    set_seed(args.seed)

    if torch.cuda.is_available() and args.use_gpu:
        args.device = torch.device(f'cuda:{args.gpu}')
        print(f'Using GPU: cuda:{args.gpu}')
    else:
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available() and args.use_gpu:
            args.device = torch.device('mps')
            args.gpu_type = 'mps'
            print('Using MPS')
        else:
            args.use_gpu = False
            args.device = torch.device('cpu')
            print('Using CPU')

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        args.device_ids = [int(id_) for id_ in args.devices.split(',')]
        args.gpu = args.device_ids[0]

    print('Args in experiment:')
    print_args(args)

    from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast

    if args.is_training:
        for ii in range(args.itr):
            exp = Exp_Long_Term_Forecast(args)
            setting = build_setting(args, ii)

            print(f'>>>>>>>start training : {setting}>>>>>>>>>>>>>>>>>>>>>>>>>>')
            exp.train(setting)

            print(f'>>>>>>>testing : {setting}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
            exp.test(setting)
            if args.use_gpu:
                if args.gpu_type == 'mps':
                    torch.backends.mps.empty_cache()
                elif args.gpu_type == 'cuda':
                    torch.cuda.empty_cache()
    else:
        exp = Exp_Long_Term_Forecast(args)
        setting = build_setting(args, 0)

        print(f'>>>>>>>testing : {setting}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
        exp.test(setting, test=1)
        if args.use_gpu:
            if args.gpu_type == 'mps':
                torch.backends.mps.empty_cache()
            elif args.gpu_type == 'cuda':
                torch.cuda.empty_cache()
