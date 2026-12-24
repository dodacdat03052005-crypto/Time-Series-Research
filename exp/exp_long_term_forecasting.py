from contextlib import nullcontext
import os
import shutil
import time
import warnings
import numpy as np
import torch
import torch.nn as nn
from torch import optim

from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.dtw_metric import accelerated_dtw
from utils.exp_logger import ExperimentLogger, get_git_info, sanitize_name
from utils.metrics import metric
from utils.tools import EarlyStopping, adjust_learning_rate, visual

warnings.filterwarnings('ignore')


def _amp_autocast(enabled, device):
    if not (enabled and device.type == 'cuda'):
        return nullcontext()
    if hasattr(torch, 'amp') and hasattr(torch.amp, 'autocast'):
        return torch.amp.autocast('cuda')
    return torch.cuda.amp.autocast()


def _create_grad_scaler():
    if hasattr(torch, 'amp') and hasattr(torch.amp, 'GradScaler'):
        return torch.amp.GradScaler('cuda')
    return torch.cuda.amp.GradScaler()


def _load_state_dict(ckpt_path, device):
    try:
        return torch.load(ckpt_path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(ckpt_path, map_location=device)
    except Exception:
        return torch.load(ckpt_path, map_location=device, weights_only=False)


class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        super(Exp_Long_Term_Forecast, self).__init__(args)
        self.logger = None
        self.last_train_time_sec = 0.0

    def _build_model(self):
        model = self.model_dict[self.args.model](self.args).float()
        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        return optim.Adam(self.model.parameters(), lr=self.args.learning_rate)

    def _select_criterion(self):
        return nn.MSELoss()

    def _archive_checkpoint_to_drive(self, best_model_path, setting):
        drive_dir = getattr(self.args, 'drive_ckpt_dir', '')
        if not drive_dir:
            return
        branch, _ = get_git_info()
        dst_dir = os.path.join(drive_dir, sanitize_name(branch), setting)
        os.makedirs(dst_dir, exist_ok=True)
        dst_path = os.path.join(dst_dir, 'checkpoint.pth')
        shutil.copy2(best_model_path, dst_path)
        print(f"Archived best checkpoint to Drive: {dst_path}")

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for _, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                with _amp_autocast(self.args.use_amp, self.device):
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                loss = criterion(outputs.detach(), batch_y.detach())
                total_loss.append(loss.item())

        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        os.makedirs(path, exist_ok=True)

        self.logger = ExperimentLogger(self.args, setting, self.model)
        train_start_time = time.time()
        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        use_amp_cuda = bool(self.args.use_amp and self.device.type == 'cuda')
        scaler = _create_grad_scaler() if use_amp_cuda else None
        base_model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        use_banded_prec_loss = (
            getattr(self.args, 'loss', 'MSE') == 'banded_precision'
            and hasattr(base_model, 'compute_loss')
        )

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []
            prec_stats = []

            self.model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                with _amp_autocast(self.args.use_amp, self.device):
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                    f_dim = -1 if self.args.features == 'MS' else 0
                    outputs = outputs[:, -self.args.pred_len:, f_dim:]
                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                    if use_banded_prec_loss:
                        loss = base_model.compute_loss(outputs, batch_y, epoch=epoch, f_dim=f_dim)
                        if getattr(base_model, '_last_stats', None) is not None:
                            prec_stats.append(base_model._last_stats)
                    else:
                        loss = criterion(outputs, batch_y)
                    train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()

            epoch_duration = time.time() - epoch_time
            print("Epoch: {} cost time: {:.2f}s".format(epoch + 1, epoch_duration))
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)

            current_lr = model_optim.param_groups[0]['lr']
            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))
            if prec_stats:
                diag_train_mse = float(np.mean([s['train_mse'] for s in prec_stats]))
                diag_nll = float(np.mean([s['nll'] for s in prec_stats]))
                diag_min = float(np.min([s['diag_min'] for s in prec_stats]))
                diag_mean = float(np.mean([s['diag_mean'] for s in prec_stats]))
                diag_max = float(np.max([s['diag_max'] for s in prec_stats]))
                off_mean = float(np.mean([s['off_mean'] for s in prec_stats]))
                off_abs = float(np.mean([s['off_abs'] for s in prec_stats]))
                print(
                    "  [PrecDiag] train_mse: {:.6f} | nll: {:.6f} | diag(min/mean/max): {:.3f}/{:.3f}/{:.3f} | off(mean/abs): {:+.4f}/{:.4f}".format(
                        diag_train_mse, diag_nll, diag_min, diag_mean, diag_max, off_mean, off_abs
                    )
                )
            if self.logger is not None:
                self.logger.log_epoch(epoch + 1, train_loss, vali_loss, test_loss, current_lr, epoch_duration)

            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(model_optim, epoch + 1, self.args)

        self.last_train_time_sec = time.time() - train_start_time
        best_model_path = os.path.join(path, 'checkpoint.pth')
        self.model.load_state_dict(_load_state_dict(best_model_path, self.device))
        self._archive_checkpoint_to_drive(best_model_path, setting)

        return self.model

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        if test:
            print('loading model')
            ckpt_path = os.path.join(self.args.checkpoints, setting, 'checkpoint.pth')
            self.model.load_state_dict(_load_state_dict(ckpt_path, self.device))

        if self.logger is None:
            self.logger = ExperimentLogger(self.args, setting, self.model)

        preds = []
        trues = []
        save_vis = bool(getattr(self.args, 'save_vis', False))
        vis_folder = os.path.join('./test_results', setting)
        if save_vis:
            os.makedirs(vis_folder, exist_ok=True)

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                with _amp_autocast(self.args.use_amp, self.device):
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, :]
                batch_y = batch_y[:, -self.args.pred_len:, :].to(self.device)
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()

                if test_data.scale and self.args.inverse:
                    shape = batch_y.shape
                    if outputs.shape[-1] != batch_y.shape[-1]:
                        outputs = np.tile(outputs, [1, 1, int(batch_y.shape[-1] / outputs.shape[-1])])
                    outputs = test_data.inverse_transform(outputs.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    batch_y = test_data.inverse_transform(batch_y.reshape(shape[0] * shape[1], -1)).reshape(shape)

                outputs = outputs[:, :, f_dim:]
                batch_y = batch_y[:, :, f_dim:]

                preds.append(outputs)
                trues.append(batch_y)

                if save_vis and i % 20 == 0:
                    inp = batch_x.detach().cpu().numpy()
                    if test_data.scale and self.args.inverse:
                        shape = inp.shape
                        inp = test_data.inverse_transform(inp.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    gt = np.concatenate((inp[0, :, -1], batch_y[0, :, -1]), axis=0)
                    pd_seq = np.concatenate((inp[0, :, -1], outputs[0, :, -1]), axis=0)
                    visual(gt, pd_seq, os.path.join(vis_folder, f'{i}.pdf'))

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        print('test shape:', preds.shape, trues.shape)

        results_dir = getattr(self.args, 'results_dir', './results')
        folder_path = os.path.join(results_dir, setting)
        os.makedirs(folder_path, exist_ok=True)

        if self.args.use_dtw:
            dtw_list = []
            manhattan_distance = lambda x, y: np.abs(x - y)
            for i in range(preds.shape[0]):
                x = preds[i].reshape(-1, 1)
                y = trues[i].reshape(-1, 1)
                if i % 100 == 0:
                    print("calculating dtw iter:", i)
                d, _, _, _ = accelerated_dtw(x, y, dist=manhattan_distance)
                dtw_list.append(d)
            dtw_val = float(np.array(dtw_list).mean())
        else:
            dtw_val = 'Not calculated'

        mae, mse, rmse, mape, mspe = metric(preds, trues)
        print('mse:{}, mae:{}, dtw:{}'.format(mse, mae, dtw_val))

        np.save(os.path.join(folder_path, 'metrics.npy'), np.array([mae, mse, rmse, mape, mspe]))
        if getattr(self.args, 'save_preds', False):
            np.save(os.path.join(folder_path, 'pred.npy'), preds)
            np.save(os.path.join(folder_path, 'true.npy'), trues)

        if self.logger is not None:
            self.logger.log_test(mae, mse, rmse, mape, mspe, dtw_val, self.last_train_time_sec)
            self.logger = None

        return mae, mse, rmse, mape, mspe
