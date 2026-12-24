import torch
import torch.nn as nn
from layers.Autoformer_EncDec import series_decomp
from layers.banded_precision import BandedPrecisionHead, compute_banded_precision_loss


class Model(nn.Module):
    """DLinear backbone with a Banded Cholesky Precision Head predicting Sigma^-1."""

    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        if self.task_name in ('classification', 'anomaly_detection', 'imputation'):
            self.pred_len = configs.seq_len
        else:
            self.pred_len = configs.pred_len

        self.decompsition = series_decomp(configs.moving_avg)
        self.individual = bool(getattr(configs, 'individual', False))
        self.channels = configs.enc_in

        if self.individual:
            self.Linear_Seasonal = nn.ModuleList()
            self.Linear_Trend = nn.ModuleList()
            for i in range(self.channels):
                self.Linear_Seasonal.append(nn.Linear(self.seq_len, self.pred_len))
                self.Linear_Trend.append(nn.Linear(self.seq_len, self.pred_len))
                self.Linear_Seasonal[i].weight = nn.Parameter(
                    (1 / self.seq_len) * torch.ones([self.pred_len, self.seq_len])
                )
                self.Linear_Trend[i].weight = nn.Parameter(
                    (1 / self.seq_len) * torch.ones([self.pred_len, self.seq_len])
                )
        else:
            self.Linear_Seasonal = nn.Linear(self.seq_len, self.pred_len)
            self.Linear_Trend = nn.Linear(self.seq_len, self.pred_len)
            self.Linear_Seasonal.weight = nn.Parameter(
                (1 / self.seq_len) * torch.ones([self.pred_len, self.seq_len])
            )
            self.Linear_Trend.weight = nn.Parameter(
                (1 / self.seq_len) * torch.ones([self.pred_len, self.seq_len])
            )

        self.prec_mode = str(getattr(configs, 'prec_mode', 'pure_nll'))
        self.prec_band_k = int(getattr(configs, 'prec_band_k', 2))
        self.prec_lags = getattr(configs, 'prec_lags', None)
        self.prec_lambda = float(getattr(configs, 'prec_lambda', 0.2))
        self.prec_gamma = float(getattr(configs, 'prec_gamma', 0.5))
        self.prec_warmup = int(getattr(configs, 'prec_warmup', 2))

        d_prec = min(int(getattr(configs, 'd_model', 64)), 64)
        dropout = float(getattr(configs, 'dropout', 0.1))
        self.prec_head = BandedPrecisionHead(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            band_k=self.prec_band_k,
            d_prec=d_prec,
            dropout=dropout,
            lags=self.prec_lags,
        )
        self._last_prec_params = None
        self._last_stats = None

    def encoder(self, x):
        seasonal_init, trend_init = self.decompsition(x)
        seasonal_init = seasonal_init.permute(0, 2, 1)
        trend_init = trend_init.permute(0, 2, 1)
        if self.individual:
            seasonal_output = torch.zeros(
                [seasonal_init.size(0), seasonal_init.size(1), self.pred_len],
                dtype=seasonal_init.dtype,
                device=seasonal_init.device,
            )
            trend_output = torch.zeros(
                [trend_init.size(0), trend_init.size(1), self.pred_len],
                dtype=trend_init.dtype,
                device=trend_init.device,
            )
            for i in range(self.channels):
                seasonal_output[:, i, :] = self.Linear_Seasonal[i](seasonal_init[:, i, :])
                trend_output[:, i, :] = self.Linear_Trend[i](trend_init[:, i, :])
        else:
            seasonal_output = self.Linear_Seasonal(seasonal_init)
            trend_output = self.Linear_Trend(trend_init)
        x = seasonal_output + trend_output
        return x.permute(0, 2, 1)

    def forecast(self, x_enc):
        return self.encoder(x_enc)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out = self.forecast(x_enc)
        if self.training:
            self._last_prec_params = self.prec_head(x_enc)
        else:
            self._last_prec_params = None
        return dec_out[:, -self.pred_len:, :]

    def compute_loss(self, outputs, batch_y, epoch=0, f_dim=0):
        if self._last_prec_params is None:
            raise RuntimeError(
                'Precision parameters missing; call forward() in training mode first.'
            )
        diag, off = self._last_prec_params
        self._last_prec_params = None
        diag = diag[:, -self.pred_len:, f_dim:]
        off = off[:, -self.pred_len:, f_dim:, :]
        loss, stats = compute_banded_precision_loss(
            outputs,
            batch_y,
            diag,
            off,
            epoch=epoch,
            prec_lambda=self.prec_lambda,
            prec_gamma=self.prec_gamma,
            prec_warmup=self.prec_warmup,
            prec_mode=self.prec_mode,
            lags=self.prec_head.lags,
        )
        self._last_stats = stats
        return loss
