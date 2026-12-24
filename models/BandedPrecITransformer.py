import torch
import torch.nn as nn
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding_inverted
from layers.banded_precision import BandedPrecisionHead, compute_banded_precision_loss


class Model(nn.Module):
    """iTransformer backbone with a sparse/banded Cholesky Precision Head reading encoder features."""

    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len

        self.enc_embedding = DataEmbedding_inverted(
            configs.seq_len, configs.d_model, configs.embed, configs.freq, configs.dropout
        )
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(
                            False,
                            configs.factor,
                            attention_dropout=configs.dropout,
                            output_attention=False,
                        ),
                        configs.d_model,
                        configs.n_heads,
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for _ in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model),
        )
        self.projection = nn.Linear(configs.d_model, configs.pred_len, bias=True)

        self.prec_mode = str(getattr(configs, 'prec_mode', 'mse_nll'))
        self.prec_band_k = int(getattr(configs, 'prec_band_k', 2))
        self.prec_lags = getattr(configs, 'prec_lags', None)
        self.prec_lambda = float(getattr(configs, 'prec_lambda', 0.2))
        self.prec_gamma = float(getattr(configs, 'prec_gamma', 0.5))
        self.prec_warmup = int(getattr(configs, 'prec_warmup', 2))

        self.prec_head = BandedPrecisionHead(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            band_k=self.prec_band_k,
            lags=self.prec_lags,
            in_dim=configs.d_model,
            d_prec=min(int(configs.d_model), 64),
            dropout=float(getattr(configs, 'dropout', 0.1)),
        )
        self._last_prec_params = None
        self._last_stats = None

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        # Normalization from Non-stationary Transformer
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc = x_enc / stdev

        _, _, N = x_enc.shape

        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, _ = self.encoder(enc_out, attn_mask=None)

        dec_out = self.projection(enc_out).permute(0, 2, 1)[:, :, :N]
        # De-Normalization from Non-stationary Transformer
        dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))

        if self.training:
            feat = enc_out[:, :N, :]
            diag_norm, off_norm = self.prec_head.forward_from_features(feat)
            stdev_safe = stdev.detach().clamp(min=1e-2)
            diag = (diag_norm / stdev_safe).clamp(min=1e-3, max=50.0)
            off = off_norm / stdev_safe.unsqueeze(-1)
            self._last_prec_params = (diag, off)
        else:
            self._last_prec_params = None

        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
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
