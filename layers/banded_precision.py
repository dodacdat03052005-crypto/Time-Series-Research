import math
import torch
import torch.nn as nn
import torch.nn.functional as F

_SOFTPLUS_INV_1 = math.log(math.e - 1.0)


class BandedPrecisionHead(nn.Module):
    """Predicts a sparse lower-triangular Cholesky factor L of precision Lambda = L L^T."""

    def __init__(
        self,
        seq_len,
        pred_len,
        band_k=2,
        d_prec=64,
        dropout=0.1,
        max_off=0.95,
        min_diag=1e-3,
        max_diag=20.0,
        in_dim=None,
        lags=None,
    ):
        super().__init__()
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.in_dim = int(seq_len if in_dim is None else in_dim)
        self.max_off = float(max_off)
        self.min_diag = float(min_diag)
        self.max_diag = float(max_diag)

        if lags is not None and len(lags) > 0:
            deduped = []
            seen = set()
            for raw_m in lags:
                m = int(raw_m)
                if 1 <= m < self.pred_len and m not in seen:
                    deduped.append(m)
                    seen.add(m)
            self.lags = deduped
        else:
            k_eff = min(max(0, int(band_k)), max(0, self.pred_len - 1))
            self.lags = list(range(1, k_eff + 1))

        self.num_off = len(self.lags)
        self.band_k = self.num_off

        self.net = nn.Sequential(
            nn.Linear(self.in_dim, d_prec),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_prec, self.pred_len * (1 + self.num_off)),
        )
        # Zero-init last layer so initial precision factor L starts at identity I.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

        if self.num_off > 0:
            off_mask = torch.ones(1, self.pred_len, 1, self.num_off)
            for j, m in enumerate(self.lags):
                start = max(0, self.pred_len - m)
                off_mask[:, start:, :, j] = 0.0
            self.register_buffer('off_mask', off_mask)

    def forward_from_features(self, feat):
        """Predict precision factor from channel-wise features.

        Args:
            feat: [B, C, in_dim]
        Returns:
            diag: [B, pred_len, C]
            off:  [B, pred_len, C, num_off]
        """
        B, C, _ = feat.shape
        h = (
            self.net(feat)
            .view(B, C, self.pred_len, 1 + self.num_off)
            .permute(0, 2, 1, 3)
        )
        diag = (F.softplus(h[..., 0] + _SOFTPLUS_INV_1) + self.min_diag).clamp(
            min=self.min_diag, max=self.max_diag
        )
        if self.num_off > 0:
            off = self.max_off * torch.tanh(h[..., 1:]) * self.off_mask.to(dtype=h.dtype)
        else:
            off = h.new_zeros(B, self.pred_len, C, 0)
        return diag, off

    def forward(self, x_enc):
        """
        Args:
            x_enc: [B, seq_len, C]
        Returns:
            diag: [B, pred_len, C]
            off:  [B, pred_len, C, num_off]
        """
        return self.forward_from_features(x_enc.permute(0, 2, 1))


def apply_banded_LT(e, diag, off, lags=None):
    """Computes z = L^T e for sparse lower-triangular L without in-place ops.

    Args:
        e:    [B, T, C]
        diag: [B, T, C]
        off:  [B, T, C, K]
        lags: optional list of positive lag offsets matching off's last dim
    Returns:
        z:    [B, T, C]
    """
    z = diag * e
    T = e.size(1)
    K = off.size(-1)
    lag_list = list(range(1, K + 1)) if lags is None else lags
    for j, m in enumerate(lag_list):
        if 1 <= m < T:
            e_shifted = F.pad(e[:, m:, :], (0, 0, 0, m))
            z = z + off[:, :, :, j] * e_shifted
    return z


def compute_banded_precision_loss(
    y_hat,
    y_true,
    diag,
    off,
    epoch=0,
    prec_lambda=0.2,
    prec_gamma=0.5,
    prec_warmup=2,
    min_diag=1e-3,
    prec_mode='pure_nll',
    lags=None,
):
    """Compute banded/sparse precision loss in FP32 and return (loss, stats).

    Modes:
        - 'pure_nll':  Gaussian MLE only (no detach, no MSE anchor, no reg, no warmup)
        - 'mse_nll':   Plain MSE + Gaussian NLL (no detach, no reg, no warmup)
        - 'decoupled': Original dual-branch stop-gradient loss with identity anchor & warmup
    """
    y_hat_f = y_hat.float()
    y_true_f = y_true.float()
    diag_f = diag.float()
    off_f = off.float()

    e = y_true_f - y_hat_f
    diag_safe = diag_f.clamp(min=min_diag)
    loss_mse = (e ** 2).mean()

    if prec_mode == 'pure_nll':
        z = apply_banded_LT(e, diag_safe, off_f, lags=lags)
        loss_nll = (0.5 * (z ** 2) - torch.log(diag_safe)).mean()
        loss = loss_nll
    elif prec_mode == 'mse_nll':
        z = apply_banded_LT(e, diag_safe, off_f, lags=lags)
        loss_nll = (0.5 * (z ** 2) - torch.log(diag_safe)).mean()
        loss = loss_mse + loss_nll
    elif prec_mode == 'decoupled':
        e_sg = e.detach()
        diag_sg = diag_safe.detach()
        off_sg = off_f.detach()

        eff_lambda = 0.0 if epoch < int(prec_warmup) else float(prec_lambda)
        if eff_lambda > 0.0:
            z_mean = apply_banded_LT(e, diag_sg, off_sg, lags=lags)
            loss_mean = loss_mse + eff_lambda * (z_mean ** 2).mean()
        else:
            loss_mean = loss_mse

        z_prec = apply_banded_LT(e_sg, diag_safe, off_f, lags=lags)
        loss_nll = (0.5 * (z_prec ** 2) - torch.log(diag_safe)).mean()
        reg_diag = ((diag_safe - 1.0) ** 2).mean()
        reg_off = (off_f ** 2).mean() if off_f.size(-1) > 0 else e.new_tensor(0.0)
        loss_prec = loss_nll + float(prec_gamma) * (reg_diag + reg_off)

        loss = loss_mean + loss_prec
    else:
        raise ValueError(
            f"Unsupported prec_mode='{prec_mode}'. Expected one of: pure_nll, mse_nll, decoupled."
        )

    stats = {
        'train_mse': float(loss_mse.detach().item()),
        'nll': float(loss_nll.detach().item()),
        'diag_min': float(diag_safe.detach().min().item()),
        'diag_mean': float(diag_safe.detach().mean().item()),
        'diag_max': float(diag_safe.detach().max().item()),
        'off_mean': float(off_f.detach().mean().item()) if off_f.size(-1) > 0 else 0.0,
        'off_abs': float(off_f.detach().abs().mean().item()) if off_f.size(-1) > 0 else 0.0,
    }
    return loss, stats
