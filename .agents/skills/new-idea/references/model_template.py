import torch
import torch.nn as nn


class Model(nn.Module):
    """Minimal Long-Term Forecasting model template compatible with TSLib + LazyModelDict.

    File location: models/<ModelName>.py
    CLI usage:     --model <ModelName>
    """

    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.label_len = configs.label_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.c_out = configs.c_out
        self.use_norm = getattr(configs, 'use_norm', 1)

        hidden_dim = configs.d_model
        dropout = configs.dropout

        self.net = nn.Sequential(
            nn.Linear(self.seq_len, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.pred_len),
        )

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        """
        Args:
            x_enc:      [B, seq_len, enc_in]
            x_mark_enc: [B, seq_len, T_mark]
            x_dec:      [B, label_len + pred_len, dec_in]
            x_mark_dec: [B, label_len + pred_len, T_mark]
            mask:       optional unused mask
        Returns:
            out:        [B, pred_len, c_out]
        """
        if self.use_norm:
            # RevIN-style instance normalization per sample & channel
            means = x_enc.mean(dim=1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc = x_enc / stdev

        # [B, seq_len, C] -> [B, C, seq_len] -> [B, C, pred_len] -> [B, pred_len, C]
        out = self.net(x_enc.permute(0, 2, 1)).permute(0, 2, 1)

        if self.use_norm:
            out = out * stdev + means

        return out[:, -self.pred_len:, :self.c_out]
