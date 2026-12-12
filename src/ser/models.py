"""Neural models trained from scratch on log-mel spectrograms."""
import torch
from torch import nn


class CNNBiLSTM(nn.Module):
    """Small CNN front-end for local spectral patterns + BiLSTM over time + attention pooling.

    Input: (batch, 1, n_mels, frames). Output: class logits.
    Kept small on purpose: TurEV-DB has ~1.4k training clips per fold.
    """

    def __init__(self, n_classes: int, n_mels: int = 64, channels: int = 32,
                 lstm_hidden: int = 64, dropout: float = 0.3):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(),
                nn.MaxPool2d((2, 2)),
                nn.Dropout(dropout / 2),
            )

        self.cnn = nn.Sequential(block(1, channels), block(channels, channels * 2), block(channels * 2, channels * 2))
        freq_out = n_mels // 8
        self.lstm = nn.LSTM(channels * 2 * freq_out, lstm_hidden, batch_first=True, bidirectional=True)
        self.att = nn.Linear(2 * lstm_hidden, 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * lstm_hidden, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.cnn(x)                                # (B, C, F', T')
        b, c, f, t = h.shape
        h = h.permute(0, 3, 1, 2).reshape(b, t, c * f)  # (B, T', C*F')
        h, _ = self.lstm(h)                            # (B, T', 2H)
        w = torch.softmax(self.att(h), dim=1)          # attention weights over time
        pooled = (w * h).sum(dim=1)
        return self.head(pooled)
