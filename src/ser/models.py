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


def masked_attention_pool(h: torch.Tensor, att: nn.Linear, lengths: torch.Tensor | None) -> torch.Tensor:
    """Attention-weighted mean over time (B, T, D) -> (B, D); padded frames get zero weight."""
    scores = att(h).squeeze(-1)                                   # (B, T)
    if lengths is not None:
        t = torch.arange(h.shape[1], device=h.device)[None, :]
        scores = scores.masked_fill(t >= lengths[:, None].clamp(min=1), float("-inf"))
    w = torch.softmax(scores, dim=1).unsqueeze(-1)
    return (w * h).sum(dim=1)


class LLDGRU(nn.Module):
    """BiGRU over frame-level voice features (e.g. 25 eGeMAPS LLDs every 10 ms).

    Input: (B, F, T). Small on purpose; the features already encode pitch, loudness,
    voice quality and spectral shape, so the network only has to model their dynamics.
    """

    def __init__(self, n_features: int, n_classes: int, hidden: int = 64, layers: int = 1, dropout: float = 0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(n_features, hidden), nn.ReLU(), nn.Dropout(dropout / 2))
        self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True, bidirectional=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.att = nn.Linear(2 * hidden, 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, n_classes))

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        h = self.inp(x.transpose(1, 2))                           # (B, T, H)
        h, _ = self.gru(h)
        return self.head(masked_attention_pool(h, self.att, lengths))


class LLDCNN1D(nn.Module):
    """1D-CNN (temporal convolutions) over frame-level voice features. Input: (B, F, T)."""

    def __init__(self, n_features: int, n_classes: int, channels: int = 64, dropout: float = 0.3):
        super().__init__()

        def block(c_in, c_out, dilation):
            return nn.Sequential(
                nn.Conv1d(c_in, c_out, kernel_size=5, padding=2 * dilation, dilation=dilation),
                nn.BatchNorm1d(c_out), nn.ReLU(), nn.Dropout(dropout / 2))

        self.net = nn.Sequential(block(n_features, channels, 1), block(channels, channels, 2),
                                 block(channels, channels, 4))
        self.att = nn.Linear(channels, 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(channels, n_classes))

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        h = self.net(x).transpose(1, 2)                           # (B, T, C)
        return self.head(masked_attention_pool(h, self.att, lengths))


class WhisperEmotion(nn.Module):
    """Whisper encoder with the top `train_layers` layers fine-tuned and an attention-pooling head.

    The encoder normally expects 30 s of input; here its positional embeddings are cut to
    `max_frames // 2` so short clips are not padded to 30 s (about 12x faster for 2.5 s).
    Input: log-mel (B, n_mels, max_frames) from WhisperFeatureExtractor, cut to max_frames.
    """

    def __init__(self, model_id: str, n_classes: int, train_layers: int = 2, max_frames: int = 250,
                 dropout: float = 0.2, encoder_lr_scale: float = 0.05):
        super().__init__()
        from transformers import WhisperModel

        enc = WhisperModel.from_pretrained(model_id).get_encoder()
        n_pos = max_frames // 2                                   # conv front-end halves the frame rate
        enc.embed_positions.weight.data = enc.embed_positions.weight.data[:n_pos].clone()
        enc.embed_positions.num_embeddings = n_pos
        enc.config.max_source_positions = n_pos
        for p in enc.parameters():
            p.requires_grad = False
        self.trained = list(enc.layers[len(enc.layers) - train_layers:]) if train_layers > 0 else []
        for layer in self.trained:
            for p in layer.parameters():
                p.requires_grad = True
        if train_layers > 0:
            for p in enc.layer_norm.parameters():
                p.requires_grad = True
        self.encoder = enc
        d = enc.config.d_model
        self.att = nn.Linear(d, 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, n_classes))
        self.encoder_lr_scale = encoder_lr_scale

    def param_groups(self, lr: float):
        enc = [p for p in self.encoder.parameters() if p.requires_grad]
        head = list(self.att.parameters()) + list(self.head.parameters())
        groups = [{"params": head, "lr": lr}]
        if enc:
            groups.append({"params": enc, "lr": lr * self.encoder_lr_scale})
        return groups

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        h = self.encoder(x).last_hidden_state                     # (B, max_frames/2, D)
        enc_len = None if lengths is None else torch.div(lengths + 1, 2, rounding_mode="floor")
        return self.head(masked_attention_pool(h, self.att, enc_len))
