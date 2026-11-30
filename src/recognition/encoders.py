"""인코더 3종. 입력 (B, L, 96) -> 요약 벡터 (B, D)."""
import torch
from torch import nn


class GRUEncoder(nn.Module):
    def __init__(self, in_dim=96, dim=128, layers=2, dropout=0.3):
        super().__init__()
        self.rnn = nn.GRU(in_dim, dim, layers, batch_first=True,
                          dropout=dropout, bidirectional=True)
        self.out_dim = dim * 2

    def forward(self, x):
        out, _ = self.rnn(x)
        return out.mean(dim=1)


class TransformerEncoder(nn.Module):
    def __init__(self, in_dim=96, dim=128, layers=3, heads=4, dropout=0.2, max_len=128):
        super().__init__()
        self.proj = nn.Linear(in_dim, dim)
        self.pos = nn.Parameter(torch.zeros(1, max_len, dim))  # 몇 번째 프레임인지
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 2, dropout, batch_first=True)
        self.body = nn.TransformerEncoder(layer, layers)
        self.out_dim = dim

    def forward(self, x):
        return self.body(self.proj(x) + self.pos[:, :x.shape[1]]).mean(dim=1)


class CNN1DEncoder(nn.Module):
    def __init__(self, in_dim=96, dim=128, dropout=0.2):
        super().__init__()

        def block(a, b):
            return nn.Sequential(nn.Conv1d(a, b, 5, padding=2), nn.BatchNorm1d(b),
                                 nn.ReLU(), nn.Dropout(dropout))

        self.body = nn.Sequential(block(in_dim, dim), block(dim, dim), block(dim, dim))
        self.out_dim = dim

    def forward(self, x):
        return self.body(x.transpose(1, 2)).mean(dim=2)  # (B, 96, L) -> (B, D)


ENCODERS = {"gru": GRUEncoder, "transformer": TransformerEncoder, "cnn1d": CNN1DEncoder}


class SignModel(nn.Module):
    """인코더 + 분류 헤드."""

    def __init__(self, encoder, n_classes):
        super().__init__()
        self.encoder = ENCODERS[encoder]()
        self.head = nn.Linear(self.encoder.out_dim, n_classes)

    def forward(self, x):
        return self.head(self.encoder(x))
