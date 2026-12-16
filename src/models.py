"""Arsitektur neural network (PyTorch)."""
import torch
from torch import nn

AKTIVASI = {"relu": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid}


class MLP(nn.Module):
    """Dense feed-forward untuk fitur tabular."""

    def __init__(self, n_fitur, hidden=(64, 32), dropout=0.0, aktivasi="relu"):
        super().__init__()
        lapisan, masuk = [], n_fitur
        for keluar in hidden:
            lapisan += [nn.Linear(masuk, keluar), AKTIVASI[aktivasi](), nn.Dropout(dropout)]
            masuk = keluar
        self.net = nn.Sequential(*lapisan, nn.Linear(masuk, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class LSTMNet(nn.Module):
    """LSTM membaca riwayat; state terakhir digabung dengan kalender waktu target."""

    def __init__(self, n_fitur, n_kalender, hidden=32):
        super().__init__()
        self.lstm = nn.LSTM(n_fitur, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + n_kalender, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, riwayat, kalender):
        _, (h, _) = self.lstm(riwayat)
        return self.head(torch.cat([h[-1], kalender], dim=1)).squeeze(-1)


class CNN1D(nn.Module):
    """Konvolusi 1D sepanjang waktu; padding menjaga panjang, pooling memperkecilnya."""

    def __init__(self, n_fitur, n_kalender, window=96, filters=32, kernel=5):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_fitur, filters, kernel, padding=kernel // 2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(filters, filters, kernel, padding=kernel // 2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(filters * (window // 4) + n_kalender, 32), nn.ReLU(), nn.Linear(32, 1)
        )

    def forward(self, riwayat, kalender):
        z = self.conv(riwayat.transpose(1, 2))  # Conv1d meminta [batch, fitur, waktu]
        return self.head(torch.cat([z, kalender], dim=1)).squeeze(-1)


def jumlah_parameter(model):
    return sum(p.numel() for p in model.parameters())
