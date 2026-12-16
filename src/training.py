"""Scaling dan training loop dengan early stopping."""
import copy
import random
import time

import numpy as np
import torch
from torch import nn

OPTIMIZER = {"adam": torch.optim.Adam, "sgd": torch.optim.SGD}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class Scaler:
    """z = (x - mean) / std pada sumbu fitur; fit hanya pada data train."""

    def fit(self, x):
        sumbu = tuple(range(x.ndim - 1))
        self.mean, self.std = x.mean(axis=sumbu), x.std(axis=sumbu)
        self.std = np.where(self.std == 0, 1, self.std)
        return self

    def transform(self, x):
        return ((x - self.mean) / self.std).astype(np.float32)

    def inverse(self, z):
        return z * self.std + self.mean


def prediksi(model, X, batch=2048):
    """X adalah tuple array; hasil masih pada skala target terstandar."""
    model.eval()
    with torch.no_grad():
        potongan = [
            model(*(torch.from_numpy(x[i:i + batch]) for x in X)).numpy()
            for i in range(0, len(X[0]), batch)
        ]
    return np.concatenate(potongan)


def latih(model, X_train, y_train, X_val, y_val, lr=1e-3, optimizer="adam",
          batch=256, epochs=40, patience=6, seed=42):
    """Latih dengan MSE, kembalikan (model bobot terbaik di validation, riwayat loss, detik)."""
    opt = OPTIMIZER[optimizer](model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    Xt, yt = [torch.from_numpy(x) for x in X_train], torch.from_numpy(y_train)
    acak = torch.Generator().manual_seed(seed)
    riwayat = {"train": [], "val": []}
    terbaik, bobot, sabar, mulai = np.inf, copy.deepcopy(model.state_dict()), 0, time.perf_counter()

    for _ in range(epochs):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(yt), generator=acak).split(batch):
            opt.zero_grad()                              # hapus gradien batch sebelumnya
            loss = loss_fn(model(*(x[idx] for x in Xt)), yt[idx])  # forward + loss
            loss.backward()                              # backpropagation
            opt.step()                                   # perbarui bobot
            total += loss.item() * len(idx)
        riwayat["train"].append(total / len(yt))
        val = float(np.mean((prediksi(model, X_val) - y_val) ** 2))
        riwayat["val"].append(val)
        if val < terbaik:
            terbaik, bobot, sabar = val, copy.deepcopy(model.state_dict()), 0
        else:
            sabar += 1
            if sabar >= patience:
                break
    model.load_state_dict(bobot)
    return model, riwayat, time.perf_counter() - mulai
