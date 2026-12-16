"""Memuat data, memperbaiki waktu, membentuk fitur, dan membagi data."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "raw" / "Steel_industry_data.csv"

HORIZON = 4  # 4 x 15 menit = 1 jam
WINDOW = 96  # 24 jam
TARGET = "Usage_kWh"
# CO2 dikeluarkan: hampir duplikat target (r = 0,988) dan hanya punya 8 nilai.
SENSOR = [
    TARGET,
    "Lagging_Current_Reactive.Power_kVarh",
    "Leading_Current_Reactive_Power_kVarh",
    "Lagging_Current_Power_Factor",
    "Leading_Current_Power_Factor",
]
KALENDER = ["jam_sin", "jam_cos", "hari_sin", "hari_cos", "akhir_pekan"]


def muat_data(path=CSV):
    """Baca CSV, perbaiki tanggal baris 00.00, dan tambahkan fitur kalender."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y %H:%M")
    # Baris 00.00 ada di akhir hari tetapi masih memakai tanggal hari itu.
    df.loc[df["NSM"] == 0, "date"] += pd.Timedelta(days=1)
    selisih = df["date"].diff().dropna()
    assert (selisih == pd.Timedelta(minutes=15)).all(), "Urutan waktu tidak rapat 15 menit"

    # Cap waktu menandai akhir interval, jadi jam dan hari diambil dari awal interval.
    awal = df["date"] - pd.Timedelta(minutes=15)
    df["jam"] = awal.dt.hour
    jam = awal.dt.hour + awal.dt.minute / 60
    df["jam_sin"], df["jam_cos"] = np.sin(2 * np.pi * jam / 24), np.cos(2 * np.pi * jam / 24)
    hari = awal.dt.dayofweek
    df["hari_sin"], df["hari_cos"] = np.sin(2 * np.pi * hari / 7), np.cos(2 * np.pi * hari / 7)
    df["akhir_pekan"] = (hari >= 5).astype(int)
    return df


def batas_split(n, train=0.70, val=0.15):
    """Posisi baris akhir train dan akhir validation."""
    return int(n * train), int(n * (train + val))


def indeks_split(n, window=WINDOW, horizon=HORIZON):
    """Indeks waktu prediksi t. Pembagian mengikuti posisi target t+horizon."""
    a, b = batas_split(n)
    t = np.arange(window - 1, n - horizon)
    target = t + horizon
    return {"train": t[target < a], "val": t[(target >= a) & (target < b)], "test": t[target >= b]}


def fitur_tabular(df, lag=True, horizon=HORIZON):
    """Satu baris per waktu t: kalender target, ditambah nilai yang sudah diketahui pada t."""
    X = df[KALENDER].shift(-horizon).add_suffix("_target")
    if lag:
        for kolom in SENSOR:
            X[f"{kolom}_t"] = df[kolom]
        for k in (1, 2, 3, 4, 8, 96 - horizon):  # 96-horizon = jam yang sama kemarin
            X[f"{TARGET}_lag{k}"] = df[TARGET].shift(k)
        X["rata_4"] = df[TARGET].rolling(4).mean()
        X["rata_96"] = df[TARGET].rolling(96).mean()
    return X


def target(df, horizon=HORIZON):
    return df[TARGET].shift(-horizon).to_numpy()


def data_sekuens(df, idx, window=WINDOW, horizon=HORIZON):
    """(riwayat [n, window, fitur], kalender target [n, 5]); hanya memakai baris <= t."""
    nilai = df[SENSOR + KALENDER].to_numpy(dtype=np.float32)
    posisi = idx[:, None] + np.arange(-window + 1, 1)
    return nilai[posisi], nilai[idx + horizon][:, -len(KALENDER):]
