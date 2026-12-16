"""Pemeriksaan singkat: python src/cek.py"""
import numpy as np

from evaluation import metrik
from preprocessing import (HORIZON, KALENDER, SENSOR, TARGET, data_sekuens, fitur_tabular,
                           indeks_split, muat_data, target)

df = muat_data()
s = indeks_split(len(df))
assert s["train"][-1] + HORIZON < s["val"][0] + HORIZON < s["test"][0] + HORIZON
assert not set(s["train"]) & set(s["val"]) and not set(s["val"]) & set(s["test"])

# Mengubah semua sensor setelah t tidak boleh mengubah fitur pada t.
t = s["val"][:1]
rusak = df.copy()
rusak.loc[t[0] + 1:, SENSOR] = -999.0
assert np.allclose(fitur_tabular(df).iloc[t], fitur_tabular(rusak).iloc[t])
assert np.allclose(data_sekuens(df, t)[0], data_sekuens(rusak, t)[0])

r, k = data_sekuens(df, t)
assert r.shape == (1, 96, len(SENSOR + KALENDER)) and np.isclose(r[0, -1, 0], df[TARGET][t[0]])
assert target(df)[t[0]] == df[TARGET][t[0] + HORIZON]
assert not fitur_tabular(df).iloc[np.concatenate(list(s.values()))].isna().any().any()

m = metrik(np.array([0.0, 10.0]), np.array([1.0, 7.0]), 5)
assert np.isclose(m["MAE"], 2) and np.isclose(m["MAE_puncak"], 3) and np.isclose(m["RMSE"], 5 ** 0.5)
print("Semua pemeriksaan lolos")
