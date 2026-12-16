"""Metrik regresi dan alarm beban puncak."""
import numpy as np


def metrik(y, p, ambang_puncak):
    """MAE, RMSE (kWh), R2, dan MAE khusus saat konsumsi aktual >= ambang puncak."""
    e = np.asarray(p) - np.asarray(y)
    puncak = y >= ambang_puncak
    return {
        "MAE": np.abs(e).mean(),
        "RMSE": np.sqrt((e ** 2).mean()),
        "R2": 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(),
        "MAE_puncak": np.abs(e[puncak]).mean(),
    }


def alarm_puncak(y, p, ambang_aktual, ambang_prediksi):
    """Confusion matrix alarm: puncak bila aktual >= ambang_aktual, alarm bila prediksi >= ambang_prediksi."""
    a, b = y >= ambang_aktual, p >= ambang_prediksi
    tp, fp, fn, tn = (a & b).sum(), (~a & b).sum(), (a & ~b).sum(), (~a & ~b).sum()
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1)}
