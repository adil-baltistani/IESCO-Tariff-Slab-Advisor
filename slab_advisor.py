"""Module 2: IESCO Tariff Calculator, ML Models (KNN, Decision Tree, K-Means) & What-If Simulator.

Author: Muhammad Adil (Roll No: 2258074)
Course: CSAI-304 Artificial Intelligence (NUML Islamabad)
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# 1. IESCO Residential Tariff Calculator (S.R.O. 279(I)/2026 Rates)
# ---------------------------------------------------------------------------
def calculate_iesco_bill(
    units: float, is_protected: bool = True, sanctioned_kw: float = 2.0
) -> dict:
    """Estimates monthly IESCO domestic bill (PKR) from units consumed.

    Protected consumers (<= 200 units for 6 consecutive months) receive the
    previous-slab benefit. Crossing 200 units moves the home to Unprotected
    landing-slab billing (all units charged at the reached slab rate).
    Includes Energy Charge + Fixed Charge + 1.5% Electricity Duty + 18% GST + Rs 35 PTV.
    (Monthly FCA and QTA adjustments vary by NEPRA notification and are omitted.)
    """
    u = max(0.0, float(units))
    if is_protected and u <= 200.0:
        if u <= 100.0:
            energy = u * 10.54
            fixed = 200.0 * sanctioned_kw
            slab_label = "Protected (1-100)"
        else:
            energy = 100.0 * 10.54 + (u - 100.0) * 13.01
            fixed = 300.0 * sanctioned_kw
            slab_label = "Protected (101-200)"
    else:
        if u <= 100.0:
            rate, fixed_per_kw, slab_label = 22.44, 275.0, "Unprotected (1-100)"
        elif u <= 200.0:
            rate, fixed_per_kw, slab_label = 28.91, 300.0, "Unprotected (101-200)"
        elif u <= 300.0:
            rate, fixed_per_kw, slab_label = 33.10, 350.0, "Unprotected (201-300)"
        elif u <= 400.0:
            rate, fixed_per_kw, slab_label = 36.46, 400.0, "Unprotected (301-400)"
        elif u <= 500.0:
            rate, fixed_per_kw, slab_label = 38.95, 500.0, "Unprotected (401-500)"
        elif u <= 600.0:
            rate, fixed_per_kw, slab_label = 40.22, 675.0, "Unprotected (501-600)"
        elif u <= 700.0:
            rate, fixed_per_kw, slab_label = 41.85, 675.0, "Unprotected (601-700)"
        else:
            rate, fixed_per_kw, slab_label = 47.20, 675.0, "Unprotected (>700)"
        energy = u * rate
        fixed = fixed_per_kw * sanctioned_kw

    duty = 0.015 * energy
    gst = 0.18 * (energy + fixed + duty)
    ptv_fee = 35.0
    total = energy + fixed + duty + gst + ptv_fee
    return {
        "units": round(u, 1),
        "slab": slab_label,
        "energy_pkr": round(energy, 2),
        "fixed_pkr": round(fixed, 2),
        "total_pkr": round(total, 2),
    }


# ---------------------------------------------------------------------------
# 2. KNN Classifier, Decision Tree & K-Means (Pure NumPy Implementations)
# ---------------------------------------------------------------------------
def knn_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, k: int = 7) -> np.ndarray:
    """Euclidean K-Nearest Neighbors classifier."""
    dists = np.sqrt(np.sum((X_te[:, None, :] - X_tr[None, :, :]) ** 2, axis=2))
    nn_idx = np.argsort(dists, axis=1)[:, :k]
    return (np.mean(y_tr[nn_idx], axis=1) >= 0.5).astype(int)


def knn_predict_proba(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, k: int = 7) -> np.ndarray:
    """Returns fraction of k nearest neighbors belonging to class 1."""
    dists = np.sqrt(np.sum((X_te[:, None, :] - X_tr[None, :, :]) ** 2, axis=2))
    nn_idx = np.argsort(dists, axis=1)[:, :k]
    return np.mean(y_tr[nn_idx], axis=1)


def _gini(y_sub: np.ndarray) -> float:
    if len(y_sub) == 0:
        return 0.0
    p1 = float(np.mean(y_sub == 1))
    return 1.0 - p1 ** 2 - (1.0 - p1) ** 2


def fit_decision_tree(
    X_sub: np.ndarray, y_sub: np.ndarray, depth: int = 0, max_depth: int = 4, min_samples: int = 10
):
    """Fits a Gini-impurity binary Decision Tree classifier."""
    if depth >= max_depth or len(y_sub) < min_samples or len(np.unique(y_sub)) == 1:
        return int(np.mean(y_sub) >= 0.5)
    best_gain, best_feat, best_thr = -1.0, None, None
    parent_g = _gini(y_sub)
    for f in range(X_sub.shape[1]):
        thrs = np.unique(np.percentile(X_sub[:, f], [15, 30, 45, 50, 65, 80]))
        for thr in thrs:
            left = X_sub[:, f] <= thr
            if np.sum(left) < 5 or np.sum(~left) < 5:
                continue
            g = (np.sum(left) / len(y_sub)) * _gini(y_sub[left]) + (np.sum(~left) / len(y_sub)) * _gini(y_sub[~left])
            gain = parent_g - g
            if gain > best_gain:
                best_gain, best_feat, best_thr = gain, f, float(thr)
    if best_feat is None:
        return int(np.mean(y_sub) >= 0.5)
    left = X_sub[:, best_feat] <= best_thr
    return (
        best_feat,
        best_thr,
        fit_decision_tree(X_sub[left], y_sub[left], depth + 1, max_depth, min_samples),
        fit_decision_tree(X_sub[~left], y_sub[~left], depth + 1, max_depth, min_samples),
    )


def predict_decision_tree(node, X: np.ndarray) -> np.ndarray:
    """Predicts class labels using a fitted Decision Tree."""
    def _one(nd, row):
        if isinstance(nd, int):
            return nd
        f, thr, l_nd, r_nd = nd
        return _one(l_nd, row) if row[f] <= thr else _one(r_nd, row)
    return np.array([_one(node, row) for row in X], dtype=int)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Computes Accuracy, Precision, Recall, F1-score, and Confusion Matrix."""
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    acc = (tp + tn) / len(y_true)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "cm": [[tn, fp], [fn, tp]],
    }


def cross_validate_models(X: np.ndarray, y: np.ndarray, k_knn: int = 7, folds: int = 5, seed: int = 42) -> dict:
    """Runs 5-fold cross-validation for KNN and Decision Tree (with per-fold scaling)."""
    idx = np.random.default_rng(seed).permutation(len(X))
    fold_sizes = np.full(folds, len(X) // folds, dtype=int)
    fold_sizes[: len(X) % folds] += 1

    knn_accs, dt_accs = [], []
    cur = 0
    for fs in fold_sizes:
        val_idx = idx[cur : cur + fs]
        tr_idx = np.concatenate([idx[:cur], idx[cur + fs :]])
        cur += fs

        mu, sd = X[tr_idx].mean(axis=0), X[tr_idx].std(axis=0)
        sd[sd == 0] = 1.0
        X_tr_s = (X[tr_idx] - mu) / sd
        X_va_s = (X[val_idx] - mu) / sd

        knn_p = knn_predict(X_tr_s, y[tr_idx], X_va_s, k=k_knn)
        tree = fit_decision_tree(X_tr_s, y[tr_idx], max_depth=4)
        dt_p = predict_decision_tree(tree, X_va_s)

        knn_accs.append(float(np.mean(knn_p == y[val_idx])))
        dt_accs.append(float(np.mean(dt_p == y[val_idx])))

    return {
        "knn_cv_mean": round(float(np.mean(knn_accs)), 4),
        "knn_cv_std": round(float(np.std(knn_accs)), 4),
        "dt_cv_mean": round(float(np.mean(dt_accs)), 4),
        "dt_cv_std": round(float(np.std(dt_accs)), 4),
    }


def fit_kmeans(X_km: np.ndarray, k: int = 3, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fits K-Means clustering on standardized features."""
    mu, sd = X_km.mean(axis=0), X_km.std(axis=0)
    sd[sd == 0] = 1.0
    X_s = (X_km - mu) / sd
    rng = np.random.default_rng(seed)
    centers = X_s[rng.choice(len(X_s), k, replace=False)].copy()
    labels = np.zeros(len(X_s), dtype=int)
    for _ in range(40):
        dists = np.sum((X_s[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dists, axis=1)
        for c in range(k):
            if np.any(labels == c):
                centers[c] = X_s[labels == c].mean(axis=0)
    return labels, centers, mu, sd


# ---------------------------------------------------------------------------
# 3. Priority 2 Features: Forecast, Threshold Warning & What-If Simulator
# ---------------------------------------------------------------------------
def forecast_month_end(
    units_so_far: float,
    day_of_cycle: int,
    ac_hours_day: float,
    geyser_iron_hours_day: float,
    household_size: int,
    avg_temp_c: float,
) -> dict:
    """Estimates final month-end kWh from current pace + remaining billing days."""
    remaining_days = max(0, 30 - int(day_of_cycle))
    observed_daily = units_so_far / max(1, int(day_of_cycle))
    appliance_daily = (
        2.0 + 0.42 * household_size + 1.5 * ac_hours_day + 2.0 * geyser_iron_hours_day
        + 0.06 * max(avg_temp_c - 26.0, 0.0)
    )
    blended_daily = 0.6 * observed_daily + 0.4 * appliance_daily
    projected_total = round(units_so_far + blended_daily * remaining_days, 1)
    return {
        "day_of_cycle": int(day_of_cycle),
        "remaining_days": remaining_days,
        "observed_daily_kwh": round(observed_daily, 2),
        "projected_total_kwh": projected_total,
    }


def threshold_warning(units_so_far: float, projected_total: float, spike_prob: float) -> dict:
    """Computes remaining units before 200 & 300 slabs and assigns early-warning risk."""
    rem_200 = round(200.0 - units_so_far, 1)
    rem_300 = round(300.0 - units_so_far, 1)
    if projected_total > 200.0 or spike_prob >= 0.65:
        risk = "HIGH"
    elif projected_total > 175.0 or spike_prob >= 0.40:
        risk = "MEDIUM"
    else:
        risk = "LOW"
    return {
        "risk_level": risk,
        "units_to_200": rem_200,
        "units_to_300": rem_300,
        "projected_exceeds_200": projected_total > 200.0,
    }


def what_if_simulator(
    projected_total: float,
    remaining_days: int,
    reduce_ac_hours: float = 0.0,
    reduce_geyser_hours: float = 0.0,
    is_protected: bool = True,
) -> dict:
    """Mathematically simulates kWh and PKR savings from appliance reductions.

    Assumes 1.5 kW average draw for 1.5-ton inverter AC and 2.0 kW for geyser/iron.
    """
    kwh_saved = round((1.5 * reduce_ac_hours + 2.0 * reduce_geyser_hours) * remaining_days, 1)
    new_total = round(max(0.0, projected_total - kwh_saved), 1)
    old_bill = calculate_iesco_bill(projected_total, is_protected=is_protected)
    new_bill = calculate_iesco_bill(new_total, is_protected=is_protected)
    return {
        "kwh_saved": kwh_saved,
        "new_projected_kwh": new_total,
        "old_bill_pkr": old_bill["total_pkr"],
        "new_bill_pkr": new_bill["total_pkr"],
        "pkr_saved": round(old_bill["total_pkr"] - new_bill["total_pkr"], 2),
        "old_slab": old_bill["slab"],
        "new_slab": new_bill["slab"],
    }
