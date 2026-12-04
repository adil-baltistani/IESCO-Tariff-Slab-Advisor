"""Main Entry Point & Menu-Driven CLI: IESCO Tariff-Slab Spike Predictor & Advisor.

Author: Muhammad Adil (Roll No: 2258074)
Course: CSAI-304 Artificial Intelligence (NUML Islamabad)
"""

from __future__ import annotations

import argparse
import os
import numpy as np

from bill_data import load_and_clean_data, prepare_features
from slab_advisor import (
    calculate_iesco_bill,
    compute_metrics,
    cross_validate_models,
    fit_decision_tree,
    fit_kmeans,
    forecast_month_end,
    knn_predict,
    knn_predict_proba,
    predict_decision_tree,
    threshold_warning,
    what_if_simulator,
)

CLUSTER_NAMES = {
    0: "Moderate / Borderline Usage",
    1: "Winter Geyser / Iron-Driven Usage",
    2: "Heavy Summer AC-Driven Usage",
}


def run_evaluation(csv_path: str = "iesco_usage.csv") -> dict:
    """Runs data cleaning, leakage audit, 5-fold CV, test evaluation, and K-Means."""
    df, clean_stats = load_and_clean_data(csv_path)

    # Full causal mid-month features (no future target leakage)
    prep_full = prepare_features(df, include_meter_pace=True)
    # Behavioral-only ablation (no meter readings)
    prep_behav = prepare_features(df, include_meter_pace=False)

    ks = [1, 3, 5, 7, 9, 11, 13, 15]
    knn_results = {}
    for k in ks:
        preds = knn_predict(prep_full["X_tr"], prep_full["y_tr"], prep_full["X_te"], k=k)
        knn_results[k] = compute_metrics(prep_full["y_te"], preds)

    best_k = max(ks, key=lambda k: knn_results[k]["accuracy"])

    tree = fit_decision_tree(prep_full["X_tr"], prep_full["y_tr"], max_depth=4)
    dt_preds = predict_decision_tree(tree, prep_full["X_te"])
    dt_metrics = compute_metrics(prep_full["y_te"], dt_preds)

    behav_knn = compute_metrics(
        prep_behav["y_te"],
        knn_predict(prep_behav["X_tr"], prep_behav["y_tr"], prep_behav["X_te"], k=best_k),
    )
    behav_tree = fit_decision_tree(prep_behav["X_tr"], prep_behav["y_tr"], max_depth=4)
    behav_dt = compute_metrics(prep_behav["y_te"], predict_decision_tree(behav_tree, prep_behav["X_te"]))

    X_all_full = np.vstack([prep_full["X_tr_raw"], prep_full["X_te_raw"]])
    y_all_full = np.concatenate([prep_full["y_tr"], prep_full["y_te"]])
    cv_stats = cross_validate_models(X_all_full, y_all_full, k_knn=best_k, folds=5)

    km_cols = ["avg_daily_kwh_so_far", "ac_hours_day", "geyser_iron_hours_day"]
    labels, km_centers, km_mu, km_sd = fit_kmeans(df[km_cols].values, k=3)
    df["cluster"] = labels
    cluster_df = df.groupby("cluster")[
        ["avg_daily_kwh_so_far", "ac_hours_day", "geyser_iron_hours_day", "final_month_units", "slab_spike"]
    ].mean().round(2)

    return {
        "df": df,
        "clean_stats": clean_stats,
        "prep_full": prep_full,
        "knn_results": knn_results,
        "best_k": best_k,
        "dt_metrics": dt_metrics,
        "behav_knn": behav_knn,
        "behav_dt": behav_dt,
        "cv_stats": cv_stats,
        "tree": tree,
        "cluster_df": cluster_df,
        "km_centers": km_centers,
        "km_mu": km_mu,
        "km_sd": km_sd,
    }


def identify_cluster(ctx: dict, daily_pace: float, ac_hours: float, geyser_hours: float) -> int:
    """Assigns a household to its nearest K-Means cluster."""
    vec = np.array([[daily_pace, ac_hours, geyser_hours]], dtype=float)
    vec_s = (vec - ctx["km_mu"]) / ctx["km_sd"]
    dists = np.sum((vec_s[:, None, :] - ctx["km_centers"][None, :, :]) ** 2, axis=2)
    return int(np.argmin(dists, axis=1)[0])


def print_dataset_summary(ctx: dict) -> None:
    cs = ctx["clean_stats"]
    df = ctx["df"]
    print("\n--- DATASET & CLEANING SUMMARY ---")
    print(f"Dataset Type       : Synthetic (modeled on IESCO residential usage)")
    print(f"Original Records   : {cs['raw_rows']} rows")
    print(f"Duplicates Removed : {cs['duplicates_removed']}")
    print(f"Missing Imputed    : {cs['missing_before']} (median ac_hours_day, mode season)")
    print(f"Outliers Clipped   : {cs['outliers_clipped']} (1.5xIQR on avg_temp_c)")
    print(f"Clean Records      : {cs['clean_rows']} rows | Spike (>200 u) Rate: {cs['spike_pct']}%")
    print(f"Train / Test Split : {len(ctx['prep_full']['y_tr'])} train / {len(ctx['prep_full']['y_te'])} test (80/20)")


def print_evaluation_summary(ctx: dict) -> None:
    print("\n--- MODEL EVALUATION RESULTS ---")
    for k in [3, 7, 15]:
        m = ctx["knn_results"][k]
        print(f"KNN (k={k:<2})          : Acc={m['accuracy']:.4f} | Prec={m['precision']:.4f} | Rec={m['recall']:.4f} | F1={m['f1']:.4f}")
    dt = ctx["dt_metrics"]
    print(f"Decision Tree (d=4): Acc={dt['accuracy']:.4f} | Prec={dt['precision']:.4f} | Rec={dt['recall']:.4f} | F1={dt['f1']:.4f}")
    cv = ctx["cv_stats"]
    print(f"5-Fold CV          : KNN={cv['knn_cv_mean']:.4f}±{cv['knn_cv_std']:.4f} | DT={cv['dt_cv_mean']:.4f}±{cv['dt_cv_std']:.4f}")
    print(f"Behavioral-Only    : KNN Acc={ctx['behav_knn']['accuracy']:.4f} | DT Acc={ctx['behav_dt']['accuracy']:.4f}")
    print("\n--- K-MEANS HOUSEHOLD CLUSTERS (k=3) ---")
    print(ctx["cluster_df"].to_string())


def advise_household(
    ctx: dict,
    season: str,
    avg_temp_c: float,
    household_size: int,
    ac_hours_day: float,
    geyser_hours_day: float,
    day_of_cycle: int,
    units_so_far: float,
    reduce_ac_hrs: float = 1.0,
    reduce_geyser_hrs: float = 0.5,
) -> None:
    """Prints prediction, cluster ID, risk level, IESCO bill, and what-if simulation."""
    prep = ctx["prep_full"]
    best_k = ctx["best_k"]

    daily_pace = round(units_so_far / max(1, day_of_cycle), 2)
    is_summer = 1.0 if season == "Summer" else 0.0
    is_winter = 1.0 if season == "Winter" else 0.0

    vec = np.array([[
        float(day_of_cycle), float(units_so_far), float(daily_pace),
        float(avg_temp_c), float(household_size), float(ac_hours_day),
        float(geyser_hours_day), is_summer, is_winter,
    ]])
    vec_s = (vec - prep["mu"]) / prep["sd"]

    knn_prob = float(knn_predict_proba(prep["X_tr"], prep["y_tr"], vec_s, k=best_k)[0])
    dt_pred = int(predict_decision_tree(ctx["tree"], vec_s)[0])
    cluster_id = identify_cluster(ctx, daily_pace, ac_hours_day, geyser_hours_day)
    fc = forecast_month_end(units_so_far, day_of_cycle, ac_hours_day, geyser_hours_day, household_size, avg_temp_c)
    warn = threshold_warning(units_so_far, fc["projected_total_kwh"], knn_prob)
    bill_est = calculate_iesco_bill(fc["projected_total_kwh"], is_protected=True)
    sim = what_if_simulator(
        fc["projected_total_kwh"], fc["remaining_days"],
        reduce_ac_hours=reduce_ac_hrs, reduce_geyser_hours=reduce_geyser_hrs, is_protected=True,
    )

    print("\n" + "=" * 64)
    print("  IESCO EARLY-WARNING SLAB ADVISOR (Muhammad Adil - 2258074)")
    print("=" * 64)
    print(f"Billing Day        : Day {fc['day_of_cycle']} of 30 ({fc['remaining_days']} days remaining)")
    print(f"Meter So Far       : {units_so_far:.1f} kWh (Pace: {fc['observed_daily_kwh']:.2f} kWh/day)")
    print(f"Projected Month-End: {fc['projected_total_kwh']:.1f} kWh")
    print(f"Threshold Status   : {warn['units_to_200']:+.1f} kWh to 200-unit | {warn['units_to_300']:+.1f} kWh to 300-unit")
    print(f"KNN Risk Score     : {knn_prob*100:.1f}% (>200 units) | Decision Tree: {'SPIKE' if dt_pred else 'SAFE'}")
    print(f"Early-Warning Risk : {warn['risk_level']}")
    print(f"Household Cluster  : Cluster {cluster_id} ({CLUSTER_NAMES.get(cluster_id, 'Standard')})")
    print(f"Est. Monthly Bill  : PKR {bill_est['total_pkr']:,.2f} [{bill_est['slab']}]")
    print("-" * 64)
    print(f"WHAT-IF SIMULATOR (Cut AC {reduce_ac_hrs:.1f}h/day & Geyser/Iron {reduce_geyser_hrs:.1f}h/day):")
    print(f"  Units Saved      : {sim['kwh_saved']:.1f} kWh over {fc['remaining_days']} remaining days")
    print(f"  New Projected    : {sim['new_projected_kwh']:.1f} kWh [{sim['new_slab']}]")
    print(f"  Estimated Bill   : PKR {sim['new_bill_pkr']:,.2f} (Saves PKR {sim['pkr_saved']:,.2f})")
    print("=" * 64)


def _prompt_float(msg: str, min_val: float, max_val: float) -> float:
    while True:
        raw = input(msg).strip()
        try:
            val = float(raw)
            if min_val <= val <= max_val:
                return val
            print(f"  Invalid input: enter a value between {min_val} and {max_val}.")
        except ValueError:
            print("  Invalid input: please enter a valid number.")


def _prompt_int(msg: str, min_val: int, max_val: int) -> int:
    while True:
        raw = input(msg).strip()
        try:
            val = int(raw)
            if min_val <= val <= max_val:
                return val
            print(f"  Invalid input: enter an integer between {min_val} and {max_val}.")
        except ValueError:
            print("  Invalid input: please enter a valid integer.")


def _prompt_season() -> str:
    valid = {"summer": "Summer", "winter": "Winter", "spring_autumn": "Spring_Autumn"}
    while True:
        raw = input("Season (Summer / Winter / Spring_Autumn): ").strip().lower()
        if raw in valid:
            return valid[raw]
        print("  Invalid season: choose Summer, Winter, or Spring_Autumn.")


def main() -> None:
    parser = argparse.ArgumentParser(description="IESCO Tariff-Slab Spike Predictor CLI")
    parser.add_argument("--demo", action="store_true", help="Run non-interactive demo")
    args = parser.parse_args()

    csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "iesco_usage.csv")
    ctx = run_evaluation(csv_path)

    if args.demo:
        print_dataset_summary(ctx)
        print_evaluation_summary(ctx)
        advise_household(ctx, "Summer", 37.0, 5, 4.5, 1.0, 16, 142.0, 1.5, 0.5)
        return

    while True:
        print("\n--- IESCO TARIFF-SLAB ADVISOR MENU ---")
        print("1. View Dataset & Data Cleaning Summary")
        print("2. View ML Model Evaluation (KNN, Decision Tree, K-Means)")
        print("3. Predict Household Slab Spike & Run What-If Simulator")
        print("4. Exit")
        choice = input("Select an option (1-4): ").strip()

        if choice == "1":
            print_dataset_summary(ctx)
        elif choice == "2":
            print_evaluation_summary(ctx)
        elif choice == "3":
            season = _prompt_season()
            temp = _prompt_float("Avg Temperature (C, 0-50): ", 0.0, 50.0)
            size = _prompt_int("Household size (1-15): ", 1, 15)
            ac_h = _prompt_float("Daily AC hours (0-24): ", 0.0, 24.0)
            gey_h = _prompt_float("Daily Geyser/Iron hours (0-24): ", 0.0, 24.0)
            day = _prompt_int("Current billing day (1-29): ", 1, 29)
            units = _prompt_float("Units consumed so far (kWh, 0-2000): ", 0.0, 2000.0)
            red_ac = _prompt_float("What-if: Reduce AC hours/day by (0-12): ", 0.0, 12.0)
            red_gey = _prompt_float("What-if: Reduce Geyser/Iron hours/day by (0-12): ", 0.0, 12.0)
            advise_household(ctx, season, temp, size, ac_h, gey_h, day, units, red_ac, red_gey)
        elif choice == "4":
            print("Exiting IESCO Tariff-Slab Advisor. Goodbye!")
            break
        else:
            print("Invalid menu choice. Please enter 1, 2, 3, or 4.")


if __name__ == "__main__":
    main()
