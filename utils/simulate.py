import itertools
import pandas as pd
import numpy as np

TONS_PER_KG = 0.001

def _add_co2(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["co2_kg"] = out["energy_kwh"] * out["carbon_intensity_kg_per_kwh"]
    out["co2_tons"] = out["co2_kg"] * TONS_PER_KG
    return out

def baseline_metrics(df: pd.DataFrame):
    df2 = _add_co2(df)
    return {
        "cost_usd": float(df2["cost_usd"].sum()),
        "co2_kg": float(df2["co2_kg"].sum()),
        "co2_tons": float(df2["co2_tons"].sum())
    }

def simulate_shift(df, workload_filter, src_region, tgt_region, pct_shift):
    """
    Shift pct_shift (0..1) of rows matching (workload_filter, src_region) to tgt_region.
    Cost/energy scale linearly with share moved. Target inherits target region's CI/latency/provider.
    """
    df = df.copy()
    mask = (df["workload"] == workload_filter) & (df["region"] == src_region)
    if not mask.any():
        return None

    src_rows = df[mask].copy()
    if src_rows.empty:
        return None

    possible_tgt = df[(df["region"] == tgt_region)].copy()
    if possible_tgt.empty:
        return None
    tgt_proto = possible_tgt.iloc[0]  # proxy for region/provider/CI/latency

    moved_rows, stayed_rows = [], []
    for _, r in src_rows.iterrows():
        stay_frac = 1 - pct_shift
        move_frac = pct_shift

        stayed = r.copy()
        stayed["cost_usd"] *= stay_frac
        stayed["energy_kwh"] *= stay_frac
        stayed_rows.append(stayed)

        moved = r.copy()
        moved["region"] = tgt_region
        moved["provider"] = tgt_proto["provider"]
        moved["cost_usd"] *= move_frac  # naive: same cost per unit
        moved["energy_kwh"] *= move_frac
        moved["carbon_intensity_kg_per_kwh"] = tgt_proto["carbon_intensity_kg_per_kwh"]
        moved["latency_ms"] = tgt_proto["latency_ms"]
        moved_rows.append(moved)

    new_df = pd.concat([df[~mask], pd.DataFrame(stayed_rows), pd.DataFrame(moved_rows)], ignore_index=True)
    return _add_co2(new_df)

def evaluate(df_after, base, w_co2=0.7, w_cost=0.3):
    cost = float(df_after["cost_usd"].sum())
    co2_kg = float(df_after["co2_kg"].sum())
    co2_tons = float(df_after["co2_tons"].sum())

    cost_delta_pct = (cost - base["cost_usd"]) / base["cost_usd"] * 100.0
    co2_delta_pct  = (co2_kg - base["co2_kg"]) / base["co2_kg"] * 100.0  # negative = reduction

    # Simple score: reward CO2 reduction, penalize cost increase (only positive cost deltas)
    score = (w_co2 * (-co2_delta_pct)) + (w_cost * (-max(cost_delta_pct, 0.0)))
    return {
        "cost_usd": cost,
        "co2_kg": co2_kg,
        "co2_tons": co2_tons,
        "cost_delta_pct": cost_delta_pct,
        "co2_delta_pct": co2_delta_pct,
        "co2_reduction_pct": -co2_delta_pct,  # positive means reduction
        "score": score
    }

def generate_scenarios(df):
    df = df.copy()
    df = _add_co2(df)
    base = baseline_metrics(df)
    workloads = df["workload"].unique().tolist()
    regions = df["region"].unique().tolist()

    scenarios = []
    for w, src, tgt in itertools.product(workloads, regions, regions):
        if src == tgt:
            continue
        for pct in [0.2, 0.3, 0.4, 0.5]:
            after = simulate_shift(df, w, src, tgt, pct)
            if after is None:
                continue
            ev = evaluate(after, base)
            scenarios.append({
                "workload": w,
                "src": src,
                "tgt": tgt,
                "pct_shift": int(pct * 100),
                **ev
            })
    sc = pd.DataFrame(scenarios)
    if sc.empty:
        return sc, base
    sc_sorted = sc.sort_values("score", ascending=False).reset_index(drop=True)
    sc_pareto = _mark_pareto(sc_sorted)
    return sc_pareto, base

def _mark_pareto(df: pd.DataFrame) -> pd.DataFrame:
    """
    Mark non-dominated points on (cost_delta_pct, co2_reduction_pct) space.
    Goal: minimize cost_delta_pct, maximize co2_reduction_pct.
    """
    if df.empty:
        return df
    arr = df[["cost_delta_pct", "co2_reduction_pct"]].to_numpy()
    is_front = np.ones(len(arr), dtype=bool)
    for i, a in enumerate(arr):
        if not is_front[i]:
            continue
        # dominated if someone has cost <= and reduction >=, with at least one strict
        dominated = (arr[:,0] <= a[0]) & (arr[:,1] >= a[1]) & ((arr[:,0] < a[0]) | (arr[:,1] > a[1]))
        dominated[i] = False
        is_front[dominated] = False
    out = df.copy()
    out["pareto_front"] = is_front
    return out