# The smoker markov chain might not provide more accuracy to the model, and uses up a lot of calculation
# Also since the smoker transition states only increases smokers/ex-smokers over time, I figure it could be replaced by a higher smoker non-disclosure
# Removed smoker transitions also means lower different mortality experiences as before
# Added performance indicators at the end of runs
# Used ProcessPoolExecutor to increase speed
# Achieved almost instantaneous VNB, and the whole simulation runs in under 1 minute.

import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

# ==================== Simulation Setup ====================
n = 10_000
gen_years = 5
sim_years = 30
profit_loading_test = 0.15
n_simulation = 150
max_workers = 4  # Keeps total RAM low on Windows while parallelizing seeds

# ==================== Assumptions ====================
initial_lapse_rate = 0.08  # Decreases linearly to final_lapse_rate by Year 9
final_lapse_rate = 0.005
interest_rate = 0.03       # Statutory pricing & reserving rate
target_capital_ratio = 2.0
rdr = 0.09                 # Shareholder risk discount rate

# Smoking prevalence (Malaysia GATS, 2023)
s_chance = 0.19
exs_chance = 0.01
nons_chance = 0.80

fund_mean_return = 0.04
fund_std_return = 0.04
acq_cost = 300.0   # One-time underwriting/commission cost at issue
maint_cost = 40.0  # Annual admin cost per active policy

# Mortality tables: shape (2, 48, 25) -> [gender_idx, age_idx (18..65), policy_year (1..25)]
year_cols = [str(y) for y in range(1, 26)]
mort_m = pd.read_csv("mortality_table_m.csv")[year_cols].to_numpy()
mort_f = pd.read_csv("mortality_table_f.csv")[year_cols].to_numpy()
mort = np.stack([mort_m, mort_f], axis=0)

# Stress scenarios: (mortality_shock, smoker_lie_chance, yr5_market_crash, lapse_shock)
SCENARIOS = {
    "base_scenario":    (1.0, 0.05, 0.00, 1.0),
    "mortality_shock":  (1.2, 0.05, 0.00, 1.0),  # +20% mortality across all lives
    "smoker_liar":      (1.0, 0.35, 0.00, 1.0),  # 70% of smokers misreport status
    "market_shock":     (1.0, 0.05, 0.20, 1.0),  # -20% investment return in Year 5
    "lapse_shock":      (1.0, 0.05, 0.00, 2.5),  # 2.5x lapse rates (20% Yr 2 lapse)
    "mortality_market": (1.2, 0.05, 0.20, 1.0),
    "smoker_lapse":     (1.0, 0.35, 0.00, 2.5),
    "disaster":         (1.2, 0.35, 0.20, 2.5),
}


# ==================== Pricing & Reserves ====================
def calc_q_multiplier(df, smoker_col="reported_smoker_status"):
    mult = np.ones(len(df))
    mult *= np.where(df["cancer_history"] == "History of Cancer", 1.2, 1.0)
    mult *= np.where(df["occupation_at_issue"] == "Class 2", 1.3, 1.0)

    bmi = df["bmi"]
    mult *= np.select(
        [bmi < 18.5, bmi > 35, bmi > 30, bmi > 25],
        [1.4,        1.7,      1.1,      1.05],
        default=1.0,
    )

    smoker_map = {"Non-Smoker": 1.0, "Ex-Smoker": 1.2, "Smoker": 2.0}
    mult *= df[smoker_col].map(smoker_map).to_numpy()
    return mult


def calc_pricing_and_reserves(df, mort, interest_rate, profit_loading):
    """
    Computes net_premium, gross_premium, and the full end-of-year prospective
    reserve schedule (n, max_term) for every policy in one vectorized pass.
    """
    n_pol = len(df)
    gender_idx = (df["gender"] == "Female").astype(int).to_numpy()
    age_idx = df["age_at_issue"].to_numpy() - 18
    term = df["policy_term"].to_numpy()
    sum_assured = df["sum_assured"].to_numpy()
    q_mult = df["q_multiplier"].to_numpy()

    max_term = int(term.max())
    years = np.arange(1, max_term + 1)[None, :]
    in_term = years <= term[:, None]

    q_all = np.minimum(
        mort[gender_idx[:, None], age_idx[:, None], np.arange(max_term)[None, :]] * q_mult[:, None],
        1.0,
    )
    q_all = np.where(in_term, q_all, 0.0)

    lapse_all = np.maximum((9.0 - years) / 8.0 * initial_lapse_rate, final_lapse_rate)
    lapse_all = np.where(in_term, lapse_all, 0.0)

    # Survival probability to start of policy year k (tpx[:, 0] = 1.0)
    step_surv = (1.0 - q_all) * (1.0 - lapse_all)
    tpx = np.ones((n_pol, max_term))
    if max_term > 1:
        tpx[:, 1:] = np.cumprod(step_surv[:, :-1], axis=1)

    v_start = 1.0 / ((1.0 + interest_rate) ** np.arange(max_term))[None, :]
    v_end = 1.0 / ((1.0 + interest_rate) ** np.arange(1, max_term + 1))[None, :]

    pv_annuity_vec = np.where(in_term, tpx * v_start, 0.0)
    pv_death_vec = np.where(in_term, tpx * q_all * v_end, 0.0)

    pv_annuity_0 = pv_annuity_vec.sum(axis=1)
    pv_death_0 = pv_death_vec.sum(axis=1)

    net_premium = (pv_death_0 * sum_assured) / pv_annuity_0
    gross_premium = (net_premium + maint_cost + (acq_cost / pv_annuity_0)) * (1.0 + profit_loading)

    # End-of-year prospective reserves for policy years k = 1 .. term - 1
    reserves_sched = np.zeros((n_pol, max_term))
    if max_term > 1:
        rem_pv_ann = np.cumsum(pv_annuity_vec[:, ::-1], axis=1)[:, ::-1][:, 1:]
        rem_pv_dth = np.cumsum(pv_death_vec[:, ::-1], axis=1)[:, ::-1][:, 1:]
        grow_k = ((1.0 + interest_rate) ** np.arange(1, max_term))[None, :]
        surv_end_k = np.maximum(tpx[:, :-1] * (1.0 - q_all[:, :-1]), 1e-30)

        fut_ann = (rem_pv_ann * grow_k) / surv_end_k
        fut_dth = (rem_pv_dth * grow_k) / surv_end_k
        res_k = np.maximum((fut_dth * sum_assured[:, None]) - (net_premium[:, None] * fut_ann), 0.0)

        valid_res = np.arange(1, max_term)[None, :] < term[:, None]
        reserves_sched[:, :-1] = np.where(valid_res, res_k, 0.0)

    return net_premium, gross_premium, reserves_sched


# ==================== Policy Generation ====================
def generate_policies(n_pol, start_id, rng, smoker_lie_chance):
    ids = np.arange(start_id, start_id + n_pol)
    gender = rng.choice(["Male", "Female"], size=n_pol)
    age_at_issue = rng.integers(18, 66, size=n_pol)
    policy_term = rng.choice([10, 25], size=n_pol)

    sum_assured = np.clip(
        np.round(rng.lognormal(np.log(200_000), 0.6, size=n_pol), -4),
        50_000.0,
        1_000_000.0,
    )

    is_male = gender == "Male"
    height_cm = np.where(
        is_male,
        np.clip(rng.normal(170, 7, size=n_pol), 150, 200),
        np.clip(rng.normal(158, 6.5, size=n_pol), 140, 180),
    )
    bmi_mu = 25.5
    bmi_sigma = np.where(is_male, 4.0, 4.5)
    sigma_log = np.sqrt(np.log(1.0 + (bmi_sigma / bmi_mu) ** 2))
    mu_log = np.log(bmi_mu) - sigma_log ** 2 / 2.0
    bmi = np.clip(rng.lognormal(mu_log, sigma_log), 15, 50)
    weight_kg = bmi * (height_cm / 100.0) ** 2

    actual_smoker = rng.choice(
        ["Smoker", "Ex-Smoker", "Non-Smoker"], size=n_pol, p=[s_chance, exs_chance, nons_chance]
    )
    liars = rng.random(n_pol)
    reported_smoker = np.select(
        [
            (liars < smoker_lie_chance) & (actual_smoker == "Smoker"),
            (liars > (1.0 - smoker_lie_chance)) & (actual_smoker == "Smoker"),
        ],
        ["Non-Smoker", "Ex-Smoker"],
        default=actual_smoker,
    )

    occupation = rng.choice(["Class 1", "Class 2"], size=n_pol, p=[0.80, 0.20])
    cancer_hist = rng.choice(
        ["History of Cancer", "No History of Cancer"], size=n_pol, p=[0.01, 0.99]
    )

    return pd.DataFrame({
        "policy_number": ids,
        "insured_id": ids,
        "gender": gender,
        "age_at_issue": age_at_issue,
        "policy_term": policy_term,
        "sum_assured": sum_assured,
        "height_cm": height_cm,
        "weight_kg": weight_kg,
        "bmi": bmi,
        "reported_smoker_status": reported_smoker,
        "actual_smoker_status": actual_smoker,
        "occupation_at_issue": occupation,
        "cancer_history": cancer_hist,
    })


# ==================== Deterministic Launch VNB ====================
def calc_launch_vnb():
    mp_size = 50_000
    weight_scale = n / mp_size
    det_rng = np.random.default_rng(42)

    mp = generate_policies(mp_size, 1, det_rng, smoker_lie_chance=0.05)
    mp["q_multiplier"] = calc_q_multiplier(mp, "reported_smoker_status")
    _, gross_prem, res_sched = calc_pricing_and_reserves(mp, mort, interest_rate, profit_loading_test)

    gender_idx = (mp["gender"] == "Female").astype(int).to_numpy()
    age_idx = mp["age_at_issue"].to_numpy() - 18
    term = mp["policy_term"].to_numpy()
    sum_assured = mp["sum_assured"].to_numpy()
    q_mult_actual = calc_q_multiplier(mp, "actual_smoker_status")

    max_term = int(term.max())
    years = np.arange(1, max_term + 1)[None, :]
    in_term = years <= term[:, None]

    q_actual = np.minimum(
        mort[gender_idx[:, None], age_idx[:, None], np.arange(max_term)[None, :]] * q_mult_actual[:, None],
        1.0,
    )
    q_actual = np.where(in_term, q_actual, 0.0)

    # Start-of-year lapses apply for policy years k >= 2
    lapse_prob = np.zeros((mp_size, max_term))
    if max_term > 1:
        raw_l = np.maximum(((9.0 - np.arange(1, max_term)[None, :]) * initial_lapse_rate) / 8.0, final_lapse_rate)
        lapse_prob[:, 1:] = np.where(in_term[:, 1:], raw_l, 0.0)

    # Expected active weight entering each policy year k = 1..max_term (after start-of-year lapse)
    w_start = np.zeros((mp_size, max_term))
    w_start[:, 0] = np.where(in_term[:, 0], weight_scale, 0.0)
    for k in range(1, max_term):
        w_start[:, k] = np.where(in_term[:, k], w_start[:, k - 1] * (1.0 - q_actual[:, k - 1]) * (1.0 - lapse_prob[:, k]), 0.0)

    # Expected end-of-year survivors (after death check, before maturity)
    w_end = w_start * (1.0 - q_actual)

    # Aggregate expected cohort cashflows across gen_years into 1D calendar arrays
    cal_acq = np.zeros(sim_years)
    cal_net_prem = np.zeros(sim_years)
    cal_claims = np.zeros(sim_years)
    cal_reserves = np.zeros(sim_years)

    cohort_acq = weight_scale * mp_size * acq_cost
    cohort_net_prem = (w_start * (gross_prem - maint_cost)[:, None]).sum(axis=0)
    cohort_claims = (w_start * q_actual * sum_assured[:, None]).sum(axis=0)
    cohort_reserves = (w_end * res_sched).sum(axis=0)

    for y0 in range(gen_years):
        cal_acq[y0] += cohort_acq
        end_idx = min(y0 + max_term, sim_years)
        span = end_idx - y0
        cal_net_prem[y0:end_idx] += cohort_net_prem[:span]
        cal_claims[y0:end_idx] += cohort_claims[:span]
        cal_reserves[y0:end_idx] += cohort_reserves[:span]

    fund = 0.0
    launch_vnb = 0.0
    for yr in range(sim_years):
        fund -= cal_acq[yr]
        fund += cal_net_prem[yr]
        fund *= (1.0 + fund_mean_return)
        fund -= cal_claims[yr]

        res = cal_reserves[yr]
        target_fund = target_capital_ratio * res
        if fund > target_fund:
            net_cf = fund - target_fund
            fund = target_fund
        elif fund < res:
            net_cf = -(res - fund)
            fund = res
        else:
            net_cf = 0.0

        launch_vnb += net_cf / ((1.0 + rdr) ** (yr + 1))

    return launch_vnb


# ==================== Fast Direct-Aggregation Simulation ====================
def _eval_scenario(
    issue_idx, cohort_slices, term, sum_assured, gross_prem, res_sched,
    base_q, q_mult_actual, u_lapse, u_death, annual_returns,
    mortality_shock, market_crash, lapse_shock
):
    n_total = len(term)
    max_term = res_sched.shape[1]

    k_grid = np.arange(1, max_term + 1)[None, :]
    in_term = k_grid <= term[:, None]

    # Start-of-year lapses for policy years k >= 2
    lapse_prob = np.zeros((n_total, max_term), dtype=np.float32)
    if max_term > 1:
        raw_lapse = np.maximum(((9.0 - np.arange(1, max_term)[None, :]) * initial_lapse_rate) / 8.0, final_lapse_rate) * lapse_shock
        lapse_prob[:, 1:] = np.where(in_term[:, 1:], np.clip(raw_lapse, 0.0, 1.0), 0.0)

    death_prob = np.where(
        in_term,
        np.minimum(base_q * (q_mult_actual * mortality_shock)[:, None], 1.0),
        0.0,
    )

    # Vectorized lifetime resolution
    lapsed_mat = u_lapse < lapse_prob
    died_mat = (~lapsed_mat) & (u_death < death_prob)
    exited_mat = lapsed_mat | died_mat

    has_early_exit = exited_mat.any(axis=1)
    first_exit_idx = np.argmax(exited_mat, axis=1)

    is_claimed = has_early_exit & died_mat[np.arange(n_total), first_exit_idx]
    is_lapsed = has_early_exit & (~is_claimed)

    prem_years = np.where(is_lapsed, first_exit_idx, np.where(is_claimed, first_exit_idx + 1, term))
    res_years = np.where(has_early_exit, first_exit_idx, term - 1)

    # 1. Acquisition costs
    cal_acq = np.bincount(issue_idx, minlength=sim_years)[:sim_years].astype(float) * acq_cost

    # 2. Gross premiums & maintenance costs via O(N) difference array
    diff_prem = np.zeros(sim_years + 1)
    diff_maint = np.zeros(sim_years + 1)
    valid_prem = prem_years > 0
    start_c = np.minimum(issue_idx[valid_prem], sim_years)
    end_c = np.minimum(issue_idx[valid_prem] + prem_years[valid_prem], sim_years)

    np.add.at(diff_prem, start_c, gross_prem[valid_prem])
    np.add.at(diff_prem, end_c, -gross_prem[valid_prem])
    np.add.at(diff_maint, start_c, maint_cost)
    np.add.at(diff_maint, end_c, -maint_cost)

    cal_gross_prem = np.cumsum(diff_prem[:-1])
    cal_maint = np.cumsum(diff_maint[:-1])

    # 3. Death claims
    claim_cal_idx = issue_idx[is_claimed] + first_exit_idx[is_claimed]
    in_sim_claim = claim_cal_idx < sim_years
    cal_claims = np.bincount(
        claim_cal_idx[in_sim_claim],
        weights=sum_assured[is_claimed][in_sim_claim],
        minlength=sim_years,
    )[:sim_years]

    # 4. Year-end statutory reserves summed by issue cohort
    cal_reserves = np.zeros(sim_years)
    s_grid = np.arange(max_term)[None, :]
    masked_res = np.where(s_grid < res_years[:, None], res_sched, 0.0)
    for y0, (sl_start, sl_end) in enumerate(cohort_slices):
        if sl_end > sl_start:
            cohort_sum = masked_res[sl_start:sl_end].sum(axis=0)
            end_idx = min(y0 + max_term, sim_years)
            cal_reserves[y0:end_idx] += cohort_sum[: end_idx - y0]

    # 5. 30-step scalar fund & capital management loop
    fund = 0.0
    min_surplus = 0.0
    realised_npv = 0.0
    insolvent_years = 0

    for yr in range(sim_years):
        fund -= cal_acq[yr]
        fund += cal_gross_prem[yr] - cal_maint[yr]

        r_yr = annual_returns[yr] - (market_crash if yr == 4 else 0.0)  # yr == 4 is Calendar Year 5
        fund *= (1.0 + r_yr)
        fund -= cal_claims[yr]

        res = cal_reserves[yr]
        target_fund = target_capital_ratio * res
        if fund > target_fund:
            dividend = fund - target_fund
            injection = 0.0
            fund = target_fund
        elif fund < res:
            pre_surplus = fund - res
            min_surplus = min(pre_surplus, min_surplus)
            insolvent_years += 1
            injection = res - fund
            dividend = 0.0
            fund = res
        else:
            dividend = 0.0
            injection = 0.0

        realised_npv += (dividend - injection) / ((1.0 + rdr) ** (yr + 1))

    v_start = 1.0 / ((1.0 + interest_rate) ** np.arange(sim_years))
    v_end = 1.0 / ((1.0 + interest_rate) ** np.arange(1, sim_years + 1))
    total_pv_prem = np.dot(cal_gross_prem, v_start)
    total_pv_exp = np.dot(cal_acq + cal_maint, v_start)
    total_pv_claims = np.dot(cal_claims, v_end)

    pv_ratio = total_pv_prem / (total_pv_claims + total_pv_exp)
    return pv_ratio, min_surplus, insolvent_years, realised_npv


def simulate_one_seed(seed):
    seed_rng = np.random.default_rng(seed)

    # 1. Generate all gen_years cohorts once for this seed
    cohorts = []
    issue_years = []
    cohort_slices = []
    start_id = 1
    offset = 0
    for yr in range(gen_years):
        c_n = seed_rng.poisson(n)
        c_df = generate_policies(c_n, start_id, seed_rng, smoker_lie_chance=0.05)
        cohorts.append(c_df)
        issue_years.append(np.full(c_n, yr, dtype=np.int16))
        cohort_slices.append((offset, offset + c_n))
        start_id += c_n
        offset += c_n

    base_df = pd.concat(cohorts, ignore_index=True)
    issue_idx = np.concatenate(issue_years)
    n_total = len(base_df)

    term = base_df["policy_term"].to_numpy()
    sum_assured = base_df["sum_assured"].to_numpy()
    gender_idx = (base_df["gender"] == "Female").astype(int).to_numpy()
    age_idx = base_df["age_at_issue"].to_numpy() - 18
    max_term = int(term.max())

    base_q = mort[gender_idx[:, None], age_idx[:, None], np.arange(max_term)[None, :]]
    q_mult_actual = calc_q_multiplier(base_df, "actual_smoker_status")

    # 2. Precompute pricing & reserve schedules for each unique smoker_lie_chance
    liar_draws = seed_rng.random(n_total)
    actual_smk = base_df["actual_smoker_status"].to_numpy()
    pricing_cache = {}

    for smok_s in {cfg[1] for cfg in SCENARIOS.values()}:
        rep_smk = np.select(
            [
                (liar_draws < smok_s) & (actual_smk == "Smoker"),
                (liar_draws > (1.0 - smok_s)) & (actual_smk == "Smoker"),
            ],
            ["Non-Smoker", "Ex-Smoker"],
            default=actual_smk,
        )
        temp_df = base_df.copy()
        temp_df["reported_smoker_status"] = rep_smk
        temp_df["q_multiplier"] = calc_q_multiplier(temp_df, "reported_smoker_status")
        _, gross_p, res_sched = calc_pricing_and_reserves(temp_df, mort, interest_rate, profit_loading_test)
        pricing_cache[smok_s] = (gross_p, res_sched)

    # 3. Pre-draw Common Random Numbers (CRN) in float32
    annual_returns = seed_rng.normal(fund_mean_return, fund_std_return, size=sim_years)
    u_lapse = seed_rng.random((n_total, max_term), dtype=np.float32)
    u_death = seed_rng.random((n_total, max_term), dtype=np.float32)

    # 4. Evaluate all scenarios on the exact same seed population
    seed_results = {}
    for name, (mort_s, smok_s, mark_s, laps_s) in SCENARIOS.items():
        gross_p, res_sched = pricing_cache[smok_s]
        seed_results[name] = _eval_scenario(
            issue_idx, cohort_slices, term, sum_assured, gross_p, res_sched,
            base_q, q_mult_actual, u_lapse, u_death, annual_returns,
            mort_s, mark_s, laps_s,
        )

    return seed_results


# ==================== Stress Test Runner ====================
def run_stress_test():
    start_time = time.time()
    launch_vnb = calc_launch_vnb()
    print(f"Deterministic Launch VNB: RM {launch_vnb:,.2f}\n")

    all_records = {name: [] for name in SCENARIOS}
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        for seed_res in executor.map(simulate_one_seed, range(n_simulation)):
            for name, metrics in seed_res.items():
                all_records[name].append(metrics)

    summary_rows = []
    for name, rows in all_records.items():
        res_df = pd.DataFrame(rows, columns=["pv_ratio", "min_surplus", "insolvent_years", "realised_npv"])
        mean_ratio = res_df["pv_ratio"].mean()
        mean_min_surplus = res_df["min_surplus"].mean()
        mean_insolvent = res_df["insolvent_years"].mean()
        mean_npv = res_df["realised_npv"].mean()
        p05_npv = np.percentile(res_df["realised_npv"], 5)
        profitable_count = int((res_df["realised_npv"] > 0).sum())
        profitable_pct = profitable_count / n_simulation * 100.0
        npv_surplus_count = int((res_df["realised_npv"] > launch_vnb).sum())

        summary_rows.append({
            "Scenario": name,
            "PV_Ratio": round(mean_ratio, 3),
            "Mean_NPV": round(mean_npv, 2),
            "P05_NPV": round(p05_npv, 2),
            "Mean_Min_Surplus": round(mean_min_surplus, 2),
            "Insolvent_Yrs": round(mean_insolvent, 2),
            "Profitable_%": round(profitable_pct, 1),
            "Beat_VNB_Runs": npv_surplus_count,
        })

        print(
            f"===== [{name}] ({n_simulation} sims, n={n:,}/yr) =====\n"
            f"PV(Prem) / (PV(Claims) + PV(Exp)) = {mean_ratio:.3f} (Expected: {1 + profit_loading_test:.2f})\n"
            f"Minimum Surplus:  RM {mean_min_surplus:13,.2f}  | Mean Insolvent Years:  {mean_insolvent:4.2f}\n"
            f"Mean NPV:         RM {mean_npv:13,.2f}  | Runs NPV > Launch VNB: {npv_surplus_count:3d}\n"
            f"Profitable Simulations: {profitable_count:3d} ({profitable_pct:4.1f}%)\n"
        )

    summary_df = pd.DataFrame(summary_rows)
    print("\n=== Executive Stress-Test Comparison ===")
    print(summary_df.to_string(index=False))

    mins, secs = divmod(int(time.time() - start_time), 60)
    print(f"\nTotal Time Elapsed (all {len(SCENARIOS)} scenarios): {mins}m {secs}s")


if __name__ == "__main__":
    run_stress_test()
