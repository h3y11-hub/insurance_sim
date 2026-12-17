# The smoker markov chain might not provide more accuracy to the model, and uses up a lot of calculation
# Also since the smoker transition states only increases smokers/ex-smokers over time, I figure it could be replaced by a higher smoker non-disclosure

import numpy as np
import pandas as pd
import time

# Initialise Tests =======================
n=10000
gen_years=5
sim_years=30
profit_loading_test=0.15
n_simulation = 150

# ==================== Assumptions ====================
# Feel free to change anything, nothing is set in stone before your death
initial_lapse_rate = 0.08 # decreases over time
final_lapse_rate = 0.005
interest_rate = 0.03
expected_lapse_rate = 0.01
target_capital_ratio = 2.0
rdr = 0.09

# Smoking
# Prevalence: 19% current, 1% ex (Malaysia GATS, 2023)
# Late initiation (after 18) is rare; ~0.05% per year is a rough estimate.
# stop_smoking_chance and relapse_chance are tuned so the ex/current
# ratio stays roughly stable over time.
s_chance = 0.19
exs_chance = 0.01
nons_chance = 0.8
start_smoking_chance = 0.0005
stop_smoking_chance = 0.024
relapse_chance = 0.45

weight_change_chance = 0.03


fund_mean_return = 0.04
fund_std_return = 0.04
acq_cost = 300.0  # One-time underwriting/commission cost at issue
maint_cost = 40.0  # Annual admin cost per active policy (fixed)

# One-time setup: mort[gender_code, age_at_issue, policy_year]
# (assuming your CSV rows are indexed by age 0..65 and columns are "1".."25")
year_cols = [str(y) for y in range(1, 26)]
mort_m = pd.read_csv("mortality_table_m.csv")[year_cols].to_numpy()
mort_f = pd.read_csv("mortality_table_f.csv")[year_cols].to_numpy()
mort = np.stack([mort_m, mort_f], axis=0)


# Calculations ============================
def calc_q_multiplier(df, smoker_col = "reported_smoker_status"):
    mult = np.ones(len(df))

    # Binary conditions -> np.where
    mult *= np.where(df["cancer_history"] == "History of Cancer", 1.2, 1.0)
    mult *= np.where(df["occupation_at_issue"] == "Class 2", 1.3, 1.0)

    # Multi-branch conditions -> np.select (evaluated top-to-bottom like if/elif)
    bmi = df["bmi"]
    mult *= np.select(
        [bmi < 18.5, bmi > 35, bmi > 30, bmi > 25],
        [1.4,        1.7,      1.1,      1.05],
        default=1.0,
    )

    # Category mapping -> .map()
    smoker_map = {"Non-Smoker": 1.0, "Ex-Smoker": 1.2, "Smoker": 2.0}
    mult *= df[smoker_col].map(smoker_map).to_numpy()

    return mult

def calc_premium_amount(df, mort, interest_rate, profit_loading):
    n = len(df)
    gender_idx = (df["gender"] == "Female").astype(int).to_numpy()
    age_idx = df["age_at_issue"].to_numpy() - 18
    term = df["policy_term"].to_numpy()
    sum_assured = df["sum_assured"].to_numpy()
    q_mult = df["q_multiplier"].to_numpy()

    pv_annuity = np.zeros(n)
    pv_death = np.zeros(n)
    tpx = np.ones(n)

    for year in range(1, int(term.max()) + 1):
        in_term = year <= term  # True only for policies still active in this year
        q = np.minimum(mort[gender_idx, age_idx, year - 1] * q_mult, 1.0)
        q = np.where(in_term, q, 0.0)

        v_start = 1.0 / (1.0 + interest_rate) ** (year - 1)  # Premium paid at start of year
        v_end = 1.0 / (1.0 + interest_rate) ** year          # Benefit paid at end of year

        pv_annuity += np.where(in_term, tpx * v_start, 0.0)
        pv_death += np.where(in_term, tpx * q * v_end, 0.0)
        lapse_t = np.maximum((9 - year) / 8 * initial_lapse_rate, final_lapse_rate) # if this is removed, remove from calc_reserve too
        tpx *= (1.0 - q) * (1.0 - lapse_t)

    net_premium = (pv_death * sum_assured) / pv_annuity
    gross_premium = (net_premium + maint_cost + (acq_cost / pv_annuity)) * (1.0 + profit_loading)
    return net_premium, gross_premium

def calc_reserve(df, mort, interest_rate):
    n = len(df)
    if n == 0:
        return np.array([])

    gender_idx = (df["gender"] == "Female").astype(int).to_numpy()
    age_idx = df["age_at_issue"].to_numpy() - 18
    term = df["policy_term"].to_numpy()
    elapsed = df["years_elapsed"].to_numpy()
    sum_assured = df["sum_assured"].to_numpy()
    net_premium = df["net_premium"].to_numpy()
    q_mult = df["q_multiplier"].to_numpy()

    pv_annuity = np.zeros(n)
    pv_death = np.zeros(n)
    tpx = np.ones(n)

    max_rem = int(np.max(np.maximum(term - elapsed, 0)))

    for step in range(max_rem):
        policy_year = elapsed + step + 1
        in_term = policy_year <= term

        lapse_t = np.maximum((9 - policy_year) / 8 * initial_lapse_rate, final_lapse_rate)  # if this is removed, remove from calc_premium too
        tpx *= np.where(in_term, (1 - lapse_t), 0.0)

        safe_col = np.clip(policy_year - 1, 0, mort.shape[2] - 1)
        q = np.minimum(mort[gender_idx, age_idx, safe_col] * q_mult, 1.0)
        q = np.where(in_term, q, 0.0)

        v_start = 1.0 / (1.0 + interest_rate) ** step
        v_end = 1.0 / (1.0 + interest_rate) ** (step + 1)
        pv_annuity += np.where(in_term, tpx * v_start, 0.0)
        pv_death += np.where(in_term, tpx * q * v_end, 0.0)
        tpx *= (1.0 - q)

    return np.maximum((pv_death * sum_assured) - (net_premium * pv_annuity), 0.0)

def calc_launch_vnb():
    global n
    global gen_years
    global sim_years
    global profit_loading_test
    expected_return = 0.045
    mp_size = n * 10
    weight_scale = n / mp_size

    det_rng = np.random.default_rng(42)  # Fixed sample representing the population mix
    launch_vnb = 0

    # 3x3 Markov transition matrix for [Non-Smoker, Ex-Smoker, Smoker]
    T_smoke = np.array([
        [1.0 - start_smoking_chance, 0.0, start_smoking_chance],
        [0.0, 1.0 - relapse_chance, relapse_chance],
        [0.0, stop_smoking_chance, 1.0 - stop_smoking_chance],
    ])
    smoker_mult_vec = np.array([1.0, 1.2, 2.0])

    def make_weighted_cohort():
        c = generate_policies(mp_size, 1, mort, interest_rate, profit_loading_test, det_rng, 0.05)
        c["weight"] = weight_scale
        # Base multiplier excluding smoking (so we can apply expected smoking status each year)
        reported_map = {"Non-Smoker": 1.0, "Ex-Smoker": 1.2, "Smoker": 2.0}
        c["non_smoke_mult"] = c["q_multiplier"] / c["reported_smoker_status"].map(reported_map)
        c["p_non"] = (c["actual_smoker_status"] == "Non-Smoker").astype(float)
        c["p_ex"] = (c["actual_smoker_status"] == "Ex-Smoker").astype(float)
        c["p_smk"] = (c["actual_smoker_status"] == "Smoker").astype(float)
        return c

    fund = 0.0
    df = make_weighted_cohort()
    fund -= df["weight"].sum() * acq_cost

    for year in range(1, sim_years + 1):
        if 1 < year <= gen_years:
            new_df = make_weighted_cohort()
            fund -= new_df["weight"].sum() * acq_cost
            df = pd.concat([df, new_df], ignore_index=True)

        active = df["status"] == "In Effect"
        if not active.any():
            break

        # 0. Expected lapses (fractional weight reduction)
        can_lapse = active & (df["years_elapsed"] > 0)
        lapse_t = np.maximum(((9 - df.loc[can_lapse, "years_elapsed"]) * initial_lapse_rate) / 8, final_lapse_rate)
        df.loc[can_lapse, "weight"] *= (1.0 - lapse_t)

        # 1. Expected premiums & maintenance expenses
        in_force = df["status"] == "In Effect"
        w = df.loc[in_force, "weight"]
        fund += (w * df.loc[in_force, "gross_premium"]).sum() - (w.sum() * maint_cost)

        # 2. Expected investment return
        fund *= (1.0 + expected_return)

        # 3. Expected mortality using actual smoker probability distribution
        sub = df.loc[in_force]
        g_idx = (sub["gender"] == "Female").astype(int).to_numpy()
        a_idx = sub["age_at_issue"].to_numpy() - 18
        y_idx = sub["years_elapsed"].to_numpy()

        p_mat = sub[["p_non", "p_ex", "p_smk"]].to_numpy() @ T_smoke
        df.loc[in_force, ["p_non", "p_ex", "p_smk"]] = p_mat
        expected_smoke_mult = p_mat @ smoker_mult_vec
        q_actual = np.minimum(mort[g_idx, a_idx, y_idx] * sub["non_smoke_mult"].to_numpy() * expected_smoke_mult, 1.0)

        expected_deaths = sub["weight"].to_numpy() * q_actual
        fund -= (expected_deaths * sub["sum_assured"].to_numpy()).sum()

        # Update surviving weights
        df.loc[in_force, "weight"] -= expected_deaths


        # 4. Advance elapsed years & mature completed policies
        df.loc[in_force, "years_elapsed"] += 1
        matured = in_force & (df["years_elapsed"] >= df["policy_term"])
        df.loc[matured, "status"] = "Matured"

        # 5. Weighted year-end reserves & shareholder cash flow
        still_active = df.loc[df["status"] == "In Effect"]
        reserves = (calc_reserve(still_active, mort, interest_rate) * still_active["weight"]).sum()

        target_fund = target_capital_ratio * reserves
        if fund > target_fund:
            net_cf = fund - target_fund
            fund = target_fund
        elif fund < reserves:
            net_cf = -(reserves - fund)
            fund = reserves
        else:
            net_cf = 0.0

        launch_vnb += net_cf / ((1.0 + rdr) ** year)

    return launch_vnb


# Generating random variables =============================
def generate_policies(n, start_id, mort, interest_rate, profit_loading, rng, smoker_lie_chance):
    ids = np.arange(start_id, start_id + n)
    gender = rng.choice(["Male", "Female"], size=n)
    age_at_issue = rng.integers(18, 66, size=n)
    policy_term = rng.choice([10, 25], size=n)

    sum_assured = np.clip(
        np.round(rng.lognormal(np.log(200_000), 0.6, size=n), -4),
        50_000.0,
        1_000_000.0,
    )

    # Height & lognormal BMI vectorized by gender
    is_male = gender == "Male"
    height_cm = np.where(
        is_male,
        np.clip(rng.normal(170, 7, size=n), 150, 200),
        np.clip(rng.normal(158, 6.5, size=n), 140, 180),
    )
    bmi_mu = 25.5
    bmi_sigma = np.where(is_male, 4.0, 4.5)
    sigma_log = np.sqrt(np.log(1 + (bmi_sigma / bmi_mu) ** 2))
    mu_log = np.log(bmi_mu) - sigma_log ** 2 / 2
    bmi = np.clip(rng.lognormal(mu_log, sigma_log), 15, 50)
    weight_kg = bmi * (height_cm / 100) ** 2

    actual_smoker = rng.choice(
        ["Smoker", "Ex-Smoker", "Non-Smoker"], size=n, p=[s_chance, exs_chance, nons_chance]
    )
    liars = rng.random(len(actual_smoker))
    conditions = [((liars < smoker_lie_chance) & (actual_smoker == "Smoker")), ((liars > (1 - smoker_lie_chance)) & (actual_smoker == "Smoker"))]
    state_change = ["Non-Smoker", "Ex-Smoker"] # 5% chance each to lie either as Non or Ex-Smoker
    reported_smoker = np.select(conditions, state_change, default=actual_smoker)

    occupation = rng.choice(["Class 1", "Class 2"], size=n, p=[0.80, 0.20])
    cancer_hist = rng.choice(
        ["History of Cancer", "No History of Cancer"], size=n, p=[0.01, 0.99]
    )

    df = pd.DataFrame({
        "policy_number": ids,
        "insured_id": ids,
        "gender": gender,
        "age_at_issue": age_at_issue,
        "policy_term": policy_term,
        "years_elapsed": np.zeros(n, dtype=int),
        "sum_assured": sum_assured,
        "height_cm": height_cm,
        "weight_kg": weight_kg,
        "bmi": bmi,
        "reported_smoker_status": reported_smoker,
        "actual_smoker_status": actual_smoker,
        "occupation_at_issue": occupation,
        "cancer_history": cancer_hist,
        "status": "In Effect",
    })

    df["q_multiplier"] = calc_q_multiplier(df) # Use reported smoker status to calculate premiums
    df["net_premium"], df["gross_premium"] = calc_premium_amount(
        df, mort, interest_rate, profit_loading
    )
    return df

from concurrent.futures import ProcessPoolExecutor

SCENARIOS = {
    "base_scenario":    (1.0, 0.05, 0.0, 1.0),
    "mortality_shock":  (1.2, 0.05, 0.0, 1.0),
    "smoker_liar":      (1.0, 0.15, 0.0, 1.0),
    "market_shock":     (1.0, 0.05, 0.2, 1.0),
    "lapse_shock":      (1.0, 0.05, 0.0, 1.2),
    "mortality_market": (1.2, 0.05, 0.2, 1.0),
    "smoker_lapse":     (1.0, 0.15, 0.0, 1.2),
    "disaster":         (1.2, 0.15, 0.2, 1.2),
}

def _run_scenario_from_seed_data(
    base_df, pricing_cache, issue_year, annual_returns, u_lapse, u_smoke, u_death,
    mortality_shock, smoker_lie_chance, market_crash, lapse_shock
):
    n_total = len(base_df)
    fund = 0.0
    total_pv_prem = 0.0
    total_pv_claims = 0.0
    total_pv_exp = 0.0

    min_surplus = 0.0
    realised_npv = 0.0
    insolvent_years = 0

    # Grab precomputed premiums & multipliers for this smoker_lie_chance
    q_mult_reported, net_prem, gross_prem = pricing_cache[smoker_lie_chance]

    # Mutable arrays for this scenario (status: 0=Not Issued, 1=In Effect, 2=Lapsed, 3=Claimed, 4=Matured)
    status = np.zeros(n_total, dtype=np.int8)
    years_elapsed = np.zeros(n_total, dtype=np.int16)
    actual_smoker = base_df["actual_smoker_status"].to_numpy().copy()

    # Fixed numpy views for fast indexing
    gender_female = (base_df["gender"].to_numpy() == "Female").astype(int)
    age_idx = base_df["age_at_issue"].to_numpy() - 18
    term = base_df["policy_term"].to_numpy()
    sum_assured = base_df["sum_assured"].to_numpy()
    non_smoke_mult = q_mult_reported / base_df["reported_smoker_status"].map(
        {"Non-Smoker": 1.0, "Ex-Smoker": 1.2, "Smoker": 2.0}
    ).to_numpy()

    # Build a lightweight view for calc_reserve
    res_df = base_df[["gender", "age_at_issue", "policy_term", "sum_assured"]].copy()
    res_df["q_multiplier"] = q_mult_reported
    res_df["net_premium"] = net_prem

    for year in range(1, sim_years + 1):
        if year <= gen_years:
            new_mask = issue_year == year
            new_count = int(new_mask.sum())
            status[new_mask] = 1
            fund -= new_count * acq_cost
            total_pv_exp += (new_count * acq_cost) / ((1.0 + interest_rate) ** (year - 1))

        active_mask = status == 1
        if not active_mask.any():
            break

        # 0. Lapse
        can_lapse = active_mask & (years_elapsed > 0)
        lapse_rate = np.maximum(((9 - years_elapsed) * initial_lapse_rate) / 8, final_lapse_rate) * lapse_shock
        lapsed_mask = can_lapse & (u_lapse[:, year - 1] < lapse_rate)
        status[lapsed_mask] = 2

        # 1. Collect premiums & pay maintenance
        in_force = status == 1
        in_force_count = int(in_force.sum())
        prem_this_year = gross_prem[in_force].sum()
        fund += prem_this_year - (in_force_count * maint_cost)
        total_pv_prem += prem_this_year / ((1.0 + interest_rate) ** (year - 1))
        total_pv_exp += (in_force_count * maint_cost) / ((1.0 + interest_rate) ** (year - 1))

        # 2. Invest fund
        actual_return = annual_returns[year - 1] - (market_crash if year == 5 else 0.0)
        fund *= (1.0 + actual_return)

        # 3a. Smoker transitions
        cur_smk = actual_smoker[in_force]
        u_s = u_smoke[in_force, year - 1]
        actual_smoker[in_force] = np.select(
            [
                (cur_smk == "Smoker") & (u_s < stop_smoking_chance),
                (cur_smk == "Non-Smoker") & (u_s < start_smoking_chance),
                (cur_smk == "Ex-Smoker") & (u_s < relapse_chance),
            ],
            ["Ex-Smoker", "Smoker", "Smoker"],
            default=cur_smk,
        )

        # 3b. Deaths
        smk_mult = np.where(
            actual_smoker[in_force] == "Smoker", 2.0,
            np.where(actual_smoker[in_force] == "Ex-Smoker", 1.2, 1.0)
        )
        q = np.minimum(
            mort[gender_female[in_force], age_idx[in_force], years_elapsed[in_force]]
            * non_smoke_mult[in_force] * smk_mult * mortality_shock,
            1.0,
        )
        died = u_death[in_force, year - 1] < q
        in_force_indices = np.flatnonzero(in_force)
        died_indices = in_force_indices[died]
        status[died_indices] = 3

        claims_this_year = sum_assured[died_indices].sum()
        fund -= claims_this_year
        total_pv_claims += claims_this_year / ((1.0 + interest_rate) ** year)

        # 4. Advance elapsed years & mature
        still_active = status == 1
        years_elapsed[still_active] += 1
        status[still_active & (years_elapsed >= term)] = 4

        # 5. Year-end reserves
        alive_mask = status == 1
        if alive_mask.any():
            sub_res = res_df.loc[alive_mask].copy()
            sub_res["years_elapsed"] = years_elapsed[alive_mask]
            reserves = calc_reserve(sub_res, mort, interest_rate).sum()
        else:
            reserves = 0.0

        # 6. Capital management
        injection = 0.0
        dividend = 0.0
        if fund > target_capital_ratio * reserves:
            dividend = fund - target_capital_ratio * reserves
            fund = target_capital_ratio * reserves
        elif fund < reserves:
            pre_surplus = fund - reserves
            min_surplus = min(pre_surplus, min_surplus)
            insolvent_years += 1
            injection = reserves - fund
            fund = reserves

        realised_npv += (dividend - injection) / ((1.0 + rdr) ** year)

    pv_ratio = total_pv_prem / (total_pv_claims + total_pv_exp)
    return pv_ratio, min_surplus, insolvent_years, realised_npv


def simulate_one_seed(seed):
    seed_rng = np.random.default_rng(seed)

    # 1. Generate all gen_years cohorts ONCE for this seed
    cohorts = []
    issue_years = []
    start_id = 1
    for yr in range(1, gen_years + 1):
        c_n = seed_rng.poisson(n)
        c_df = generate_policies(c_n, start_id, mort, interest_rate, profit_loading_test, seed_rng, 0.05)
        cohorts.append(c_df)
        issue_years.append(np.full(c_n, yr, dtype=np.int16))
        start_id += c_n

    base_df = pd.concat(cohorts, ignore_index=True)
    issue_year = np.concatenate(issue_years)
    n_total = len(base_df)

    # 2. Precompute premiums for each unique smoker_lie_chance in SCENARIOS
    liar_draws = seed_rng.random(n_total)
    actual_smk = base_df["actual_smoker_status"].to_numpy()
    pricing_cache = {}
    for smok_s in {cfg[1] for cfg in SCENARIOS.values()}:
        rep_smk = np.select(
            [(liar_draws < smok_s) & (actual_smk == "Smoker"),
             (liar_draws > (1.0 - smok_s)) & (actual_smk == "Smoker")],
            ["Non-Smoker", "Ex-Smoker"],
            default=actual_smk,
        )
        temp_df = base_df.copy()
        temp_df["reported_smoker_status"] = rep_smk
        q_mult = calc_q_multiplier(temp_df)
        temp_df["q_multiplier"] = q_mult
        net_p, gross_p = calc_premium_amount(temp_df, mort, interest_rate, profit_loading_test)
        pricing_cache[smok_s] = (q_mult, net_p, gross_p)

    # 3. Pre-draw Common Random Numbers (CRN) across all sim_years
    annual_returns = seed_rng.normal(fund_mean_return, fund_std_return, size=sim_years)
    u_lapse = seed_rng.random((n_total, sim_years))
    u_smoke = seed_rng.random((n_total, sim_years))
    u_death = seed_rng.random((n_total, sim_years))

    # 4. Run all 8 scenarios against the same seed data
    seed_results = {}
    for name, (mort_s, smok_s, mark_s, laps_s) in SCENARIOS.items():
        seed_results[name] = _run_scenario_from_seed_data(
            base_df, pricing_cache, issue_year, annual_returns, u_lapse, u_smoke, u_death,
            mort_s, smok_s, mark_s, laps_s
        )
    return seed_results


def run_stress_test():
    start_time = time.time()
    launch_vnb = calc_launch_vnb()

    all_records = {name: [] for name in SCENARIOS}
    with ProcessPoolExecutor() as executor:
        for seed_res in executor.map(simulate_one_seed, range(n_simulation)):
            for name, metrics in seed_res.items():
                all_records[name].append(metrics)

    for name, rows in all_records.items():
        res_df = pd.DataFrame(rows, columns=["pv_ratio", "min_surplus", "insolvent_years", "realised_npv"])
        mean_ratio = res_df["pv_ratio"].mean()
        mean_min_surplus = res_df["min_surplus"].mean()
        mean_insolvent = res_df["insolvent_years"].mean()
        mean_npv = res_df["realised_npv"].mean()
        profitable_count = (res_df["realised_npv"] > 0).sum()
        profitable_pct = profitable_count / n_simulation * 100
        npv_surplus_count = (res_df["realised_npv"] > launch_vnb).sum()

        print(
            f"===== [{name}] ({n_simulation} sims, n={n}/yr) =====\n"
            f"PV(Prem) / PV(Claims) = {mean_ratio:.3f} (Expected: {1 + profit_loading_test:2.2f})\n"
            f"Minimum Surplus:  {mean_min_surplus:15,.2f}  | Mean Insolvent Years:  {mean_insolvent:3.2f}\n"
            f"Mean NPV:         {mean_npv:15,.2f}  | Runs NPV > Launch VNB: {npv_surplus_count:3d}\n"
            f"Profitable Simulations: {profitable_count:3d} ({profitable_pct:2.1f}%)\n"
        )

    mins, secs = divmod(int(time.time() - start_time), 60)
    print(f"Total Time Elapsed (all {len(SCENARIOS)} scenarios): {mins}m {secs}s")


if __name__ == "__main__":
    run_stress_test()