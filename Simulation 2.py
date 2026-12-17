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


def run_closed_cohort_test(rng, mortality_shock, smoker_lie_chance, market_crash, lapse_shock):
    global n
    global gen_years
    global sim_years
    global profit_loading_test
    fund = 0.0
    total_pv_prem = 0.0
    total_pv_claims = 0.0
    total_pv_exp = 0.0
    start_id = 1

    # Performance indicators
    min_surplus = 0.0
    realised_npv = 0.0
    insolvent_years = 0


    # Initialise the dataframe
    policies_n = rng.poisson(n)
    df = generate_policies(policies_n, start_id, mort, interest_rate, profit_loading_test, rng, smoker_lie_chance)
    start_id += policies_n
    fund -= len(df) * acq_cost # Can deduct annual costs immediately because it comes from first premium
    total_pv_exp += len(df) * acq_cost

    for year in range(1, sim_years + 1):
        if 1 < year <= gen_years:
            policies_n = rng.poisson(n)
            new_df = generate_policies(policies_n, start_id, mort, interest_rate, profit_loading_test, rng, smoker_lie_chance)
            fund -= len(new_df) * acq_cost
            df = pd.concat([df, new_df], ignore_index=True)
            start_id += policies_n
            total_pv_exp += len(new_df) * acq_cost / (1 + interest_rate) ** (year - 1)

        active = df["status"] == "In Effect"
        if not active.any():
            break

        # 0. Lapse
        can_lapse = (df["status"] == "In Effect") & (df["years_elapsed"] > 0)
        lapse_rate = np.maximum(((9 - df["years_elapsed"]) * initial_lapse_rate) / 8, final_lapse_rate) * lapse_shock
        lapsed_mask = can_lapse & (rng.random(len(df)) < lapse_rate)
        df.loc[lapsed_mask, "status"] = "Lapsed"

        # 1. Collect premiums at start of year
        not_lapsed = df["status"] == "In Effect"
        prem_this_year = df.loc[not_lapsed, "gross_premium"].sum()
        fund += prem_this_year - (not_lapsed.sum() * maint_cost)
        total_pv_prem += prem_this_year / (1 + interest_rate) ** (year - 1)
        total_pv_exp += (not_lapsed.sum() * maint_cost)/ (1 + interest_rate) ** (year - 1)

        # 2. Invest fund over the year
        actual_return = rng.normal(fund_mean_return, fund_std_return)
        if year == 5:
            actual_return -= market_crash
        fund *= (1 + actual_return)

            # 3a. Simulate changes in Smoker Status
        actual_smoker_status = df.loc[not_lapsed, "actual_smoker_status"]
        u = rng.random(len(actual_smoker_status))
        conditions = [
            (actual_smoker_status == "Smoker") & (u < stop_smoking_chance),
            (actual_smoker_status == "Non-Smoker") & (u < start_smoking_chance),
            (actual_smoker_status == "Ex-Smoker") & (u < relapse_chance)
        ]

        state_change = [
            "Ex-Smoker", "Smoker", "Smoker"
        ]

        df.loc[not_lapsed, "actual_smoker_status"] = np.select(conditions, state_change, default=actual_smoker_status)


        # 3. Simulate deaths at end of year (using reported q_multiplier for pure test)
        sub = df.loc[not_lapsed]
        g_idx = (sub["gender"] == "Female").astype(int).to_numpy()
        a_idx = sub["age_at_issue"].to_numpy() - 18
        y_idx = sub["years_elapsed"].to_numpy()
        q_multiplier = calc_q_multiplier(sub, "actual_smoker_status") # Use actual to calculate deaths
        q = np.minimum(mort[g_idx, a_idx, y_idx] * q_multiplier * mortality_shock, 1.0)

        died = rng.random(len(sub)) < q
        died_idx = sub.index[died]
        df.loc[died_idx, "status"] = "Claimed"

        claims_this_year = df.loc[died_idx, "sum_assured"].sum()
        fund -= claims_this_year
        total_pv_claims += claims_this_year / (1 + interest_rate) ** year

        # 4. Advance elapsed years and mature completed policies
        still_active = df["status"] == "In Effect"
        df.loc[still_active, "years_elapsed"] += 1
        matured = still_active & (df["years_elapsed"] >= df["policy_term"])
        df.loc[matured, "status"] = "Matured"

        # 5. Year-end reserves & surplus
        reserves = calc_reserve(df.loc[df["status"] == "In Effect"], mort, interest_rate).sum()


        # 6. Year-end capital management
        injection = 0.0
        dividend = 0.0

        if fund > target_capital_ratio * reserves:
            dividend = fund - target_capital_ratio * reserves
            fund = target_capital_ratio * reserves
        elif fund < reserves:
            pre_surplus = fund - reserves
            min_surplus = min([pre_surplus, min_surplus])
            insolvent_years += 1
            injection = reserves - fund
            fund = reserves

        surplus = fund - reserves

        net_shareholder_cf = dividend - injection
        realised_npv += net_shareholder_cf / (1 + rdr) ** year

    # Performance Analytics
    pv_prem_claims_ratio = total_pv_prem / (total_pv_claims + total_pv_exp)
    return [pv_prem_claims_ratio, min_surplus, insolvent_years, realised_npv]

def run_stress_test():
    scenarios = {
        "base_scenario":    [1.0, 0.05, 0.0, 1.0],
        "mortality_shock":  [1.2, 0.05, 0.0, 1.0],
        "smoker_liar":      [1.0, 0.15, 0.0, 1.0],
        "market_shock":     [1.0, 0.05, 0.2, 1.0],
        "lapse_shock":      [1.0, 0.05, 0.0, 1.2],
        "mortality_market": [1.2, 0.05, 0.2, 1.0],  # Mix two
        "smoker_lapse":     [1.0, 0.15, 0.0, 1.2],
        "disaster":         [1.2, 0.15, 0.2, 1.2],  # All
    }


    df = pd.DataFrame.from_dict(
        scenarios,
        orient="index",
        columns=["mortality", "smoker", "market", "lapse"],
    )

    launch_vnb = calc_launch_vnb()

    for row in df.itertuples():
        start_time = time.time()
        scenario_name, mort_s, smok_s, mark_s, laps_s = row
        results_df = pd.DataFrame(columns=["pv_ratio", "min_surplus", "insolvent_years", "realised_npv"])

        for seed in range(n_simulation):
            rng = np.random.default_rng(seed)
            pv_prem_claims_ratio, min_surplus, insolvent_years, realised_npv = run_closed_cohort_test(rng, mort_s, smok_s, mark_s, laps_s)
            results_df.loc[len(results_df)] = [pv_prem_claims_ratio, min_surplus, insolvent_years, realised_npv]

        mean_ratio = results_df["pv_ratio"].mean()
        mean_min_surplus = results_df["min_surplus"].mean()
        mean_insolvent = results_df["insolvent_years"].mean()
        mean_npv = results_df["realised_npv"].mean()
        profitable_count = (results_df["realised_npv"] > 0).sum()
        profitable_percentage = profitable_count / n_simulation * 100
        npv_surplus_count = (results_df["realised_npv"] > launch_vnb).sum()

        end_time = time.time()
        duration = end_time - start_time
        duration_min, duration_sec = divmod(duration, 60)
        duration_min, duration_sec = int(duration_min), int(duration_sec)



        print(f" ===== Ran {n_simulation} Simulations of Size n = {n} per year ===== \n"
              f"Scenario: {scenario_name}"
              f"PV(Prem) / PV(Claims) = {mean_ratio:.3f} (Expected: {1 + profit_loading_test:2.2f})\n"
              f"Minimum Surplus:  {mean_min_surplus:15.2f}  | Mean Insolvent Years:   {mean_insolvent:3.2f}\n"
              f"Mean NPV:         {mean_npv:15.2f}  | Years NPV > Launch VNB: {npv_surplus_count:3d}\n"
              f"Profitable Simulations: {profitable_count:3d} ({profitable_percentage:2.1f}%) \n\n"
              f"Time Elapsed: {duration_min:2d}minutes {duration_sec:2d} seconds\n\n"
              )


run_stress_test()


"""
VIF = PV(future gross premiums - future claims - future expenses - change in reserves) 
Basis Unlocking: If emerging experience consistently diverges from launch assumptions (e.g., actual lapses run at 12% instead of 8%, 
or smoker non-disclosure is higher than expected), the analyst updates the best-estimate assumptions used in future VIF projections. 
In simulation, keeping the valuation basis fixed lets us measure how much variance came from real-world randomness diverging 
from your pricing assumptions.
"""