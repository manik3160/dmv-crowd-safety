"""
Topic 23 : From Crowd Management to Crowd Safety
           - Risk-Based Planning and Organiser Accountability

End-to-end study: synthetic data generation (3 sources) -> exploration &
veracity audit -> preprocessing -> leakage-free risk model -> data reduction &
transformation -> OLAP cube -> visualisation, hypothesis tests -> dashboard.

Roll No : 12413028   (used as the random seed, as required)
Run     : python crowd_safety_analysis.py
Outputs : data/  figures/  outputs/  (created next to this file)
"""

import os
import sys
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import stats

from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from analytics_utils import (ROLL_NO, set_style, section, zscore_flags, iqr_fences,
                             tukey_flags, smooth_by_binning, ecdf, haar_dwt, haar_idwt,
                             haar_compress, entropy_cutpoints, info_gain, eta_squared,
                             PALETTE, ACCENT, BLUE, GREY, DARK)

warnings.filterwarnings("ignore")
pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)

np.random.seed(ROLL_NO)          # <-- University Roll Number as seed
set_style()

BASE = os.path.dirname(os.path.abspath(__file__))
DATA, FIG, OUT = (os.path.join(BASE, d) for d in ("data", "figures", "outputs"))
for d in (DATA, FIG, OUT):
    os.makedirs(d, exist_ok=True)


# =============================================================================
# STAGE 0 : PROBLEM FORMULATION
# =============================================================================
section("STAGE 0 : PROBLEM FORMULATION")
print("""Universe : public events in India with expected attendance of 5,000 or more
           (religious gatherings, rallies, concerts, sports celebrations,
           processions, festival-day station surges), 2015-2025.
Sample   : 1,600 events from 12 states, a venue registry of 420 venues and
           incident reports (JSON) filed by police and SDMA for the same events.
H1 : Peak crowd density differs across event types.
H2 : Events without a filed crowd-risk plan have a higher rate of serious incidents
     (injuries from crushing or a stampede).
H3 : Serious incidents become sharply more likely above a density threshold
     (expected near 4-5 persons per square metre).
H4 : Emergency response time differs by level of inter-agency coordination.""")


# =============================================================================
# STAGE 1 : SYNTHETIC DATA GENERATION
# =============================================================================
section("STAGE 1 : DATA GENERATION (venues.csv, events.csv, incident_reports.json)")

REGION = {"Uttar Pradesh": "North", "Delhi": "North", "Punjab": "North", "Rajasthan": "North",
          "Tamil Nadu": "South", "Karnataka": "South", "Kerala": "South", "Andhra Pradesh": "South",
          "West Bengal": "East", "Bihar": "East", "Maharashtra": "West", "Gujarat": "West"}
STATES = list(REGION)
SW = np.array([16, 8, 5, 7, 9, 8, 6, 6, 9, 8, 11, 7], float)
SW /= SW.sum()

# ---------- Source A : venues.csv (municipal venue registry) ----------
N_VEN = 420
vtype = np.random.choice(["Open ground", "Temple complex", "Stadium", "Railway station", "Street/route"],
                         N_VEN, p=[0.30, 0.22, 0.14, 0.14, 0.20])
v_state = np.random.choice(STATES, N_VEN, p=SW)
area_mu = {"Open ground": 60000, "Temple complex": 9000, "Stadium": 25000,
           "Railway station": 12000, "Street/route": 15000}
area = np.array([np.random.lognormal(np.log(area_mu[t]), 0.45) for t in vtype]).round(-1)
exit_w_per_ha = {"Open ground": 12, "Temple complex": 9, "Stadium": 30, "Railway station": 16, "Street/route": 10}
exit_width = np.array([max(3, np.random.normal(exit_w_per_ha[t] * a / 10000, 4)) for t, a in zip(vtype, area)]).round(1)
n_exits = np.maximum(1, (exit_width / np.random.uniform(3, 7, N_VEN)).round()).astype(int)
# some municipalities record area in acres -> unit conflict to resolve
unit = np.where(np.random.rand(N_VEN) < 0.18, "acre", "m2")
area_rec = np.where(unit == "acre", (area / 4046.86).round(2), area)
venues = pd.DataFrame({"venue_code": [f"VEN{i:04d}" for i in range(1, N_VEN + 1)], "venue_type": vtype,
                       "state": v_state, "usable_area": area_rec, "area_unit": unit,
                       "n_exits": n_exits, "total_exit_width_m": exit_width,
                       "single_entry_exit_route": (np.random.rand(N_VEN) < np.where(vtype == "Temple complex", 0.45, 0.15)).astype(int)})
venues.loc[np.random.rand(N_VEN) < 0.05, "total_exit_width_m"] = np.nan
venues.to_csv(os.path.join(DATA, "venues.csv"), index=False)

# ---------- Source B : events.csv (permission / organiser filings) ----------
N_EV = 1600
etypes = ["Religious congregation", "Temple festival", "Political rally", "Concert/celebrity",
          "Sports celebration", "Station festival surge", "Procession"]
venue_pref = {"Religious congregation": "Open ground", "Temple festival": "Temple complex",
              "Political rally": "Open ground", "Concert/celebrity": "Stadium",
              "Sports celebration": "Stadium", "Station festival surge": "Railway station",
              "Procession": "Street/route"}
org_pref = {"Religious congregation": (["Government", "Religious trust"], [0.6, 0.4]),
            "Temple festival": (["Religious trust", "Government"], [0.8, 0.2]),
            "Political rally": (["Political party"], [1.0]),
            "Concert/celebrity": (["Private promoter"], [1.0]),
            "Sports celebration": (["Sports body", "Government"], [0.7, 0.3]),
            "Station festival surge": (["Government"], [1.0]),
            "Procession": (["Religious trust", "Political party", "Government"], [0.5, 0.25, 0.25])}
ev_type = np.random.choice(etypes, N_EV, p=[0.15, 0.20, 0.17, 0.12, 0.08, 0.10, 0.18])
ven_idx = np.array([np.random.choice(np.where(vtype == venue_pref[e])[0]) for e in ev_type])
organiser = np.array([np.random.choice(org_pref[e][0], p=org_pref[e][1]) for e in ev_type])
year = np.random.choice(np.arange(2015, 2026), N_EV)
att_mu = {"Religious congregation": 150000, "Temple festival": 35000, "Political rally": 60000,
          "Concert/celebrity": 40000, "Sports celebration": 70000, "Station festival surge": 45000,
          "Procession": 30000}
expected = np.array([np.random.lognormal(np.log(att_mu[e]), 0.55) for e in ev_type]).round(-2)
overshoot = np.random.lognormal(np.where(np.isin(ev_type, ["Sports celebration", "Political rally"]), 0.25, 0.08), 0.25)
actual = (expected * overshoot).round(-2)
peak_frac = np.random.uniform(0.25, 0.55, N_EV)
v_area, v_exit = area[ven_idx], exit_width[ven_idx]
conc = np.random.lognormal(np.log(1.9), 0.42, N_EV)        # crowd bunches into part of the ground
raw_d = actual * peak_frac * conc / v_area
peak_density = (9.6 * np.tanh(raw_d / 9.6)).clip(0.1).round(2)   # density saturates physically near 9-10 p/m2
evac_min = (actual * peak_frac / (v_exit * 82)).round(1)     # 82 persons / metre / minute

plan_p = {"Government": 0.72, "Private promoter": 0.62, "Sports body": 0.55,
          "Religious trust": 0.33, "Political party": 0.28}
risk_plan = (np.random.rand(N_EV) < np.vectorize(plan_p.get)(organiser)).astype(int)
permit = (np.random.rand(N_EV) < 0.55 + 0.4 * risk_plan).astype(int)
mock_drill = (risk_plan & (np.random.rand(N_EV) < 0.5)).astype(int)
control_room = (np.random.rand(N_EV) < 0.35 + 0.45 * risk_plan).astype(int)
police_per_1000 = np.random.gamma(2.5, 1.1, N_EV).round(2)
stewards_per_1000 = (np.random.gamma(1.5, 1.0, N_EV) * (1 + risk_plan)).round(2)
cctv = np.random.poisson(4 + 18 * control_room)
drone = (np.random.rand(N_EV) < 0.10 + 0.04 * (year - 2015)).astype(int)
ambulances = np.random.poisson(2 + actual / 25000)
trigger = (np.random.rand(N_EV) < 0.12).astype(int)     # VIP arrival, rumour, sudden gate opening
heat = np.random.normal(33, 4, N_EV).round(1)
single_route = venues.single_entry_exit_route.values[ven_idx]
accountability = (2.5 * risk_plan + 1.5 * permit + 1.5 * mock_drill + 1.5 * control_room
                  + 0.6 * stewards_per_1000.clip(0, 5)).clip(0, 10).round(1)

lin = (-2.0 + 0.9 * (peak_density - 4).clip(-3, 5) + 0.015 * evac_min.clip(0, 120)
       - 1.4 * risk_plan - 0.7 * control_room - 0.10 * stewards_per_1000 - 0.08 * police_per_1000
       + 1.6 * trigger + 0.7 * single_route + 0.04 * (heat - 33) + np.random.normal(0, 0.4, N_EV))
u = np.random.rand(N_EV)
p_any = 1 / (1 + np.exp(-(lin + 1.7)))
p_ser = 1 / (1 + np.exp(-lin))
p_fat = 1 / (1 + np.exp(-(lin - 2.1)))
severity = np.where(u < p_fat, 3, np.where(u < p_ser, 2, np.where(u < p_any, 1, 0)))

events = pd.DataFrame({
    "event_id": [f"E{i:05d}" for i in range(1, N_EV + 1)], "year": year,
    "state": v_state[ven_idx], "event_type": ev_type, "organiser_type": organiser,
    "venue_code": [f"V-{i + 1:04d}" for i in ven_idx],          # different key format
    "expected_attendance": expected, "actual_attendance": actual,
    "peak_density_ppm2": peak_density, "risk_plan_filed": risk_plan, "permit_obtained": permit,
    "mock_drill": mock_drill, "control_room": control_room, "police_per_1000": police_per_1000,
    "stewards_per_1000": stewards_per_1000, "cctv_cameras": cctv, "drone_surveillance": drone,
    "ambulances": ambulances, "surge_trigger": trigger, "heat_index_c": heat,
    "incident_severity": severity,
})
# data problems
events.loc[np.random.rand(N_EV) < 0.08, "actual_attendance"] = np.nan   # not reported
events.loc[np.random.rand(N_EV) < 0.06, "stewards_per_1000"] = np.nan
events.loc[np.random.rand(N_EV) < 0.04, "heat_index_c"] = np.nan
bad = np.random.choice(N_EV, 6, replace=False)
events.loc[bad[:3], "peak_density_ppm2"] = [48.0, 0.0, 31.5]         # sensor / typing errors
events.loc[bad[3:], "police_per_1000"] = [250.0, 180.0, 310.0]          # absolute count typed instead of ratio
events["peak_density_ppm2"] = (events.peak_density_ppm2 + np.random.normal(0, 0.15, N_EV)).round(2)
events = pd.concat([events, events.sample(18, random_state=ROLL_NO)], ignore_index=True)
events.to_csv(os.path.join(DATA, "events.csv"), index=False)

# ---------- Source C : incident_reports.json (police + SDMA) ----------
reports = []
coord_levels = ["Low", "Medium", "High"]
for i in range(N_EV):
    if severity[i] == 0 and np.random.rand() > 0.15:      # near-miss reports for a few calm events
        continue
    coord = np.random.choice(coord_levels, p=[0.45, 0.35, 0.20] if not control_room[i] else [0.15, 0.40, 0.45])
    resp = max(3, np.random.normal({"Low": 24, "Medium": 16, "High": 10}[coord] - 1.2 * min(ambulances[i], 6), 5))
    inj = int(np.random.poisson([0.3, 6, 35, 70][severity[i]] * (1 + actual[i] / 200000)))
    dead = int(np.random.poisson(np.random.uniform(3, 30))) if severity[i] == 3 else 0
    rec = {"event_ref": f"EVT/{year[i]}/{i + 1:05d}",
           "reported_by": "District Police",
           "trigger": ["none", "VIP arrival", "rumour", "gate opened suddenly", "barricade collapse"][
               np.random.choice(5, p=[0.4, 0.2, 0.15, 0.15, 0.1]) if trigger[i] or severity[i] >= 2 else 0],
           "casualties": {"injured": inj, "dead": dead},
           "response": {"first_ambulance_min": round(resp, 1),
                        "agencies": list(np.random.choice(["Police", "Fire", "Health", "NDRF/SDRF", "Railways", "Municipal"],
                                                          {"Low": 2, "Medium": 3, "High": 5}[coord], replace=False)),
                        "coordination": coord},
           "inquiry": {"fir_registered": bool(severity[i] >= 2 and np.random.rand() < 0.8),
                       "organiser_held_liable": bool(severity[i] >= 2 and not risk_plan[i] and np.random.rand() < 0.6)},
           "report_date": f"{year[i]}-{np.random.randint(1, 13):02d}-{np.random.randint(1, 28):02d}"}
    reports.append(rec)
    if severity[i] >= 2 and np.random.rand() < 0.35:        # SDMA files its own (different) count
        r2 = json.loads(json.dumps(rec))
        r2["reported_by"] = "SDMA"
        r2["casualties"]["dead"] = dead + int(np.random.poisson(1)) if dead else 0
        r2["casualties"]["injured"] = int(inj * np.random.uniform(1.0, 1.4))
        reports.append(r2)
with open(os.path.join(DATA, "incident_reports.json"), "w") as f:
    json.dump(reports, f, indent=1)

# ---------- gate sensor : 256 minutes of density at the main gate of one festival ----------
tm = np.arange(256)
gate = (1.4 + 2.2 * np.exp(-((tm - 150) / 45) ** 2) + 2.8 * np.exp(-((tm - 196) / 8) ** 2)
        + np.random.normal(0, 0.35, 256)).clip(0.2)
pd.DataFrame({"minute": tm, "density_ppm2": gate.round(3)}).to_csv(os.path.join(DATA, "gate_sensor.csv"), index=False)

print(f"venues.csv            : {venues.shape}")
print(f"events.csv            : {events.shape}")
print(f"incident_reports.json : {len(reports)} nested records")
print(f"gate_sensor.csv       : {len(gate)} minute readings")


# =============================================================================
# STAGE 2 : EXPLORATION AND VERACITY AUDIT
# =============================================================================
section("STAGE 2 : EXPLORATION AND VERACITY AUDIT")
V = pd.read_csv(os.path.join(DATA, "venues.csv"))
E = pd.read_csv(os.path.join(DATA, "events.csv"))
with open(os.path.join(DATA, "incident_reports.json")) as f:
    raw = json.load(f)
J = pd.json_normalize(raw)
print("JSON record example:\n", json.dumps(raw[0], indent=1)[:600])
print("\nFlattened JSON columns:", list(J.columns))
print("\nEvents: missing %\n", (E.isna().mean() * 100).round(2)[lambda s: s > 0].to_string())
checks = {
    "density > 10 or <= 0 p/m2 (physically impossible)": (~E.peak_density_ppm2.between(0.05, 10)).sum(),
    "police_per_1000 > 50 (count typed as ratio)": (E.police_per_1000 > 50).sum(),
    "actual attendance > 5x expected": (E.actual_attendance > 5 * E.expected_attendance).sum(),
    "exact duplicate event rows": E.duplicated().sum(),
    "venues with area in acres": (V.area_unit == "acre").sum(),
    "events reported by 2 agencies (JSON)": J.event_ref.duplicated().sum(),
}
for k, v in checks.items():
    print(f"  {k:<52s}: {v}")
print("\nIncident severity distribution (0 none, 1 minor, 2 serious, 3 fatal):")
print(E.drop_duplicates().incident_severity.value_counts().sort_index().to_string())


# =============================================================================
# STAGE 3 : PREPROCESSING
# =============================================================================
section("STAGE 3 : PREPROCESSING")
E = E.drop_duplicates().reset_index(drop=True)
print(f"After de-duplication: {len(E)} events")

# 3.1 outliers: Z-score vs Tukey on peak density and police ratio
for col in ["peak_density_ppm2", "police_per_1000"]:
    s = E[col]
    lo, hi = iqr_fences(s)
    print(f"{col:<20s} Z>3 flags {zscore_flags(s).sum():3d} | Tukey flags {tukey_flags(s).sum():3d} "
          f"| fences [{lo:.2f}, {hi:.2f}]")
print("Density readings between the upper fence and 10 p/m2 are real crush conditions and")
print("are kept. Only physically impossible values are set to missing.")
E.loc[~E.peak_density_ppm2.between(0.05, 10), "peak_density_ppm2"] = np.nan
E.loc[E.police_per_1000 > 50, "police_per_1000"] = np.nan

# 3.2 schema integration: venue key + unit conflict
V["venue_no"] = V.venue_code.str.replace("VEN", "").astype(int)
V["area_m2"] = np.where(V.area_unit == "acre", V.usable_area * 4046.86, V.usable_area).round(0)
E["venue_no"] = E.venue_code.str.replace("V-", "").astype(int)
E = E.merge(V[["venue_no", "venue_type", "area_m2", "n_exits", "total_exit_width_m",
               "single_entry_exit_route"]], on="venue_no", how="left", validate="many_to_one")
E["region"] = E.state.map(REGION)
print(f"\nVenue areas converted from acres: {(V.area_unit == 'acre').sum()}; merged table {E.shape}")

# 3.3 imputation comparison on actual attendance (log scale)
E["log_expected"] = np.log(E.expected_attendance)
E["log_actual"] = np.log(E.actual_attendance)
known = E[E.log_actual.notna()].copy()
mask = np.random.rand(len(known)) < 0.15
truth = known.loc[mask, "log_actual"].values
cols = ["log_actual", "log_expected", "peak_density_ppm2", "police_per_1000", "ambulances"]
test = known[cols].copy()
test.loc[mask, "log_actual"] = np.nan
Xs = test.copy()
for c in cols[1:]:
    Xs[c] = (Xs[c] - Xs[c].mean()) / Xs[c].std()
Xs[cols[1:]] = Xs[cols[1:]].fillna(0)          # a few predictor gaps -> column mean (0 after scaling)
res = {"Mean": np.full(mask.sum(), test.log_actual.mean()),
       "Median": np.full(mask.sum(), test.log_actual.median()),
       "k-NN (k=7)": KNNImputer(n_neighbors=7).fit_transform(Xs)[mask, 0],
       "Regression": IterativeImputer(estimator=LinearRegression(), random_state=ROLL_NO).fit_transform(test)[mask, 0]}
imp_rmse = {k: float(np.sqrt(np.mean((np.exp(v) - np.exp(truth)) ** 2))) for k, v in res.items()}
print("\nActual-attendance imputation RMSE (persons) on 15% masked values:")
for k, v in imp_rmse.items():
    print(f"  {k:<12s} {v:10,.0f}")
E[["log_actual", "log_expected"]] = IterativeImputer(estimator=LinearRegression(), random_state=ROLL_NO).fit_transform(E[["log_actual", "log_expected"]])
E["actual_attendance"] = np.exp(E.log_actual).round(-2)
E["peak_density_ppm2"] = E.peak_density_ppm2.fillna(E.groupby("event_type").peak_density_ppm2.transform("median"))
E["total_exit_width_m"] = E.total_exit_width_m.fillna(E.groupby("venue_type").total_exit_width_m.transform("median"))
E["evac_time_min"] = (E.actual_attendance * 0.4 / (E.total_exit_width_m * 82)).round(1)   # 40% of crowd at peak
E["overshoot_ratio"] = E.actual_attendance / E.expected_attendance

# 3.4 smoothing the noisy density readings by binning
sm, _ = smooth_by_binning(E.peak_density_ppm2, n_bins=10, method="mean")
smb, _ = smooth_by_binning(E.peak_density_ppm2, n_bins=10, method="boundary")
print(f"\nDensity smoothing: 10 equal-frequency bins, raw SD {E.peak_density_ppm2.std():.3f}, "
      f"bin-mean SD {sm.std():.3f}")

# 3.5 entity / conflict resolution in the JSON (police vs SDMA reports)
J["event_id"] = "E" + J.event_ref.str.split("/").str[2]
J["src_rank"] = (J.reported_by == "SDMA").astype(int)    # SDMA consolidated figures preferred
n0 = len(J)
J = J.sort_values(["event_id", "src_rank"]).drop_duplicates("event_id", keep="last")
print(f"Incident reports: {n0} -> {len(J)} (SDMA count kept where both agencies reported)")
yr_chk = (J.event_ref.str.split("/").str[1].astype(int).values
          != E.set_index("event_id").loc[J.event_id, "year"].values).sum()
print(f"Year mismatch between event_ref and events.csv: {yr_chk}")
J = J.rename(columns={"response.coordination": "coordination", "response.first_ambulance_min": "response_min",
                      "casualties.injured": "injured", "casualties.dead": "dead",
                      "inquiry.fir_registered": "fir_registered",
                      "inquiry.organiser_held_liable": "organiser_held_liable"})
J["n_agencies"] = J["response.agencies"].apply(len)
E = E.merge(J[["event_id", "coordination", "response_min", "injured", "dead", "trigger",
               "fir_registered", "organiser_held_liable", "n_agencies"]], on="event_id", how="left")
E[["injured", "dead"]] = E[["injured", "dead"]].fillna(0)
E["serious"] = (E.incident_severity >= 2).astype(int)

# 3.6 redundancy
r1, _ = stats.pearsonr(np.log(E.expected_attendance), np.log(E.actual_attendance))
E["accountability_index"] = (2.5 * E.risk_plan_filed + 1.5 * E.permit_obtained + 1.5 * E.mock_drill
                             + 1.5 * E.control_room + 0.6 * E.stewards_per_1000.fillna(0).clip(0, 5)).clip(0, 10)
r3, _ = stats.pearsonr(E.control_room, E.cctv_cameras)
ct = pd.crosstab(E.event_type, E.venue_type)
chi, p, dof, _ = stats.chi2_contingency(ct)
cv_ = np.sqrt(chi / (ct.values.sum() * (min(ct.shape) - 1)))
ct2 = pd.crosstab(E.risk_plan_filed, E.mock_drill)
chi2b, p2b, _, _ = stats.chi2_contingency(ct2)
print(f"\nPearson r(log expected, log actual attendance) = {r1:.3f} -> keep one + overshoot ratio")
print(f"Pearson r(control_room, cctv_cameras)          = {r3:.3f}")
print(f"Chi-square event_type x venue_type = {chi:.0f}, dof={dof}, p={p:.1e}, Cramer's V={cv_:.3f} -> near duplicate")
print(f"Chi-square risk_plan x mock_drill  = {chi2b:.1f}, p={p2b:.1e} (drills only happen with a plan)")

# 3.7 leakage-free pipeline for serious incidents
section("STAGE 3.7 : LEAKAGE-FREE PIPELINE (serious incident: severity >= 2)")
raw_events = pd.read_csv(os.path.join(DATA, "events.csv")).drop_duplicates().set_index("event_id")
M = E.copy()
M["stewards_per_1000"] = raw_events.stewards_per_1000.reindex(M.event_id).values   # keep raw NaNs
M["heat_index_c"] = raw_events.heat_index_c.reindex(M.event_id).values
num = ["peak_density_ppm2", "evac_time_min", "overshoot_ratio", "police_per_1000", "stewards_per_1000",
       "ambulances", "heat_index_c", "log_expected"]
cat = ["event_type", "organiser_type"]
binf = ["risk_plan_filed", "control_room", "mock_drill", "surge_trigger", "single_entry_exit_route",
        "drone_surveillance"]
X, y = M[num + cat + binf], M.serious
pre = ColumnTransformer([
    ("num", Pipeline([("impute", KNNImputer(n_neighbors=5)), ("scale", RobustScaler())]), num),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ("bin", "passthrough", binf)])
pipe = Pipeline([("prep", pre), ("clf", LogisticRegression(max_iter=3000, class_weight="balanced"))])
cv = StratifiedKFold(5, shuffle=True, random_state=ROLL_NO)
auc = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc")
auc_c = cross_val_score(LogisticRegression(max_iter=3000, class_weight="balanced"),
                        pre.fit_transform(X), y, cv=cv, scoring="roc_auc")
XL = X.assign(injured=M.injured, fir_registered=M.fir_registered.fillna(False).astype(int))
preL = ColumnTransformer(pre.transformers + [("leak", "passthrough", ["injured", "fir_registered"])])
auc_l = cross_val_score(Pipeline([("prep", preL), ("clf", LogisticRegression(max_iter=3000, class_weight="balanced"))]),
                        XL, y, cv=cv, scoring="roc_auc")
print(f"Serious-incident rate: {y.mean():.3f} (n={len(y)})")
print(f"Pipeline ROC-AUC (preprocessing inside folds) : {auc.mean():.3f} +/- {auc.std():.3f}")
print(f"Preprocess-then-CV (contaminated)             : {auc_c.mean():.3f}")
print(f"With post-event variables (injured, FIR)      : {auc_l.mean():.3f}  <- target leakage")
pipe.fit(X, y)
coef = pd.Series(pipe.named_steps["clf"].coef_[0], index=pipe.named_steps["prep"].get_feature_names_out()).sort_values()
print("\nCoefficients (log-odds, robust-scaled numerics):")
print(pd.concat([coef.head(5), coef.tail(5)]).round(3).to_string())
E["risk_score"] = pipe.predict_proba(X)[:, 1]


# =============================================================================
# STAGE 4 : DATA REDUCTION AND TRANSFORMATION
# =============================================================================
section("STAGE 4 : DATA REDUCTION AND TRANSFORMATION")
pca_cols = ["peak_density_ppm2", "evac_time_min", "overshoot_ratio", "police_per_1000",
            "stewards_per_1000", "cctv_cameras", "ambulances", "accountability_index", "log_expected"]
PC_in = E[pca_cols].fillna(E[pca_cols].median())
Z = StandardScaler().fit_transform(PC_in)
pca = PCA().fit(Z)
evr = pca.explained_variance_ratio_
k80 = int(np.argmax(np.cumsum(evr) >= 0.80) + 1)
print("PCA explained variance:", np.round(evr, 3), f"-> {k80} PCs for 80%")
print(pd.DataFrame(pca.components_[:2].T, index=pca_cols, columns=["PC1", "PC2"]).round(2).to_string())
pcs = pca.transform(Z)[:, :2]

# Haar on the gate sensor
coef_all = haar_dwt(gate)
recon16, _ = haar_compress(gate, 16)
recon32, _ = haar_compress(gate, 32)
energy16 = np.sort(coef_all ** 2)[::-1][:16].sum() / (coef_all ** 2).sum()
rm16 = np.sqrt(np.mean((gate - recon16) ** 2))
rm32 = np.sqrt(np.mean((gate - recon32) ** 2))
over5_raw = np.where(gate > 4.0)[0]
over5_rec = np.where(recon32 > 4.0)[0]
print(f"\nHaar gate series: 256 -> 16 coefficients keeps {energy16 * 100:.1f}% energy, RMSE {rm16:.3f} p/m2")
print(f"                  256 -> 32 coefficients RMSE {rm32:.3f}")
print(f"Minutes above 4 p/m2: raw {len(over5_raw)} readings (noisy), 32-coef reconstruction {len(over5_rec)} "
      f"(first alert at minute {over5_rec.min() if len(over5_rec) else 'n/a'})")

# parametric reduction: density ~ attendance / area (log-log)
okr = E[["actual_attendance", "area_m2", "peak_density_ppm2"]].dropna()
Xr = np.log(okr[["actual_attendance", "area_m2"]].values)
yr = np.log(okr.peak_density_ppm2.values)
lrm = LinearRegression().fit(Xr, yr)
print(f"\nlog(density) = {lrm.intercept_:.2f} + {lrm.coef_[0]:.2f} log(attendance) + {lrm.coef_[1]:.2f} log(area); "
      f"R^2 = {lrm.score(Xr, yr):.3f}")
print("  -> 1,600 density values summarised by 3 parameters for planning estimates")

# k-means risk profiles of events
kcols = ["peak_density_ppm2", "evac_time_min", "accountability_index", "police_per_1000", "overshoot_ratio"]
Zk = StandardScaler().fit_transform(E[kcols].fillna(E[kcols].median()))
sil = {k: silhouette_score(Zk, KMeans(k, n_init=15, random_state=ROLL_NO).fit_predict(Zk), sample_size=1000,
                           random_state=ROLL_NO) for k in range(2, 7)}
bk = max(sil, key=sil.get)
km = KMeans(bk, n_init=15, random_state=ROLL_NO).fit(Zk)
E["cluster"] = km.labels_
prof = E.groupby("cluster").agg(n=("event_id", "count"), density=("peak_density_ppm2", "mean"),
                                evac_min=("evac_time_min", "median"), accountability=("accountability_index", "mean"),
                                serious_rate=("serious", "mean"))
print("\nSilhouette:", {k: round(v, 3) for k, v in sil.items()}, "-> k =", bk)
print(prof.round(2).to_string())

# stratified sampling
true_s = E.serious.mean()
srs, strat = [], []
for r in range(300):
    srs.append(E.sample(frac=0.1, random_state=r).serious.mean())
    strat.append(E.groupby(["event_type", "region"], group_keys=False)
                 .apply(lambda g: g.sample(frac=0.1, random_state=r)).serious.mean())
fat_true = (E.incident_severity == 3).mean()
print(f"\nSerious-incident share, true {true_s:.4f} | SD over 300 10% samples: SRS {np.std(srs):.4f}, "
      f"stratified (event type x region) {np.std(strat):.4f}")

# normalisation of evac time (long tail)
ev = E.evac_time_min.values.reshape(-1, 1)
print("\nNormalisation of evacuation time:")
for n_, sc in {"Min-Max": MinMaxScaler(), "Z-score": StandardScaler(), "Robust": RobustScaler()}.items():
    v = sc.fit_transform(ev).ravel()
    q1, q3 = np.percentile(v, [25, 75])
    print(f"  {n_:<8s} IQR of scaled bulk {q3 - q1:6.3f}  max {v.max():7.2f}")

# supervised discretisation of density
cuts = entropy_cutpoints(E.peak_density_ppm2, E.serious, max_bins=4)
sb = pd.cut(E.peak_density_ppm2, [-np.inf, *cuts, np.inf])
eb = pd.cut(E.peak_density_ppm2, 4)
print(f"\nEntropy cut points for density (p/m2): {np.round(cuts, 2)}")
print(f"  info gain supervised {info_gain(sb, E.serious):.4f} vs equal-width {info_gain(eb, E.serious):.4f}")
dens_tab = E.groupby(sb, observed=True).serious.agg(["count", "mean"])
print(dens_tab.round(3).to_string())


# =============================================================================
# STAGE 5 : OLAP CUBE
# =============================================================================
section("STAGE 5 : OLAP CUBE  (Region > State) x Year x Event type x Organiser")
cube = E.groupby(["region", "state", "year", "event_type", "organiser_type"]).agg(
    events=("event_id", "count"), serious=("serious", "sum"), deaths=("dead", "sum"),
    plan=("risk_plan_filed", "sum"))
print(f"Base cuboid cells: {len(cube)}")
roll = E.groupby("region").agg(events=("event_id", "count"), serious_pct=("serious", "mean"),
                               deaths=("dead", "sum"), plan_pct=("risk_plan_filed", "mean"))
roll[["serious_pct", "plan_pct"]] *= 100
print("\nROLL-UP to region:\n", roll.round(1).to_string())
dd = E[E.region == "North"].groupby(["state", "event_type"]).agg(events=("event_id", "count"),
                                                                  serious_pct=("serious", "mean"))
dd["serious_pct"] *= 100
print("\nDRILL-DOWN North -> state -> event type (first 10):\n", dd.round(1).head(10).to_string())
sl = E[E.year == 2024].groupby("organiser_type").agg(events=("event_id", "count"),
                                                      plan_pct=("risk_plan_filed", "mean"),
                                                      serious_pct=("serious", "mean"))
sl[["plan_pct", "serious_pct"]] *= 100
print("\nSLICE year = 2024 by organiser:\n", sl.round(1).to_string())
dice = E[(E.year >= 2022) & E.event_type.isin(["Religious congregation", "Temple festival"]) &
         (E.peak_density_ppm2 >= 4)]
print(f"\nDICE (2022-25, religious events, density >= 4): {len(dice)} events, "
      f"serious-incident rate {dice.serious.mean() * 100:.1f}%, plan filed in {dice.risk_plan_filed.mean() * 100:.1f}%")
pv = pd.pivot_table(E, index="organiser_type", columns="risk_plan_filed", values="serious", aggfunc="mean") * 100
pv.columns = ["No plan", "Plan filed"]
print("\nPIVOT organiser x plan (serious-incident %):\n", pv.round(1).to_string())


# =============================================================================
# STAGE 6 : HYPOTHESIS TESTS
# =============================================================================
section("STAGE 6 : HYPOTHESIS TESTS")
grp = [E.loc[E.event_type == t, "peak_density_ppm2"].values for t in etypes]
Fs, pa = stats.f_oneway(*grp)
print(f"H1 ANOVA density ~ event type: F={Fs:.2f}, p={pa:.2e}, eta^2={eta_squared(grp):.3f}")
print("   Kruskal-Wallis: H=%.1f, p=%.1e" % stats.kruskal(*grp))
ct = pd.crosstab(E.risk_plan_filed, E.serious)
c2, p2, _, _ = stats.chi2_contingency(ct)
rate = E.groupby("risk_plan_filed").serious.mean()
odds = (ct.loc[0, 1] / ct.loc[0, 0]) / (ct.loc[1, 1] / ct.loc[1, 0])
print(f"H2 Chi-square plan x serious = {c2:.2f}, p={p2:.2e}; rate no plan {rate[0]:.3f} vs plan {rate[1]:.3f}; "
      f"odds ratio {odds:.2f}")
rpb, ppb = stats.pointbiserialr(E.serious, E.peak_density_ppm2)
print(f"H3 point-biserial r(serious, density) = {rpb:.3f}, p={ppb:.1e}; entropy cut points {np.round(cuts, 2)} p/m2")
rg = E.dropna(subset=["coordination"])
rgroups = [rg.loc[rg.coordination == c, "response_min"].values for c in coord_levels]
Fr, pr = stats.f_oneway(*rgroups)
print(f"H4 ANOVA response time ~ coordination: F={Fr:.2f}, p={pr:.2e}, eta^2={eta_squared(rgroups):.3f}; "
      f"means {[float(round(g.mean(), 1)) for g in rgroups]} min (Low, Medium, High)")
liab = E[E.serious == 1]
print(f"\nAccountability: of {len(liab)} serious incidents, organiser held liable in "
      f"{liab.organiser_held_liable.fillna(False).mean() * 100:.1f}%; FIR in {liab.fir_registered.fillna(False).mean() * 100:.1f}%")


# =============================================================================
# STAGE 7 : FIGURES
# =============================================================================
section("STAGE 7 : FIGURES")
sh = {"Religious congregation": "Religious\ncongregation", "Temple festival": "Temple\nfestival",
      "Political rally": "Political\nrally", "Concert/celebrity": "Concert", "Sports celebration": "Sports\ncelebration",
      "Station festival surge": "Station\nsurge", "Procession": "Procession"}

# Fig 1 distributions
fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
a = ax[0, 0]
a.hist(E.peak_density_ppm2, bins=40, color=BLUE, edgecolor="white", linewidth=0.4)
for c_ in [2, 4, 6]:
    a.axvline(c_, color=GREY, lw=0.6, ls=":")
a.text(2.05, a.get_ylim()[1] * 0.9, "2 p/m² comfortable limit", fontsize=7, color=GREY)
a.text(4.05, a.get_ylim()[1] * 0.75, "4 p/m² congested", fontsize=7, color=GREY)
a.text(6.05, a.get_ylim()[1] * 0.6, "6+ p/m² crush risk", fontsize=7, color=ACCENT)
a.set(title="Peak crowd density across 1,600 events", xlabel="Persons per m²", ylabel="Events")
a = ax[0, 1]
for k_, (t_, col) in enumerate([(0, BLUE), (1, ACCENT)]):
    xs, ys = ecdf(E.loc[E.serious == t_, "peak_density_ppm2"])
    a.step(xs, ys, where="post", color=col, lw=1.3)
    a.text(xs[int(len(xs) * 0.5)] + 0.15, 0.5 + 0.08 * (1 - k_), "serious incident" if t_ else "no serious incident",
           color=col, fontsize=8)
a.set(title="ECDF of density: events with vs without serious incidents", xlabel="Persons per m²",
      ylabel="Cumulative share")
a = ax[1, 0]
bp = a.boxplot(grp, tick_labels=[sh[t] for t in etypes], patch_artist=True, widths=0.5,
               medianprops=dict(color=ACCENT), flierprops=dict(markersize=2, markeredgecolor=GREY))
for b in bp["boxes"]:
    b.set(facecolor="#dbe7f0", edgecolor=GREY)
a.tick_params(axis="x", labelsize=7)
a.set(title=f"Density by event type (ANOVA F={Fs:.0f}, p<0.001)", ylabel="Persons per m²")
a = ax[1, 1]
vp = a.violinplot([np.log10(E.loc[E.event_type == t, "evac_time_min"].clip(0.5)) for t in etypes], showmedians=True)
for b in vp["bodies"]:
    b.set(facecolor="#dbe7f0", edgecolor=GREY, alpha=1)
vp["cmedians"].set_color(ACCENT)
a.set_xticks(range(1, 8), [sh[t] for t in etypes], fontsize=7)
a.set_yticks([0, 1, 2], ["1", "10", "100"])
a.axhline(np.log10(10), color=ACCENT, lw=0.7, ls=":")
a.text(7.4, np.log10(10) + 0.05, "10 min", color=ACCENT, fontsize=7, ha="right")
a.set(title="Estimated time to clear the peak crowd through exits", ylabel="Minutes (log scale)")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig1_distributions.png"))
plt.close(fig)

# Fig 2 preprocessing
rawE = pd.read_csv(os.path.join(DATA, "events.csv"))
fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
a = ax[0, 0]
ms = (rawE.isna().mean() * 100)
ms = pd.concat([ms, pd.Series({"total_exit_width_m (venues)": V.total_exit_width_m.isna().mean() * 100})])
ms = ms[ms > 0].sort_values()
a.barh(ms.index, ms.values, color=BLUE)
for i_, v in enumerate(ms.values):
    a.text(v + 0.15, i_, f"{v:.1f}%", va="center", fontsize=8)
a.grid(False)
a.set(title="Missing values in raw files", xlabel="% of rows")
a = ax[0, 1]
kk = list(imp_rmse)
a.bar(kk, [imp_rmse[k] / 1000 for k in kk], color=[GREY, GREY, BLUE, ACCENT])
for i_, k in enumerate(kk):
    a.text(i_, imp_rmse[k] / 1000 + 1, f"{imp_rmse[k] / 1000:.1f}k", ha="center", fontsize=8)
a.set(title="Attendance imputation error on masked values", ylabel="RMSE (thousand persons)")
a = ax[1, 0]
pp = rawE.police_per_1000.dropna()
a.scatter(np.arange(len(pp)), pp, s=3, color=GREY)
lo, hi = iqr_fences(pp)
a.axhline(hi, color=ACCENT, lw=1)
a.axhline(pp.mean() + 3 * pp.std(), color=DARK, lw=1, ls="--")
a.set_yscale("log")
a.text(len(pp), hi * 1.15, f"Tukey fence {hi:.1f}", ha="right", color=ACCENT, fontsize=8)
a.text(len(pp), (pp.mean() + 3 * pp.std()) * 1.15, f"Z = 3 at {pp.mean() + 3 * pp.std():.1f}", ha="right", fontsize=8)
a.set(title="Police per 1000: three head-counts typed as ratios",
      xlabel="Event (file order)", ylabel="Police per 1000 (log scale)")
a = ax[1, 1]
o = np.argsort(E.peak_density_ppm2.values, kind="stable")[::6]
a.plot(E.peak_density_ppm2.values[o], ".", ms=3, color=GREY, label="raw")
a.plot(sm.values[o], color=ACCENT, lw=1.5, label="bin means")
a.plot(smb.values[o], color=BLUE, lw=1, ls="--", label="bin boundaries")
a.set(title="Density smoothed by 10 equal-frequency bins", xlabel="Events sorted by density",
      ylabel="Persons per m²")
a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig2_preprocessing.png"))
plt.close(fig)

# Fig 3 reduction
fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
a = ax[0, 0]
a.bar(range(1, len(evr) + 1), evr * 100, color="#dbe7f0", edgecolor=GREY)
a.plot(range(1, len(evr) + 1), np.cumsum(evr) * 100, "o-", color=BLUE, ms=4)
a.axhline(80, color=ACCENT, lw=0.8, ls=":")
a.set(title=f"PCA scree plot ({k80} components reach 80%)", xlabel="Component", ylabel="% variance")
a = ax[0, 1]
for sv, col, lab in [(0, "#c8c8c8", "none"), (1, "#d98c2b", "minor"), (2, BLUE, "serious"), (3, ACCENT, "fatal")]:
    mk = E.incident_severity.values == sv
    a.scatter(pcs[mk, 0], pcs[mk, 1], s=5 + 4 * sv, color=col, alpha=0.7, linewidths=0, label=lab)
a.legend(fontsize=8, title="incident", title_fontsize=8)
a.set(title="Events on the first two principal components", xlabel="PC1", ylabel="PC2")
a = ax[1, 0]
a.plot(tm, gate, color=GREY, lw=0.8, label="raw sensor (256 readings)")
a.plot(tm, recon32, color=ACCENT, lw=1.6, label=f"Haar, 32 coefficients (RMSE {rm32:.2f})")
a.axhline(4, color=DARK, lw=0.7, ls=":")
a.text(2, 4.1, "4 p/m² alert line", fontsize=7)
a.set(title="Main-gate density during a festival: wavelet compression", xlabel="Minute", ylabel="Persons per m²")
a.legend(fontsize=8, loc="upper left")
a = ax[1, 1]
for c_ in range(bk):
    s_ = E[E.cluster == c_]
    a.scatter(s_.accountability_index + np.random.uniform(-0.1, 0.1, len(s_)), s_.peak_density_ppm2, s=5,
              color=PALETTE[c_], alpha=0.6, label=f"Cluster {c_}: {s_.serious.mean() * 100:.0f}% serious")
a.set(title=f"k-Means risk profiles (k={bk})", xlabel="Organiser accountability index (0-10)",
      ylabel="Peak density (p/m²)")
a.legend(fontsize=7, markerscale=2, loc="center right", frameon=True, facecolor="white", edgecolor="#dddddd")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig3_reduction.png"))
plt.close(fig)

# Fig 4 correlation + ANOVA
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
cc = ["peak_density_ppm2", "evac_time_min", "overshoot_ratio", "police_per_1000", "stewards_per_1000",
      "cctv_cameras", "accountability_index", "risk_plan_filed", "serious"]
cm = E[cc].corr()
lb = ["Density", "Evac time", "Overshoot", "Police", "Stewards", "CCTV", "Accountability", "Risk plan", "Serious"]
a = ax[0]
a.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
a.set_xticks(range(len(cc)), lb, rotation=45, ha="right")
a.set_yticks(range(len(cc)), lb)
for i_ in range(len(cc)):
    for j_ in range(len(cc)):
        a.text(j_, i_, f"{cm.iloc[i_, j_]:.2f}", ha="center", va="center", fontsize=6.5,
               color="white" if abs(cm.iloc[i_, j_]) > 0.5 else DARK)
a.grid(False)
a.set_title("Pearson correlation matrix")
a = ax[1]
mn = [g.mean() for g in rgroups]
ci = [1.96 * g.std(ddof=1) / np.sqrt(len(g)) for g in rgroups]
a.errorbar(range(3), mn, yerr=ci, fmt="o", color=BLUE, ecolor=GREY, capsize=3)
for i_, (m_, n_) in enumerate(zip(mn, [len(g) for g in rgroups])):
    a.text(i_ + 0.08, m_, f"{m_:.1f} min (n={n_})", fontsize=8, va="center")
a.set_xticks(range(3), ["Low", "Medium", "High"])
a.set_xlim(-0.4, 2.8)
a.set(title=f"First ambulance time by coordination (F={Fr:.1f}, p<0.001)", xlabel="Inter-agency coordination",
      ylabel="Minutes (mean, 95% CI)")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig4_correlation_anova.png"))
plt.close(fig)

# Fig 5 executive dashboard
fig = plt.figure(figsize=(14, 8.8))
gs = GridSpec(3, 4, figure=fig, height_ratios=[0.22, 1, 1], hspace=0.42, wspace=0.38)
kpis = [(f"{len(E):,}", "events analysed\n(2015-2025, 12 states)"),
        (f"{E.serious.mean() * 100:.1f}%", "had a serious crush\nor stampede incident"),
        (f"{(1 - E.risk_plan_filed.mean()) * 100:.0f}%", "went ahead without a\nfiled crowd-risk plan"),
        (f"{odds:.1f}x", "odds of a serious incident\nwithout a plan")]
for i_, (big, small) in enumerate(kpis):
    a = fig.add_subplot(gs[0, i_])
    a.axis("off")
    a.text(0, 1.0, big, va="top", fontsize=26, fontweight="bold", color=ACCENT if i_ == 3 else DARK)
    a.text(0, 0.38, small, fontsize=9, color=GREY, va="top")
a = fig.add_subplot(gs[1, :2])
labs = [f"{iv.left:.1f}–{iv.right:.1f}".replace("-inf", "0").replace("inf", "max") for iv in dens_tab.index]
cols_ = [GREY] * (len(dens_tab) - 1) + [ACCENT]
a.bar(range(len(dens_tab)), dens_tab["mean"] * 100, color=cols_, width=0.6)
for i_, (r_, n_) in enumerate(zip(dens_tab["mean"], dens_tab["count"])):
    a.text(i_, r_ * 100 + 1, f"{r_ * 100:.0f}%\n(n={n_})", ha="center", fontsize=8)
a.set_xticks(range(len(dens_tab)), labs)
a.set(xlabel="Peak density band, persons per m² (cut points chosen by information gain)",
      ylabel="% events with serious incident", title="Risk climbs steeply past the density threshold")
a.set_ylim(0, dens_tab["mean"].max() * 118)

a = fig.add_subplot(gs[1, 2:])
pvt = pv.sort_values("No plan")
yy = np.arange(len(pvt))
a.hlines(yy, pvt["Plan filed"], pvt["No plan"], color="#cccccc", lw=2)
a.plot(pvt["No plan"], yy, "o", color=ACCENT, label="no risk plan")
a.plot(pvt["Plan filed"], yy, "o", color=BLUE, label="risk plan filed")
a.set_yticks(yy, pvt.index)
a.grid(axis="x", color="#eeeeee")
a.grid(axis="y", visible=False)
a.legend(fontsize=8, loc="lower right")
a.set(xlabel="% events with serious incident", title="Organiser accountability: plan vs no plan (OLAP pivot)")
a = fig.add_subplot(gs[2, :2])
b_ = a.boxplot(rgroups, tick_labels=["Low", "Medium", "High"], patch_artist=True, widths=0.45,
               medianprops=dict(color=ACCENT), flierprops=dict(markersize=2, markeredgecolor=GREY))
for b in b_["boxes"]:
    b.set(facecolor="#dbe7f0", edgecolor=GREY)
a.set(xlabel="Inter-agency coordination (from incident reports)", ylabel="Minutes to first ambulance",
      title="Coordination cuts emergency response time")
a = fig.add_subplot(gs[2, 2:])
a.plot(tm, gate, color="#cfcfcf", lw=0.8)
a.plot(tm, recon32, color=BLUE, lw=1.5)
a.fill_between(tm, 4, recon32, where=recon32 > 4, color=ACCENT, alpha=0.35)
a.axhline(4, color=ACCENT, lw=0.7, ls=":")
if len(over5_rec):
    a.annotate(f"alert from minute {over5_rec.min()}", (over5_rec.min(), 4), xytext=(max(5, over5_rec.min() - 140), 5.0),
               fontsize=8, color=ACCENT, arrowprops=dict(arrowstyle="->", color=ACCENT, lw=0.7))
a.set(xlabel="Minute of event", ylabel="Persons per m²", title="Live gate monitoring (Haar-smoothed sensor)")
fig.suptitle("Crowd Safety: Executive Dashboard (synthetic data, seed 12413028)", fontsize=13,
             fontweight="bold", x=0.01, ha="left", y=0.955)
fig.savefig(os.path.join(FIG, "fig5_executive_dashboard.png"), bbox_inches="tight")
plt.close(fig)

E.to_csv(os.path.join(DATA, "integrated_events_clean.csv"), index=False)
print("Saved figures:", sorted(os.listdir(FIG)))
print("Done.")
