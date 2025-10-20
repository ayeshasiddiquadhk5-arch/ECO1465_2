#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from pathlib import Path
import matplotlib.pyplot as plt
get_ipython().system('pip install linearmodels')
from linearmodels.panel import PanelOLS
import statsmodels.api as sm


# In[2]:


CSV_PATH = "brazil_municp_data.csv"   
# ------------------- load -------------------
df = pd.read_csv(CSV_PATH)


# In[12]:


# HAZARD TABLE 
CSV_PATH = "brazil_municp_data.csv"  
OUT_DIR  = Path("outputs_hazard_discrete")
OUT_DIR.mkdir(exist_ok=True)

BASELINE_YEAR = 1998
START_SAMPLE  = 1999 

# ------------------- load -------------------
df = pd.read_csv(CSV_PATH)
if "id_city" in df.columns and "muni_id" not in df.columns:
    df = df.rename(columns={"id_city":"muni_id"})
df = df.dropna(subset=["muni_id","year"]).copy()
df["muni_id"] = df["muni_id"].astype(int)
df["year"]    = df["year"].astype(int)

# ------------------- application year -------------------
if "apply_year" not in df.columns:
    if "pmat_apply" in df.columns:
        app = df.dropna(subset=["pmat_apply"]).groupby("muni_id")["pmat_apply"].min().rename("apply_year")
    elif ("pmat" in df.columns) or ("pmat_status" in df.columns):
        pcol = "pmat" if "pmat" in df.columns else "pmat_status"
        app  = df.loc[df[pcol]==1].groupby("muni_id")["year"].min().rename("apply_year")
    else:
        raise ValueError("Need 'apply_year' or 'pmat_apply' or 'pmat/pmat_status'.")
    df = df.merge(app, on="muni_id", how="left")

# ------------------- risk set (person-year) -------------------
risk = df.copy()
risk = risk[risk["year"] >= START_SAMPLE].copy()
risk["event"] = (risk["year"] == risk["apply_year"]).astype(int)
risk = risk[(risk["year"] <= risk["apply_year"]) | (risk["apply_year"].isna())].copy()

# ------------------- baseline covariates  -------------------
b98  = df[df["year"] == BASELINE_YEAR]
bmin = df.sort_values(["muni_id","year"]).groupby("muni_id", as_index=False).first()
b = pd.concat([b98, bmin]).drop_duplicates(subset=["muni_id"], keep="first")

# Map columns to names 
bcov = b[["muni_id"]].copy()

# GDP / income per capita
if "Lggdp_pc_r" in b:      bcov["log_gdp_pc"] = b["Lggdp_pc_r"]
elif "gdp_pc_r_98" in b:   bcov["log_gdp_pc"] = np.log(b["gdp_pc_r_98"].replace(0, np.nan))
elif "gdp_pc_r" in b:      bcov["log_gdp_pc"] = np.log(b["gdp_pc_r"].replace(0, np.nan))
if "inc_pc" in b:          bcov["log_inc_pc"] = np.log(b["inc_pc"].replace(0, np.nan))

# Population
if "Lgpop" in b:           bcov["log_pop"] = b["Lgpop"]
elif "pop_98" in b:        bcov["log_pop"] = np.log(b["pop_98"].replace(0, np.nan))
elif "pop" in b:           bcov["log_pop"] = np.log(b["pop"].replace(0, np.nan))

# Sector shares / urbanization
if "serv_gdp_98" in b:     bcov["serv_gdp"] = b["serv_gdp_98"]
elif "serv_gdp" in b:      bcov["serv_gdp"] = b["serv_gdp"]
if "agr_gdp" in b:         bcov["agr_gdp"]  = b["agr_gdp"]
if "urb" in b:             bcov["urban_share"] = b["urb"]

# Baseline taxes per capita (log)
if "Lgtax_pc_r" in b:      bcov["log_tax_pc"] = b["Lgtax_pc_r"]
elif "tax_pc_r_98" in b:   bcov["log_tax_pc"] = np.log((b["tax_pc_r_98"].abs() + 1e-6))
elif "tax_pc_r" in b:      bcov["log_tax_pc"] = np.log((b["tax_pc_r"].abs() + 1e-6))

# Distance / politics / inequality 
if "dist_pmat_10" in b:    bcov["dist_pmat"]     = b["dist_pmat_10"]
if "gini" in b:            bcov["inequality"]    = b["gini"]
if "second_term" in b:     bcov["second_term"]   = b["second_term"]
if "mayor_yschool" in b:   bcov["mayor_yschool"] = b["mayor_yschool"]
if "herf" in b:            bcov["herf"]          = b["herf"]

# Pre-1996–98 growth 
if "gtax_pc_r96_98" in b:  bcov["d_tax_9698"] = b["gtax_pc_r96_98"]
if "gpop96_98" in b:       bcov["d_pop_9698"] = b["gpop96_98"]
if "ggdp_pc_r96_98" in b:  bcov["d_gdp_9698"] = b["ggdp_pc_r96_98"]

# Merge into risk set
risk = risk.merge(bcov, on="muni_id", how="left")

# Time & year FE
risk["time"] = risk["year"] - BASELINE_YEAR

# ------------------- build covariate blocks (only those that actually exist *after merge*) -------------------
def have(cols): return [c for c in cols if c in risk.columns]

base_covs = have(["log_gdp_pc","log_inc_pc","serv_gdp","agr_gdp","log_pop","urban_share","log_tax_pc","time"])
pol_covs  = have(["inequality","second_term","mayor_yschool","herf"])
dist_covs = have(["dist_pmat"])
grow_covs = have(["d_tax_9698","d_pop_9698","d_gdp_9698"])

# Sanity print
print("Base covs used:", base_covs)
print("Pol covs used :", pol_covs)
print("Dist covs used:", dist_covs)
print("Growth covs   :", grow_covs)

# ------------------- formulas (columns) -------------------
formulas = []
if base_covs:
    formulas.append("event ~ " + " + ".join(base_covs) + " + C(year)")
if base_covs and pol_covs:
    formulas.append("event ~ " + " + ".join(base_covs + pol_covs) + " + C(year)")
if base_covs and dist_covs:
    formulas.append("event ~ " + " + ".join(base_covs + dist_covs) + " + C(year)")
if base_covs and (pol_covs or dist_covs or grow_covs):
    formulas.append("event ~ " + " + ".join(base_covs + pol_covs + dist_covs + grow_covs) + " + C(year)")

if not formulas:
    raise ValueError("No usable regressors after merge. Check which baseline variables exist.")

# ------------------- cleaned modeling frame -------------------
needed_cols = set(["event","muni_id","year"] + base_covs + pol_covs + dist_covs + grow_covs)
risk_clean = risk.loc[:, list(needed_cols)].dropna().copy()

print(f"Risk-set rows (nobs): {len(risk_clean):,} | Municipalities: {risk_clean['muni_id'].nunique():,}")
print("Years:", int(risk_clean['year'].min()), "to", int(risk_clean['year'].max()))

# ------------------- estimation (cloglog with clustered SEs) -------------------
results = []
for f in formulas:
    m = smf.glm(
        formula=f,
        data=risk_clean,
        family=sm.families.Binomial(link=sm.families.links.cloglog())
    )
    r = m.fit(cov_type="cluster", cov_kwds={"groups": risk_clean["muni_id"]})
    results.append(r)

# ------------------- tidy table and save -------------------
def tidy(res):
    out = pd.DataFrame({"coef": res.params, "se": res.bse, "p": res.pvalues})
    if "Intercept" in out.index:
        inter = out.loc[["Intercept"]]
        out = out.drop(index=["Intercept"])
        out = pd.concat([out, inter])
    return out

all_rows = sorted(set().union(*[set(tidy(r).index) for r in results]))
table = pd.DataFrame(index=all_rows)
for j, r in enumerate(results, start=1):
    tr = tidy(r)
    table[f"({j}) coef"] = tr["coef"]
    table[f"({j}) se"]   = tr["se"]

footer = pd.DataFrame({
    "row": ["Observations","Municipalities"],
    **{f"({j}) coef": [int(r.nobs), risk_clean["muni_id"].nunique()] for j, r in enumerate(results, start=1)}
}).set_index("row")

final = pd.concat([table, footer])
out_csv = OUT_DIR / "Table_DiscreteHazard_ProbabilityOfApplying_FINAL.csv"
final.to_csv(out_csv)
print(f"Saved: {out_csv}")


# In[13]:


#EVENT STUDY 
CSV_PATH = "brazil_municp_data.csv"      
OUT_DIR  = Path("outputs_eventstudy")
OUT_DIR.mkdir(exist_ok=True)

# Event-time window
LEADS = 5   # years before start to show (e.g., -5, -4, …, -1)
LAGS  = 7   # years after start to show (e.g., 0, 1, …, +7)
BASE  = -1  # omitted/normalization period

# Which outcomes to plot (only those present & with variation will be estimated)
OUTCOMES = [
    "school_quality_mncp",   # school quality index (PCA)
    "nbclas_pc_mncp",        # number of classes per capita
    "estab_pc_mncp",         # establishments per capita (if varies)
    "exp_pc_r",              # total expenditure per capita (real)
    "tax_pc_r",              # tax revenue per capita (real)
    "fpm_pc_r",              # federal transfers per capita (real)
    "gdp_pc_r",              # GDP per capita (real)
]

# Optional baseline controls (leave [] for a pure event study)
EXTRA_CONTROLS = []  # e.g., ["Lgpop", "Lggdp_pc_r", "Lgtax_pc_r", "urb"]

# Panel layout for the multi-plot figure (auto-expands if needed)
N_ROWS, N_COLS = 2, 4
FIGSIZE = (12, 6.8)
DPI = 250

# Pretty titles for panels
VAR_LABELS = {
    "school_quality_mncp": "School Quality Index",
    "nbclas_pc_mncp": "Classes per Capita",
    "estab_pc_mncp": "Education Establishments per Capita",
    "exp_pc_r": "Total Expenditure per Capita (Real)",
    "tax_pc_r": "Tax Revenue per Capita (Real)",
    "fpm_pc_r": "Federal Transfers per Capita (Real)",
    "gdp_pc_r": "Municipal GDP per Capita (Real)",
}

# ------------------ HELPERS ------------------

def build_start_year(df: pd.DataFrame) -> pd.Series:
    """
    Uses 'pmat_start' if available; else infers first year with pmat==1.
    Returns Series 'start_year' indexed by muni_id.
    """
    if "pmat_start" in df.columns and df["pmat_start"].notna().any():
        sy = df.dropna(subset=["pmat_start"]).groupby("muni_id")["pmat_start"].min()
        return sy.rename("start_year")
    if "pmat" in df.columns:
        started = df.loc[df["pmat"] == 1, ["muni_id", "year"]]
        if not started.empty:
            sy = started.groupby("muni_id")["year"].min()
            return sy.rename("start_year")
    raise ValueError("Need 'pmat_start' or a binary 'pmat' to infer start year.")

def make_event_dummies(panel: pd.DataFrame, leads: int, lags: int, base: int) -> pd.DataFrame:
    """
    Create event-time dummy columns: evt_-5, …, evt_-2, evt_p0, evt_p1, …, evt_p7.
    (evt_pX uses 'p' for positive to make valid column names.)
    """
    clipped = panel["event_time"].clip(lower=-leads, upper=lags)
    panel = panel.assign(event_time_win=clipped)
    for k in range(-leads, lags + 1):
        if k == base:
            continue
        name = f"evt_{k:+d}".replace("+", "p")  # evt_p1, evt_-2
        panel[name] = (panel["event_time_win"] == k).astype(int)
    return panel

def has_within_variation(df: pd.DataFrame, var: str) -> bool:
    """Return True if variable varies within municipality over time."""
    nunique_by_muni = df.groupby("muni_id")[var].nunique(dropna=True)
    return (nunique_by_muni > 1).any()

def estimate_event_study(df: pd.DataFrame, outcome: str,
                         leads: int, lags: int, base: int,
                         controls: list[str] | None = None) -> pd.DataFrame:
    """
    TWFE event study with clustered SEs at municipality level.
    Returns tidy DataFrame with columns: k, coef, se, lo, hi.
    """
    controls = controls or []
    panel = make_event_dummies(df.copy(), leads, lags, base)
    evt_cols = [c for c in panel.columns if c.startswith("evt_")]
    use_controls = [c for c in controls if c in panel.columns]
    Xcols = evt_cols + use_controls

    use = panel.dropna(subset=[outcome, "muni_id", "year"]).copy()
    use = use.set_index(["muni_id", "year"]).sort_index()
    exog = sm.add_constant(use[Xcols], has_constant="add")

    mod = PanelOLS(
        dependent=use[outcome],
        exog=exog,
        entity_effects=True,
        time_effects=True
    )
    res = mod.fit(cov_type="clustered", cluster_entity=True)

    # collect coefficients only for event terms
    coefs = res.params.rename("coef").to_frame()
    ses   = res.std_errors.rename("se")
    out   = coefs.join(ses)
    out["term"] = out.index
    out_evt = out.loc[out["term"].isin(evt_cols)].copy()

    # map evt_p1 -> +1, evt_-2 -> -2
    def parse_k(s):
        s = s.replace("evt_", "")
        return int(s.replace("p", "+"))
    out_evt["k"] = out_evt["term"].map(parse_k)
    out_evt = out_evt.sort_values("k")
    out_evt["lo"] = out_evt["coef"] - 1.96 * out_evt["se"]
    out_evt["hi"] = out_evt["coef"] + 1.96 * out_evt["se"]
    return out_evt

# ------------------ MAIN ------------------

def main():
    # Load data
    df = pd.read_csv(CSV_PATH)

    # Make sure the identifiers exist
    if "muni_id" not in df.columns and "id_city" in df.columns:
        df = df.rename(columns={"id_city": "muni_id"})
    if "muni_id" not in df.columns or "year" not in df.columns:
        raise ValueError("CSV must contain 'muni_id' and 'year' columns.")

    df = df.dropna(subset=["muni_id", "year"]).copy()
    df["muni_id"] = df["muni_id"].astype(int)
    df["year"]    = df["year"].astype(int)

    # Start year & event time
    start_year = build_start_year(df)
    df = df.merge(start_year, on="muni_id", how="left")
    df["event_time"] = df["year"] - df["start_year"]

    # Use only outcomes that exist
    available = [y for y in OUTCOMES if y in df.columns]
    if not available:
        raise ValueError("None of the OUTCOMES are present in the CSV.")

    # Filter out outcomes with no within-municipality variation (to avoid flat lines due to data)
    outcomes = []
    dropped  = []
    for y in available:
        if has_within_variation(df, y):
            outcomes.append(y)
        else:
            dropped.append(y)

    if dropped:
        print("Skipped (no within-municipality variation):", ", ".join(dropped))
    if not outcomes:
        raise ValueError("No outcome has within-municipality variation. Check your data.")

    # Estimate and save single-outcome plots
    results = {}
    union_lo, union_hi = np.inf, -np.inf

    for y in outcomes:
        est = estimate_event_study(df, y, LEADS, LAGS, BASE, EXTRA_CONTROLS)
        results[y] = est
        est.to_csv(OUT_DIR / f"eventstudy_{y}.csv", index=False)

        # expand y-limits for common panel
        union_lo = min(union_lo, est["lo"].min())
        union_hi = max(union_hi, est["hi"].max())

        # single figure
        plt.figure(figsize=(8, 5))
        plt.axhline(0.0, linewidth=1)
        plt.axvline(-1, linestyle="--", linewidth=1)
        plt.plot(est["k"], est["coef"], marker="o")
        plt.fill_between(est["k"], est["lo"], est["hi"], alpha=0.2, step="mid")
        plt.xlabel("Years relative to PMAT start")
        plt.ylabel(f"Effect on {VAR_LABELS.get(y, y)}")
        plt.title(f"Event-study: {VAR_LABELS.get(y, y)}")
        plt.tight_layout()
        plt.savefig(OUT_DIR / f"eventstudy_{y}.png", dpi=DPI)
        plt.savefig(OUT_DIR / f"eventstudy_{y}.pdf")
        plt.close()

    # Build multi-panel figure
    n = len(outcomes)
    rows, cols = N_ROWS, N_COLS
    # auto expand grid if needed
    while rows * cols < n:
        cols += 1

    fig, axes = plt.subplots(rows, cols, figsize=FIGSIZE, squeeze=False)
    axlist = axes.ravel()

    # sensible ylim across panels
    y_min = union_lo
    y_max = union_hi

    for i, y in enumerate(outcomes):
        est = results[y]
        ax = axlist[i]
        ax.axhline(0.0, linewidth=1)
        ax.axvline(-1, linestyle="--", linewidth=1)
        ax.plot(est["k"], est["coef"], marker="o")
        ax.fill_between(est["k"], est["lo"], est["hi"], alpha=0.2, step="mid")
        ax.set_title(VAR_LABELS.get(y, y), fontsize=10)
        ax.set_ylim(y_min, y_max)
        ax.set_xticks(range(-LEADS, LAGS + 1))

    # Hide any unused axes
    for j in range(i + 1, rows * cols):
        fig.delaxes(axlist[j])

    fig.suptitle("Event-study: Outcomes in PMAT vs. non-PMAT municipalities", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    panel_png = OUT_DIR / "eventstudy_panel.png"
    panel_pdf = OUT_DIR / "eventstudy_panel.pdf"
    fig.savefig(panel_png, dpi=DPI)
    fig.savefig(panel_pdf)
    print(f"Saved multi-panel figure to:\n  {panel_png}\n  {panel_pdf}")

if __name__ == "__main__":
    main()


# In[8]:


# gadenne_fig3_eventstudy_tax.py
# Recreate Gadenne (2017) Figure 3 for tax revenue per capita

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from linearmodels.panel import PanelOLS
import statsmodels.api as sm

# ----------------- CONFIG -----------------
CSV_PATH = "brazil_municp_data.csv"   # adjust if needed
OUT_DIR  = Path("outputs_gadenne_fig3"); OUT_DIR.mkdir(exist_ok=True)

OUTCOME = "tax_pc_r"   # tax revenue per capita (real)
LEADS, LAGS, BASE = 5, 5, -1  # j window and baseline
FE_MUNI, FE_YEAR = "muni_id", "year"   # will auto-rename from id_city if needed
DPI = 300
# -----------------------------------------

def load_and_prepare():
    df = pd.read_csv(CSV_PATH)
    # normalize id column name
    if FE_MUNI not in df.columns:
        if "id_city" in df.columns:
            df = df.rename(columns={"id_city": FE_MUNI})
        else:
            raise ValueError("Need a municipality id column ('muni_id' or 'id_city').")
    # ensure ints
    df[FE_MUNI] = df[FE_MUNI].astype(int)
    df[FE_YEAR] = df[FE_YEAR].astype(int)

    # derive PMAT start year if needed
    if "pmat_start" in df.columns and df["pmat_start"].notna().any():
        start_year = df.dropna(subset=["pmat_start"]).groupby(FE_MUNI)["pmat_start"].min()
    elif "pmat" in df.columns:
        start_year = df.loc[df["pmat"]==1, [FE_MUNI, FE_YEAR]].groupby(FE_MUNI)[FE_YEAR].min()
    else:
        raise ValueError("Need 'pmat_start' or binary 'pmat' to infer adoption year.")

    df = df.merge(start_year.rename("start_year"), on=FE_MUNI, how="left")
    df["event_time"] = df[FE_YEAR] - df["start_year"]  # j = year - start
    return df

def make_event_dummies(df, leads, lags, base):
    df = df.copy()
    df["event_time_win"] = df["event_time"].clip(lower=-leads, upper=lags)
    for k in range(-leads, lags+1):
        if k == base: 
            continue
        name = f"evt_{k:+d}".replace("+","p")  # evt_-2, evt_p1, ...
        df[name] = (df["event_time_win"] == k).astype(int)
    return df

def estimate_event_study(df, outcome, leads, lags, base):
    # build event dummies
    df = make_event_dummies(df, leads, lags, base)
    evt_cols = [c for c in df.columns if c.startswith("evt_")]

    # drop missing outcome, at least to keep model well-defined
    use = df.dropna(subset=[outcome, FE_MUNI, FE_YEAR]).copy()
    use = use.set_index([FE_MUNI, FE_YEAR]).sort_index()

    # add constant; FE handled by PanelOLS
    X = sm.add_constant(use[evt_cols], has_constant="add")

    mod = PanelOLS(
        dependent = use[outcome],
        exog      = X,
        entity_effects = True,
        time_effects   = True
    )
    res = mod.fit(cov_type="clustered", cluster_entity=True)

    # collect only event terms
    coefs = res.params.rename("coef").to_frame()
    ses   = res.std_errors.rename("se")
    tab   = coefs.join(ses)
    tab["term"] = tab.index
    tab = tab.loc[tab["term"].isin(evt_cols)].copy()

    def parse_k(s):
        s = s.replace("evt_","")
        return int(s.replace("p","+"))
    tab["k"] = tab["term"].map(parse_k)
    tab = tab.sort_values("k")
    tab["lo"] = tab["coef"] - 1.96*tab["se"]
    tab["hi"] = tab["coef"] + 1.96*tab["se"]
    return tab

def plot_two_panels(est_all, est_wait2, savepath):
    fig, axes = plt.subplots(2, 1, figsize=(6.0, 7.0), sharex=True)

    for ax, est, title in [
        (axes[0], est_all,  "Panel A. Regression estimates: All municipalities"),
        (axes[1], est_wait2,"Panel B. Regression estimates: Municipalities that waited two years")
    ]:
        ax.axhline(0, color="black", linewidth=0.8)
        ax.axvline(-1, color="black", linewidth=1.0)  # vertical at baseline
        # point estimates
        ax.plot(est["k"], est["coef"], color="black", marker="o", linewidth=1.6)
        # 95% CI (dashed top and bottom to mimic style)
        ax.plot(est["k"], est["hi"], color="black", linestyle="--", linewidth=1.0)
        ax.plot(est["k"], est["lo"], color="black", linestyle="--", linewidth=1.0)
        ax.set_xlim([-LEADS, LAGS])
        ax.set_ylim([min(est["lo"].min(), -10), max(est["hi"].max(), 25)])
        ax.set_ylabel("Estimates")
        ax.set_title(title, fontsize=11, loc="left")

    axes[1].set_xlabel("Time (j)")
    # ticks at -5..+5
    axes[1].set_xticks(list(range(-LEADS, LAGS+1)))

    fig.suptitle("Evolution of Municipal Tax Revenues in PMAT vs. Non-PMAT Municipalities",
                 fontsize=12, y=0.97)
    fig.tight_layout(rect=[0,0,1,0.95])
    fig.savefig(savepath, dpi=DPI)
    print(f"Saved: {savepath}")

def main():
    df = load_and_prepare()

    # -------- Panel A: ALL MUNICIPALITIES --------
    est_all = estimate_event_study(df, OUTCOME, LEADS, LAGS, BASE)
    est_all.to_csv(OUT_DIR / "fig3_tax_all.csv", index=False)

    # -------- Panel B: municipalities that waited two years --------
    # Your data has a 'wait' column; keep munis with wait == 2
    if "wait" not in df.columns:
        raise ValueError("Expected a 'wait' column (years between application and start).")
    muni_wait2 = df.loc[df["wait"] == 2, FE_MUNI].unique()
    df_wait2 = df[df[FE_MUNI].isin(muni_wait2)].copy()

    est_wait2 = estimate_event_study(df_wait2, OUTCOME, LEADS, LAGS, BASE)
    est_wait2.to_csv(OUT_DIR / "fig3_tax_wait2.csv", index=False)

    # -------- Plot like Gadenne's Figure 3 --------
    plot_two_panels(est_all, est_wait2, OUT_DIR / "gadenne_fig3_tax.png")

if __name__ == "__main__":
    main()


# In[9]:


# gadenne_fig4_eventstudy_classes.py
# Recreate Gadenne (2017) Figure 4: Education infrastructure (quantity)
# DV: nbclas_pc_mncp  (number of classrooms in municipal schools per capita)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from linearmodels.panel import PanelOLS
import statsmodels.api as sm

# ----------------- CONFIG -----------------
CSV_PATH = "brazil_municp_data.csv"           # set path if different
OUT_DIR  = Path("outputs_gadenne_fig4"); OUT_DIR.mkdir(exist_ok=True)

OUTCOME = "nbclas_pc_mncp"                    # quantity measure
LEADS, LAGS, BASE = 5, 5, -1                  # j window and baseline
FE_MUNI, FE_YEAR = "muni_id", "year"          # will auto-rename from id_city if needed
DPI = 300
# ------------------------------------------

def load_and_prepare():
    df = pd.read_csv(CSV_PATH)
    # normalize id column
    if FE_MUNI not in df.columns:
        if "id_city" in df.columns:
            df = df.rename(columns={"id_city": FE_MUNI})
        else:
            raise ValueError("Need a municipality id column ('muni_id' or 'id_city').")
    df[FE_MUNI] = df[FE_MUNI].astype(int)
    df[FE_YEAR] = df[FE_YEAR].astype(int)

    # start year for PMAT
    if "pmat_start" in df.columns and df["pmat_start"].notna().any():
        start_year = df.dropna(subset=["pmat_start"]).groupby(FE_MUNI)["pmat_start"].min()
    elif "pmat" in df.columns:
        start_year = df.loc[df["pmat"] == 1, [FE_MUNI, FE_YEAR]].groupby(FE_MUNI)[FE_YEAR].min()
    else:
        raise ValueError("Need 'pmat_start' or binary 'pmat' to infer adoption year.")

    df = df.merge(start_year.rename("start_year"), on=FE_MUNI, how="left")
    df["event_time"] = df[FE_YEAR] - df["start_year"]  # j = year - start
    return df

def make_event_dummies(df, leads, lags, base):
    df = df.copy()
    df["event_time_win"] = df["event_time"].clip(lower=-leads, upper=lags)
    for k in range(-leads, lags + 1):
        if k == base:
            continue
        name = f"evt_{k:+d}".replace("+", "p")  # evt_-2, evt_p1, ...
        df[name] = (df["event_time_win"] == k).astype(int)
    return df

def estimate_event_study(df, outcome, leads, lags, base):
    df = make_event_dummies(df, leads, lags, base)
    evt_cols = [c for c in df.columns if c.startswith("evt_")]

    use = df.dropna(subset=[outcome, FE_MUNI, FE_YEAR]).copy()
    use = use.set_index([FE_MUNI, FE_YEAR]).sort_index()

    exog = sm.add_constant(use[evt_cols], has_constant="add")
    mod = PanelOLS(
        dependent=use[outcome],
        exog=exog,
        entity_effects=True,
        time_effects=True
    )
    res = mod.fit(cov_type="clustered", cluster_entity=True)

    # tidy only event terms
    coefs = res.params.rename("coef").to_frame()
    ses   = res.std_errors.rename("se")
    tab   = coefs.join(ses)
    tab["term"] = tab.index
    tab = tab.loc[tab["term"].isin(evt_cols)].copy()

    def parse_k(s):
        s = s.replace("evt_", "")
        return int(s.replace("p", "+"))
    tab["k"] = tab["term"].map(parse_k)
    tab = tab.sort_values("k")
    tab["lo"] = tab["coef"] - 1.96 * tab["se"]
    tab["hi"] = tab["coef"] + 1.96 * tab["se"]
    return tab

def plot_two_panels(est_all, est_wait2, savepath):
    fig, axes = plt.subplots(2, 1, figsize=(6.0, 7.0), sharex=True)

    for ax, est, title in [
        (axes[0], est_all,  "Panel A. Regression estimates: All municipalities"),
        (axes[1], est_wait2,"Panel B. Regression estimates: Municipalities that waited two years")
    ]:
        ax.axhline(0, color="black", linewidth=0.8)
        ax.axvline(-1, color="black", linewidth=1.0)  # baseline j=-1
        ax.plot(est["k"], est["coef"], color="black", marker="o", linewidth=1.6)
        ax.plot(est["k"], est["hi"],  color="black", linestyle="--", linewidth=1.0)
        ax.plot(est["k"], est["lo"],  color="black", linestyle="--", linewidth=1.0)
        ax.set_xlim([-LEADS, LAGS])
        # choose mild y-range (classrooms per capita changes are small)
        ymin = min(-0.6, est["lo"].min())
        ymax = max( 1.8, est["hi"].max())
        ax.set_ylim([ymin, ymax])
        ax.set_ylabel("Estimates")
        ax.set_title(title, fontsize=11, loc="left")

    axes[1].set_xlabel("Time (j)")
    axes[1].set_xticks(list(range(-LEADS, LAGS + 1)))

    fig.suptitle("Evolution of Municipal Education Infrastructure (quantity)\n in PMAT vs. Non-PMAT Municipalities",
                 fontsize=12, y=0.97)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(savepath, dpi=DPI)
    print(f"Saved: {savepath}")

def main():
    df = load_and_prepare()

    # -------- Panel A: ALL MUNICIPALITIES --------
    est_all = estimate_event_study(df, OUTCOME, LEADS, LAGS, BASE)
    est_all.to_csv(OUT_DIR / "fig4_classes_all.csv", index=False)

    # -------- Panel B: municipalities that waited two years --------
    if "wait" not in df.columns:
        raise ValueError("Expected a 'wait' column (years between application and start).")
    muni_wait2 = df.loc[df["wait"] == 2, FE_MUNI].unique()
    df_wait2 = df[df[FE_MUNI].isin(muni_wait2)].copy()

    est_wait2 = estimate_event_study(df_wait2, OUTCOME, LEADS, LAGS, BASE)
    est_wait2.to_csv(OUT_DIR / "fig4_classes_wait2.csv", index=False)

    # -------- Plot like Gadenne's Figure 4 --------
    plot_two_panels(est_all, est_wait2, OUT_DIR / "gadenne_fig4_classes.png")

if __name__ == "__main__":
    main()


# In[10]:


# gadenne_fig5_eventstudy_schoolquality.py
# Replicates Gadenne (2017) Figure 5: Municipal Education Infrastructure (quality)
# DV: school_quality_mncp  (index of school quality in municipal schools)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from linearmodels.panel import PanelOLS
import statsmodels.api as sm

# ---------------- CONFIG -----------------
CSV_PATH = "brazil_municp_data.csv"   # replace if different
OUT_DIR  = Path("outputs_gadenne_fig5"); OUT_DIR.mkdir(exist_ok=True)
OUTCOME  = "school_quality_mncp"      # dependent variable
LEADS, LAGS, BASE = 5, 5, -1
FE_MUNI, FE_YEAR = "muni_id", "year"
DPI = 300
# ----------------------------------------

def load_and_prepare():
    df = pd.read_csv(CSV_PATH)
    if FE_MUNI not in df.columns:
        if "id_city" in df.columns:
            df = df.rename(columns={"id_city": FE_MUNI})
        else:
            raise ValueError("Need a municipality id column ('muni_id' or 'id_city').")
    df[FE_MUNI] = df[FE_MUNI].astype(int)
    df[FE_YEAR] = df[FE_YEAR].astype(int)

    if "pmat_start" in df.columns and df["pmat_start"].notna().any():
        start_year = df.dropna(subset=["pmat_start"]).groupby(FE_MUNI)["pmat_start"].min()
    elif "pmat" in df.columns:
        start_year = df.loc[df["pmat"] == 1, [FE_MUNI, FE_YEAR]].groupby(FE_MUNI)[FE_YEAR].min()
    else:
        raise ValueError("Need 'pmat_start' or binary 'pmat' to infer adoption year.")

    df = df.merge(start_year.rename("start_year"), on=FE_MUNI, how="left")
    df["event_time"] = df[FE_YEAR] - df["start_year"]
    return df

def make_event_dummies(df, leads, lags, base):
    df = df.copy()
    df["event_time_win"] = df["event_time"].clip(lower=-leads, upper=lags)
    for k in range(-leads, lags + 1):
        if k == base:
            continue
        name = f"evt_{k:+d}".replace("+", "p")
        df[name] = (df["event_time_win"] == k).astype(int)
    return df

def estimate_event_study(df, outcome, leads, lags, base):
    df = make_event_dummies(df, leads, lags, base)
    evt_cols = [c for c in df.columns if c.startswith("evt_")]

    use = df.dropna(subset=[outcome, FE_MUNI, FE_YEAR]).copy()
    use = use.set_index([FE_MUNI, FE_YEAR]).sort_index()

    exog = sm.add_constant(use[evt_cols], has_constant="add")
    mod = PanelOLS(
        dependent=use[outcome],
        exog=exog,
        entity_effects=True,
        time_effects=True
    )
    res = mod.fit(cov_type="clustered", cluster_entity=True)

    coefs = res.params.rename("coef").to_frame()
    ses   = res.std_errors.rename("se")
    tab   = coefs.join(ses)
    tab["term"] = tab.index
    tab = tab.loc[tab["term"].isin(evt_cols)].copy()

    def parse_k(s):
        s = s.replace("evt_", "")
        return int(s.replace("p", "+"))
    tab["k"] = tab["term"].map(parse_k)
    tab = tab.sort_values("k")
    tab["lo"] = tab["coef"] - 1.96 * tab["se"]
    tab["hi"] = tab["coef"] + 1.96 * tab["se"]
    return tab

def plot_two_panels(est_all, est_wait2, savepath):
    fig, axes = plt.subplots(2, 1, figsize=(6.0, 7.0), sharex=True)

    for ax, est, title in [
        (axes[0], est_all,  "Panel A. Regression estimates: All municipalities"),
        (axes[1], est_wait2,"Panel B. Regression estimates: Municipalities that waited two years")
    ]:
        ax.axhline(0, color="black", linewidth=0.8)
        ax.axvline(-1, color="black", linewidth=1.0)
        ax.plot(est["k"], est["coef"], color="black", marker="o", linewidth=1.6)
        ax.plot(est["k"], est["hi"],  color="black", linestyle="--", linewidth=1.0)
        ax.plot(est["k"], est["lo"],  color="black", linestyle="--", linewidth=1.0)
        ax.set_xlim([-LEADS, LAGS])
        ymin = min(-0.3, est["lo"].min())
        ymax = max(0.6, est["hi"].max())
        ax.set_ylim([ymin, ymax])
        ax.set_ylabel("Estimates")
        ax.set_title(title, fontsize=11, loc="left")

    axes[1].set_xlabel("Time (j)")
    axes[1].set_xticks(list(range(-LEADS, LAGS + 1)))

    fig.suptitle("Evolution of Municipal Education Infrastructure (quality)\n in PMAT vs. Non-PMAT Municipalities",
                 fontsize=12, y=0.97)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(savepath, dpi=DPI)
    print(f"Saved: {savepath}")

def main():
    df = load_and_prepare()
    est_all = estimate_event_study(df, OUTCOME, LEADS, LAGS, BASE)
    est_all.to_csv(OUT_DIR / "fig5_schoolquality_all.csv", index=False)

    if "wait" not in df.columns:
        raise ValueError("Expected a 'wait' column (years between application and start).")
    muni_wait2 = df.loc[df["wait"] == 2, FE_MUNI].unique()
    df_wait2 = df[df[FE_MUNI].isin(muni_wait2)].copy()

    est_wait2 = estimate_event_study(df_wait2, OUTCOME, LEADS, LAGS, BASE)
    est_wait2.to_csv(OUT_DIR / "fig5_schoolquality_wait2.csv", index=False)

    plot_two_panels(est_all, est_wait2, OUT_DIR / "gadenne_fig5_schoolquality.png")

if __name__ == "__main__":
    main()


# In[5]:


# table3_taximpact_final.py
# Recreate "Table 3: Impact of Tax Revenues" in the style of Gadenne (2017)

import pandas as pd
import numpy as np
from pathlib import Path
from linearmodels.panel import PanelOLS
import statsmodels.api as sm
from io import StringIO

# -------------------- CONFIG --------------------
CSV_PATH = "brazil_municp_data.csv"
OUT_TEX  = "table3_taximpact.tex"

# Variables (adjust only if your column names differ)
PMAT          = "pmat"                 # treatment (0/1)
OUTCOME_TAX   = "tax_pc_r"             # first-stage dependent variable
OUTCOME_QTY   = "nbclas_pc_mncp"       # education quantity
OUTCOME_QUAL  = "school_quality_mncp"  # education quality

# Candidate time-varying controls (kept only if present and within-varying)
CANDIDATE_CONTROLS = ["pop", "gdp_pc_r", "fpm_pc_r"]

# Sample restrictions (optional; used if these columns exist)
COMMON_SUPPORT_FLAG = "sample_fpm"     # ==1 to keep
MAYOR_ID            = "id_mayor"       # non-missing to keep
# ------------------------------------------------


# ---------- Load & normalize panel ----------
df = pd.read_csv(CSV_PATH)

# Normalize municipality id column
if "id_city" in df.columns:
    id_col = "id_city"
elif "muni_id" in df.columns:
    id_col = "muni_id"
else:
    raise ValueError("Need a municipality id column named 'id_city' or 'muni_id'.")

# Ensure year column exists
if "year" not in df.columns:
    raise ValueError("Need a 'year' column (int).")

# Cast & set index
df = df.dropna(subset=[id_col, "year"]).copy()
df[id_col] = df[id_col].astype(int)
df["year"] = df["year"].astype(int)
df = df.set_index([id_col, "year"]).sort_index()

# Helper: keep only regressors with within-municipality time variation
def keep_within_varying(data: pd.DataFrame, xvars: list[str]) -> list[str]:
    kept = []
    for v in xvars:
        if v not in data.columns:
            continue
        s = data[v]
        wstd = s.groupby(level=0).transform("std")
        if np.nanmax(wstd.fillna(0).values) > 0:
            kept.append(v)
    return kept

# Fit TWFE with clustered SEs (cluster by municipality)
def fit_fe(y: str, xvars: list[str], data: pd.DataFrame):
    x_use = keep_within_varying(data, xvars)
    if len(x_use) == 0:
        return None, None  # nothing estimable
    use = data.dropna(subset=[y] + x_use).copy()
    if use.empty:
        return None, None
    mod = PanelOLS(use[y], use[x_use], entity_effects=True, time_effects=True)
    res = mod.fit(cov_type="clustered", cluster_entity=True)
    meta = {
        "N": int(res.nobs),
        "N_muni": int(use.index.get_level_values(0).nunique()),
        "xnames": x_use
    }
    return res, meta

# Build control set that actually exists & varies within
CONTROLS_TV = keep_within_varying(df, [c for c in CANDIDATE_CONTROLS if c in df.columns])

# ---------- PANEL A: First stage (PMAT → Tax revenue) ----------
# (1) Baseline
resA1, mA1 = fit_fe(OUTCOME_TAX, [PMAT], df)

# (2) + controls
resA2, mA2 = fit_fe(OUTCOME_TAX, [PMAT] + CONTROLS_TV, df)

# (3) Common support restriction (if available)
if COMMON_SUPPORT_FLAG in df.columns:
    df_common = df.query(f"{COMMON_SUPPORT_FLAG} == 1").copy()
else:
    df_common = df.copy()
resA3, mA3 = fit_fe(OUTCOME_TAX, [PMAT] + CONTROLS_TV, df_common)

# (4) Mayor info available (proxy robustness)
if MAYOR_ID in df.columns:
    df_mayor = df.dropna(subset=[MAYOR_ID]).copy()
else:
    df_mayor = df.copy()
resA4, mA4 = fit_fe(OUTCOME_TAX, [PMAT] + CONTROLS_TV, df_mayor)

# (5) PMAT-only sample — NOTE: PMAT==1 is constant → dropped automatically.
df_pmat = df.query(f"{PMAT} == 1").copy() if PMAT in df.columns else df.iloc[0:0]
resA5, mA5 = fit_fe(OUTCOME_TAX, [PMAT] + CONTROLS_TV, df_pmat)

panelA = [resA1, resA2, resA3, resA4, resA5]
metaA  = [mA1,  mA2,  mA3,  mA4,  mA5 ]

# ---------- PANEL B: Second stage (Tax revenue → education outcomes) ----------
def panelB_for(outcome: str):
    r1, m1 = fit_fe(outcome, [OUTCOME_TAX], df)
    r2, m2 = fit_fe(outcome, [OUTCOME_TAX] + CONTROLS_TV, df)
    r3, m3 = fit_fe(outcome, [OUTCOME_TAX] + CONTROLS_TV, df_common)
    r4, m4 = fit_fe(outcome, [OUTCOME_TAX] + CONTROLS_TV, df_mayor)
    r5, m5 = fit_fe(outcome, [OUTCOME_TAX] + CONTROLS_TV, df_pmat)
    return [r1, r2, r3, r4, r5], [m1, m2, m3, m4, m5]

panelB_qty, metaB_qty   = panelB_for(OUTCOME_QTY)
panelB_qual, metaB_qual = panelB_for(OUTCOME_QUAL)


# In[6]:


panelB_qty


# In[7]:


panelB_qual


# In[5]:


from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from pathlib import Path
CSV_PATH = Path("brazil_municp_data.csv")   
df = pd.read_csv(CSV_PATH)

# 2) Variables
y_var   = "school_quality_mncp"
x_core  = ["tax_pc_r","fpm_pc_r","inc_pc","pop","agr_gdp","serv_gdp"]
yearvar = "year"

sub = df[[y_var] + x_core + [yearvar]].dropna().copy()

# Add year dummies (fixed effects)
year_dum = pd.get_dummies(sub[yearvar].astype(int), prefix="year", drop_first=True)
X = pd.concat([sub[x_core], year_dum], axis=1)
y = sub[y_var].values

# 3) Standardize predictors (important for Ridge)
scaler = StandardScaler()
X_std = scaler.fit_transform(X)
feature_names = X.columns.tolist()

# To keep the plot readable, just show the 6 core regressors
plot_features = x_core
plot_idx = [feature_names.index(f) for f in plot_features]

# 4) Ridge coefficient paths
alphas = np.logspace(-3, 3, 60)  # λ grid from 0.001 to 1000
coefs = []

for a in alphas:
    ridge = Ridge(alpha=a, fit_intercept=True, random_state=0)
    ridge.fit(X_std, y)
    coefs.append(ridge.coef_)

coefs = np.vstack(coefs)

# 5) Plot
plt.figure(figsize=(8,6))
for j in plot_idx:
    plt.plot(alphas, coefs[:, j], label=feature_names[j])

plt.xscale("log")
plt.xlabel("lambda (alpha)")
plt.ylabel("coefficient value")
plt.title("Ridge Coefficient Paths (core regressors)")
plt.legend(loc="best")
plt.tight_layout()
plt.savefig("ridge_path.png", dpi=200)
plt.show()


# In[6]:


# --- Ridge CV curve with 1-SE error bars (no RidgeCV needed) ---

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

# 1) Load data (CSV)
CSV_PATH = Path("data_AEJ2015-0509.csv")  # <- change if needed
df = pd.read_csv(CSV_PATH)

# 2) Variables
y_var   = "school_quality_mncp"
x_core  = ["tax_pc_r","fpm_pc_r","inc_pc","pop","agr_gdp","serv_gdp"]
yearvar = "year"

sub = df[[y_var] + x_core + [yearvar]].dropna().copy()
year_dum = pd.get_dummies(sub[yearvar].astype(int), prefix="year", drop_first=True)

X = pd.concat([sub[x_core], year_dum], axis=1).to_numpy()
y = sub[y_var].to_numpy()

# 3) Standardize predictors (important for penalized regression)
scaler = StandardScaler(with_mean=True, with_std=True)
X_std = scaler.fit_transform(X)

# 4) Lambda grid
alphas = np.logspace(-3, 3, 60)  # 0.001 ... 1000 (log-spaced)

# 5) 10-fold CV: mean MSE and standard error across folds
kf = KFold(n_splits=10, shuffle=True, random_state=42)
mse_means = []
mse_ses = []

for a in alphas:
    fold_mse = []
    for tr, va in kf.split(X_std):
        Xtr, Xva = X_std[tr], X_std[va]
        ytr, yva = y[tr], y[va]
        model = Ridge(alpha=a, fit_intercept=True, random_state=0)
        model.fit(Xtr, ytr)
        yhat = model.predict(Xva)
        fold_mse.append(mean_squared_error(yva, yhat))
    fold_mse = np.array(fold_mse)
    mse_means.append(fold_mse.mean())
    mse_ses.append(fold_mse.std(ddof=1) / np.sqrt(kf.get_n_splits()))

mse_means = np.array(mse_means)
mse_ses   = np.array(mse_ses)

# 6) Best lambda and 1-SE rule
best_idx = np.argmin(mse_means)
best_alpha = alphas[best_idx]
best_mse = mse_means[best_idx]

# 1-SE rule: smallest alpha with mean MSE <= best_mse + 1*SE(best)
threshold = best_mse + mse_ses[best_idx]
one_se_idx = np.where(mse_means <= threshold)[0][-1]  # pick the largest (more regularization)
one_se_alpha = alphas[one_se_idx]

# 7) Plot CV curve with error bars
plt.figure(figsize=(8,6))
plt.errorbar(alphas, mse_means, yerr=mse_ses, fmt='-o', capsize=3)
plt.xscale("log")
plt.xlabel("lambda (alpha)")
plt.ylabel("Cross-validated MSE")
plt.title("Ridge Cross-Validation Curve (10-fold) with 1-SE Bars")

# vertical markers for best and 1-SE rule
plt.axvline(best_alpha, linestyle="--")
plt.axvline(one_se_alpha, linestyle=":")

# annotate
plt.text(best_alpha, mse_means.min(), " best λ", rotation=90, va="bottom", ha="left")
plt.text(one_se_alpha, mse_means.min(), " 1-SE λ", rotation=90, va="bottom", ha="left")

plt.tight_layout()
plt.savefig("ridge_cv_curve.png", dpi=200)
plt.show()

print(f"Best lambda (min MSE): {best_alpha:.5f}")
print(f"1-SE rule lambda:      {one_se_alpha:.5f}")


# In[7]:


# --- LASSO coefficient paths (one plot) ---

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import lasso_path
from pathlib import Path

# 1) Load CSV
CSV_PATH = Path("data_AEJ2015-0509.csv")  # change if needed
df = pd.read_csv(CSV_PATH)

# 2) Variables (same core set as OLS/Ridge)
y_var   = "school_quality_mncp"
x_core  = ["tax_pc_r","fpm_pc_r","inc_pc","pop","agr_gdp","serv_gdp"]
yearvar = "year"

sub = df[[y_var] + x_core + [yearvar]].dropna().copy()
year_dum = pd.get_dummies(sub[yearvar].astype(int), prefix="year", drop_first=True)
X = pd.concat([sub[x_core], year_dum], axis=1)
y = sub[y_var].values

# 3) Standardize X (LASSO needs this)
scaler = StandardScaler(with_mean=True, with_std=True)
X_std = scaler.fit_transform(X.values)
feature_names = X.columns.tolist()

# (Optional) center y for stability
y_c = y - y.mean()

# 4) Compute LASSO coefficient paths across lambdas
# lasso_path returns alphas (descending) and coefs with shape (n_features, n_alphas)
alphas_lasso, coefs_lasso, _ = lasso_path(X_std, y_c, alphas=None, max_iter=10000)

# 5) Plot only the core regressors to keep it readable
plot_features = x_core
plot_idx = [feature_names.index(f) for f in plot_features]

plt.figure(figsize=(8,6))
for j in plot_idx:
    plt.plot(alphas_lasso, coefs_lasso[j, :], label=feature_names[j])

plt.xscale("log")
plt.xlabel("lambda (alpha)")
plt.ylabel("coefficient value")
plt.title("LASSO Coefficient Paths (core regressors)")
plt.legend(loc="best")
plt.tight_layout()
plt.savefig("lasso_path.png", dpi=200)
plt.show()


# In[8]:


# --- LASSO CV curve (10-fold) with ±1 SE bars and 1-SE rule ---

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

# 1) Load CSV
CSV_PATH = Path("data_AEJ2015-0509.csv")
df = pd.read_csv(CSV_PATH)

# 2) Variables
y_var   = "school_quality_mncp"
x_core  = ["tax_pc_r","fpm_pc_r","inc_pc","pop","agr_gdp","serv_gdp"]
yearvar = "year"

sub = df[[y_var] + x_core + [yearvar]].dropna().copy()
year_dum = pd.get_dummies(sub[yearvar].astype(int), prefix="year", drop_first=True)
X = pd.concat([sub[x_core], year_dum], axis=1).to_numpy()
y = sub[y_var].to_numpy()

# 3) Standardize predictors
scaler = StandardScaler(with_mean=True, with_std=True)
X_std = scaler.fit_transform(X)

# 4) Lambda grid (log-spaced)
alphas = np.logspace(-3, 1.5, 50)  # 0.001 to ~31.6 (LASSO often needs smaller alphas)

# 5) 10-fold CV MSE and ±1 SE
kf = KFold(n_splits=10, shuffle=True, random_state=42)
mse_means, mse_ses = [], []

for a in alphas:
    fold_mse = []
    for tr, va in kf.split(X_std):
        Xtr, Xva = X_std[tr], X_std[va]
        ytr, yva = y[tr], y[va]

        # LASSO (increase max_iter for convergence; set tol moderately small)
        model = Lasso(alpha=a, fit_intercept=True, max_iter=10000, tol=1e-4, random_state=0)
        model.fit(Xtr, ytr)
        yhat = model.predict(Xva)
        fold_mse.append(mean_squared_error(yva, yhat))

    fold_mse = np.array(fold_mse)
    mse_means.append(fold_mse.mean())
    mse_ses.append(fold_mse.std(ddof=1) / np.sqrt(kf.get_n_splits()))  # SE = sd/sqrt(k)

mse_means = np.array(mse_means)
mse_ses   = np.array(mse_ses)

# 6) Best lambda and 1-SE rule (pick the LARGEST alpha within 1-SE of best)
best_idx   = np.argmin(mse_means)
best_alpha = alphas[best_idx]
best_mse   = mse_means[best_idx]
threshold  = best_mse + mse_ses[best_idx]

# indices with mean <= threshold; choose largest alpha (sparser model)
one_se_candidates = np.where(mse_means <= threshold)[0]
one_se_idx = one_se_candidates[-1]
one_se_alpha = alphas[one_se_idx]

# 7) Plot CV curve with error bars + vertical lines
plt.figure(figsize=(8,6))
plt.errorbar(alphas, mse_means, yerr=mse_ses, fmt='-o', capsize=3)
plt.xscale("log")
plt.xlabel("lambda (alpha)")
plt.ylabel("Cross-validated MSE")
plt.title("LASSO Cross-Validation Curve (10-fold) with 1-SE Bars")

plt.axvline(best_alpha, linestyle="--")
plt.axvline(one_se_alpha, linestyle=":")

plt.text(best_alpha, mse_means.min(), " best λ", rotation=90, va="bottom", ha="left")
plt.text(one_se_alpha, mse_means.min(), " 1-SE λ", rotation=90, va="bottom", ha="left")

plt.tight_layout()
plt.savefig("lasso_cv_curve.png", dpi=200)
plt.show()

print(f"Best lambda (min MSE): {best_alpha:.6f}")
print(f"1-SE rule lambda:      {one_se_alpha:.6f}")


# In[10]:


# ===== Regression Tree for education outcomes =====
# Requirements: pandas, numpy, scikit-learn, matplotlib
import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV, GroupShuffleSplit
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1) Load and prep data
# --------------------------------------------------
# If your DataFrame is already in memory as `df`, skip the next line.
# df = pd.read_csv("brazil_municp_data.csv")

# Outcome: tweak to 'nbclas_pc_mncp' if you want the quantity tree instead
y_col = "school_quality_mncp"

# Core regressors (rename if your columns differ)
base_feats = [
    "tax_pc_r",      # tax revenues per capita (real)
    "fpm_pc_r",      # federal transfers per capita (real)
    "inc_pc",        # income per capita (or GDP per capita if you prefer gdp_pc_r)
    "pop",           # population
    "agr_gdp",       # agricultural GDP share
    "serv_gdp",      # services GDP share
]

# Keep a simple time control by adding year dummies (trees can handle many 0/1 dummies)
X = df[base_feats + ["year"]].copy()
y = df[y_col].copy()

# One-hot year (drop one to avoid perfect collinearity)
X = pd.get_dummies(X, columns=["year"], drop_first=True)

# Some rows can be NA; drop them consistently
good = X.notna().all(axis=1) & y.notna()
X = X.loc[good].reset_index(drop=True)
y = y.loc[good].reset_index(drop=True)

# Use municipality id to avoid leaking the same city into train & test
group_col = "id_city" if "id_city" in df.columns else ("muni_id" if "muni_id" in df.columns else None)
groups = df.loc[good, group_col].reset_index(drop=True) if group_col is not None else None

# --------------------------------------------------
# 2) Train/validation split via GroupShuffle (keeps cities disjoint)
# --------------------------------------------------
if groups is not None:
    gss = GroupShuffleSplit(n_splits=1, train_size=0.8, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))
else:
    # fallback if no group id is available
    rng = np.random.default_rng(42)
    mask = rng.random(len(X)) < 0.8
    train_idx, test_idx = np.where(mask)[0], np.where(~mask)[0]

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

# --------------------------------------------------
# 3) Cross-validate the tree depth & minimum leaf size
# --------------------------------------------------
param_grid = {
    "max_depth": [3, 4, 5, 6, 7, 8],
    "min_samples_leaf": [50, 100, 200],
    "min_samples_split": [100, 200, 400],
}

cv = (GroupShuffleSplit(n_splits=3, train_size=0.8, random_state=1)
      if groups is not None else 3)

tree = DecisionTreeRegressor(random_state=1)
gcv = GridSearchCV(
    tree,
    param_grid=param_grid,
    cv=cv,
    scoring="neg_mean_squared_error",
    n_jobs=-1,
    verbose=0
)
gcv.fit(X_train, y_train, groups=groups.iloc[train_idx] if groups is not None else None)

best_tree = gcv.best_estimator_

# Evaluate
y_hat = best_tree.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_hat))
print("Best params:", gcv.best_params_)
print("Test RMSE  :", round(rmse, 4))



# --------------------------------------------------
# 4) Plot the tree
# --------------------------------------------------
plt.figure(figsize=(22, 12))
plot_tree(
    best_tree,
    feature_names=X.columns.tolist(),
    filled=True,
    rounded=True,
    max_depth=3,          # show top of the tree; increase if you want more detail
    fontsize=10
)
plt.tight_layout()
plt.savefig("tree_regression_top.png", dpi=200)
plt.close()

print("Saved figure: tree_regression_top.png")

# --------------------------------------------------
# 5) Feature importance + show top splits (human-readable)
# --------------------------------------------------
imp = pd.Series(best_tree.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nFeature importance (tree):")
print(imp.head(15))

# Show the first few splits (feature & threshold) for interpretation
tree_ = best_tree.tree_
feat_names = np.array(X.columns)

def node_desc(i):
    f = tree_.feature[i]
    thr = tree_.threshold[i]
    if f >= 0:
        return f"Node {i}: split on {feat_names[f]} <= {thr:.3f}"
    else:
        return f"Node {i}: leaf"

print("\nTop nodes:")
for i in range(min(10, tree_.node_count)):
    print(node_desc(i))


# In[16]:


# Minimal Cost-Complexity Pruning path
path = best_tree.cost_complexity_pruning_path(X_train, y_train)
# pick a small positive alpha (e.g., the elbow)
alpha = np.quantile(path.ccp_alphas, 0.9)
pruned = DecisionTreeRegressor(random_state=1, ccp_alpha=alpha)
pruned.fit(X_train, y_train)

# then plot the pruned tree
plt.figure(figsize=(24, 12))
plot_tree(pruned, feature_names=X.columns.tolist(), filled=True, rounded=True, fontsize=10)
plt.tight_layout(); plt.savefig("tree_regression_pruned.png", dpi=250); plt.close()


# In[14]:


plt.figure(figsize=(26, 14))
# ...plot_tree(...)
plt.tight_layout()
plt.savefig("tree_regression_pruned.pdf")  # vector, razor-sharp


# In[19]:


#DAGS
from graphviz import Digraph

# 1) IV DAG: PMAT -> Taxes -> Education
iv = Digraph('iv', format='png')
iv.attr(rankdir='LR', splines='spline', concentrate='true')
iv.attr('node', shape='box', style='rounded,filled', fillcolor='#E8F1FF')

iv.node('PMAT', 'PMAT start (instrument)')
iv.node('T', 'Tax revenue per capita (T)')
iv.node('E', 'Education outcomes (E)')
iv.node('Z', 'Time-varying controls (Z)', fillcolor='#FFF3E8')
iv.node('mu', 'Municipality FE (μ_i)', fillcolor='#FFF3E8')
iv.node('gamma', 'Year FE (γ_t)', fillcolor='#FFF3E8')

# causal chain
iv.edge('PMAT', 'T', color='#2F6FED', penwidth='2')
iv.edge('T', 'E', color='#2F6FED', penwidth='2')
# backdoors closed by controls/FE (dashed)
iv.edge('Z', 'T', style='dashed', color='#888')
iv.edge('Z', 'E', style='dashed', color='#888')
iv.edge('mu', 'T', style='dashed', color='#888')
iv.edge('mu', 'E', style='dashed', color='#888')
iv.edge('gamma', 'T', style='dashed', color='#888')
iv.edge('gamma', 'E', style='dashed', color='#888')
iv_png = iv.render('dag_iv_pmat', cleanup=True)

# 2) Fuzzy RD DAG: Population cutoffs -> Transfers -> Education
rd = Digraph('rd', format='png')
rd.attr(rankdir='LR', splines='spline', concentrate='true')
rd.attr('node', shape='box', style='rounded,filled', fillcolor='#E8F1FF')

rd.node('Pop', 'Population (running var.)')
rd.node('Cut', 'Cutoff threshold(s)')
rd.node('F', 'FPM transfers per capita (F)')
rd.node('E', 'Education outcomes (E)')
rd.node('U', 'Smooth unobservables near cutoff', fillcolor='#FFF3E8')

rd.edge('Pop', 'Cut', color='#2F6FED', penwidth='2')
rd.edge('Cut', 'F', color='#2F6FED', penwidth='2')
rd.edge('F', 'E', color='#2F6FED', penwidth='2')

# Potential backdoors (assumed smooth/continuous at cutoff)
rd.edge('Pop', 'E', style='dashed', color='#888')
rd.edge('U', 'Pop', style='dashed', color='#888')
rd.edge('U', 'E', style='dashed', color='#888')
rd_png = rd.render('dag_rd_fpm', cleanup=True)

# 3) DiD/Event-study DAG
es = Digraph('did', format='png')
es.attr(rankdir='LR', splines='spline', concentrate='true')
es.attr('node', shape='box', style='rounded,filled', fillcolor='#E8F1FF')

es.node('D', 'PMAT start / treatment (D_it)')
es.node('T', 'Tax revenue (T_it)')
es.node('E', 'Education outcomes (E_it)')
es.node('mu', 'Municipality FE (μ_i)', fillcolor='#FFF3E8')
es.node('gamma', 'Year FE (γ_t)', fillcolor='#FFF3E8')
es.node('trend', 'Unit-specific pre-trend', fillcolor='#FFF3E8')

es.edge('D', 'T', color='#2F6FED', penwidth='2')
es.edge('T', 'E', color='#2F6FED', penwidth='2')

# Backdoors closed by FE / parallel trends
es.edge('mu', 'T', style='dashed', color='#888')
es.edge('mu', 'E', style='dashed', color='#888')
es.edge('gamma', 'T', style='dashed', color='#888')
es.edge('gamma', 'E', style='dashed', color='#888')
es.edge('trend', 'E', style='dashed', color='#888')
es_png = es.render('dag_did_event', cleanup=True)

print(iv_png, rd_png, es_png)


# In[ ]:




