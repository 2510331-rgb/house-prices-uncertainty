#!/usr/bin/env python
# coding: utf-8

# # House Prices with Uncertainty
# **Probability & Statistics, End-Semester Project 5** (Data Science, Section A, Dr. Zubair Akbar)
# 
# Team: Alesha Ali (2510324) and Maryam Shabbir (2510331)
# 
# Goal: predict house sale prices with multiple linear regression, and say how sure we are, using confidence intervals for the coefficients and 95% prediction intervals for single houses. We also check whether a Random Forest model overfits.
# 
# Data: `data/train.csv`, the public Ames (Iowa, USA) housing dataset from Kaggle's "House Prices: Advanced Regression Techniques" competition. 1,460 houses, prices in US dollars. (The project title mentions Pakistani listings; we used this open dataset instead, see Limitations.)

# In[1]:


import json, os, warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from sklearn.model_selection import train_test_split, KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
warnings.filterwarnings("ignore")

os.makedirs("figures", exist_ok=True)
BLUE, NAVY, ORANGE, GREY = "#2E75B6", "#1F3864", "#E07A5F", "#7F7F7F"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "font.size": 10})
R = {}   # every number used in the report is stored here and saved to results.json
def rmse(a, b): return float(np.sqrt(mean_squared_error(a, b)))


# ## 1. Load the data and describe the price first

# In[2]:


df = pd.read_csv("data/train.csv")
FEATURES = ["OverallQual", "GrLivArea", "GarageCars", "TotalBsmtSF", "FullBath"]
print("Rows, columns:", df.shape)
print("Missing values in the columns we use:")
print(df[FEATURES + ["SalePrice"]].isna().sum())

y = df["SalePrice"]
desc = {
    "n": int(len(y)), "mean": float(y.mean()), "median": float(y.median()),
    "sd": float(y.std(ddof=1)), "min": float(y.min()), "max": float(y.max()),
    "q1": float(y.quantile(0.25)), "q3": float(y.quantile(0.75)),
    "skew": float(stats.skew(y)), "log_skew": float(stats.skew(np.log(y))),
}
R["desc"] = desc
R["n_rows"], R["n_cols"] = int(df.shape[0]), int(df.shape[1])
pd.Series(desc).round(3)


# In[3]:


fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].hist(y, bins=40, color=BLUE, edgecolor="white")
ax[0].axvline(desc["mean"], color=ORANGE, lw=2, label=f"mean ${desc['mean']:,.0f}")
ax[0].axvline(desc["median"], color=NAVY, lw=2, ls="--", label=f"median ${desc['median']:,.0f}")
ax[0].set_title(f"Sale price (skewness = {desc['skew']:.2f})")
ax[0].set_xlabel("Sale price (US$)"); ax[0].set_ylabel("Number of houses"); ax[0].legend(frameon=False)
ax[0].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f"{v/1000:.0f}k"))
ax[1].hist(np.log(y), bins=40, color=NAVY, edgecolor="white")
ax[1].set_title(f"log(Sale price) (skewness = {desc['log_skew']:.2f})")
ax[1].set_xlabel("log(price)"); ax[1].set_ylabel("Number of houses")
plt.tight_layout(); plt.savefig("figures/01_price_histogram.png", dpi=160); plt.show()


# **Reading:** the mean is above the median and the skewness is about 1.88, so price is right-skewed (a few very expensive houses pull the mean up). After taking log(price) the skewness drops to about 0.12, close to symmetric. So log(price) should help a linear model.

# In[4]:


# 95% t-confidence interval for the mean price, by library and by hand (they must match)
n, xbar, s = desc["n"], desc["mean"], desc["sd"]
tcrit = stats.t.ppf(0.975, n - 1)
ci_hand = (xbar - tcrit * s / np.sqrt(n), xbar + tcrit * s / np.sqrt(n))
ci_lib = stats.t.interval(0.95, n - 1, loc=xbar, scale=stats.sem(y))
print("t critical value:", round(tcrit, 4))
print("By hand :", ci_hand)
print("scipy   :", ci_lib)
R["mean_ci"] = {"low": float(ci_hand[0]), "high": float(ci_hand[1]), "tcrit": float(tcrit)}


# ## 2. Scatter plots: price against three features

# In[5]:


corr = df[FEATURES + ["SalePrice"]].corr()["SalePrice"].drop("SalePrice").sort_values(ascending=False)
corr_log = df[FEATURES].corrwith(np.log(df["SalePrice"])).loc[corr.index]
R["corr"] = {k: float(v) for k, v in corr.items()}
R["corr_log"] = {k: float(v) for k, v in corr_log.items()}
print(pd.DataFrame({"r with price": corr, "r with log(price)": corr_log}).round(3))

fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
for a, col, lab in zip(ax, ["GrLivArea", "TotalBsmtSF", "OverallQual"],
                       ["Above-ground living area (sq ft)", "Basement area (sq ft)", "Overall quality (1-10)"]):
    xj = df[col] + (np.random.default_rng(0).uniform(-0.2, 0.2, len(df)) if col == "OverallQual" else 0)
    a.scatter(xj, df["SalePrice"], s=8, alpha=0.45, color=BLUE)
    b1, b0 = np.polyfit(df[col], df["SalePrice"], 1)
    xs = np.linspace(df[col].min(), df[col].max(), 50)
    a.plot(xs, b0 + b1 * xs, color=ORANGE, lw=2)
    a.set_title(f"{col}  (r = {corr[col]:.2f})"); a.set_xlabel(lab); a.set_ylabel("Sale price (US$)")
    a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f"{v/1000:.0f}k"))
plt.tight_layout(); plt.savefig("figures/02_scatter_features.png", dpi=160); plt.show()


# **Reading:** living area and basement area look roughly linear with price, but the spread of prices grows for bigger houses (a funnel shape). Overall quality is the strongest single predictor (r about 0.79) and curves upward: each quality step adds more at the top end, which again suggests log(price). Two very large houses (GrLivArea > 4,000 sq ft) sold cheaply and sit far below the line; we check their effect in section 7.

# ## 3. Train/test split and multiple linear regression

# In[6]:


X = df[FEATURES]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
R["n_train"], R["n_test"] = int(len(X_train)), int(len(X_test))
Xtr_c, Xte_c = sm.add_constant(X_train), sm.add_constant(X_test)

# Model A: price in dollars (easy to explain)
mA = sm.OLS(y_train, Xtr_c).fit()
# Model B: log(price) (better behaved residuals)
mB = sm.OLS(np.log(y_train), Xtr_c).fit()
print(mA.summary())


# In[7]:


def coef_table(m, log=False):
    t = pd.DataFrame({"coef": m.params, "se": m.bse, "t": m.tvalues, "p": m.pvalues,
                      "ci_low": m.conf_int()[0], "ci_high": m.conf_int()[1]})
    if log:
        t["pct_effect"] = (np.exp(t["coef"]) - 1) * 100
        t["pct_ci_low"] = (np.exp(t["ci_low"]) - 1) * 100
        t["pct_ci_high"] = (np.exp(t["ci_high"]) - 1) * 100
    return t
tA, tB = coef_table(mA), coef_table(mB, log=True)
R["modelA"] = {"coef": tA.to_dict(orient="index"), "r2": float(mA.rsquared), "adj_r2": float(mA.rsquared_adj),
               "f_p": float(mA.f_pvalue), "df_resid": float(mA.df_resid)}
R["modelB"] = {"coef": tB.to_dict(orient="index"), "r2": float(mB.rsquared), "adj_r2": float(mB.rsquared_adj),
               "f_p": float(mB.f_pvalue), "df_resid": float(mB.df_resid), "sigma": float(np.sqrt(mB.scale))}
print("Model A (price in $)"); print(tA.round(4))
print("\nModel B (log price), pct_effect = % change in price per +1 unit"); print(tB.round(4))


# In[8]:


g = tA.loc["GarageCars"]; q = tA.loc["OverallQual"]; a = tA.loc["GrLivArea"]
print(f"Plain words (Model A): holding the other four features fixed, one extra garage car space adds about "
      f"${g.coef:,.0f} to the price (95% CI ${g.ci_low:,.0f} to ${g.ci_high:,.0f}).")
print(f"One extra point of overall quality adds about ${q.coef:,.0f} (95% CI ${q.ci_low:,.0f} to ${q.ci_high:,.0f}).")
print(f"Each extra square foot of living area adds about ${a.coef:,.1f}, so 100 sq ft adds about ${100*a.coef:,.0f}.")
fb = tA.loc["FullBath"]
print(f"FullBath: coef ${fb.coef:,.0f}, p = {fb.p:.3f}, 95% CI ${fb.ci_low:,.0f} to ${fb.ci_high:,.0f}")
qb = tB.loc["OverallQual"]
print(f"Model B: one extra quality point raises price by about {qb.pct_effect:.1f}% "
      f"(95% CI {qb.pct_ci_low:.1f}% to {qb.pct_ci_high:.1f}%).")


# **p-value in one sentence:** the p-value for a coefficient is the probability of seeing an estimate at least this far from zero if that feature truly had no effect on price (holding the others fixed); a tiny p-value means "no effect" is very hard to believe.
# 
# **95% CI in one sentence:** if we repeated the sampling many times, about 95% of intervals built this way would contain the true coefficient.

# ## 4. Check the model: residual plots

# In[9]:


resA, fitA = mA.resid, mA.fittedvalues
resB, fitB = mB.resid, mB.fittedvalues
bpA = het_breuschpagan(resA, Xtr_c); bpB = het_breuschpagan(resB, Xtr_c)
R["bp"] = {"A_stat": float(bpA[0]), "A_p": float(bpA[1]), "B_stat": float(bpB[0]), "B_p": float(bpB[1])}
R["resid_skew"] = {"A": float(stats.skew(resA)), "B": float(stats.skew(resB))}
print("Breusch-Pagan (constant variance test) Model A: stat=%.1f p=%.2e" % bpA[:2])
print("Breusch-Pagan Model B: stat=%.1f p=%.2e" % bpB[:2])

fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
ax[0].scatter(fitA, resA, s=8, alpha=0.45, color=BLUE); ax[0].axhline(0, color=ORANGE, lw=2)
ax[0].set_title("Model A residuals vs fitted (price)"); ax[0].set_xlabel("Fitted price (US$)"); ax[0].set_ylabel("Residual (US$)")
ax[0].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f"{v/1000:.0f}k"))
ax[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f"{v/1000:.0f}k"))
ax[1].scatter(fitB, resB, s=8, alpha=0.45, color=NAVY); ax[1].axhline(0, color=ORANGE, lw=2)
ax[1].set_title("Model B residuals vs fitted (log price)"); ax[1].set_xlabel("Fitted log(price)"); ax[1].set_ylabel("Residual (log)")
sm.qqplot(resB, line="s", ax=ax[2], markersize=3, alpha=0.5)
ax[2].set_title("Model B normal Q-Q plot")
plt.tight_layout(); plt.savefig("figures/03_residuals.png", dpi=160); plt.show()


# **Reading:** Model A's residuals form a curve and a funnel: it under-predicts cheap and very expensive houses and the errors grow with price, so they are not random. Model B's residuals are much closer to a flat random band around zero. A few points (the two huge cheap houses) are clear outliers, and the Q-Q plot shows heavier tails than a normal distribution. The Breusch-Pagan test still rejects perfectly constant variance for both models, but the pattern is far weaker for Model B, so we use Model B for prediction intervals.

# ## 5. Test it fairly: error on houses the model has not seen

# In[10]:


models = {}
# simple regression on living area only (first version of our notebook)
lr1 = LinearRegression().fit(X_train[["GrLivArea"]], y_train)
models["Simple linear (GrLivArea only)"] = (lr1.predict(X_train[["GrLivArea"]]), lr1.predict(X_test[["GrLivArea"]]))
models["Multiple linear, price (Model A)"] = (mA.predict(Xtr_c), mA.predict(Xte_c))
models["Multiple linear, log price (Model B)"] = (np.exp(mB.predict(Xtr_c)), np.exp(mB.predict(Xte_c)))
rf = RandomForestRegressor(n_estimators=50, random_state=42).fit(X_train, y_train)
models["Random Forest, price"] = (rf.predict(X_train), rf.predict(X_test))
rfl = RandomForestRegressor(n_estimators=50, random_state=42).fit(X_train, np.log(y_train))
models["Random Forest, log price"] = (np.exp(rfl.predict(X_train)), np.exp(rfl.predict(X_test)))

rows = []
for name, (ptr, pte) in models.items():
    rows.append({"model": name, "train_rmse": rmse(y_train, ptr), "test_rmse": rmse(y_test, pte),
                 "test_mae": float(mean_absolute_error(y_test, pte)), "test_r2": float(r2_score(y_test, pte))})
perf = pd.DataFrame(rows)
perf["test_over_train"] = perf.test_rmse / perf.train_rmse
R["perf"] = perf.to_dict(orient="records")
perf.round(3)


# In[11]:


# 5-fold cross-validation on all 1,460 houses: is the gap stable, not just luck of one split?
kf = KFold(5, shuffle=True, random_state=42)
cv = {"Multiple linear, log price (Model B)": [], "Random Forest, price": []}
cv_train = {k: [] for k in cv}
for tr, te in kf.split(X):
    Xa, Xb, ya, yb = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
    m = sm.OLS(np.log(ya), sm.add_constant(Xa)).fit()
    cv["Multiple linear, log price (Model B)"].append(rmse(yb, np.exp(m.predict(sm.add_constant(Xb)))))
    cv_train["Multiple linear, log price (Model B)"].append(rmse(ya, np.exp(m.predict(sm.add_constant(Xa)))))
    r = RandomForestRegressor(n_estimators=50, random_state=42).fit(Xa, ya)
    cv["Random Forest, price"].append(rmse(yb, r.predict(Xb)))
    cv_train["Random Forest, price"].append(rmse(ya, r.predict(Xa)))
R["cv"] = {k: {"test_mean": float(np.mean(v)), "test_sd": float(np.std(v, ddof=1)), "folds": [float(f) for f in v],
               "train_mean": float(np.mean(cv_train[k]))} for k, v in cv.items()}
print("Per-fold test RMSE:", {k: [round(f) for f in v] for k, v in cv.items()})
pd.DataFrame(R["cv"]).T.round(0)


# In[12]:


fig, ax = plt.subplots(figsize=(9, 4))
idx = np.arange(len(perf)); w = 0.38
ax.bar(idx - w/2, perf.train_rmse, w, color=BLUE, label="Training RMSE (seen houses)")
ax.bar(idx + w/2, perf.test_rmse, w, color=ORANGE, label="Test RMSE (unseen houses)")
for i, r in perf.iterrows():
    ax.text(i + w/2, r.test_rmse + 800, f"{r.test_rmse/1000:.1f}k", ha="center", fontsize=8)
    ax.text(i - w/2, r.train_rmse + 800, f"{r.train_rmse/1000:.1f}k", ha="center", fontsize=8)
ax.set_xticks(idx); ax.set_xticklabels([m.replace(" (", "\n(").replace(", ", ",\n") for m in perf.model], fontsize=8)
ax.set_ylabel("RMSE (US$)"); ax.set_title("Overfitting check: training vs test error")
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f"{v/1000:.0f}k"))
ax.legend(frameon=False)
plt.tight_layout(); plt.savefig("figures/04_overfitting.png", dpi=160); plt.show()


# In[13]:


# Why is Model B's TRAINING error bigger than its test error? Look at the two huge, cheap houses (Id 524, 1299)
big = X_train.index[(X_train.GrLivArea > 4000) & (y_train < 300000)]
pB_tr = np.exp(mB.predict(Xtr_c))
print(pd.DataFrame({"actual": y_train.loc[big], "Model B predicted": pB_tr.loc[big].round(0)}))
mask = ~X_train.index.isin(big)
R["modelB_train_rmse_no_outliers"] = rmse(y_train[mask], pB_tr[mask])
print("Model B training RMSE without these 2 houses:", round(R["modelB_train_rmse_no_outliers"]))


# **Why Model B's training error looks bigger than its test error:** both outlier houses landed in the training set. Model B predicts about \$0.75M and \$1.1M for them, but they sold for under \$190k, and squaring those two misses inflates the training RMSE. Without them the training RMSE is close to the test RMSE. The same two houses explain the one bad cross-validation fold.

# **Reading (AI vs you: overfitting).** The Random Forest's training error is about half its test error: it has memorised the training houses. The linear models have almost the same error on seen and unseen houses, so they do not overfit. The forest still wins on test RMSE, so overfitting here does not make it useless, but it does make any uncertainty built from its *training* errors far too optimistic, as the next section shows.

# ## 6. Prediction intervals for single houses, and do they really cover 95%?

# In[14]:


# Model B 95% prediction interval: computed on the log scale, then back to dollars
pf = mB.get_prediction(Xte_c).summary_frame(alpha=0.05)
lo, hi, mid = np.exp(pf.obs_ci_lower.values), np.exp(pf.obs_ci_upper.values), np.exp(pf["mean"].values)
cov_B = float(np.mean((y_test.values >= lo) & (y_test.values <= hi)))
width_B = float(np.median(hi - lo))

# Method used in our first notebook: RF + 95th percentile of TRAINING absolute errors
q_train = float(np.quantile(np.abs(y_train - rf.predict(X_train)), 0.95))
p_rf = rf.predict(X_test)
cov_rf_train = float(np.mean(np.abs(y_test - p_rf) <= q_train))

# Fixed version (second notebook cell): split-conformal with a calibration set
X_fit, X_cal, y_fit, y_cal = train_test_split(X_train, y_train, test_size=0.25, random_state=42)
rf_c = RandomForestRegressor(n_estimators=50, random_state=42).fit(X_fit, y_fit)
q_cal = float(np.quantile(np.abs(y_cal - rf_c.predict(X_cal)), 0.95))
cov_rf_cal = float(np.mean(np.abs(y_test - rf_c.predict(X_test)) <= q_cal))

R["pi"] = {"modelB_coverage": cov_B, "modelB_median_width": width_B,
           "rf_train_q": q_train, "rf_train_coverage": cov_rf_train, "rf_train_width": 2 * q_train,
           "rf_cal_q": q_cal, "rf_cal_coverage": cov_rf_cal, "rf_cal_width": 2 * q_cal}
print(pd.DataFrame({
  "method": ["Model B log-linear PI", "RF + training errors (first try)", "RF + calibration set (fixed)"],
  "share of test houses inside": [cov_B, cov_rf_train, cov_rf_cal],
  "typical width ($)": [width_B, 2 * q_train, 2 * q_cal]}).round(3))

# One test house, all three methods
i0 = 0
R["example_test_house"] = {
    "actual": float(y_test.iloc[i0]), "features": {k: float(v) for k, v in X_test.iloc[i0].items()},
    "modelB": [float(mid[i0]), float(lo[i0]), float(hi[i0])],
    "rf_train": [float(p_rf[i0]), float(max(0, p_rf[i0] - q_train)), float(p_rf[i0] + q_train)],
    "rf_cal": [float(rf_c.predict(X_test.iloc[[i0]])[0]), float(rf_c.predict(X_test.iloc[[i0]])[0] - q_cal),
               float(rf_c.predict(X_test.iloc[[i0]])[0] + q_cal)]}
print(json.dumps(R["example_test_house"], indent=1))


# In[15]:


# A typical house: quality 6, 1,500 sq ft, 2-car garage, 1,000 sq ft basement, 2 full baths
typical = pd.DataFrame([{"const": 1.0, "OverallQual": 6, "GrLivArea": 1500, "GarageCars": 2,
                         "TotalBsmtSF": 1000, "FullBath": 2}])
sf = mB.get_prediction(typical).summary_frame(alpha=0.05)
R["typical_house"] = {"pred": float(np.exp(sf["mean"].iloc[0])),
                      "mean_ci": [float(np.exp(sf.mean_ci_lower.iloc[0])), float(np.exp(sf.mean_ci_upper.iloc[0]))],
                      "pi": [float(np.exp(sf.obs_ci_lower.iloc[0])), float(np.exp(sf.obs_ci_upper.iloc[0]))]}
# hand check of the point prediction from the coefficients
hand = np.exp(sum(mB.params[k] * typical[k].iloc[0] for k in mB.params.index))
print("Typical house:", R["typical_house"], " hand check:", round(hand, 2))


# In[16]:


order = np.argsort(mid)[:: max(1, len(mid) // 40)][:40]
fig, ax = plt.subplots(figsize=(10, 4))
xs = np.arange(len(order))
inside = (y_test.values[order] >= lo[order]) & (y_test.values[order] <= hi[order])
ax.vlines(xs, lo[order], hi[order], color=BLUE, alpha=0.6, lw=3, label="95% prediction interval (Model B)")
ax.scatter(xs, mid[order], color=NAVY, s=14, zorder=3, label="Predicted")
ax.scatter(xs[inside], y_test.values[order][inside], color=ORANGE, s=22, marker="D", zorder=4, label="Actual (inside)")
ax.scatter(xs[~inside], y_test.values[order][~inside], color="red", s=40, marker="x", zorder=4, label="Actual (outside)")
ax.set_title(f"40 unseen houses: {cov_B*100:.1f}% of all {len(mid)} test houses fall inside their 95% interval")
ax.set_xlabel("Test houses, sorted by predicted price"); ax.set_ylabel("Price (US$)")
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f"{v/1000:.0f}k"))
ax.legend(frameon=False, fontsize=8, ncol=2)
plt.tight_layout(); plt.savefig("figures/05_prediction_intervals.png", dpi=160); plt.show()

fig, ax = plt.subplots(figsize=(7, 3.6))
names = ["Model B\nlog-linear PI", "RF + training\nerrors (first try)", "RF + calibration\nset (fixed)"]
vals = [cov_B, cov_rf_train, cov_rf_cal]
bars = ax.bar(names, [v * 100 for v in vals], color=[BLUE, "#C00000", NAVY])
ax.axhline(95, color=ORANGE, ls="--", lw=2, label="Promised 95%")
for b, v in zip(bars, vals): ax.text(b.get_x() + b.get_width()/2, v*100 + 1.5, f"{v*100:.1f}%", ha="center")
ax.set_ylim(0, 118); ax.set_ylabel("% of test houses inside interval"); ax.set_title("Do the 95% intervals keep their promise?")
ax.legend(frameon=False, loc="upper center", ncol=1)
plt.tight_layout(); plt.savefig("figures/06_interval_coverage.png", dpi=160); plt.show()


# ## 7. Outlier check: the two very large, cheap houses

# In[17]:


out = df[(df.GrLivArea > 4000) & (df.SalePrice < 300000)]
print(out[["Id"] + FEATURES + ["SalePrice"]])
keep = ~df.Id.isin(out.Id)
m_all = sm.OLS(np.log(df.SalePrice), sm.add_constant(df[FEATURES])).fit()
m_no = sm.OLS(np.log(df.SalePrice[keep]), sm.add_constant(df.loc[keep, FEATURES])).fit()
R["outliers"] = {"ids": [int(i) for i in out.Id], "n": int(len(out)),
                 "grliv_pct_all": float((np.exp(m_all.params.GrLivArea * 100) - 1) * 100),
                 "grliv_pct_no": float((np.exp(m_no.params.GrLivArea * 100) - 1) * 100),
                 "r2_all": float(m_all.rsquared), "r2_no": float(m_no.rsquared)}
R["outliers"]


# ## 8. Save numbers and the dashboard model

# In[18]:


R["dashboard_model"] = {"features": FEATURES, "params": {k: float(v) for k, v in mB.params.items()},
                        "cov": mB.cov_params().values.tolist(), "cov_index": list(mB.cov_params().index),
                        "sigma2": float(mB.scale), "df_resid": float(mB.df_resid),
                        "t975": float(stats.t.ppf(0.975, mB.df_resid))}
with open("results.json", "w") as f: json.dump(R, f, indent=1, default=float)
print("Saved results.json")


# ## 9. Conclusions
# * Price is right-skewed; log(price) fixes most of the skew and makes residuals far more random.
# * Overall quality, living area, garage size and basement area all have coefficients clearly different from zero; full bathrooms add little once size is known.
# * The log-price linear model misses unseen houses by roughly the same amount it misses seen ones (no overfitting), and its 95% prediction intervals cover close to 95% of test houses.
# * The Random Forest predicts better on average but overfits; an interval built from its training errors covers far fewer than 95% of new houses. A held-out calibration set fixes that.
