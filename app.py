"""House Prices with Uncertainty - Streamlit dashboard.
Run locally:  pip install -r requirements.txt  then  streamlit run app.py
"""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(page_title="House Prices with Uncertainty", page_icon="🏠", layout="wide")

def P(path):
    """Use the file in its folder if it is there, otherwise the same file at the top of the repo."""
    return path if os.path.exists(path) else os.path.basename(path)


FEATURES = ["OverallQual", "GrLivArea", "GarageCars", "TotalBsmtSF", "FullBath"]


@st.cache_data
def load():
    return pd.read_csv(P("data/train.csv"))


@st.cache_resource
def fit(df):
    X, y = df[FEATURES], df["SalePrice"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    m = sm.OLS(np.log(y_tr), sm.add_constant(X_tr)).fit()
    pf = m.get_prediction(sm.add_constant(X_te)).summary_frame(alpha=0.05)
    lo, hi = np.exp(pf.obs_ci_lower.values), np.exp(pf.obs_ci_upper.values)
    coverage = float(np.mean((y_te.values >= lo) & (y_te.values <= hi)))
    test_rmse = float(np.sqrt(np.mean((y_te.values - np.exp(pf["mean"].values)) ** 2)))
    rf = RandomForestRegressor(n_estimators=50, random_state=42).fit(X_tr, y_tr)
    rf_train = float(np.sqrt(np.mean((y_tr - rf.predict(X_tr)) ** 2)))
    rf_test = float(np.sqrt(np.mean((y_te - rf.predict(X_te)) ** 2)))
    q_train = np.quantile(np.abs(y_tr - rf.predict(X_tr)), 0.95)
    rf_cov = float(np.mean(np.abs(y_te - rf.predict(X_te)) <= q_train))
    return m, coverage, test_rmse, rf_train, rf_test, rf_cov, len(y_te)


df = load()
model, coverage, test_rmse, rf_train, rf_test, rf_cov, n_test = fit(df)

st.title("House Prices with Uncertainty")
st.caption("Log-price multiple linear regression on 1,460 Ames (Iowa) house sales, Kaggle train.csv. Prices in US$.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Test houses inside 95% interval", f"{coverage*100:.1f}%")
c2.metric("Test RMSE (unseen houses)", f"${test_rmse:,.0f}")
c3.metric("R² on log price (train)", f"{model.rsquared:.2f}")
c4.metric("Random Forest test / train error", f"{rf_test/rf_train:.1f}x")

st.header("Predict a house")
left, right = st.columns([1, 1.2])
with left:
    qual = st.slider("Overall quality (1-10)", 1, 10, 6)
    area = st.slider("Above-ground living area (sq ft)", 400, 4000, 1500, 50)
    garage = st.slider("Garage size (cars)", 0, 4, 2)
    bsmt = st.slider("Basement area (sq ft)", 0, 3000, 1000, 50)
    bath = st.slider("Full bathrooms", 0, 3, 2)
x0 = pd.DataFrame([{"const": 1.0, "OverallQual": qual, "GrLivArea": area, "GarageCars": garage,
                    "TotalBsmtSF": bsmt, "FullBath": bath}])
sf = model.get_prediction(x0).summary_frame(alpha=0.05)
pred = float(np.exp(sf["mean"].iloc[0]))
pi = (float(np.exp(sf.obs_ci_lower.iloc[0])), float(np.exp(sf.obs_ci_upper.iloc[0])))
ci = (float(np.exp(sf.mean_ci_lower.iloc[0])), float(np.exp(sf.mean_ci_upper.iloc[0])))
with right:
    st.metric("Predicted sale price", f"${pred:,.0f}")
    st.write(f"**95% prediction interval (this one house):** ${pi[0]:,.0f} to ${pi[1]:,.0f}")
    st.write(f"**95% confidence interval (average of all such houses):** ${ci[0]:,.0f} to ${ci[1]:,.0f}")
    if area > 3500 or qual in (1, 2, 10):
        st.warning("Few houses like this in the data, so this prediction is less reliable.")
    st.caption("The prediction interval is wide because single houses vary a lot around the average. "
               "It is built on the log scale, so it is not symmetric.")

st.header("Data and model")
t1, t2, t3, t4 = st.tabs(["Price distribution", "Scatter plots", "Coefficients", "Model checks"])
with t1:
    st.image(P("figures/01_price_histogram.png"))
    s = df["SalePrice"]
    st.write(f"Mean ${s.mean():,.0f}, median ${s.median():,.0f}, SD ${s.std():,.0f}, "
             f"skewness {s.skew():.2f}; log(price) skewness {np.log(s).skew():.2f}.")
with t2:
    feat = st.selectbox("Feature", ["GrLivArea", "TotalBsmtSF", "OverallQual", "GarageCars"])
    st.scatter_chart(df, x=feat, y="SalePrice")
with t3:
    ct = pd.DataFrame({"coef (log)": model.params, "% effect per unit": (np.exp(model.params) - 1) * 100,
                       "95% CI low": model.conf_int()[0], "95% CI high": model.conf_int()[1], "p-value": model.pvalues})
    st.dataframe(ct.drop("const").style.format("{:.4g}"))
    st.caption("For GrLivArea and TotalBsmtSF the effect is per square foot; multiply by 100 for 100 sq ft.")
with t4:
    st.image(P("figures/03_residuals.png"))
    st.image(P("figures/04_overfitting.png"))
    st.image(P("figures/06_interval_coverage.png"))
    st.write(f"AI vs you: an interval built from the Random Forest's training errors covers only "
             f"{rf_cov*100:.1f}% of the {n_test} test houses, not 95%.")
