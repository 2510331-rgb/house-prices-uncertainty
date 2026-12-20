# House Prices with Uncertainty

**Probability & Statistics, End-Semester Project 5** (Data Science, Section A, Dr. Zubair Akbar)  
Team: Alesha Ali (2510324) and Maryam Shabbir (2510331)

We predict house sale prices with multiple linear regression and, more importantly, say **how sure** we are: 95% confidence intervals for the coefficients and 95% prediction intervals for single houses. We then test whether those intervals really cover 95% of houses the model has never seen, and check an AI-suggested Random Forest for overfitting.

**GitHub repository:** https://github.com/2510331-rgb/house-prices-uncertainty  
**Live dashboard:** [paste Streamlit or dashboard link]  
**Demo video:** [paste video link]  
**Report:** [`report/House_Prices_Report.pdf`](report/House_Prices_Report.pdf) · **Slides:** [`slides/House_Prices_Slides.pptx`](slides/House_Prices_Slides.pptx) · **AI-use log:** [`docs/AI_Use_Log.md`](docs/AI_Use_Log.md)

## Key results

| | |
|---|---|
| Houses | 1,460 (1,168 train / 292 test, random_state = 42) |
| Price skewness | 1.88 (price) → 0.12 (log price) |
| Best linear model | log(price) on OverallQual, GrLivArea, GarageCars, TotalBsmtSF, FullBath |
| Test RMSE / MAE | $32.4k / $21.7k on unseen houses |
| One extra quality point | +13.0% price (95% CI 11.8% to 14.3%) |
| One extra garage space | about +$19,334 (95% CI $15,446 to $23,223), price model |
| 95% prediction interval coverage | **95.2%** of test houses inside |
| AI vs you | Random Forest test error is 2.1× its training error; its training-error interval covered only **74.0%** |

## Screenshots

Price distribution
![Price histogram](figures/01_price_histogram.png)

Price against features
![Scatter plots](figures/02_scatter_features.png)

Residual check
![Residuals](figures/03_residuals.png)

Overfitting check
![Train vs test](figures/04_overfitting.png)

95% prediction intervals on unseen houses
![Prediction intervals](figures/05_prediction_intervals.png)

AI vs you: does "95%" hold?
![Coverage](figures/06_interval_coverage.png)

<!-- Add a screenshot of your running dashboard as figures/dashboard.png and uncomment:
![Dashboard](figures/dashboard.png) -->

## Repository contents

```
house_prices_analysis.ipynb   main notebook (run top to bottom)
analysis.py                   same code as a plain Python script
app.py                        Streamlit dashboard
requirements.txt              Python packages
results.json                  every number used in the report
data/train.csv                Kaggle House Prices train.csv (Ames housing data)
figures/                      charts used in the report, slides and README
report/                       5-8 page report (Word + PDF)
slides/                       demo slides (PowerPoint + PDF)
docs/                         AI-use log, LinkedIn post
```

## How to run

```bash
pip install -r requirements.txt jupyter
jupyter notebook house_prices_analysis.ipynb   # run all cells
streamlit run app.py                           # opens the dashboard in your browser
```

## Data

`data/train.csv` is the public training file of Kaggle's *House Prices: Advanced Regression Techniques* competition, based on the Ames, Iowa housing data (De Cock, 2011, *Journal of Statistics Education*). Prices are in US dollars, sales from 2006 to 2010. The project brief mentions Pakistani listings; we used this open, well-documented dataset instead, so the dollar figures describe Ames, not Pakistan.

## Method in short

1. Descriptive statistics, histograms, skewness, log transform, 95% t-CI for the mean price (checked by hand).
2. Scatter plots and correlations for living area, basement area and overall quality.
3. Multiple linear regression (statsmodels) on price and on log(price): coefficients in plain words, 95% CIs, p-values.
4. Residual plots, Q-Q plot, Breusch-Pagan test.
5. 80/20 train/test split and 5-fold cross-validation; comparison with a Random Forest.
6. 95% prediction intervals and their real coverage on the test set.

## Limitations

Ames data (not Pakistan), only five features (no location or age), residuals not perfectly normal or constant, two outlier houses with a large effect, and association is not causation. Details in the report.
