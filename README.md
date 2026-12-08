# Econometric Dynamic Pricing & Price Elasticity Simulator

A revenue management and econometrics engine built with **Python**, **Statsmodels (Log-Log OLS)**, **SciPy**, **Matplotlib**, and **Streamlit** that estimates own-price and cross-price demand elasticities and solves for profit-maximizing retail prices under dynamic cost and competitor conditions.

🚀 **Live Demo:** [Try the Dynamic Pricing Simulator Here](https://oscar-dynamic-pricing.streamlit.app/)

## Econometric & Optimization Architecture
```mermaid
flowchart LR
    A[Historical Sales & Pricing Logs<br/>Own Price • Competitor • Seasonality] --> B[Log-Log OLS Regression<br/>Own & Cross-Price Elasticities]
    B --> C[Expected Demand Function Q(P)<br/>Market State Conditioning]
    C --> D[Non-Linear Profit Optimization<br/>SciPy Bounded Solver & Lerner Rule]
    D --> E[Streamlit Pricing Simulator<br/>Profit Concavity & Margin Lift]
```

## Project Structure
* `src/pricing_engine.py` — Simulates multi-year retail pricing history with seasonal and promotional shocks, fits a Log-Log OLS model via `statsmodels` to recover own-price ($\beta_1$) and cross-price ($\beta_2$) elasticities, benchmarks against the theoretical Lerner markup rule, and maximizes net profit $(P - c)Q(P)$ using `scipy.optimize.minimize_scalar`.
* `app.py` — Interactive Streamlit simulator allowing real-time adjustments to unit COGS, competitor pricing, seasonality index, and active promotions.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Constant-Elasticity Demand Specification:** Uses $\ln Q = \alpha + \beta_1 \ln P + \beta_2 \ln P_{\text{comp}} + \gamma X$ so regression coefficients directly represent percentage demand elasticities with full standard errors and p-values.
* **Economic Theory Validation:** Cross-checks numerical non-linear profit optimization against the analytical **Lerner Index markup formula** $P^* = \frac{c}{1 + 1/\beta_1}$.
* **Margin-Driven Decision Support:** Quantifies exact weekly net margin lift over historical average pricing across changing unit costs and competitor reactions.
<img width="928" height="406" alt="image" src="https://github.com/user-attachments/assets/7377ae8e-9ee6-4e1f-b9f0-554b6e5e4ea1" />
