import os
import sys
import matplotlib.pyplot as plt
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from pricing_engine import estimate_and_optimize_pricing

st.set_page_config(
    page_title="Dynamic Pricing & Elasticity Simulator", page_icon="🏷️", layout="wide"
)

st.title("🏷️ Econometric Dynamic Pricing & Price Elasticity Simulator")
st.markdown(
    "Revenue management and econometrics engine built with **Python**,"
    " **Statsmodels (Log-Log OLS)**, **SciPy**, and **Streamlit** to estimate"
    " own/cross-price elasticities and solve for profit-maximizing prices."
)

with st.sidebar:
  st.header("Unit Economics & Market State")
  unit_cost = st.slider("Unit Variable Cost — COGS ($)", 15.0, 55.0, 28.0, 1.0)
  comp_price = st.slider("Competitor Market Price ($)", 35.0, 85.0, 56.0, 1.0)
  season_idx = st.slider("Seasonal Demand Index (-1 Low to +1 Peak)", -1.0, 1.0, 0.0, 0.1)
  promo_on = st.checkbox("Active Promotional Campaign", value=False)

res = estimate_and_optimize_pricing(
    unit_cost=unit_cost,
    competitor_price=comp_price,
    seasonality_index=season_idx,
    promo_active=1 if promo_on else 0,
)

m1, m2, m3, m4 = st.columns(4)
m1.metric(
    "Profit-Maximizing Price",
    f"${res['optimal_price']:.2f}",
    f"Lerner Rule: ${res['lerner_price']:.2f}",
)
m2.metric(
    "Max Weekly Net Margin",
    f"${res['optimal_profit']:,.2f}",
    f"{res['profit_lift_pct']:+.2f}% vs. avg price (${res['baseline_price']:.2f})",
)
m3.metric("Own-Price Elasticity (β₁)", f"{res['own_elasticity']:.3f}")
m4.metric("Cross-Price Elasticity (β₂)", f"{res['cross_elasticity']:+.3f}")

st.divider()

col_left, col_right = st.columns([1.25, 1])

with col_left:
  st.subheader("1. Profit & Revenue Optimization Curve")
  sim_df = res["sim_df"]
  fig1, ax1 = plt.subplots(figsize=(6.8, 4.3), dpi=150)

  ax1.plot(
      sim_df["price"],
      sim_df["expected_profit"],
      color="#16a34a",
      linewidth=2.4,
      label="Expected Weekly Net Profit ($)",
  )
  ax1.plot(
      sim_df["price"],
      sim_df["expected_revenue"],
      color="#3b82f6",
      linestyle="--",
      linewidth=1.8,
      label="Expected Gross Revenue ($)",
  )
  ax1.axvline(
      res["optimal_price"],
      color="#dc2626",
      linestyle=":",
      linewidth=2.0,
      label=f"Optimal Price = ${res['optimal_price']:.2f}",
  )
  ax1.scatter(
      [res["optimal_price"]],
      [res["optimal_profit"]],
      color="#dc2626",
      s=65,
      zorder=5,
  )

  ax1.set_xlabel("Unit Retail Price ($)")
  ax1.set_ylabel("Weekly Financial Volume ($)")
  ax1.set_title("Profit Concavity & Optimal Price Point", fontsize=11, fontweight="bold")
  ax1.grid(True, linestyle="--", alpha=0.35)
  ax1.legend(fontsize=8.5)
  plt.tight_layout()
  st.pyplot(fig1)

with col_right:
  st.subheader("2. Estimated Demand Curve Q(P)")
  fig2, ax2 = plt.subplots(figsize=(6.0, 4.3), dpi=150)

  ax2.plot(
      sim_df["price"],
      sim_df["expected_demand"],
      color="#1d4ed8",
      linewidth=2.2,
      label="Log-Log Demand Curve Q(P)",
  )
  ax2.axvline(
      res["optimal_price"],
      color="#dc2626",
      linestyle=":",
      linewidth=1.8,
      label=f"Optimal Volume: {res['optimal_demand']:,.0f} units",
  )

  ax2.set_xlabel("Unit Retail Price ($)")
  ax2.set_ylabel("Expected Weekly Units Sold")
  ax2.set_title(f"Demand Response (Model R² = {res['r_squared']:.3f})", fontsize=11, fontweight="bold")
  ax2.grid(True, linestyle="--", alpha=0.35)
  ax2.legend(fontsize=8.5)
  plt.tight_layout()
  st.pyplot(fig2)

st.divider()

st.subheader("3. Econometric Log-Log OLS Regression Summary")
st.dataframe(res["coef_table"], use_container_width=True, hide_index=True)
