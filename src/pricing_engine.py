import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
import statsmodels.api as sm


def generate_retail_pricing_history(n_weeks: int = 180, seed: int = 42) -> pd.DataFrame:
  """Simula histórico semanal de precios propios, precios de competencia y demanda."""
  rng = np.random.default_rng(seed)
  weeks = np.arange(1, n_weeks + 1)

  # Estacionalidad anual y promociones
  seasonality = np.sin(2.0 * np.pi * (weeks % 52) / 52.0)
  promo_flag = rng.binomial(1, 0.22, size=n_weeks)

  # Precios históricos con variación experimental (base ~$55)
  own_price = np.round(
      55.0 * np.exp(rng.normal(0.0, 0.14, size=n_weeks)) * np.where(promo_flag == 1, 0.88, 1.0),
      2,
  )
  comp_price = np.round(56.5 * np.exp(rng.normal(0.0, 0.11, size=n_weeks)), 2)

  # Modelo generador Log-Log real:
  # Elasticidad precio propia = -1.85 | Elasticidad cruzada competencia = +0.62
  log_demand = (
      11.65
      - 1.85 * np.log(own_price)
      + 0.62 * np.log(comp_price)
      + 0.18 * seasonality
      + 0.14 * promo_flag
      + rng.normal(0.0, 0.08, size=n_weeks)
  )
  units_sold = np.maximum(np.round(np.exp(log_demand)), 10)

  return pd.DataFrame({
      "week": weeks,
      "own_price": own_price,
      "comp_price": comp_price,
      "seasonality": np.round(seasonality, 4),
      "promo_flag": promo_flag,
      "units_sold": units_sold,
  })


def estimate_and_optimize_pricing(
    unit_cost: float = 28.0,
    competitor_price: float = 56.0,
    seasonality_index: float = 0.0,
    promo_active: int = 0,
):
  """Ajusta regresión OLS Log-Log para elasticidades y maximiza el margen neto total."""
  df = generate_retail_pricing_history()

  df["ln_q"] = np.log(df["units_sold"])
  df["ln_p"] = np.log(df["own_price"])
  df["ln_p_comp"] = np.log(df["comp_price"])

  X = sm.add_constant(df[["ln_p", "ln_p_comp", "seasonality", "promo_flag"]])
  y = df["ln_q"]

  ols_model = sm.OLS(y, X).fit()

  alpha = float(ols_model.params["const"])
  own_elasticity = float(ols_model.params["ln_p"])
  cross_elasticity = float(ols_model.params["ln_p_comp"])
  beta_season = float(ols_model.params["seasonality"])
  beta_promo = float(ols_model.params["promo_flag"])
  r_squared = float(ols_model.rsquared)

  # Función de demanda esperada Q(P) bajo las condiciones actuales de mercado
  def expected_demand(price: float) -> float:
    ln_q_hat = (
        alpha
        + own_elasticity * np.log(max(price, 1e-3))
        + cross_elasticity * np.log(max(competitor_price, 1e-3))
        + beta_season * seasonality_index
        + beta_promo * promo_active
    )
    return float(np.exp(ln_q_hat))

  def expected_profit(price: float) -> float:
    return (price - unit_cost) * expected_demand(price)

  # Optimización no lineal del precio que maximiza el margen neto total
  min_price = unit_cost * 1.05
  max_price = max(unit_cost * 4.5, 130.0)
  opt_res = minimize_scalar(
      lambda p: -expected_profit(p),
      bounds=(min_price, max_price),
      method="bounded",
  )

  optimal_price = float(opt_res.x)
  optimal_demand = expected_demand(optimal_price)
  optimal_profit = expected_profit(optimal_price)
  optimal_revenue = optimal_price * optimal_demand

  # Precio de referencia actual (baseline histórico promedio ~$55)
  baseline_price = max(float(df["own_price"].mean()), unit_cost * 1.05)
  baseline_demand = expected_demand(baseline_price)
  baseline_profit = expected_profit(baseline_price)

  # Regla teórica de Lerner: P* = c / (1 + 1/E_p) para E_p < -1
  lerner_price = (
      unit_cost / (1.0 + (1.0 / own_elasticity)) if own_elasticity < -1.0 else optimal_price
  )

  # Curva de simulación de precios para visualización
  price_grid = np.linspace(min_price, max_price, 120)
  sim_df = pd.DataFrame({
      "price": price_grid,
      "expected_demand": [expected_demand(p) for p in price_grid],
      "expected_revenue": [p * expected_demand(p) for p in price_grid],
      "expected_profit": [expected_profit(p) for p in price_grid],
  })

  coef_table = pd.DataFrame({
      "Parameter": [
          "Intercept (α)",
          "Own-Price Elasticity (β₁)",
          "Cross-Price Elasticity (β₂)",
          "Seasonality Effect (γ₁)",
          "Promotion Lift (γ₂)",
      ],
      "Estimate": np.round(
          [alpha, own_elasticity, cross_elasticity, beta_season, beta_promo], 4
      ),
      "Std_Error": np.round(ols_model.bse.values, 4),
      "P_Value": [f"{p:.4e}" for p in ols_model.pvalues.values],
  })

  return {
      "history_df": df,
      "sim_df": sim_df,
      "coef_table": coef_table,
      "r_squared": r_squared,
      "own_elasticity": own_elasticity,
      "cross_elasticity": cross_elasticity,
      "optimal_price": optimal_price,
      "lerner_price": lerner_price,
      "optimal_demand": optimal_demand,
      "optimal_revenue": optimal_revenue,
      "optimal_profit": optimal_profit,
      "baseline_price": baseline_price,
      "baseline_profit": baseline_profit,
      "profit_lift_usd": optimal_profit - baseline_profit,
      "profit_lift_pct": ((optimal_profit - baseline_profit) / max(abs(baseline_profit), 1e-6)) * 100.0,
  }


if __name__ == "__main__":
  res = estimate_and_optimize_pricing()
  print(f"Log-Log R²: {res['r_squared']:.4f} | Own Elasticity: {res['own_elasticity']:.3f} | Cross Elasticity: {res['cross_elasticity']:+.3f}")
  print(f"Optimal Price: ${res['optimal_price']:.2f} (Lerner Rule: ${res['lerner_price']:.2f})")
  print(f"Optimal Weekly Profit: ${res['optimal_profit']:,.2f} ({res['profit_lift_pct']:+.2f}% vs. baseline)")
