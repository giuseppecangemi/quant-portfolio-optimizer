from src.trading_signals_ui import render as render_trading_signals
import re
from src.kangemi_ai import render_optimization_k
from src.kangemi_factors_ai import render_factors_k

from pathlib import Path
import yfinance as yf

YFINANCE_CACHE = (
    Path.home()
    / ".cache"
    / "quant-portfolio-optimizer"
    / "yfinance"
)

YFINANCE_CACHE.mkdir(parents=True, exist_ok=True)
yf.set_tz_cache_location(str(YFINANCE_CACHE))
import streamlit as st
from src.backtest_registry import (
    allocation_csv, backtest_strategies, ml_backtest_configs, transaction_cost_row,
)
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import json
from datetime import datetime
from pathlib import Path

from src.ff3_attribution import compute_ff3_attribution, compute_ff5_attribution
from src.fama_french_5 import load_europe_ff5, load_us_ff5, fit_ff5, estimate_ff5_eur_returns
from src.eur_risk_free import EONIA_ESTR, ESTR_ONLY
from src.factor_currency import estimate_factor_returns, factors_for_backtest_signal
from src.portfolio_context import configure_portfolio, minimum_for, portfolio_settings
from src.data import get_prices as _get_raw_prices
from src.fama_french import (
    load_europe_ff3, load_us_ff3, fit_ff3, convert_eur_prices_to_usd,
    estimate_ff3_eur_returns,
)
from src.factors import calculate_capm, capm_expected_returns
from src.returns import calculate_returns, annualized_returns
from src.diversification_var import diversification_var
from src.risk import (
    annualized_volatility,
    covariance_matrix,
    portfolio_return,
    portfolio_volatility,
)
from src.optimization import (
    optimize_minimum_volatility,
    optimize_maximum_sharpe,
    optimize_risk_parity,
    optimize_hrp,
    hrp_cluster_order,
    risk_contributions,
    efficient_frontier,
)
from src.visualization import plot_efficient_frontier
from src.sec_historical import fetch_sec_fundamentals
from src.screening import (
    screen_universe,
    screen_prices_point_in_time,
    screen_tradable_point_in_time,
    screen_quant_point_in_time,
    load_pit_fundamentals,
    build_price_matrix,
)
from src.monte_carlo import extract_equity as mc_extract_equity, aligned_returns as mc_aligned_returns, simulate as mc_simulate
from src.transaction_costs import PRESETS as TRANSACTION_COST_PRESETS

from src.backtest import (
    calculate_drawdown,
    backtest_portfolio,
    calculate_backtest_metrics,
)
from src.robustness import STRATEGIES as ROBUSTNESS_STRATEGIES, run_rolling_robustness
from src.transaction_costs import PRESETS, CostAssumptions


@st.cache_data(ttl=86400, show_spinner=False)
def _cached_sec_historical(tickers, decision_dates):
    return fetch_sec_fundamentals(tickers, decision_dates)

def _fetch_historical_quant_fundamentals(market, universe, dates):
    if market != "USA":
        raise ValueError("SEC EDGAR supports US issuers only. Historical Italian Value/Quality requires a separate PIT provider; no substitute is used.")
    tickers = tuple(sorted(universe['ticker'].dropna().astype(str).unique()))
    dates = tuple(sorted({str(pd.Timestamp(x).date()) for x in dates}))
    with st.spinner(f"Downloading historical SEC fundamentals for {len(tickers)} US tickers at {len(dates)} selection dates..."):
        panel = _cached_sec_historical(tickers, dates)
    return panel

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Quant Portfolio Optimizer",
    page_icon="📈",
    layout="wide",
)

import sys


# =========================================================
# DATA
# =========================================================

PROJECT_DIR = Path(__file__).resolve().parent
INSTRUMENTS_FILE = PROJECT_DIR / "data" / "instruments.csv"
EXPERIMENTS_DIR = PROJECT_DIR / "saved_experiments"

instruments = pd.read_csv(INSTRUMENTS_FILE)

FTSE_MIB_TICKER = "FTSEMIB.MI"  # Legacy identifier, dynamically updated below.
ACTIVE_MARKETS = []
ACTIVE_BENCHMARK = "FTSEMIB.MI"

def factor_estimation_caption(model, result):
    observations = result["stats"]["Observations"]
    low, high = int(observations.min()), int(observations.max())
    count = f"{low:,}" if low == high else f"{low:,}–{high:,}"
    return (
        f"{model} estimation: {result['period']} · "
        f"{result['factor_observations']:,} dates in the factor archive · "
        f"{count} observations used per asset."
    )


def get_prices(tickers, period="5y", *, preserve_missing=False):
    """Adjusted prices for the active selection, in its configured currency."""
    return _get_raw_prices(tickers, period=period, preserve_missing=preserve_missing)


# =========================================================
# HELPERS
# =========================================================


def _json_safe(value):
    """
    Converte gli oggetti usati dall'app in una struttura JSON serializzabile.
    Mantiene esplicitamente DataFrame e Series così che ogni esperimento
    conservi anche tabelle, curve, matrici e storici dei pesi.

    NaN, +inf e -inf vengono convertiti in None perché non sono valori
    JSON validi quando allow_nan=False.
    """
    if value is None or value is pd.NA or value is pd.NaT:
        return None

    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None

    if isinstance(value, (str, int, bool)):
        return value

    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, np.generic):
        return _json_safe(value.item())

    if isinstance(value, np.ndarray):
        return {
            "__type__": "ndarray",
            "data": _json_safe(value.tolist()),
        }

    if isinstance(value, pd.Series):
        return {
            "__type__": "series",
            "attrs": _json_safe({key: value.attrs[key] for key in
                                 ("initial_capital", "transaction_log", "estimation_end", "risk_position_marks", "factor_risk_history", "exposure_log")
                                 if key in value.attrs}),
            "name": _json_safe(value.name),
            "index": [_json_safe(x) for x in value.index.tolist()],
            "data": [_json_safe(x) for x in value.tolist()],
        }

    if isinstance(value, pd.DataFrame):
        return {
            "__type__": "dataframe",
            "attrs": _json_safe({key: value.attrs[key] for key in
                                 ("initial_capital", "transaction_log", "estimation_end", "risk_position_marks", "factor_risk_history", "exposure_log")
                                 if key in value.attrs}),
            "index": [_json_safe(x) for x in value.index.tolist()],
            "columns": [_json_safe(x) for x in value.columns.tolist()],
            "data": [
                [_json_safe(cell) for cell in row]
                for row in value.to_numpy(dtype=object).tolist()
            ],
        }

    if isinstance(value, dict):
        return {
            str(key): _json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]

    if isinstance(value, (pd.Index, pd.api.extensions.ExtensionArray)):
        return _json_safe(value.tolist())

    if pd.api.types.is_scalar(value) and pd.isna(value):
        return None

    return str(value)


def _experiment_id():
    return datetime.now().strftime("EXP-%Y%m%d-%H%M%S-%f")


def _saved_cost_details(result):
    """Capture execution assumptions and trade logs without altering engine results."""
    if not isinstance(result, dict):
        return None
    # Walk-forward may contain one result per selection policy.
    if "max_sharpe_bt" not in result and "transaction_cost_summary" not in result:
        nested = {key: _saved_cost_details(value) for key, value in result.items()
                  if isinstance(value, dict)}
        return {key: value for key, value in nested.items() if value is not None} or None

    assumptions = result.get("transaction_cost_preset")
    if assumptions is not None:
        from dataclasses import asdict, is_dataclass
        assumption_values = asdict(assumptions) if is_dataclass(assumptions) else assumptions
    else:
        assumption_values = None

    curves = {
        "Maximum Sharpe": "max_sharpe_bt", "CAPM": "capm_bt",
        "FF3": "ff3_bt", "FF5": "ff5_bt",
        "Minimum Volatility": "min_vol_bt", "Risk Parity": "risk_parity_bt",
        "HRP": "hrp_bt", "Equal Weight": "equal_weight_bt",
    }
    logs = {}
    for label, key in curves.items():
        curve = result.get(key)
        if isinstance(curve, pd.DataFrame):
            log = curve.attrs.get("transaction_log")
            if isinstance(log, pd.DataFrame) and not log.empty:
                logs[label] = log.copy()

    return {
        "enabled": assumptions is not None,
        "assumptions": assumption_values,
        "summary": result.get("transaction_cost_summary", {}),
        "trade_logs": logs,
    }


def build_experiment_snapshot(
    experiment_name,
    market,
    selection_mode,
    tickers,
    risk_free_rate,
    capital,
    use_fractional_shares,
    use_max_weight,
    max_weight,
):
    """
    Crea una fotografia immutabile del run corrente.

    Il file contiene i cinque blocchi richiesti:
    Asset Selection, Portfolio Parameters, Portfolio Optimization,
    Factor Models e Backtesting.
    """
    now = datetime.now()
    experiment_id = _experiment_id()

    screening_state = st.session_state.get("screening_results")
    optimization_state = st.session_state.get("optimization_results")
    factor_state = st.session_state.get("factor_model_results")
    ff3_state = st.session_state.get("ff3_results")
    ff5_state = st.session_state.get("ff5_results")
    standard_state = st.session_state.get("standard_backtest_results")
    fixed_state = st.session_state.get("fixed_backtest_results")

    if isinstance(standard_state, dict):
        for run in (standard_state, standard_state.get("fixed"), standard_state.get("dynamic")):
            if isinstance(run, dict):
                complete_factor_attributions(run)
    if isinstance(fixed_state, dict):
        complete_factor_attributions(fixed_state)

    configured = portfolio_settings()
    selected_assets = (configured["assets"] if configured else
                       [{"ticker": ticker, "name": get_company_name(ticker)} for ticker in tickers])

    snapshot = {
        "experiment": {
            "id": experiment_id,
            "name": (
                experiment_name.strip()
                if experiment_name.strip()
                else experiment_id
            ),
            "saved_at": now.isoformat(),
            "app": "Quant Portfolio Optimizer",
            "schema_version": 1,
        },

        "asset_selection": {
            "market": market,
            "selection_mode": selection_mode,
            "selected_assets": selected_assets,
            "selected_tickers": list(tickers),
            "screening_results": screening_state,
        },

        "portfolio_parameters": {
            "market": market,
            "selection_mode": selection_mode,
            "risk_free_rate": risk_free_rate,
            "capital": capital,
            "use_fractional_shares": use_fractional_shares,
            "use_max_weight": use_max_weight,
            "max_weight": max_weight,
            "number_of_selected_assets": len(tickers),
        },

        "portfolio_optimization": optimization_state,

        "factor_models": factor_state,
        "fama_french_3": ff3_state,
        "fama_french_5": ff5_state,

        "backtesting": {
            "standard_walk_forward": standard_state,
            "fixed_horizon": fixed_state,
            "transaction_costs": {
                "standard_walk_forward": _saved_cost_details(standard_state),
                "fixed_horizon": _saved_cost_details(fixed_state),
            },
        },
    }

    if configured:
        snapshot["asset_selection"]["hybrid_universe"] = configured
        snapshot["portfolio_parameters"]["base_currency"] = configured["base_currency"]
    return _json_safe(snapshot)


def save_experiment_snapshot(snapshot):
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)

    experiment = snapshot["experiment"]
    experiment_id = experiment["id"]
    file_path = EXPERIMENTS_DIR / f"{experiment_id}.json"

    with file_path.open("w", encoding="utf-8") as f:
        json.dump(
            snapshot,
            f,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )

    return file_path


def list_saved_experiments():
    if not EXPERIMENTS_DIR.exists():
        return []

    experiments = []

    for file_path in sorted(
        EXPERIMENTS_DIR.glob("EXP-*.json"),
        reverse=True,
    ):
        try:
            with file_path.open("r", encoding="utf-8") as f:
                payload = json.load(f)

            meta = payload.get("experiment", {})
            params = payload.get("portfolio_parameters", {})
            asset_selection = payload.get("asset_selection", {})
            backtesting = payload.get("backtesting", {})

            standard = backtesting.get("standard_walk_forward")
            fixed = backtesting.get("fixed_horizon")

            experiments.append(
                {
                    "ID": meta.get("id", file_path.stem),
                    "Name": meta.get("name", file_path.stem),
                    "Saved At": meta.get("saved_at", ""),
                    "Market": params.get("market", ""),
                    "Selection": params.get("selection_mode", ""),
                    "Assets": params.get(
                        "number_of_selected_assets",
                        len(asset_selection.get("selected_tickers", [])),
                    ),
                    "Optimization": (
                        "Saved"
                        if payload.get("portfolio_optimization") is not None
                        else "—"
                    ),
                    "Factor Models": (
                        "Saved"
                        if payload.get("factor_models") is not None
                        else "—"
                    ),
                    "Standard BT": (
                        "Saved"
                        if standard is not None
                        else "—"
                    ),
                    "Fixed BT": (
                        "Saved"
                        if fixed is not None
                        else "—"
                    ),
                    "_path": str(file_path),
                }
            )

        except Exception:
            continue

    return experiments



def _json_restore(value):
    """Ricostruisce DataFrame, Series e ndarray salvati da _json_safe()."""
    if isinstance(value, list):
        return [_json_restore(item) for item in value]

    if not isinstance(value, dict):
        return value

    value_type = value.get("__type__")

    if value_type == "ndarray":
        return np.array(value.get("data", []))

    if value_type == "series":
        index = [_json_restore(x) for x in value.get("index", [])]
        data = [_json_restore(x) for x in value.get("data", [])]
        restored = pd.Series(
            data,
            index=index,
            name=_json_restore(value.get("name")),
        )

        restored.attrs.update(_json_restore(value.get("attrs", {})))
        return restored

    if value_type == "dataframe":
        index = [_json_restore(x) for x in value.get("index", [])]
        columns = [_json_restore(x) for x in value.get("columns", [])]
        data = [
            [_json_restore(cell) for cell in row]
            for row in value.get("data", [])
        ]
        restored = pd.DataFrame(data, index=index, columns=columns)
        restored.attrs.update(_json_restore(value.get("attrs", {})))
        return restored

    return {
        key: _json_restore(item)
        for key, item in value.items()
    }


def load_saved_experiment(file_path):
    with Path(file_path).open("r", encoding="utf-8") as f:
        return _json_restore(json.load(f))


def _saved_pct(value):
    try:
        return f"{float(value):.2%}"
    except (TypeError, ValueError):
        return "—"


def _saved_num(value, digits=2):
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def _saved_money(value):
    try:
        return f"€{float(value):,.2f}"
    except (TypeError, ValueError):
        return "—"


def _saved_table(df, percentage_columns=None, money_columns=None):
    if not isinstance(df, pd.DataFrame) or df.empty:
        st.info("No saved table is available for this section.")
        return

    fmt = {}
    for column in percentage_columns or []:
        if column in df.columns:
            fmt[column] = "{:.2%}"
    for column in money_columns or []:
        if column in df.columns:
            fmt[column] = "€{:,.2f}"

    if fmt:
        st.dataframe(df.style.format(fmt, na_rep="—"), use_container_width=True)
    else:
        st.dataframe(df, use_container_width=True)


def select_eur_rf_methodology(market, key, *, default=ESTR_ONLY):
    if market != "Borsa Italiana":
        return ESTR_ONLY
    labels = {
        ESTR_ONLY: "€STR only — Legacy baseline",
        EONIA_ESTR: "EONIA → €STR — Extended historical coverage",
    }
    return st.selectbox("EUR Risk-Free Methodology", list(labels), index=list(labels).index(default),
                        format_func=labels.__getitem__, key=key)


def add_factor_attributions(result, market, ff3_factors, ff5_factors, eurusd):
    configuration = result.get("selection_configuration")
    if market == "USA" and not configuration:
        return
    for model, compute, factors in (
        ("ff3", compute_ff3_attribution, ff3_factors),
        ("ff5", compute_ff5_attribution, ff5_factors),
    ):
        for strategy in (model, f"{model}_factor"):
            try:
                fx = eurusd
                if configuration:
                    from src.factor_currency import configured_factor_inputs, factor_covariance_available
                    from src.portfolio_context import configure_portfolio, portfolio_scope

                    history = result["risk_prices"]
                    with portfolio_scope():
                        configure_portfolio(configuration)
                        if not factor_covariance_available(history.columns):
                            raise ValueError("This attribution requires a common factor set. The assets use different regional sets.")
                        _, factors, fx, _, _ = next(configured_factor_inputs(history, factors, model, eurusd))
                result[f"{strategy}_performance_attribution"] = compute(
                    result[f"{strategy}_bt"], result[f"{model}_factor_cov_exposure_history" if strategy != model
                                                         else f"{model}_factor_exposure_history"],
                    factors, fx, eur_rf_mode=result.get("eur_rf_mode", ESTR_ONLY),
                )
            except (ValueError, KeyError, TypeError) as error:
                result[f"{strategy}_attribution_error"] = str(error)


def complete_factor_attributions(result):
    inputs = result.pop("_factor_attribution_inputs", None)
    if inputs is not None:
        add_factor_attributions(result, *inputs)


def render_factor_attribution(result, key_suffix=""):
    labels = {"ff3": "FF3", "ff5": "FF5",
              "ff3_factor": "FF3 Factor Cov", "ff5_factor": "FF5 Factor Cov"}
    models = [strategy for strategy in labels
              if (f"{strategy}_performance_attribution" in result
                  or f"{strategy}_attribution_error" in result)]
    if not models:
        return
    strategy = st.radio("Factor portfolio", models, format_func=labels.__getitem__,
                        horizontal=True, key=f"attribution_model_{key_suffix}")
    model = labels[strategy]
    attribution = result.get(f"{strategy}_performance_attribution")
    if not isinstance(attribution, dict):
        st.warning(result.get(f"{strategy}_attribution_error", "Attribution is unavailable."))
        return
    summary = attribution.get("summary")
    cumulative = attribution.get("cumulative")
    if not isinstance(summary, pd.Series) or not isinstance(cumulative, pd.DataFrame) or cumulative.empty:
        return
    covered = attribution.get("covered_days", 0)
    total = attribution.get("total_days", 0)
    st.caption(
        "Ex-post additive contributions in EUR, linked to initial capital. "
        "Factor loadings are frozen between rebalances; 'Unexplained' is the "
        "realized residual, not regression alpha. All factors and exposures are EUR-denominated. "
        f"Coverage: {covered}/{total} trading days."
    )
    last_covered = attribution.get("last_covered_date")
    last_factor = attribution.get("last_factor_date")
    if last_covered is not None:
        st.caption(f"Last attributed trading day: {pd.Timestamp(last_covered).date()} · "
                   f"Last available converted factor date: {pd.Timestamp(last_factor).date() if last_factor is not None else 'N/A'}")
    if covered != total:
        st.warning("Incomplete factor/FX coverage: attribution totals cover only matching dates, "
                   "Unattributed days are reported separately at their actual EUR P&L; "
                   "missing factor returns are not interpolated.")
    if "total_return" in attribution:
        total_return = float(attribution["total_return"])
        difference = float(attribution.get("reconciliation_difference", 0.0))
        cols = st.columns(3)
        cols[0].metric(f"{model} Total Return", f"{total_return*100:+.2f}%")
        cols[1].metric("Attribution Sum", f"{float(summary.sum())*100:+.2f} pp")
        cols[2].metric("Reconciliation Difference", f"{difference*100:+.6f} pp")
    table = summary.to_frame("Contribution (pp)") * 100
    st.dataframe(table.style.format({"Contribution (pp)": "{:+.2f}"}),
                 use_container_width=True)
    fig = go.Figure()
    for component in cumulative.columns:
        fig.add_trace(go.Scatter(x=cumulative.index,
                                 y=cumulative[component]*100,
                                 mode="lines", name=component))
    fig.update_layout(xaxis_title="Date", yaxis_title="Cumulative contribution (pp)",
                      hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True,
                    key=f"{strategy}_attr_{key_suffix}")


def render_factor_exposure_history(result, key_suffix=""):
    histories = {}
    for label, field in (
        ("FF3", "ff3_factor_exposure_history"),
        ("FF5", "ff5_factor_exposure_history"),
        ("FF3 Factor Cov", "ff3_factor_cov_exposure_history"),
        ("FF5 Factor Cov", "ff5_factor_cov_exposure_history"),
    ):
        history = result.get(field)
        if isinstance(history, pd.DataFrame) and not history.empty:
            histories[label] = history

    if not histories:
        return

    panel = st.expander("Factor Exposure History", key=f"factor_exposure_panel_{key_suffix}",
                        on_change="rerun")
    if not panel.open:
        return
    with panel:
        model = st.selectbox("Factor portfolio", list(histories),
                             key=f"factor_exposure_model_{key_suffix}")
        st.caption("Regression sensitivities weighted by the selected portfolio's target weights.")
        history = histories[model].copy()
        history.index = pd.to_datetime(history.index)
        history.index.name = "Rebalance Date"
        factors = [column for column in ("Market Beta", "SMB Exposure", "HML Exposure",
                                          "RMW Exposure", "CMA Exposure")
                   if column in history.columns]
        st.dataframe(history.style.format({column: "{:.3f}" for column in factors}),
                     use_container_width=True)
        if factors:
            figure = go.Figure()
            for column in factors:
                figure.add_trace(go.Scatter(x=history.index, y=history[column],
                                            name=column, mode="lines+markers"))
            figure.update_layout(xaxis_title="Rebalance Date", yaxis_title="Factor Loading",
                                 hovermode="x unified")
            st.plotly_chart(figure, use_container_width=True, key=f"factor_exposure_chart_{key_suffix}")


def render_factor_analysis(result, key_suffix=""):
    if "_factor_attribution_inputs" not in result and not any(value is not None and key.endswith((
        "_performance_attribution", "_attribution_error", "_exposure_history",
    )) for key, value in result.items()):
        return

    panel_key = f"factor_performance_panel_{key_suffix}"
    st.markdown(
        """
        <style>
        [class*="st-key-factor_performance_panel_"] summary:has(strong) {
            min-height: 3.75rem;
            padding-block: 0.75rem;
            padding-inline: 1rem;
            background: rgba(37, 99, 235, 0.16);
            border-inline-start: 4px solid #60a5fa;
        }
        [class*="st-key-factor_performance_panel_"] summary strong {
            font-size: 1.25rem;
            font-weight: 700;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    panel = st.expander("**Factor Performance Attribution**", key=panel_key, on_change="rerun")
    if not panel.open:
        return
    complete_factor_attributions(result)
    with panel:
        render_factor_attribution(result, key_suffix=key_suffix)
        render_factor_exposure_history(result, key_suffix=key_suffix)


def _render_saved_transaction_costs(result, saved_costs=None):
    """Render costs saved with an experiment; legacy experiments remain readable."""
    details = saved_costs if isinstance(saved_costs, dict) else {}
    summary = details.get("summary") or result.get("transaction_cost_summary", {})
    assumptions = details.get("assumptions")
    if assumptions is None:
        raw = result.get("transaction_cost_preset")
        from dataclasses import asdict, is_dataclass
        if is_dataclass(raw):
            assumptions = asdict(raw)

    st.markdown("##### Transaction Costs — Gross vs Net")
    if assumptions:
        st.caption(
            f"Commission: {float(assumptions.get('commission_rate', 0))*100:.3f}% "
            f"(minimum €{float(assumptions.get('min_commission', 0)):.2f}/order); "
            f"half-spread: {float(assumptions.get('half_spread_bps', 0)):g} bps; "
            f"slippage: {float(assumptions.get('slippage_bps', 0)):g} bps; "
            f"buy tax: {float(assumptions.get('buy_tax_rate', 0))*100:.3f}%."
        )
    elif not summary:
        st.caption("No transaction costs recorded for this experiment (legacy or zero-cost run).")
        return
    else:
        st.caption("Cost parameters were not saved explicitly in this legacy experiment.")

    if isinstance(summary, dict) and summary:
        table = pd.DataFrame.from_dict(summary, orient="index")
        st.dataframe(table.round(2), use_container_width=True)
    logs = details.get("trade_logs", {})
    if isinstance(logs, dict) and logs:
        with st.expander("Transaction orders and rebalance costs"):
            for label, log in logs.items():
                if isinstance(log, pd.DataFrame) and not log.empty:
                    st.markdown(f"**{label}**")
                    st.dataframe(log, use_container_width=True)


def _render_saved_backtest_summary(result, title, saved_costs=None):
    if not isinstance(result, dict):
        st.info(f"No saved {title} results.")
        return

    st.markdown(f"#### {title}")
    _render_saved_transaction_costs(result, saved_costs)

    meta_cols = st.columns(4)
    meta_cols[0].metric(
        "Estimation Window",
        result.get("lookback_label", "—"),
    )
    meta_cols[1].metric(
        "Backtest Period",
        result.get("period_label", "—"),
    )
    meta_cols[2].metric(
        "Rebalancing",
        result.get("rebalance_label", "—"),
    )
    meta_cols[3].metric(
        "Initial Capital",
        _saved_money(result.get("capital")),
    )

    comparison = {}
    metric_map = [
        ("Maximum Sharpe", "max_bt_metrics"),
        ("CAPM Maximum Sharpe", "capm_bt_metrics"),
        ("FF3 Maximum Sharpe", "ff3_bt_metrics"),
        ("FF3 Factor Cov Maximum Sharpe", "ff3_factor_bt_metrics"),
        ("FF5 Factor Cov Maximum Sharpe", "ff5_factor_bt_metrics"),
        ("FF5 Maximum Sharpe", "ff5_bt_metrics"),
        ("Minimum Volatility", "min_bt_metrics"),
        ("Risk Parity", "risk_parity_bt_metrics"),
        ("HRP", "hrp_bt_metrics"),
        ("Equal Weight", "equal_bt_metrics"),
        ("Benchmark", "ftse_bt_metrics"),
    ]

    for label, key in metric_map:
        metrics = result.get(key)
        if isinstance(metrics, dict):
            comparison[label] = metrics

    if comparison:
        comparison_df = pd.DataFrame(comparison).T

        formatters = {}
        for column in comparison_df.columns:
            if (
                "Return" in str(column)
                or "Volatility" in str(column)
                or "Drawdown" in str(column)
                or str(column) == "CAGR"
            ):
                formatters[column] = "{:.2%}"
            elif "Sharpe" in str(column) or "Sortino" in str(column):
                formatters[column] = "{:.2f}"
            elif str(column) == "Final Value":
                formatters[column] = "€{:,.2f}"

        st.dataframe(
            comparison_df.style.format(formatters, na_rep="—"),
            use_container_width=True,
        )

    growth_map = [
        ("Maximum Sharpe", "max_sharpe_bt"),
        ("CAPM Maximum Sharpe", "capm_bt"),
        ("FF3 Maximum Sharpe", "ff3_bt"),
        ("FF3 Factor Cov Maximum Sharpe", "ff3_factor_bt"),
        ("FF5 Factor Cov Maximum Sharpe", "ff5_factor_bt"),
        ("FF5 Maximum Sharpe", "ff5_bt"),
        ("Minimum Volatility", "min_vol_bt"),
        ("Risk Parity", "risk_parity_bt"),
        ("HRP", "hrp_bt"),
        ("Equal Weight", "equal_weight_bt"),
        ("Benchmark", "ftse_mib_bt"),
    ]

    growth = pd.DataFrame()

    for label, key in growth_map:
        backtest_data = result.get(key)

        # I motori di backtest salvano le curve come DataFrame
        # con la colonna "Portfolio Value". Supportiamo anche
        # Series per compatibilità con eventuali esperimenti legacy.
        if isinstance(backtest_data, pd.DataFrame) and not backtest_data.empty:
            if "Portfolio Value" in backtest_data.columns:
                s = backtest_data["Portfolio Value"].copy()
            elif backtest_data.shape[1] == 1:
                s = backtest_data.iloc[:, 0].copy()
            else:
                continue

        elif isinstance(backtest_data, pd.Series) and not backtest_data.empty:
            s = backtest_data.copy()

        else:
            continue

        try:
            s.index = pd.to_datetime(s.index)
        except Exception:
            pass

        growth[label] = s

    render_factor_analysis(result, key_suffix=f"saved_{title}")

    if not growth.empty:
        st.markdown("##### Portfolio Growth")

        # Ricostruisce il solo grafico Growth del backtest salvato.
        # I dati sono già persistiti nello snapshot JSON come equity curves,
        # quindi il grafico resta disponibile anche riaprendo l'esperimento.
        growth_fig = go.Figure()

        for column in growth.columns:
            growth_fig.add_trace(
                go.Scatter(
                    x=growth.index,
                    y=growth[column],
                    mode="lines",
                    name=column,
                )
            )

        initial_capital = result.get("capital")
        if initial_capital is not None:
            growth_fig.add_hline(
                y=initial_capital,
                line_dash="dash",
                line_width=1,
                line_color="rgba(255, 255, 255, 0.45)",
                annotation_text=(
                    f"Initial Capital · €{float(initial_capital):,.0f}"
                ),
                annotation_position="top left",
            )

        growth_fig.update_layout(
            title="Portfolio Growth",
            xaxis_title="Date",
            yaxis_title="Portfolio Value (€)",
            hovermode="x unified",
            legend_title_text="Strategy",
        )

        st.plotly_chart(
            growth_fig,
            use_container_width=True,
            key=f"saved_growth_{title}",
        )


def render_saved_experiment(payload):
    meta = payload.get("experiment", {})
    selection = payload.get("asset_selection", {})
    params = payload.get("portfolio_parameters", {})
    optimization = payload.get("portfolio_optimization")
    factors = payload.get("factor_models")
    ff3_saved = payload.get("fama_french_3")
    ff5_saved = payload.get("fama_french_5")
    backtesting = payload.get("backtesting", {})

    st.subheader(meta.get("name", meta.get("id", "Saved Experiment")))
    st.caption(
        f"{meta.get('id', '')} · Saved "
        f"{str(meta.get('saved_at', ''))[:19].replace('T', ' ')}"
    )

    # =========================================================
    # ASSET SELECTION
    # =========================================================
    with st.expander("Asset Selection", expanded=True):
        cols = st.columns(4)
        cols[0].metric("Market", selection.get("market", "—"))
        cols[1].metric("Mode", selection.get("selection_mode", "—"))
        cols[2].metric(
            "Selected Assets",
            len(selection.get("selected_tickers", [])),
        )

        screening = selection.get("screening_results")
        top_n = screening.get("top_n") if isinstance(screening, dict) else None
        cols[3].metric("Top N", top_n if top_n is not None else "—")

        assets = selection.get("selected_assets", [])
        if assets:
            asset_df = pd.DataFrame(assets)
            asset_df.columns = [
                "Ticker" if c == "ticker" else
                "Company" if c == "name" else c
                for c in asset_df.columns
            ]
            st.markdown("##### Selected Assets")
            st.dataframe(asset_df, use_container_width=True, hide_index=True)

        if isinstance(screening, dict):
            screening_table = screening.get("table")
            if isinstance(screening_table, pd.DataFrame):
                st.markdown("##### Screening Ranking")
                st.dataframe(screening_table, use_container_width=True)

    # =========================================================
    # PORTFOLIO PARAMETERS
    # =========================================================
    with st.expander("Portfolio Parameters", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Capital", _saved_money(params.get("capital")))
        c2.metric(
            "Risk-Free Rate",
            _saved_pct(params.get("risk_free_rate")),
        )
        c3.metric(
            "Max Weight",
            _saved_pct(params.get("max_weight"))
            if params.get("use_max_weight")
            else "No cap",
        )
        c4.metric(
            "Fractional Shares",
            "Yes" if params.get("use_fractional_shares") else "No",
        )

    # =========================================================
    # PORTFOLIO OPTIMIZATION
    # =========================================================
    with st.expander("Portfolio Optimization", expanded=True):
        if not isinstance(optimization, dict):
            st.info("Portfolio Optimization had not been run when this experiment was saved.")
        else:
            st.caption(
                f"Historical period: {optimization.get('period', '—')}"
            )

            summary = pd.DataFrame(
                {
                    "Minimum Volatility": {
                        "Expected Return": optimization.get("min_return"),
                        "Volatility": optimization.get("min_volatility"),
                        "Sharpe": optimization.get("min_sharpe"),
                    },
                    "Maximum Sharpe": {
                        "Expected Return": optimization.get("max_return"),
                        "Volatility": optimization.get("max_volatility"),
                        "Sharpe": optimization.get("max_sharpe"),
                    },
                    "Risk Parity": {
                        "Expected Return": optimization.get("risk_parity_return"),
                        "Volatility": optimization.get("risk_parity_volatility"),
                        "Sharpe": optimization.get("risk_parity_sharpe"),
                    },
                    "HRP": {
                        "Expected Return": optimization.get("hrp_return"),
                        "Volatility": optimization.get("hrp_volatility"),
                        "Sharpe": optimization.get("hrp_sharpe"),
                    },
                }
            ).T

            st.markdown("##### Strategy Summary")
            st.dataframe(
                summary.style.format(
                    {
                        "Expected Return": "{:.2%}",
                        "Volatility": "{:.2%}",
                        "Sharpe": "{:.2f}",
                    },
                    na_rep="—",
                ),
                use_container_width=True,
            )

            allocation_tabs = st.tabs(
                [
                    "Maximum Sharpe",
                    "Minimum Volatility",
                    "Risk Parity",
                    "HRP",
                ]
            )
            allocation_keys = [
                "max_table",
                "min_table",
                "risk_parity_table",
                "hrp_table",
            ]

            for tab, key in zip(allocation_tabs, allocation_keys):
                with tab:
                    table = optimization.get(key)
                    if isinstance(table, pd.DataFrame):
                        st.dataframe(table, use_container_width=True)
                    else:
                        st.info("No saved allocation table.")

    # =========================================================
    # FACTOR MODELS
    # =========================================================
    with st.expander("Factor Models", expanded=True):
        if not isinstance(factors, dict):
            st.info("Factor Models had not been run when this experiment was saved.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Model", "CAPM")
            c2.metric(
                "Expected Return",
                _saved_pct(factors.get("return")),
            )
            c3.metric(
                "Volatility",
                _saved_pct(factors.get("volatility")),
            )
            c4.metric(
                "Sharpe",
                _saved_num(factors.get("sharpe")),
            )

            capm_table = factors.get("table")
            if isinstance(capm_table, pd.DataFrame):
                st.markdown("##### CAPM Maximum Sharpe Allocation")
                st.dataframe(capm_table, use_container_width=True)

            stats = factors.get("stats")
            if isinstance(stats, pd.DataFrame):
                st.markdown("##### CAPM Asset Statistics")
                st.dataframe(
                    stats.style.format(
                        {
                            "Beta": "{:.2f}",
                            "Alpha": "{:.2%}",
                            "R Squared": "{:.2f}",
                            "Market Correlation": "{:.2f}",
                            "Historical Return": "{:.2%}",
                            "CAPM Expected Return": "{:.2%}",
                        },
                        na_rep="—",
                    ),
                    use_container_width=True,
                )

        # FF3 is saved separately from the CAPM results for backward compatibility.
        if isinstance(ff3_saved, dict):
            st.markdown("#### FF3 Maximum Sharpe Portfolio")
            st.caption(f"Historical estimation period: {ff3_saved.get('period', '—')}")
            ff3_metrics = st.columns(3)
            ff3_metrics[0].metric("Expected Return", _saved_pct(ff3_saved.get("return")))
            ff3_metrics[1].metric("Volatility", _saved_pct(ff3_saved.get("volatility")))
            ff3_metrics[2].metric("Sharpe Ratio", _saved_num(ff3_saved.get("sharpe")))

            ff3_allocation = ff3_saved.get("table")
            if isinstance(ff3_allocation, pd.DataFrame) and not ff3_allocation.empty:
                st.markdown("##### FF3 Portfolio Allocation")
                allocation_format = {
                    "Weight": "{:.2%}", "Target Amount": "€{:,.2f}",
                    "Price": "€{:,.2f}", "Invested": "€{:,.2f}",
                }
                allocation_format = {k: v for k, v in allocation_format.items()
                                     if k in ff3_allocation.columns}
                st.dataframe(ff3_allocation.style.format(allocation_format),
                             use_container_width=True, hide_index=True)

            ff3_stats_saved = ff3_saved.get("stats")
            if isinstance(ff3_stats_saved, pd.DataFrame) and not ff3_stats_saved.empty:
                st.markdown("##### FF3 Asset Statistics")
                st.dataframe(ff3_stats_saved.style.format(precision=3),
                             use_container_width=True)

    # =========================================================
    if isinstance(ff5_saved, dict):
        st.markdown("#### FF5 Maximum Sharpe Portfolio")
        ff5_saved_cols = st.columns(3)
        ff5_saved_cols[0].metric("Expected Return", _saved_pct(ff5_saved.get("return")))
        ff5_saved_cols[1].metric("Volatility", _saved_pct(ff5_saved.get("volatility")))
        ff5_saved_cols[2].metric("Sharpe Ratio", _saved_num(ff5_saved.get("sharpe")))
        ff5_saved_table = ff5_saved.get("table")
        if isinstance(ff5_saved_table, pd.DataFrame) and not ff5_saved_table.empty:
            st.dataframe(ff5_saved_table, use_container_width=True)
        ff5_saved_stats = ff5_saved.get("stats")
        if isinstance(ff5_saved_stats, pd.DataFrame) and not ff5_saved_stats.empty:
            st.dataframe(ff5_saved_stats, use_container_width=True)

    # BACKTESTING
    # =========================================================
    with st.expander("Backtesting", expanded=True):
        standard = backtesting.get("standard_walk_forward")
        fixed = backtesting.get("fixed_horizon")
        saved_costs = backtesting.get("transaction_costs") or {}
        standard_costs = saved_costs.get("standard_walk_forward") or {}
        fixed_costs = saved_costs.get("fixed_horizon")

        if standard is None and fixed is None:
            st.info("Backtesting had not been run when this experiment was saved.")
        else:
            if isinstance(standard, dict):
                # New format: {"fixed": result, "dynamic": result}
                if "max_sharpe_bt" not in standard:
                    for policy, result in standard.items():
                        if isinstance(result, dict):
                            policy_label = result.get(
                                "selection_policy_label",
                                "Fixed at Backtest Start"
                                if policy == "fixed"
                                else "Re-screen at Every Rebalance",
                            )
                            _render_saved_backtest_summary(
                                result,
                                f"Standard Walk-Forward · {policy_label}",
                                standard_costs.get(policy),
                            )
                else:
                    _render_saved_backtest_summary(
                        standard,
                        "Standard Walk-Forward",
                        standard_costs,
                    )

            if isinstance(fixed, dict):
                st.divider()
                _render_saved_backtest_summary(
                    fixed,
                    "Fixed Horizon",
                    fixed_costs,
                )
            if isinstance(standard, dict) and isinstance(fixed, dict):
                render_backtesting_comparison(standard, fixed, key_prefix=f"saved_{meta.get('id', 'experiment')}")


def get_company_name(ticker):
    match = instruments[instruments["ticker"] == ticker]
    if not match.empty:
        return match.iloc[0]["name"]
    return ticker


def colored_metric(label, value, color):

    # =====================================================
    # DO NOT MODIFY THESE COLORS
    # =====================================================

    colors = {
        "green": {
            "bg": "rgba(34, 197, 94, 0.09)",
            "border": "rgba(34, 197, 94, 0.13)",
        },
        "red": {
            "bg": "rgba(239, 68, 68, 0.09)",
            "border": "rgba(239, 68, 68, 0.13)",
        },
        "blue": {
            "bg": "rgba(56, 189, 248, 0.09)",
            "border": "rgba(56, 189, 248, 0.13)",
        },
        "purple": {
            "bg": "rgba(168, 85, 247, 0.09)",
            "border": "rgba(168, 85, 247, 0.13)",
        },
        "yellow": {
            "bg": "rgba(245, 158, 11, 0.09)",
            "border": "rgba(245, 158, 11, 0.13)",
        },
    }

    c = colors[color]

    html = (
        f'<div class="kangemi-colored-metric" style="'
        f'background:{c["bg"]};'
        f'border:1px solid {c["border"]};'
        f'border-radius:9px;'
        f'padding:13px 14px;'
        f'min-height:82px;'
        f'box-sizing:border-box;'
        f'">'
        f'<div style="'
        f'font-size:0.72rem;'
        f'opacity:0.72;'
        f'margin-bottom:7px;'
        f'">'
        f'{label}'
        f'</div>'
        f'<div style="'
        f'font-size:1.55rem;'
        f'font-weight:600;'
        f'line-height:1.15;'
        f'">'
        f'{value}'
        f'</div>'
        f'</div>'
    )

    st.markdown(html, unsafe_allow_html=True)


def portfolio_allocation_title():
    st.markdown(
        """
        <div style="
            margin-top:16px;
            margin-bottom:8px;
            font-size:0.95rem;
            font-weight:500;
        ">
            Portfolio allocation
        </div>
        """,
        unsafe_allow_html=True,
    )


def prepare_portfolio_table(
    weights,
    prices,
    capital,
    use_fractional_shares,
):

    df = weights.rename("Weight").to_frame()

    df.insert(
        0,
        "Company",
        [get_company_name(ticker) for ticker in df.index],
    )

    df["Target Amount"] = df["Weight"] * capital

    execution_close = prices.attrs.get("execution_close")
    df["Price"] = (pd.Series(execution_close, dtype=float) if execution_close else prices.iloc[-1]).reindex(df.index)
    if execution_close and (df.Price.isna().any() or df.Price.le(0).any()):
        raise ValueError("Missing executable common-currency closing prices.")
    if use_fractional_shares:
        df["Quantity"] = (
            df["Target Amount"] / df["Price"]
        )
    else:
        df["Quantity"] = (
            df["Target Amount"] / df["Price"]
        ).fillna(0).astype(int)

    df["Invested"] = (
        df["Quantity"] * df["Price"]
    )

    df = df.sort_values(
        by="Invested",
        ascending=False,
    )

    if config := portfolio_settings():
        from src.hybrid_portfolio import annotate_allocation
        df = annotate_allocation(df, capital, config)

    return df


def style_portfolio_table(
    df,
    use_fractional_shares,
):

    styled_df = df.style

    # =====================================================
    # DO NOT MODIFY THESE COLORS
    # =====================================================

    def make_heatmap(
        column,
        rgb,
        min_alpha=0.06,
        max_alpha=0.32,
    ):

        positive_values = df.loc[
            df[column] > 0,
            column,
        ]

        if positive_values.empty:
            return None

        min_value = positive_values.min()
        max_value = positive_values.max()

        def color_cell(value):

            if value <= 0:
                return ""

            if max_value == min_value:
                intensity = 1.0
            else:
                intensity = (
                    (value - min_value)
                    / (max_value - min_value)
                )

            alpha = (
                min_alpha
                + (max_alpha - min_alpha)
                * intensity
            )

            return (
                f"background-color: rgba({rgb}, {alpha:.3f}); "
                "color: #ffffff; "
                "font-weight: 600;"
            )

        return color_cell

    # Weight -> Purple
    weight_color = make_heatmap(
        "Weight",
        "168, 85, 247",
    )

    if weight_color is not None:
        styled_df = styled_df.map(
            weight_color,
            subset=["Weight"],
        )

    # Price -> Green
    price_color = make_heatmap(
        "Price",
        "34, 197, 94",
    )

    if price_color is not None:
        styled_df = styled_df.map(
            price_color,
            subset=["Price"],
        )

    # Quantity -> Blue
    quantity_color = make_heatmap(
        "Quantity",
        "56, 189, 248",
    )

    if quantity_color is not None:
        styled_df = styled_df.map(
            quantity_color,
            subset=["Quantity"],
        )

    # Quantity = 0 -> entire row red
    def highlight_zero_quantity(row):

        if row["Quantity"] == 0:
            return [
                (
                    "background-color: rgba(239, 68, 68, 0.13); "
                    "color: #ffb4b4;"
                )
            ] * len(row)

        return [""] * len(row)

    styled_df = styled_df.apply(
        highlight_zero_quantity,
        axis=1,
    )

    styled_df = styled_df.format(
        {
            "Weight": "{:.2%}",
            "Target Amount": "€{:,.2f}",
            "Price": "€{:,.2f}",
            "Quantity": (
                "{:.4f}"
                if use_fractional_shares
                else "{:.0f}"
            ),
            "Invested": "€{:,.2f}",
        }
    )

    if "Minimum weight" in df:
        styled_df = styled_df.format({"Minimum weight": "{:.2%}", "Effective weight": "{:.2%}"})
        styled_df = styled_df.map(lambda value: "background-color:#7f2637;color:#fff" if value else "",
                                  subset=["Below minimum"])

    return styled_df


def capture_portfolio_configuration(tickers, market):
    screening = st.session_state.get("screening_results") or {}
    quant = selection_mode == "Quant Selection"
    configured = portfolio_settings()
    return {
        **({"effective_universe": configured} if configured else {}),
        "selection_mode": selection_mode,
        "market": market,
        "universe": list(current_market_instruments["ticker"]) if quant else list(tickers),
        "screening_period": screening.get("period") if quant else None,
        "top_n": screening.get("top_n") if quant else None,
        "active_factors": screening.get("active_factors", []) if quant else [],
        "screening_market_matches": not quant or screening.get("market") == market,
    }


def download_portfolio_weights(weights, portfolio_key, result=None, prefix=""):
    if result is not None:
        from src.trading_signals_ui import stage as stage_trading_portfolio
        expected = result.get("expected_returns_eur", result.get("expected_returns"))
        cov = result["covariance"]
        metadata = {
            "configuration": {
                **result["selection_configuration"],
                "period": result["period"], "currency": "EUR",
                "optimizer": {"min":"Minimum Volatility", "max":"Maximum Sharpe",
                              "risk_parity":"Risk Parity", "hrp":"HRP"}.get(portfolio_key, "Maximum Sharpe"),
                "return_model": portfolio_key.split("_")[0].upper() if not prefix else "Historical",
                "covariance_method": "Factor" if portfolio_key.endswith("factor_cov") else "Historical",
                "risk_free_rate": result.get("risk_free_rate"),
                "max_weight": result.get("max_weight"),
            } if "selection_configuration" in result else None,
            "period": result["period"], "currency": "EUR",
            "optimized_at": result.get("optimized_at"),
            "risk_free_rate": result.get("risk_free_rate"),
            "max_weight": result.get("max_weight"),
            "expected_returns": expected.to_json() if expected is not None else None,
            "covariance": cov.to_json(orient="split") if hasattr(cov, "to_json") else cov.tolist(),
            "covariance_method": "Factor" if portfolio_key.endswith("factor_cov") else "Historical",
            "return_model": portfolio_key.split("_")[0].upper() if not prefix else "Historical",
            "expected_return": float(result[prefix + "return"]),
            "volatility": float(result[prefix + "volatility"]),
            "sharpe": float(result[prefix + "sharpe"]),
            "factor_statistics": result["stats"].to_json(orient="split") if "stats" in result else None,
        }
        configuration = (metadata["configuration"] or {}).get("effective_universe")
        requirements = {item["ticker"]: item["minimum"] for item in configuration["assets"]} if configuration else {}
        if any(weights.get(ticker, 0.) < lower - 1e-8 for ticker, lower in requirements.items()):
            st.button("Activate in Trading Signals", key=f"stage_trading_{portfolio_key}", disabled=True,
                      help="This allocation does not satisfy the individual minimum weights.")
        else:
            stage_trading_portfolio(weights, portfolio_key,
                                    {t: get_company_name(t) for t in weights.index}, metadata)

    export = weights.rename("Target Weight").rename_axis("Ticker").to_frame()
    export.insert(0, "Instrument", [get_company_name(ticker) for ticker in export.index])
    st.download_button(
        "Download Portfolio Weights (CSV)",
        data=export.to_csv().encode("utf-8-sig"),
        file_name=f"portfolio_weights_{portfolio_key}.csv",
        mime="text/csv", key=f"portfolio_weights_export_{portfolio_key}", on_click="ignore",
    )


    if result is not None and st.checkbox(
        "Show asset correlation matrix", key=f"portfolio_correlation_{portfolio_key}"
    ):
        import plotly.express as px

        held = weights[weights > 1e-10].sort_values(ascending=False).index
        prices = result.get("prices")
        if len(held) < 2:
            st.info("At least two assets with positive weights are needed.")
        elif not isinstance(prices, pd.DataFrame) or not held.isin(prices.columns).all():
            st.info("Run the analysis again to obtain the historical prices for this portfolio.")
        else:
            returns = prices.loc[:, held].sort_index().pct_change(fill_method=None)
            returns = returns.where(returns.abs() < float("inf"))
            correlation = returns.corr(method="pearson", min_periods=2)
            if not correlation.notna().any().any():
                st.info("Insufficient valid returns to estimate correlations.")
            else:
                st.caption("Pearson correlations of historical daily returns for assets with positive portfolio weights.")
                figure = px.imshow(
                    correlation, zmin=-1, zmax=1, aspect="auto",
                    color_continuous_scale=["#d97706", "#161b26", "#2563eb"],
                    labels={"color": "Pearson r", "x": "", "y": ""},
                )
                figure.update_layout(template="plotly_dark")
                st.plotly_chart(figure, key=f"portfolio_correlation_chart_{portfolio_key}")


def display_portfolio_table(
    df,
    use_fractional_shares,
    covariance=None,
):
    if covariance is not None:
        from src.component_var import allocation_var
        try:
            df, total_var = allocation_var(df, covariance)
            st.caption(f"Executed allocation VaR · 1D 99% · €{total_var:,.2f}")
        except ValueError as exc:
            st.caption(f"Component VaR unavailable: {exc}")
            df = df.assign(**{"Marginal VaR (%)": float("nan"), "Component VaR (€)": float("nan")})

    styled_table = style_portfolio_table(
        df,
        use_fractional_shares,
    )

    st.dataframe(
        styled_table,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Company": st.column_config.TextColumn(
                "Instrument",
                width="small",
                help="Nome completo dello strumento",
            ),
            "Weight": st.column_config.Column(
                "Weight",
                width="small",
            ),
            "Target Amount": st.column_config.Column(
                "Target Amount",
                width="small",
            ),
            "Price": st.column_config.Column(
                "Price",
                width="small",
            ),
            "Quantity": st.column_config.Column(
                "Quantity",
                width="small",
            ),
            "Marginal VaR (%)": st.column_config.NumberColumn(
                format="%.4f%%", help="Change in one-day 99% VaR per additional euro of exposure, shown in percent."),
            "Component VaR (€)": st.column_config.NumberColumn(
                format="€%.2f", help="Signed contribution to VaR based on the executed amount."),
            "Invested": st.column_config.Column(
                "Invested",
                width="small",
            ),
        },
    )


def _comparison_equity(result, key="ff3_bt"):
    data = result.get(key)
    if not isinstance(data, (pd.Series, pd.DataFrame)):
        return None
    if isinstance(data, pd.DataFrame):
        if "Portfolio Value" not in data.columns:
            return None
        data = data["Portfolio Value"]
    out = data.copy().astype(float)
    out.index = pd.to_datetime(out.index).normalize()
    out = out[~out.index.duplicated(keep="last")].sort_index().dropna()
    return out if len(out) >= 2 and (out > 0).all() else None


def _comparison_diagnostics(result, model="ff3"):
    history = result.get(f"{model}_weights_history")
    if not isinstance(history, pd.DataFrame) or history.empty:
        return None
    weights = history.fillna(0.0).astype(float)
    first = weights.iloc[0]
    first = first[first > 1e-10].sort_values(ascending=False)
    if first.empty:
        return None
    return {
        "Active assets at inception": int(len(first)),
        "Largest initial weight": float(first.max()),
        "Top-3 initial concentration": float(first.head(3).sum()),
        "Initial HHI": float((first ** 2).sum()),
        "Target-weight turnover proxy (ex initial)": float(calculate_turnover(weights).iloc[1:].sum()),
    }


def _build_same_initial_ff3_buy_hold(prices, standard_result):
    """Counterfactual with identical inception date and initial target weights.

    No future data is used for weights. Only subsequent realized asset prices
    value a constant number of fractional shares; no rebalancing or costs.
    """
    equity = _comparison_equity(standard_result)
    history = standard_result.get("ff3_weights_history")
    if equity is None or not isinstance(history, pd.DataFrame) or history.empty:
        raise ValueError("Missing FF3 equity or initial weights for the comparison.")
    start, end = equity.index[0], equity.index[-1]
    px = prices.copy()
    px.index = pd.to_datetime(px.index).normalize()
    px = px[~px.index.duplicated(keep="last")].sort_index()
    px = px.loc[(px.index >= start) & (px.index <= end)]
    if not px.index.equals(equity.index):
        raise ValueError("Price calendar differs from the Walk-Forward equity calendar.")
    initial = history.iloc[0].astype(float)
    initial = initial[initial > 1e-10]
    if initial.empty or not initial.index.isin(px.columns).all():
        raise ValueError("Initial FF3 holdings are missing from the price matrix.")
    asset_prices = px[initial.index].astype(float)
    if asset_prices.isna().any().any() or (asset_prices <= 0).any().any():
        raise ValueError("Missing or invalid prices for initial FF3 holdings; comparison skipped.")
    initial = initial / initial.sum()
    quantities = initial / asset_prices.iloc[0]
    values = asset_prices.mul(quantities, axis=1).sum(axis=1)
    return (values / values.iloc[0] * float(equity.iloc[0])).rename("Same-initial Buy & Hold")


def _build_same_initial_model_buy_hold(prices, standard_result, model):
    """Same-inception, same-model weights; no future data in allocation."""
    key = f"{model}_bt"
    equity = _comparison_equity(standard_result, key)
    history = standard_result.get(f"{model}_weights_history")
    if equity is None or not isinstance(history, pd.DataFrame) or history.empty:
        raise ValueError(f"Missing {model} equity or initial weights.")
    px = prices.copy()
    px.index = pd.to_datetime(px.index).normalize()
    px = px[~px.index.duplicated(keep="last")].sort_index()
    px = px.loc[(px.index >= equity.index[0]) & (px.index <= equity.index[-1])]
    if not px.index.equals(equity.index):
        raise ValueError("Price calendar differs from the Walk-Forward equity calendar.")
    initial = history.iloc[0].astype(float)
    initial = initial[initial > 1e-10]
    if initial.empty or not initial.index.isin(px.columns).all():
        raise ValueError(f"Initial {model} holdings are missing from the price matrix.")
    asset_prices = px[initial.index].astype(float)
    if asset_prices.isna().any().any() or (asset_prices <= 0).any().any():
        raise ValueError("Missing or invalid initial holding prices.")
    initial = initial / initial.sum()
    quantities = initial / asset_prices.iloc[0]
    values = asset_prices.mul(quantities, axis=1).sum(axis=1)
    return (values / values.iloc[0] * float(equity.iloc[0])).rename("Same-initial Buy & Hold")


BACKTEST_COMPARISON_MODELS = (
    ("capm", "CAPM", "#a970cf"),
    ("ff3", "FF3", "#5b9ae7"),
    ("ff5", "FF5", "#67bc79"),
    ("ff3_factor", "FF3 Factor Cov", "#36c4c1"),
    ("ff5_factor", "FF5 Factor Cov", "#e7b65b"),
)


def render_backtest_return_chart(scenarios, key_prefix):
    fig = go.Figure()
    for model, name, color in BACKTEST_COMPARISON_MODELS:
        labels, values = [], []
        for scenario, result in scenarios:
            curve = _comparison_equity(result, f"{model}_bt")
            if curve is None:
                continue
            capital = result.get("capital", curve.iloc[0])
            labels.append(scenario)
            values.append(100 * (curve.iloc[-1] / capital - 1))
        if values:
            fig.add_bar(name=name, x=labels, y=values, marker_color=color,
                        text=[f"{value:+.2f}%" for value in values], textposition="outside")
    ml_series = {}
    for scenario, result in scenarios:
        for name, strategy in backtest_strategies(result).items():
            if "configuration" in strategy:
                nav = strategy["curve"]["Portfolio Value"].iloc[-1]
                ml_series.setdefault(name, {})[scenario] = 100 * (nav / result["capital"] - 1)
    for name, values in ml_series.items():
        fig.add_bar(name=name, x=list(values), y=list(values.values()))
    if not fig.data:
        st.info("No portfolio curves are available.")
        return
    st.caption("Total returns from initial capital. Backtest periods may differ.")
    fig.update_layout(
        template="plotly_dark",
        barmode="group",
        bargap=0.22,
        bargroupgap=0.04,
        height=460,
        margin=dict(l=20, r=20, t=55, b=35),
        legend=dict(orientation="h", y=1.12, x=0.0),
        xaxis=dict(title=None, showgrid=False),
        yaxis=dict(title="Total Return (%)", ticksuffix="%", zeroline=True,
                   gridcolor="rgba(255,255,255,0.08)"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#D1D5DB"),
        uniformtext_minsize=11,
        uniformtext_mode="hide",
    )
    st.plotly_chart(fig, use_container_width=True, key=f"{key_prefix}_model_returns")


def style_backtest_analysis_tabs():
    st.html("""
        <style>
        [class*="st-key-backtest_analysis_tabs_"] [role="tablist"] {
            background: #151b25;
            border: 1px solid #304058;
            border-radius: 0.5rem;
            gap: 0.25rem;
        }
        [class*="st-key-backtest_analysis_tabs_"] [role="tab"] {
            min-height: 3rem;
            padding-inline: 1rem;
            white-space: nowrap;
        }
        [class*="st-key-backtest_analysis_tabs_"] [role="tab"] p {
            font-size: 0.95rem;
            font-weight: 650;
        }
        [class*="st-key-backtest_analysis_tabs_"] [role="tab"][aria-selected="true"] {
            color: #ffc168;
            background: #23262d;
            box-shadow: inset 0 -3px #ffc168;
        }
        [class*="st-key-backtest_analysis_tabs_"] [data-baseweb="tab-highlight"] {
            background-color: #ffc168 !important;
        }
        </style>
    """)

def render_backtesting_comparison(standard_results, fixed_result, key_prefix="live"):
    if not isinstance(standard_results, dict) or not isinstance(fixed_result, dict):
        return
    if "ff3_bt" in standard_results:
        standard_results = {"fixed": standard_results}
    st.subheader("Backtesting Comparison & Diagnostics")
    scenarios = [("Fixed Horizon", fixed_result)] + [
        (f"Walk-Forward {policy.title()}", result)
        for policy, result in standard_results.items() if isinstance(result, dict)
    ]
    panels = ["Backtest Performance", "Matched Out-of-Sample Dates"]
    if "fixed" in standard_results:
        panels.append("Rebalance vs Hold")
    panels.append("Concentration, Turnover and Factor Coverage")
    style_backtest_analysis_tabs()
    with st.container(key=f"backtest_analysis_tabs_diagnostics_{key_prefix}"):
        tabs = dict(zip(panels, st.tabs(panels, key=f"{key_prefix}_diagnostics_tabs", on_change="rerun")))
    returns_panel = tabs["Backtest Performance"]
    matched_panel = tabs["Matched Out-of-Sample Dates"]
    if returns_panel.open:
        with returns_panel:
            render_backtest_return_chart(scenarios, key_prefix)

    if matched_panel.open:
        with matched_panel:
            curves = {}
            for scenario, result in scenarios:
                for model, label, color in BACKTEST_COMPARISON_MODELS:
                    equity = _comparison_equity(result, f"{model}_bt")
                    if equity is not None:
                        curves[f"{scenario} · {label}"] = (equity, color, scenario)
                for label, strategy in backtest_strategies(result).items():
                    if "configuration" in strategy:
                        equity = strategy["curve"]["Portfolio Value"]
                        curves[f"{scenario} · {label}"] = (equity, None, scenario)
            if len(curves) >= 2:
                common_dates = None
                for equity, _, _ in curves.values():
                    common_dates = equity.index if common_dates is None else common_dates.intersection(equity.index)
                common_dates = common_dates.sort_values()
                if len(common_dates) >= 2:
                    growth = pd.DataFrame({
                        name: eq.reindex(common_dates) / eq.reindex(common_dates).iloc[0]
                        for name, (eq, _, _) in curves.items()
                    })
                    st.caption(f"Shared period: {common_dates[0]:%Y-%m-%d} to {common_dates[-1]:%Y-%m-%d} "
                               f"({len(common_dates)} observations). Dates are matched; holdings can differ.")
                    fig = go.Figure()
                    for name, (eq, color, scenario) in curves.items():
                        fig.add_trace(go.Scatter(
                            x=common_dates, y=growth[name], mode="lines", name=name,
                            line=dict(color=color, width=2,
                                      dash="solid" if scenario == "Fixed Horizon" else
                                      "dash" if "Dynamic" in scenario else "dot"),
                            opacity=0.8,
                        ))
                    fig.update_layout(xaxis_title="Date", yaxis_title="Growth of 1 unit",
                                      hovermode="x unified", template="plotly_dark")
                    st.plotly_chart(fig, use_container_width=True, key=f"{key_prefix}_matched_capm_ff3_ff5_growth")
                    st.dataframe((growth.iloc[-1] - 1).rename("Common-date return").to_frame()
                                 .style.format("{:+.2%}"), use_container_width=True)
                else:
                    st.info("Fewer than two shared trading dates for the matched comparison.")

    if "fixed" in standard_results:
        hold_panel = tabs["Rebalance vs Hold"]
        if hold_panel.open:
            with hold_panel:
                wf = standard_results["fixed"]
                st.caption("Each Buy & Hold uses its own model's initial weights and start date. "
                           "Fractional shares remain fixed; transaction costs are excluded.")
                rows = []
                fig2 = go.Figure()
                for model, label, color in BACKTEST_COMPARISON_MODELS:
                    curve = wf.get(f"{model}_bt")
                    if isinstance(curve, pd.DataFrame) and "Gross Portfolio Value" in curve:
                        wf_equity = _comparison_equity({"gross": curve["Gross Portfolio Value"]}, "gross")
                    elif wf.get("transaction_cost_preset") is None and not wf.get("transaction_cost_summary"):
                        wf_equity = _comparison_equity(wf, f"{model}_bt")
                    else:
                        continue
                    cf = wf.get(f"{model}_same_initial_buy_hold")
                    if wf_equity is None or not isinstance(cf, pd.Series):
                        continue
                    cf = cf.copy()
                    cf.index = pd.to_datetime(cf.index).normalize()
                    if not cf.index.equals(wf_equity.index) or cf.isna().any() or (cf <= 0).any():
                        continue
                    wf_ret = wf_equity.iloc[-1] / wf_equity.iloc[0] - 1
                    bh_ret = cf.iloc[-1] / cf.iloc[0] - 1
                    rows.extend([
                        {"Model": label, "Strategy": "Walk-Forward Fixed", "Return": wf_ret,
                         "Start date": wf_equity.index[0].date(), "End date": wf_equity.index[-1].date()},
                        {"Model": label, "Strategy": "Same-initial Buy & Hold", "Return": bh_ret,
                         "Start date": wf_equity.index[0].date(), "End date": wf_equity.index[-1].date()},
                        {"Model": label, "Strategy": "Difference (pp)", "Return": 100*(wf_ret-bh_ret),
                         "Start date": wf_equity.index[0].date(), "End date": wf_equity.index[-1].date()},
                    ])
                    for name, equity, dash in (("Walk-Forward", wf_equity, "solid"),
                                               ("Buy & Hold", cf, "dash")):
                        fig2.add_trace(go.Scatter(x=equity.index, y=equity/equity.iloc[0],
                                                  name=f"{label} {name}", mode="lines",
                                                  line=dict(color=color, dash=dash, width=2), opacity=0.85))
                if rows:
                    display_rows = pd.DataFrame(rows)
                    display_rows["Return"] = [f"{v:+.2f} pp" if strategy == "Difference (pp)"
                                              else f"{v:+.2%}" for v, strategy in
                                              zip(display_rows["Return"], display_rows["Strategy"])]
                    st.dataframe(display_rows, use_container_width=True, hide_index=True)
                    fig2.update_layout(xaxis_title="Date", yaxis_title="Growth of 1 unit",
                                       hovermode="x unified", template="plotly_dark")
                    st.plotly_chart(fig2, use_container_width=True, key=f"{key_prefix}_same_initial_capm_ff3_ff5_growth")
                else:
                    st.info("Same-initial comparisons are not stored for this run. "
                            "Run Walk-Forward Fixed again to populate them.")
    diagnostic_panel = tabs["Concentration, Turnover and Factor Coverage"]
    if diagnostic_panel.open:
        with diagnostic_panel:
            available = [
                (model, label) for model, label, _ in BACKTEST_COMPARISON_MODELS
                if any(isinstance(run.get(f"{model}_weights_history"), pd.DataFrame)
                       and not run[f"{model}_weights_history"].empty for _, run in scenarios)
            ]
            if not available:
                st.info("No portfolio weights are available.")
                return
            labels = dict(available)
            model = st.selectbox("Portfolio", list(labels), format_func=labels.__getitem__,
                                 key=f"{key_prefix}_diagnostic_model")
            diag_rows = {}
            for label, result in scenarios:
                diag = _comparison_diagnostics(result, model)
                if diag is None:
                    continue
                if model != "capm":
                    complete_factor_attributions(result)
                attr = result.get(f"{model}_performance_attribution")
                if isinstance(attr, dict):
                    diag["Factor coverage"] = f"{attr.get('covered_days', 0)}/{attr.get('total_days', 0)}"
                    diag["Unattributed contribution"] = float(
                        attr.get("summary", pd.Series(dtype=float)).get("Unattributed days", 0.0))
                diag_rows[label] = diag
            if diag_rows:
                diag_df = pd.DataFrame(diag_rows).T
                st.dataframe(diag_df.style.format({
                    "Largest initial weight": "{:.1%}",
                    "Top-3 initial concentration": "{:.1%}",
                    "Initial HHI": "{:.3f}",
                    "Target-weight turnover proxy (ex initial)": "{:.1%}",
                    "Unattributed contribution": "{:+.2%}",
                }, na_rep="—"), use_container_width=True)
                st.caption("Turnover is half the absolute change in successive TARGET weights, "
                           "not drift-adjusted executed trade turnover. "
                           "Sector concentration and actual trading costs are not estimated here.")
            if model != "capm":
                st.caption("Factor coverage depends on available Fama–French observations. "
                           "Unattributed days retain their realized P&L.")


def build_benchmark_backtest(
    benchmark_prices,
    start_date,
    end_date,
    initial_capital,
):

    from src.backtest_inputs import benchmark_curve

    return benchmark_curve(benchmark_prices, start_date, end_date, initial_capital)


def calculate_turnover(weights_history):

    weights_history = (
        weights_history
        .copy()
        .fillna(0.0)
    )

    weights_history[
        weights_history.abs() < 1e-8
    ] = 0.0

    turnover = pd.Series(
        index=weights_history.index,
        dtype=float,
    )

    if len(weights_history) == 0:
        return turnover

    turnover.iloc[0] = 1.0

    for i in range(
        1,
        len(weights_history),
    ):

        previous_weights = (
            weights_history.iloc[i - 1]
        )

        new_weights = (
            weights_history.iloc[i]
        )

        turnover.iloc[i] = (
            0.5
            * (
                new_weights
                - previous_weights
            )
            .abs()
            .sum()
        )

    return turnover


def prepare_rebalancing_history(
    weights_history,
):

    df = (
        weights_history
        .copy()
        .fillna(0.0)
    )

    df[
        df.abs() < 1e-8
    ] = 0.0

    turnover = calculate_turnover(df)

    populated = df.ne(0).any(axis=0).to_numpy()
    df = pd.concat([df.iloc[:, populated], df.iloc[:, ~populated]], axis=1)

    rename_map = {
        ticker: get_company_name(ticker)
        for ticker in df.columns
    }

    df = df.rename(
        columns=rename_map
    )

    df.insert(
        0,
        "Turnover",
        turnover.values,
    )

    df.index = pd.to_datetime(df.index)
    df.index.name = "Rebalance Date"

    return df


def get_fixed_horizon_prices(
    tickers,
    estimation_days,
    backtest_days,
    *,
    preserve_missing=False,
):

    full_prices = get_prices(
        tickers,
        period="10y",
        preserve_missing=preserve_missing,
    )

    required_days = (
        estimation_days
        + backtest_days
        + 2
    )

    if len(full_prices) < required_days:

        raise ValueError(
            "Not enough historical data for the "
            "selected Fixed-Horizon configuration."
        )

    return full_prices.tail(
        required_days
    )
def _cost_adjusted_metrics(curve, capital, risk_free_rate):
    """Metriche coerenti con il capitale pre-trade, anche se DataFrame.attrs è perso.

    La curva del portafoglio è mantenuta intatta; viene passata una copia
    con baseline esplicita al motore centralizzato delle metriche.
    """
    if curve.empty:
        return {}
    if not np.isfinite(capital) or capital <= 0:
        raise ValueError("Initial capital must be finite and positive")
    metric_curve = curve.copy()
    metric_curve.attrs["initial_capital"] = float(capital)
    return calculate_backtest_metrics(metric_curve, risk_free_rate)


def run_fixed_horizon_engine(
    tickers,
    prices,
    estimation_days,
    backtest_days,
    risk_free_rate,
    max_weight,
    capital,
    benchmark_period="10y",
    selection_top_n=None,
    selection_policy="fixed",
    ff3_factors=None,
    eurusd_prices=None,
    ff5_factors=None,
    transaction_costs=None,
    historical_fundamentals=None,
    selection_audit=None,
    active_factors=("Momentum", "Risk"),
    market="Borsa Italiana",
    ml_configs=None,
    eur_rf_mode=ESTR_ONLY,
):
    """
    Fixed-Horizon Backtest.

    L'ottimizzazione viene eseguita UNA SOLA VOLTA alla fine
    del periodo di estimation.

    I pesi ottenuti vengono poi mantenuti invariati durante
    tutto il periodo di backtest.
    """

    prices = prices.sort_index().copy()
    prices = prices.loc[~prices.index.duplicated(keep="last")]
    prices = prices.dropna(axis=1, how="all")

    required_rows = (
        estimation_days
        + backtest_days
        + 2
    )

    if len(prices) < required_rows:
        raise ValueError(
            "Not enough historical data for the "
            "selected Fixed-Horizon configuration."
        )

    prices = prices.tail(required_rows)

    # =====================================================
    # ESTIMATION / BACKTEST SPLIT
    # =====================================================

    # Il periodo di estimation termina prima
    # dell'inizio del backtest.
    estimation_prices = prices.iloc[
        :estimation_days + 1
    ]

    # Il primo giorno di questa finestra è il giorno
    # in cui viene effettuato l'investimento simulato.
    test_prices = prices.iloc[
        estimation_days + 1:
        estimation_days + backtest_days + 2
    ]

    if len(test_prices) < 2:
        raise ValueError(
            "Not enough observations for the "
            "Fixed-Horizon backtest."
        )

    # =====================================================
    # POINT-IN-TIME ASSET SELECTION AT T0
    # =====================================================
    from src.factor_currency import factor_covariance_available
    from src.portfolio_context import IncompatibleAllocation, check_minimum, portfolio_settings
    from src.hybrid_portfolio import eligible_manual, manual_records, native_ranking_prices

    configured = portfolio_settings()
    historical_manual = manual_records(configured) if configured else {}
    manual_status = {}
    if selection_top_n is not None:
        native_ranking = native_ranking_prices(prices)
        ranking_window = (estimation_prices if native_ranking is None else
                          native_ranking.loc[:estimation_prices.index[-1]].tail(estimation_days+1))
        ranking, selected_tickers = screen_quant_point_in_time(
            ranking_window, ranking_window.iloc[-1], estimation_prices.index[-1],
            historical_fundamentals, top_n=int(selection_top_n),
            min_observations=max(252, min(estimation_days + 1, 253)),
            active_factors=active_factors,
        )
        if selection_audit is not None:
            selection_audit[str(test_prices.index[0].date())] = ranking.copy()

        if historical_manual:
            selected_tickers, manual_status = eligible_manual(estimation_prices, selected_tickers, historical_manual, ranked=True)
            if selection_audit is not None:
                selection_audit[str(test_prices.index[0].date())].attrs["manual_status"] = manual_status
        if len(selected_tickers) < 2:
            raise ValueError("Point-in-time screening produced fewer than two assets.")

        estimation_prices = estimation_prices[selected_tickers]
        test_prices = test_prices[selected_tickers].ffill()
        tickers = selected_tickers
    else:
        if historical_manual:
            tickers, manual_status = eligible_manual(estimation_prices, list(estimation_prices.columns), historical_manual)
            estimation_prices, test_prices = estimation_prices[tickers], test_prices[tickers]
        if not np.isfinite(test_prices.iloc[0]).all() or test_prices.iloc[0].le(0).any():
            raise ValueError("Missing or invalid execution price at the Fixed-Horizon start.")
        test_prices = test_prices.ffill()

    # =====================================================
    # PORTFOLIO OPTIMIZATION AT T0
    # =====================================================

    estimation_returns = calculate_returns(
        estimation_prices.dropna() if configured else estimation_prices
    )

    expected_returns = annualized_returns(
        estimation_returns
    )

    covariance = covariance_matrix(
        estimation_returns
    )

    # Maximum Sharpe calcolato una sola volta
    max_sharpe_weights = (
        optimize_maximum_sharpe(
            expected_returns,
            covariance,
            risk_free_rate=risk_free_rate,
            max_weight=max_weight,
        )
    )

    # CAPM Maximum Sharpe calcolato una sola volta usando solo
    # il periodo di estimation precedente al backtest.
    market_prices = get_prices(
        [FTSE_MIB_TICKER],
        period=benchmark_period,
    )
    market_series = market_prices.iloc[:, 0]
    estimation_market_prices = (
        market_series.reindex(estimation_prices.dropna().index).dropna()
    )
    estimation_market_returns = (
        estimation_market_prices.pct_change().dropna()
    )
    capm_mu = capm_expected_returns(
        estimation_returns,
        estimation_market_returns,
        risk_free_rate=risk_free_rate,
    )
    capm_weights = optimize_maximum_sharpe(
        capm_mu,
        covariance,
        risk_free_rate=risk_free_rate,
        max_weight=max_weight,
    )

    # FF3: stima esclusivamente sulla finestra di estimation precedente al test.
    signal_date = estimation_prices.index[-1]
    signal_ff3 = factors_for_backtest_signal(ff3_factors, signal_date)
    signal_ff5 = factors_for_backtest_signal(ff5_factors, signal_date)
    ff3_mu, ff3_stats = estimate_factor_returns(
        estimation_prices, signal_ff3, eurusd_prices, market=market, model="ff3", return_stats=True, eur_rf_mode=eur_rf_mode
    )
    ff3_mu = ff3_mu.reindex(covariance.index)
    ff3_weights = optimize_maximum_sharpe(
        ff3_mu, covariance, risk_free_rate=risk_free_rate, max_weight=max_weight
    )

    ff5_mu, ff5_stats = estimate_factor_returns(
        estimation_prices, signal_ff5, eurusd_prices, market=market, model="ff5", return_stats=True, eur_rf_mode=eur_rf_mode
    )
    ff5_mu = ff5_mu.reindex(covariance.index)
    ff5_weights = optimize_maximum_sharpe(
        ff5_mu, covariance, risk_free_rate=risk_free_rate, max_weight=max_weight
    )

    # Factor-implied covariance: same FF3/FF5 expected returns, different risk model.
    from src.factor_covariance import estimate_factor_covariance, factor_risk_record
    unavailable = {}
    ff3_factor_cov = ff5_factor_cov = ff3_risk = ff5_risk = None
    ff3_factor_weights = ff5_factor_weights = pd.Series(dtype=float)
    if not configured or factor_covariance_available(estimation_prices.columns):
        ff3_factor_cov, ff3_risk = estimate_factor_covariance(
            estimation_prices, signal_ff3, model="ff3", eurusd_prices=eurusd_prices, market=market,
            return_components=True, eur_rf_mode=eur_rf_mode,
        )
        ff5_factor_cov, ff5_risk = estimate_factor_covariance(
            estimation_prices, signal_ff5, model="ff5", eurusd_prices=eurusd_prices, market=market,
            return_components=True, eur_rf_mode=eur_rf_mode,
        )
        ff3_factor_weights = optimize_maximum_sharpe(
            ff3_mu, ff3_factor_cov.reindex(index=covariance.index, columns=covariance.columns),
            risk_free_rate=risk_free_rate, max_weight=max_weight,
        )
        ff5_factor_weights = optimize_maximum_sharpe(
            ff5_mu, ff5_factor_cov.reindex(index=covariance.index, columns=covariance.columns),
            risk_free_rate=risk_free_rate, max_weight=max_weight,
        )

    else:
        unavailable["FF3/FF5 Factor Cov"] = "Different regional factor sets require a joint risk specification."
    # Minimum Volatility calcolato una sola volta
    min_vol_weights = (
        optimize_minimum_volatility(
            expected_returns,
            covariance,
            max_weight=max_weight,
        )
    )

    # Risk Parity calcolato una sola volta
    risk_parity_weights = (
        optimize_risk_parity(
            covariance,
            max_weight=max_weight,
        )
    )

    # HRP calcolato una sola volta
    hrp_weights = (
        optimize_hrp(
            covariance,
            max_weight=max_weight,
        )
    )

    # Equal Weight come benchmark interno
    equal_weight_weights = pd.Series(
        1.0 / len(tickers),
        index=expected_returns.index,
    )

    if configured:
        for name, weights in (("HRP", hrp_weights), ("Equal Weight", equal_weight_weights)):
            try:
                check_minimum(weights)
            except IncompatibleAllocation as exc:
                unavailable[name] = str(exc)
                if name == "HRP":
                    hrp_weights = pd.Series(dtype=float)
                else:
                    equal_weight_weights = pd.Series(dtype=float)

    # =====================================================
    # BUY & HOLD SIMULATION
    # =====================================================

    def build_buy_and_hold(weights):
        if weights.empty:
            return pd.DataFrame(columns=["Portfolio Value", "Daily Return"], index=pd.DatetimeIndex([]))

        weights = (
            weights
            .reindex(test_prices.columns)
            .fillna(0.0)
        )

        weights = weights / weights.sum()

        start_prices = test_prices.iloc[0]
        active = weights.gt(0)
        if not np.isfinite(start_prices[active]).all() or start_prices[active].le(0).any():
            raise ValueError("Missing or invalid initial execution price for a selected holding.")

        # Nel motore di backtest usiamo quantità frazionarie
        # per replicare esattamente i pesi teorici.
        quantities = (
            capital
            * weights
            / start_prices.where(active)
        ).fillna(0.)

        gross_value = (test_prices * quantities).sum(axis=1)
        portfolio_value = gross_value
        cost_log = pd.DataFrame()
        if transaction_costs is not None:
            from src.transaction_costs import fund_orders
            budget, total_cost, detail = fund_orders(
                float(capital), weights, pd.Series(0.0, index=weights.index),
                start_prices, transaction_costs,
            )
            quantities = (budget * weights / start_prices.where(active)).fillna(0.)
            portfolio_value = (test_prices * quantities).sum(axis=1)
            cost_log = pd.DataFrame([{
                "Rebalance Date": test_prices.index[0], **detail,
                "Total Cost": total_cost,
                "Executed Turnover": detail["Traded Notional"] / capital,
            }])

        backtest = pd.DataFrame(
            {
                "Portfolio Value":
                    portfolio_value
            }
        )

        backtest["Daily Return"] = (
            backtest["Portfolio Value"].pct_change().fillna(0.0)
        )
        if transaction_costs is not None:
            backtest["Gross Portfolio Value"] = gross_value
            backtest["Transaction Cost"] = 0.0
            backtest.loc[backtest.index[0], "Transaction Cost"] = total_cost
            backtest.attrs["transaction_log"] = cost_log
            backtest["Daily Return"] = backtest["Portfolio Value"].pct_change().fillna(0.0)
            backtest.loc[backtest.index[0], "Daily Return"] = budget / capital - 1
        backtest.attrs["initial_capital"] = float(capital)
        backtest.attrs["risk_position_marks"] = test_prices.mul(quantities)
        return backtest

    max_sharpe_bt = build_buy_and_hold(
        max_sharpe_weights
    )

    capm_bt = build_buy_and_hold(
        capm_weights
    )

    ff3_bt = build_buy_and_hold(ff3_weights)
    ff5_bt = build_buy_and_hold(ff5_weights)
    ff3_factor_bt = build_buy_and_hold(ff3_factor_weights)
    ff5_factor_bt = build_buy_and_hold(ff5_factor_weights)
    for curve, weights, risk_model, optimizer_cov, uses_factor_cov in (
        (ff3_bt, ff3_weights, ff3_risk, covariance, False),
        (ff5_bt, ff5_weights, ff5_risk, covariance, False),
        (ff3_factor_bt, ff3_factor_weights, ff3_risk, ff3_factor_cov, True),
        (ff5_factor_bt, ff5_factor_weights, ff5_risk, ff5_factor_cov, True),
    ):
        if curve.empty or risk_model is None:
            continue
        try:
            record = factor_risk_record(weights, risk_model, optimizer_cov,
                                        estimation_prices.index[-1], uses_factor_cov)
        except (ValueError, np.linalg.LinAlgError) as exc:
            record = {"error": str(exc)}
        curve.attrs["factor_risk_history"] = {curve.index[0].date().isoformat(): record}



    min_vol_bt = build_buy_and_hold(
        min_vol_weights
    )

    risk_parity_bt = build_buy_and_hold(
        risk_parity_weights
    )

    hrp_bt = build_buy_and_hold(
        hrp_weights
    )

    equal_weight_bt = build_buy_and_hold(
        equal_weight_weights
    )

    # =====================================================
    # EFFECTIVE DATES
    # =====================================================

    effective_start = (
        test_prices.index[0]
    )

    effective_end = (
        test_prices.index[-1]
    )

    estimation_start = (
        estimation_prices.index[0]
    )

    estimation_end = (
        estimation_prices.index[-1]
    )

    # =====================================================
    # INITIAL ALLOCATION HISTORY
    # =====================================================

    # Nel Fixed Horizon esiste una sola allocazione:
    # quella determinata all'inizio del backtest.

    max_sharpe_weights_history = (
        pd.DataFrame(
            [
                max_sharpe_weights
                .reindex(test_prices.columns)
                .fillna(0.0)
            ],
            index=[effective_start],
        )
    )

    capm_weights_history = (
        pd.DataFrame(
            [
                capm_weights
                .reindex(test_prices.columns)
                .fillna(0.0)
            ],
            index=[effective_start],
        )
    )

    ff3_weights_history = pd.DataFrame(
        [ff3_weights.reindex(test_prices.columns).fillna(0.0)],
        index=[effective_start],
    )
    ff5_weights_history = pd.DataFrame(
        [ff5_weights.reindex(test_prices.columns).fillna(0.0)],
        index=[effective_start],
    )
    ff3_factor_weights_history = pd.DataFrame(
        [ff3_factor_weights.reindex(test_prices.columns).fillna(0.0)],
        index=[effective_start],
    )
    ff5_factor_weights_history = pd.DataFrame(
        [ff5_factor_weights.reindex(test_prices.columns).fillna(0.0)],
        index=[effective_start],
    )
    def exposure_history(weights, stats):
        beta_columns = {
            "Beta MKT": "Market Beta", "Beta SMB": "SMB Exposure",
            "Beta HML": "HML Exposure", "Beta RMW": "RMW Exposure", "Beta CMA": "CMA Exposure",
        }
        available = stats.columns.intersection(beta_columns)
        exposure = stats.loc[weights.index, available].mul(weights, axis=0).sum().rename(beta_columns)
        exposure["Active Assets"] = int((weights > 1e-10).sum())
        return pd.DataFrame([exposure], index=pd.DatetimeIndex([effective_start], name="Rebalance Date"))

    ff3_factor_exposure_history = exposure_history(ff3_weights, ff3_stats)
    ff5_factor_exposure_history = exposure_history(ff5_weights, ff5_stats)
    ff3_factor_cov_exposure_history = exposure_history(ff3_factor_weights, ff3_stats)
    ff5_factor_cov_exposure_history = exposure_history(ff5_factor_weights, ff5_stats)

    min_vol_weights_history = (
        pd.DataFrame(
            [
                min_vol_weights
                .reindex(test_prices.columns)
                .fillna(0.0)
            ],
            index=[effective_start],
        )
    )

    risk_parity_weights_history = (
        pd.DataFrame(
            [
                risk_parity_weights
                .reindex(test_prices.columns)
                .fillna(0.0)
            ],
            index=[effective_start],
        )
    )

    hrp_weights_history = (
        pd.DataFrame(
            [
                hrp_weights
                .reindex(test_prices.columns)
                .fillna(0.0)
            ],
            index=[effective_start],
        )
    )

    equal_weight_weights_history = (
        pd.DataFrame(
            [
                equal_weight_weights
                .reindex(test_prices.columns)
                .fillna(0.0)
            ],
            index=[effective_start],
        )
    )

    # =====================================================
    # FTSE MIB BENCHMARK
    # =====================================================

    ftse_mib_bt = (
        build_benchmark_backtest(
            market_prices,
            effective_start,
            effective_end,
            capital,
        )
    )

    # =====================================================
    # METRICS
    # =====================================================

    max_bt_metrics = (
        _cost_adjusted_metrics(max_sharpe_bt, capital, risk_free_rate)
    )

    capm_bt_metrics = (
        _cost_adjusted_metrics(capm_bt, capital, risk_free_rate)
    )

    ff3_bt_metrics = _cost_adjusted_metrics(ff3_bt, capital, risk_free_rate)
    ff5_bt_metrics = _cost_adjusted_metrics(ff5_bt, capital, risk_free_rate)
    ff3_factor_bt_metrics = _cost_adjusted_metrics(ff3_factor_bt, capital, risk_free_rate)
    ff5_factor_bt_metrics = _cost_adjusted_metrics(ff5_factor_bt, capital, risk_free_rate)

    min_bt_metrics = (
        _cost_adjusted_metrics(min_vol_bt, capital, risk_free_rate)
    )

    risk_parity_bt_metrics = (
        _cost_adjusted_metrics(risk_parity_bt, capital, risk_free_rate)
    )

    hrp_bt_metrics = (
        _cost_adjusted_metrics(hrp_bt, capital, risk_free_rate)
    )

    equal_bt_metrics = (
        _cost_adjusted_metrics(equal_weight_bt, capital, risk_free_rate)
    )

    ftse_bt_metrics = (
        calculate_backtest_metrics(
            ftse_mib_bt,
            risk_free_rate,
        )
    )

    # =====================================================
    # RESULT
    # =====================================================

    transaction_cost_summary = {}
    if transaction_costs is not None:
        for name, curve in {
            "Max Sharpe": max_sharpe_bt, "CAPM": capm_bt,
            "FF3": ff3_bt, "FF5": ff5_bt,
            "FF3 Factor Cov": ff3_factor_bt, "FF5 Factor Cov": ff5_factor_bt,
            "Min Volatility": min_vol_bt, "Risk Parity": risk_parity_bt,
            "HRP": hrp_bt, "Equal Weight": equal_weight_bt,
        }.items():
            if curve.empty:
                continue
            log = curve.attrs.get("transaction_log", pd.DataFrame())
            gross = curve.get("Gross Portfolio Value")
            transaction_cost_summary[name] = {
                "Total Costs (€)": float(log["Total Cost"].sum()) if not log.empty else 0.0,
                "Orders": int(log["Orders"].sum()) if not log.empty else 0,
                "Gross Return (%)": (float(gross.iloc[-1]) / capital - 1) * 100,
                "Net Return (%)": (float(curve["Portfolio Value"].iloc[-1]) / capital - 1) * 100,
            }

    initial_ex_ante_kpis = {}
    for key, history, mu, risk_matrix in (
        ("max_sharpe_bt", max_sharpe_weights_history, expected_returns, covariance),
        ("capm_bt", capm_weights_history, capm_mu, covariance),
        ("ff3_bt", ff3_weights_history, ff3_mu, covariance),
        ("ff5_bt", ff5_weights_history, ff5_mu, covariance),
        ("ff3_factor_bt", ff3_factor_weights_history, ff3_mu, ff3_factor_cov),
        ("ff5_factor_bt", ff5_factor_weights_history, ff5_mu, ff5_factor_cov),
        ("min_vol_bt", min_vol_weights_history, expected_returns, covariance),
        ("risk_parity_bt", risk_parity_weights_history, expected_returns, covariance),
        ("hrp_bt", hrp_weights_history, expected_returns, covariance),
        ("equal_weight_bt", equal_weight_weights_history, expected_returns, covariance),
    ):
        if risk_matrix is None or (key == "hrp_bt" and "HRP" in unavailable) or (
            key == "equal_weight_bt" and "Equal Weight" in unavailable
        ):
            continue
        weights = history.iloc[0]
        tickers_in_order = weights.index
        expected = portfolio_return(weights.to_numpy(), mu.reindex(tickers_in_order))
        volatility = portfolio_volatility(
            weights.to_numpy(), risk_matrix.reindex(index=tickers_in_order, columns=tickers_in_order)
        )
        initial_ex_ante_kpis[key] = {
            "expected_return": expected,
            "volatility": volatility,
            "sharpe": (expected - risk_free_rate) / volatility if volatility > 0 else 0.0,
        }

    ml_runs, ml_errors, ml_cache = {}, {}, {}
    if ml_configs:
        from src.ml_estimators import fit_portfolio, summarize_backtest
    for name, config in (ml_configs or {}).items():
        try:
            estimator = fit_portfolio
            if config.get("family") == "MC Construction":
                from src.mc_construction import fit_construction
                estimator = fit_construction
            weights, mu, cov = estimator(estimation_prices[tickers], config, risk_free_rate, max_weight, ml_cache)
            curve = build_buy_and_hold(weights)
            history = weights.to_frame().T.set_axis(curve.index[:1])
            volatility = float(np.sqrt(weights @ cov @ weights))
            expected_return = float(weights @ mu)
            curve.attrs["initial_ex_ante_kpis"] = {
                "estimation_end": estimation_prices.index[-1], "expected_return": expected_return,
                "volatility": volatility, "sharpe": (expected_return - risk_free_rate) / volatility,
            }
            ml_runs[name] = {"curve": curve, "weights": history, "configuration": {**config, "training_sessions": estimation_days},
                             "status": "Completed",
                             "metrics": summarize_backtest(curve, history, risk_free_rate)}
            cost_row = transaction_cost_row(curve, capital)
            if cost_row is not None:
                transaction_cost_summary[name] = cost_row
        except (ValueError, ImportError, RuntimeError, np.linalg.LinAlgError) as exc:
            ml_errors[name] = f"Historical fit or execution · {effective_start:%Y-%m-%d} · {exc}"
    return {
        **({"portfolio_currency": configured["base_currency"], "unavailable_strategies": unavailable,
            "selection_configuration": configured} if configured else {}),
        "ml_runs": ml_runs, "ml_errors": ml_errors,
        "risk_prices": prices,
        "initial_ex_ante_kpis": initial_ex_ante_kpis,
        "transaction_cost_summary": transaction_cost_summary,
        "transaction_cost_preset": transaction_costs,
        "tickers":
            tickers.copy(),

        "capital":
            capital,

        "risk_free_rate":
            risk_free_rate,

        "max_weight":
            max_weight,

        "effective_start":
            effective_start,

        "effective_end":
            effective_end,

        "estimation_start":
            estimation_start,

        "estimation_end":
            estimation_end,

        "max_sharpe_bt":
            max_sharpe_bt,

        "ff3_factor_bt": ff3_factor_bt,
        "ff3_factor_weights_history": ff3_factor_weights_history,
        "ff3_factor_cov_exposure_history": ff3_factor_cov_exposure_history,
        "ff3_factor_bt_metrics": ff3_factor_bt_metrics,
        "ff5_factor_bt": ff5_factor_bt,
        "ff5_factor_weights_history": ff5_factor_weights_history,
        "ff5_factor_cov_exposure_history": ff5_factor_cov_exposure_history,
        "ff5_factor_bt_metrics": ff5_factor_bt_metrics,
        "eur_rf_mode": eur_rf_mode if market == "Borsa Italiana" else None,
        "ff3_bt": ff3_bt,
        "ff3_weights_history": ff3_weights_history,
        "ff3_bt_metrics": ff3_bt_metrics,
        "ff3_factor_exposure_history": ff3_factor_exposure_history,
        "ff5_bt": ff5_bt,
        "ff5_weights_history": ff5_weights_history,
        "ff5_bt_metrics": ff5_bt_metrics,
        "ff5_factor_exposure_history": ff5_factor_exposure_history,


        "capm_bt":
            capm_bt,

        "min_vol_bt":
            min_vol_bt,

        "risk_parity_bt":
            risk_parity_bt,

        "hrp_bt":
            hrp_bt,

        "equal_weight_bt":
            equal_weight_bt,

        "ftse_mib_bt":
            ftse_mib_bt,

        "max_sharpe_weights_history":
            max_sharpe_weights_history,

        "capm_weights_history":
            capm_weights_history,

        "min_vol_weights_history":
            min_vol_weights_history,

        "risk_parity_weights_history":
            risk_parity_weights_history,

        "hrp_weights_history":
            hrp_weights_history,

        "equal_weight_weights_history":
            equal_weight_weights_history,

        "max_bt_metrics":
            max_bt_metrics,

        "capm_bt_metrics":
            capm_bt_metrics,

        "min_bt_metrics":
            min_bt_metrics,

        "risk_parity_bt_metrics":
            risk_parity_bt_metrics,

        "hrp_bt_metrics":
            hrp_bt_metrics,

        "equal_bt_metrics":
            equal_bt_metrics,

        "ftse_bt_metrics":
            ftse_bt_metrics,

        "is_fixed_horizon":
            True,
    }

def validate_portfolio(
    tickers,
    max_weight,
):

    if len(tickers) < 2:

        st.error(
            "Seleziona almeno due strumenti."
        )

        return False

    if max_weight < 1 / len(tickers):

        minimum_feasible_weight = (
            1 / len(tickers)
        )

        st.error(
            f"Il peso massimo selezionato "
            f"non è compatibile con "
            f"{len(tickers)} asset. "
            f"Deve essere almeno "
            f"{minimum_feasible_weight:.1%}."
        )

        return False

    return True


def run_backtest_engine(
    tickers,
    prices,
    lookback_days,
    rebalance_days,
    risk_free_rate,
    max_weight,
    capital,
    fixed_backtest_days=None,
    benchmark_period="10y",
    selection_top_n=None,
    selection_policy="fixed",
    market_prices=None,
    shared_window_cache=None,
    ff3_factors=None,
    eurusd_prices=None,
    ff5_factors=None,
    transaction_costs=None,
    historical_fundamentals=None,
    selection_audit=None,
    active_factors=("Momentum", "Risk"),
    market="Italia",
    ml_configs=None,
    eur_rf_mode=ESTR_ONLY,
):

    from src.backtest_inputs import prepare_walk_forward_window
    from src.factor_currency import factor_covariance_available
    from src.portfolio_context import IncompatibleAllocation, portfolio_settings

    prepared = prepare_walk_forward_window(
        prices, lookback_days, selection_policy=selection_policy, models=(),
        rebalance_days=rebalance_days, transaction_costs=transaction_costs,
        risk_free_rate=risk_free_rate, max_weight=max_weight, top_n=selection_top_n, capital=capital,
    )
    prices = prepared.prices
    # Il benchmark viene condiviso tra le politiche e le strategie.
    if market_prices is None:
        market_prices = get_prices([FTSE_MIB_TICKER], period=benchmark_period)
    if shared_window_cache is None:
        shared_window_cache = {}

    (
        max_sharpe_bt,
        max_sharpe_weights_history,
    ) = backtest_portfolio(
        prices,
        capture_initial_ex_ante=True,
        strategy="max_sharpe",
        initial_capital=capital,
        lookback_days=lookback_days,
        rebalance_days=rebalance_days,
        risk_free_rate=risk_free_rate,
        max_weight=max_weight,
        selection_top_n=selection_top_n,
        selection_policy=selection_policy,
        shared_window_cache=shared_window_cache,
        historical_fundamentals=historical_fundamentals,
        selection_audit=selection_audit,
        active_factors=active_factors,
        transaction_costs=transaction_costs,
            market=market,
    )

    (
        capm_bt,
        capm_weights_history,
    ) = backtest_portfolio(
        prices,
        capture_initial_ex_ante=True,
        strategy="capm_max_sharpe",
        initial_capital=capital,
        lookback_days=lookback_days,
        rebalance_days=rebalance_days,
        risk_free_rate=risk_free_rate,
        max_weight=max_weight,
        market_prices=market_prices,
        selection_top_n=selection_top_n,
        selection_policy=selection_policy,
        shared_window_cache=shared_window_cache,
        historical_fundamentals=historical_fundamentals,
        selection_audit=selection_audit,
        active_factors=active_factors,
        transaction_costs=transaction_costs,
            market=market,
    )

    ff3_exposure_records = []
    (
        ff3_bt,
        ff3_weights_history,
    ) = backtest_portfolio(
        prices,
        capture_initial_ex_ante=True, strategy="ff3_max_sharpe", market=market, eur_rf_mode=eur_rf_mode, initial_capital=capital,
        lookback_days=lookback_days, rebalance_days=rebalance_days,
        risk_free_rate=risk_free_rate, max_weight=max_weight,
        selection_top_n=selection_top_n, selection_policy=selection_policy,
        shared_window_cache=shared_window_cache,
        historical_fundamentals=historical_fundamentals,
        selection_audit=selection_audit,
        active_factors=active_factors,
        transaction_costs=transaction_costs,
        ff3_factors=ff3_factors, eurusd_prices=eurusd_prices,
        ff3_exposure_records=ff3_exposure_records,
    )
    ff3_factor_exposure_history = pd.DataFrame(ff3_exposure_records)
    if not ff3_factor_exposure_history.empty:
        ff3_factor_exposure_history = ff3_factor_exposure_history.set_index("Rebalance Date")

    ff5_exposure_records = []
    ff5_bt, ff5_weights_history = backtest_portfolio(
        prices,
        capture_initial_ex_ante=True, strategy="ff5_max_sharpe", market=market, eur_rf_mode=eur_rf_mode, initial_capital=capital,
        lookback_days=lookback_days, rebalance_days=rebalance_days,
        risk_free_rate=risk_free_rate, max_weight=max_weight,
        selection_top_n=selection_top_n, selection_policy=selection_policy,
        shared_window_cache=shared_window_cache,
        historical_fundamentals=historical_fundamentals,
        selection_audit=selection_audit,
        active_factors=active_factors,
        transaction_costs=transaction_costs,
        ff5_factors=ff5_factors, eurusd_prices=eurusd_prices,
        ff5_exposure_records=ff5_exposure_records,
    )
    configured = portfolio_settings()
    unavailable = {}

    def optional_strategy(*args, **kwargs):
        name = kwargs["strategy"]
        if configured and name in ("ff3_factor_cov_max_sharpe", "ff5_factor_cov_max_sharpe"):
            if not factor_covariance_available(args[0].columns):
                unavailable[name] = "Different regional factor sets require a joint risk specification."
                return pd.DataFrame(columns=["Portfolio Value", "Daily Return"], index=pd.DatetimeIndex([])), pd.DataFrame(index=pd.DatetimeIndex([]))
        try:
            return backtest_portfolio(*args, **kwargs)
        except IncompatibleAllocation as exc:
            unavailable[name] = str(exc)
            return pd.DataFrame(columns=["Portfolio Value", "Daily Return"], index=pd.DatetimeIndex([])), pd.DataFrame(index=pd.DatetimeIndex([]))

    ff3_factor_records = []
    ff5_factor_records = []
    ff3_factor_bt, ff3_factor_weights_history = optional_strategy(
        prices,
        capture_initial_ex_ante=True, strategy="ff3_factor_cov_max_sharpe", market=market, eur_rf_mode=eur_rf_mode,
        initial_capital=capital, lookback_days=lookback_days,
        rebalance_days=rebalance_days, risk_free_rate=risk_free_rate,
        max_weight=max_weight, selection_top_n=selection_top_n,
        selection_policy=selection_policy, shared_window_cache=shared_window_cache,
        historical_fundamentals=historical_fundamentals,
        active_factors=active_factors, transaction_costs=transaction_costs,
        ff3_factors=ff3_factors, eurusd_prices=eurusd_prices,
        ff3_exposure_records=ff3_factor_records,
    )
    ff5_factor_bt, ff5_factor_weights_history = optional_strategy(
        prices,
        capture_initial_ex_ante=True, strategy="ff5_factor_cov_max_sharpe", market=market, eur_rf_mode=eur_rf_mode,
        initial_capital=capital, lookback_days=lookback_days,
        rebalance_days=rebalance_days, risk_free_rate=risk_free_rate,
        max_weight=max_weight, selection_top_n=selection_top_n,
        selection_policy=selection_policy, shared_window_cache=shared_window_cache,
        historical_fundamentals=historical_fundamentals,
        active_factors=active_factors, transaction_costs=transaction_costs,
        ff5_factors=ff5_factors, eurusd_prices=eurusd_prices,
        ff5_exposure_records=ff5_factor_records,
    )

    ff3_factor_cov_exposure_history = pd.DataFrame(ff3_factor_records).set_index("Rebalance Date") if ff3_factor_records else pd.DataFrame()
    ff5_factor_cov_exposure_history = pd.DataFrame(ff5_factor_records).set_index("Rebalance Date") if ff5_factor_records else pd.DataFrame()

    ff5_factor_exposure_history = pd.DataFrame(ff5_exposure_records)
    if not ff5_factor_exposure_history.empty:
        ff5_factor_exposure_history = ff5_factor_exposure_history.set_index("Rebalance Date")

    (
        min_vol_bt,
        min_vol_weights_history,
    ) = backtest_portfolio(
        prices,
        capture_initial_ex_ante=True,
        strategy="min_volatility",
        initial_capital=capital,
        lookback_days=lookback_days,
        rebalance_days=rebalance_days,
        risk_free_rate=risk_free_rate,
        max_weight=max_weight,
        selection_top_n=selection_top_n,
        selection_policy=selection_policy,
        shared_window_cache=shared_window_cache,
        historical_fundamentals=historical_fundamentals,
        selection_audit=selection_audit,
        active_factors=active_factors,
        transaction_costs=transaction_costs,
            market=market,
    )

    (
        risk_parity_bt,
        risk_parity_weights_history,
    ) = backtest_portfolio(
        prices,
        capture_initial_ex_ante=True,
        strategy="risk_parity",
        initial_capital=capital,
        lookback_days=lookback_days,
        rebalance_days=rebalance_days,
        risk_free_rate=risk_free_rate,
        max_weight=max_weight,
        selection_top_n=selection_top_n,
        selection_policy=selection_policy,
        shared_window_cache=shared_window_cache,
        historical_fundamentals=historical_fundamentals,
        selection_audit=selection_audit,
        active_factors=active_factors,
        transaction_costs=transaction_costs,
            market=market,
    )

    (
        hrp_bt,
        hrp_weights_history,
    ) = optional_strategy(
        prices,
        capture_initial_ex_ante=True,
        strategy="hrp",
        initial_capital=capital,
        lookback_days=lookback_days,
        rebalance_days=rebalance_days,
        risk_free_rate=risk_free_rate,
        max_weight=max_weight,
        selection_top_n=selection_top_n,
        selection_policy=selection_policy,
        shared_window_cache=shared_window_cache,
        historical_fundamentals=historical_fundamentals,
        selection_audit=selection_audit,
        active_factors=active_factors,
        transaction_costs=transaction_costs,
            market=market,
    )

    (
        equal_weight_bt,
        equal_weight_weights_history,
    ) = optional_strategy(
        prices,
        capture_initial_ex_ante=True,
        strategy="equal_weight",
        initial_capital=capital,
        lookback_days=lookback_days,
        rebalance_days=rebalance_days,
        risk_free_rate=risk_free_rate,
        max_weight=max_weight,
        selection_top_n=selection_top_n,
        selection_policy=selection_policy,
        shared_window_cache=shared_window_cache,
        historical_fundamentals=historical_fundamentals,
        selection_audit=selection_audit,
        active_factors=active_factors,
        transaction_costs=transaction_costs,
            market=market,
    )

    # -----------------------------------------------------
    # FIXED-HORIZON TRIM
    # -----------------------------------------------------

    if fixed_backtest_days is not None:

        max_sharpe_bt = (
            max_sharpe_bt
            .iloc[:fixed_backtest_days + 1]
        )

        ff3_bt = ff3_bt.reindex(max_sharpe_bt.index).dropna()
        ff5_bt = ff5_bt.reindex(max_sharpe_bt.index).dropna()
        ff3_factor_bt = ff3_factor_bt.reindex(max_sharpe_bt.index).dropna()
        ff5_factor_bt = ff5_factor_bt.reindex(max_sharpe_bt.index).dropna()

        capm_bt = (
            capm_bt
            .reindex(max_sharpe_bt.index)
            .dropna()
        )

        min_vol_bt = (
            min_vol_bt
            .reindex(max_sharpe_bt.index)
            .dropna()
        )

        risk_parity_bt = (
            risk_parity_bt
            .reindex(max_sharpe_bt.index)
            .dropna()
        )

        hrp_bt = (
            hrp_bt
            .reindex(max_sharpe_bt.index)
            .dropna()
        )

        equal_weight_bt = (
            equal_weight_bt
            .reindex(max_sharpe_bt.index)
            .dropna()
        )

        effective_end_for_weights = (
            max_sharpe_bt.index[-1]
        )

        max_sharpe_weights_history = (
            max_sharpe_weights_history.loc[
                max_sharpe_weights_history.index
                <= effective_end_for_weights
            ]
        )

        ff3_weights_history = ff3_weights_history.loc[
            ff3_weights_history.index <= effective_end_for_weights
        ]
        ff3_factor_weights_history = ff3_factor_weights_history.loc[ff3_factor_weights_history.index <= effective_end_for_weights]
        ff5_factor_weights_history = ff5_factor_weights_history.loc[ff5_factor_weights_history.index <= effective_end_for_weights]
        ff5_weights_history = ff5_weights_history.loc[
            ff5_weights_history.index <= effective_end_for_weights
        ]

        capm_weights_history = (
            capm_weights_history.loc[
                capm_weights_history.index
                <= effective_end_for_weights
            ]
        )

        min_vol_weights_history = (
            min_vol_weights_history.loc[
                min_vol_weights_history.index
                <= effective_end_for_weights
            ]
        )

        risk_parity_weights_history = (
            risk_parity_weights_history.loc[
                risk_parity_weights_history.index
                <= effective_end_for_weights
            ]
        )

        hrp_weights_history = (
            hrp_weights_history.loc[
                hrp_weights_history.index
                <= effective_end_for_weights
            ]
        )

        equal_weight_weights_history = (
            equal_weight_weights_history.loc[
                equal_weight_weights_history.index
                <= effective_end_for_weights
            ]
        )

    effective_start = (
        max_sharpe_bt.index[0]
    )

    effective_end = (
        max_sharpe_bt.index[-1]
    )

    # -----------------------------------------------------
    # FTSE MIB
    # -----------------------------------------------------

    ftse_mib_bt = (
        build_benchmark_backtest(
            market_prices,
            effective_start,
            effective_end,
            capital,
        )
    )

    # -----------------------------------------------------
    # METRICS
    # -----------------------------------------------------

    max_bt_metrics = (
        _cost_adjusted_metrics(max_sharpe_bt, capital, risk_free_rate)
    )

    ff3_bt_metrics = _cost_adjusted_metrics(ff3_bt, capital, risk_free_rate)
    ff5_bt_metrics = _cost_adjusted_metrics(ff5_bt, capital, risk_free_rate)
    ff3_factor_bt_metrics = _cost_adjusted_metrics(ff3_factor_bt, capital, risk_free_rate)
    ff5_factor_bt_metrics = _cost_adjusted_metrics(ff5_factor_bt, capital, risk_free_rate)

    capm_bt_metrics = (
        _cost_adjusted_metrics(capm_bt, capital, risk_free_rate)
    )

    min_bt_metrics = (
        _cost_adjusted_metrics(min_vol_bt, capital, risk_free_rate)
    )

    risk_parity_bt_metrics = (
        _cost_adjusted_metrics(risk_parity_bt, capital, risk_free_rate)
    )

    hrp_bt_metrics = (
        _cost_adjusted_metrics(hrp_bt, capital, risk_free_rate)
    )

    equal_bt_metrics = (
        _cost_adjusted_metrics(equal_weight_bt, capital, risk_free_rate)
    )

    ftse_bt_metrics = (
        calculate_backtest_metrics(
            ftse_mib_bt,
            risk_free_rate,
        )
    )

    transaction_cost_summary = {}
    if transaction_costs is not None:
        for name, curve in {
            "Max Sharpe": max_sharpe_bt, "CAPM": capm_bt,
            "FF3": ff3_bt, "FF5": ff5_bt,
            "FF3 Factor Cov": ff3_factor_bt, "FF5 Factor Cov": ff5_factor_bt,
            "Min Volatility": min_vol_bt, "Risk Parity": risk_parity_bt,
            "HRP": hrp_bt, "Equal Weight": equal_weight_bt,
        }.items():
            if curve.empty:
                continue
            log = curve.attrs.get("transaction_log", pd.DataFrame())
            gross = curve.get("Gross Portfolio Value")
            transaction_cost_summary[name] = {
                "Total Costs (€)": float(log["Total Cost"].sum()) if not log.empty else 0.0,
                "Orders": int(log["Orders"].sum()) if not log.empty else 0,
                "Gross Return (%)": (float(gross.iloc[-1]) / capital - 1) * 100 if gross is not None and len(gross) else float("nan"),
                "Net Return (%)": (float(curve["Portfolio Value"].iloc[-1]) / capital - 1) * 100,
            }

    ml_runs, ml_errors, ml_cache = {}, {}, {}
    if ml_configs:
        from src.ml_estimators import fit_portfolio, summarize_backtest
    for name, config in (ml_configs or {}).items():
        try:
            estimator = fit_portfolio
            if config.get("family") == "MC Construction":
                from src.mc_construction import fit_construction
                estimator = fit_construction
            curve, history = backtest_portfolio(
                prices, initial_capital=capital, lookback_days=lookback_days,
                rebalance_days=rebalance_days, risk_free_rate=risk_free_rate, max_weight=max_weight,
                selection_top_n=selection_top_n, selection_policy=selection_policy,
                shared_window_cache=shared_window_cache, historical_fundamentals=historical_fundamentals,
                active_factors=active_factors, transaction_costs=transaction_costs, market=market,
                capture_initial_ex_ante=True,
                input_estimator=lambda training: estimator(training, config, risk_free_rate, max_weight, ml_cache),
            )
            failure = curve.attrs.get("estimator_failure")
            curve = curve.loc[effective_start:effective_end].copy()
            if failure:
                ml_errors[name] = failure
                ml_runs[name] = {"curve": curve, "weights": history, "configuration": {**config, "training_sessions": lookback_days},
                                 "status": "Incomplete"}
                continue
            history = history.loc[:effective_end]
            ml_runs[name] = {"curve": curve, "weights": history, "configuration": {**config, "training_sessions": lookback_days},
                             "status": "Completed",
                             "metrics": summarize_backtest(curve, history, risk_free_rate)}
            cost_row = transaction_cost_row(curve, capital)
            if cost_row is not None:
                transaction_cost_summary[name] = cost_row
        except (ValueError, ImportError, RuntimeError, np.linalg.LinAlgError) as exc:
            ml_errors[name] = f"Historical fit or execution · {exc}"
    return {
        **({"portfolio_currency": configured["base_currency"], "unavailable_strategies": unavailable,
            "selection_configuration": configured} if configured else {}),
        "ml_runs": ml_runs, "ml_errors": ml_errors,
        "risk_prices": prices,
        "transaction_cost_summary": transaction_cost_summary,
        "transaction_cost_preset": transaction_costs,
        "tickers":
            tickers.copy(),

        "capital":
            capital,

        "risk_free_rate":
            risk_free_rate,

        "max_weight":
            max_weight,

        "effective_start":
            effective_start,

        "effective_end":
            effective_end,

        "max_sharpe_bt":
            max_sharpe_bt,

        "ff3_factor_bt": ff3_factor_bt,
        "ff3_factor_weights_history": ff3_factor_weights_history,
        "ff3_factor_cov_exposure_history": ff3_factor_cov_exposure_history,
        "ff3_factor_bt_metrics": ff3_factor_bt_metrics,
        "ff5_factor_bt": ff5_factor_bt,
        "ff5_factor_weights_history": ff5_factor_weights_history,
        "ff5_factor_cov_exposure_history": ff5_factor_cov_exposure_history,
        "ff5_factor_bt_metrics": ff5_factor_bt_metrics,
        "eur_rf_mode": eur_rf_mode if market == "Borsa Italiana" else None,
        "ff3_bt": ff3_bt,
        "ff3_weights_history": ff3_weights_history,
        "ff3_bt_metrics": ff3_bt_metrics,
        "ff3_factor_exposure_history": ff3_factor_exposure_history,
        "ff5_bt": ff5_bt,
        "ff5_weights_history": ff5_weights_history,
        "ff5_bt_metrics": ff5_bt_metrics,
        "ff5_factor_exposure_history": ff5_factor_exposure_history,

        "capm_bt":
            capm_bt,

        "min_vol_bt":
            min_vol_bt,

        "risk_parity_bt":
            risk_parity_bt,

        "hrp_bt":
            hrp_bt,

        "equal_weight_bt":
            equal_weight_bt,

        "ftse_mib_bt":
            ftse_mib_bt,

        "max_sharpe_weights_history":
            max_sharpe_weights_history,

        "capm_weights_history":
            capm_weights_history,

        "min_vol_weights_history":
            min_vol_weights_history,

        "risk_parity_weights_history":
            risk_parity_weights_history,

        "hrp_weights_history":
            hrp_weights_history,

        "equal_weight_weights_history":
            equal_weight_weights_history,

        "max_bt_metrics":
            max_bt_metrics,

        "capm_bt_metrics":
            capm_bt_metrics,

        "min_bt_metrics":
            min_bt_metrics,

        "risk_parity_bt_metrics":
            risk_parity_bt_metrics,

        "hrp_bt_metrics":
            hrp_bt_metrics,

        "equal_bt_metrics":
            equal_bt_metrics,

        "ftse_bt_metrics":
            ftse_bt_metrics,
    }


def render_nav_benchmark_chart(values, benchmark, key):
    lines = pd.concat([values.rename("Portfolio"), benchmark.rename("Benchmark")], axis=1).sort_index()
    paired = lines.dropna()
    figure = go.Figure()
    if len(paired) > 1:
        # Insert the intersection where the relative NAV changes sign.
        spread = paired["Portfolio"] - paired["Benchmark"]
        crossing = spread.mul(spread.shift()).lt(0)
        for date in spread.index[crossing]:
            position = spread.index.get_loc(date)
            previous = spread.index[position - 1]
            fraction = spread.loc[previous] / (spread.loc[previous] - spread.loc[date])
            intersection = previous + (date - previous) * fraction
            value = paired.at[previous, "Benchmark"] + fraction * (
                paired.at[date, "Benchmark"] - paired.at[previous, "Benchmark"]
            )
            paired.loc[intersection] = (value, value)
        paired = paired.sort_index()
        for upper, color in (
            (paired[["Portfolio", "Benchmark"]].max(axis=1), "rgba(52,211,153,0.30)"),
            (paired[["Portfolio", "Benchmark"]].min(axis=1), "rgba(248,113,113,0.36)"),
        ):
            figure.add_scatter(
                x=list(paired.index) + list(paired.index[::-1]),
                y=list(upper) + list(paired["Benchmark"].iloc[::-1]),
                fill="toself", fillcolor=color, mode="lines", line_width=0, hoverinfo="skip",
            )
    if not benchmark.empty:
        figure.add_scatter(x=benchmark.index, y=benchmark, name="Benchmark",
                           mode="lines", line=dict(color="#9caec6", width=1, dash="dot"))
    if not values.equals(benchmark):
        figure.add_scatter(x=values.index, y=values, name="Portfolio",
                           mode="lines", line=dict(color="#e1ecfc", width=1.3))
    figure.update_layout(
        height=74, margin=dict(l=0, r=0, t=4, b=4), showlegend=False,
        xaxis=dict(visible=False), yaxis=dict(visible=False),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
    )
    st.plotly_chart(figure, width="stretch", key=key, config={"displayModeBar": False})



# Bloomberg-inspired portfolio quadrant framing: subtle, not saturated.
st.markdown("""<style>
/* Both columns of each model row stretch to the same height. */
[data-testid="stHorizontalBlock"]:has(.st-key-portfolio_quadrant_minimum_volatility):has(.st-key-portfolio_quadrant_maximum_sharpe),
[data-testid="stHorizontalBlock"]:has(.st-key-portfolio_quadrant_risk_parity):has(.st-key-portfolio_quadrant_hierarchical_risk_parity) {
  align-items: stretch !important;
}
[data-testid="stColumn"]:has(> [data-testid="stVerticalBlock"] .st-key-portfolio_quadrant_minimum_volatility),
[data-testid="stColumn"]:has(> [data-testid="stVerticalBlock"] .st-key-portfolio_quadrant_maximum_sharpe),
[data-testid="stColumn"]:has(> [data-testid="stVerticalBlock"] .st-key-portfolio_quadrant_risk_parity),
[data-testid="stColumn"]:has(> [data-testid="stVerticalBlock"] .st-key-portfolio_quadrant_hierarchical_risk_parity) {
  align-self: stretch !important;
}
[data-testid="stColumn"]:has(.st-key-portfolio_quadrant_minimum_volatility) > [data-testid="stVerticalBlock"],
[data-testid="stColumn"]:has(.st-key-portfolio_quadrant_maximum_sharpe) > [data-testid="stVerticalBlock"],
[data-testid="stColumn"]:has(.st-key-portfolio_quadrant_risk_parity) > [data-testid="stVerticalBlock"],
[data-testid="stColumn"]:has(.st-key-portfolio_quadrant_hierarchical_risk_parity) > [data-testid="stVerticalBlock"] {
  height:100% !important;
}
.st-key-portfolio_quadrant_minimum_volatility,
.st-key-portfolio_quadrant_maximum_sharpe,
.st-key-portfolio_quadrant_risk_parity,
.st-key-portfolio_quadrant_hierarchical_risk_parity {
  flex: 1 1 auto !important;
  min-height: 100% !important;
  background: rgba(21, 27, 36, 0.54) !important;
  border: 1px solid rgba(126, 145, 166, 0.32) !important;
  border-radius: 5px !important;
  padding: 16px 15px 18px !important;
  box-shadow: inset 0 1px 0 rgba(255,255,255,0.035) !important;
}
.st-key-portfolio_quadrant_minimum_volatility { border-top: 3px solid #D7A24D !important; }
.st-key-portfolio_quadrant_maximum_sharpe { border-top: 3px solid #67A7C9 !important; }
.st-key-portfolio_quadrant_risk_parity { border-top: 3px solid #9B8CC9 !important; }
.st-key-portfolio_quadrant_hierarchical_risk_parity { border-top: 3px solid #6CA997 !important; }
.st-key-portfolio_quadrant_minimum_volatility h3,
.st-key-portfolio_quadrant_maximum_sharpe h3,
.st-key-portfolio_quadrant_risk_parity h3,
.st-key-portfolio_quadrant_hierarchical_risk_parity h3 {
  font-size: 1.18rem !important;
  letter-spacing: .01em;
  padding-bottom: 8px;
  border-bottom: 1px solid rgba(160,174,192,.18);
}

/* Backtesting configuration panels — matching portfolio quadrants. */
[data-testid="stHorizontalBlock"]:has(.st-key-backtest_standard_panel):has(.st-key-backtest_fixed_panel) { align-items: stretch !important; }
[data-testid="stColumn"]:has(.st-key-backtest_standard_panel),
[data-testid="stColumn"]:has(.st-key-backtest_fixed_panel) { align-self: stretch !important; }
[data-testid="stColumn"]:has(.st-key-backtest_standard_panel) > [data-testid="stVerticalBlock"],
[data-testid="stColumn"]:has(.st-key-backtest_fixed_panel) > [data-testid="stVerticalBlock"] { height: 100% !important; }
.st-key-backtest_standard_panel, .st-key-backtest_fixed_panel {
  flex: 1 1 auto !important;
  min-height: 100% !important;
  background: rgba(21,27,36,.40) !important;
  border: 1px solid rgba(126,145,166,.28) !important;
  border-radius: 6px !important;
  padding: 16px 16px 18px !important;
  box-shadow: inset 0 1px 0 rgba(255,255,255,.025) !important;
}
.st-key-backtest_standard_panel { border-top: 3px solid #D7A24D !important; }
.st-key-backtest_fixed_panel { border-top: 3px solid #67A7C9 !important; }
.st-key-backtest_standard_panel h3, .st-key-backtest_fixed_panel h3 {
  font-size: 1.18rem !important;
  padding-bottom: 8px !important;
  border-bottom: 1px solid rgba(160,174,192,.18) !important;
}
.st-key-backtest_standard_panel [data-testid="stAlert"],
.st-key-backtest_fixed_panel [data-testid="stAlert"] {
  background: rgba(28,65,92,.32) !important;
  border: 1px solid rgba(88,155,202,.19) !important;
  border-radius: 6px !important;
}
</style>""", unsafe_allow_html=True)

def select_backtest_allocation(result, result_key):
    allocations = {
        label: strategy for label, strategy in backtest_strategies(result).items()
        if strategy.get("weights") is not None and not strategy["weights"].empty
    }
    strategy = st.selectbox("Strategy", list(allocations), key=f"rebalance_strategy_{result_key}")
    return strategy, allocations[strategy]


def render_final_portfolio_values(result, key_suffix):
    capital = result["capital"]
    cards = []
    for label, strategy in backtest_strategies(result).items():
        values = strategy["curve"]["Portfolio Value"]
        nav = float(values.iloc[-1])
        cards.append((label, nav, nav / capital - 1, values))
    cards.sort(key=lambda card: card[2], reverse=True)

    st.subheader("Final Portfolio Value")
    st.html("""
        <style>
        [class*="st-key-final_nav_card_"] {
            background: linear-gradient(155deg, #19253a 0%, #141c29 65%, #111824 100%);
            border: 1px solid #304058;
            border-radius: 0.85rem;
            box-shadow: 0 4px 16px #0002;
            padding: 0.65rem 0.8rem;
        }
        [class*="st-key-final_nav_cards_"] [data-testid="stMetricLabel"] {
            color: #c1cde0;
            font-weight: 600;
        }
        [class*="st-key-final_nav_cards_"] [data-testid="stMetricValue"] {
            color: #f2f6ff;
            font-variant-numeric: tabular-nums;
        }
        </style>
    """)
    benchmark_curve = result.get("ftse_mib_bt")
    benchmark = (benchmark_curve["Portfolio Value"] if benchmark_curve is not None
                 else pd.Series(dtype=float))
    if not benchmark.empty:
        st.caption("Mini charts · dotted line: benchmark · green: portfolio above · red: portfolio below")
    with st.container(key=f"final_nav_cards_{key_suffix}"):
        for start in range(0, len(cards), 4):
            for offset, (column, card) in enumerate(zip(st.columns(4), cards[start:start + 4])):
                label, nav, total_return, trend = card
                card_key = f"{key_suffix}_{start + offset}"
                with column.container(key=f"final_nav_card_{card_key}"):
                    metric, chart = st.columns([3, 2], gap="small", vertical_alignment="center")
                    metric.metric(label, f"€{nav:,.2f}", delta=f"{total_return:+.2%}",
                                  delta_description="Total return")
                    with chart:
                        render_nav_benchmark_chart(trend, benchmark, f"nav_chart_{card_key}")


def render_backtest_parameters(result, lookback_label, backtest_period_label, rebalance_label):
    from html import escape

    start = result["effective_start"].strftime("%d/%m/%Y")
    end = result["effective_end"].strftime("%d/%m/%Y")
    fields = (
        ("Initial Capital", f"€{result['capital']:,.2f}"),
        ("Estimation Window", lookback_label),
        ("Backtest Period", backtest_period_label),
        ("Rebalancing", rebalance_label),
        ("Backtest Start", start),
        ("Effective Backtest", f"{start} → {end}"),
    )
    if result.get("eur_rf_mode"):
        fields += (("EUR Risk-Free Methodology", result["eur_rf_mode"]),)
    items = "".join(
        f"<div><dt>{label}</dt><dd>{escape(str(value))}</dd></div>"
        for label, value in fields
    )
    st.html("""
        <style>
        .backtest-parameters { border: 1px solid #3b414a; border-radius: 0.35rem;
                               background: #101216; color: #e1e7ee;
                               font: 0.86rem/1.4 "IBM Plex Mono", ui-monospace, monospace;
                               font-variant-numeric: tabular-nums; }
        .backtest-parameters dl { margin: 0; display: grid; gap: 1px;
                                  background: #272d35;
                                  grid-template-columns: repeat(auto-fit, minmax(9rem, 1fr)); }
        .backtest-parameters dl > div { background: #101216; min-width: 0; }
        .backtest-parameters dt { color: #ffc168; background: #202328;
                                  border-bottom: 2px solid #a96c2a; padding: 0.42rem 0.85rem;
                                  font-size: 0.78rem; font-weight: 650; text-transform: uppercase; }
        .backtest-parameters dd { margin: 0; padding: 0.55rem 0.85rem;
                                  font-weight: 600; overflow-wrap: anywhere; }
        </style>
        <section class="backtest-parameters" aria-label="Backtest parameters"><dl>"""
        + items + "</dl></section>"
    )


def render_terminal_table(comparison, formats, *, index_label, signed=()):
    from html import escape

    headers = "".join(
        f'<th scope="col" aria-sort="none"><button type="button">{escape(str(column))}</button></th>'
        for column in (index_label, *comparison.columns)
    )
    rows = []
    for strategy, metrics in comparison.iterrows():
        cells = []
        for column, value in metrics.items():
            tone = ""
            if pd.isna(value):
                text = "—"
            else:
                text = formats.get(column, "{}").format(value)
                if column in signed:
                    tone = "up" if value > 0 else "down" if value < 0 else ""
            sort_value = "" if pd.isna(value) else str(float(value))
            cells.append(f'<td class="{tone}" data-sort="{escape(sort_value)}">{escape(text)}</td>')
        row_class = ' class="benchmark"' if strategy == "Benchmark" else ""
        rows.append(f'<tr{row_class}><th scope="row">{escape(str(strategy))}</th>{"".join(cells)}</tr>')

    table_label = escape(index_label)
    st.html("""
        <style>
        .strategy-terminal { overflow-x: auto; border: 1px solid #3b414a; border-radius: 0.35rem;
                             color: #e1e7ee; background: #101216; }
        .strategy-terminal table { width: 100%; border-spacing: 0;
                                   font: 0.86rem/1.4 "IBM Plex Mono", ui-monospace, monospace;
                                   font-variant-numeric: tabular-nums; }
        .strategy-terminal th, .strategy-terminal td { padding: 0.42rem 0.85rem; white-space: nowrap; }
        .strategy-terminal thead th { color: #ffc168; background: #202328;
                                     border-bottom: 2px solid #a96c2a; text-transform: uppercase; }
        .strategy-terminal thead button {
            color: inherit; font: inherit; text-transform: inherit; cursor: pointer;
            background: transparent; border: 0; padding: 0; text-align: inherit; width: 100%;
        }
        .strategy-terminal thead button:hover { color: #ffe0ae; }
        .strategy-terminal th[aria-sort="ascending"] button::after { content: " ▲"; }
        .strategy-terminal th[aria-sort="descending"] button::after { content: " ▼"; }
        .strategy-terminal td, .strategy-terminal thead th { text-align: right; }
        .strategy-terminal th:first-child { text-align: left; position: sticky; left: 0; z-index: 1; }
        .strategy-terminal tbody tr { background: #101216; }
        .strategy-terminal tbody tr:nth-child(even) { background: #171b21; }
        .strategy-terminal tbody tr:hover { background: #252b34; }
        .strategy-terminal tbody th { background: inherit; font-weight: 550; }
        .strategy-terminal tbody th, .strategy-terminal td { border-bottom: 1px solid #272d35; }
        .strategy-terminal tbody tr.benchmark { background: #1d2a39; }
        .strategy-terminal .benchmark th, .strategy-terminal .benchmark td {
            border-top: 1px solid #607287; font-weight: 700;
        }
        .strategy-terminal .up { color: #6de0ad; }
        .strategy-terminal .down { color: #ff9299; }
        </style>
        """ + f'<div class="strategy-terminal"><table aria-label="{table_label}"><thead><tr>'  + headers + "</tr></thead><tbody>" + "".join(rows) + """
        </tbody></table>
        <script>
        (() => {
            const table = document.currentScript.parentElement.querySelector("table");
            const headers = Array.from(table.tHead.rows[0].cells);
            const body = table.tBodies[0];
            headers.forEach((header, index) => {
                header.querySelector("button").addEventListener("click", () => {
                    const previous = header.getAttribute("aria-sort");
                    const ascending = previous === "none" ? index === 0 : previous !== "ascending";
                    headers.forEach(cell => cell.setAttribute("aria-sort", "none"));
                    header.setAttribute("aria-sort", ascending ? "ascending" : "descending");
                    const direction = ascending ? 1 : -1;
                    const rows = Array.from(body.rows);
                    rows.sort((a, b) => {
                        if (index === 0) {
                            return direction * a.cells[0].textContent.localeCompare(b.cells[0].textContent);
                        }
                        const left = a.cells[index].dataset.sort;
                        const right = b.cells[index].dataset.sort;
                        if (left === "" || right === "") return Number(left === "") - Number(right === "");
                        return direction * (Number(left) - Number(right));
                    });
                    rows.forEach(row => body.appendChild(row));
                });
            });
        })();
        </script>
        </div>""", unsafe_allow_javascript=True
    )


def select_backtest_result(source):
    choice = st.session_state[f"backtest_result_nav_{source}"]
    st.session_state["backtest_result_view"] = choice
    other = "bottom" if source == "top" else "top"
    st.session_state[f"backtest_result_nav_{other}"] = choice
    st.session_state["backtest_result_scroll"] = source == "bottom"


def render_backtest_result_navigation(options, position):
    with st.container(key=f"backtest_result_bar_{position}"):
        st.segmented_control(
            "Backtest view", list(options), format_func=options.__getitem__,
            key=f"backtest_result_nav_{position}", selection_mode="single", required=True,
            label_visibility="collapsed", on_change=select_backtest_result, args=(position,),
        )


def start_backtest_result_navigation(options):
    selected = st.session_state.get("backtest_result_view")
    if selected not in options:
        selected = next(iter(options))
        st.session_state["backtest_result_view"] = selected
    for position in ("top", "bottom"):
        st.session_state[f"backtest_result_nav_{position}"] = selected

    st.html("""
        <style>
        [class*="st-key-backtest_result_bar_"] [role="radiogroup"] {
            gap: 0.55rem;
        }
        [class*="st-key-backtest_result_bar_"] button[role="radio"] {
            min-height: 3.5rem;
            padding: 0.75rem 1.35rem;
            border: 1px solid #304058 !important;
            border-radius: 0.65rem !important;
            background: linear-gradient(155deg, #19253a, #141c29) !important;
            color: #d9e4f5 !important;
        }
        [class*="st-key-backtest_result_bar_"] button[role="radio"] p {
            font: 650 1rem/1.25 "IBM Plex Mono", ui-monospace, monospace;
        }
        [class*="st-key-backtest_result_bar_"] button[role="radio"]:hover {
            border-color: #738bad !important;
        }
        [class*="st-key-backtest_result_bar_"] button[role="radio"][aria-checked="true"] {
            color: #ffc168 !important;
            border-color: #a96c2a !important;
            background: linear-gradient(155deg, #253247, #192337) !important;
            box-shadow: inset 0 -3px #ffc168;
        }
        </style>
        <div id="backtest-results-start"></div>
    """)
    if len(options) > 1:
        render_backtest_result_navigation(options, "top")
    if st.session_state.pop("backtest_result_scroll", False):
        st.html(f"""
            <script>
            requestAnimationFrame(() => requestAnimationFrame(() => {{
                document.getElementById("backtest-results-start")?.scrollIntoView({{block: "start"}});
            }}));
            </script><!-- {selected} -->
        """, unsafe_allow_javascript=True)
    return selected


def display_backtest_results(
    result,
    title,
    description,
    lookback_label,
    backtest_period_label,
    rebalance_label,
    result_key,
):

    if "ff3_bt" not in result:
        st.info("These results predate FF3 backtesting. Run Backtests again to include FF3.")
        return

    from src.benchmark_ui import render_benchmark_details
    from src.benchmarks import LEGACY_BENCHMARK, benchmark_label, benchmark_run_label

    benchmark_selection = result.get("selected_benchmarks", [LEGACY_BENCHMARK])
    etf_runs = result.get("etf_benchmarks", {})
    observed_only = any(run.get("status") == "COMPLETE_WITH_IMPUTATION" for run in etf_runs.values()) and st.checkbox(
        "Observed benchmark prices only", key=f"{result_key}_observed_benchmark",
    )
    if observed_only:
        etf_runs = {name: run for name, run in etf_runs.items()
                    if run.get("status") != "COMPLETE_WITH_IMPUTATION"}
    show_index = LEGACY_BENCHMARK in benchmark_selection
    for strategy, reason in result.get("unavailable_strategies", {}).items():
        st.caption(f"{strategy}: {reason}")
    index_label = (benchmark_label(LEGACY_BENCHMARK, result["benchmark_market"])
                   if "benchmark_market" in result else LEGACY_BENCHMARK)

    value_currency = result.get("portfolio_currency") or ("USD" if result.get("benchmark_market") == "USA" else "EUR")
    value_symbol = "$" if value_currency == "USD" else "€"

    st.header(title)

    st.caption(description)

    render_backtest_parameters(result, lookback_label, backtest_period_label, rebalance_label)
    st.subheader(
        "Strategy Comparison"
    )

    comparison = pd.DataFrame(
        {
            "Maximum Sharpe":
                result["max_bt_metrics"],

            "CAPM Maximum Sharpe":
                result["capm_bt_metrics"],

            "FF3 Maximum Sharpe":
                result["ff3_bt_metrics"],

            **({"FF5 Maximum Sharpe": result["ff5_bt_metrics"]}
               if "ff5_bt_metrics" in result else {}),

            **({"FF3 Factor Cov Maximum Sharpe": result["ff3_factor_bt_metrics"]}
               if "ff3_factor_bt_metrics" in result else {}),

            **({"FF5 Factor Cov Maximum Sharpe": result["ff5_factor_bt_metrics"]}
               if "ff5_factor_bt_metrics" in result else {}),

            "Minimum Volatility":
                result["min_bt_metrics"],

            "Risk Parity":
                result["risk_parity_bt_metrics"],

            "HRP":
                result["hrp_bt_metrics"],

            "Equal Weight":
                result["equal_bt_metrics"],

            "Benchmark":
                result["ftse_bt_metrics"],
        }
    ).T

    for name, message in result.get("ml_errors", {}).items():
        run = result.get("ml_runs", {}).get(name, {})
        status = run.get("status", "Unavailable")
        st.warning(f"{name} · {status}")
        with st.expander(f"{name} · failure diagnostics"):
            st.text(message)
            if status == "Incomplete":
                st.dataframe(run["weights"])
    for name, run in result.get("ml_runs", {}).items():
        if run.get("status") == "Incomplete":
            continue
        metrics = dict(run["metrics"])
        if run.get("configuration", {}).get("family") == "MC Construction":
            from src.mc_construction import tail
            losses = -run["curve"]["Daily Return"].to_numpy()
            metrics["Realized Daily VaR 95 (%)"], metrics["Realized Daily ES 95 (%)"] = (
                100 * value for value in tail(losses, .95)
            )
        metrics["Benchmark Excess Return"] = metrics["Total Return"] - result["ftse_bt_metrics"]["Total Return"]
        comparison = pd.concat([comparison, pd.DataFrame([metrics], index=[name])])
    if result.get("ml_runs"):
        st.caption("ML and Monte Carlo estimators are refit at historical decisions. "
                   "Current universe membership can introduce survivorship bias.")

    selected_names = result.get("selected_strategies")
    if selected_names is not None:
        comparison = comparison.loc[comparison.index.isin([*selected_names, "Benchmark"])]
    overlays = result.get("overlay_runs", {})
    for label, reason in result.get("overlay_errors", {}).items():
        st.warning(f"{label} · Overlay unavailable · {reason}")
    if overlays:
        overlay_rows = pd.DataFrame({run["label"]: run["metrics"] for run in overlays.values()}).T
        comparison = pd.concat([comparison, overlay_rows])

    if show_index:
        comparison = comparison.rename(index={LEGACY_BENCHMARK: index_label})
    else:
        comparison = comparison.drop(index=LEGACY_BENCHMARK, errors="ignore")
    if etf_runs:
        comparison = pd.concat([comparison, pd.DataFrame({
            benchmark_run_label(name, run): run["metrics"] for name, run in etf_runs.items()
        }).T])

    percentage_columns = [
        column
        for column
        in comparison.columns
        if (
            "Return" in column
            or "Volatility" in column
            or "Drawdown" in column
            or column in ("CAGR", "Daily VaR 95", "Daily ES 95", "Executed Turnover", "Time Below Full Exposure")
            or "Exposure" in column
        )
    ]

    comparison_format = {
        column: "{:.2%}"
        for column
        in percentage_columns
    }

    for column in comparison.columns:

        if (
            "Sharpe" in column
            or "Sortino" in column
        ):
            comparison_format[column] = (
                "{:.2f}"
            )

        if column == "Final Value":
            comparison_format[column] = (
                value_symbol + "{:,.2f}"
            )

    render_terminal_table(comparison, comparison_format, index_label="Strategy",
                          signed=("Total Return", "CAGR", "Max Drawdown"))

    if overlays:
        from src.backtest_overlay_ui import render_overlay_details
        render_overlay_details(overlays, result_key, render_terminal_table)

    render_benchmark_details(result, result.get("risk_free_rate", risk_free_rate), selected_names,
                             observed_only=observed_only)

    # =====================================================
    # PORTFOLIO GROWTH
    # =====================================================

    st.subheader(
        "Portfolio Growth"
    )

    portfolio_fig = go.Figure()

    portfolio_fig.add_trace(
        go.Scatter(
            x=result[
                "max_sharpe_bt"
            ].index,
            y=result[
                "max_sharpe_bt"
            ]["Portfolio Value"],
            mode="lines",
            name="Maximum Sharpe",
        )
    )

    portfolio_fig.add_trace(
        go.Scatter(
            x=result["capm_bt"].index,
            y=result["capm_bt"]["Portfolio Value"],
            mode="lines",
            name="CAPM Maximum Sharpe",
        )
    )

    portfolio_fig.add_trace(go.Scatter(
        x=result["ff3_bt"].index, y=result["ff3_bt"]["Portfolio Value"],
        mode="lines", name="FF3 Maximum Sharpe",
    ))
    if "ff5_bt" in result:
        portfolio_fig.add_trace(go.Scatter(
            x=result["ff5_bt"].index, y=result["ff5_bt"]["Portfolio Value"],
            mode="lines", name="FF5 Maximum Sharpe",
        ))

    for factor_label, factor_key, factor_color in (
        ("FF3 Factor Cov Maximum Sharpe", "ff3_factor_bt", "#00BFA5"),
        ("FF5 Factor Cov Maximum Sharpe", "ff5_factor_bt", "#FFD166"),
    ):
        factor_curve = result.get(factor_key)
        if isinstance(factor_curve, pd.DataFrame) and not factor_curve.empty and "Portfolio Value" in factor_curve.columns:
            portfolio_fig.add_trace(go.Scatter(
                x=factor_curve.index, y=factor_curve["Portfolio Value"],
                mode="lines", name=factor_label,
                line=dict(color=factor_color, width=2.5),
            ))

    portfolio_fig.add_trace(
        go.Scatter(
            x=result[
                "min_vol_bt"
            ].index,
            y=result[
                "min_vol_bt"
            ]["Portfolio Value"],
            mode="lines",
            name="Minimum Volatility",
        )
    )

    portfolio_fig.add_trace(
        go.Scatter(
            x=result[
                "risk_parity_bt"
            ].index,
            y=result[
                "risk_parity_bt"
            ]["Portfolio Value"],
            mode="lines",
            name="Risk Parity",
        )
    )

    portfolio_fig.add_trace(
        go.Scatter(
            x=result[
                "hrp_bt"
            ].index,
            y=result[
                "hrp_bt"
            ]["Portfolio Value"],
            mode="lines",
            name="HRP",
        )
    )

    portfolio_fig.add_trace(
        go.Scatter(
            x=result[
                "equal_weight_bt"
            ].index,
            y=result[
                "equal_weight_bt"
            ]["Portfolio Value"],
            mode="lines",
            name="Equal Weight",
        )
    )

    portfolio_fig.add_trace(
        go.Scatter(
            x=result[
                "ftse_mib_bt"
            ].index,
            y=result[
                "ftse_mib_bt"
            ]["Portfolio Value"],
            mode="lines",
            name="Benchmark",
        )
    )

    for name, run in result.get("ml_runs", {}).items():
        if run.get("status") == "Incomplete":
            name = f"{name} (incomplete)"
        curve = run["curve"]
        portfolio_fig.add_scatter(x=curve.index, y=curve["Portfolio Value"], mode="lines", name=name)

    if selected_names is not None:
        portfolio_fig.data = tuple(trace for trace in portfolio_fig.data
                               if trace.name.removesuffix(" (incomplete)") in [*selected_names, "Benchmark"])
    for run in overlays.values():
        curve = run["curve"]
        base_trace = next((trace for trace in portfolio_fig.data if trace.name == run["base"]), None)
        color = base_trace.line.color if base_trace else None
        portfolio_fig.add_scatter(x=curve.index, y=curve["Portfolio Value"], mode="lines",
                         name=run["label"], line=dict(dash="dash", color=color), legendgroup=run["base"])

    if show_index:
        for trace in portfolio_fig.data:
            if trace.name == LEGACY_BENCHMARK:
                trace.name = index_label
    else:
        portfolio_fig.data = tuple(trace for trace in portfolio_fig.data if trace.name != LEGACY_BENCHMARK)
    for name, run in etf_runs.items():
        curve = run["curve"]
        portfolio_fig.add_scatter(x=curve.index, y=curve["Portfolio Value"], name=benchmark_run_label(name, run), mode="lines",
                         line=dict(dash="dot"))

    portfolio_fig.update_layout(
        xaxis_title="Date",
        yaxis_title=f"Portfolio Value ({value_currency})",
        hovermode="x unified",
        legend_title="Strategy",
    )

    portfolio_fig.update_xaxes(
        title_text="Date",
        showline=True,
        linecolor="rgba(255, 255, 255, 0.45)",
        linewidth=1,
        zeroline=False,
    )

    portfolio_fig.update_yaxes(
        title_text=f"Portfolio Value ({value_currency})",
        tickprefix=value_symbol,
        tickformat=",.0f",
        showline=True,
        linecolor="rgba(255, 255, 255, 0.45)",
        linewidth=1,
        zeroline=False,
    )

    portfolio_fig.add_hline(
        y=result["capital"],
        line_dash="dash",
        line_width=1,
        line_color="rgba(255, 255, 255, 0.45)",
        annotation_text=f"Initial Capital · {value_symbol}{result['capital']:,.0f}",
        annotation_position="top left",
    )

    st.plotly_chart(
        portfolio_fig,
        use_container_width=True,
        key=f"growth_{result_key}",
    )

    # =====================================================
    # DRAWDOWN
    # =====================================================

    st.subheader(
        "Drawdown"
    )

    max_drawdown = (
        calculate_drawdown(
            result["max_sharpe_bt"]
        )
    )

    capm_drawdown = calculate_drawdown(
        result["capm_bt"]
    )

    ff3_drawdown = calculate_drawdown(result["ff3_bt"])
    ff5_drawdown = calculate_drawdown(result["ff5_bt"]) if "ff5_bt" in result else None

    min_drawdown = (
        calculate_drawdown(
            result["min_vol_bt"]
        )
    )

    risk_parity_drawdown = (
        calculate_drawdown(
            result["risk_parity_bt"]
        )
    )

    hrp_drawdown = (
        calculate_drawdown(
            result["hrp_bt"]
        )
    )

    equal_drawdown = (
        calculate_drawdown(
            result["equal_weight_bt"]
        )
    )

    ftse_drawdown = (
        calculate_drawdown(
            result["ftse_mib_bt"]
        )
    )

    drawdown_fig = go.Figure()

    drawdown_fig.add_trace(
        go.Scatter(
            x=max_drawdown.index,
            y=max_drawdown,
            mode="lines",
            name="Maximum Sharpe",
        )
    )

    drawdown_fig.add_trace(
        go.Scatter(
            x=capm_drawdown.index,
            y=capm_drawdown,
            mode="lines",
            name="CAPM Maximum Sharpe",
        )
    )

    drawdown_fig.add_trace(go.Scatter(
        x=ff3_drawdown.index, y=ff3_drawdown, mode="lines",
        name="FF3 Maximum Sharpe",
    ))
    if ff5_drawdown is not None:
        drawdown_fig.add_trace(go.Scatter(
            x=ff5_drawdown.index, y=ff5_drawdown, mode="lines",
            name="FF5 Maximum Sharpe",
        ))

    for factor_label, factor_key, factor_color in (
        ("FF3 Factor Cov Maximum Sharpe", "ff3_factor_bt", "#00BFA5"),
        ("FF5 Factor Cov Maximum Sharpe", "ff5_factor_bt", "#FFD166"),
    ):
        factor_curve = result.get(factor_key)
        if isinstance(factor_curve, pd.DataFrame) and not factor_curve.empty and "Portfolio Value" in factor_curve.columns:
            factor_drawdown = calculate_drawdown(factor_curve)
            drawdown_fig.add_trace(go.Scatter(
                x=factor_drawdown.index, y=factor_drawdown,
                mode="lines", name=factor_label,
                line=dict(color=factor_color, width=2.5),
            ))

    drawdown_fig.add_trace(
        go.Scatter(
            x=min_drawdown.index,
            y=min_drawdown,
            mode="lines",
            name="Minimum Volatility",
        )
    )

    drawdown_fig.add_trace(
        go.Scatter(
            x=risk_parity_drawdown.index,
            y=risk_parity_drawdown,
            mode="lines",
            name="Risk Parity",
        )
    )

    drawdown_fig.add_trace(
        go.Scatter(
            x=hrp_drawdown.index,
            y=hrp_drawdown,
            mode="lines",
            name="HRP",
        )
    )

    drawdown_fig.add_trace(
        go.Scatter(
            x=equal_drawdown.index,
            y=equal_drawdown,
            mode="lines",
            name="Equal Weight",
        )
    )

    drawdown_fig.add_trace(
        go.Scatter(
            x=ftse_drawdown.index,
            y=ftse_drawdown,
            mode="lines",
            name="Benchmark",
        )
    )

    for name, run in result.get("ml_runs", {}).items():
        if run.get("status") == "Incomplete":
            name = f"{name} (incomplete)"
        curve = run["curve"]
        drawdown_fig.add_scatter(x=curve.index, y=calculate_drawdown(curve), mode="lines", name=name)

    if selected_names is not None:
        drawdown_fig.data = tuple(trace for trace in drawdown_fig.data
                               if trace.name.removesuffix(" (incomplete)") in [*selected_names, "Benchmark"])
    for run in overlays.values():
        curve = run["curve"]
        base_trace = next((trace for trace in drawdown_fig.data if trace.name == run["base"]), None)
        color = base_trace.line.color if base_trace else None
        drawdown_fig.add_scatter(x=curve.index, y=calculate_drawdown(curve), mode="lines",
                         name=run["label"], line=dict(dash="dash", color=color), legendgroup=run["base"])

    if show_index:
        for trace in drawdown_fig.data:
            if trace.name == LEGACY_BENCHMARK:
                trace.name = index_label
    else:
        drawdown_fig.data = tuple(trace for trace in drawdown_fig.data if trace.name != LEGACY_BENCHMARK)
    for name, run in etf_runs.items():
        curve = run["curve"]
        drawdown_fig.add_scatter(x=curve.index, y=calculate_drawdown(curve), name=benchmark_run_label(name, run), mode="lines",
                         line=dict(dash="dot"))

    drawdown_fig.update_layout(
        hovermode="x unified",
        legend_title="Strategy",
    )

    drawdown_fig.update_xaxes(
        title_text="Date",
        showline=True,
        linecolor="rgba(255, 255, 255, 0.45)",
        linewidth=1,
        zeroline=False,
    )

    drawdown_fig.update_yaxes(
        title_text="Drawdown",
        tickformat=".0%",
        showline=True,
        linecolor="rgba(255, 255, 255, 0.45)",
        linewidth=1,
        zeroline=False,
    )

    st.plotly_chart(
        drawdown_fig,
        use_container_width=True,
        key=f"drawdown_{result_key}",
    )

    # =====================================================
    # REBALANCING HISTORY
    # =====================================================

    render_final_portfolio_values(result, result_key)

    fixed_horizon = result.get("is_fixed_horizon", False)
    history_title = "Initial Optimal Allocation" if fixed_horizon else "Rebalancing History"
    style_backtest_analysis_tabs()
    with st.container(key=f"backtest_analysis_tabs_{result_key}"):
        history_tab, risk_tab, cost_tab, attribution_tab, factor_risk_tab = st.tabs(
            [history_title, "Dynamic Component VaR", "Transaction Costs", "Factor Attribution", "Factor Risk Decomposition"],
            key=f"backtest_analysis_view_{result_key}", on_change="rerun",
        )

    if risk_tab.open:
        with risk_tab:
            from src.component_var_ui import render_dynamic_component_var
            render_dynamic_component_var(result, result_key, get_company_name)

    if history_tab.open:
        with history_tab:
            if fixed_horizon:
                st.caption("The initial target weights determine the quantities held throughout the test.")
            else:
                st.caption("Target weights at each rebalance. The table turnover measures changes in target weights.")

            rebalance_strategy, selected = select_backtest_allocation(result, result_key)
            selected_weights_history = selected["weights"]
            if not fixed_horizon:
                st.caption(f"Initial allocation · {selected_weights_history.index[0]:%d/%m/%Y}")
            rebalance_table = (
                prepare_rebalancing_history(
                    selected_weights_history
                )
            )

            rebalance_format = {
                column: "{:.2%}"
                for column
                in rebalance_table.columns
            }

            rebalance_table.index = rebalance_table.index.strftime("%Y-%m-%d")
            curve = selected["curve"]
            ex_ante = selected.get("ex_ante") or curve.attrs.get("initial_ex_ante_kpis")
            if ex_ante is not None:
                estimation_date = pd.Timestamp(
                    ex_ante.get("estimation_end", result.get("estimation_end"))
                ).strftime("%d/%m/%Y")
                st.caption(f"Initial historical ex-ante estimates through {estimation_date} · annualized")
                for column, (label, value, color) in zip(st.columns(3), (
                    ("Expected Return", f"{ex_ante['expected_return']:.2%}", "green"),
                    ("Volatility", f"{ex_ante['volatility']:.2%}", "red"),
                    ("Sharpe Ratio", f"{ex_ante['sharpe']:.2f}", "blue"),
                )):
                    with column:
                        colored_metric(label, value, color)
            else:
                st.info("Run this backtest again to generate historical ex-ante KPIs.")

            trade_log = curve.attrs.get("transaction_log")
            if trade_log is not None and "Executed Turnover" in trade_log:
                turnover_series = trade_log.set_index("Rebalance Date")["Executed Turnover"]
                turnover_series = turnover_series.reindex(selected_weights_history.index)
                turnover_label = "Executed turnover (buys + sells)"
            else:
                turnover_series = calculate_turnover(selected_weights_history)
                turnover_label = "Target-weight turnover proxy"
            st.caption(turnover_label)

            if len(turnover_series) > 1:

                average_turnover = (
                    turnover_series
                    .iloc[1:]
                    .mean()
                )

                max_turnover = (
                    turnover_series
                    .iloc[1:]
                    .max()
                )

                total_turnover = (
                    turnover_series
                    .iloc[1:]
                    .sum()
                )

            else:

                average_turnover = 0.0
                max_turnover = 0.0
                total_turnover = 0.0

            for column, (label, value, color) in zip(st.columns(3), (
                ("Average Turnover", average_turnover, "blue"),
                ("Maximum Turnover", max_turnover, "yellow"),
                ("Cumulative Turnover", total_turnover, "purple"),
            )):
                with column:
                    colored_metric(label, f"{value:.2%}", color)

            render_terminal_table(rebalance_table, rebalance_format, index_label="Rebalance Date")
            export_name = "initial_optimal_allocation" if fixed_horizon else "rebalancing_history"
            strategy_slug = re.sub(r"[^a-z0-9]+", "_", rebalance_strategy.lower()).strip("_")
            st.download_button(
                f"Download {history_title} (CSV)",
                data=allocation_csv(rebalance_table),
                file_name=f"{export_name}_{result_key}_{strategy_slug}.csv",
                mime="text/csv", key=f"backtest_history_export_{result_key}", on_click="ignore",
            )

    if cost_tab.open:
        with cost_tab:
            cost_summary = result.get("transaction_cost_summary", {})
            if not cost_summary:
                st.info("No transaction costs were recorded for this backtest.")
            else:
                st.caption("Costs are deducted from the portfolio cash at each actual rebalance; "
                           "gross is a cost-free counterfactual using the same target weights. "
                           "The index benchmark has no simulated trading costs.")
                costs = pd.DataFrame.from_dict(cost_summary, orient="index")
                strategy = st.selectbox("Strategy cost breakdown", costs.index.tolist(),
                                        key=f"cost_strategy_{result_key}")
                selected = costs.loc[strategy]
                cost_drag = selected["Gross Return (%)"] - selected["Net Return (%)"]
                for column, (label, value, color) in zip(st.columns(3), (
                    ("Total Trading Costs", f"€{selected['Total Costs (€)']:,.2f}", "red"),
                    ("Orders", f"{selected['Orders']:,.0f}", "blue"),
                    ("Gross − Net Return", f"{cost_drag:.2f} pp", "yellow"),
                )):
                    with column:
                        colored_metric(label, value, color)
                render_terminal_table(
                    costs,
                    {"Total Costs (€)": "€{:,.2f}", "Orders": "{:,.0f}",
                     "Gross Return (%)": "{:+.2f}%", "Net Return (%)": "{:+.2f}%"},
                    index_label="Strategy", signed=("Gross Return (%)", "Net Return (%)"),
                )


    if factor_risk_tab.open:
        with factor_risk_tab:
            from src.factor_risk_ui import render_factor_risk
            render_factor_risk(result, result_key, colored_metric)

    if attribution_tab.open:
        with attribution_tab:
            if any(run.get("status", "Completed") == "Completed" for run in result.get("ml_runs", {}).values()):
                st.caption("Factor attribution is available for the supported Fama–French strategies. ML attribution is unavailable.")
            complete_factor_attributions(result)
            if not any(f"{model}_{suffix}" in result
                       for model in ("ff3", "ff5", "ff3_factor", "ff5_factor")
                       for suffix in ("performance_attribution", "attribution_error")):
                st.info("Factor performance attribution is unavailable for this backtest.")
            render_factor_attribution(result, key_suffix=result_key)
            render_factor_exposure_history(result, key_suffix=result_key)



# =========================================================
# SESSION STATE
# =========================================================

if "optimization_results" not in st.session_state:
    st.session_state.optimization_results = None

if "factor_model_results" not in st.session_state:
    st.session_state.factor_model_results = None

if (
    st.session_state.factor_model_results is not None
    and (
        "asset_returns" not in st.session_state.factor_model_results
        or "market_returns" not in st.session_state.factor_model_results
    )
):
    st.session_state.factor_model_results = None

if "ff3_results" not in st.session_state:
    st.session_state.ff3_results = None
if "ff5_results" not in st.session_state:
    st.session_state.ff5_results = None

if "standard_backtest_results" not in st.session_state:
    st.session_state.standard_backtest_results = None

if "fixed_backtest_results" not in st.session_state:
    st.session_state.fixed_backtest_results = None

# Invalida risultati creati con versioni precedenti dell'app,
# prima dell'introduzione di HRP.
if (
    st.session_state.optimization_results is not None
    and "hrp_weights" not in st.session_state.optimization_results
):
    st.session_state.optimization_results = None

# Standard Walk-Forward può avere due formati:
# 1) legacy/singola policy: risultato flat con "hrp_bt" e "capm_bt"
# 2) Fixed/Dynamic: dict {"fixed": result, "dynamic": result}
#
# Non bisogna invalidare il secondo formato: altrimenti al rerun causato
# da "Save Experiment" i risultati Standard vengono cancellati prima
# di essere inseriti nello snapshot.
if st.session_state.standard_backtest_results is not None:
    _standard_state = st.session_state.standard_backtest_results

    if isinstance(_standard_state, dict):
        _is_flat_standard_result = (
            "hrp_bt" in _standard_state
            and "capm_bt" in _standard_state
        )

        _policy_results = [
            result
            for policy, result in _standard_state.items()
            if policy in ("fixed", "dynamic")
            and isinstance(result, dict)
        ]

        _is_policy_standard_result = (
            len(_policy_results) > 0
            and all(
                "hrp_bt" in result
                and "capm_bt" in result
                for result in _policy_results
            )
        )

        if not (
            _is_flat_standard_result
            or _is_policy_standard_result
        ):
            st.session_state.standard_backtest_results = None
    else:
        st.session_state.standard_backtest_results = None

if (
    st.session_state.fixed_backtest_results is not None
    and (
        "hrp_bt" not in st.session_state.fixed_backtest_results
        or "capm_bt" not in st.session_state.fixed_backtest_results
    )
):
    st.session_state.fixed_backtest_results = None


# =========================================================
# HEADER
# =========================================================

st.html("""
<style>
/* KangemiEdu translucent dark UI — visual only; no quantitative logic changes. */
:root { --kg-surface:rgba(30,41,59,.30); --kg-surface-hover:rgba(39,52,72,.40);
  --kg-border:rgba(148,163,184,.12); --kg-text:#e9eff8; --kg-muted:#a8b6c8;
  --kg-accent:#e7ad65; }
[data-testid="stAppViewContainer"] { background:#0e1117; }
[data-testid="stMainBlockContainer"], .block-container {
  padding-top:1.15rem !important; padding-bottom:2.2rem !important;
}
/* Terminal typography for the interface, with body copy left in the app font. */
[data-testid="stAppViewContainer"] {
  --kg-terminal-font:"IBM Plex Mono",ui-monospace,monospace;
}
[data-testid="stAppViewContainer"] :is(h1,h2,h3,h4,h5,h6) {
  font-family:var(--kg-terminal-font);
}
[data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"] p {
  font-family:var(--kg-terminal-font);
}
[data-testid="stAppViewContainer"] :is([data-testid="stMetricLabel"],[data-testid="stMetricValue"],
  [data-testid="stMetricDelta"],.kangemi-colored-metric) {
  font-family:var(--kg-terminal-font);font-variant-numeric:tabular-nums;
}
/* Uniform rhythm between top-level page components. */
[data-testid="stMainBlockContainer"] > div { gap:.75rem; }
[data-testid="stVerticalBlock"] { gap:.75rem; }
[data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:empty { display:none; }
h1,h2,h3 { letter-spacing:-.025em; }
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3 { margin-top:.35rem; margin-bottom:.2rem; }
[data-testid="stCaptionContainer"] { color:var(--kg-muted); }
.kangemi-app-header {
  background:linear-gradient(115deg,rgba(30,41,59,.40),rgba(16,22,32,.20) 75%);
  border:1px solid var(--kg-border); border-left:3px solid var(--kg-accent);
  border-radius:.65rem; padding:.95rem 1.25rem 1rem; color:var(--kg-text);
}
.kangemi-app-header .brand {
  color:var(--kg-accent);font:650 .76rem/1.3 "IBM Plex Mono",ui-monospace,monospace;
  letter-spacing:.055em;
}
.kangemi-app-header h1 {
  margin:.18rem 0 .28rem;padding:0;font-size:clamp(1.55rem,2.4vw,2.15rem);
  line-height:1.14;letter-spacing:-.035em;color:var(--kg-text);
}
.kangemi-app-header p { margin:0;color:var(--kg-muted);font-size:.88rem; }
.st-key-kangemi_main_navigation [role="tablist"] {
  background:rgba(30,41,59,.23);border:1px solid var(--kg-border);
  border-radius:.55rem;gap:.1rem;overflow-x:auto;
}
.st-key-kangemi_main_navigation [role="tab"] {
  min-height:2.65rem;padding-inline:.72rem;white-space:nowrap;
  background:transparent;border-radius:.3rem .3rem 0 0;
}
.st-key-kangemi_main_navigation [role="tab"] p {
  font:600 .76rem/1.25 "IBM Plex Mono",ui-monospace,monospace;
}
.st-key-kangemi_main_navigation [role="tab"][aria-selected="true"] {
  color:var(--kg-accent);background:rgba(148,163,184,.095);
  box-shadow:inset 0 -2px var(--kg-accent);
}
.st-key-kangemi_main_navigation [data-baseweb="tab-highlight"] {
  background-color:var(--kg-accent) !important;
}
/* Page-level hero: visually connects the section title to its tools. */
.kangemi-section-hero {
  background:linear-gradient(110deg,rgba(30,41,59,.30),rgba(30,41,59,.10));
  border:1px solid rgba(148,163,184,.12);
  border-left:3px solid rgba(231,173,101,.78);
  border-radius:.65rem;
  padding:1rem 1.2rem;
  margin:.15rem 0 .25rem;
}
.kangemi-section-eyebrow {
  font:600 .67rem/1.4 "IBM Plex Mono",ui-monospace,monospace;
  color:rgba(231,173,101,.82);letter-spacing:.09em;margin-bottom:.3rem;
}
.kangemi-section-hero h2 {
  color:#e9eff8;font-size:clamp(1.45rem,2.2vw,1.9rem);
  letter-spacing:-.03em;line-height:1.2;margin:0 0 .35rem;
}
.kangemi-section-hero p {
  color:#a8b6c8;font-size:.88rem;line-height:1.5;
  max-width:85ch;margin:0;
}
@media(max-width:850px) { .kangemi-section-hero {padding:.85rem 1rem;} }
/* Sidebar: remove Streamlit's reserved top whitespace above first widget. */
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
  padding-top: 0 !important;
}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
  padding-top: .35rem !important;
  margin-top: 0 !important;
}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > div,
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] {
  margin-top: 0 !important;
}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] h2:first-child,
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] h3:first-child {
  margin-top: 0 !important;
}
/* Sidebar — quiet glass styling, tighter rhythm, readable controls. */
[data-testid="stSidebar"] {
  background:linear-gradient(180deg,rgba(24,30,42,.94),rgba(18,23,33,.97)) !important;
  border-right:1px solid rgba(148,163,184,.12);
}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {padding-top:.35rem !important;}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap:.58rem;}
[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3 {
  font-size:1.01rem !important;line-height:1.35;margin:.65rem 0 .12rem;
  letter-spacing:-.015em;
}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
  font-size:.79rem;font-weight:600;color:rgba(231,237,246,.88);
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
  font-size:.73rem;line-height:1.5;color:rgba(169,184,204,.72);
}
[data-testid="stSidebar"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] [data-baseweb="input"] {
  background:rgba(10,16,27,.48) !important;
  border:1px solid rgba(148,163,184,.14) !important;
  border-radius:.5rem !important;
}
[data-testid="stSidebar"] [data-testid="stAlert"] {
  background:rgba(48,91,133,.13) !important;
  border:1px solid rgba(90,151,208,.17) !important;
  border-radius:.55rem;padding:.65rem .8rem;
}
[data-testid="stSidebar"] [data-testid="stAlert"] p {
  color:rgba(175,207,236,.88);font-size:.76rem;line-height:1.55;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label,
[data-testid="stSidebar"] [data-testid="stToggle"] label {font-size:.79rem;}
[data-testid="stSidebar"] hr {border-color:rgba(148,163,184,.12);margin:.6rem 0;}
[data-testid="stSidebar"] [data-testid="stExpander"] {
  border:1px solid rgba(148,163,184,.12);background:rgba(30,41,59,.18);
  border-radius:.55rem;
}
/* All existing kangemi_controls_* containers share the same light glass surface. */
[class*="st-key-kangemi_controls_"] {
  background:var(--kg-surface);border:1px solid var(--kg-border);
  border-radius:.65rem;padding:.85rem 1rem;
}
[class*="st-key-kangemi_controls_"] [data-testid="stWidgetLabel"] p {
  color:var(--kg-accent);font:600 .8rem/1.3 "IBM Plex Mono",ui-monospace,monospace;
}
[class*="st-key-kangemi_controls_"] [data-baseweb="select"] > div,
[class*="st-key-kangemi_controls_"] [data-baseweb="input"] {
  background:rgba(15,23,42,.38);border-color:rgba(148,163,184,.18);
}
[class*="st-key-kangemi_controls_"] [data-baseweb="tag"] {
  background:rgba(90,114,147,.28);color:var(--kg-text);
}
[class*="st-key-kangemi_controls_"] button[data-testid="stBaseButton-primary"] {
  background:rgba(231,173,101,.88) !important;color:#171c25 !important;
  border:1px solid rgba(255,198,124,.55);min-height:2.5rem;font-weight:700;
}
[class*="st-key-kangemi_controls_"] button[data-testid="stBaseButton-primary"]:hover {
  background:rgba(245,190,120,.98) !important;border-color:#f5be78;
}
[class*="st-key-kangemi_controls_"] button[role="radio"] {
  min-height:2.45rem;background:rgba(30,41,59,.28) !important;
  border-color:var(--kg-border) !important;color:#d9e4f5 !important;
}
[class*="st-key-kangemi_controls_"] button[role="radio"][aria-checked="true"] {
  color:var(--kg-accent) !important;border-color:rgba(231,173,101,.45) !important;
  box-shadow:inset 0 -2px var(--kg-accent);
}
/* Optimization tab: compact unified panel and quiet guidance message. */
.st-key-kangemi_controls_optimization { margin-top:.1rem; }
.st-key-kangemi_controls_optimization [data-testid="stHorizontalBlock"] { gap:1rem; }
.st-key-kangemi_controls_optimization [data-testid="stVerticalBlock"] { gap:.3rem; }
.st-key-kangemi_optimization_intro {
  background:transparent;border:0;padding:0 0 .15rem;
}
.st-key-kangemi_optimization_intro h2,
.st-key-kangemi_optimization_intro h3 { margin:0 0 .2rem; }
.st-key-kangemi_optimization_notice, .st-key-kangemi_backtest_notice {
  background:rgba(30,41,59,.23);border:1px solid var(--kg-border);
  border-radius:.5rem;padding:.65rem .85rem;color:var(--kg-muted);
}
.st-key-kangemi_optimization_notice p, .st-key-kangemi_backtest_notice p { margin:0;font-size:.86rem; }
@media(max-width:850px) {
  .kangemi-app-header { padding:.8rem 1rem; }
  .st-key-kangemi_main_navigation [role="tab"] { padding-inline:.55rem; }
  [class*="st-key-kangemi_controls_"] { padding:.7rem .75rem; }
}
.kangemi-screening-kpis {
  display:grid;grid-template-columns:repeat(auto-fit,minmax(10rem,1fr));gap:.75rem;
}
.kangemi-screening-kpis > div {
  background:var(--kg-surface);border:1px solid var(--kg-border);
  border-inline-start:2px solid var(--kpi-accent);border-radius:.55rem;padding:.65rem .85rem;
}
.kangemi-screening-kpis .selected {--kpi-accent:var(--kg-accent);}
.kangemi-screening-kpis .eligible {--kpi-accent:#83a9d3;}
.kangemi-screening-kpis .excluded {--kpi-accent:#d78f96;}
.kangemi-screening-kpis span {
  display:block;color:var(--kpi-accent);font:600 .77rem/1.3 "IBM Plex Mono",ui-monospace,monospace;
}
.kangemi-screening-kpis strong {
  display:block;color:var(--kg-text);font-size:1.38rem;line-height:1.3;
  font-variant-numeric:tabular-nums;margin-top:.25rem;
}
.st-key-kangemi_quant_ranking {
  border:1px solid var(--kg-border);border-radius:.55rem;padding:.65rem .85rem .8rem;
}
.st-key-kangemi_quant_ranking h4 {
  color:var(--kg-accent);font:650 .9rem/1.3 "IBM Plex Mono",ui-monospace,monospace;
}
</style>
<header class="kangemi-app-header">
  <div class="brand">KangemiEdu</div>
  <h1>Quant Portfolio Optimizer</h1>
  <p>Quantitative portfolio analysis and optimization based on Modern Portfolio Theory.</p>
</header>
""")


# =========================================================
# ASSET SELECTION STATE
# =========================================================

if "screening_results" not in st.session_state:
    st.session_state.screening_results = None

if "quant_selected_tickers" not in st.session_state:
    st.session_state.quant_selected_tickers = []


# =========================================================
# SIDEBAR — ONLY COMMON PORTFOLIO PARAMETERS
# =========================================================

st.sidebar.header(
    "Portfolio Parameters"
)


# ---------------------------------------------------------
# MARKET
# ---------------------------------------------------------

available_markets = sorted(instruments["market"].dropna().unique().tolist())
if not available_markets:
    st.error("No investment markets found in data/instruments.csv.")
    st.stop()
# A single market is deliberately selected at a time. Existing multiselect
# session state is ignored so older sessions cannot combine markets.
default_market = "Borsa Italiana" if "Borsa Italiana" in available_markets else available_markets[0]
market = st.sidebar.selectbox(
    "Investment market",
    options=available_markets,
    index=available_markets.index(default_market),
    key="investment_market_single",
)
ACTIVE_MARKETS = [market]  # Keep compatibility with get_prices and existing engines.
market_instruments = (
    instruments.loc[instruments["market"] == market]
    .drop_duplicates(subset="ticker")
    .sort_values("name")
    .copy()
)
# Yahoo identifiers verified for current screening. Keep the historical
# candidate catalog separate from current symbol aliases.
current_instruments = instruments.copy()
italian = current_instruments["market"].eq("Borsa Italiana")
current_instruments.loc[italian, "ticker"] = current_instruments.loc[italian, "ticker"].replace({
    "AQF.MI": "ECNL.MI", "GEF.MI": "GE.MI", "MUT.MI": "MOL.MI",
    "SECO.MI": "IOT.MI", "SO.MI": "SGF.MI", "TFI.MI": "TFIN.MI", "TIS.MI": "TSL.MI",
})
current_market_instruments = current_instruments.loc[
    current_instruments["market"].eq(market)
].drop_duplicates(subset="ticker").sort_values("name")
benchmark_by_market = {
    "Borsa Italiana": ("FTSE MIB (Italy)", "FTSEMIB.MI"),
    "USA": ("S&P 500 (USA)", "^GSPC"),
}
benchmark_label, ACTIVE_BENCHMARK = benchmark_by_market.get(
    market, (f"Benchmark for {market}", "FTSEMIB.MI")
)
FTSE_MIB_TICKER = ACTIVE_BENCHMARK  # Legacy name used by existing engines.
st.sidebar.caption(
    f"Universe: {len(market_instruments)} securities | Benchmark: {benchmark_label}"
)
if market == "USA" and not st.session_state.get("hybrid_manual"):
    st.sidebar.caption(
        "US stock prices and S&P 500 benchmark remain in USD. "
        "FF3/FF5 use US factors in USD; no FX conversion."
    )


# ---------------------------------------------------------
# ASSET SELECTION MODE
# ---------------------------------------------------------

selection_mode = st.sidebar.radio(
    "Asset selection",
    ["Manual Selection", "Quant Selection"],
    horizontal=True,
)

if selection_mode == "Manual Selection":

    selected_names = st.sidebar.multiselect(
        "Select instruments",
        options=market_instruments["ticker"].tolist(),
        default=[],
        format_func=lambda t: f"{market_instruments.loc[market_instruments['ticker'] == t, 'name'].iloc[0]} ({t})",
        placeholder="Type to search a company...",
    )

    selected_instruments = market_instruments[
        market_instruments["ticker"].isin(selected_names)
    ]

    tickers = selected_instruments["ticker"].tolist()

    if selected_instruments.empty:
        st.sidebar.caption("No instruments selected.")
    else:
        st.sidebar.caption(
            f"{len(selected_instruments)} instruments selected"
        )

else:

    quant_tickers = [
        ticker
        for ticker in st.session_state.quant_selected_tickers
        if ticker in set(current_market_instruments["ticker"])
    ]

    selected_instruments = current_market_instruments[
        current_market_instruments["ticker"].isin(quant_tickers)
    ]

    tickers = selected_instruments["ticker"].tolist()

    if not tickers:
        st.sidebar.caption(
            "Run the Asset Selection screener to generate the portfolio universe."
        )
    else:
        st.sidebar.caption(
            f"{len(tickers)} instruments selected by the quant screener"
        )


from src.hybrid_ui import active_universe

effective_selection = active_universe(market, current_market_instruments)
if effective_selection is not None:
    configure_portfolio(effective_selection)
    tickers = [asset["ticker"] for asset in effective_selection["assets"]]
    st.sidebar.caption(f"Final universe: {len(tickers)} assets · {effective_selection['base_currency']}")

# ---------------------------------------------------------
# RISK-FREE RATE
# ---------------------------------------------------------

risk_free_rate = (
    st.sidebar.number_input(
        "Risk-free rate",
        min_value=0.0,
        max_value=0.20,
        value=0.0,
        step=0.005,
        format="%.3f",
    )
)


# ---------------------------------------------------------
# CAPITAL
# ---------------------------------------------------------

capital = (
    st.sidebar.number_input(
        "Investment capital",
        min_value=100.0,
        value=10000.0,
        step=1000.0,
        format="%.2f",
    )
)


# ---------------------------------------------------------
# DIVERSIFICATION
# ---------------------------------------------------------

st.sidebar.subheader(
    "Diversificazione"
)

use_max_weight = (
    st.sidebar.toggle(
        "Limita peso massimo per asset",
        value=False,
    )
)

if use_max_weight:

    max_weight_percent = (
        st.sidebar.slider(
            "Peso massimo per singolo asset",
            min_value=10,
            max_value=100,
            value=40,
            step=5,
            format="%d%%",
        )
    )

    max_weight = (
        max_weight_percent / 100
    )

    st.sidebar.info(
        f"Ogni singolo asset potrà "
        f"rappresentare al massimo "
        f"il {max_weight:.0%} "
        f"del portafoglio."
    )

else:

    max_weight = 1.0


# ---------------------------------------------------------
# FRACTIONAL SHARES
# ---------------------------------------------------------

st.sidebar.subheader(
    "Quote frazionarie"
)

use_fractional_shares = (
    st.sidebar.toggle(
        "Utilizza quote frazionarie",
        value=False,
    )
)

st.sidebar.info(
    "Attivando questa opzione, il portafoglio può "
    "utilizzare quote frazionarie (es. 3,42 azioni) "
    "per avvicinarsi maggiormente all'allocazione "
    "ottimale. Se disattivata, vengono utilizzate "
    "solo quote intere e il capitale non investito "
    "rimane come liquidità residua."
)


# =========================================================
# EXPERIMENT LAB — SAVE COMPLETE RUN
# =========================================================

st.sidebar.markdown("---")
st.sidebar.subheader("Experiment Lab")

experiment_name = st.sidebar.text_input(
    "Experiment name",
    placeholder="e.g. 3Y · Dynamic + Fixed · Quarterly",
    key="experiment_name",
)

save_experiment = st.sidebar.button(
    "Save Experiment",
    use_container_width=True,
    type="primary",
)

if save_experiment:
    has_any_result = any(
        st.session_state.get(key) is not None
        for key in (
            "screening_results",
            "optimization_results",
            "factor_model_results",
            "standard_backtest_results",
            "fixed_backtest_results",
        )
    )

    if not has_any_result:
        st.sidebar.error(
            "Run at least one analysis before saving the experiment."
        )
    else:
        try:
            snapshot = build_experiment_snapshot(
                experiment_name=experiment_name,
                market=market,
                selection_mode=selection_mode,
                tickers=tickers,
                risk_free_rate=risk_free_rate,
                capital=capital,
                use_fractional_shares=use_fractional_shares,
                use_max_weight=use_max_weight,
                max_weight=max_weight,
            )

            saved_path = save_experiment_snapshot(snapshot)

            st.session_state["last_saved_experiment"] = {
                "id": snapshot["experiment"]["id"],
                "name": snapshot["experiment"]["name"],
                "path": str(saved_path),
            }

            st.sidebar.success(
                f"Saved: {snapshot['experiment']['name']}"
            )

        except Exception as e:
            st.sidebar.error(
                f"Experiment save failed: {e}"
            )

saved_experiments = list_saved_experiments()

with st.sidebar.expander(
    f"Saved Experiments ({len(saved_experiments)})",
    expanded=False,
):
    if not saved_experiments:
        st.caption("No saved experiments yet.")
    else:
        for saved in saved_experiments[:10]:
            st.markdown(
                f"**{saved['Name']}**  \n"
                f"{saved['Saved At'][:19].replace('T', ' ')} · "
                f"{saved['Assets']} assets"
            )

            saved_file = Path(saved["_path"])
            if saved_file.exists():
                st.download_button(
                    "Download JSON",
                    data=saved_file.read_bytes(),
                    file_name=saved_file.name,
                    mime="application/json",
                    key=f"download_{saved['ID']}",
                    use_container_width=True,
                )

            st.caption(
                " · ".join(
                    [
                        f"Optimization: {saved['Optimization']}",
                        f"Factors: {saved['Factor Models']}",
                        f"Standard BT: {saved['Standard BT']}",
                        f"Fixed BT: {saved['Fixed BT']}",
                    ]
                )
            )


# =========================================================
# MAIN NAVIGATION
# =========================================================

with st.container(key="kangemi_main_navigation"):
    asset_selection_tab, optimization_tab, factor_models_tab, backtest_tab, robustness_tab, vix_tab, trading_signals_tab, time_series_tab, monte_carlo_tab, mc_construction_tab, volatility_tab, saved_experiments_tab, ml_tab = st.tabs(
        [
            "Asset Selection",
            "Portfolio Optimization",
            "Factor Models",
            "Backtesting",
            "Robustness Analysis",
            "VIX",
            "Trading Signals",
            "Time Series Portfolio",
            "Monte Carlo Simulation",
            "Monte Carlo Portfolio Construction",
            "Volatility Analytics",
            "Saved Experiments",
            "ML Return Forecasting",
        ], key="main_navigation", on_change="rerun"
    )


# =========================================================
# ASSET SELECTION TAB
# =========================================================

@st.cache_data(ttl=3600, show_spinner=False)
def cached_screening_correlation_prices(
    selected_tickers: tuple[str, ...],
    period: str,
) -> pd.DataFrame:
    """Load price histories for selected assets, retaining missing observations."""
    subset = current_instruments[current_instruments["ticker"].isin(selected_tickers)].copy()
    prices = build_price_matrix(subset, period=period)
    if prices.empty:
        raise ValueError("No historical prices were returned.")
    available = [t for t in selected_tickers if t in prices.columns]
    if len(available) < 2:
        raise ValueError("Fewer than two selected tickers have price data.")
    return prices.reindex(columns=list(selected_tickers))




def render_diversification_var_kpis(weights, covariance, portfolio_capital):
    """Show one-day 99% parametric VaR based on theoretical optimizer weights."""
    try:
        metrics = diversification_var(weights, covariance, portfolio_capital)
    except (ValueError, TypeError, KeyError) as exc:
        st.warning(f"Diversification VaR unavailable: {exc}")
        return
    v1, v2, v3 = st.columns(3)
    with v1:
        colored_metric("Undiversified VaR · 1D 99%", f"€{metrics['undiversified']:,.2f}", "red")
    with v2:
        colored_metric("Diversified VaR · 1D 99%", f"€{metrics['diversified']:,.2f}", "blue")
    with v3:
        colored_metric("Diversification Benefit", f"{metrics['benefit_pct']:.2f}%", "green")


with asset_selection_tab:
    if asset_selection_tab.open:
        from src.hybrid_ui import render_manual_selection
        render_manual_selection(market, current_market_instruments)

    st.markdown("### Quantitative asset screener")
    with st.container(key="kangemi_controls_screener"):
        quant_factors = st.multiselect(
            "Active Quant factors",
            options=["Momentum", "Risk", "Value", "Quality"],
            default=["Momentum", "Risk"],
            key="quant_active_factors",
            help="Default: Momentum and Risk only. Value/Quality require fundamentals."
        )
        if not quant_factors:
            st.warning("Select at least one Quant factor before running screening.")

        st.caption(
            "The model equally weights the selected signal families. "
            "By default, only Momentum and Risk are active. Each component is converted "
            "to a cross-sectional percentile score from 0 to 100."
        )

        screener_col1, screener_col2, screener_col3 = st.columns(
            [2, 2, 1],
            vertical_alignment="bottom",
        )

        with screener_col1:
            screening_period = st.selectbox(
                "Screening history",
                ["1y", "2y", "5y"],
                index=1,
                key="screening_period",
            )

        with screener_col2:
            max_top_n = max(2, len(market_instruments))
            default_top_n = min(10, max_top_n)

            screening_top_n = st.number_input(
                "Number of assets to select",
                min_value=2,
                max_value=max_top_n,
                value=default_top_n,
                step=1,
                key="screening_top_n",
            )

        with screener_col3:
            run_screening = st.button(
                "Run Screening",
                type="primary",
                use_container_width=True,
            )

        st.info(
            "Ticker validation is fault-tolerant: instruments with missing, invalid "
            "or unavailable Yahoo Finance price data are marked as Excluded. "
            "The remaining universe continues to be analysed normally."
        )

    if run_screening and quant_factors:

        with st.spinner(
            f"Screening {len(market_instruments)} instruments..."
        ):
            try:
                screening_results, quant_selected = screen_universe(
                    current_market_instruments,
                    period=screening_period,
                    top_n=int(screening_top_n),
                    min_components=len(quant_factors),
                    active_factors=quant_factors,
                )

                st.session_state.screening_results = {
                    "market": market,
                    "period": screening_period,
                    "top_n": int(screening_top_n),
                    "active_factors": list(quant_factors),
                    "table": screening_results,
                }

                st.session_state.quant_selected_tickers = quant_selected

            except Exception as e:
                st.error(f"Asset screening failed: {e}")

    screening_state = st.session_state.screening_results

    if screening_state is None:
        st.info(
            "Run the screener to rank the current market universe and "
            "automatically select the Top N assets."
        )

    elif screening_state.get("active_factors", ["Momentum", "Risk"]) != list(quant_factors):
        st.warning("Factor configuration changed: run screening again before backtesting.")
        st.session_state.quant_selected_tickers = []
    elif screening_state["market"] != market:
        st.warning(
            "The current screening results belong to another market. "
            "Run the screener again for the selected market."
        )

    else:

        screening_table = screening_state["table"].copy()

        selected_count = int(screening_table["Selected"].sum())
        excluded_count = int(
            screening_table["Status"].eq("Excluded").sum()
        )
        eligible_count = int(
            screening_table["Rank"].notna().sum()
        )

        st.html(f"""
            <div class="kangemi-screening-kpis">
                <div class="selected"><span>Selected Assets</span><strong>{selected_count}</strong></div>
                <div class="eligible"><span>Eligible Assets</span><strong>{eligible_count}</strong></div>
                <div class="excluded"><span>Excluded Assets</span><strong>{excluded_count}</strong></div>
            </div>
        """)

        display_columns = [
            "Rank",
            "Instrument",
            "Ticker",
            "Momentum Score",
            "Risk Score",
            "Value Score",
            "Quality Score",
            "Quant Score",
            "Status",
            "Reason",
        ]

        with st.container(key="kangemi_quant_ranking"):
            st.markdown("#### Quant Ranking")
            st.dataframe(
                screening_table[display_columns].style.format({
                    "Rank": "{:.0f}",
                    "Momentum Score": "{:.1f}",
                    "Risk Score": "{:.1f}",
                    "Value Score": "{:.1f}",
                    "Quality Score": "{:.1f}",
                    "Quant Score": "{:.1f}",
                }).set_properties(subset=["Quant Score"], **{"background-color": "#202d41", "font-weight": "600"}),
                use_container_width=True,
                hide_index=True,
            )

        selected_rows = screening_table[
            screening_table["Selected"]
        ].copy()

        if not selected_rows.empty:
            st.markdown("#### Selected Assets — Correlation Matrix")
            st.caption(
                "Pearson correlations of daily returns for the assets selected "
                "by the Quant Ranking. This is a diagnostic view: it does not "
                "change the ranking, selected tickers, or portfolio weights."
            )

            selected_tickers_corr = (
                selected_rows["Ticker"].dropna().astype(str).tolist()
            )

            if len(selected_tickers_corr) < 2:
                st.info("Select at least two assets to calculate correlations.")
            else:
                correlation_key = (tuple(selected_tickers_corr), screening_state["period"])
                if st.button("Calculate correlation matrix", key="calculate_screening_correlation"):
                    st.session_state.pop("screening_correlation", None)
                    with st.spinner("Loading selected assets' price histories..."):
                        try:
                            correlation_prices = cached_screening_correlation_prices(
                                tuple(selected_tickers_corr),
                                screening_state["period"],
                            )
                            correlation_returns = (
                                correlation_prices
                                .sort_index()
                                .pct_change(fill_method=None)
                            )
                            correlation_returns = correlation_returns.replace(
                                [np.inf, -np.inf], np.nan
                            )
                            correlation_matrix = correlation_returns.corr(
                                method="pearson", min_periods=60
                            ).reindex(
                                index=selected_tickers_corr,
                                columns=selected_tickers_corr,
                            )

                            st.session_state["screening_correlation"] = (correlation_key, correlation_matrix)
                        except Exception as corr_exc:
                            st.warning(
                                "The correlation matrix could not be calculated: "
                                f"{corr_exc}"
                            )

                cached_correlation = st.session_state.get("screening_correlation")
                if cached_correlation is not None and cached_correlation[0] == correlation_key:
                    correlation_matrix = cached_correlation[1]
                    import plotly.express as px

                    upper_triangle = np.triu(
                        np.ones(correlation_matrix.shape, dtype=bool), k=1
                    )
                    pairwise = correlation_matrix.where(upper_triangle).stack()
                    if pairwise.empty:
                        st.warning(
                            "Insufficient overlapping daily returns "
                            "to estimate pairwise correlations."
                        )
                    else:
                        avg_corr = float(pairwise.mean())
                        highest_corr = float(pairwise.max())
                        high_pairs = int((pairwise > 0.80).sum())
                        highest_pair = pairwise.idxmax()

                        kpi1, kpi2, kpi3 = st.columns(3)
                        kpi1.metric("Avg. Pairwise Correlation", f"{avg_corr:.2f}")
                        kpi2.metric(
                            "Highest Correlation",
                            f"{highest_corr:.2f}",
                            help=f"{highest_pair[0]} / {highest_pair[1]}",
                        )
                        kpi3.metric("Pairs Above 0.80", str(high_pairs))

                        heatmap_tickers = selected_tickers_corr
                        if len(heatmap_tickers) > 35:
                            st.caption(
                                "Large universe: the matrix can be filtered "
                                "for readability; KPIs above always cover "
                                "all selected assets."
                            )
                            heatmap_tickers = st.multiselect(
                                "Assets to display in heatmap",
                                options=selected_tickers_corr,
                                default=selected_tickers_corr[:35],
                                key="screening_corr_display_tickers",
                            )

                        if len(heatmap_tickers) >= 2:
                            display_corr = correlation_matrix.loc[
                                heatmap_tickers, heatmap_tickers
                            ]
                            fig_corr = px.imshow(
                                display_corr,
                                zmin=-1,
                                zmax=1,
                                color_continuous_scale=[
                                    [0.0, "#d97706"],
                                    [0.5, "#161b26"],
                                    [1.0, "#2563eb"],
                                ],
                                aspect="auto",
                                labels={
                                    "color": "Correlation",
                                    "x": "Ticker",
                                    "y": "Ticker",
                                },
                            )
                            fig_corr.update_traces(
                                hovertemplate=(
                                    "%{y} / %{x}<br>"
                                    "Correlation: %{z:.3f}<extra></extra>"
                                )
                            )
                            fig_corr.update_layout(
                                template="plotly_dark",
                                height=max(450, min(1100, 25 * len(heatmap_tickers) + 200)),
                                margin=dict(l=15, r=15, t=20, b=20),
                                coloraxis_colorbar=dict(title="Pearson r"),
                            )
                            st.plotly_chart(
                                fig_corr,
                                use_container_width=True,
                                key="screening_selected_corr_heatmap",
                            )
                        else:
                            st.info("Choose at least two assets for the heatmap.")

                        st.caption(
                            f"Period: {screening_state['period']}. "
                            "Daily close-to-close returns; Pearson correlation; "
                            "at least 60 overlapping return observations per pair. "
                            "Correlation is historical, may change over time, "
                            "and is not a measure of portfolio risk contribution."
                        )

        excluded_rows = screening_table[
            screening_table["Status"].eq("Excluded")
        ]

        if not excluded_rows.empty:
            with st.expander(
                f"Excluded instruments ({len(excluded_rows)})"
            ):
                st.dataframe(
                    excluded_rows[
                        [
                            "Instrument",
                            "Ticker",
                            "Reason",
                        ]
                    ],
                    use_container_width=True,
                    hide_index=True,
                )

        st.caption(
            "Scoring methodology: Momentum uses 12-1 momentum when enough "
            "history is available (with shorter-history fallbacks); Risk rewards "
            "lower volatility and less severe drawdowns; Value uses Earnings "
            "Yield and Book-to-Market; Quality uses ROE and lower leverage. "
            "Missing fundamental fields are not imputed: the composite score "
            "uses only available signal families, with at least two required."
        )


# =========================================================
# PORTFOLIO OPTIMIZATION TAB
# =========================================================

with optimization_tab:

    with st.container(key="kangemi_controls_optimization"):
        optimization_control_col1, optimization_control_col2 = (
            st.columns(
                [2.4, 1],
                vertical_alignment="bottom",
            )
        )

        with optimization_control_col1:

            optimization_period = (
                st.selectbox(
                    "Historical estimation period",
                    [f"{year}y" for year in range(1, 11)],
                    index=4,
                    key="optimization_period",
                    help=(
                        "Historical data used to estimate "
                        "expected returns and covariance "
                        "for today's optimal portfolio."
                    ),
                )
            )

        with optimization_control_col2:

            run_optimization = (
                st.button(
                    "Run Portfolio Optimization",
                    type="primary",
                    use_container_width=True,
                )
            )


    # =====================================================
    # RUN OPTIMIZATION
    # =====================================================

    if run_optimization:

        if validate_portfolio(
            tickers,
            max_weight,
        ):

            try:

                with st.spinner(
                    "Running portfolio optimization..."
                ):

                    prices = get_prices(
                        tickers,
                        period=optimization_period,
                    )

                    returns = calculate_returns(
                        prices
                    )

                    expected_returns = (
                        annualized_returns(
                            returns
                        )
                    )

                    volatility = (
                        annualized_volatility(
                            returns
                        )
                    )

                    covariance = (
                        covariance_matrix(
                            returns
                        )
                    )

                    min_weights = (
                        optimize_minimum_volatility(
                            expected_returns,
                            covariance,
                            max_weight=max_weight,
                        )
                    )

                    max_weights = (
                        optimize_maximum_sharpe(
                            expected_returns,
                            covariance,
                            risk_free_rate,
                            max_weight=max_weight,
                        )
                    )

                    risk_parity_weights = (
                        optimize_risk_parity(
                            covariance,
                            max_weight=max_weight,
                        )
                    )

                    risk_parity_contributions = (
                        risk_contributions(
                            risk_parity_weights,
                            covariance,
                        )
                    )

                    hrp_weights = (
                        optimize_hrp(
                            covariance,
                            max_weight=max_weight,
                        )
                    )

                    hrp_minimum = minimum_for(hrp_weights.index) or {}
                    if any(hrp_weights[t] < bound-1e-8 for t, bound in hrp_minimum.items()):
                        st.warning("HRP does not satisfy the selected minima. Its original weights are shown as an unconstrained reference only.")

                    hrp_order = hrp_cluster_order(
                        covariance
                    )

                    min_return = portfolio_return(
                        min_weights.values,
                        expected_returns,
                    )

                    min_volatility = (
                        portfolio_volatility(
                            min_weights.values,
                            covariance,
                        )
                    )

                    min_sharpe = (
                        (
                            min_return
                            - risk_free_rate
                        )
                        / min_volatility
                        if min_volatility > 0
                        else 0
                    )

                    max_return = portfolio_return(
                        max_weights.values,
                        expected_returns,
                    )

                    max_volatility = (
                        portfolio_volatility(
                            max_weights.values,
                            covariance,
                        )
                    )

                    max_sharpe = (
                        (
                            max_return
                            - risk_free_rate
                        )
                        / max_volatility
                        if max_volatility > 0
                        else 0
                    )

                    risk_parity_return = portfolio_return(
                        risk_parity_weights.values,
                        expected_returns,
                    )

                    risk_parity_volatility = (
                        portfolio_volatility(
                            risk_parity_weights.values,
                            covariance,
                        )
                    )

                    risk_parity_sharpe = (
                        (
                            risk_parity_return
                            - risk_free_rate
                        )
                        / risk_parity_volatility
                        if risk_parity_volatility > 0
                        else 0
                    )

                    hrp_return = portfolio_return(
                        hrp_weights.values,
                        expected_returns,
                    )

                    hrp_volatility = (
                        portfolio_volatility(
                            hrp_weights.values,
                            covariance,
                        )
                    )

                    hrp_sharpe = (
                        (hrp_return - risk_free_rate)
                        / hrp_volatility
                        if hrp_volatility > 0
                        else 0
                    )

                    frontier = efficient_frontier(
                        expected_returns,
                        covariance,
                        max_weight=max_weight,
                        points=100,
                    )

                    min_table = (
                        prepare_portfolio_table(
                            min_weights,
                            prices,
                            capital,
                            use_fractional_shares,
                        )
                    )

                    max_table = (
                        prepare_portfolio_table(
                            max_weights,
                            prices,
                            capital,
                            use_fractional_shares,
                        )
                    )

                    risk_parity_table = (
                        prepare_portfolio_table(
                            risk_parity_weights,
                            prices,
                            capital,
                            use_fractional_shares,
                        )
                    )

                    hrp_table = (
                        prepare_portfolio_table(
                            hrp_weights,
                            prices,
                            capital,
                            use_fractional_shares,
                        )
                    )

                    min_total_invested = (
                        min_table[
                            "Invested"
                        ].sum()
                    )

                    min_cash = (
                        capital
                        - min_total_invested
                    )

                    max_total_invested = (
                        max_table[
                            "Invested"
                        ].sum()
                    )

                    max_cash = (
                        capital
                        - max_total_invested
                    )

                    risk_parity_total_invested = (
                        risk_parity_table[
                            "Invested"
                        ].sum()
                    )

                    risk_parity_cash = (
                        capital
                        - risk_parity_total_invested
                    )

                    hrp_total_invested = (
                        hrp_table["Invested"].sum()
                    )

                    hrp_cash = (
                        capital - hrp_total_invested
                    )

                    st.session_state.optimization_results = {
                        "selection_configuration": capture_portfolio_configuration(tickers, market),
                        "optimized_at": pd.Timestamp.now(tz="UTC").isoformat(),
                        "max_weight": max_weight,
                        "period":
                            optimization_period,

                        "capital":
                            capital,

                        "risk_free_rate":
                            risk_free_rate,

                        "use_fractional_shares":
                            use_fractional_shares,

                        "prices":
                            prices,

                        "expected_returns":
                            expected_returns,

                        "volatility":
                            volatility,

                        "covariance":
                            covariance,

                        "min_weights":
                            min_weights,

                        "max_weights":
                            max_weights,

                        "risk_parity_weights":
                            risk_parity_weights,

                        "risk_parity_contributions":
                            risk_parity_contributions,

                        "hrp_weights":
                            hrp_weights,

                        "hrp_order":
                            hrp_order,

                        "min_return":
                            min_return,

                        "min_volatility":
                            min_volatility,

                        "min_sharpe":
                            min_sharpe,

                        "max_return":
                            max_return,

                        "max_volatility":
                            max_volatility,

                        "max_sharpe":
                            max_sharpe,

                        "risk_parity_return":
                            risk_parity_return,

                        "risk_parity_volatility":
                            risk_parity_volatility,

                        "risk_parity_sharpe":
                            risk_parity_sharpe,

                        "hrp_return":
                            hrp_return,

                        "hrp_volatility":
                            hrp_volatility,

                        "hrp_sharpe":
                            hrp_sharpe,

                        "frontier":
                            frontier,

                        "min_table":
                            min_table,

                        "max_table":
                            max_table,

                        "risk_parity_table":
                            risk_parity_table,

                        "hrp_table":
                            hrp_table,

                        "min_total_invested":
                            min_total_invested,

                        "min_cash":
                            min_cash,

                        "max_total_invested":
                            max_total_invested,

                        "max_cash":
                            max_cash,

                        "risk_parity_total_invested":
                            risk_parity_total_invested,

                        "risk_parity_cash":
                            risk_parity_cash,

                        "hrp_total_invested":
                            hrp_total_invested,

                        "hrp_cash":
                            hrp_cash,
                    }

            except Exception as e:

                st.error(
                    f"Portfolio optimization failed: {e}"
                )


    # =====================================================
    # OPTIMIZATION RESULTS
    # =====================================================

    optimization_results = (
        st.session_state.optimization_results
    )

    if optimization_results is None:

        with st.container(key="kangemi_optimization_notice"):
            st.markdown(
                "ℹ️ Select the instruments and parameters, "
                "then click **Run Portfolio Optimization**."
            )

    else:

        r = optimization_results

        st.divider()

        st.caption(
            f"Optimal allocation estimated using "
            f"{r['period']} of historical data."
        )

        min_column, max_column = (
            st.columns(2)
        )


        # =================================================
        # MINIMUM VOLATILITY
        # =================================================

        with min_column:
            with st.container(border=True, key="portfolio_quadrant_minimum_volatility"):

                st.subheader(
                    "Minimum Volatility"
                )

                metric_col1, metric_col2, metric_col3 = (
                    st.columns(3)
                )

                with metric_col1:

                    colored_metric(
                        "Expected Return",
                        f"{r['min_return']:.2%}",
                        "green",
                    )

                with metric_col2:

                    colored_metric(
                        "Volatility",
                        f"{r['min_volatility']:.2%}",
                        "red",
                    )

                with metric_col3:

                    colored_metric(
                        "Sharpe Ratio",
                        f"{r['min_sharpe']:.2f}",
                        "blue",
                    )

                render_diversification_var_kpis(r["min_weights"], r["covariance"], r["capital"])

                portfolio_allocation_title()

                display_portfolio_table(
                    r["min_table"],
                    r["use_fractional_shares"], r["covariance"],
                )
                download_portfolio_weights(r["min_weights"], "min", r, "min_")

                summary_col1, summary_col2 = (
                    st.columns(2)
                )

                with summary_col1:

                    colored_metric(
                        "Total Invested",
                        f"€{r['min_total_invested']:,.2f}",
                        "purple",
                    )

                with summary_col2:

                    colored_metric(
                        "Residual Cash",
                        f"€{r['min_cash']:,.2f}",
                        "yellow",
                    )


            # =================================================
            # MAXIMUM SHARPE
            # =================================================

        with max_column:
            with st.container(border=True, key="portfolio_quadrant_maximum_sharpe"):

                st.subheader(
                    "Maximum Sharpe"
                )

                metric_col1, metric_col2, metric_col3 = (
                    st.columns(3)
                )

                with metric_col1:

                    colored_metric(
                        "Expected Return",
                        f"{r['max_return']:.2%}",
                        "green",
                    )

                with metric_col2:

                    colored_metric(
                        "Volatility",
                        f"{r['max_volatility']:.2%}",
                        "red",
                    )

                with metric_col3:

                    colored_metric(
                        "Sharpe Ratio",
                        f"{r['max_sharpe']:.2f}",
                        "blue",
                    )

                render_diversification_var_kpis(r["max_weights"], r["covariance"], r["capital"])

                portfolio_allocation_title()

                display_portfolio_table(
                    r["max_table"],
                    r["use_fractional_shares"], r["covariance"],
                )
                download_portfolio_weights(r["max_weights"], "max", r, "max_")

                summary_col1, summary_col2 = (
                    st.columns(2)
                )

                with summary_col1:

                    colored_metric(
                        "Total Invested",
                        f"€{r['max_total_invested']:,.2f}",
                        "purple",
                    )

                with summary_col2:

                    colored_metric(
                        "Residual Cash",
                        f"€{r['max_cash']:,.2f}",
                        "yellow",
                    )


        risk_parity_column, hrp_column = st.columns(2, gap="medium")

        with risk_parity_column:
            with st.container(border=True, key="portfolio_quadrant_risk_parity"):
                # =================================================
                # RISK PARITY
                # =================================================

                st.subheader(
                    "Risk Parity"
                )

                st.caption(
                    "Equal Risk Contribution portfolio. Capital weights "
                    "are selected so that each asset contributes as evenly "
                    "as possible to total portfolio risk."
                )

                (
                    risk_metric_col1,
                    risk_metric_col2,
                    risk_metric_col3,
                ) = st.columns(3)

                with risk_metric_col1:

                    colored_metric(
                        "Expected Return",
                        f"{r['risk_parity_return']:.2%}",
                        "green",
                    )

                with risk_metric_col2:

                    colored_metric(
                        "Volatility",
                        f"{r['risk_parity_volatility']:.2%}",
                        "red",
                    )

                with risk_metric_col3:

                    colored_metric(
                        "Sharpe Ratio",
                        f"{r['risk_parity_sharpe']:.2f}",
                        "blue",
                    )

                render_diversification_var_kpis(r["risk_parity_weights"], r["covariance"], r["capital"])

                portfolio_allocation_title()

                display_portfolio_table(
                    r["risk_parity_table"],
                    r["use_fractional_shares"], r["covariance"],
                )
                download_portfolio_weights(r["risk_parity_weights"], "risk_parity", r, "risk_parity_")

                risk_summary_col1, risk_summary_col2 = (
                    st.columns(2)
                )

                with risk_summary_col1:

                    colored_metric(
                        "Total Invested",
                        f"€{r['risk_parity_total_invested']:,.2f}",
                        "purple",
                    )

                with risk_summary_col2:

                    colored_metric(
                        "Residual Cash",
                        f"€{r['risk_parity_cash']:,.2f}",
                        "yellow",
                    )

                st.markdown(
                    "#### Risk Contribution"
                )

                risk_contribution_table = pd.DataFrame(
                    {
                        "Instrument": [
                            get_company_name(ticker)
                            for ticker
                            in r["risk_parity_contributions"].index
                        ],
                        "Portfolio Weight":
                            r["risk_parity_weights"].values,
                        "Risk Contribution":
                            r["risk_parity_contributions"].values,
                    }
                )

                risk_contribution_table = (
                    risk_contribution_table
                    .sort_values(
                        "Risk Contribution",
                        ascending=False,
                    )
                    .reset_index(drop=True)
                )

                st.dataframe(
                    risk_contribution_table.style.format(
                        {
                            "Portfolio Weight": "{:.2%}",
                            "Risk Contribution": "{:.2%}",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )



        with hrp_column:
            with st.container(border=True, key="portfolio_quadrant_hierarchical_risk_parity"):
                # =================================================
                # HIERARCHICAL RISK PARITY
                # =================================================

                st.subheader(
                    "Hierarchical Risk Parity (HRP)"
                )

                st.caption(
                    "HRP groups assets according to their correlation structure "
                    "and allocates capital recursively across the resulting "
                    "clusters. It does not use expected returns to determine weights."
                )

                hrp_metric_col1, hrp_metric_col2, hrp_metric_col3 = (
                    st.columns(3)
                )

                with hrp_metric_col1:
                    colored_metric(
                        "Expected Return",
                        f"{r['hrp_return']:.2%}",
                        "green",
                    )

                with hrp_metric_col2:
                    colored_metric(
                        "Volatility",
                        f"{r['hrp_volatility']:.2%}",
                        "red",
                    )

                with hrp_metric_col3:
                    colored_metric(
                        "Sharpe Ratio",
                        f"{r['hrp_sharpe']:.2f}",
                        "blue",
                    )

                render_diversification_var_kpis(r["hrp_weights"], r["covariance"], r["capital"])

                portfolio_allocation_title()

                display_portfolio_table(
                    r["hrp_table"],
                    r["use_fractional_shares"], r["covariance"],
                )
                download_portfolio_weights(r["hrp_weights"], "hrp", r, "hrp_")

                hrp_summary_col1, hrp_summary_col2 = st.columns(2)

                with hrp_summary_col1:
                    colored_metric(
                        "Total Invested",
                        f"€{r['hrp_total_invested']:,.2f}",
                        "purple",
                    )

                with hrp_summary_col2:
                    colored_metric(
                        "Residual Cash",
                        f"€{r['hrp_cash']:,.2f}",
                        "yellow",
                    )

                st.markdown("#### Hierarchical Cluster Order")

                hrp_cluster_table = pd.DataFrame(
                    {
                        "Cluster Order": range(1, len(r["hrp_order"]) + 1),
                        "Instrument": [
                            get_company_name(ticker)
                            for ticker in r["hrp_order"]
                        ],
                        "Portfolio Weight": [
                            r["hrp_weights"].loc[ticker]
                            for ticker in r["hrp_order"]
                        ],
                    }
                )

                st.dataframe(
                    hrp_cluster_table.style.format(
                        {"Portfolio Weight": "{:.2%}"}
                    ),
                    use_container_width=True,
                    hide_index=True,
                )


        # =================================================
        # EFFICIENT FRONTIER
        # =================================================

        st.divider()

        st.header(
            "Efficient Frontier"
        )

        fig = plot_efficient_frontier(
            r["frontier"],
            r["expected_returns"],
            r["covariance"],
            r["min_weights"],
            r["max_weights"],
            r["risk_free_rate"],
        )

        # Assi visibili, coerenti con i grafici CAPM.
        fig.update_xaxes(
            title_text="Volatility",
            tickformat=".0%",
            showline=True,
            linecolor="rgba(255, 255, 255, 0.45)",
            linewidth=1,
            zeroline=False,
        )
        fig.update_yaxes(
            title_text="Expected Return",
            tickformat=".1%",
            showline=True,
            linecolor="rgba(255, 255, 255, 0.45)",
            linewidth=1,
            zeroline=False,
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )


        # =================================================
        # ASSET STATISTICS
        # =================================================

        st.header(
            "Asset Statistics"
        )

        asset_statistics = pd.DataFrame(
            {
                "Expected Return":
                    r["expected_returns"],

                "Volatility":
                    r["volatility"],
            }
        )

        asset_statistics.insert(
            0,
            "Instrument",
            [
                get_company_name(ticker)
                for ticker
                in asset_statistics.index
            ],
        )

        asset_statistics = (
            asset_statistics
            .sort_values(
                "Expected Return",
                ascending=False,
            )
        )

        st.dataframe(
            asset_statistics.style.format(
                {
                    "Expected Return":
                        "{:.2%}",

                    "Volatility":
                        "{:.2%}",
                }
            ),
            use_container_width=True,
        )


# =========================================================
# FACTOR MODELS TAB
# =========================================================
        # ============================================
        # K - KANGEMI EDU AI
        # ============================================

        render_optimization_k(r)
        
def render_fama_french_model(model, tickers, market, capital, max_weight,
                              risk_free_rate, use_fractional_shares):
    code = model.lower()
    factor_names = "MKT−RF, SMB and HML" if model == "FF3" else "MKT−RF, SMB, HML, RMW and CMA"
    st.subheader(f"Fama–French {'Three' if model == 'FF3' else 'Five'}-Factor Model")
    st.caption(
        f"Region-specific daily {factor_names} from the Kenneth French Data Library. "
        "European factors use EUR/USD and the selected EUR overnight series."
    )
    with st.container(key=f"kangemi_controls_{code}"):
        window, covariance_control, action = st.columns([2, 2, 1], vertical_alignment="bottom")
        period = window.selectbox("Estimation Window", ["1y", "2y", "5y", "10y"],
                                  index=2, key=f"{code}_period")
        covariance_choice = covariance_control.segmented_control(
            "Covariance", ["Historical", "Factor Cov"], default="Historical",
            required=True, key=f"{code}_covariance",
        )
    eur_rf_mode = select_eur_rf_methodology(market, f"{code}_eur_rf_methodology")
    use_factor_cov = covariance_choice == "Factor Cov"
    from src.factor_currency import factor_covariance_available

    common = True
    if use_factor_cov and portfolio_settings():
        try:
            common = factor_covariance_available(tickers)
        except ValueError as exc:
            st.warning(str(exc))
            common = False
        else:
            if not common:
                st.info("Factor Covariance requires a common factor set. These assets use different regional sets.")
    result_key = f"{code}_factor_results" if use_factor_cov else f"{code}_results"

    if action.button(f"Run {model}", type="primary", width="stretch", disabled=not common) and validate_portfolio(tickers, max_weight):
        try:
            with st.spinner(f"Estimating {model}..."):
                prices = get_prices(tickers, period=period, preserve_missing=True)
                loaders = (load_us_ff3, load_europe_ff3) if model == "FF3" else (load_us_ff5, load_europe_ff5)
                factors = loaders[0 if market == "USA" else 1]()
                fx = None if market == "USA" else get_prices(["EURUSD=X"], period=period)
                expected, stats = estimate_factor_returns(prices, factors, fx, market=market,
                                                         model=code, return_stats=True, eur_rf_mode=eur_rf_mode)
                if use_factor_cov:
                    from src.factor_covariance import estimate_factor_covariance
                    covariance = estimate_factor_covariance(
                        prices, factors, model=code, eurusd_prices=fx, market=market, eur_rf_mode=eur_rf_mode
                    )
                else:
                    covariance = covariance_matrix(calculate_returns(prices))
                expected = expected.reindex(covariance.index)
                weights = optimize_maximum_sharpe(expected, covariance, risk_free_rate=risk_free_rate,
                                                  max_weight=max_weight)
                annual_return = portfolio_return(weights.values, expected)
                volatility = portfolio_volatility(weights.values, covariance)
                table = prepare_portfolio_table(weights, prices, capital, use_fractional_shares)
                st.session_state[result_key] = {
                    "period": period, "stats": stats, "expected_returns_eur": expected,
                    "eur_rf_mode": eur_rf_mode if market == "Borsa Italiana" else None,
                    "prices": prices,
                    "selection_configuration": capture_portfolio_configuration(tickers, market),
                    "optimized_at": pd.Timestamp.now(tz="UTC").isoformat(), "max_weight": max_weight,
                    "risk_free_rate": risk_free_rate,
                    "covariance": covariance, "weights": weights, "table": table,
                    "return": annual_return, "volatility": volatility,
                    "sharpe": (annual_return - risk_free_rate) / volatility if volatility > 0 else 0.0,
                    "total_invested": float(table["Invested"].sum()),
                    "use_fractional_shares": use_fractional_shares,
                    "fx_drift_annualized": None, "factor_observations": len(factors),
                }
        except Exception as exc:
            st.error(f"{model} analysis failed: {exc}")

    if st.session_state.get(result_key) is None:
        st.info(f"Click **Run {model}** to estimate the portfolio with {covariance_choice} covariance.")
    for saved_factor_cov in (False, True):
        saved_key = f"{code}_factor_results" if saved_factor_cov else f"{code}_results"
        saved_result = st.session_state.get(saved_key)
        if saved_result is not None:
            render_fama_french_result(model, saved_result, capital, saved_factor_cov)


def render_fama_french_result(model, result, capital, use_factor_cov):
    title = f"{model} Factor Cov" if use_factor_cov else f"{model} Historical Cov"
    st.markdown(f"#### {title} — Maximum Sharpe Portfolio")
    st.caption(factor_estimation_caption(model, result))
    if result.get("eur_rf_mode"):
        st.caption(f"EUR risk-free methodology · {result['eur_rf_mode']}")
    for column, (label, value, color) in zip(st.columns(3), (
        ("Expected Return", f"{result['return']:.2%}", "green"),
        ("Volatility", f"{result['volatility']:.2%}", "red"),
        ("Sharpe Ratio", f"{result['sharpe']:.2f}", "blue"),
    )):
        with column:
            colored_metric(label, value, color)
    render_diversification_var_kpis(result["weights"], result["covariance"], capital)
    portfolio_allocation_title()
    display_portfolio_table(result["table"], result["use_fractional_shares"], result["covariance"])
    covariance_key = "factor_cov" if use_factor_cov else "historical_cov"
    download_portfolio_weights(result["weights"], f"{model.lower()}_{covariance_key}", result)
    for column, (label, value, color) in zip(st.columns(2), (
        ("Total Invested", result["total_invested"], "purple"),
        ("Residual Cash", capital - result["total_invested"], "yellow"),
    )):
        with column:
            colored_metric(label, f"€{value:,.2f}", color)

    st.markdown(f"#### {model} Asset Statistics")
    display = result["stats"].copy()
    display.insert(0, "Instrument", [get_company_name(ticker) for ticker in display.index])
    formats = {
        "Alpha (annualized)": "{:.2%}", "R Squared": "{:.2%}",
        **{column: "{:.3f}" for column in display if column.startswith("Beta ")},
        **{column: "{:.2%}" for column in display if "Return" in column},
    }
    st.dataframe(display.style.format(formats), width="stretch")
    st.caption("Expected returns use historical factor averages and exclude estimated alpha.")
    if model == "FF5" and not use_factor_cov:
        ff3 = st.session_state.get("ff3_results")
        if ff3 is not None:
            st.markdown("#### FF3 vs FF5 — In-sample Comparison")
            metrics = {"Expected Return": "return", "Volatility": "volatility", "Sharpe Ratio": "sharpe"}
            comparison = pd.DataFrame({
                label: {metric: portfolio[field] for metric, field in metrics.items()}
                for label, portfolio in (("FF3", ff3), ("FF5", result))
            })
            st.dataframe(comparison.style.format("{:.3f}"), width="stretch")
            if ff3["period"] != result["period"]:
                st.warning("FF3 and FF5 use different estimation periods.")


with factor_models_tab:

    for field in ("capm_period", "ff3_period", "ff5_period", "ff3_covariance", "ff5_covariance"):
        if field in st.session_state:
            st.session_state[field] = st.session_state[field]

    style_backtest_analysis_tabs()
    with st.container(key="backtest_analysis_tabs_factor_models"):
        capm_model_tab, ff3_model_tab, ff5_model_tab = st.tabs(
            ["CAPM", "Fama–French FF3", "Fama–French FF5"], key="factor_model_view", on_change="rerun"
        )

    if capm_model_tab.open:
        with capm_model_tab:
            st.subheader("Capital Asset Pricing Model (CAPM)")
            st.caption(
                "Market proxy: FTSE MIB. CAPM estimates each asset's beta, "
                "alpha and expected return relative to the market, then uses "
                "those expected returns in a Maximum Sharpe portfolio."
            )

            with st.container(key="kangemi_controls_capm"):
                capm_col1, capm_col2 = st.columns([3, 1], vertical_alignment="bottom")

                with capm_col1:
                    capm_period = st.selectbox(
                        "Historical estimation period",
                        ["1y", "2y", "5y", "10y"],
                        index=2,
                        key="capm_period",
                    )

                with capm_col2:
                    run_capm = st.button(
                        "Run CAPM",
                        type="primary",
                        use_container_width=True,
                    )

            if run_capm and validate_portfolio(tickers, max_weight):
                try:
                    with st.spinner("Running CAPM analysis..."):
                        capm_prices = get_prices(tickers, period=capm_period)
                        market_prices = get_prices([FTSE_MIB_TICKER], period=capm_period)

                        asset_returns = calculate_returns(capm_prices)
                        market_returns = calculate_returns(market_prices).iloc[:, 0]

                        common_index = asset_returns.index.intersection(market_returns.index)
                        asset_returns = asset_returns.loc[common_index]
                        market_returns = market_returns.loc[common_index]

                        capm_stats = calculate_capm(
                            asset_returns,
                            market_returns,
                            risk_free_rate=risk_free_rate,
                        )

                        capm_mu = capm_stats["CAPM Expected Return"]
                        capm_covariance = covariance_matrix(asset_returns)

                        capm_weights = optimize_maximum_sharpe(
                            capm_mu,
                            capm_covariance,
                            risk_free_rate=risk_free_rate,
                            max_weight=max_weight,
                        )

                        # Frontiera efficiente costruita usando i rendimenti
                        # attesi impliciti del CAPM e la covarianza storica.
                        capm_min_weights = optimize_minimum_volatility(
                            capm_mu,
                            capm_covariance,
                            max_weight=max_weight,
                        )

                        capm_frontier = efficient_frontier(
                            capm_mu,
                            capm_covariance,
                            max_weight=max_weight,
                            points=100,
                        )

                        capm_portfolio_return = portfolio_return(
                            capm_weights.values, capm_mu
                        )
                        capm_portfolio_volatility = portfolio_volatility(
                            capm_weights.values, capm_covariance
                        )
                        capm_portfolio_sharpe = (
                            (capm_portfolio_return - risk_free_rate)
                            / capm_portfolio_volatility
                            if capm_portfolio_volatility > 0 else 0.0
                        )

                        capm_table = prepare_portfolio_table(
                            capm_weights, capm_prices, capital, use_fractional_shares
                        )
                        capm_total_invested = capm_table["Invested"].sum()

                        st.session_state.factor_model_results = {
                            "selection_configuration": capture_portfolio_configuration(tickers, market),
                        "optimized_at": pd.Timestamp.now(tz="UTC").isoformat(),
                            "max_weight": max_weight,
                            "period": capm_period, "risk_free_rate": risk_free_rate,
                            "stats": capm_stats,
                            "expected_returns": capm_mu,
                            "covariance": capm_covariance,
                            "frontier": capm_frontier,
                            "min_weights": capm_min_weights,
                            "weights": capm_weights,
                            "prices": capm_prices,
                            "table": capm_table,
                            "return": capm_portfolio_return,
                            "volatility": capm_portfolio_volatility,
                            "sharpe": capm_portfolio_sharpe,
                            "total_invested": capm_total_invested,
                            "cash": capital - capm_total_invested,
                            "use_fractional_shares": use_fractional_shares,
                            "market_expected_return": float(market_returns.mean() * 252),
                            "asset_returns": asset_returns,
                            "market_returns": market_returns,
                        }
                except Exception as e:
                    st.error(f"CAPM analysis failed: {e}")

            capm_result = st.session_state.factor_model_results

            if capm_result is None:
                st.info(
                    "Select the instruments and parameters, then click "
                    "**Run CAPM**."
                )
            else:
                cr = capm_result
                st.divider()
                st.caption(
                    f"CAPM estimated using {cr['period']} of historical data "
                    "and FTSE MIB as the market proxy."
                )


                st.subheader("CAPM Maximum Sharpe Portfolio")
                st.caption(
                    "Maximum Sharpe allocation using CAPM expected returns "
                    "instead of historical mean returns."
                )

                m1, m2, m3 = st.columns(3)
                with m1:
                    colored_metric("Expected Return", f"{cr['return']:.2%}", "green")
                with m2:
                    colored_metric("Volatility", f"{cr['volatility']:.2%}", "red")
                with m3:
                    colored_metric("Sharpe Ratio", f"{cr['sharpe']:.2f}", "blue")

                render_diversification_var_kpis(cr["weights"], cr["covariance"], capital)
                portfolio_allocation_title()
                display_portfolio_table(cr["table"], cr["use_fractional_shares"], cr["covariance"])
                download_portfolio_weights(cr["weights"], "capm", cr)

                s1, s2 = st.columns(2)
                with s1:
                    colored_metric(
                        "Total Invested", f"€{cr['total_invested']:,.2f}", "purple"
                    )
                with s2:
                    colored_metric("Residual Cash", f"€{cr['cash']:,.2f}", "yellow")


                st.divider()
                stats_display = cr["stats"].copy()
                stats_display.insert(
                    0,
                    "Instrument",
                    [get_company_name(t) for t in stats_display.index],
                )
                st.markdown("#### CAPM Asset Statistics")
                st.dataframe(
                    stats_display.style.format({
                        "Beta": "{:.2f}",
                        "Alpha": "{:.2%}",
                        "R Squared": "{:.2%}",
                        "Market Correlation": "{:.2f}",
                        "Historical Return": "{:.2%}",
                        "CAPM Expected Return": "{:.2%}",
                    }),
                    use_container_width=True,
                )

                # =================================================
                # CAPM REGRESSION
                # =================================================

                st.markdown("#### CAPM Regression")

                st.caption(
                    "Each point represents one trading day. The horizontal axis shows "
                    "the selected benchmark excess return and the vertical axis shows the selected "
                    "asset's excess return. The fitted line is the CAPM regression: "
                    "its slope is Beta and its intercept is Alpha."
                )

                regression_ticker = st.selectbox(
                    "Select an asset",
                    options=list(cr["asset_returns"].columns),
                    format_func=get_company_name,
                    key="capm_regression_asset",
                )

                # Il CAPM è stimato sui rendimenti in eccesso.
                # Convertiamo quindi il risk-free annuale in giornaliero.
                daily_risk_free_rate = (1.0 + risk_free_rate) ** (1.0 / 252.0) - 1.0

                regression_x = (
                    cr["market_returns"] - daily_risk_free_rate
                ).rename("Market Excess Return")

                regression_y = (
                    cr["asset_returns"][regression_ticker] - daily_risk_free_rate
                ).rename("Asset Excess Return")

                regression_data = pd.concat(
                    [regression_x, regression_y],
                    axis=1,
                ).dropna()

                regression_alpha_annual = float(
                    cr["stats"].loc[regression_ticker, "Alpha"]
                )
                regression_beta = float(
                    cr["stats"].loc[regression_ticker, "Beta"]
                )
                regression_r_squared = float(
                    cr["stats"].loc[regression_ticker, "R Squared"]
                )

                # calculate_capm espone Alpha annualizzato.
                # Per disegnare la retta sui rendimenti giornalieri
                # riconvertiamo l'intercetta alla scala giornaliera.
                regression_alpha_daily = regression_alpha_annual / 252.0

                x_min = float(regression_data["Market Excess Return"].min())
                x_max = float(regression_data["Market Excess Return"].max())

                regression_line_x = [x_min, x_max]
                regression_line_y = [
                    regression_alpha_daily + regression_beta * x_min,
                    regression_alpha_daily + regression_beta * x_max,
                ]

                regression_fig = go.Figure()

                regression_fig.add_trace(
                    go.Scatter(
                        x=regression_data["Market Excess Return"],
                        y=regression_data["Asset Excess Return"],
                        mode="markers",
                        name="Daily Returns",
                        marker=dict(
                            size=6,
                            opacity=0.55,
                        ),
                        customdata=regression_data.index.strftime("%d/%m/%Y"),
                        hovertemplate=(
                            "Date: %{customdata}"
                            "<br>FTSE MIB Excess Return: %{x:.2%}"
                            "<br>Asset Excess Return: %{y:.2%}"
                            "<extra></extra>"
                        ),
                    )
                )

                regression_fig.add_trace(
                    go.Scatter(
                        x=regression_line_x,
                        y=regression_line_y,
                        mode="lines",
                        name="CAPM Regression",
                        hovertemplate=(
                            "FTSE MIB Excess Return: %{x:.2%}"
                            "<br>Fitted Asset Excess Return: %{y:.2%}"
                            "<extra>CAPM Regression</extra>"
                        ),
                    )
                )

                regression_fig.update_layout(
                    hovermode="closest",
                    legend_title="Series",
                )

                regression_fig.update_xaxes(
                    title_text="FTSE MIB Excess Return",
                    tickformat=".1%",
                    showline=True,
                    linecolor="rgba(255, 255, 255, 0.45)",
                    linewidth=1,
                    zeroline=True,
                    zerolinecolor="rgba(255, 255, 255, 0.18)",
                )

                regression_fig.update_yaxes(
                    title_text=f"{get_company_name(regression_ticker)} Excess Return",
                    tickformat=".1%",
                    showline=True,
                    linecolor="rgba(255, 255, 255, 0.45)",
                    linewidth=1,
                    zeroline=True,
                    zerolinecolor="rgba(255, 255, 255, 0.18)",
                )



                st.plotly_chart(
                    regression_fig,
                    use_container_width=True,
                    key="capm_regression_chart",
                )

                regression_col1, regression_col2, regression_col3 = st.columns(3)

                regression_col1.metric(
                    "Beta",
                    f"{regression_beta:.2f}",
                )

                regression_col2.metric(
                    "Alpha (annualized)",
                    f"{regression_alpha_annual:.2%}",
                )

                regression_col3.metric(
                    "R²",
                    f"{regression_r_squared:.2%}",
                )

                st.divider()

                st.markdown("#### Security Market Line")
                st.caption(
                    "The Security Market Line (SML) shows the relationship between "
                    "systematic risk, measured by Beta, and the expected return implied "
                    "by CAPM. Assets with higher Beta require a higher expected return "
                    "as compensation for greater exposure to market risk."
                )

                sml_stats = cr["stats"].sort_values("Beta")
                beta_min = min(0.0, float(sml_stats["Beta"].min()))
                beta_max = max(1.0, float(sml_stats["Beta"].max()))
                beta_line = pd.Series(
                    [beta_min + (beta_max - beta_min) * i / 100 for i in range(101)]
                )
                sml_return = (
                    risk_free_rate
                    + beta_line * (cr["market_expected_return"] - risk_free_rate)
                )
                sml_fig = go.Figure()
                sml_fig.add_trace(go.Scatter(
                    x=beta_line, y=sml_return, mode="lines", name="Security Market Line"
                ))
                sml_fig.add_trace(go.Scatter(
                    x=sml_stats["Beta"],
                    y=sml_stats["CAPM Expected Return"],
                    mode="markers+text",
                    text=[get_company_name(t) for t in sml_stats.index],
                    textposition="top center",
                    name="Assets",
                ))
                sml_fig.update_layout(
                    hovermode="closest",
                )
                sml_fig.update_xaxes(
                    title_text="Beta",
                    showline=True,
                    linecolor="rgba(255, 255, 255, 0.45)",
                    linewidth=1,
                    zeroline=False,
                )
                sml_fig.update_yaxes(
                    title_text="Expected Return",
                    tickformat=".1%",
                    showline=True,
                    linecolor="rgba(255, 255, 255, 0.45)",
                    linewidth=1,
                    zeroline=False,
                )
                st.plotly_chart(sml_fig, use_container_width=True)

                # =================================================
                # CAPM EFFICIENT FRONTIER + CAPITAL MARKET LINE
                # =================================================

                st.divider()
                st.markdown("#### CAPM Efficient Frontier & Capital Market Line")
                st.caption(
                    "The Efficient Frontier represents the portfolios offering the "
                    "highest expected return for each level of volatility. The Capital "
                    "Market Line (CML) starts from the risk-free asset and is tangent "
                    "to the frontier at the CAPM Maximum Sharpe portfolio, representing "
                    "combinations of the risk-free asset and the tangency portfolio."
                )

                capm_frontier_fig = plot_efficient_frontier(
                    cr["frontier"],
                    cr["expected_returns"],
                    cr["covariance"],
                    cr["min_weights"],
                    cr["weights"],
                    risk_free_rate,
                )

                # Il Maximum Sharpe della frontiera CAPM è il portafoglio
                # di tangenza della Capital Market Line.
                tangency_volatility = cr["volatility"]
                tangency_return = cr["return"]

                # Estendiamo la CML oltre il portafoglio di tangenza, come nella
                # rappresentazione teorica classica. L'estensione è puramente
                # grafica e non modifica i pesi del portafoglio.
                frontier_max_volatility = max(
                    float(cr["frontier"]["volatility"].max()),
                    float(cr["expected_returns"].index.to_series().map(
                        lambda ticker: cr["covariance"].loc[ticker, ticker] ** 0.5
                    ).max()),
                    float(tangency_volatility),
                )
                cml_max_volatility = frontier_max_volatility * 1.08

                if tangency_volatility > 0:
                    cml_slope = (
                        (tangency_return - risk_free_rate)
                        / tangency_volatility
                    )
                    cml_end_return = (
                        risk_free_rate
                        + cml_slope * cml_max_volatility
                    )

                    capm_frontier_fig.add_trace(
                        go.Scatter(
                            x=[0.0, cml_max_volatility],
                            y=[risk_free_rate, cml_end_return],
                            mode="lines",
                            name="Capital Market Line",
                            line=dict(
                                color="rgba(56, 189, 248, 0.95)",
                                width=2,
                            ),
                            hovertemplate=(
                                "Capital Market Line<br>"
                                "Volatility: %{x:.2%}<br>"
                                "Expected Return: %{y:.2%}"
                                "<extra></extra>"
                            ),
                        )
                    )

                # Risk-free asset: volatilità zero e rendimento pari al tasso
                # privo di rischio impostato nella sidebar.
                capm_frontier_fig.add_trace(
                    go.Scatter(
                        x=[0.0],
                        y=[risk_free_rate],
                        mode="markers+text",
                        text=["Risk-Free Asset"],
                        textposition="top right",
                        name="Risk-Free Asset",
                        marker=dict(
                            size=10,
                            symbol="diamond",
                            color="rgba(245, 158, 11, 1.0)",
                        ),
                        hovertemplate=(
                            "Risk-Free Asset<br>"
                            "Volatility: 0.00%<br>"
                            "Expected Return: %{y:.2%}"
                            "<extra></extra>"
                        ),
                    )
                )

                # Rinominiamo il punto Maximum Sharpe già prodotto dalla funzione
                # standard per chiarire che qui è il portafoglio CAPM di tangenza.
                for trace in capm_frontier_fig.data:
                    if trace.name == "Maximum Sharpe":
                        trace.name = "CAPM Maximum Sharpe"

                # Il titolo è già mostrato da Streamlit sopra il grafico:
                # evitiamo quindi di duplicarlo dentro Plotly.
                capm_frontier_fig.update_layout(
                    title=None,
                    hovermode="closest",
                )
                capm_frontier_fig.update_xaxes(
                    title_text="Volatility",
                    tickformat=".0%",
                    showline=True,
                    linecolor="rgba(255, 255, 255, 0.45)",
                    linewidth=1,
                    zeroline=False,
                    rangemode="tozero",
                )
                capm_frontier_fig.update_yaxes(
                    title_text="Expected Return",
                    tickformat=".1%",
                    showline=True,
                    linecolor="rgba(255, 255, 255, 0.45)",
                    linewidth=1,
                    zeroline=False,
                )

                st.plotly_chart(
                    capm_frontier_fig,
                    use_container_width=True,
                )

    for model, model_tab in (("FF3", ff3_model_tab), ("FF5", ff5_model_tab)):
        if model_tab.open:
            with model_tab:
                render_fama_french_model(model, tickers, market, capital, max_weight,
                                         risk_free_rate, use_fractional_shares)

    render_factors_k(
        st.session_state.get("factor_model_results"),
        st.session_state.get("ff3_results"),
        st.session_state.get("ff5_results"),
        capital=capital,
        risk_free_rate=risk_free_rate,
    )


# =========================================================
# ROLLING ROBUSTNESS ANALYSIS (INDEPENDENT TAB)
# =========================================================

with robustness_tab:
    st.header("Robustness Analysis")
    st.caption(
        "Rolling out-of-sample windows use the Walk-Forward engine and the selected market. "
        "The market universe is based on today's instrument list. Overlapping windows share observations."
    )
    with st.container(key="kangemi_controls_robustness"):
        rb1, rb2, rb3 = st.columns(3)
        with rb1:
            rb_start = st.number_input("First OOS year", min_value=2010, max_value=2026, value=2010, step=1, key="rb_start")
            rb_end = st.number_input("Last complete OOS year", min_value=2010, max_value=2025, value=2025, step=1, key="rb_end")
        with rb2:
            rb_est = st.selectbox("Estimation Window", [1, 2, 3, 5, 7, 10], index=3, format_func=lambda x: f"{x} years", key="rb_est")
            rb_horizon = st.selectbox("Investment Horizon", [3, 6, 12, 24, 36, 60, 120], index=2, format_func=lambda x: f"{x} months", key="rb_horizon")
        with rb3:
            rb_step = st.selectbox("Rolling Step", [1, 3, 6, 12], index=3, format_func=lambda x: f"{x} months", key="rb_step")
            rb_policy = st.selectbox("Selection Policy", ["Fixed", "Dynamic"], key="rb_policy")

        rb_top = st.number_input("Historical Top N", min_value=2, max_value=100, value=20, step=1, key="rb_top")
        rb_rebalance = st.selectbox("Rebalance Frequency", [21, 63, 126, 252], index=1,
                                    format_func=lambda x: {21: "Monthly", 63: "Quarterly", 126: "Semiannual", 252: "Annual"}[x], key="rb_rebalance")
        rb_models_selected = st.multiselect(
            "Portfolio models", list(ROBUSTNESS_STRATEGIES),
            default=list(ROBUSTNESS_STRATEGIES),
            key="rb_models",
        )
        rb_cost_preset = st.selectbox("Cost scenario", ["None", *PRESETS],
                                     index=["None", *PRESETS].index("Base"), key="rb_cost_preset")
        from src.benchmark_ui import benchmark_details, select_benchmarks
        from src.benchmarks import benchmark_label

        rb_eur_rf_mode = select_eur_rf_methodology(market, "rb_eur_rf_methodology", default=EONIA_ESTR)
        rb_benchmarks = select_benchmarks(market, "rb_benchmarks")
        rb_assumption = PRESETS.get(rb_cost_preset)
        st.caption(
            "Historical screening uses Momentum and Risk. FF3 and FF5 use the same "
            "two-calendar-month publication buffer as the main backtests."
        )
        _, rb_action, _ = st.columns([1, 2, 1])
        run_robustness = rb_action.button("Run Rolling Robustness", type="primary", key="rb_run", width="stretch")

    from src.benchmark_ui import render_coverage, render_run_provenance
    from src.run_provenance import configuration_snapshot, new_attempt

    rb_snapshot = configuration_snapshot(dict(
        market=market, benchmark_ticker=FTSE_MIB_TICKER, start_year=rb_start, end_year=rb_end,
        estimation_years=rb_est, horizon_months=rb_horizon, step_months=rb_step, top_n=rb_top,
        selection_policy=rb_policy, rebalance_days=rb_rebalance, capital=capital,
        risk_free_rate=risk_free_rate, max_weight=max_weight, models=rb_models_selected, eur_rf_mode=rb_eur_rf_mode,
        transaction_costs=rb_cost_preset, benchmarks=rb_benchmarks,
        tickers=market_instruments["ticker"].dropna().astype(str).tolist(),
    ))
    if run_robustness:
        rb_attempt = new_attempt("Robustness Analysis", rb_snapshot)
        rb_attempt.update(provider_start=f"{rb_start}-01-01", provider_end=f"{rb_end}-12-31")
        st.session_state["rb_benchmark_attempt"] = rb_attempt
        if rb_start > rb_end:
            rb_error = "First OOS year must not exceed the last OOS year."
        elif not rb_benchmarks:
            rb_error = "Select at least one benchmark."
        elif not rb_models_selected:
            rb_error = "Select at least one portfolio model."
        else:
            rb_error = None
        if rb_error:
            rb_attempt.update(error=rb_error, status="FAILED")
        else:
            try:
                rb_tickers = market_instruments["ticker"].dropna().astype(str).tolist()
                rb_progress = st.progress(0.0, text="Running historical windows...")
                with st.spinner("Downloading historical prices and evaluating rolling windows..."):
                    rb_results, rb_skipped, rb_info = run_rolling_robustness(
                        tickers=rb_tickers,
                        benchmark_ticker=FTSE_MIB_TICKER,
                        start_year=int(rb_start), end_year=int(rb_end),
                        estimation_years=int(rb_est), horizon_months=int(rb_horizon),
                        step_months=int(rb_step), top_n=int(rb_top),
                        selection_policy=rb_policy.lower(),
                        rebalance_days=int(rb_rebalance),
                        capital=capital, risk_free_rate=risk_free_rate,
                        max_weight=max_weight, market=market, models=rb_models_selected,
                        progress=lambda value: rb_progress.progress(value),
                        transaction_costs=rb_assumption, benchmarks=rb_benchmarks, eur_rf_mode=rb_eur_rf_mode,
                    )
                rb_progress.empty()
                if rb_results.empty:
                    rb_attempt.update(error="No windows completed. See Diagnostics.", status="FAILED")
                rb_info["run_provenance"] = {**rb_attempt, **{
                    name: rb_info.get(name) for name in ("oos_start", "oos_end", "provider_start", "provider_end")
                }}
                st.session_state["robustness_run"] = (rb_results, rb_skipped, rb_info)
            except Exception as exc:
                rb_attempt.update(error=str(exc), status="FAILED")

    saved_robustness = st.session_state.get("robustness_run")
    render_run_provenance(saved_robustness[2].get("run_provenance") if saved_robustness else None,
                          rb_snapshot, st.session_state.get("rb_benchmark_attempt"))
    if saved_robustness:
        rb_results, rb_skipped, rb_info = saved_robustness
        if not rb_info.get("run_provenance"):
            st.warning("Previous Robustness result has no run metadata. Run again for traceable diagnostics.")
        render_coverage(rb_info.get("coverage_reports", []), rb_info.get("benchmark_diagnostics", []),
                        rb_info.get("benchmark_endpoints", []), "robustness", rb_info.get("run_provenance"))
        st.caption(
            f"Downloaded history: {rb_info['first_price']} to {rb_info['last_price']} · "
            f"Universe: {rb_info['asset_columns']} tickers with some data · "
            f"Candidate windows: {rb_info['candidate_windows']} · "
            f"Benchmark: {rb_info.get('benchmark', 'FTSE MIB')}"
        )
        if rb_info.get("eur_rf_mode"):
            sources = " · ".join(rb_info.get("eur_rf_sources", []))
            st.caption(" · ".join(filter(None, ("EUR risk-free methodology", rb_info["eur_rf_mode"], sources))))
        st.caption("This run uses the local instrument catalog and available Yahoo history. "
                   "Historical membership and delisting return coverage are unverified.")
        rf_windows = rb_info.get("window_status")
        if rf_windows:
            with st.expander("Requested OOS windows and data availability"):
                st.dataframe(pd.DataFrame(rf_windows), hide_index=True, width="stretch")
        if not rb_results.empty:
            rb_results = rb_results.replace({"Model": {"FTSE MIB": "Benchmark"}}).rename(columns={
                "Transaction Costs EUR": "Transaction Costs", "Traded Notional EUR": "Traded Notional",
            })
        rb_portfolios = rb_info.get("models", ["CAPM", "FF3", "FF5", "Equal Weight"])
        rb_benchmark_names = rb_info.get("selected_benchmarks", ["Benchmark"])
        rb_market = rb_info.get("market", market)
        coverage_rows = []
        for name in rb_benchmark_names:
            coverage = rb_info.get("benchmark_coverage", {}).get(name, (None, None))
            count = (rb_results.loc[rb_results["Model"].eq(name), "OOS Start"].nunique()
                     if not rb_results.empty else 0)
            coverage_rows.append({
                "Benchmark": benchmark_label(name, rb_market), "Instrument": benchmark_details(name),
                "Return Currency": rb_info.get("currency", "EUR"),
                "Available From": coverage[0], "Available Through": coverage[1], "Available Windows": count,
            })
        st.dataframe(pd.DataFrame(coverage_rows), hide_index=True, width="stretch")
        if not rb_results.empty:
            basis = st.segmented_control("Return basis for comparisons and charts", ["Net", "Gross"], default="Net",
                                         required=True, key="rb_return_basis")
        style_backtest_analysis_tabs()
        with st.container(key="backtest_analysis_tabs_robustness"):
            overview_tab, charts_tab, cost_tab, windows_tab, diagnostics_tab = st.tabs(
                ["OOS Comparison", "OOS Charts", "Transaction Costs", "Completed Windows", "Diagnostics"],
                key="rb_results_view", on_change="rerun",
            )
        from src.robustness_charts import color_model_table, render_oos_charts, robustness_colors

        rb_colors = robustness_colors([*rb_portfolios, *rb_benchmark_names])
        if charts_tab.open:
            with charts_tab:
                if rb_results.empty:
                    st.info("No completed windows are available. See Diagnostics.")
                else:
                    rb_names = {model: model for model in rb_portfolios}
                    rb_names.update({name: benchmark_label(name, rb_market) for name in rb_benchmark_names})
                    chart_benchmark = st.selectbox("Chart benchmark", rb_benchmark_names,
                                                   format_func=rb_names.__getitem__, key="rb_chart_benchmark")
                    render_oos_charts(rb_results, rb_info, rb_portfolios, chart_benchmark, basis, rb_names, rb_colors)

        if overview_tab.open:
            with overview_tab:
                if not rb_results.empty:
                    from src.robustness_comparison import absolute_rows, matched_sample, performance_summary, relative_summary

                    formats = {field: "{:.2%}" for field in (
                        "Mean Return", "Median Return", "Positive Rate", "Mean Drawdown", "Worst Drawdown",
                    )}
                    formats.update({"Mean Sharpe": "{:.2f}", "Median Sharpe": "{:.2f}"})
                    st.subheader("Absolute OOS Performance")
                    completed = absolute_rows(rb_results, rb_portfolios, basis)
                    st.caption("Each model uses all its completed OOS windows and its original portfolio NAV.")
                    st.dataframe(color_model_table(performance_summary(completed).reset_index(), rb_colors)
                                 .format(formats, na_rep="—"), width="stretch", hide_index=True)

                    st.subheader("Benchmark-Matched Comparison")
                    mode = st.radio("Comparison sample", ["Pairwise", "Common Sample"], horizontal=True,
                                    key="rb_sample_mode")
                    reference = st.selectbox(
                        "Comparison benchmark" if mode == "Pairwise" else "Benchmark for charts",
                        rb_benchmark_names, format_func=lambda name: benchmark_label(name, rb_market),
                        key="rb_comparison_benchmark",
                    )
                    references = [reference] if mode == "Pairwise" else rb_benchmark_names
                    observed_only = st.checkbox("Observed benchmark prices only", key="rb_observed_benchmark")

                    rb_models = [*rb_portfolios, *references]
                    rb_common, relative, excluded, sessions = (pd.DataFrame() for _ in range(4))
                    if "portfolio_nav" in rb_info:
                        rb_common, relative, excluded, sessions = matched_sample(
                            rb_results, rb_info, rb_portfolios, references, basis, observed_only=observed_only,
                        )
                    else:
                        st.info("Run Robustness again to capture the dated NAV needed for this comparison.")
                    all_models_count = (completed.groupby("OOS Start")["Model"].nunique() == len(rb_portfolios)).sum()
                    common_count = 0 if sessions.empty else sessions["OOS Start"].nunique()
                    for column, (label, value, color) in zip(st.columns(4), (
                        ("Candidate Windows", rb_info["candidate_windows"], "blue"),
                        ("Model-Complete Windows", all_models_count, "purple"),
                        ("Common Windows", common_count, "green"),
                        ("Matched Session Marks", len(sessions), "blue"),
                    )):
                        with column:
                            colored_metric(label, str(value), color)
                    names = {name: benchmark_label(name, rb_market) for name in references}
                    st.caption(
                        "Benchmarks: " + ", ".join(names.values()) + ". All legs use the same NAV marks within each "
                        "window. Matched Sharpe uses the existing 252-period convention, including returns that "
                        "span a skipped session. Tracking error and information ratio use consecutive portfolio sessions."
                    )
                    if not excluded.empty:
                        with st.expander(f"Excluded windows ({len(excluded)})"):
                            st.dataframe(excluded, hide_index=True, width="stretch")
                    if not rb_common.empty:
                        st.dataframe(color_model_table(performance_summary(rb_common).rename(index=names).reset_index(),
                                                          {names.get(m, m): rb_colors[m] for m in rb_models})
                                     .format(formats, na_rep="—"),
                                     width="stretch", hide_index=True)
                        imputed = sessions["Interpolated Benchmarks"].ne("")
                        if imputed.any():
                            st.caption(f"{int(imputed.sum())} matched session marks include interpolated ETF quotes.")
                        with st.expander("Matched sessions by window"):
                            session_summary = sessions.groupby("OOS Start").agg(
                                First=("Session", "min"), Last=("Session", "max"), Sessions=("Session", "count"),
                            )
                            st.dataframe(session_summary, width="stretch")
                            st.download_button("Download exact matched sessions (CSV)", sessions.to_csv(index=False),
                                               "robustness_matched_sessions.csv", mime="text/csv")
                        relative["Benchmark"] = relative["Benchmark"].replace(names)
                        st.dataframe(color_model_table(relative_summary(relative).reset_index(), rb_colors).format({
                            "Benchmark Win Rate": "{:.2%}", "Mean Excess Return": "{:+.2%}",
                            "Mean Matched minus Original": "{:+.2%}",
                        }), width="stretch")
                        with st.expander("Per-window original and matched returns"):
                            st.dataframe(color_model_table(relative, rb_colors).format({
                                **dict.fromkeys(["Original Return", "Matched Return", "Matched minus Original",
                                                 "Benchmark Return", "Excess Return", "Tracking Error"], "{:.2%}"),
                                "Information Ratio": "{:.2f}",
                            }, na_rep="—"), hide_index=True, width="stretch")
                            st.download_button("Download per-window comparisons (CSV)", relative.to_csv(index=False),
                                               "robustness_matched_returns.csv", mime="text/csv")
                        focal_returns = rb_common.loc[rb_common["Model"].eq(reference)].set_index("OOS Start")["Total Return"]
                        rb_common["Excess OOS Return"] = rb_common["Total Return"] - rb_common["OOS Start"].map(focal_returns)
                        # Risk diagnostics are descriptive and use the same completed OOS
                        # windows for the selected portfolios. No financial engine changes.
                        st.subheader("Risk-adjusted performance — common windows")
                        st.caption(
                            "Sharpe and drawdown statistics summarize individual OOS windows, "
                            "not one continuously invested multi-year portfolio. "
                            "Higher Sharpe and less negative drawdown are preferable."
                        )
                        rb_risk_summary = rb_common.groupby("Model").agg(
                            Windows=("Sharpe Ratio", "count"),
                            Mean_Return=("Total Return", "mean"),
                            Mean_Sharpe=("Sharpe Ratio", "mean"),
                            Median_Sharpe=("Sharpe Ratio", "median"),
                            Mean_Drawdown=("Max Drawdown", "mean"),
                            Median_Drawdown=("Max Drawdown", "median"),
                            Worst_Drawdown=("Max Drawdown", "min"),
                        ).reindex(rb_models)
                        st.dataframe(
                            color_model_table(rb_risk_summary.rename_axis("Model").reset_index(), rb_colors).format({
                                "Mean_Return": "{:+.2%}",
                                "Mean_Sharpe": "{:.2f}",
                                "Median_Sharpe": "{:.2f}",
                                "Mean_Drawdown": "{:.2%}",
                                "Median_Drawdown": "{:.2%}",
                                "Worst_Drawdown": "{:.2%}",
                            }),
                            use_container_width=True,
                        )
                        rb_risk_col1, rb_risk_col2 = st.columns(2)
                        with rb_risk_col1:
                            st.markdown("**OOS Sharpe Ratio**")
                            st.line_chart(
                                rb_common.pivot_table(
                                    index="OOS Start", columns="Model", values="Sharpe Ratio"
                                ).reindex(columns=rb_models),
                                y_label="Sharpe Ratio", color=[rb_colors[m] for m in rb_models],
                            )
                        with rb_risk_col2:
                            st.markdown("**OOS Maximum Drawdown**")
                            st.line_chart(
                                rb_common.pivot_table(
                                    index="OOS Start", columns="Model", values="Max Drawdown"
                                ).reindex(columns=rb_models) * 100,
                                y_label="Maximum Drawdown (%)", color=[rb_colors[m] for m in rb_models],
                            )

                        st.subheader("Paired comparison vs Equal Weight")
                        st.caption(
                            "Each cell counts windows in which the model beats Equal Weight "
                            "on the SAME OOS dates. Ties do not count as wins."
                        )
                        rb_return_wide = rb_common.pivot(index="OOS Start", columns="Model", values="Total Return")
                        rb_sharpe_wide = rb_common.pivot(index="OOS Start", columns="Model", values="Sharpe Ratio")
                        rb_drawdown_wide = rb_common.pivot(index="OOS Start", columns="Model", values="Max Drawdown")
                        rb_pairs = []
                        for rb_model in (m for m in rb_models if m != "Equal Weight" and "Equal Weight" in rb_models):
                            rb_valid = (
                                rb_return_wide[[rb_model, "Equal Weight"]].notna().all(axis=1)
                                & rb_sharpe_wide[[rb_model, "Equal Weight"]].notna().all(axis=1)
                                & rb_drawdown_wide[[rb_model, "Equal Weight"]].notna().all(axis=1)
                            )
                            rb_n = int(rb_valid.sum())
                            if not rb_n:
                                continue
                            rb_pairs.append({
                                "Model": rb_model,
                                "Compared windows": rb_n,
                                "Higher return": int((rb_return_wide.loc[rb_valid, rb_model] > rb_return_wide.loc[rb_valid, "Equal Weight"]).sum()),
                                "Higher Sharpe": int((rb_sharpe_wide.loc[rb_valid, rb_model] > rb_sharpe_wide.loc[rb_valid, "Equal Weight"]).sum()),
                                "Smaller drawdown": int((rb_drawdown_wide.loc[rb_valid, rb_model] > rb_drawdown_wide.loc[rb_valid, "Equal Weight"]).sum()),
                                "Mean return difference (pp)": float((rb_return_wide.loc[rb_valid, rb_model] - rb_return_wide.loc[rb_valid, "Equal Weight"]).mean() * 100),
                                "Mean Sharpe difference": float((rb_sharpe_wide.loc[rb_valid, rb_model] - rb_sharpe_wide.loc[rb_valid, "Equal Weight"]).mean()),
                                "Mean drawdown difference (pp)": float((rb_drawdown_wide.loc[rb_valid, rb_model] - rb_drawdown_wide.loc[rb_valid, "Equal Weight"]).mean() * 100),
                            })
                        if rb_pairs:
                            rb_pair_df = pd.DataFrame(rb_pairs).set_index("Model")
                            for rb_col in ["Higher return", "Higher Sharpe", "Smaller drawdown"]:
                                rb_pair_df[rb_col] = rb_pair_df.apply(
                                    lambda r: f"{int(r[rb_col])}/{int(r['Compared windows'])}", axis=1
                                )
                            st.dataframe(color_model_table(rb_pair_df.reset_index(), rb_colors).format({
                                "Mean return difference (pp)": "{:+.2f}",
                                "Mean Sharpe difference": "{:+.2f}",
                                "Mean drawdown difference (pp)": "{:+.2f}",
                            }), use_container_width=True)
                            st.caption(
                                "A positive drawdown difference means a shallower loss than Equal Weight; "
                                "a negative difference means a deeper loss."
                            )

                        st.subheader("Stress windows — weakest benchmark returns")
                        st.caption(
                            "The three lowest-return benchmark windows among the common dates. "
                            "These are selected mechanically, not predefined crisis labels. "
                            "With overlapping windows, observations are not independent."
                        )
                        rb_stress_dates = rb_return_wide[reference].nsmallest(3).index
                        rb_stress = rb_common[rb_common["OOS Start"].isin(rb_stress_dates)].copy()
                        rb_stress["OOS Start"] = rb_stress["OOS Start"].astype(str)
                        rb_stress = rb_stress[["OOS Start", "Model", "Total Return", "Sharpe Ratio", "Max Drawdown"]]
                        rb_stress["Model"] = pd.Categorical(rb_stress["Model"], categories=rb_models, ordered=True)
                        rb_stress = rb_stress.sort_values(["OOS Start", "Model"])
                        st.dataframe(color_model_table(rb_stress, rb_colors).format({
                            "Total Return": "{:+.2%}",
                            "Sharpe Ratio": "{:.2f}",
                            "Max Drawdown": "{:.2%}",
                        }), use_container_width=True, hide_index=True)
                        st.download_button(
                            "Download risk comparison (CSV)",
                            rb_risk_summary.reset_index().to_csv(index=False).encode("utf-8"),
                            file_name="rolling_robustness_risk_comparison.csv", mime="text/csv",
                            key="rb_risk_export",
                        )

                        st.subheader("OOS return by start date — common windows")
                        chart_data = rb_common.pivot_table(
                            index="OOS Start", columns="Model", values="Total Return"
                        ).reindex(columns=rb_models)
                        st.line_chart(chart_data * 100, y_label="Total Return (%)", color=[rb_colors[m] for m in rb_models])
                        st.subheader("Excess return vs benchmark — common windows")
                        excess_chart = rb_common[rb_common["Model"].isin(rb_portfolios)].pivot_table(
                            index="OOS Start", columns="Model", values="Excess OOS Return"
                        ).reindex(columns=rb_portfolios)
                        st.bar_chart(excess_chart * 100, y_label="Excess Return (percentage points)",
                                     color=[rb_colors[m] for m in rb_portfolios])
                    else:
                        st.warning("No windows contain all selected portfolios and the benchmark. Review skipped-window diagnostics.")
                else:
                    st.info("No completed windows are available. See Diagnostics.")
        if cost_tab.open:
            with cost_tab:
                if not rb_results.empty and rb_results["Model"].isin(rb_portfolios).any():
                    st.caption(
                        "Cost-adjusted results are computed from actual changes in target holdings at each "
                        "rebalance. The benchmark has no simulated trading costs. "
                        "All figures are historical scenario estimates, not executable trade confirmations."
                    )
                    rb_cost_rows = rb_results[rb_results["Model"].isin(rb_portfolios)].copy()
                    rb_cost_rows["Return drag (pp)"] = (
                        rb_cost_rows["Total Return"] - rb_cost_rows["Net Total Return"]
                    ) * 100
                    rb_cost_summary = rb_cost_rows.groupby("Model").agg(
                        Windows=("Total Return", "count"),
                        Gross_Return=("Total Return", "mean"),
                        Net_Return=("Net Total Return", "mean"),
                        Mean_Cost=("Transaction Costs", "mean"),
                        Mean_Orders=("Orders", "mean"),
                        Return_Drag_pp=("Return drag (pp)", "mean"),
                        Net_Sharpe=("Net Sharpe Ratio", "mean"),
                        Net_Drawdown=("Net Max Drawdown", "mean"),
                    ).reindex([model for model in rb_portfolios if model in rb_cost_rows["Model"].values])
                    currency = "$" if rb_info.get("market") == "USA" else "€"
                    render_terminal_table(rb_cost_summary.rename(columns={"Mean_Cost": "Mean Cost"}), {
                        "Gross_Return": "{:+.2%}", "Net_Return": "{:+.2%}",
                        "Mean Cost": currency + "{:,.2f}", "Mean_Orders": "{:.1f}",
                        "Return_Drag_pp": "{:.2f}", "Net_Sharpe": "{:.2f}",
                        "Net_Drawdown": "{:.2%}",
                    }, index_label="Model", signed=("Gross_Return", "Net_Return", "Net_Drawdown"))
                    rb_cost_chart = rb_cost_summary[["Gross_Return", "Net_Return"]] * 100
                    st.bar_chart(rb_cost_chart, y_label="Mean OOS window return (%)")
                    st.download_button(
                        "Download transaction cost comparison (CSV)",
                        rb_cost_rows.to_csv(index=False).encode("utf-8"),
                        file_name="rolling_robustness_transaction_costs.csv", mime="text/csv",
                        key="rb_cost_download",
                    )
                else:
                    st.info("No cost results are available.")
        if windows_tab.open:
            with windows_tab:
                if not rb_results.empty:
                    st.subheader("All completed windows (unfiltered)")
                    st.dataframe(color_model_table(rb_results, rb_colors), width="stretch", hide_index=True)
                    st.download_button("Download robustness results (CSV)", rb_results.to_csv(index=False).encode("utf-8"),
                                       file_name="rolling_robustness_results.csv", mime="text/csv", key="rb_export")
                else:
                    st.info("No completed windows are available.")
        if diagnostics_tab.open:
            with diagnostics_tab:
                if not rb_skipped.empty:
                    with st.expander(f"Skipped windows / model failures ({len(rb_skipped)})"):
                        st.dataframe(rb_skipped, use_container_width=True, hide_index=True)
                        st.download_button("Download diagnostics (CSV)", rb_skipped.to_csv(index=False).encode("utf-8"),
                                           file_name="rolling_robustness_diagnostics.csv", mime="text/csv", key="rb_errors")


from src.dynamic_risk_backtest import pretest_portfolio_returns as _drbt_pretest_returns


# =========================================================
# BACKTESTING TAB
# =========================================================

with backtest_tab:

    st.header(
        "Backtesting"
    )
    st.caption(
        "FF3 and FF5 estimation uses factor returns dated at least two calendar months before each signal. "
        "Historical publication dates and file versions are unverified."
    )

    st.caption(
        "Test how the portfolio methodology would have "
        "behaved historically. You can run either "
        "methodology separately or run both together."
    )

    if selection_mode == "Quant Selection":
        st.info(
            "Point-in-time Quant Selection is enabled for backtesting. "
            "Historical screening uses only price information available at each "
            "decision date (Momentum + Risk). Current Value and Quality fundamentals "
            "are intentionally excluded to avoid look-ahead bias."
        )


    # =====================================================
    # BACKTEST CONFIGURATION COLUMNS
    # =====================================================

    standard_col, fixed_col = (
        st.columns(2)
    )


    # =====================================================
    # STANDARD WALK-FORWARD SETTINGS
    # =====================================================

    with standard_col:
        with st.container(border=True, key="backtest_standard_panel"):

            st.subheader(
                "Standard Walk-Forward"
            )

            st.caption(
                "Uses one historical dataset. The first "
                "part is used for estimation and the "
                "remaining observations form the backtest. "
                "The estimation window then rolls forward "
                "at every rebalance."
            )

            run_standard = (
                st.checkbox(
                    "Run Standard Walk-Forward",
                    value=True,
                    key="run_standard",
                )
            )

            standard_period = (
                st.selectbox(
                    "Historical dataset",
                    [f"{year}y" for year in range(1, 11)],
                    index=4,
                    key="standard_period",
                )
            )

            standard_dataset_years = int(standard_period[:-1])
            standard_lookback_options = {
                f"{year} year" + ("s" if year != 1 else ""): 252 * year
                for year in range(1, standard_dataset_years)
            }
            if not standard_lookback_options:
                standard_lookback_options = {"6 months": 126}

            standard_lookback_label = (
                st.selectbox(
                    "Estimation window",
                    list(
                        standard_lookback_options.keys()
                    ),
                    index=min(1, len(standard_lookback_options) - 1),
                    key="standard_lookback",
                )
            )

            standard_lookback_days = (
                standard_lookback_options[
                    standard_lookback_label
                ]
            )

            standard_rebalance_options = {
                "Monthly": 21,
                "Quarterly": 63,
                "Semiannual": 126,
                "Annual": 252,
            }

            standard_rebalance_label = (
                st.selectbox(
                    "Rebalancing frequency",
                    list(
                        standard_rebalance_options.keys()
                    ),
                    index=1,
                    key="standard_rebalance",
                )
            )

            standard_rebalance_days = (
                standard_rebalance_options[
                    standard_rebalance_label
                ]
            )

            if selection_mode == "Quant Selection":
                standard_selection_policy_labels = st.multiselect(
                    "Asset selection policy",
                    [
                        "Fixed at Backtest Start",
                        "Re-screen at Every Rebalance",
                    ],
                    default=["Fixed at Backtest Start"],
                    key="standard_selection_policies",
                    help=(
                        "You can run either policy or both. Fixed selects assets "
                        "once at the beginning of the out-of-sample period and "
                        "subsequent rebalances update weights only. Dynamic "
                        "rebuilds the Momentum + Risk ranking at every rebalance, "
                        "so both constituents and weights may change."
                    ),
                )
            else:
                standard_selection_policy_labels = ["Manual universe"]

            # Optional short-horizon evaluation: keep the rolling estimation
            # window unchanged, but test only the most recent N trading days.
            standard_oos_options = {
                "Remaining historical period": None,
                "1 month": 21,
                "2 months": 42,
                "3 months": 63,
                "6 months": 126,
            }
            standard_oos_label = st.selectbox(
                "Out-of-sample test period",
                list(standard_oos_options),
                index=0,
                key="standard_oos_period",
            )
            standard_oos_days = standard_oos_options[standard_oos_label]
            available_oos_days = standard_dataset_years * 252 - standard_lookback_days
            if standard_oos_days is not None and standard_oos_days > available_oos_days:
                st.warning("The selected dataset and estimation window do not "
                           "leave enough history for this test period.")
            st.info(
                f"Historical dataset: {standard_dataset_years} years\n\n"
                f"Estimation window: {standard_lookback_label}\n\n"
                f"Out-of-sample: {standard_oos_label if standard_oos_days is not None else f'approximately {available_oos_days / 252:g} years'} "
                "(rolling estimation at every rebalance)."
            )


    # =====================================================
    # FIXED-HORIZON SETTINGS
    # =====================================================

    with fixed_col:
        with st.container(border=True, key="backtest_fixed_panel"):

            st.subheader(
                "Fixed Horizon"
            )

            st.caption(
                "Separates estimation from testing. "
                "For example, 5 years estimation + "
                "1 year backtest asks how the strategy "
                "would have performed if it had started "
                "one year ago using the previous five "
                "years of information."
            )

            run_fixed = (
                st.checkbox(
                    "Run Fixed Horizon",
                    value=True,
                    key="run_fixed",
                )
            )

            fixed_lookback_options = {
                f"{year} year" + ("s" if year != 1 else ""): 252 * year
                for year in range(1, 11)
            }

            fixed_lookback_label = (
                st.selectbox(
                    "Estimation window",
                    list(
                        fixed_lookback_options.keys()
                    ),
                    index=3,
                    key="fixed_lookback",
                )
            )

            fixed_lookback_days = (
                fixed_lookback_options[
                    fixed_lookback_label
                ]
            )

            fixed_backtest_options = {
                "1 month": 21,
                "2 months": 42,
                "3 months": 63,
                "6 months": 126,
                **{
                    f"{year} year" + ("s" if year != 1 else ""): 252 * year
                    for year in range(1, 11)
                },
            }

            fixed_backtest_label = (
                st.selectbox(
                    "Backtest period",
                    list(
                        fixed_backtest_options.keys()
                    ),
                    index=4,  # Keep the previous default: 1 year.
                    key="fixed_backtest",
                )
            )

            fixed_backtest_days = (
                fixed_backtest_options[
                    fixed_backtest_label
                ]
            )



            required_years = (
                fixed_lookback_days
                + fixed_backtest_days
            ) / 252

            st.info(
                "Example\n\n"
                f"Estimation: {fixed_lookback_label}\n\n"
                f"Backtest: {fixed_backtest_label}\n\n"
                f"→ approximately "
                f"{required_years:.2f} years "
                f"of historical data required."
            )


    st.subheader("Transaction Costs")
    with st.container(key="kangemi_controls_backtest"):
        bt_cost_choice = st.selectbox(
            "Execution cost scenario",
            ["None (legacy / gross)", "Optimistic", "Base", "Conservative"],
            index=2, key="bt_transaction_cost_choice",
            help="Costs charged on every actual purchase, sale and rebalance. "
                 "Commission per order plus half-spread and slippage on traded notional.",
        )
        ml_registered = ml_backtest_configs(market, st.session_state.get("ml_backtest_registry", {}))
        prior = st.session_state.get("bt_ml_configurations")
        if prior is not None:
            st.session_state["bt_ml_configurations"] = [name for name in prior if name in ml_registered]
        ml_requested = st.multiselect("ML configurations for backtesting", list(ml_registered),
                                      key="bt_ml_configurations",
                                      help="Each selected model is refit on the backtest estimation window at every decision.")
        ml_configs = {name: ml_registered[name] for name in ml_requested}
        construction_configs = {
            f"Monte Carlo — {strategy}": config
            for (saved_market, strategy), config in st.session_state.get("mc_construction_registry", {}).items()
            if saved_market == market
        }
        if construction_configs:
            selected_construction = st.multiselect(
                "Monte Carlo scenario strategies", list(construction_configs),
                key=f"bt_mc_construction_{market}",
            )
            ml_configs.update({name: construction_configs[name] for name in selected_construction})
        bt_cost_assumptions = TRANSACTION_COST_PRESETS.get(bt_cost_choice)
        if bt_cost_assumptions is not None:
            st.caption(
                f"Commission: {bt_cost_assumptions.commission_rate*100:.2f}% "
                f"(minimum €{bt_cost_assumptions.min_commission:.2f}/order); "
                f"half-spread: {bt_cost_assumptions.half_spread_bps:g} bps; "
                f"slippage: {bt_cost_assumptions.slippage_bps:g} bps. "
                "Italian transaction tax and capital gains taxes excluded."
            )
    from src.benchmark_ui import prepare_result_benchmarks, select_benchmarks

    bt_eur_rf_mode = select_eur_rf_methodology(market, "bt_eur_rf_methodology")
    bt_benchmarks = select_benchmarks(market, "bt_benchmarks", default="iShares MSCI ACWI ETF")
    from src.backtest_overlay import build_overlay_variants
    from src.backtest_overlay_ui import overlay_controls

    selected_strategies, overlay_selected, overlay_models, overlay_settings = overlay_controls(ml_configs)
    _, action_column, _ = st.columns([1, 2, 1])
    run_backtests = action_column.button("Run Backtests", type="primary", width="stretch")

    # =====================================================
    # RUN SELECTED BACKTESTS
    # =====================================================

    from src.benchmark_ui import render_run_provenance
    from src.run_provenance import configuration_snapshot, new_attempt

    bt_snapshot = configuration_snapshot(dict(
        market=market, tickers=tickers, capital=capital, risk_free_rate=risk_free_rate,
        max_weight=max_weight, selection_mode=selection_mode, effective_universe=portfolio_settings(),
        quant_factors=quant_factors if selection_mode == "Quant Selection" else None,
        run_standard=run_standard, run_fixed=run_fixed, standard_period=standard_period,
        standard_lookback=standard_lookback_days, standard_oos=standard_oos_days,
        standard_rebalance=standard_rebalance_days, policies=standard_selection_policy_labels,
        fixed_lookback=fixed_lookback_days, fixed_horizon=fixed_backtest_days,
        costs=bt_cost_choice, benchmarks=bt_benchmarks, ml=ml_configs, eur_rf_mode=bt_eur_rf_mode,
        selected=selected_strategies, overlay_selected=overlay_selected,
        overlay_models=overlay_models, overlay_settings=overlay_settings,
    ))
    def backtest_candidate_prices(catalog, period):
        from src.portfolio_context import portfolio_scope
        with portfolio_scope():
            native = build_price_matrix(catalog, period=period)
        if not portfolio_settings():
            return native
        from src.hybrid_portfolio import historical_panel, hybrid_sessions
        config = portfolio_settings()
        converted = historical_panel(native, config).reindex(hybrid_sessions(native.index, config))
        converted.attrs.update(portfolio_currency=config["base_currency"],
                               ranking_source=native.to_json(orient="split", date_format="iso", double_precision=15))
        return converted

    if run_backtests:
        sections = [section for enabled, section in ((run_standard, "Standard Walk-Forward"),
                    (run_fixed, "Fixed Horizon")) if enabled] or ["Backtesting"]
        attempts = {section: new_attempt(section, bt_snapshot) for section in sections}
        st.session_state["bt_benchmark_attempts"] = attempts
        if not bt_benchmarks:
            bt_error = "Select at least one benchmark."
        elif not run_standard and not run_fixed:
            bt_error = "Select at least one backtest methodology."
        elif not validate_portfolio(tickers, max_weight):
            bt_error = "Portfolio validation failed."
        else:
            bt_error = None
        if bt_error:
            for attempt in attempts.values():
                attempt.update(error=bt_error, status="FAILED")
        else:

            shared_ff3_factors = None
            shared_ff5_factors = None
            shared_eurusd = None

            # Shared point-in-time calendar for comparable Quant Selection runs.
            # Fixed uses estimation_days + 1 historical prices, while Standard
            # previously used estimation_days. Both now use the same 253-price
            # estimation sample and the same first execution date when aligned.
            sync_quant_dates = (
                selection_mode == "Quant Selection"
                and run_standard and run_fixed
                and standard_lookback_days == fixed_lookback_days
                and (standard_oos_days is None
                     or standard_oos_days == fixed_backtest_days)
            )
            synced_quant_prices = None
            effective_standard_lookback_days = standard_lookback_days
            if sync_quant_dates:
                synced_quant_prices = backtest_candidate_prices(
                    market_instruments, period="10y"
                )
                synced_required_rows = (
                    fixed_lookback_days + fixed_backtest_days + 2
                )
                if len(synced_quant_prices) < synced_required_rows:
                    st.error("Insufficient shared history to synchronize the backtests.")
                    sync_quant_dates = False
                else:
                    synced_quant_prices = synced_quant_prices.tail(
                        synced_required_rows
                    )
                    effective_standard_lookback_days = standard_lookback_days + 1
                    shared_t0 = synced_quant_prices.index[
                        effective_standard_lookback_days
                    ]
                    st.info(
                        "Quant Selection comparison synchronized: "
                        f"both backtests start on {shared_t0.date()} "
                        f"with {effective_standard_lookback_days} identical "
                        "historical price observations and "
                        f"{fixed_backtest_days} OOS trading intervals. "
                        "The Standard 'Remaining historical period' setting "
                        "is restricted to the Fixed-Horizon OOS period for "
                        "this paired comparison."
                    )
            elif selection_mode == "Quant Selection" and run_standard and run_fixed:
                st.warning(
                    "Backtest start dates are NOT synchronized: choose matching "
                    "estimation windows and set Standard OOS to 'Remaining "
                    "historical period' or the same duration as Fixed Horizon. "
                    "The two rankings may legitimately differ."
                )

            # =================================================
            # STANDARD WALK-FORWARD
            # =================================================

            if run_standard:

                try:

                    with st.spinner(
                        "Running Standard Walk-Forward backtest..."
                    ):

                        backtest_selection_top_n = (
                            (st.session_state.screening_results or {}).get("top_n", len(tickers))
                            if selection_mode == "Quant Selection"
                            else None
                        )

                        if selection_mode == "Quant Selection":
                            selection_audit = {}
                            standard_prices = (
                                synced_quant_prices.copy()
                                if sync_quant_dates
                                else backtest_candidate_prices(
                                    market_instruments,
                                    period=standard_period,
                                )
                            )
                        else:
                            standard_prices = get_prices(
                                tickers,
                                period=standard_period,
                                preserve_missing=True,
                            )

                        standard_overlay_prices = standard_prices
                        if standard_oos_days is not None and not sync_quant_dates:
                            required_rows = standard_lookback_days + standard_oos_days + 1
                            if len(standard_prices) < required_rows:
                                raise ValueError(
                                    "Not enough historical observations for the "
                                    "selected short out-of-sample period."
                                )
                            # Use the MOST RECENT test window, not the first
                            # months after the beginning of the historical dataset.
                            standard_prices = standard_prices.tail(required_rows)

                        if (
                            len(standard_prices)
                            <= effective_standard_lookback_days + 1
                        ):

                            raise ValueError(
                                "The available historical "
                                "data is too short for the "
                                "selected Standard estimation "
                                "window."
                            )

                        if not standard_selection_policy_labels:
                            raise ValueError(
                                "Select at least one Asset Selection Policy."
                            )

                        if selection_mode == "Quant Selection":
                            # Generate exact decision dates for the configured OOS window.
                            # Dynamic policy requires fundamentals at every rebalance.
                            standard_dates = [standard_prices.index[pos] for pos in range(
                                effective_standard_lookback_days, len(standard_prices)-1,
                                standard_rebalance_days)]
                            historical_fundamentals = (
                                _fetch_historical_quant_fundamentals(market, market_instruments, standard_dates)
                                if any(f in quant_factors for f in ("Value", "Quality")) else None
                            )
                        standard_results = {}
                        from src.backtest_inputs import prepare_market_inputs

                        standard_inputs, factor_errors = prepare_market_inputs(
                            standard_prices, lambda: get_prices([FTSE_MIB_TICKER], period=standard_period),
                            market=market, families=("FF3", "FF5"),
                            ff3=shared_ff3_factors, ff5=shared_ff5_factors, fx=shared_eurusd,
                            fetch_fx=lambda: get_prices(["EURUSD=X"], period="10y"),
                            fundamentals=historical_fundamentals if selection_mode == "Quant Selection" else None,
                        )
                        if factor_errors:
                            raise ValueError("; ".join(f"{family}: {error}" for family, error in factor_errors.items()))
                        shared_ff3_factors, shared_ff5_factors, shared_eurusd = (
                            standard_inputs.ff3, standard_inputs.ff5, standard_inputs.fx,
                        )
                        standard_ff3_factors, standard_ff5_factors, standard_eurusd = (
                            shared_ff3_factors, shared_ff5_factors, shared_eurusd,
                        )
                        # Un'unica cache per entrambe le politiche e le sette strategie.
                        standard_shared_cache = {}

                        for policy_label in standard_selection_policy_labels:
                            policy = (
                                "dynamic"
                                if policy_label == "Re-screen at Every Rebalance"
                                else "fixed"
                            )

                            standard_result = run_backtest_engine(
                                tickers=tickers,
                                transaction_costs=bt_cost_assumptions,
                                ml_configs=ml_configs,
                                prices=standard_inputs.prices,
                                lookback_days=effective_standard_lookback_days,
                                rebalance_days=standard_rebalance_days,
                                risk_free_rate=risk_free_rate,
                                max_weight=max_weight,
                                capital=capital,
                                fixed_backtest_days=None,
                                benchmark_period=standard_period,
                                selection_top_n=backtest_selection_top_n,
                                selection_policy=policy,
                                market_prices=standard_inputs.benchmark,
                                shared_window_cache=standard_shared_cache,
                                historical_fundamentals=standard_inputs.fundamentals,
                                selection_audit=selection_audit if selection_mode == "Quant Selection" else None,
                                active_factors=quant_factors if selection_mode == "Quant Selection" else ("Momentum", "Risk"),
                                ff3_factors=standard_ff3_factors,
                                ff5_factors=standard_ff5_factors,
                                eurusd_prices=standard_eurusd,
                                market=market, eur_rf_mode=bt_eur_rf_mode,
                            )

                            if selection_mode == "Quant Selection":
                                standard_result["historical_quant_selection_audit"] = selection_audit.copy()
                                for audit_date, audit_table in selection_audit.items():
                                    with st.expander(f"Historical Quant Selection ranking — {audit_date}"):
                                        st.dataframe(audit_table, width="stretch")
                                        st.download_button("Download historical ranking CSV", audit_table.to_csv(index=False), file_name=f"quant_selection_{audit_date}.csv", key=f"pit_standard_{audit_date}_{policy}")
                            standard_result["drbt_price_history"] = standard_prices
                            if market != "USA" or portfolio_settings():
                                standard_result["_factor_attribution_inputs"] = (
                                    market, standard_ff3_factors, standard_ff5_factors, standard_eurusd,
                                )

                            if policy == "fixed":
                                for model in ("capm", "ff3", "ff5", "ff3_factor", "ff5_factor"):
                                    try:
                                        standard_result[f"{model}_same_initial_buy_hold"] = (
                                            _build_same_initial_model_buy_hold(
                                                standard_prices, standard_result, model
                                            )
                                        )
                                    except ValueError as comparison_error:
                                        standard_result[f"{model}_comparison_error"] = str(comparison_error)

                            standard_result["lookback_label"] = standard_lookback_label
                            standard_result["period_label"] = standard_oos_label
                            standard_result["rebalance_label"] = standard_rebalance_label
                            standard_result["historical_dataset"] = standard_period
                            standard_result["selection_policy"] = policy
                            standard_result["selection_policy_label"] = policy_label

                            standard_result["selected_strategies"] = selected_strategies
                            if overlay_selected and overlay_models:
                                standard_result["overlay_runs"], standard_result["overlay_errors"] = build_overlay_variants(
                                    standard_result, overlay_selected, overlay_models, risk_free_rate,
                                    prices=standard_overlay_prices, **overlay_settings,
                                )
                            standard_result["run_provenance"] = dict(attempts["Standard Walk-Forward"])
                            prepare_result_benchmarks(standard_result, bt_benchmarks, market, risk_free_rate)
                            standard_results[policy] = standard_result

                        st.session_state["standard_backtest_results"] = standard_results

                except Exception as e:

                    attempts["Standard Walk-Forward"].update(error=str(e), status="FAILED")


            # =================================================
            # FIXED HORIZON
            # =================================================

            if run_fixed:

                try:

                    with st.spinner(
                        "Running Fixed-Horizon backtest..."
                    ):

                        backtest_selection_top_n = (
                            (st.session_state.screening_results or {}).get("top_n", len(tickers))
                            if selection_mode == "Quant Selection"
                            else None
                        )

                        if selection_mode == "Quant Selection":
                            selection_audit = {}
                            fixed_prices = (
                                synced_quant_prices.copy()
                                if sync_quant_dates
                                else backtest_candidate_prices(
                                    market_instruments,
                                    period="10y",
                                )
                            )

                            required_days = (
                                fixed_lookback_days
                                + fixed_backtest_days
                                + 2
                            )
                            if len(fixed_prices) < required_days:
                                raise ValueError(
                                    "Not enough historical universe data for "
                                    "the selected Fixed-Horizon configuration."
                                )
                            fixed_prices = fixed_prices.tail(required_days)
                        else:
                            fixed_prices = get_fixed_horizon_prices(
                                tickers,
                                fixed_lookback_days,
                                fixed_backtest_days,
                                preserve_missing=True,
                            )

                        if selection_mode == "Quant Selection":
                            # Fixed-Horizon engine uses the first test observation as T0.
                            fixed_t0 = fixed_prices.index[fixed_lookback_days + 1]
                            if sync_quant_dates:
                                standard_t0 = synced_quant_prices.index[
                                    effective_standard_lookback_days
                                ]
                                if fixed_t0 != standard_t0:
                                    raise AssertionError(
                                        "Fixed/Standard initial dates differ after synchronization"
                                    )
                            historical_fundamentals = (
                                _fetch_historical_quant_fundamentals(market, market_instruments, [fixed_t0])
                                if any(f in quant_factors for f in ("Value", "Quality")) else None
                            )

                        if shared_ff3_factors is None:
                            shared_ff3_factors = (load_us_ff3() if market == "USA" else load_europe_ff3())
                        if market != "USA" and shared_eurusd is None:
                            shared_eurusd = get_prices(["EURUSD=X"], period="10y")
                        if shared_ff5_factors is None:
                            shared_ff5_factors = (load_us_ff5() if market == "USA" else load_europe_ff5())
                        fixed_ff5_factors = shared_ff5_factors
                        fixed_ff3_factors = shared_ff3_factors
                        fixed_eurusd = shared_eurusd
                        fixed_result = (
                            run_fixed_horizon_engine(
                                tickers=tickers,
                                transaction_costs=bt_cost_assumptions,
                                ml_configs=ml_configs,
                                prices=fixed_prices,
                                estimation_days=
                                    fixed_lookback_days,
                                backtest_days=
                                    fixed_backtest_days,
                                ff3_factors=fixed_ff3_factors,
                                ff5_factors=fixed_ff5_factors,
                                eurusd_prices=fixed_eurusd,
                                market=market, eur_rf_mode=bt_eur_rf_mode,
                                risk_free_rate=
                                    risk_free_rate,
                                max_weight=
                                    max_weight,
                                capital=
                                    capital,
                                benchmark_period=
                                    "10y",
                                selection_top_n=
                                    backtest_selection_top_n,
                                historical_fundamentals=historical_fundamentals if selection_mode == "Quant Selection" else None,
                                selection_audit=selection_audit if selection_mode == "Quant Selection" else None,
                                active_factors=quant_factors if selection_mode == "Quant Selection" else ("Momentum", "Risk"),
                            )
                        )

                        if selection_mode == "Quant Selection":
                            fixed_result["historical_quant_selection_audit"] = selection_audit.copy()
                            for audit_date, audit_table in selection_audit.items():
                                with st.expander(f"Historical Quant Selection ranking — {audit_date}"):
                                    st.dataframe(audit_table, width="stretch")
                                    st.download_button("Download historical ranking CSV", audit_table.to_csv(index=False), file_name=f"quant_selection_{audit_date}.csv", key=f"pit_fixed_{audit_date}")
                        if market != "USA" or portfolio_settings():
                            fixed_result["_factor_attribution_inputs"] = (
                                market, fixed_ff3_factors, fixed_ff5_factors, fixed_eurusd,
                            )

                        fixed_result[
                            "lookback_label"
                        ] = (
                            fixed_lookback_label
                        )

                        fixed_result[
                            "period_label"
                        ] = (
                            fixed_backtest_label
                        )
                        fixed_result[
                            "rebalance_label"
                        ] = "None (Buy & Hold)"

                        fixed_result["drbt_price_history"] = fixed_prices
                        fixed_result["selected_strategies"] = selected_strategies
                        if overlay_selected and overlay_models:
                            fixed_result["overlay_runs"], fixed_result["overlay_errors"] = build_overlay_variants(
                                fixed_result, overlay_selected, overlay_models, risk_free_rate, **overlay_settings,
                            )
                        fixed_result["run_provenance"] = dict(attempts["Fixed Horizon"])
                        prepare_result_benchmarks(fixed_result, bt_benchmarks, market, risk_free_rate)
                        st.session_state[
                            "fixed_backtest_results"
                        ] = fixed_result

                except Exception as e:

                    attempts["Fixed Horizon"].update(error=str(e), status="FAILED")


    # =====================================================
    # RESULTS
    # =====================================================

    standard_result = (
        st.session_state[
            "standard_backtest_results"
        ]
    )

    fixed_result = (
        st.session_state[
            "fixed_backtest_results"
        ]
    )


    current_attempts = st.session_state.get("bt_benchmark_attempts", {})
    if "Backtesting" in current_attempts:
        render_run_provenance(None, bt_snapshot, current_attempts["Backtesting"])
    standard_sample = (standard_result if standard_result and "max_sharpe_bt" in standard_result else
                       next(iter(standard_result.values()), {}) if standard_result else {})
    for section, stored in (("Standard Walk-Forward", standard_sample), ("Fixed Horizon", fixed_result)):
        run = stored.get("run_provenance") if stored else None
        if stored and run is None:
            st.warning(f"Previous {section} result has no run metadata. Run again for traceable diagnostics.")
        render_run_provenance(run, bt_snapshot, current_attempts.get(section))

    if standard_result is None:
        standard_results_to_display = {}
    elif "max_sharpe_bt" in standard_result:
        standard_results_to_display = {"fixed": standard_result}
    else:
        standard_results_to_display = standard_result

    result_views = {
        f"standard_{policy}": f"Walk-Forward · {'Fixed' if policy == 'fixed' else 'Dynamic'} Selection"
        for policy in ("fixed", "dynamic") if policy in standard_results_to_display
    }
    if fixed_result is not None:
        result_views["fixed"] = "Fixed Horizon"
    if result_views:
        st.markdown("---")
    selected_view = start_backtest_result_navigation(result_views) if result_views else None

    if selected_view in ("standard_fixed", "standard_dynamic"):
        policy_key = selected_view.removeprefix("standard_")
        policy_result = standard_results_to_display[policy_key]
        policy_label = policy_result.get(
            "selection_policy_label",
            "Fixed at Backtest Start" if policy_key == "fixed"
            else "Re-screen at Every Rebalance",
        )

        display_backtest_results(
            result=policy_result,
            title=f"Standard Walk-Forward Backtest · {policy_label}",
            description=(
                "The historical dataset contains both the initial "
                "estimation window and the subsequent out-of-sample "
                "simulation. At every rebalance the estimation window "
                "rolls forward using only information available at that "
                "date. With Fixed selection, constituents are frozen at "
                "t0 and only weights are rebalanced; with Dynamic "
                "selection, the Momentum + Risk ranking is recomputed "
                "at every rebalance."
            ),
            lookback_label=policy_result["lookback_label"],
            backtest_period_label=policy_result["period_label"],
            rebalance_label=policy_result["rebalance_label"],
            result_key=f"standard_{policy_key}",
        )


    # =====================================================
    # FIXED-HORIZON RESULTS
    # =====================================================

    if selected_view == "fixed":

        display_backtest_results(
            result=fixed_result,

            title=(
                "Fixed-Horizon Backtest"
            ),

            description=(
                "The estimation period is separated "
                "from the actual out-of-sample test. "
                "The optimal allocation is calculated "
                "once at the beginning of the backtest "
                f"using the previous "
                f"{fixed_result['lookback_label']} of data. "
                "The resulting portfolio is then held "
                "unchanged for the entire "
                f"{fixed_result['period_label']} test period."
            ),

            lookback_label=
                fixed_result[
                    "lookback_label"
                ],

            backtest_period_label=
                fixed_result[
                    "period_label"
                ],

            rebalance_label=
                fixed_result[
                    "rebalance_label"
                ],

            result_key="fixed",
        )


    if len(result_views) > 1:
        render_backtest_result_navigation(result_views, "bottom")

    if standard_result is not None and fixed_result is not None:
        render_backtesting_comparison(standard_result, fixed_result)


    # =====================================================
    # EMPTY STATE
    # =====================================================

    if (
        standard_result is None
        and fixed_result is None
    ):

        with st.container(key="kangemi_backtest_notice"):
            st.markdown(
                "Configure Standard Walk-Forward, Fixed Horizon, or both, then click **Run Backtests**."
            )



    # =====================================================
    # DYNAMIC RISK BACKTEST (ADDITIVE; FINANCIAL ENGINES UNCHANGED)
    # =====================================================
    st.divider()
    st.subheader("Dynamic Risk Backtesting — multi-strategy exposure overlay")
    st.caption(
        "Experimental risk overlay on existing net backtest equity curves. "
        "The original strategies and their backtesting engines are unchanged; "
        "additional exposure trades are estimated separately."
    )
    drbt_strategy_keys = {
        "Maximum Sharpe": "max_sharpe_bt",
        "CAPM Maximum Sharpe": "capm_bt",
        "FF3 Maximum Sharpe": "ff3_bt",
        "FF3 Factor Cov": "ff3_factor_bt",
        "FF5 Factor Cov": "ff5_factor_bt",
        "FF5 Maximum Sharpe": "ff5_bt",
        "Minimum Volatility": "min_vol_bt",
        "Risk Parity": "risk_parity_bt",
        "HRP": "hrp_bt",
        "Equal Weight": "equal_weight_bt",
    }
    drbt_sources = {}
    if isinstance(standard_result, dict):
        if any(k in standard_result for k in drbt_strategy_keys.values()):
            drbt_sources["Standard · Fixed"] = standard_result
        else:
            for policy, result in standard_result.items():
                if isinstance(result, dict) and any(k in result for k in drbt_strategy_keys.values()):
                    drbt_sources[f"Standard · {str(policy).title()}"] = result
    if isinstance(fixed_result, dict) and any(k in fixed_result for k in drbt_strategy_keys.values()):
        drbt_sources["Fixed Horizon"] = fixed_result

    if not drbt_sources:
        st.info("Run a standard backtest first to compare volatility overlays across strategies.")
    else:
        with st.container(key="kangemi_controls_dynamic_risk"):
            drbt_source = st.selectbox("Backtest source", list(drbt_sources), key="drbt_source", help='Seleziona il backtest già eseguito da usare come riferimento: Standard Fixed, Standard Dynamic oppure Fixed Horizon, se disponibili. Il motore di ottimizzazione originale non cambia.')
            drbt_base = drbt_sources[drbt_source]
            drbt_available = {name: key for name, key in drbt_strategy_keys.items()
                              if key in drbt_base and isinstance(drbt_base[key], (pd.DataFrame, pd.Series))
                              and len(drbt_base[key]) > 0}
            drbt_strategies = st.multiselect(
                "Portfolio strategies", list(drbt_available),
                default=list(drbt_available), key="drbt_strategies",
                help='Seleziona uno, più o tutti gli otto portafogli. Ogni modello di volatilità viene confrontato con lo Standard della stessa strategia.'
            )
            drbt_a, drbt_b, drbt_c, drbt_d = st.columns(4)
            with drbt_a:
                drbt_target = st.number_input("Target volatility (%)", 5., 50., 15., 1., key="drbt_target", help='Obiettivo di volatilità annualizzata del portafoglio. L’esposizione obiettivo è il minimo tra 100% e target diviso volatilità prevista. Non garantisce che la volatilità realizzata rispetti il target.')
            with drbt_b:
                drbt_horizon = st.selectbox("Forecast horizon (sessions)", [5, 21, 63], index=1, key="drbt_horizon", help='Numero di sedute a cui si riferisce la previsione di volatilità: 5 circa una settimana, 21 circa un mese, 63 circa un trimestre. Non è la frequenza dei ribilanciamenti.')
            with drbt_c:
                drbt_update = st.selectbox("Forecast refresh (sessions)", [1, 5, 21], index=1, key="drbt_update", help='Ogni quante sedute si aggiorna la previsione: 1 ogni seduta, 5 circa ogni settimana, 21 circa ogni mese. Le decisioni hanno effetto dalla seduta successiva.')
            with drbt_d:
                drbt_train = st.number_input("Pre-test volatility estimation (sessions)", 252, 1000, 252, 21, key="drbt_train", help='Sedute precedenti al test usate per inizializzare la volatilità: 252 sono circa un anno di Borsa. Nessuna seduta fuori campione viene esclusa. La storia è una proxy calcolata con i pesi iniziali.')
            drbt_e, drbt_f, drbt_g = st.columns(3)
            with drbt_e:
                drbt_band = st.number_input("Execute exposure change from (pp)", 5., 50., 10., 1., key="drbt_band", help='Soglia minima in punti percentuali per ridurre l’esposizione. Esempio: partendo dal 100%, con soglia 15 pp si interviene se l’esposizione obiettivo è al massimo 85%.')
            with drbt_f:
                drbt_review = st.number_input("Review from (pp)", 0., 20., 5., 1., key="drbt_review", help='Soglia di attenzione in punti percentuali. Se lo scostamento supera questa soglia il sistema segnala REVIEW, senza necessariamente eseguire un’operazione. Deve essere inferiore alla soglia di esecuzione.')
            with drbt_g:
                drbt_cash = st.number_input("Cash annual yield (%)", 0., 15., 0., 0.5, key="drbt_cash", help='Rendimento annualizzato attribuito alla quota in liquidità. Con 0% il capitale non investito non genera interessi nella simulazione.')
            drbt_reentry = st.number_input(
                "Restore exposure from (pp)", 1.0, float(drbt_band),
                min(5.0, float(drbt_band)), 1.0, key="drbt_reentry",
                help='Soglia minima in punti percentuali per aumentare l’esposizione quando la volatilità prevista scende. Una soglia inferiore a quella di vendita permette un rientro più rapido.'
            )
            drbt_models = st.multiselect(
                "Forecast models", ["EWMA", "GARCH(1,1)", "GJR-GARCH", "EGARCH"],
                default=["EWMA", "GARCH(1,1)"], key="drbt_models"
            , help='Modelli di previsione: EWMA pesa maggiormente i rendimenti recenti; GARCH(1,1) stima volatilità persistente; GJR-GARCH ed EGARCH considerano anche reazioni asimmetriche agli shock.')
            drbt_cost_choice = st.selectbox(
                "Incremental exposure trading costs", ["Optimistic", "Base", "Conservative"],
                index=1, key="drbt_cost_choice"
            , help='Scenario di commissioni, spread e slippage per le operazioni aggiuntive di gestione del rischio. I costi già inclusi nello Standard non vengono duplicati.')
            st.caption("Volatility is initialized from pre-test asset returns with each strategy's first weights. "
                       "All OOS dates are retained. This is a fixed-weight pre-test volatility proxy, not a reconstructed "
                       "historical strategy. Forecasts use lagged portfolio returns; exposure decisions take effect next session. "
                       "Only incremental overlay costs are charged. No taxes or full constituent-level execution.")
            _, drbt_action, _ = st.columns([1, 2, 1])
            run_dynamic_risk = drbt_action.button(
                "Run Dynamic Risk Backtest", type="primary", key="drbt_run", width="stretch",
            )
        if run_dynamic_risk:
            if not drbt_strategies or not drbt_models:
                st.warning("Select at least one portfolio strategy and one forecast model.")
            elif drbt_review >= drbt_band:
                st.warning("The review band must be smaller than the execution band.")
            else:
                try:
                    from src.dynamic_risk_backtest import run_exposure_overlay
                    drbt_cost = TRANSACTION_COST_PRESETS[drbt_cost_choice]
                    metrics_parts, curve_parts, log_parts, errors = [], {}, [], []
                    for strategy_name in drbt_strategies:
                        strategy_key = drbt_available[strategy_name]
                        weight_key = strategy_key.replace("_bt", "_weights_history")
                        history = drbt_base.get(weight_key)
                        try:
                            with st.spinner(f"Evaluating {strategy_name}..."):
                                pretest = _drbt_pretest_returns(
                                    drbt_base.get("drbt_price_history"), history,
                                    drbt_base[strategy_key].index[0], int(drbt_train))
                                met, curves, log = run_exposure_overlay(
                                    drbt_base[strategy_key], models=drbt_models, train=int(drbt_train),
                                    pretest_returns=pretest,
                                    horizon=int(drbt_horizon), target_vol=float(drbt_target),
                                    trade_band_pp=float(drbt_band), review_band_pp=float(drbt_review),
                                    update_every=int(drbt_update), capital=float(drbt_base["capital"]),
                                    commission_rate=drbt_cost.commission_rate,
                                    min_commission=drbt_cost.min_commission,
                                    half_spread_bps=drbt_cost.half_spread_bps,
                                    slippage_bps=drbt_cost.slippage_bps,
                                    holdings_history=history, cash_annual_yield=float(drbt_cash)/100,
                                    reentry_band_pp=float(drbt_reentry),
                                )
                            met = met.reset_index().rename(columns={"Strategy": "Risk Model"})
                            met.insert(0, "Portfolio Strategy", strategy_name)
                            standard = met.iloc[0]
                            met["Δ CAGR (pp)"] = (met["CAGR"] - standard["CAGR"]) * 100
                            met["Δ Sharpe"] = met["Sharpe (approx.)"] - standard["Sharpe (approx.)"]
                            met["Δ Max Drawdown (pp)"] = (met["Max Drawdown"] - standard["Max Drawdown"]) * 100
                            metrics_parts.append(met)
                            curve_parts[strategy_name] = curves
                            if not log.empty:
                                log.insert(0, "Portfolio Strategy", strategy_name)
                                log_parts.append(log)
                        except Exception as exc:
                            errors.append(f"{strategy_name}: {exc}")
                    if not metrics_parts:
                        raise ValueError("No strategy could be evaluated. " + "; ".join(errors))
                    st.session_state["drbt_result"] = {
                        "metrics": pd.concat(metrics_parts, ignore_index=True),
                        "curves": curve_parts,
                        "log": pd.concat(log_parts, ignore_index=True) if log_parts else pd.DataFrame(),
                        "source": drbt_source, "warmup": int(drbt_train),
                        "errors": errors,
                    }
                except Exception as exc:
                    st.error(f"Dynamic Risk Backtest failed: {exc}")
        saved = st.session_state.get("drbt_result")
        if saved:
            st.caption(f"Source: {saved['source']}. Pre-test estimation: {saved['warmup']} sessions "
                       "per strategy (no OOS sessions excluded).")
            for err in saved.get("errors", []):
                st.warning(f"Skipped {err}")
            table = saved["metrics"].copy()
            for col in ["CAGR", "Max Drawdown", "Annual volatility", "Total return"]:
                table[col] = (table[col] * 100).round(2)
            table = table.rename(columns={"CAGR": "CAGR (%)", "Max Drawdown": "Max Drawdown (%)",
                                          "Annual volatility": "Annual volatility (%)", "Total return": "Total return (%)"})
            # Color semantics: green = improvement versus this portfolio's Standard;
            # red = deterioration; neutral for turnover, cash and trading costs.
            def _risk_comparison_style(frame):
                from pandas.api.types import is_numeric_dtype
                styles = pd.DataFrame("", index=frame.index, columns=frame.columns)
                positive_good = {"CAGR (%)", "Sharpe (approx.)", "Max Drawdown (%)",
                                 "Total return (%)", "Δ CAGR (pp)", "Δ Sharpe",
                                 "Δ Max Drawdown (pp)"}
                negative_good = {"Annual volatility (%)"}
                for _, grp in frame.groupby("Portfolio Strategy", sort=False):
                    base_rows = grp[grp["Risk Model"] == "Standard"]
                    if base_rows.empty:
                        continue
                    base = base_rows.iloc[0]
                    for idx, row in grp.iterrows():
                        if row["Risk Model"] == "Standard":
                            styles.loc[idx, "Risk Model"] = "font-weight: 700; background-color: rgba(125,125,125,0.13)"
                            continue
                        for col in positive_good | negative_good:
                            if col not in frame.columns or not is_numeric_dtype(frame[col]):
                                continue
                            baseline = 0.0 if col.startswith("Δ ") else base[col]
                            val = row[col]
                            if pd.isna(val) or pd.isna(baseline):
                                continue
                            diff = float(val) - float(baseline)
                            if col in negative_good:
                                diff = -diff
                            if abs(diff) < 1e-8:
                                continue
                            styles.loc[idx, col] = (
                                "background-color: rgba(34,197,94,0.23); color: #16a34a; font-weight: 650"
                                if diff > 0 else
                                "background-color: rgba(239,68,68,0.19); color: #dc2626; font-weight: 650"
                            )
                return styles

            st.caption("Color legend: 🟢 improvement vs the same strategy's Standard · "
                       "🔴 deterioration · gray = baseline. "
                       "Higher (less negative) drawdown is better; lower volatility is better. "
                       "Trading costs and number of trades remain neutral.")
            st.dataframe(table.style.apply(_risk_comparison_style, axis=None)
                         .format(precision=2, na_rep="—"),
                         use_container_width=True, hide_index=True)
            chart_strategy = st.selectbox("Equity curve comparison", list(saved["curves"]), key="drbt_chart_strategy")
            comparison_curves = saved["curves"][chart_strategy].copy()
            fig = go.Figure()
            line_colors = {"Standard": "#38bdf8", "EWMA": "#2563eb", "GARCH(1,1)": "#fb7185",
                           "GJR-GARCH": "#a78bfa", "EGARCH": "#f59e0b"}
            for model_name in comparison_curves.columns:
                is_standard = model_name == "Standard"
                fig.add_trace(go.Scatter(
                    x=comparison_curves.index,
                    y=comparison_curves[model_name],
                    mode="lines", name=model_name,
                    line=dict(color=line_colors.get(model_name),
                              width=3.2 if is_standard else 1.9,
                              dash="solid" if is_standard else "dash"),
                ))
            fig.update_layout(title=f"{chart_strategy}: standard vs risk-managed — aligned dates",
                              xaxis_title="Date", yaxis_title="Portfolio value (€)",
                              hovermode="x unified")
            st.plotly_chart(fig, use_container_width=True)

            # Daily euro difference against the same strategy's Standard curve.
            # No interpolation or forward filling: only matched observations are compared.
            st.markdown("##### Difference vs Standard (€)")
            st.caption("Above zero = risk-managed portfolio ahead of Standard; "
                       "below zero = behind Standard. Daily differences, not returns.")
            if "Standard" in comparison_curves.columns:
                baseline = pd.to_numeric(comparison_curves["Standard"], errors="coerce")
                delta_fig = go.Figure()
                plotted = False
                for model_name in comparison_curves.columns:
                    if model_name == "Standard":
                        continue
                    candidate = pd.to_numeric(comparison_curves[model_name], errors="coerce")
                    aligned = pd.concat([baseline.rename("standard"),
                                         candidate.rename("candidate")], axis=1).dropna()
                    if aligned.empty:
                        continue
                    difference = aligned["candidate"] - aligned["standard"]
                    delta_fig.add_trace(go.Scatter(
                        x=difference.index, y=difference,
                        mode="lines", name=model_name,
                        line=dict(color=line_colors.get(model_name), width=2),
                        hovertemplate="%{x|%d %b %Y}<br>Difference: €%{y:+,.2f}<extra>" + model_name + "</extra>",
                    ))
                    plotted = True
                delta_fig.add_hline(y=0, line_color="#cbd5e1", line_width=1.5,
                                    line_dash="dash", annotation_text="Standard = €0",
                                    annotation_position="top left")
                delta_fig.update_layout(
                    title=f"{chart_strategy}: incremental value vs Standard",
                    xaxis_title="Date", yaxis_title="Difference (€)",
                    hovermode="x unified", height=360,
                )
                if plotted:
                    st.plotly_chart(delta_fig, use_container_width=True)
                else:
                    st.info("No aligned risk-managed curves available for this strategy.")
            else:
                st.info("Standard equity curve is unavailable for this comparison.")
            with st.expander("Exposure decisions and incremental costs"):
                st.dataframe(saved["log"], use_container_width=True)
            st.download_button("Download dynamic risk metrics CSV",
                               saved["metrics"].to_csv(index=False).encode(),
                               "dynamic_risk_metrics_all_strategies.csv", "text/csv", key="drbt_dl_metrics")
            st.download_button("Download dynamic risk decisions CSV",
                               saved["log"].to_csv(index=False).encode(),
                               "dynamic_risk_decisions_all_strategies.csv", "text/csv", key="drbt_dl_log")
            st.warning("Experimental exposure overlay: uses each strategy's existing net equity curve as "
                       "a risky sleeve. It does not replay constituent orders or jointly simulate cash "
                       "and portfolio optimization. Compare only aligned samples; validate before live use.")

# =========================================================
# SAVED EXPERIMENTS TAB
# =========================================================

# =========================================================
# MONTE CARLO SIMULATION (INDEPENDENT TAB)
# =========================================================
if mc_construction_tab.open:
    with mc_construction_tab:
        from src.mc_construction_ui import render_mc_construction
        render_mc_construction(tickers, market, risk_free_rate, max_weight, style_backtest_analysis_tabs, ACTIVE_BENCHMARK)


with monte_carlo_tab, st.container(key="kangemi_monte_carlo"):
    st.markdown("""
    <style>
    .st-key-kangemi_monte_carlo :is(h2,h3,[data-testid="stMetricValue"]) {
        font-family: ui-monospace, Menlo, Consolas, monospace;
    }
    .st-key-kangemi_monte_carlo [data-testid="stMetric"] {
        background: #151b25;
        border-color: #303d50;
    }
    .st-key-kangemi_monte_carlo [data-testid="stExpander"] summary {
        background: #151b25;
    }
    </style>
    """, unsafe_allow_html=True)

    def mc_chart_theme(figure):
        figure.update_layout(
            template="plotly_dark", paper_bgcolor="#101319", plot_bgcolor="#101319",
            title_font=dict(color="#ffbf69", family="Menlo, Consolas, monospace"),
            colorway=["#ffbf69", "#7bcaff", "#63d8b0", "#c6a6ff", "#ff8490"],
        )
        figure.update_xaxes(gridcolor="#242c37")
        figure.update_yaxes(gridcolor="#242c37")

    st.header("Monte Carlo Simulation")
    style_backtest_analysis_tabs()
    with st.container(key="backtest_analysis_tabs_monte_carlo"):
        mc_robustness, mc_forward, mc_stress = st.tabs(
            ["Backtest Robustness", "Forward-Looking Simulation", "Stress Testing"],
            key="monte_carlo_views", on_change="rerun",
        )
    if mc_stress.open:
        with mc_stress:
            from src.stress_testing_ui import render_stress_testing
            render_stress_testing(st.session_state, market, ACTIVE_BENCHMARK, risk_free_rate, mc_chart_theme)
    if mc_forward.open:
        with mc_forward:
            from src.forward_mc_ui import render_forward_mc
            render_forward_mc(tickers, market, ACTIVE_BENCHMARK, risk_free_rate, max_weight, mc_chart_theme)
    if mc_robustness.open:
        with mc_robustness:
            st.caption(
                "Simulazioni statistiche condizionate ai rendimenti fuori campione del backtest. "
                "Non sono previsioni certe, né simulazioni degli ordini sui singoli titoli."
            )
            mc_keys = {
                "Maximum Sharpe": "max_sharpe_bt",
                "CAPM Maximum Sharpe": "capm_bt",
                "FF3 Maximum Sharpe": "ff3_bt",
                "FF3 Factor Cov": "ff3_factor_bt",
                "FF5 Factor Cov": "ff5_factor_bt",
                "FF5 Maximum Sharpe": "ff5_bt",
                "Minimum Volatility": "min_vol_bt",
                "Risk Parity": "risk_parity_bt",
                "HRP": "hrp_bt",
                "Equal Weight": "equal_weight_bt",
            }
            mc_sources = {}
            mc_standard = st.session_state.get("standard_backtest_results")
            mc_fixed = st.session_state.get("fixed_backtest_results")
            if isinstance(mc_standard, dict):
                if "max_sharpe_bt" in mc_standard:
                    mc_sources["Standard · Fixed"] = mc_standard
                else:
                    for mc_policy, mc_result in mc_standard.items():
                        if isinstance(mc_result, dict) and "max_sharpe_bt" in mc_result:
                            mc_sources[f"Standard · {str(mc_policy).title()}"] = mc_result
            if isinstance(mc_fixed, dict) and "max_sharpe_bt" in mc_fixed:
                mc_sources["Fixed Horizon"] = mc_fixed

            if not mc_sources:
                st.info("Esegui prima un backtest nella scheda Backtesting. Monte Carlo utilizza le sue curve storiche nette.")
            else:
                mc_source_name = st.selectbox(
                    "Fonte dei rendimenti", list(mc_sources), key="mc_source",
                    help="Seleziona il backtest da cui estrarre i rendimenti giornalieri storici. "
                         "Le simulazioni partono da questi rendimenti, non dai rendimenti attesi dei modelli fattoriali."
                )
                mc_source = mc_sources[mc_source_name]
                mc_available = {
                    name: eq for name, key in mc_keys.items()
                    if (eq := mc_extract_equity(mc_source, key)) is not None
                }
                if not mc_available:
                    st.warning("Nessuna curva valida trovata nel backtest selezionato.")
                else:
                    with st.container(key="kangemi_controls_mc_simulation"):
                        mc_selected = st.multiselect(
                            "Strategie di portafoglio", list(mc_available),
                            default=list(mc_available), key="mc_strategies",
                            help="Seleziona uno o più portafogli da simulare. Le strategie vengono confrontate "
                                 "usando gli stessi shock casuali, preservando la dipendenza storica tra di esse."
                        )
                        c1, c2, c3, c4 = st.columns(4)
                        with c1:
                            mc_years = st.selectbox("Orizzonte (anni)", [1, 3, 5], key="mc_years",
                                help="Numero di anni futuri simulati: 252 sedute per anno.")
                        with c2:
                            mc_paths = st.selectbox("Numero simulazioni", [500, 1000, 2000, 3000], index=1, key="mc_paths",
                                help="Numero di traiettorie casuali. Un numero maggiore rende più stabili le stime, "
                                     "ma aumenta i tempi di calcolo.")
                        with c3:
                            mc_capital = st.number_input("Capitale iniziale (€)", min_value=100.0,
                                value=10000.0, step=1000.0, key="mc_capital",
                                help="Capitale ipotetico da cui partono tutte le simulazioni. "
                                     "Le curve storiche vengono convertite in rendimenti prima della simulazione.")
                        with c4:
                            mc_method = st.selectbox("Metodo di simulazione",
                                ["Block bootstrap", "IID bootstrap", "Multivariate Gaussian"], key="mc_method",
                                help="Block bootstrap: estrae blocchi consecutivi di sedute storiche e conserva parte "
                                     "della dipendenza temporale. IID: estrae singole sedute indipendenti. "
                                     "Gaussian: simula rendimenti normali multivariati con media e covarianza storiche.")
                        c5, c6, c7 = st.columns(3)
                        with c5:
                            mc_block = st.selectbox("Lunghezza blocco (sedute)", [3, 5, 10, 21], index=1,
                                disabled=mc_method != "Block bootstrap", key="mc_block",
                                help="Nel block bootstrap, numero di sedute consecutive estratte insieme. "
                                     "Blocchi più lunghi preservano più struttura temporale, ma riducono la varietà dei campioni.")
                        with c6:
                            mc_drift = st.number_input("Aggiustamento rendimento annuo (pp)",
                                min_value=-30.0, max_value=30.0, value=0.0, step=1.0, key="mc_drift",
                                help="Stress test sulla media dei rendimenti: -5 sottrae circa 5 punti percentuali "
                                     "all'anno al rendimento medio giornaliero utilizzato nelle simulazioni. "
                                     "Non modifica la volatilità o le correlazioni stimate.")
                        with c7:
                            mc_seed = st.number_input("Seed casuale", min_value=0, max_value=1000000,
                                value=42, step=1, key="mc_seed",
                                help="Permette di riprodurre gli stessi scenari casuali con gli stessi parametri.")

                    if mc_selected:
                        try:
                            mc_returns_preview = mc_aligned_returns({name: mc_available[name] for name in mc_selected})
                            st.caption(
                                f"Campione storico comune: {mc_returns_preview.index.min():%d/%m/%Y} – "
                                f"{mc_returns_preview.index.max():%d/%m/%Y} · "
                                f"{len(mc_returns_preview)} rendimenti giornalieri · {len(mc_selected)} strategie."
                            )
                            st.caption("Si usano solo intervalli tra valorizzazioni consecutive nel calendario osservato "
                                       "con entrambi i NAV presenti per tutte le strategie.")
                            missing_entry = set(mc_selected) - mc_returns_preview.attrs["entry_multipliers"].keys()
                            if missing_entry:
                                st.warning("Capitale iniziale storico non disponibile per: " + ", ".join(sorted(missing_entry))
                                           + ". Per queste curve si simula un portafoglio già investito.")
                            if len(mc_returns_preview) < 252:
                                st.warning("Campione inferiore a un anno: le code della distribuzione e i risultati "
                                           "su 3–5 anni possono essere molto instabili.")
                            elif mc_years * 252 > len(mc_returns_preview) * 3:
                                st.warning("L'orizzonte simulato è molto più lungo dello storico osservato: "
                                           "gli scenari ripetono necessariamente caratteristiche del campione disponibile.")
                        except ValueError as mc_error:
                            st.warning(str(mc_error))

                    with st.expander("Research & Validation — Export Audit Data"):
                        if st.button("Prepare Monte Carlo Audit Data", disabled=not mc_selected):
                            try:
                                from src.monte_carlo_export import build_audit_archive

                                calibration = mc_aligned_returns({name: mc_available[name] for name in mc_selected})
                                archive = build_audit_archive(
                                    mc_source, {name: mc_keys[name] for name in mc_selected}, calibration,
                                    dict(method=mc_method, years=mc_years, n_paths=mc_paths,
                                         initial_capital=mc_capital, block_size=mc_block, seed=mc_seed,
                                         annual_drift_adjustment=mc_drift/100, sessions_per_year=252),
                                    dict(source=mc_source_name, market=mc_source.get("market"),
                                         experiment_id=None, robustness_seed=st.session_state.get("mc_rb_seed", 42),
                                         robustness_paths=st.session_state.get("mc_rb_paths", 500),
                                         robustness_min_obs=st.session_state.get("mc_rb_min", 100)),
                                )
                                st.download_button("Export Monte Carlo Audit Data", archive,
                                                   "monte_carlo_audit.zip", "application/zip")
                            except (ValueError, TypeError) as exc:
                                st.error(str(exc))

                    if st.button("Run Monte Carlo Simulation", type="primary", key="mc_run", disabled=not mc_selected):
                        st.session_state.pop("mc_results", None)
                        try:
                            mc_returns = mc_aligned_returns({name: mc_available[name] for name in mc_selected})
                            with st.spinner("Simulazione degli scenari in corso..."):
                                mc_metrics, mc_percentiles, mc_finals, mc_trajectories = mc_simulate(
                                    mc_returns, years=int(mc_years), n_paths=int(mc_paths),
                                    initial_capital=float(mc_capital), method=mc_method,
                                    block_size=int(mc_block), seed=int(mc_seed),
                                    annual_drift_adjustment=float(mc_drift) / 100,
                                    return_paths=True,
                                )
                            st.session_state["mc_results"] = {
                                "metrics": mc_metrics, "percentiles": mc_percentiles,
                                "finals": mc_finals, "trajectories": mc_trajectories, "source": mc_source_name,
                                "strategies": tuple(mc_selected), "years": mc_years,
                                "paths": mc_paths, "method": mc_method, "capital": mc_capital,
                                "seed": mc_seed, "drift": mc_drift, "block": mc_block,
                                "sample": len(mc_returns),
                            }
                        except Exception as mc_error:
                            st.error(f"Monte Carlo Simulation failed: {mc_error}")

                    mc_saved = st.session_state.get("mc_results")
                    if mc_saved:
                        st.divider()
                        st.subheader("Monte Carlo — Results")
                        st.caption(
                            f"Fonte: {mc_saved['source']} · {mc_saved['years']} anni · "
                            f"{mc_saved['paths']:,} simulazioni · {mc_saved['method']} · "
                            f"{mc_saved['sample']} rendimenti storici. "
                            "Risultati riferiti alla configurazione dell'ultima esecuzione."
                        )
                        if mc_saved['source'] != mc_source_name or tuple(mc_selected) != mc_saved['strategies']:
                            st.warning("La selezione è cambiata: premi Run Monte Carlo Simulation per aggiornare i risultati.")
                        # Dark, understated per-column gradients consistent with the other
                        # Quant Portfolio Optimizer tables (no bright matplotlib palettes).
                        mc_green_cols = ["Median final (€)", "Mean final (€)",
                                         "P5 final (€)", "P95 final (€)"]
                        mc_red_cols = ["Probability of loss (%)", "VaR 95% (€)",
                                       "ES 95% (€)", "Daily VaR 95% (€)", "Daily ES 95% (€)", "Probability MDD ≤ -20% (%)"]

                        def _mc_dark_gradient(column, low_rgb, high_rgb):
                            numeric = pd.to_numeric(column, errors="coerce")
                            finite = numeric.replace([np.inf, -np.inf], np.nan).dropna()
                            if finite.empty:
                                return ["" for _ in column]
                            lo, hi = float(finite.min()), float(finite.max())
                            styles = []
                            for val in numeric:
                                if pd.isna(val) or not np.isfinite(val):
                                    styles.append("")
                                    continue
                                # Keep a visible, dark base and scale the saturation per metric.
                                t = (float(val) - lo) / (hi - lo) if hi > lo else 0.5
                                t = 0.12 + 0.88 * t
                                rgb = tuple(round(a + (b - a) * t)
                                            for a, b in zip(low_rgb, high_rgb))
                                styles.append(
                                    f"background-color: rgb({rgb[0]}, {rgb[1]}, {rgb[2]}); "
                                    "color: #f2f4f7; font-weight: 500;"
                                )
                            return styles

                        mc_display = mc_saved["metrics"].drop(columns=["Daily VaR 95% (%)", "Daily ES 95% (%)"], errors="ignore")
                        mc_styled = mc_display.style.format({
                            "Median final (€)": "€{:,.2f}", "Mean final (€)": "€{:,.2f}",
                            "P5 final (€)": "€{:,.2f}", "P95 final (€)": "€{:,.2f}",
                            "Probability of loss (%)": "{:.1f}%", "VaR 95% (€)": "€{:,.2f}",
                            "ES 95% (€)": "€{:,.2f}", "Probability MDD ≤ -20% (%)": "{:.1f}%",
                        })
                        for mc_col in mc_green_cols:
                            mc_styled = mc_styled.apply(
                                _mc_dark_gradient, subset=[mc_col], axis=0,
                                low_rgb=(18, 28, 25), high_rgb=(29, 111, 68),
                            )
                        for mc_col in mc_red_cols:
                            if mc_col not in mc_display:
                                continue
                            mc_styled = mc_styled.apply(
                                _mc_dark_gradient, subset=[mc_col], axis=0,
                                low_rgb=(28, 22, 26), high_rgb=(124, 38, 49),
                            )
                        st.dataframe(mc_styled, use_container_width=True)
                        st.caption("Il costo d’ingresso storico, se noto, è applicato una sola volta in proporzione al capitale. "
                                   "I costi successivi restano incorporati nei rendimenti netti del NAV. "
                                   "VaR 95%: perdita rispetto al capitale iniziale al 5° percentile. "
                                   "ES 95%: perdita media sulla massa esatta del 5%, con peso frazionario al confine. "
                                   "Le perdite sono riportate come zero se il corrispondente risultato è positivo. "
                                   "MDD: massimo drawdown all'interno di ciascuna traiettoria.")
                        st.caption("Daily VaR ed ES usano tutti gli shock giornalieri simulati su capitale fisso, "
                                   "senza il costo iniziale. Sono misure incondizionate. La VaR di orizzonte "
                                   "può essere zero anche con VaR giornaliera positiva, se il P5 terminale supera il capitale iniziale.")
                        mc_view = st.selectbox("Strategia da visualizzare", list(mc_saved["percentiles"]),
                                               key="mc_view_strategy")
                        mc_p = mc_saved["percentiles"][mc_view]
                        mc_show_paths = st.checkbox("Mostra tutte le traiettorie simulate", value=False,
                            key="mc_show_all_paths",
                            help="Mostra ogni percorso Monte Carlo come linea sottile e trasparente dietro il ventaglio. "
                                 "Per mantenere il grafico fluido, la visualizzazione campiona le sedute, "
                                 "ma i calcoli utilizzano tutte le osservazioni.")
                        mc_fig = go.Figure()
                        if mc_show_paths:
                            mc_paths_array = mc_saved.get("trajectories", {}).get(mc_view)
                            if mc_paths_array is None:
                                st.info("Riesegui la simulazione per visualizzare le singole traiettorie.")
                            else:
                                # One WebGL trace with NaN separators avoids thousands of traces.
                                import numpy as _mc_np
                                mc_stride = max(1, int(_mc_np.ceil((mc_paths_array.shape[1] - 1) / 300)))
                                mc_idx = _mc_np.unique(_mc_np.r_[_mc_np.arange(0, mc_paths_array.shape[1], mc_stride),
                                                                mc_paths_array.shape[1] - 1])
                                mc_sample = mc_paths_array[:, mc_idx]
                                mc_x = _mc_np.broadcast_to(mc_idx, mc_sample.shape)
                                mc_fig.add_trace(go.Scattergl(
                                    x=_mc_np.column_stack([mc_x, _mc_np.full((len(mc_x), 1), _mc_np.nan)]).ravel(),
                                    y=_mc_np.column_stack([mc_sample, _mc_np.full((len(mc_sample), 1), _mc_np.nan)]).ravel(),
                                    mode="lines", line=dict(color="rgba(125,190,235,0.10)", width=0.6),
                                    name=f"{len(mc_sample):,} simulazioni", hoverinfo="skip"))

                        mc_fig.add_trace(go.Scatter(x=mc_p.index, y=mc_p["P95"],
                            line=dict(width=0), name="95° percentile", hovertemplate="Seduta %{x}: €%{y:,.0f}<extra></extra>"))
                        mc_fig.add_trace(go.Scatter(x=mc_p.index, y=mc_p["P5"],
                            fill="tonexty", fillcolor="rgba(56,189,248,0.07)" if mc_show_paths else "rgba(56,189,248,0.12)",
                            line=dict(width=0), name="5°–95° percentile"))
                        mc_fig.add_trace(go.Scatter(x=mc_p.index, y=mc_p["P75"],
                            line=dict(width=0), name="75° percentile"))
                        mc_fig.add_trace(go.Scatter(x=mc_p.index, y=mc_p["P25"],
                            fill="tonexty", fillcolor="rgba(56,189,248,0.13)" if mc_show_paths else "rgba(56,189,248,0.22)",
                            line=dict(width=0), name="25°–75° percentile"))
                        mc_fig.add_trace(go.Scatter(x=mc_p.index, y=mc_p["Median"],
                            line=dict(color="#ffbf69", width=3), name="Mediana"))
                        mc_fig.add_hline(y=float(mc_saved["capital"]), line_dash="dash",
                            line_color="rgba(255,255,255,0.55)", annotation_text="Capitale iniziale")
                        mc_fig.update_layout(title=f"{mc_view} — ventaglio delle traiettorie simulate",
                            xaxis_title="Sedute future", yaxis_title="Valore portafoglio (€)",
                            template="plotly_dark", hovermode="x unified")
                        mc_chart_theme(mc_fig)
                        st.plotly_chart(mc_fig, use_container_width=True, key="mc_fan_chart")
                        mc_hist = go.Figure()
                        for mc_name in mc_saved["finals"].columns:
                            mc_hist.add_trace(go.Histogram(x=mc_saved["finals"][mc_name],
                                name=mc_name, opacity=0.55, nbinsx=55))
                        mc_hist.add_vline(x=float(mc_saved["capital"]), line_dash="dash",
                            line_color="white")
                        mc_hist.update_layout(title="Distribuzione dei valori finali",
                            xaxis_title="Valore finale (€)", yaxis_title="Numero di scenari",
                            barmode="overlay", template="plotly_dark")
                        mc_chart_theme(mc_hist)
                        st.plotly_chart(mc_hist, use_container_width=True, key="mc_distribution")
                        st.download_button("Download Monte Carlo Metrics (CSV)",
                            mc_saved["metrics"].to_csv().encode("utf-8"),
                            file_name="monte_carlo_metrics.csv", mime="text/csv", key="mc_download_metrics")
                        st.download_button("Download Terminal Values (CSV)",
                            mc_saved["finals"].to_csv(index=False).encode("utf-8"),
                            file_name="monte_carlo_terminal_values.csv", mime="text/csv", key="mc_download_finals")
                        st.info("Le simulazioni ripetono o parametrizzano la distribuzione osservata nel campione: "
                                "non modellano automaticamente cambiamenti strutturali, fiscalità, ordini futuri "
                                "o la riottimizzazione futura dei portafogli.")


                    st.divider()
                    st.subheader("Monte Carlo — Robustness & Method Comparison")
                    st.caption(
                        "Confronta gli stessi portafogli su campioni storici differenti e con tre metodi: "
                        "Block bootstrap, IID bootstrap e normale multivariata. "
                        "Questa analisi non cambia le simulazioni principali."
                    )
                    with st.container(key="kangemi_controls_mc_robustness"):
                        rb1, rb2, rb3 = st.columns(3)
                        with rb1:
                            mc_rb_paths = st.selectbox("Simulazioni per combinazione", [300, 500, 1000], index=1,
                                key="mc_rb_paths", help="Numero di scenari per ogni coppia campione/metodo. "
                                "Più scenari riducono il rumore Monte Carlo, ma aumentano i tempi di calcolo.")
                        with rb2:
                            mc_rb_min = st.selectbox("Minimo sedute per sottocampione", [60, 100, 126, 252], index=1,
                                key="mc_rb_min", help="I sottocampioni troppo corti sono esclusi. "
                                "Con un anno di storico, le stime delle code restano comunque fragili.")
                        with rb3:
                            mc_rb_seed = st.number_input("Seed del confronto", min_value=0, max_value=1000000,
                                value=42, step=1, key="mc_rb_seed", help="Rende replicabile il confronto statistico.")
                        st.caption("Campioni: intero periodo, prima metà, seconda metà e ultimo 75% "
                                   "(quando contengono abbastanza osservazioni). Sono parzialmente sovrapposti: "
                                   "non costituiscono test indipendenti né una validazione walk-forward.")
                    if st.button("Run Robustness Comparison", type="primary", key="mc_rb_run",
                                 disabled=not mc_selected):
                        st.session_state.pop("mc_rb_results", None)
                        try:
                            mc_rb_returns = mc_aligned_returns({name: mc_available[name] for name in mc_selected})
                            n_rb = len(mc_rb_returns)
                            candidate_samples = {
                                "Intero periodo": mc_rb_returns,
                                "Prima metà": mc_rb_returns.iloc[:n_rb // 2],
                                "Seconda metà": mc_rb_returns.iloc[n_rb // 2:],
                                "Ultimo 75%": mc_rb_returns.iloc[n_rb // 4:],
                            }
                            samples = {k: v for k, v in candidate_samples.items()
                                       if len(v) >= max(40, int(mc_rb_min))}
                            methods = ["Block bootstrap", "IID bootstrap", "Multivariate Gaussian"]
                            rows = []
                            with st.spinner(f"Confronto di {len(samples) * len(methods)} configurazioni in corso..."):
                                for sample_name, sample_returns in samples.items():
                                    for method_idx, method_name in enumerate(methods):
                                        m, _, _ = mc_simulate(
                                            sample_returns, years=int(mc_years), n_paths=int(mc_rb_paths),
                                            initial_capital=float(mc_capital), method=method_name,
                                            block_size=int(mc_block),
                                            seed=int(mc_rb_seed) + method_idx,
                                            annual_drift_adjustment=float(mc_drift) / 100,
                                            return_paths=False,
                                        )
                                        for strategy_name, vals in m.iterrows():
                                            rows.append({
                                                "Strategy": strategy_name, "Sample": sample_name,
                                                "Method": method_name, "Observations": len(sample_returns),
                                                "Start": sample_returns.index[0].strftime("%Y-%m-%d"),
                                                "End": sample_returns.index[-1].strftime("%Y-%m-%d"),
                                                **vals.to_dict(),
                                            })
                            st.session_state["mc_rb_results"] = {
                                "table": pd.DataFrame(rows), "source": mc_source_name,
                                "strategies": tuple(mc_selected), "years": int(mc_years),
                                "capital": float(mc_capital), "drift": float(mc_drift),
                                "block": int(mc_block), "paths": int(mc_rb_paths),
                                "min_obs": int(mc_rb_min), "seed": int(mc_rb_seed),
                            }
                        except Exception as rb_error:
                            st.error(f"Monte Carlo robustness comparison failed: {rb_error}")

                    mc_rb_saved = st.session_state.get("mc_rb_results")
                    if mc_rb_saved:
                        rb_table = mc_rb_saved["table"]
                        if (mc_rb_saved["source"] != mc_source_name or
                                mc_rb_saved["strategies"] != tuple(mc_selected) or
                                mc_rb_saved["years"] != int(mc_years) or
                                mc_rb_saved["capital"] != float(mc_capital) or
                                mc_rb_saved["drift"] != float(mc_drift) or
                                mc_rb_saved["block"] != int(mc_block) or
                                mc_rb_saved["paths"] != int(mc_rb_paths) or
                                mc_rb_saved["min_obs"] != int(mc_rb_min) or
                                mc_rb_saved["seed"] != int(mc_rb_seed)):
                            st.warning("I parametri sono cambiati: riesegui Run Robustness Comparison per aggiornare la tabella.")
                        st.caption(f"{len(rb_table)} risultati · "
                                   f"{rb_table['Sample'].nunique()} campioni · "
                                   f"{rb_table['Method'].nunique()} metodi · "
                                   f"{mc_rb_saved['paths']} scenari per combinazione.")
                        rb_strategy = st.selectbox("Strategia per il confronto", rb_table["Strategy"].unique(),
                            key="mc_rb_view_strategy")
                        rb_metric_options = ["Median final (€)", "Probability of loss (%)",
                                             "VaR 95% (€)", "ES 95% (€)", "Daily VaR 95% (€)", "Daily ES 95% (€)",
                                             "Probability MDD ≤ -20% (%)"]
                        rb_metric_options = [metric for metric in rb_metric_options if metric in rb_table]
                        rb_metric = st.selectbox("Metrica da confrontare", rb_metric_options,
                            key="mc_rb_metric")
                        rb_view = rb_table.loc[rb_table["Strategy"] == rb_strategy]
                        rb_pivot = rb_view.pivot(index="Sample", columns="Method", values=rb_metric)
                        rb_order = [x for x in ["Intero periodo", "Prima metà", "Seconda metà", "Ultimo 75%"]
                                    if x in rb_pivot.index]
                        rb_pivot = rb_pivot.reindex(rb_order)
                        rb_fig = go.Figure()
                        for rb_method in rb_pivot.columns:
                            rb_fig.add_trace(go.Bar(name=rb_method, x=rb_pivot.index,
                                                    y=rb_pivot[rb_method]))
                        rb_fig.update_layout(title=f"{rb_strategy} — {rb_metric}",
                            xaxis_title="Campione storico", yaxis_title=rb_metric,
                            barmode="group", template="plotly_dark")
                        mc_chart_theme(rb_fig)
                        st.plotly_chart(rb_fig, use_container_width=True, key="mc_rb_chart")
                        st.dataframe(rb_pivot.style.format("{:,.2f}"), use_container_width=True)
                        st.caption("La differenza tra campioni misura la sensibilità al periodo storico; "
                                   "la differenza tra metodi misura la sensibilità alle ipotesi distributive. "
                                   "Con pochi rendimenti, VaR, ES e probabilità di drawdown possono cambiare molto.")
                        st.download_button("Download Monte Carlo Robustness (CSV)",
                            rb_table.to_csv(index=False).encode("utf-8"),
                            file_name="monte_carlo_robustness_comparison.csv",
                            mime="text/csv", key="mc_rb_download")


with saved_experiments_tab:

    st.header("Saved Experiments")

    st.caption(
        "Open previously saved quantitative experiments and review the complete "
        "snapshot: Asset Selection, Portfolio Parameters, Portfolio Optimization, "
        "Factor Models and Backtesting."
    )

    saved_experiments_page = list_saved_experiments()

    if not saved_experiments_page:
        st.info(
            "No saved experiments yet. Run the analyses and use "
            "**Save Experiment** in the sidebar."
        )

    else:
        experiment_options = {
            (
                f"{item['Name']} · "
                f"{item['Saved At'][:19].replace('T', ' ')} · "
                f"{item['Assets']} assets"
            ): item
            for item in saved_experiments_page
        }

        selected_experiment_label = st.selectbox(
            "Open experiment",
            options=list(experiment_options.keys()),
            key="saved_experiment_selector",
        )

        selected_experiment = experiment_options[
            selected_experiment_label
        ]

        action_col1, action_col2 = st.columns([1, 4])

        with action_col1:
            if st.button(
                "Delete Experiment",
                key=f"delete_{selected_experiment['ID']}",
                use_container_width=True,
            ):
                try:
                    Path(selected_experiment["_path"]).unlink(missing_ok=True)
                    st.success("Experiment deleted.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Delete failed: {e}")

        with action_col2:
            st.caption(
                "The saved snapshot is immutable: opening it does not overwrite "
                "the current live analysis."
            )

        try:
            saved_payload = load_saved_experiment(
                selected_experiment["_path"]
            )
            render_saved_experiment(saved_payload)

        except Exception as e:
            st.error(
                f"Could not open the saved experiment: {e}"
            )

        st.divider()
        st.subheader("Experiment Archive") 

        archive_df = pd.DataFrame(
            [
                {
                    "Name": item["Name"],
                    "Saved At": item["Saved At"][:19].replace("T", " "),
                    "Market": item["Market"],
                    "Selection": item["Selection"],
                    "Assets": item["Assets"],
                    "Optimization": item["Optimization"],
                    "Factor Models": item["Factor Models"],
                    "Standard BT": item["Standard BT"],
                    "Fixed BT": item["Fixed BT"],
                }
                for item in saved_experiments_page
            ]
        )

        st.dataframe(
            archive_df,
            use_container_width=True,
            hide_index=True,
        )


# =========================================================
# VOLATILITY ANALYTICS & FORECASTING (ISOLATED SECTION)
# =========================================================
if volatility_tab.open:
    with volatility_tab:
        from src.volatility_analytics_ui import render_volatility

        st.header("Volatility Analytics & Forecasting")
        style_backtest_analysis_tabs()
        with st.container(key="backtest_analysis_tabs_volatility"):
            portfolio_vol_tab, asset_vol_tab = st.tabs(
                ["Portfolio Volatility", "Asset Volatility"], key="volatility_view", on_change="rerun",
            )
        if portfolio_vol_tab.open:
            with portfolio_vol_tab:
                render_volatility(True, st.session_state, tickers, current_market_instruments, colored_metric)
        if asset_vol_tab.open:
            with asset_vol_tab:
                screening = st.session_state.get("screening_results") or {}
                default_assets = tickers or (st.session_state.get("quant_selected_tickers", [])
                                              if screening.get("market") == market else [])
                volatility_catalog = current_market_instruments
                if effective_selection:
                    manual = pd.DataFrame(effective_selection["assets"])[["ticker", "name"]]
                    volatility_catalog = pd.concat([volatility_catalog, manual]).drop_duplicates("ticker")
                render_volatility(False, st.session_state, default_assets, volatility_catalog, colored_metric)


if ml_tab.open:
    with ml_tab:
        from src.ml_research_ui import render_ml_research

        st.header("ML Return Forecasting")
        render_ml_research(tickers, market, risk_free_rate, max_weight, capital,
                           style_backtest_analysis_tabs, prepare_portfolio_table, display_portfolio_table)



if trading_signals_tab.open:
    with trading_signals_tab:
        render_trading_signals(colored_metric)


if vix_tab.open:
    with vix_tab:
        from src.vix_ui import render_vix

        render_vix(colored_metric)


if time_series_tab.open:
    with time_series_tab:
        from src.time_series_ui import render_time_series_portfolio

        render_time_series_portfolio(
            current_market_instruments, market, tickers if portfolio_settings() else st.session_state.quant_selected_tickers,
            colored_metric, style_portfolio_table, get_company_name,
        )
