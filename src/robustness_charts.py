"""Interactive views of the saved, independent rolling backtests."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.colors import qualitative

from src.backtest import calculate_drawdown
from src.benchmarks import matched_portfolio_metrics

MODEL_COLORS = {
    "Maximum Sharpe": "#636EFA", "CAPM": "#EF553B", "FF3": "#00CC96",
    "FF5": "#AB63FA", "FF3 Factor Cov": "#00BFA5", "FF5 Factor Cov": "#FFD166",
    "Minimum Volatility": "#FFA15A", "Risk Parity": "#19D3F3", "HRP": "#FF6692",
    "Equal Weight": "#B6E880", "Benchmark": "#A0A9B8",
}
DASHES = ("solid", "dash", "dot", "dashdot", "longdash", "longdashdot")


def robustness_colors(models):
    return {model: MODEL_COLORS.get(model, qualitative.Dark24[i % len(qualitative.Dark24)])
            for i, model in enumerate(models)}


def color_model_table(table, colors):
    """Apply the chart palette to model labels in tables."""
    return table.style.map(lambda model: f"color: {colors.get(model, 'inherit')}", subset=["Model"])


def window_nav(info, window, end, basis, models):
    portfolios = info.get("portfolio_nav", {}).get(window, {})
    benchmarks = info.get("benchmark_nav", {}).get(window, {})
    column = "Gross Portfolio Value" if basis == "Gross" else "Portfolio Value"
    frames = {}
    for model in models:
        if model in portfolios and column in portfolios[model]:
            frame = portfolios[model][[column]].rename(columns={column: "Portfolio Value"}).copy()
        elif model in benchmarks:
            frame = benchmarks[model].to_frame("Portfolio Value")
        else:
            continue
        frame = frame.sort_index()
        valid = np.isfinite(frame["Portfolio Value"]) & frame["Portfolio Value"].gt(0)
        dates = frame.index
        oos = frame.loc[(dates >= pd.Timestamp(window)) & (dates <= pd.Timestamp(end)) & valid].copy()
        if len(oos) >= 2:
            if oos.index[0] != frame.index[0]:
                oos.attrs.pop("initial_capital", None)
            frames[model] = oos
    return frames


def window_paths(frames):
    """Align the plots and retain the opening capital convention for drawdown."""
    common = pd.concat({model: frame["Portfolio Value"] for model, frame in frames.items()},
                       axis=1, join="inner").sort_index()
    drawdowns = {}
    for model, frame in frames.items():
        aligned = frame.loc[common.index].copy()
        if not common.empty and common.index[0] != frame.index[0]:
            aligned.attrs.pop("initial_capital", None)
        drawdowns[model] = calculate_drawdown(aligned)
    return common, pd.DataFrame(drawdowns)


def return_baseline(frame, first_date):
    """Use the same opening value as the matched-session metrics."""
    if first_date == frame.index[0] and "initial_capital" in frame.attrs:
        return float(frame.attrs["initial_capital"])
    return frame.at[first_date, "Portfolio Value"]


def saved_initial_capital(info):
    if "initial_capital" in info:
        return float(info["initial_capital"])
    for portfolios in info.get("portfolio_nav", {}).values():
        for frame in portfolios.values():
            if "initial_capital" in frame.attrs:
                return float(frame.attrs["initial_capital"])
    for benchmarks in info.get("benchmark_nav", {}).values():
        for values in benchmarks.values():
            if not values.empty:
                return float(values.iloc[0])
    return None


def add_capital_reference(figure, capital, symbol, currency):
    if capital is not None:
        figure.add_hline(y=capital, line_dash="dash", line_color="gray",
                         annotation_text=f"Initial capital · {symbol}{capital:,.2f} {currency}")

def has_overlapping_windows(bounds):
    return any(start <= prior_end for (_, prior_end), (start, _) in zip(bounds, bounds[1:]))


def draw_chart(figure, key, x_title, y_title, number_format, *, date_axis=False, tick_prefix=""):
    figure.update_layout(xaxis_title=x_title, yaxis_title=y_title, legend_title="Series", hovermode="x unified")
    figure.update_yaxes(tickformat=number_format, tickprefix=tick_prefix)
    if date_axis:
        figure.update_xaxes(type="date", hoverformat="%Y-%m-%d")
    st.plotly_chart(figure, width="stretch", key=key)


def render_oos_charts(results, info, models, reference, basis, names, colors):
    st.subheader("Out-of-sample charts")
    st.caption("Compare historical results across test periods. Historical robustness does not guarantee future performance.")
    rows = results.loc[results["Model"].isin([*models, reference])]
    windows = dict(rows[["OOS Start", "OOS End"]].drop_duplicates()
                   .sort_values("OOS Start").itertuples(index=False, name=None))
    if not windows:
        st.info("No completed backtests are available for the charts. See Diagnostics.")
        return
    if has_overlapping_windows(list(windows.items())):
        st.warning("Some OOS test windows overlap. Results from overlapping periods are not independent observations.")

    prefix = "Net " if basis == "Net" else ""
    nav = {start: window_nav(info, start, end, basis, rows.loc[rows["OOS Start"].eq(start), "Model"])
           for start, end in windows.items()}
    metadata = info.get("window_dates", {})
    labels = {start: f"{start} to {end}" for start, end in windows.items()}
    currency = info.get("currency") or ("USD" if info.get("market") == "USA" else "EUR")
    symbol = {"EUR": "€", "USD": "$"}.get(currency, "")
    capital_title = f"Portfolio value ({currency})"
    capital = saved_initial_capital(info)
    completed_models = [model for model in models if rows["Model"].eq(model).any()]

    st.markdown("**Portfolio growth and drawdown by window**")
    window = st.selectbox("OOS window", list(windows), format_func=labels.__getitem__, key="rb_oos_window")
    dates = metadata.get(window, {})
    window_rows = rows.loc[rows["OOS Start"].eq(window)].set_index("Model")
    if dates:
        st.caption(f"Initial training history {dates['Training Start']} to {dates['Training End']} · "
                   f"Scheduled test sessions {dates['Test Start']} to {dates['Test End']}.")
    else:
        st.caption("Initial training start is unavailable in this saved run. Training dates recorded by the models "
                   "are shown in Completed Windows.")
    available = nav[window]
    missing = [names[model] for model in [*models, reference] if model not in available]
    if missing:
        st.info("Fewer than two usable OOS marks or no saved series for " + ", ".join(missing) + ". See Diagnostics.")
    selected = st.multiselect("Strategies in both charts", completed_models, default=completed_models,
                              key="rb_oos_models")
    frames = {model: available[model] for model in [*selected, reference] if model in available}
    if frames:
        growth, drawdown = window_paths(frames)
        if len(growth) < 2:
            st.info("The selected series share fewer than two OOS sessions. Select fewer strategies or another window.")
        else:
            st.caption(f"Shared OOS marks {growth.index[0]:%Y-%m-%d} to {growth.index[-1]:%Y-%m-%d} "
                       f"· {len(growth)} sessions · {basis.lower()} returns. "
                       "The dashed line shows starting capital before costs. The first observed net value "
                       "includes any entry cost charged on that session.")
            baseline = {model: return_baseline(frame, growth.index[0]) for model, frame in frames.items()}
            for data, key, title, fmt in ((growth, "growth", capital_title, ",.2f"),
                                          (drawdown, "drawdown", "Drawdown", ".2%")):
                figure = go.Figure()
                for model in frames:
                    hover = "%{y:.2%}"
                    if key == "growth":
                        hover = symbol + "%{y:,.2f} · %{customdata:+.2%} cumulative"
                    figure.add_scatter(x=data.index, y=data[model], name=names[model], mode="lines",
                                       line=dict(color=colors[model], dash="dot" if model == reference else "solid"),
                                       customdata=data[model] / baseline[model] - 1 if key == "growth" else None,
                                       hovertemplate=hover)
                if key == "growth":
                    add_capital_reference(figure, capital, symbol, currency)
                else:
                    st.markdown("**Drawdown**")
                    st.caption("Loss from the running peak, including entry costs when the opening session is shared.")
                draw_chart(figure, f"rb_oos_{key}", "Date", title, fmt, date_axis=True,
                           tick_prefix=symbol if key == "growth" else "")

            with st.expander("Reconcile charts with backtest metrics"):
                st.caption("Cumulative return uses starting capital when the opening session is shared. "
                           "When shared coverage starts later, it uses the first shared value. "
                           "Full-window metrics use each backtest’s original dates.")
                checks = []
                for model, frame in frames.items():
                    matched = matched_portfolio_metrics(frame, growth.index, info["risk_free_rate"])
                    checks.append({"Model": names[model], "Chart cumulative return": growth[model].iloc[-1] / baseline[model] - 1,
                                   "Shared total return": matched["Total Return"],
                                   "Full total return": window_rows.at[model, prefix + "Total Return"],
                                   "Chart max drawdown": drawdown[model].min(),
                                   "Full max drawdown": window_rows.at[model, prefix + "Max Drawdown"]})
                table = pd.DataFrame(checks)
                st.dataframe(color_model_table(table, {names[m]: colors[m] for m in frames}).format(
                    {col: "{:.2%}" for col in table if col != "Model"}, na_rep="—"), hide_index=True)
    else:
        st.info("Select a strategy with a saved OOS series or choose another window.")

    st.caption(f"{basis} results on each run’s original dates. CAGR is the compounded annualized return. "
               "The dates on the x-axis show the scheduled test windows. Missing bars indicate unavailable results.")
    for metric, title, fmt in (("CAGR", "Annualized return (CAGR)", ".2%"), ("Sharpe Ratio", "Sharpe ratio", ".2f")):
        figure = go.Figure()
        for model in [*models, reference]:
            metrics = rows.loc[rows["Model"].eq(model)].sort_values("OOS Start")
            values = []
            for _, row in metrics.iterrows():
                value = row.get(prefix + metric, np.nan)
                frame = nav[row["OOS Start"]].get(model)
                if metric == "CAGR" and pd.isna(value) and frame is not None:
                    value = matched_portfolio_metrics(frame, frame.index, info["risk_free_rate"])[metric]
                values.append(value)
            if pd.Series(values, dtype=float).notna().any():
                figure.add_bar(x=metrics["OOS Start"].map(labels), y=values, name=names[model],
                               marker_color=colors[model], hovertemplate="%{y:" + fmt + "}")
        st.markdown(f"**{title}**")
        if figure.data:
            figure.update_layout(barmode="group")
            figure.update_xaxes(categoryorder="array", categoryarray=list(labels.values()), tickangle=-35)
            draw_chart(figure, f"rb_oos_{metric}", "Scheduled OOS window", title, fmt)
        else:
            st.info("This metric is unavailable for the saved run.")

    with st.expander("Compare relative paths across windows"):
        st.caption("Each path shows observed capital in the saved backtest currency. Session 1 can represent "
                   "a different calendar date for each window. Shorter paths stop at their last available session.")
        strategy = st.selectbox("Strategy", [*completed_models, reference], format_func=names.__getitem__,
                                key="rb_oos_relative")
        figure = go.Figure()
        for i, (start, frames) in enumerate(nav.items()):
            if strategy not in frames:
                continue
            values = frames[strategy]["Portfolio Value"]
            figure.add_scatter(x=np.arange(1, len(values) + 1), y=values, mode="lines",
                               name=labels[start], customdata=values.index.strftime("%Y-%m-%d"),
                               line=dict(color=qualitative.Dark24[i % len(qualitative.Dark24)],
                                         dash=DASHES[(i // len(qualitative.Dark24)) % len(DASHES)]),
                               hovertemplate="%{customdata} · " + symbol + "%{y:,.2f}")
        if len(figure.data) < 2:
            st.info("At least two windows with usable OOS series are needed for this strategy.")
        else:
            if len(figure.data) < len(windows):
                st.caption(f"Showing {len(figure.data)} of {len(windows)} windows with usable OOS series.")
            add_capital_reference(figure, capital, symbol, currency)
            draw_chart(figure, "rb_oos_relative_paths", "OOS session number", capital_title, ",.2f", tick_prefix=symbol)
