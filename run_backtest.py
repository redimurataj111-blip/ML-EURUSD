"""
Backtest runner for the EUR/USD quant system (and other pairs).

═══════════════════════════════════════════════════════════════════════════════
DEFAULT EVALUATION WINDOW:  3 years in-sample  +  1 year out-of-sample
═══════════════════════════════════════════════════════════════════════════════

At 15-min bars (≈ 17,500 bars/year):
    IS  window : 52,500 bars  ≈ 3 years
    OOS window : 17,500 bars  ≈ 1 year
    Total      : 70,000 bars  ≈ 4 years

Override with --is-years / --oos-years, or supply custom
--rolling-train-window / --rolling-refit-every.

═══════════════════════════════════════════════════════════════════════════════
STATISTICS PRODUCED  (for IS and OOS windows separately)
═══════════════════════════════════════════════════════════════════════════════
  Trade counts        : n, wins, losses, avg hold
  Streaks             : max consecutive wins / losses
  Return metrics      : total PnL, CAGR, avg return, avg pips, expectancy
  Risk-adjusted       : Sharpe (annualised), Sortino, Calmar
  Drawdown            : max DD %, max DD duration, recovery factor
  Tail risk           : VaR 95/99%, CVaR 95/99% (Expected Shortfall)
  Distribution        : 5th / 25th / 50th / 75th / 95th percentiles
  MAE / MFE           : avg max adverse / favourable excursion per trade
  Statistical test    : one-sample t-test (H0: mean=0), p-value, Z-score
  Kelly criterion     : full Kelly f, half-Kelly suggestion
  Regime breakdown    : win rate + PF per HMM state (S1/S2/S3)
  Monthly PnL table   : calendar-month returns with bar chart

Examples:
    python run_backtest.py --no-level2                    # 3yr IS + 1yr OOS
    python run_backtest.py --no-level2 --is-years 2 --oos-years 1
    python run_backtest.py --no-level2 --signal-mode simple
    python run_backtest.py --no-level2 \\
        --hmm-n-restarts 3 --nn-n-estimators 50 --nn-max-iter 100  # smoke-test
"""

import argparse
import os
import warnings
from pathlib import Path
from typing import Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", message="The optimal value found for dimension 0 of parameter")
warnings.filterwarnings("ignore", message="The optimal value found for dimension 1 of parameter")
warnings.filterwarnings("ignore", message="Stochastic Optimizer: Maximum iterations")
# NOTE: no blanket UserWarning filter — keeps [Pipeline] Refit N failed visible

from pipeline import TradingPipeline
from config import (CFG, CFG_OPTIMISED_FULL,
                    AdaptiveGateConfig, Level2Config,
                    EnsembleConfig, MIConfig, HMMConfig, QLearningConfig,
                    EURUSD_ROLLING_PARAMS)
from data_loader import (
    load_from_csv, load_from_live, load_from_questdb, load_eurusd_data,
)

BARS_PER_YEAR_15M = 17_500
IS_YEARS_DEFAULT  = 3
OOS_YEARS_DEFAULT = 1
IS_FRACTION       = 0.70   # 70% IS
OOS_FRACTION      = 0.30   # 30% OOS


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def _create_sample_data(n_rows: int) -> pd.DataFrame:
    dates = pd.date_range(start="2020-01-01", periods=n_rows, freq="15min")
    close = 1.0750 + np.cumsum(np.random.randn(n_rows) * 0.0005)
    return pd.DataFrame({
        "open":   close + np.random.randn(n_rows) * 0.0003,
        "high":   close + np.abs(np.random.randn(n_rows) * 0.0005),
        "low":    close - np.abs(np.random.randn(n_rows) * 0.0005),
        "close":  close,
        "volume": np.random.randint(1000, 100_000, n_rows),
    }, index=dates).sort_index()


def _load_data(source, pair, interval, period, csv_path, csv_dir):
    if source == "csv" and csv_path:
        full_path = csv_path if csv_dir is None else os.path.join(csv_dir, csv_path)
        import csv as _csv_mod
        with open(full_path, encoding="utf-8", errors="replace") as _fh:
            _sample = _fh.read(4096)
        probe = _sample.splitlines()[0] if _sample else ""
        has_header = any(c in probe.lower()
                         for c in ("open","close","high","low","date","time"))
        try:
            _dialect = _csv_mod.Sniffer().sniff(_sample, delimiters="\t,;|")
            _sep = _dialect.delimiter
        except _csv_mod.Error:
            _sep = "\t" if "\t" in probe else ","
        print(f"[data] detected separator: {repr(_sep)}")
        if not has_header:
            df = pd.read_csv(
                full_path, sep=_sep, header=None,
                names=["datetime","open","high","low","close","volume"],
                parse_dates=["datetime"],
                date_format="%Y-%m-%d %H:%M",
                index_col="datetime",
            )
        else:
            df = load_from_csv(csv_path, csv_dir=csv_dir)
        for _col in ["open","high","low","close","volume"]:
            if _col in df.columns:
                df[_col] = pd.to_numeric(df[_col], errors="coerce")
        _n_nan = df["close"].isna().sum()
        if _n_nan > 0:
            print(f"[data] dropping {_n_nan} rows with NaN close")
            df = df.dropna(subset=["open","high","low","close"])
        return df
    if source == "live":
        return load_from_live(ticker=pair, period=period, interval=interval)
    if source == "questdb":
        return load_from_questdb()
    try:
        return load_eurusd_data(source="csv",
                                csv_path=csv_path or "EURUSD15.csv",
                                csv_dir=csv_dir)
    except Exception as e_csv:
        print(f"[auto-load] CSV failed ({e_csv}), trying QuestDB ...")
    try:
        return load_eurusd_data(source="questdb")
    except Exception as e_qdb:
        print(f"[auto-load] QuestDB failed ({e_qdb}), using synthetic data")
        return _create_sample_data(BARS_PER_YEAR_15M * 4)


# ─────────────────────────────────────────────────────────────────────────────
# STATISTICAL HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _safe(v, fmt=".4f"):
    if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
        return "n/a"
    return format(v, fmt)


def compute_equity_curve(trade_df: pd.DataFrame) -> pd.Series:
    if len(trade_df) == 0:
        return pd.Series([1.0])
    lr = trade_df["log_return_net"].values
    return pd.Series(np.exp(np.concatenate([[0.0], np.cumsum(lr)])))


def compute_drawdown_series(equity: pd.Series) -> pd.Series:
    peak = equity.cummax()
    return (equity - peak) / peak


def compute_max_drawdown(equity: pd.Series) -> Tuple[float, int]:
    dd = compute_drawdown_series(equity)
    max_dd = float(dd.min())
    in_dd = (dd < 0).values
    max_dur = dur = 0
    for v in in_dd:
        dur = dur + 1 if v else 0
        max_dur = max(max_dur, dur)
    return max_dd, max_dur


def compute_annualised_sharpe(returns: np.ndarray, avg_hold_bars: float,
                               bars_per_year: int = BARS_PER_YEAR_15M,
                               entry_bars: Optional[np.ndarray] = None,
                               exit_bars: Optional[np.ndarray] = None,
                               n_total_bars: Optional[int] = None) -> float:
    """
    CRO FIX §8: Compute annualised Sharpe on a continuous bar-by-bar equity curve.

    When entry_bars/exit_bars/n_total_bars are supplied, builds a mark-to-market
    bar series, resamples to daily returns, and returns mean/std * sqrt(252).
    Falls back to the trade-level approximation for legacy callers.
    """
    if len(returns) < 4 or np.std(returns) < 1e-12:
        return float("nan")

    if (entry_bars is not None and exit_bars is not None
            and n_total_bars is not None and n_total_bars > 1):
        bar_ret = np.zeros(n_total_bars)
        for r, eb, xb in zip(returns, entry_bars, exit_bars):
            hold = max(int(xb) - int(eb), 1)
            bar_contrib = float(r) / hold
            lo = int(eb)
            hi = min(int(xb), n_total_bars)
            if lo < hi:
                bar_ret[lo:hi] += bar_contrib

        bars_per_day = max(bars_per_year // 252, 1)
        n_days = n_total_bars // bars_per_day
        if n_days >= 4:
            daily_ret = bar_ret[:n_days * bars_per_day].reshape(n_days, bars_per_day).sum(axis=1)
            mu  = float(np.mean(daily_ret))
            sig = float(np.std(daily_ret, ddof=1))
            if sig >= 1e-12:
                return float(mu / sig * np.sqrt(252))

    # Legacy fallback
    if avg_hold_bars <= 0:
        return float("nan")
    trades_per_year = bars_per_year / max(avg_hold_bars, 1.0)
    return float(np.mean(returns) / np.std(returns, ddof=1) * np.sqrt(trades_per_year))


def compute_sortino(returns: np.ndarray, avg_hold_bars: float,
                    bars_per_year: int = BARS_PER_YEAR_15M) -> float:
    downside = returns[returns < 0]
    if len(downside) < 2 or np.std(downside) < 1e-12 or avg_hold_bars <= 0:
        return float("nan")
    trades_per_year = bars_per_year / max(avg_hold_bars, 1.0)
    return float(np.mean(returns) / np.std(downside, ddof=1) * np.sqrt(trades_per_year))


def compute_cagr(equity_end: float, n_trades: int, avg_hold_bars: float,
                  bars_per_year: int = BARS_PER_YEAR_15M) -> float:
    years = n_trades * avg_hold_bars / bars_per_year
    if years <= 0:
        return float("nan")
    return float(equity_end ** (1.0 / years) - 1.0)


def compute_calmar(cagr: float, max_dd: float) -> float:
    return cagr / abs(max_dd) if max_dd < 0 and not np.isnan(max_dd) else float("nan")


def compute_var_cvar(returns: np.ndarray, confidence: float = 0.95) -> Tuple[float, float]:
    if len(returns) < 10:
        return float("nan"), float("nan")
    threshold = np.percentile(returns, (1 - confidence) * 100)
    tail = returns[returns <= threshold]
    cvar = float(tail.mean()) if len(tail) > 0 else threshold
    return float(threshold), cvar


def compute_consecutive_streaks(wins: np.ndarray) -> Tuple[int, int]:
    max_w = max_l = cur_w = cur_l = 0
    for w in wins:
        if w:
            cur_w += 1; cur_l = 0
        else:
            cur_l += 1; cur_w = 0
        max_w = max(max_w, cur_w)
        max_l = max(max_l, cur_l)
    return int(max_w), int(max_l)


def compute_kelly(win_rate: float, avg_win: float, avg_loss: float) -> float:
    if (avg_loss == 0 or np.isnan(avg_win) or np.isnan(avg_loss)
            or abs(avg_loss) < 1e-12):
        return float("nan")
    b = abs(avg_win / avg_loss)
    return float(win_rate - (1 - win_rate) / b)


def compute_mae_mfe(trade_df: pd.DataFrame,
                    close_arr: np.ndarray) -> Tuple[float, float]:
    if len(trade_df) == 0 or len(close_arr) == 0:
        return float("nan"), float("nan")
    maes, mfes = [], []
    for _, row in trade_df.iterrows():
        e = int(row["entry_bar"]); x = int(row["exit_bar"])
        if e >= len(close_arr) or x > len(close_arr):
            continue
        window = close_arr[e:x+1]
        if len(window) < 2:
            continue
        entry_px = float(row["entry_price"])
        maes.append((entry_px - window.min()) / entry_px * 10_000)
        mfes.append((window.max() - entry_px) / entry_px * 10_000)
    return (float(np.mean(maes)) if maes else float("nan"),
            float(np.mean(mfes)) if mfes else float("nan"))


def compute_monthly_pnl(trade_df: pd.DataFrame,
                         date_index: pd.DatetimeIndex) -> pd.Series:
    if len(trade_df) == 0 or not hasattr(date_index, "year"):
        return pd.Series(dtype=float)
    df = trade_df.copy()
    try:
        df["entry_date"] = date_index[
            df["entry_bar"].clip(0, len(date_index) - 1).astype(int)
        ]
        df["month"] = df["entry_date"].dt.to_period("M")
        monthly = df.groupby("month")["log_return_net"].sum()
        return (np.exp(monthly) - 1) * 100
    except Exception:
        return pd.Series(dtype=float)


def compute_regime_stats(trade_df: pd.DataFrame,
                          results_dict: dict) -> dict:
    if len(trade_df) == 0:
        return {}
    reg_arr = results_dict.get("regime")
    if reg_arr is None:
        return {}
    out = {}
    for rid, label in [(0,"S1_calm"), (1,"S2_trans"), (2,"S3_danger")]:
        mask = []
        for _, row in trade_df.iterrows():
            eb = int(row["entry_bar"])
            mask.append(int(reg_arr.iloc[eb]) == rid
                        if eb < len(reg_arr) else False)
        sub = trade_df[mask]
        if len(sub) == 0:
            out[label] = {"n": 0}
            continue
        col = "log_return_net" if "log_return_net" in sub.columns else "log_return"
        w = sub[col] > 0
        out[label] = {
            "n":          len(sub),
            "win_rate":   float(w.mean()),
            "pf":         float(sub.loc[w,col].sum() /
                               (abs(sub.loc[~w,col].sum()) or 1e-9)),
            "avg_return": float(sub[col].mean()),
        }
    return out


def ttest_returns(returns: np.ndarray) -> Tuple[float, float]:
    if len(returns) < 4:
        return float("nan"), float("nan")
    r = sp_stats.ttest_1samp(returns, 0.0)
    return float(r.statistic), float(r.pvalue)


# ─────────────────────────────────────────────────────────────────────────────
# STATISTICS BLOCK  (one IS or OOS window)
# ─────────────────────────────────────────────────────────────────────────────

def stats_block(
    trade_df:     pd.DataFrame,
    close_arr:    np.ndarray,
    date_index:   pd.DatetimeIndex,
    results_dict: dict,
    label:        str,
    spread_pips:  float = 1.0,
    bars_per_year: int  = BARS_PER_YEAR_15M,
    n_total_bars: Optional[int] = None,
) -> str:
    col_ret  = "log_return_net" if "log_return_net" in trade_df.columns else "log_return"
    col_pips = "net_pips"       if "net_pips"       in trade_df.columns else "pips"
    n        = len(trade_df)
    W        = 64

    def sep(c="─"): return c * W
    def row(k, v, w=32): return f"  {k:<{w}}: {v}"

    lines = [sep("═"), f"  {label}", sep("═")]

    if n == 0:
        lines += ["  No trades in this window.", sep("═")]
        return "\n".join(lines)

    returns  = trade_df[col_ret].values
    pips_arr = (trade_df[col_pips].values
                if col_pips in trade_df.columns else np.zeros(n))
    wins     = returns > 0
    losses   = returns < 0
    n_wins   = int(wins.sum())
    n_losses = int(losses.sum())
    win_rate = n_wins / n
    avg_hold = float((trade_df["exit_bar"] - trade_df["entry_bar"]).mean())
    avg_hold_h = avg_hold * 0.25    # 15-min bars → hours

    avg_win_r = float(returns[wins].mean())   if n_wins   > 0 else float("nan")
    avg_los_r = float(returns[losses].mean()) if n_losses > 0 else float("nan")
    gross_win = returns[wins].sum() if n_wins > 0 else 0.0
    gross_los = abs(returns[losses].sum()) or 1e-9
    pf_net    = gross_win / gross_los

    equity              = compute_equity_curve(trade_df)
    total_ret           = float(equity.iloc[-1] - 1.0)
    max_dd, max_dd_dur  = compute_max_drawdown(equity)
    recovery            = abs(total_ret / max_dd) if max_dd < 0 else float("nan")
    cagr                = compute_cagr(equity.iloc[-1], n, avg_hold, bars_per_year)
    # CRO FIX §8: Use equity-curve Sharpe when bar indices are available.
    # entry_bar/exit_bar columns give us the bar positions needed to build
    # the continuous mark-to-market series. n_total_bars scopes the equity array.
    _entry_bars = trade_df["entry_bar"].values.astype(int) if "entry_bar" in trade_df.columns else None
    _exit_bars  = trade_df["exit_bar"].values.astype(int)  if "exit_bar"  in trade_df.columns else None
    sharpe              = compute_annualised_sharpe(
        returns, avg_hold, bars_per_year,
        entry_bars=_entry_bars, exit_bars=_exit_bars, n_total_bars=n_total_bars,
    )
    sortino             = compute_sortino(returns, avg_hold, bars_per_year)
    calmar              = compute_calmar(cagr, max_dd)
    var95, cvar95       = compute_var_cvar(returns, 0.95)
    var99, cvar99       = compute_var_cvar(returns, 0.99)
    max_w, max_l        = compute_consecutive_streaks(wins)
    mae_p, mfe_p        = compute_mae_mfe(trade_df, close_arr)
    kelly_f             = compute_kelly(win_rate, avg_win_r, avg_los_r)
    t_stat, p_val       = ttest_returns(returns)
    z_score             = (float(np.mean(returns) /
                            (np.std(returns, ddof=1) / np.sqrt(n)))
                           if n >= 4 else float("nan"))
    pct = (np.nanpercentile(returns, [5, 25, 50, 75, 95])
           if n >= 4 else [float("nan")] * 5)
    avg_pips  = float(np.nanmean(pips_arr))
    exp_pips  = (win_rate * float(np.nanmean(pips_arr[wins])) +
                 (1 - win_rate) * float(np.nanmean(pips_arr[losses]))
                 if n_wins > 0 and n_losses > 0 else float("nan"))
    exp_ret   = (win_rate * avg_win_r +
                 (1 - win_rate) * (avg_los_r if not np.isnan(avg_los_r) else 0))

    regime_stats = compute_regime_stats(trade_df, results_dict)

    lines += [
        "",
        sep(), "  TRADE COUNTS", sep(),
        row("Completed trades",      f"{n}"),
        row("Winners",               f"{n_wins}  ({win_rate:.1%})"),
        row("Losers",                f"{n_losses}  ({1 - win_rate:.1%})"),
        row("Avg hold (bars / hrs)", f"{avg_hold:.1f} bars  /  {avg_hold_h:.1f} h"),
        row("Max consecutive wins",  f"{max_w}"),
        row("Max consecutive losses",f"{max_l}"),

        "", sep(), "  RETURN METRICS", sep(),
        row("Total net return",      f"{total_ret:+.2%}"),
        row("CAGR (estimated)",      f"{_safe(cagr, '.2%')}"),
        row("Avg return / trade",    f"{_safe(np.nanmean(returns), '.4%')}"),
        row("Avg pips / trade",      f"{_safe(avg_pips, '.1f')}  (after {spread_pips:.1f} pip spread)"),
        row("Expectancy (return)",   f"{_safe(exp_ret, '.4%')}"),
        row("Expectancy (pips)",     f"{_safe(exp_pips, '.2f')} pips"),
        row("Avg win return",        f"{_safe(avg_win_r, '.4%')}"),
        row("Avg loss return",       f"{_safe(avg_los_r, '.4%')}"),
        row("Profit factor (net)",   f"{_safe(pf_net, '.3f')}"),

        "", sep(), "  RISK-ADJUSTED PERFORMANCE", sep(),
        row("Sharpe ratio (ann.)",   f"{_safe(sharpe, '.3f')}"),
        row("Sortino ratio (ann.)",  f"{_safe(sortino, '.3f')}"),
        row("Calmar ratio",          f"{_safe(calmar, '.3f')}"),
        row("Recovery factor",       f"{_safe(recovery, '.3f')}"),

        "", sep(), "  DRAWDOWN", sep(),
        row("Max drawdown",          f"{_safe(max_dd, '.2%')}"),
        row("Max DD duration (trades)", f"{max_dd_dur}"),

        "", sep(), "  TAIL RISK", sep(),
        row("VaR  95% (per trade)",  f"{_safe(var95, '.4%')}"),
        row("CVaR 95% (per trade)",  f"{_safe(cvar95, '.4%')}"),
        row("VaR  99% (per trade)",  f"{_safe(var99, '.4%')}"),
        row("CVaR 99% (per trade)",  f"{_safe(cvar99, '.4%')}"),

        "", sep(), "  RETURN DISTRIBUTION PERCENTILES", sep(),
        row("5th  percentile",       f"{_safe(pct[0], '.4%')}"),
        row("25th percentile",       f"{_safe(pct[1], '.4%')}"),
        row("Median (50th)",         f"{_safe(pct[2], '.4%')}"),
        row("75th percentile",       f"{_safe(pct[3], '.4%')}"),
        row("95th percentile",       f"{_safe(pct[4], '.4%')}"),

        "", sep(), "  MAE / MFE  (avg per trade, in pips)", sep(),
        row("Avg MAE (max adverse)",    f"{_safe(mae_p, '.1f')} pips"),
        row("Avg MFE (max favourable)", f"{_safe(mfe_p, '.1f')} pips"),

        "", sep(), "  STATISTICAL SIGNIFICANCE", sep(),
        row("t-statistic",           f"{_safe(t_stat, '.3f')}"),
        row("p-value  (H0: μ=0)",    f"{_safe(p_val, '.4f')}"),
        row("Z-score",               f"{_safe(z_score, '.3f')}"),
        row("Significant at 5%?",
            "YES  ✓  (p < 0.05)" if (isinstance(p_val, float) and p_val < 0.05)
            else "NO   ✗  (p ≥ 0.05)"),

        "", sep(), "  KELLY CRITERION", sep(),
        row("Full Kelly f",          f"{_safe(kelly_f, '.4f')}"),
        row("Half Kelly  (recommended)",
            f"{_safe(kelly_f/2 if isinstance(kelly_f,float) and not np.isnan(kelly_f) else float('nan'), '.4f')}"),
    ]

    # Regime breakdown
    if regime_stats:
        lines += ["", sep(), "  REGIME BREAKDOWN  (entry-regime statistics)", sep()]
        for rlabel, rstat in regime_stats.items():
            if rstat.get("n", 0) == 0:
                lines.append(row(rlabel, "0 trades"))
            else:
                lines.append(row(
                    rlabel,
                    f"n={rstat['n']:3d}  WR={rstat['win_rate']:.1%}  "
                    f"PF={rstat['pf']:.2f}  avg={rstat['avg_return']:.4%}"
                ))

    # Monthly PnL bar chart
    monthly = compute_monthly_pnl(trade_df, date_index)
    if len(monthly) > 0:
        lines += ["", sep(), "  MONTHLY PnL  (% net return, by trade entry month)", sep()]
        for period, ret_pct in monthly.items():
            bar_chars = min(int(abs(ret_pct) / 0.3), 28)
            bar = ("▓" if ret_pct >= 0 else "░") * bar_chars
            lines.append(f"  {str(period):<8}  {ret_pct:+7.2f}%  {bar}")
        lines += [
            "",
            row("Best month",  f"{_safe(monthly.max(), '+.2f')} %  ({monthly.idxmax()})"),
            row("Worst month", f"{_safe(monthly.min(), '+.2f')} %  ({monthly.idxmin()})"),
            row("Profitable months", f"{(monthly > 0).sum()} / {len(monthly)}"),
        ]

    lines.append(sep("═"))
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# MASTER REPORT
# ─────────────────────────────────────────────────────────────────────────────

def summarise_results(
    results_dict:  dict,
    price_close:   pd.Series,
    forward_periods: int,
    spread_pips:   float = 1.0,
    is_years:      float = 3.0,
    oos_years:     float = 1.0,
    bars_per_year: int   = BARS_PER_YEAR_15M,
    is_bars:       int   = 0,
) -> str:
    signals_series = results_dict["signals"]
    backtest_df    = results_dict["backtest"]
    train_end      = results_dict.get("train_end", 0) or 0 or 0
    close_arr      = price_close.values
    date_index     = price_close.index
    n_total        = len(signals_series)
    oos_count      = int(results_dict["oos_mask"].sum()) if "oos_mask" in results_dict else 0
    theta          = results_dict.get("theta_used", "n/a")
    alpha_v        = results_dict.get("alpha_used", "n/a")

    sig_counts = signals_series.astype(str).value_counts().to_dict()
    n_longs    = sum(v for k, v in sig_counts.items() if "LONG" in str(k))
    long_rate  = n_longs / n_total if n_total > 0 else 0.0

    if len(backtest_df) > 0:
        is_trades  = backtest_df[backtest_df["entry_bar"] < train_end]
        oos_trades = backtest_df[backtest_df["entry_bar"] >= train_end]
    else:
        is_trades = oos_trades = backtest_df

    W = 64
    hdr_theta = (f"{theta:.6f}" if isinstance(theta, float) else str(theta))
    hdr_alpha = (f"{alpha_v:.4f}" if isinstance(alpha_v, float) else str(alpha_v))
    d0 = str(date_index[0])[:16] if len(date_index) > 0 else "n/a"
    d1 = str(date_index[-1])[:16] if len(date_index) > 0 else "n/a"

    header_lines = [
        "=" * W,
        "  EUR/USD QUANT STRATEGY — BACKTEST REPORT",
        "=" * W,
        f"  {'Date range':<28}: {d0}  →  {d1}",
        f"  {'Total bars':<28}: {n_total}  ({n_total / bars_per_year:.2f} years)",
        f"  {'In-sample bars':<28}: {train_end}  (≈ {train_end / bars_per_year:.2f} yr)",
        f"  {'Out-of-sample bars':<28}: {oos_count}  (≈ {oos_count / bars_per_year:.2f} yr)",
        f"  {'DC theta':<28}: {hdr_theta}",
        f"  {'DC alpha':<28}: {hdr_alpha}",
        f"  {'Spread':<28}: {spread_pips} pips",
        "",
        "  SIGNAL ACTIVITY",
        "─" * W,
    ]
    for sig_str, cnt in sorted(sig_counts.items()):
        header_lines.append(f"  {str(sig_str):<28}: {cnt}")
    header_lines.append(f"  {'LONG rate':<28}: {long_rate:.2%}")

    is_blk  = stats_block(is_trades,  close_arr, date_index, results_dict,
                          f"IN-SAMPLE  ({is_years:.0f} YEARS)",
                          spread_pips, bars_per_year,
                          n_total_bars=is_bars if is_bars > 0 else len(close_arr))
    oos_blk = stats_block(oos_trades, close_arr, date_index, results_dict,
                          f"OUT-OF-SAMPLE  ({oos_years:.0f} YEAR)",
                          spread_pips, bars_per_year,
                          n_total_bars=max(len(close_arr) - is_bars, 0))

    return "\n".join(header_lines) + "\n\n" + is_blk + "\n\n" + oos_blk


# ─────────────────────────────────────────────────────────────────────────────
# 6-PANEL CHART
# ─────────────────────────────────────────────────────────────────────────────

def plot_results(
    results_dict:  dict,
    price_close:   pd.Series,
    forward_periods: int,
    out_stem:      str,
    run_index:     int,
    pair:          str,
    interval:      str,
    signal_mode:   str,
    signal_threshold: float,
    spread_pips:   float,
) -> str:
    backtest_df    = results_dict["backtest"]
    train_end      = results_dict.get("train_end", 0) or 0
    is_trades  = backtest_df[backtest_df["entry_bar"] < train_end]  if len(backtest_df) > 0 else backtest_df
    oos_trades = backtest_df[backtest_df["entry_bar"] >= train_end] if len(backtest_df) > 0 else backtest_df

    theta_str = (f"{results_dict.get('theta_used','n/a'):.6f}"
                 if isinstance(results_dict.get("theta_used"), float)
                 else str(results_dict.get("theta_used", "n/a")))

    fig = plt.figure(figsize=(16, 14))
    fig.suptitle(
        f"Run {run_index}  —  {pair} {interval}  |  {signal_mode}  |  θ={theta_str}  |  spread={spread_pips}pip",
        fontsize=11, fontweight="bold",
    )
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.32)
    ax_pnl  = fig.add_subplot(gs[0, :])
    ax_reg  = fig.add_subplot(gs[1, 0])
    ax_sig  = fig.add_subplot(gs[1, 1])
    ax_dd   = fig.add_subplot(gs[2, 0])
    ax_dist = fig.add_subplot(gs[2, 1])

    idx = price_close.index

    # ── 1. Equity curves ─────────────────────────────────────────────────────
    ax_pnl.set_title("Compounding Equity Curve  (net, IS=blue  OOS=red)", fontsize=10)
    offset = 0
    if len(is_trades) > 0:
        eq_is = compute_equity_curve(is_trades)
        ax_pnl.plot(range(len(eq_is)), eq_is.values,
                    color="steelblue", lw=1.3, label=f"IS  ({len(is_trades)} trades)")
        offset = len(is_trades)
    if len(oos_trades) > 0:
        eq_oos = compute_equity_curve(oos_trades)
        ax_pnl.plot(range(offset, offset + len(eq_oos)), eq_oos.values,
                    color="tomato", lw=1.6, label=f"OOS ({len(oos_trades)} trades)")
    ax_pnl.axvline(x=offset, color="grey", ls="--", lw=0.8, alpha=0.6,
                   label="IS/OOS boundary")
    ax_pnl.axhline(y=1.0, color="black", lw=0.5, alpha=0.4)
    ax_pnl.set_ylabel("Equity  (start = 1.0)")
    ax_pnl.legend(fontsize=8)
    ax_pnl.grid(True, alpha=0.3)

    # ── 2. HMM regime with coloured background ────────────────────────────────
    reg_s = results_dict["regime"].reindex(idx)
    ax_reg.set_title("HMM Regime  (0=Calm  1=Trans  2=Danger)", fontsize=9)
    colours = {0: "#d4e8ff", 1: "#fff3cd", 2: "#ffd6d6"}
    for rid, col in colours.items():
        mask = (reg_s == rid)
        ax_reg.fill_between(reg_s.index, 0, 1,
                            where=mask.values,
                            transform=ax_reg.get_xaxis_transform(),
                            alpha=0.35, color=col, label=f"S{rid+1}")
    ax_reg.plot(reg_s.index, reg_s.values, color="dimgrey", lw=0.5, alpha=0.7)
    ax_reg.set_yticks([0, 1, 2])
    ax_reg.legend(fontsize=7, loc="upper right")
    ax_reg.grid(True, alpha=0.3)

    # ── 3. NN/ESN signal ────────────────────────────────────────────────────
    nn_s = results_dict["nn_signal"].reindex(idx)
    ax_sig.set_title("NN/ESN Signal  (tanh)", fontsize=9)
    ax_sig.plot(nn_s.index, nn_s.values, color="seagreen", lw=0.6, alpha=0.8)
    ax_sig.axhline(signal_threshold,  color="red", ls="--", lw=0.9,
                   label=f"±{signal_threshold}")
    ax_sig.axhline(-signal_threshold, color="red", ls="--", lw=0.9)
    ax_sig.axhline(0, color="black", lw=0.4)
    ax_sig.set_ylabel("Signal")
    ax_sig.legend(fontsize=7)
    ax_sig.grid(True, alpha=0.3)

    # ── 4. Drawdown ──────────────────────────────────────────────────────────
    ax_dd.set_title("Drawdown  (IS=blue  OOS=red)", fontsize=9)
    offset = 0
    if len(is_trades) > 0:
        dd_is = compute_drawdown_series(compute_equity_curve(is_trades))
        ax_dd.fill_between(range(len(dd_is)), dd_is.values, 0,
                           color="steelblue", alpha=0.35)
        ax_dd.plot(range(len(dd_is)), dd_is.values, color="steelblue", lw=0.8)
        offset = len(is_trades)
    if len(oos_trades) > 0:
        dd_oos = compute_drawdown_series(compute_equity_curve(oos_trades))
        ax_dd.fill_between(range(offset, offset + len(dd_oos)), dd_oos.values, 0,
                           color="tomato", alpha=0.35)
        ax_dd.plot(range(offset, offset + len(dd_oos)), dd_oos.values,
                   color="tomato", lw=0.8)
    ax_dd.axhline(0, color="black", lw=0.4)
    ax_dd.set_ylabel("Drawdown")
    ax_dd.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax_dd.grid(True, alpha=0.3)

    # ── 5. Return distribution ───────────────────────────────────────────────
    col_r = "log_return_net" if "log_return_net" in backtest_df.columns else "log_return"
    ax_dist.set_title("Trade Return Distribution  (IS=blue  OOS=red)", fontsize=9)
    if len(is_trades) > 0:
        ax_dist.hist(is_trades[col_r].values * 100, bins=30,
                     alpha=0.5, color="steelblue", label="IS", density=True)
    if len(oos_trades) > 0:
        ax_dist.hist(oos_trades[col_r].values * 100, bins=30,
                     alpha=0.5, color="tomato", label="OOS", density=True)
    ax_dist.axvline(0, color="black", lw=0.8)
    ax_dist.set_xlabel("Net log-return (%)")
    ax_dist.set_ylabel("Density")
    ax_dist.legend(fontsize=7)
    ax_dist.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    png_path = f"{out_stem}_chart.png"
    fig.savefig(png_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return png_path


# ─────────────────────────────────────────────────────────────────────────────
# MAIN RUNNER
# ─────────────────────────────────────────────────────────────────────────────

def compute_forward_returns(close: pd.Series, periods: int) -> pd.Series:
    ret = close.shift(-periods) / close - 1
    ret.iloc[-periods:] = 0.0
    return ret


def run_backtest(
    pair:                str            = "EURUSD",
    source:              str            = "csv",
    interval:            str            = "15m",
    period:              str            = "60d",
    csv_path:            Optional[str]  = "EURUSD15.csv",
    csv_dir:             Optional[str]  = None,
    is_years:            float          = float(IS_YEARS_DEFAULT),
    oos_years:           float          = float(OOS_YEARS_DEFAULT),
    bars_per_year:       int            = BARS_PER_YEAR_15M,
    optimize_theta:      bool           = CFG.dc.optimize_theta,
    theta:               Optional[float]= CFG.dc.theta,
    alpha:               Optional[float]= CFG.dc.alpha,
    optimize_alpha:      bool           = CFG.dc.optimize_alpha,
    rdc_window:          int            = CFG.dc.rdc_window,
    forward_periods:     int            = CFG.dc.forward_periods,
    theta_n_iterations:  int            = CFG.dc.n_iterations,
    theta_n_initial:     int            = CFG.dc.n_initial,
    n_pca_components:    int            = CFG.pca.n_components,
    min_explained_variance: float       = CFG.pca.min_explained_variance,
    use_robust_scaler:   bool           = CFG.pca.use_robust_scaler,
    hmm_n_restarts:      int            = CFG.hmm.n_restarts,
    hmm_n_iter:          int            = CFG.hmm.n_iter,
    hmm_causal_oos:      bool           = CFG.hmm.causal_oos,
    nn_hidden_layers:    Tuple[int,...] = CFG.nn.hidden_layers,
    nn_max_iter:         int            = CFG.nn.max_iter,
    nn_n_estimators:     int            = CFG.nn.n_estimators,
    nn_alpha:            float          = CFG.nn.alpha,
    nn_learning_rate_init: float        = CFG.nn.learning_rate_init,
    signal_mode:         str            = CFG.signal.mode,
    signal_threshold:    float          = CFG.signal.threshold,
    p_state2_threshold:  float          = CFG.signal.p_state2_threshold,
    p_state3_threshold:  float          = CFG.signal.p_state3_threshold,
    interval_width_threshold: float     = CFG.signal.interval_width_threshold,
    min_predicted_pips:  float          = CFG.signal.min_predicted_pips,
    aol_spread_multiplier: float        = CFG.signal.aol_spread_multiplier,
    spread_pips:         float          = CFG.signal.spread_pips,
    train_fraction:      float          = CFG.train.train_fraction,
    recent_train_bars:   Optional[int]  = CFG.train.recent_train_bars,
    random_state:        int            = CFG.train.random_state,
    use_rolling:         bool           = True,
    rolling_train_window: int           = EURUSD_ROLLING_PARAMS["train_window"],
    rolling_refit_every: int            = EURUSD_ROLLING_PARAMS["refit_every"],
    gate_config                         = None,
    level2_config                       = None,
    run_index:           int            = 1,
    verbose:             bool           = False,
) -> None:

    print(f"\n{'='*64}")
    print(f"  RUN {run_index}: {pair}  interval={interval}  source={source}")
    print(f"  Mode: {'ROLLING walk-forward' if use_rolling else 'STATIC single-fit'}")
    print(f"  IS window: 70%  |  OOS window: 30%  (of all loaded data)")
    if use_rolling:
        print(f"  train_window={rolling_train_window}  "
              f"refit_every={rolling_refit_every}")
    print(f"  signal_mode={signal_mode}  spread={spread_pips}pip  θ_opt={optimize_theta}")
    print(f"{'='*64}")

    # Load
    df = _load_data(source, pair, interval, period, csv_path, csv_dir)
    if df.empty:
        raise RuntimeError("No data loaded — check source / csv_path.")

    # Use ALL loaded data — 70% IS / 30% OOS, no trimming
    n_total  = len(df)
    is_bars  = int(n_total * IS_FRACTION)
    oos_bars = n_total - is_bars

    print(f"[data] loaded {n_total} rows  "
          f"({df.index[0]}  →  {df.index[-1]})")
    print(f"[data] using ALL {n_total} rows — IS={is_bars} (70%)  OOS={oos_bars} (30%)")

    actual_is_frac = IS_FRACTION
    instrument_key = pair.replace("=X","").replace("=","").lower()

    from config import (StrategyConfig, DCConfig, PCAConfig, NNConfig,
                        SignalConfig, TrainConfig)
    custom_cfg = StrategyConfig(
        dc=DCConfig(
            optimize_theta=optimize_theta, theta=theta, alpha=alpha,
            optimize_alpha=optimize_alpha, rdc_window=rdc_window,
            forward_periods=forward_periods,
            n_iterations=theta_n_iterations,
            n_initial=theta_n_initial,
        ),
        pca=PCAConfig(
            n_components=n_pca_components,
            min_explained_variance=min_explained_variance,
            use_robust_scaler=use_robust_scaler,
        ),
        hmm=HMMConfig(
            n_restarts=hmm_n_restarts, n_iter=hmm_n_iter,
            causal_oos=hmm_causal_oos,
        ),
        nn=NNConfig(
            hidden_layers=nn_hidden_layers, max_iter=nn_max_iter,
            n_estimators=nn_n_estimators, alpha=nn_alpha,
            learning_rate_init=nn_learning_rate_init,
        ),
        signal=SignalConfig(
            mode=signal_mode, threshold=signal_threshold,
            p_state2_threshold=p_state2_threshold,
            p_state3_threshold=p_state3_threshold,
            interval_width_threshold=interval_width_threshold,
            min_predicted_pips=min_predicted_pips,
            aol_spread_multiplier=aol_spread_multiplier,
            spread_pips=spread_pips,
        ),
        train=TrainConfig(
            train_fraction=actual_is_frac,
            recent_train_bars=recent_train_bars,
            random_state=random_state,
        ),
        gate  = gate_config   if gate_config   is not None else CFG.gate,
        level2= level2_config if level2_config is not None else CFG.level2,
        esn=CFG.esn, ensemble=CFG.ensemble, mi=CFG.mi, ql=CFG.ql,
    )

    system = TradingPipeline.from_config(
        custom_cfg, instrument=instrument_key, verbose=verbose)

    if use_rolling:
        results_dict = system.rolling_fit_predict(
            df,
            train_window=rolling_train_window,
            refit_every=rolling_refit_every,
        )
        results_dict["train_end"] = is_bars
        model_path = f"run{run_index}_{instrument_key}_rolling.pkl"
        if system._fitted:
            system.save_models(model_path)
            print(f"[output] model → {model_path}")
        else:
            print("[output] WARNING: pipeline not fitted — model NOT saved.")
    else:
        results_dict = system.fit_predict(df)
        results_dict["train_end"] = is_bars

    price_close = df["close"] if "close" in df.columns else df["Close"]

    summary = summarise_results(
        results_dict, price_close, forward_periods,
        spread_pips=spread_pips,
        is_years=is_bars / bars_per_year,
        oos_years=oos_bars / bars_per_year,
        bars_per_year=bars_per_year,
        is_bars=is_bars,
    )
    print(summary)

    out_stem = (f"run{run_index}_{pair.replace('=','').replace('/','')}"
                f"_{interval}_70pctIS_30pctOOS")

    txt_path = f"{out_stem}.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(summary)
    print(f"\n[output] report  → {txt_path}")

    signals_series = results_dict["signals"]
    results_df = pd.DataFrame({
        "signal":        signals_series,
        "position_size": results_dict.get("position_sizes", pd.Series(dtype=float)),
        "close":         price_close,
        "nn_signal":     results_dict["nn_signal"],
        "lower_bound":   results_dict["lower_bound"],
        "upper_bound":   results_dict["upper_bound"],
        "regime":        results_dict["regime"],
        "p_state1":      results_dict["p_state1"],
        "p_state2":      results_dict["p_state2"],
        "p_state3":      results_dict["p_state3"],
        "rdc":           results_dict["rdc"],
        "oos":           results_dict["oos_mask"],
    })
    csv_out = f"{out_stem}_results.csv"
    results_df.to_csv(csv_out)
    print(f"[output] results → {csv_out}")

    trade_log = results_dict["backtest"]
    if len(trade_log) > 0:
        trade_path = f"{out_stem}_trades.csv"
        trade_log.to_csv(trade_path, index=False)
        print(f"[output] trades  → {trade_path}")

    png_path = plot_results(
        results_dict=results_dict, price_close=price_close,
        forward_periods=forward_periods, out_stem=out_stem,
        run_index=run_index, pair=pair, interval=interval,
        signal_mode=signal_mode, signal_threshold=signal_threshold,
        spread_pips=spread_pips,
    )
    print(f"[output] chart   → {png_path}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="EUR/USD backtest — 3yr IS + 1yr OOS, full statistics",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    g = parser.add_argument_group("Data")
    g.add_argument("--pair",       default="EURUSD")
    g.add_argument("--source",     choices=["auto","csv","live","questdb"],
                   default="csv")
    g.add_argument("--interval",   default="15m")
    g.add_argument("--period",     default="60d")
    g.add_argument("--csv-path",   default="EURUSD15.csv")
    g.add_argument("--csv-dir",    default=None)

    g = parser.add_argument_group("Evaluation window")
    g.add_argument("--is-years",    type=float, default=float(IS_YEARS_DEFAULT),
                   help="Years of in-sample data  (default 3)")
    g.add_argument("--oos-years",   type=float, default=float(OOS_YEARS_DEFAULT),
                   help="Years of out-of-sample data  (default 1)")
    g.add_argument("--bar-minutes", type=int,   default=15,
                   help="Bar size in minutes — auto-scales bar-count params")

    g = parser.add_argument_group("DC / RDC")
    g.add_argument("--no-optimize-theta",  action="store_true")
    g.add_argument("--theta",              type=float, default=CFG.dc.theta)
    g.add_argument("--no-optimize-alpha",  action="store_true")
    g.add_argument("--alpha",              type=float, default=CFG.dc.alpha)
    g.add_argument("--rdc-window",         type=int,   default=CFG.dc.rdc_window)
    g.add_argument("--forward-periods",    type=int,   default=CFG.dc.forward_periods)
    g.add_argument("--theta-n-iterations", type=int,   default=CFG.dc.n_iterations)
    g.add_argument("--theta-n-initial",    type=int,   default=CFG.dc.n_initial)

    g = parser.add_argument_group("PCA")
    g.add_argument("--n-pca-components",       type=int,   default=CFG.pca.n_components)
    g.add_argument("--min-explained-variance", type=float, default=CFG.pca.min_explained_variance)
    g.add_argument("--no-robust-scaler",       action="store_true")

    g = parser.add_argument_group("HMM")
    g.add_argument("--hmm-n-restarts", type=int, default=CFG.hmm.n_restarts)
    g.add_argument("--hmm-n-iter",     type=int, default=CFG.hmm.n_iter)
    g.add_argument("--no-causal-oos",  action="store_true")

    g = parser.add_argument_group("Neural net")
    g.add_argument("--nn-hidden-layers", type=int, nargs="+",
                   default=list(CFG.nn.hidden_layers))
    g.add_argument("--nn-max-iter",     type=int,   default=CFG.nn.max_iter)
    g.add_argument("--nn-n-estimators", type=int,   default=CFG.nn.n_estimators)
    g.add_argument("--nn-alpha",        type=float, default=CFG.nn.alpha)
    g.add_argument("--nn-lr-init",      type=float, default=CFG.nn.learning_rate_init)

    g = parser.add_argument_group("Signal")
    g.add_argument("--signal-mode",              choices=["simple","regime"],
                   default=CFG.signal.mode)
    g.add_argument("--signal-threshold",         type=float,
                   default=CFG.signal.threshold)
    g.add_argument("--p-state2-threshold",       type=float,
                   default=CFG.signal.p_state2_threshold)
    g.add_argument("--p-state3-threshold",       type=float,
                   default=CFG.signal.p_state3_threshold)
    g.add_argument("--interval-width-threshold", type=float,
                   default=CFG.signal.interval_width_threshold)
    g.add_argument("--spread-pips",              type=float,
                   default=CFG.signal.spread_pips)
    g.add_argument("--min-predicted-pips",       type=float,
                   default=CFG.signal.min_predicted_pips)
    g.add_argument("--aol-spread-multiplier",    type=float,
                   default=CFG.signal.aol_spread_multiplier)

    g = parser.add_argument_group("Training")
    g.add_argument("--train-fraction",    type=float, default=CFG.train.train_fraction)
    g.add_argument("--recent-train-bars", type=int,   default=CFG.train.recent_train_bars)
    g.add_argument("--random-state",      type=int,   default=CFG.train.random_state)

    g = parser.add_argument_group("Rolling walk-forward")
    g.add_argument("--no-rolling",           action="store_true")
    g.add_argument("--rolling-train-window", type=int, default=EURUSD_ROLLING_PARAMS["train_window"])
    g.add_argument("--rolling-refit-every",  type=int, default=EURUSD_ROLLING_PARAMS["refit_every"])

    g = parser.add_argument_group("Adaptive gate")
    g.add_argument("--no-adaptive-gate", action="store_true")
    g.add_argument("--gate-atr-mean",    type=float,
                   default=CFG.gate.atr_long_term_mean_pips)
    g.add_argument("--gate-sig",         type=float,
                   default=CFG.gate.plateau_signal_threshold)
    g.add_argument("--gate-iw",          type=float,
                   default=CFG.gate.plateau_interval_width_threshold)
    g.add_argument("--gate-p2",          type=float,
                   default=CFG.gate.plateau_p_state2_threshold)
    g.add_argument("--gate-p3",          type=float,
                   default=CFG.gate.plateau_p_state3_threshold)

    g = parser.add_argument_group("Level 2 optimiser")
    g.add_argument("--no-level2", action="store_true",
                   help="Disable Level2 BO  (recommended for clean backtests)")

    g = parser.add_argument_group("Runner")
    g.add_argument("--run-index", type=int, default=1)
    g.add_argument("--verbose",   action="store_true")

    args = parser.parse_args()

    # Auto-scale bar-count params for non-15m data
    scale = 15 / max(args.bar_minutes, 1)
    import sys as _sys
    _cli = set(_sys.argv[1:])
    def _s(v, flag): return v if flag in _cli else max(1, round(v * scale))

    bpy = int(BARS_PER_YEAR_15M * (15 / args.bar_minutes))

    from config import AdaptiveGateConfig, Level2Config
    gate_cfg = AdaptiveGateConfig(
        enabled                          = not args.no_adaptive_gate,
        plateau_signal_threshold         = args.gate_sig,
        plateau_interval_width_threshold = args.gate_iw,
        plateau_p_state2_threshold       = args.gate_p2,
        plateau_p_state3_threshold       = args.gate_p3,
        atr_long_term_mean_pips          = args.gate_atr_mean,
    )
    level2_cfg = Level2Config(enabled=False) if args.no_level2 else None

    run_backtest(
        pair=args.pair, source=args.source, interval=args.interval,
        period=args.period, csv_path=args.csv_path, csv_dir=args.csv_dir,
        is_years=args.is_years, oos_years=args.oos_years, bars_per_year=bpy,
        optimize_theta=not args.no_optimize_theta,
        theta=args.theta,
        alpha=args.alpha,
        optimize_alpha=not args.no_optimize_alpha,
        rdc_window=_s(args.rdc_window, "--rdc-window"),
        forward_periods=_s(args.forward_periods, "--forward-periods"),
        theta_n_iterations=args.theta_n_iterations,
        theta_n_initial=args.theta_n_initial,
        n_pca_components=args.n_pca_components,
        min_explained_variance=args.min_explained_variance,
        use_robust_scaler=not args.no_robust_scaler,
        hmm_n_restarts=args.hmm_n_restarts,
        hmm_n_iter=args.hmm_n_iter,
        hmm_causal_oos=not args.no_causal_oos,
        nn_hidden_layers=tuple(args.nn_hidden_layers),
        nn_max_iter=args.nn_max_iter,
        nn_n_estimators=args.nn_n_estimators,
        nn_alpha=args.nn_alpha,
        nn_learning_rate_init=args.nn_lr_init,
        signal_mode=args.signal_mode,
        signal_threshold=args.signal_threshold,
        p_state2_threshold=args.p_state2_threshold,
        p_state3_threshold=args.p_state3_threshold,
        interval_width_threshold=args.interval_width_threshold,
        spread_pips=args.spread_pips,
        min_predicted_pips=args.min_predicted_pips,
        aol_spread_multiplier=args.aol_spread_multiplier,
        train_fraction=args.train_fraction,
        recent_train_bars=(args.recent_train_bars
                           if args.recent_train_bars
                           and args.recent_train_bars > 0 else None),
        random_state=args.random_state,
        use_rolling=not args.no_rolling,
        rolling_train_window=_s(args.rolling_train_window,
                                "--rolling-train-window"),
        rolling_refit_every=_s(args.rolling_refit_every,
                                "--rolling-refit-every"),
        gate_config=gate_cfg,
        level2_config=level2_cfg,
        run_index=args.run_index,
        verbose=args.verbose,
    )
# python run_backtest.py --no-level2
# Change window sizes
# python run_backtest.py --no-level2 --is-years 2 --oos-years 1
# Run with live trading (Level 2 ON — adapts from live_trades.json)
# python run_backtest.py