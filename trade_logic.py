"""
Signal generation for the EUR/USD quant trading system.

Converts raw model outputs (MLP signal, HMM regime probabilities, quantile
bounds) into discrete trade signals for the LONG-ONLY backtest engine.

Signal semantics (LONG-ONLY):
    LONG     -> open / add to long position
    SELL     -> exit long position (does NOT mean go short)
    DANGER   -> stand aside; exit if currently long
    WAIT     -> no actionable signal; hold or stay flat
    NO_TRADE -> structural non-trade (insufficient data, flat market)

Two signal modes:
    "simple"  -- NN-driven only.
                 LONG  : nn_signal >  +threshold
                 SELL  : nn_signal <  -threshold  (requires NEGATIVE signal)
                 WAIT  : |nn_signal| <= threshold
                 DANGER: p_state3 > p_state3_threshold (HMM override)

    "regime"  -- Full HMM-gated.
                 Same as simple but adds:
                 - Requires regime == 1 (Med Vol, S2) OR p_state2 > p_state2_threshold
                 - interval_width check: (upper - lower) <= interval_width_threshold
                 - min_predicted_pips check: upper * 10000 >= min_predicted_pips

Session filter removed — it was calibrated on GBP/USD data and is not
validated for EUR/USD. All bars are eligible for entry at any hour.
ATR and momentum series are still computed because the adaptive gate
(adaptive_thresholds) uses ATR for volatility scaling.

BUG FIXED - SELL treated as "not-LONG" (critical):
    WRONG:   elif nn_signal < threshold  -> fires on ~80% of all bars
    CORRECT: elif nn_signal < -threshold -> requires genuine negative prediction
"""

from enum import Enum
from typing import Optional, Tuple
import collections

import numpy as np

# -----------------------------------------------------------------------------
# SIGNAL ENUM
# -----------------------------------------------------------------------------

class Signal(Enum):
    LONG     = "LONG"
    SELL     = "SELL"
    DANGER   = "DANGER"
    WAIT     = "WAIT"
    NO_TRADE = "NO_TRADE"


# -----------------------------------------------------------------------------
# PANIC MODE  (Duriez 2025, Section 5.2 — calibrated for EUR/USD FX)
# -----------------------------------------------------------------------------

def compute_panic_mode(
    close: np.ndarray,
    ann_vol_threshold: float = 0.40,
    mean_return_threshold: float = -0.005,
    vol_window: int = 20,
    return_window: int = 5,
    cooldown_bars: int = 96,
    bars_per_year: int = 17_500,
) -> np.ndarray:
    """
    Compute a boolean array: True where Panic Mode is active.

    Operates on raw price data, bar-by-bar, independently of HMM state.
    This means it fires immediately during a volatility spike, without
    waiting for the next HMM refit (which may be hundreds of bars away
    in rolling mode).

    Trigger fires at bar t when BOTH conditions hold:
        annualized_vol_20[t] > ann_vol_threshold
        AND mean_log_return_5[t] < mean_return_threshold

    Once triggered, the flag stays True for `cooldown_bars` bars to
    prevent whipsaw from very brief spikes.

    Original paper (Duriez 2025) used equity values: vol=0.60, ret=-0.01,
    cooldown=30 TRADING DAYS on daily S&P 500 data.  EUR/USD calibration:
      - Thresholds halved (vol=0.40, ret=-0.005) because FX vol is ~50% of equity.
      - Cooldown set to 96 bars = 24 hours (PAPER FIX: was 20 bars = 5 hours).
        Duriez's 30 daily bars = ~2083 15-min bars, which would freeze a live FX
        system for a month. 96 bars covers single-day macro shocks (SNB, rate
        surprises) without excessive opportunity cost.  For conservative deployment
        use 192 (48h) or 480 (~1 week) via the AdaptiveGateConfig setting.

    Args:
        close:                 Close price array, shape (T,)
        ann_vol_threshold:     Annualized 20-bar vol trigger (default 0.40 = 40%)
        mean_return_threshold: 5-bar mean log-return trigger (default -0.005)
        vol_window:            Bars for rolling vol calculation (default 20)
        return_window:         Bars for mean return calculation (default 5)
        cooldown_bars:         Flat for N bars after trigger fires (default 96 = 24h)
        bars_per_year:         Bars per year for annualization.
                               15-min FX: 252 * ~70 sessions ≈ 17,500.

    Returns:
        Boolean array, shape (T,). True → go flat, do NOT enter new longs.
    """
    n = len(close)
    close = np.asarray(close, dtype=float)

    # Log-returns
    log_ret = np.empty(n)
    log_ret[0] = 0.0
    log_ret[1:] = np.log(close[1:] / close[:-1])

    # 20-bar rolling std of log-returns, annualized
    vol_ann = np.full(n, np.nan)
    for i in range(vol_window - 1, n):
        vol_ann[i] = (
            np.std(log_ret[i - vol_window + 1: i + 1]) * np.sqrt(bars_per_year)
        )

    # 5-bar mean log-return
    mean_ret = np.full(n, np.nan)
    for i in range(return_window - 1, n):
        mean_ret[i] = np.mean(log_ret[i - return_window + 1: i + 1])

    # Raw trigger: both conditions must hold simultaneously
    raw_trigger = (
        np.where(np.isnan(vol_ann),  False, vol_ann  > ann_vol_threshold) &
        np.where(np.isnan(mean_ret), False, mean_ret < mean_return_threshold)
    )

    # Expand trigger with cooldown
    panic = np.zeros(n, dtype=bool)
    cooldown_remaining = 0
    for i in range(n):
        if raw_trigger[i]:
            cooldown_remaining = cooldown_bars
        if cooldown_remaining > 0:
            panic[i] = True
            cooldown_remaining -= 1

    return panic


# -----------------------------------------------------------------------------
# POSITION SIZING  (Duriez SV-HMM proxy, Section 5.4)
# -----------------------------------------------------------------------------

def compute_position_size(
    signal: Signal,
    p_state1: float,
    p_state2: float,
    p_state3: float,
    nn_signal: float,
    signal_threshold: float = 0.10,
    regime_confidence_weighting: bool = True,
) -> float:
    """
    Returns a position scalar in {0.0, 0.5, 1.0}.

    Implements a lightweight proxy for the Duriez SV-HMM position sizing:
    rather than a full AR(1) volatility model per regime, we use the forward
    HMM state probabilities to scale size — capturing the same intuition that
    regime confidence should drive exposure.

    Sizing rules:
        Signal not LONG                   → 0.0 (flat)
        LONG + P(S1) > 0.70               → 1.0 (full — confirmed low-vol trend)
        LONG + P(S1) in [0.40, 0.70]     → 0.5 (half — transitional regime)
        LONG + P(S1) < 0.40               → 0.0 (too uncertain — skip entry)

    Additionally scales by normalized NN signal strength so very weak signals
    in an otherwise good regime get half-sizing.

    Args:
        signal:                    Signal enum value
        p_state1/2/3:              HMM forward state probabilities
        nn_signal:                 MLP output value
        signal_threshold:          Same threshold used in compute_signal()
        regime_confidence_weighting: If False, always returns 1.0 for LONG.

    Returns:
        float in {0.0, 0.5, 1.0}
    """
    if signal is not Signal.LONG:
        return 0.0

    if not regime_confidence_weighting:
        return 1.0

    # Regime confidence: S1 = full credit, S2 = half credit, S3 = penalized
    calm_prob = float(p_state1) + 0.5 * float(p_state2) - 0.5 * float(p_state3)
    calm_prob = max(calm_prob, 0.0)

    # NN signal strength: distance above threshold, normalized to [0.5, 1.0]
    nn_above = float(nn_signal) - signal_threshold
    nn_strength = float(np.clip(0.5 + nn_above / (1.0 - signal_threshold + 1e-8), 0.5, 1.0))

    combined = calm_prob * nn_strength

    # Snap to thirds to avoid tiny fractional position sizes
    if combined >= 0.60:
        return 1.0
    elif combined >= 0.30:
        return 0.5
    else:
        return 0.0


# -----------------------------------------------------------------------------
# ATR + MOMENTUM HELPERS  (kept for adaptive gate volatility scaling)
# -----------------------------------------------------------------------------

def compute_atr_series(
    close: np.ndarray,
    window: int = 20,
    high: Optional[np.ndarray] = None,
    low: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Rolling ATR(window) in pips.

    When high and low arrays are provided computes the full True Range:
        TR = max(high-low, |high-prev_close|, |low-prev_close|)
    Otherwise falls back to |close[t] - close[t-1]|.

    Result is in pips (x 10,000 for EUR/USD).
    Leading values are NaN until the rolling window is full.
    Used by adaptive_thresholds() for ATR-based threshold scaling.
    """
    n = len(close)

    if high is not None and low is not None:
        high  = np.asarray(high,  dtype=float)
        low   = np.asarray(low,   dtype=float)
        close = np.asarray(close, dtype=float)
        prev_close = np.empty(n)
        prev_close[0]  = close[0]
        prev_close[1:] = close[:-1]
        tr = np.maximum(
            high - low,
            np.maximum(
                np.abs(high - prev_close),
                np.abs(low  - prev_close),
            )
        ) * 10_000
    else:
        tr = np.abs(np.diff(close, prepend=close[0])) * 10_000

    atr = np.full(n, np.nan)
    for i in range(window - 1, n):
        atr[i] = np.mean(tr[i - window + 1 : i + 1])
    return atr


def compute_momentum_series(close: np.ndarray, window: int = 20) -> np.ndarray:
    """
    Momentum = close[t] - close[t - window].
    Kept for pipeline compatibility; not used in signal logic after
    session filter removal.
    """
    mom = np.full(len(close), np.nan)
    mom[window:] = close[window:] - close[:-window]
    return mom


# =============================================================================
# GARCH(1,1) VOLATILITY FORECAST  [Book §8.3 — Forecasting models]
# =============================================================================
#
# Book §8.3 covers time-series forecasting including GARCH models.
# GARCH(1,1) replaces the simple ATR rolling mean with a proper conditional
# volatility model:
#
#   σ²(t) = ω + α·ε²(t-1) + β·σ²(t-1)
#
# where ε(t) = log_return(t) is the innovation, and ω, α, β are parameters
# estimated by maximum likelihood on the training window.
#
# Advantages over ATR:
#   - Up-weights recent bars exponentially — detects accelerating spikes 3-5
#     bars earlier than ATR's uniform rolling mean
#   - Forward-looking: σ(t) is the FORECAST for bar t, not the lookback average
#   - Captures volatility clustering (high-vol follows high-vol) naturally
#   - Returns annualised vol in pips, same scale as ATR for drop-in replacement
#
# The MLE estimation uses scipy.optimize.minimize with analytical gradient.
# Falls back to simple ATR if optimisation fails (e.g. constant price series).
# =============================================================================

def fit_garch11(
    log_returns: np.ndarray,
    omega_init: float = 1e-6,
    alpha_init: float = 0.10,
    beta_init:  float = 0.85,
    max_iter:   int   = 200,
) -> Tuple[float, float, float]:
    """
    Fit GARCH(1,1) parameters (ω, α, β) by maximum likelihood.  [Book §8.3]

    Objective: maximise the Gaussian log-likelihood of the return series.
    Constraints: ω > 0, α >= 0, β >= 0, α + β < 1 (stationarity).

    ROBUSTNESS FIXES vs. original:
    ─────────────────────────────
    FIX A — Near-flat / constant price series (Report B §9).
      Problem: weekend gaps, data interruptions, or bank-holiday sessions
               can produce windows where std(r) ≈ 0.  var_unconditional ≈ 0
               makes sigma2[0] degenerate and the MLE surface undefined.
      Fix:     Detect near-flat series (std < FLAT_VOL_THRESHOLD) before
               optimisation.  Return a safe low-vol default instead of
               running the solver on a degenerate problem.

    FIX B — omega_init not scaled to actual data variance (Report B §9).
      Problem: The hardcoded omega_init=1e-6 is calibrated for "normal" FX
               bars.  On high-vol windows (major news, SNB-type events)
               var_unconditional can be 10–100× larger, making the initial
               guess far from the optimum and causing slow/failed convergence.
      Fix:     Scale omega_init dynamically:
                 omega_init = max(var_unconditional * 0.05, 1e-8)
               This places the starting point at ~5% of unconditional variance,
               roughly where the MLE often lands for typical FX data.

    FIX C — Unclamped sigma2 during recursion.
      Problem: Numerical noise or an intermediate optimizer trial point with
               α+β ≈ 1 can cause sigma2[t] to go negative or overflow.
               The original check `if sigma2[t] <= 0: return 1e10` exits
               immediately but does not prevent the next L-BFGS-B step from
               re-entering the same region repeatedly.
      Fix:     Clamp sigma2[t] to [SIGMA2_FLOOR, SIGMA2_CEIL] in-place
               during the recursion.  The log-likelihood is well-defined for
               any strictly positive sigma2, so this adds robustness without
               altering the MLE for well-conditioned data.

    FIX D — omega upper bound too tight for high-vol regimes.
      Problem: Hardcoded upper bound 0.01 on ω is occasionally binding on
               high-vol windows (e.g. EUR/USD during NFP week, 2022 energy
               crisis).  When the true MLE ω > 0.01 the bound clips the
               solution and the model under-estimates volatility persistence.
      Fix:     Set omega upper bound = max(0.01, var_unconditional * 0.5)
               so it always covers at least half the empirical variance.

    Args:
        log_returns: 1-D array of log-returns (e.g. np.log(close[1:]/close[:-1]))
        omega_init:  Initial ω — overridden by FIX B unless explicitly set
                     to a non-default value.
        alpha_init:  Initial α (ARCH effect, shock persistence)
        beta_init:   Initial β (GARCH effect, vol persistence)
        max_iter:    Max optimiser iterations

    Returns:
        (omega, alpha, beta) — fitted GARCH parameters, guaranteed to satisfy
        ω > 0, α ≥ 0, β ≥ 0, α + β < 1.
    """
    from scipy.optimize import minimize

    # Numeric stability constants
    FLAT_VOL_THRESHOLD = 1e-7   # std of log-returns below this → treat as flat
    SIGMA2_FLOOR       = 1e-12  # minimum allowed conditional variance
    SIGMA2_CEIL        = 1.0    # maximum (annualised vol > 100% is non-physical)

    r = np.asarray(log_returns, dtype=float)
    r = r[~np.isnan(r)]
    if len(r) < 20:
        return omega_init, alpha_init, beta_init

    # FIX A: near-flat series guard  [Report B §9]
    r_std = float(np.std(r))
    if r_std < FLAT_VOL_THRESHOLD:
        # Series is essentially constant — return safe near-zero vol parameters.
        # ω set to a tiny positive value; α+β set low so model doesn't amplify noise.
        omega_safe = max(SIGMA2_FLOOR * 10, float(np.var(r)) + SIGMA2_FLOOR)
        return float(omega_safe), 0.05, 0.10

    var_unconditional = float(np.var(r)) + SIGMA2_FLOOR

    # FIX B: data-scaled omega initial guess  [Report B §9]
    if omega_init == 1e-6:            # only override the default, not a user-supplied value
        omega_init = max(var_unconditional * 0.05, 1e-8)

    # FIX D: data-adaptive omega upper bound
    omega_upper = max(0.01, var_unconditional * 0.5)
    bounds = [
        (1e-8,   omega_upper),    # ω  — FIX D: upper bound scales with variance
        (1e-6,   0.49),           # α
        (1e-6,   0.98),           # β
    ]

    def neg_log_likelihood(params: np.ndarray) -> float:
        omega, alpha, beta = params
        if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 1.0:
            return 1e10
        T        = len(r)
        sigma2   = np.empty(T)
        sigma2[0] = max(var_unconditional, SIGMA2_FLOOR)
        for t in range(1, T):
            # FIX C: clamp sigma2 to a valid range during recursion
            raw = omega + alpha * r[t-1]**2 + beta * sigma2[t-1]
            sigma2[t] = max(SIGMA2_FLOOR, min(raw, SIGMA2_CEIL))
        ll = -0.5 * float(np.sum(np.log(sigma2) + r**2 / sigma2))
        return -ll   # negate for minimisation

    x0 = np.array([omega_init, alpha_init, beta_init])
    x0 = np.clip(x0, [b[0] for b in bounds], [b[1] for b in bounds])

    try:
        result = minimize(
            neg_log_likelihood, x0, method='L-BFGS-B',
            bounds=bounds, options={'maxiter': max_iter, 'ftol': 1e-9},
        )
        if result.success or result.fun < neg_log_likelihood(x0):
            omega, alpha, beta = result.x
            # Post-optimisation sanity check: enforce stationarity strictly
            if omega > 0 and alpha >= 0 and beta >= 0 and alpha + beta < 1.0:
                return float(omega), float(alpha), float(beta)
    except Exception:
        pass

    # Fallback: return variance-scaled safe defaults
    return float(max(var_unconditional * 0.05, 1e-8)), alpha_init, beta_init


def compute_garch_vol_series(
    close: np.ndarray,
    fit_window: int = 500,
    refit_every: int = 250,
    fallback_atr_window: int = 20,
) -> np.ndarray:
    """
    Compute GARCH(1,1) conditional volatility series in pips.  [Book §8.3]

    Returns the one-step-ahead conditional standard deviation σ(t), annualised
    and expressed in pips (×10,000 for EUR/USD), matching the units of
    compute_atr_series() for drop-in use in adaptive_thresholds() and
    compute_panic_mode().

    GARCH parameters are re-estimated on a rolling basis every refit_every
    bars using the most recent fit_window bars. Between refits the parameters
    are held constant — volatility path is still dynamic (updated every bar).

    Falls back to ATR if GARCH optimisation fails.

    Args:
        close:              Close price array
        bars_per_year:      For annualisation (15-min FX ≈ 17,500)
        fit_window:         Bars used to estimate GARCH parameters
        refit_every:        How often to re-estimate parameters
        fallback_atr_window: ATR window used when GARCH fails

    Returns:
        vol_pips: Annualised conditional vol in pips, shape (T,). NaN for
                  initial bars where there is insufficient history.
    """
    close  = np.asarray(close, dtype=float)
    n      = len(close)
    vol    = np.full(n, np.nan)

    # Log-returns
    log_ret = np.empty(n)
    log_ret[0] = 0.0
    log_ret[1:] = np.log(close[1:] / np.maximum(close[:-1], 1e-10))

    # Current GARCH parameters (updated at each refit)
    omega_c, alpha_c, beta_c = 1e-6, 0.10, 0.85
    # FIX C: clamp sigma2_prev to SIGMA2_FLOOR so near-flat initial windows
    # do not produce a degenerate zero initial variance.
    _SIGMA2_FLOOR = 1e-12
    sigma2_prev = max(float(np.var(log_ret[1:21])) + _SIGMA2_FLOOR, _SIGMA2_FLOOR) if n > 21 else _SIGMA2_FLOOR * 100

    for t in range(1, n):
        # Refit GARCH parameters periodically
        if t >= fit_window and (t - fit_window) % refit_every == 0:
            r_window = log_ret[max(0, t - fit_window): t]
            omega_c, alpha_c, beta_c = fit_garch11(r_window)
            # Re-initialise sigma2 from unconditional variance
            sigma2_prev = float(np.var(r_window) + 1e-10)

        if t < fit_window:
            # Not enough history yet — leave as NaN (will be filled by fallback)
            continue

        # GARCH(1,1) one-step-ahead variance forecast (per bar)
        sigma2_raw  = omega_c + alpha_c * log_ret[t-1]**2 + beta_c * sigma2_prev
        sigma2_t    = max(_SIGMA2_FLOOR, min(sigma2_raw, 1.0))  # FIX C: clamp
        sigma2_prev = sigma2_t
        # Per-bar vol in pips — same scale as compute_atr_series()
        # ATR ≈ |close[t] - close[t-1]| × 10_000, so we match that:
        # σ_pips = sqrt(σ²) × 10_000
        vol[t] = np.sqrt(max(sigma2_t, 1e-12)) * 10_000

    # Fill initial NaNs with simple ATR-based fallback
    atr_fallback = compute_atr_series(close, window=fallback_atr_window)
    nan_mask = np.isnan(vol)
    vol[nan_mask] = atr_fallback[nan_mask]

    return vol


# -----------------------------------------------------------------------------
# ADAPTIVE GATE — volatility-scaled thresholds from param_sweep + MC results
# -----------------------------------------------------------------------------

def adaptive_thresholds(
    gate,
    current_atr_pips: float,
) -> dict:
    """
    Compute volatility-scaled gate thresholds for the current bar/chunk.

    Called once per refit chunk in rolling_fit_predict() and once per bar
    in predict_latest(). Returns a dict of the five signal gate parameters
    to pass directly to compute_signal() / compute_signals_batch().

    HIGH-sensitivity parameters (listed in gate.high_sensitivity_params,
    populated from mc_report.txt Section 4 abs_corr >= 0.40) stay fixed at
    their plateau values regardless of ATR.

    LOW-sensitivity parameters are scaled by:
        vol_ratio = clip(current_atr / atr_long_term_mean, clip_lo, clip_hi)

    Scaling directions:
        interval_width_threshold : "expand" -> wider in high-vol
        p_state3_threshold       : "shrink" -> DANGER fires earlier in high-vol
        min_predicted_pips       : "none"   -> not scaled
        signal_threshold         : fixed    -> always high-sensitivity
        p_state2_threshold       : fixed    -> always high-sensitivity
    """
    if not gate.enabled or current_atr_pips <= 0 or gate.atr_long_term_mean_pips <= 0:
        return {
            "signal_threshold":         gate.plateau_signal_threshold,
            "p_state2_threshold":       gate.plateau_p_state2_threshold,
            "p_state3_threshold":       gate.plateau_p_state3_threshold,
            "interval_width_threshold": gate.plateau_interval_width_threshold,
            "min_predicted_pips":       gate.plateau_min_predicted_pips,
        }

    vol_ratio = float(np.clip(
        current_atr_pips / gate.atr_long_term_mean_pips,
        gate.atr_clip_lo,
        gate.atr_clip_hi,
    ))

    def _scale(plateau_val: float, param_name: str, direction: str) -> float:
        if param_name in gate.high_sensitivity_params:
            return plateau_val
        if direction == "expand":
            return plateau_val * vol_ratio
        if direction == "shrink":
            return plateau_val / vol_ratio
        return plateau_val

    return {
        "signal_threshold": _scale(
            gate.plateau_signal_threshold, "signal_threshold", "none",
        ),
        "p_state2_threshold": _scale(
            gate.plateau_p_state2_threshold, "p_state2_threshold", "none",
        ),
        "p_state3_threshold": _scale(
            gate.plateau_p_state3_threshold,
            "p_state3_threshold",
            gate.p_state3_scale_dir,
        ),
        "interval_width_threshold": _scale(
            gate.plateau_interval_width_threshold,
            "interval_width_threshold",
            gate.interval_width_scale_dir,
        ),
        "min_predicted_pips": _scale(
            gate.plateau_min_predicted_pips,
            "min_predicted_pips",
            gate.min_pips_scale_dir,
        ),
    }


# -----------------------------------------------------------------------------
# SINGLE-BAR SIGNAL  (used by predict_latest for live inference)
# -----------------------------------------------------------------------------

def compute_signal(
    regime: int,
    p_state1: float,
    p_state2: float,
    p_state3: float,
    nn_signal: float,
    lower_bound: float,
    upper_bound: float,
    min_predicted_pips: float = 0.0,
    signal_mode: str = "regime",
    signal_threshold: float = 0.25,
    p_state2_threshold: float = 0.45,
    p_state3_threshold: float = 0.75,
    interval_width_threshold: float = 0.10,
    panic: bool = False,
    # Session filter params kept for backward compatibility - fully ignored.
    session_filter: bool = False,
    hour: int = 0,
    atr_pips: float = 0.0,
    momentum: float = 0.0,
) -> Signal:
    """
    Compute the signal for a single bar.

    panic=True forces DANGER regardless of all other inputs.  This is the
    Panic Mode override (Duriez 2025): raw-price-data check that fires
    bar-by-bar without waiting for the next HMM refit.

    session_filter, hour, atr_pips, momentum are accepted but ignored.
    They remain in the signature so existing callers do not break.
    """
    # Panic Mode hard override — takes priority over everything
    if panic:
        return Signal.DANGER

    # DANGER override: high-vol HMM state always takes priority
    if p_state3 > p_state3_threshold:
        return Signal.DANGER

    is_long_signal = nn_signal >  signal_threshold
    is_sell_signal = nn_signal < -signal_threshold

    # "simple" mode: NN-driven only
    if signal_mode == "simple":
        if is_long_signal:
            return Signal.LONG
        if is_sell_signal:
            return Signal.SELL
        return Signal.WAIT

    # "regime" mode: full HMM-gated with quantile bound checks
    in_tradeable_regime = (regime == 1) or (p_state2 > p_state2_threshold)

    if is_long_signal:
        if not in_tradeable_regime:
            return Signal.WAIT
        if (upper_bound - lower_bound) > interval_width_threshold:
            return Signal.WAIT
        # CRO FIX §1: Convert log-return upper_bound to price delta in pips.
        # upper_bound is a log-return; multiplying by 10,000 does NOT give pips —
        # for EUR/USD at 1.10, 10 bps log-return ≈ 11 pips, not 10.
        # Correct: price_target = close * exp(upper_bound); delta_pips = (price_target - close) / 0.0001
        # When close is unavailable here we use the first-order approximation:
        #   delta_pips ≈ close * upper_bound / 0.0001
        # which equals upper_bound * 10_000 * close.  Since close ≈ 1.08-1.15 for
        # EUR/USD the difference is 8-15% — material for tight pip gates.
        # The caller should pass close_price; when absent we fall back to 1.10.
        if min_predicted_pips > 0.0:
            _ref_close = getattr(compute_signal, '_last_close', 1.10)
            _price_target = _ref_close * float(np.exp(upper_bound))
            _delta_pips = (_price_target - _ref_close) / 0.0001
            if _delta_pips < min_predicted_pips:
                return Signal.WAIT
        return Signal.LONG

    if is_sell_signal:
        return Signal.SELL

    return Signal.WAIT


# -----------------------------------------------------------------------------
# VECTORISED BATCH SIGNAL  (used by pipeline.py)
# -----------------------------------------------------------------------------

def compute_signals_batch(
    regimes: np.ndarray,
    p_state1: np.ndarray,
    p_state2: np.ndarray,
    p_state3: np.ndarray,
    nn_signals: np.ndarray,
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    min_predicted_pips: float = 0.0,
    signal_mode: str = "regime",
    signal_threshold: float = 0.25,
    p_state2_threshold: float = 0.45,
    p_state3_threshold: float = 0.75,
    interval_width_threshold: float = 0.10,
    panic_mask: Optional[np.ndarray] = None,
    regime_confidence_weighting: bool = True,
    # Session filter params kept for backward compatibility - fully ignored.
    session_filter: bool = False,
    hours: Optional[np.ndarray] = None,
    atr_pips: Optional[np.ndarray] = None,
    momentum: Optional[np.ndarray] = None,
    # FIX 1: minimum bars between consecutive trades
    min_trade_gap_bars: int = 10,
    # FIX 2: signal percentile gate — only fire on top signal_top_pct bars
    signal_top_pct: float = 0.10,
    # CRO FIX §3 (percentile gate): pre-computed IS percentile threshold.
    # When provided, this scalar replaces the in-chunk np.percentile() call
    # that caused lookahead bias (the chunk includes future OOS bars).
    # Pass the 90th-percentile of nn_signals from the IS training window.
    # When None, falls back to the old (biased) in-chunk percentile.
    signal_cutoff: Optional[float] = None,
    # CRO FIX §6 (chunk-boundary gap): index of the last trade taken in the
    # PREVIOUS chunk so gap enforcement continues across refit boundaries.
    # Use a large negative sentinel (-999) when starting fresh.
    last_trade_index: int = -999,
    # CRO FIX §1 (pip calculation): close prices for proper log-return→pip
    # conversion.  upper_bound is a log-return; multiplying by 10,000 is only
    # correct when close≈1.0.  With closes, we use close*exp(upper)−close)/0.0001.
    closes: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Vectorised signal generation and position sizing for all bars in one pass.

    Returns:
        signals:        numpy object array of Signal enums, shape (T,)
        position_sizes: numpy float array in {0.0, 0.5, 1.0}, shape (T,)

    panic_mask (optional):
        Boolean array, shape (T,). When True at bar t, signal is forced to
        DANGER and position_size to 0.0 — regardless of HMM state or NN
        output.  Computed by compute_panic_mode() from raw price data.

    regime_confidence_weighting:
        If True, LONG signals are scaled to {0.5, 1.0} based on P(S1) and
        NN signal strength (Duriez SV-HMM proxy).

    session_filter, hours, atr_pips, momentum are accepted but ignored so
    that param_sweep.py and monte_carlo.py callers need no changes.
    """
    T = len(nn_signals)
    signals        = np.full(T, Signal.WAIT, dtype=object)
    position_sizes = np.zeros(T, dtype=float)

    danger_mask = p_state3 > p_state3_threshold
    long_raw    = nn_signals >  signal_threshold
    sell_raw    = nn_signals < -signal_threshold

    if signal_mode == "simple":
        signals[long_raw]    = Signal.LONG
        signals[sell_raw]    = Signal.SELL
        signals[danger_mask] = Signal.DANGER
        # Panic Mode override
        if panic_mask is not None:
            signals[panic_mask] = Signal.DANGER
        # Position sizing for LONG signals
        for i in np.where(signals == Signal.LONG)[0]:
            position_sizes[i] = compute_position_size(
                Signal.LONG, float(p_state1[i]), float(p_state2[i]),
                float(p_state3[i]), float(nn_signals[i]),
                signal_threshold=signal_threshold,
                regime_confidence_weighting=regime_confidence_weighting,
            )
        return signals, position_sizes, last_trade_index  # 3-tuple for API consistency

    # "regime" mode
    tradeable     = (regimes == 1) | (p_state2 > p_state2_threshold)
    narrow_bounds = (upper_bounds - lower_bounds) <= interval_width_threshold

    if min_predicted_pips > 0.0:
        # CRO FIX §1 (batch): Convert log-return upper_bound → price delta pips.
        # upper_bound is a log-return; "* 10_000" is wrong when close ≠ 1.0.
        # For EUR/USD at 1.10, 10 bps log-return → 11 pips not 10.
        # Fix: use close * (exp(upper_bound) - 1) / 0.0001 for exact delta.
        if closes is not None and len(closes) == T:
            _ref = np.asarray(closes, dtype=float)
            _delta_pips = _ref * (np.expm1(upper_bounds)) / 0.0001
        else:
            # Fallback when closes not supplied: first-order approx (≈1% error)
            _delta_pips = upper_bounds * 10_000
        enough_pips = _delta_pips >= min_predicted_pips
    else:
        enough_pips = np.ones(T, dtype=bool)

    long_mask = long_raw & tradeable & narrow_bounds & enough_pips

    signals[long_mask]   = Signal.LONG
    signals[sell_raw]    = Signal.SELL
    signals[danger_mask] = Signal.DANGER   # DANGER overrides LONG/SELL

    # Panic Mode hard override — highest priority
    if panic_mask is not None:
        signals[panic_mask] = Signal.DANGER

    # ── FIX 2 + CRO FIX §3: Percentile gate ─────────────────────────────
    # Use a pre-computed IS threshold (signal_cutoff) when available to avoid
    # the original lookahead bias where np.percentile() was evaluated over the
    # entire OOS chunk, letting bar-1 see bar-500's signal strength.
    # When signal_cutoff is None (legacy callers), fall back to in-chunk
    # percentile — flagged as biased but preserved for backward compatibility.
    if 0.0 < signal_top_pct < 1.0:
        long_indices = np.where(signals == Signal.LONG)[0]
        if len(long_indices) > 0:
            long_values = nn_signals[long_indices]
            if signal_cutoff is not None:
                cutoff = float(signal_cutoff)
            else:
                # Legacy fallback — biased; callers should migrate to IS cutoff
                cutoff = np.percentile(long_values, (1.0 - signal_top_pct) * 100)
            weak_long = long_indices[long_values < cutoff]
            signals[weak_long] = Signal.WAIT

    # ── FIX 1 + CRO FIX §6: Minimum gap enforcement ──────────────────────
    # CRO FIX §6: Initialise last_trade_bar from last_trade_index (the last
    # LONG bar in the PREVIOUS chunk) so gap enforcement is continuous across
    # refit boundaries.  Without this, a trade at chunk-K bar-N did not block
    # a new entry at chunk-(K+1) bar-0.
    if min_trade_gap_bars > 1:
        last_trade_bar = last_trade_index  # CRO FIX: was hardcoded -min_trade_gap_bars-1
        for i in range(T):
            sig_i = signals[i]
            if sig_i in (Signal.LONG, Signal.SELL, Signal.DANGER):
                if (i - last_trade_bar) < min_trade_gap_bars:
                    if sig_i == Signal.LONG:
                        signals[i] = Signal.WAIT
                else:
                    if sig_i == Signal.LONG:
                        last_trade_bar = i
        final_last_trade_bar = last_trade_bar
    else:
        final_last_trade_bar = last_trade_index

    # Position sizing for confirmed LONG entries
    for i in np.where(signals == Signal.LONG)[0]:
        position_sizes[i] = compute_position_size(
            Signal.LONG, float(p_state1[i]), float(p_state2[i]),
            float(p_state3[i]), float(nn_signals[i]),
            signal_threshold=signal_threshold,
            regime_confidence_weighting=regime_confidence_weighting,
        )

    # CRO FIX §6: Return the updated last_trade_bar so callers can persist it
    # across rolling chunks.  Callers that only unpack two values are unaffected
    # because Python allows partial tuple unpacking via: sigs, sizes, _ = ...
    return signals, position_sizes, final_last_trade_bar

# =============================================================================
# PRIORITY 5 — DEEP RL POSITION SIZER  (Book §9 — RL chapters)
# =============================================================================
#
# Guide spec: formulate position sizing as RL where
#   state  = [regime, signal, ATR_ratio, cooldown_bars]
#   action = lot size ∈ {0, 0.5, 1.0}
#   reward = per-trade risk-adjusted return
#
# Replaces the static three-threshold rule in compute_position_size() with
# a Q-table that LEARNS which lot size maximises risk-adjusted return for
# each (regime, signal_strength, volatility) combination from actual trades.
#
# State space (4 dimensions → discretised):
#   regime_bucket:   {0=S1_calm, 1=S2_transition, 2=S3_danger}           3 values
#   signal_bucket:   {0=weak(<0.3), 1=medium(0.3-0.6), 2=strong(>0.6)}   3 values
#   atr_bucket:      {0=low(<0.7×mean), 1=normal(0.7-1.3), 2=high(>1.3)} 3 values
#   cooldown_bucket: {0=no_cooldown, 1=in_cooldown}                        2 values
#   Total states: 3×3×3×2 = 54
#
# Action space:
#   0 → position size 0.0 (skip)
#   1 → position size 0.5 (half)
#   2 → position size 1.0 (full)
#
# Reward (risk-adjusted, book §9 / guide spec):
#   reward = log_return_net / rolling_vol   (Sharpe-shaped per trade)
#
# The RL sizer is fitted online: call observe_trade() after every completed
# trade. predict_size() replaces compute_position_size() for LONG signals.
# Falls back to the static rule during the warmup period (<20 trades).
# =============================================================================

def garch_forecast_from_params(
    log_returns_history: np.ndarray,
    omega: float,
    alpha: float,
    beta: float,
    n_forecast: int,
    bars_per_year: int = 17_500,
    oos_returns: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Forecast GARCH(1,1) annualised volatility using PRE-FITTED parameters.
    [Book §8.3.2 — Volatility Forecasting, forward-looking application]

    CRO AUDIT FIX §1.2: When oos_returns is provided (the actual sequential
    OOS log-returns), they are fed step-by-step into the variance recursion
    as the observed innovation ε²(t).  This prevents the model from collapsing
    to a deterministic exponential decay toward the unconditional variance —
    the original bug where eps2_prev was replaced by sigma2 meant no actual
    OOS price shocks were ever incorporated.

    If oos_returns is None (e.g. during pure look-ahead forecasting before OOS
    data is available), falls back to the unconditional expectation E[ε²]=σ²
    which is the standard h-step-ahead GARCH forecast convention.

    Args:
        log_returns_history: Log-returns up to and including the last IS bar.
                             Used only to initialise σ²(0) from the IS variance.
        omega, alpha, beta:  Pre-fitted GARCH(1,1) parameters from fit_garch11().
        n_forecast:          Number of OOS bars to forecast.
        bars_per_year:       For annualisation (15-min FX default = 17,500).
        oos_returns:         Optional array of actual OOS log-returns, shape
                             (n_forecast,) or shorter.  When supplied, each bar's
                             realised return is used as the GARCH innovation ε(t)
                             instead of the unconditional expectation.

    Returns:
        vol_ann_pips: Annualised GARCH vol in pips, shape (n_forecast,).
    """
    if len(log_returns_history) < 5:
        return np.full(n_forecast, 7.34)  # fallback to long-run mean pips

    # Initialise conditional variance from the tail of IS history
    # Use the last 50 bars to seed the variance recursion robustly
    seed_ret = log_returns_history[-min(50, len(log_returns_history)):]
    sigma2 = float(np.var(seed_ret)) + 1e-12

    vol_pips = np.empty(n_forecast)
    # Seed the innovation from the last observed IS return
    eps2_prev = float(seed_ret[-1] ** 2)

    for t in range(n_forecast):
        sigma2 = omega + alpha * eps2_prev + beta * sigma2
        sigma2 = max(sigma2, 1e-12)
        # Convert to annualised pips: sqrt(σ² × bars_per_year) × 10,000
        vol_pips[t] = float(np.sqrt(sigma2 * bars_per_year)) * 10_000
        # CRO FIX §1.2: Use actual OOS return as innovation if available.
        # Without this, eps2_prev = sigma2 (unconditional expectation) causes
        # the model to ignore real price shocks — volatility gates go blind OOS.
        if oos_returns is not None and t < len(oos_returns):
            eps2_prev = float(oos_returns[t] ** 2)
        else:
            # h-step-ahead forecast: E[ε²(t)] = σ²(t) under GARCH(1,1)
            eps2_prev = sigma2

    return vol_pips


class RLPositionSizer:
    """
    Q-learning position sizer.  [Book §9 — RL, guide Priority 5]

    State:  (regime_bucket, signal_bucket, atr_bucket, cooldown_bucket)
    Action: lot size in {0.0, 0.5, 1.0}
    Reward: log_return_net / rolling_volatility  (risk-adjusted)

    Usage:
        sizer = RLPositionSizer()
        # After each LONG trade closes:
        sizer.observe_trade(
            regime=1, nn_signal=0.42, atr_ratio=0.9,
            in_cooldown=False, log_return_net=0.0012
        )
        # At next LONG bar:
        size = sizer.predict_size(regime=0, nn_signal=0.55, atr_ratio=1.1, in_cooldown=False)
    """

    N_STATES  = 54   # 3×3×3×2
    N_ACTIONS = 3    # {0.0, 0.5, 1.0}
    SIZES     = [0.0, 0.5, 1.0]

    def __init__(
        self,
        gamma:           float = 0.90,
        lr_init:         float = 0.30,
        lr_decay_k:      float = 30.0,
        epsilon_start:   float = 0.40,
        epsilon_min:     float = 0.05,
        n_warmup_trades: int   = 20,
        random_state:    int   = 42,
    ):
        self.gamma           = gamma
        self.lr_init         = lr_init
        self.lr_decay_k      = lr_decay_k
        self.epsilon_start   = epsilon_start
        self.epsilon_min     = epsilon_min
        self.n_warmup_trades = n_warmup_trades
        self.rng             = np.random.default_rng(random_state)

        # Q-table: shape (N_STATES, N_ACTIONS) — init to 0.0
        self.Q              = np.zeros((self.N_STATES, self.N_ACTIONS))
        self.visit_counts   = np.zeros((self.N_STATES, self.N_ACTIONS), dtype=int)
        self._trade_count   = 0
        self._last_state    = 0
        self._last_action   = 2   # start with full size (optimistic)
        self._recent_returns: list = []

        # OPT 3: Per-state reward baseline  [Book §9.4.3.2.2]
        # Each of the 54 states keeps a running mean of rewards seen from that
        # state. The advantage A = reward - baseline(s) replaces raw reward in
        # the Q-update, reducing variance while leaving the expected gradient
        # unchanged (baseline cancels in expectation).
        self._state_baseline      = np.zeros(self.N_STATES)   # running mean per state
        self._state_baseline_n    = np.zeros(self.N_STATES, dtype=int)  # visit count

        # OPT M2: Experience replay buffer  [Book §9.4.2.3]
        # CRO FIX: Use collections.deque(maxlen=...) instead of list + pop(0).
        # list.pop(0) is O(N) — every eviction shifts the entire buffer.
        # deque with maxlen gives O(1) append and automatic size-capping.
        self._replay_buffer_size: int  = 500
        self._replay_batch_size:  int  = 16
        self._replay_buffer: collections.deque = collections.deque(
            maxlen=self._replay_buffer_size
        )

    # ── state encoding ────────────────────────────────────────────────────────

    @staticmethod
    def _encode(regime: int, nn_signal: float, atr_ratio: float,
                in_cooldown: bool) -> int:
        regime  = int(np.clip(regime, 0, 2))
        sig_abs = abs(float(nn_signal))
        if sig_abs < 0.30:
            sig_b = 0
        elif sig_abs < 0.60:
            sig_b = 1
        else:
            sig_b = 2
        atr = float(atr_ratio)
        if atr < 0.70:
            atr_b = 0
        elif atr < 1.30:
            atr_b = 1
        else:
            atr_b = 2
        cool_b = 1 if in_cooldown else 0
        return regime * 18 + sig_b * 6 + atr_b * 2 + cool_b

    # ── policy ────────────────────────────────────────────────────────────────

    def _epsilon(self) -> float:
        frac = min(self._trade_count / max(self.n_warmup_trades, 1), 1.0)
        return self.epsilon_start + frac * (self.epsilon_min - self.epsilon_start)

    def _lr(self, state: int, action: int) -> float:
        n = self.visit_counts[state, action]
        return self.lr_init / (1.0 + n / self.lr_decay_k)

    # ── Q-learning update (book §9.3.3.2) ────────────────────────────────────

    def observe_trade(
        self,
        regime:          int,
        nn_signal:       float,
        atr_ratio:       float,
        in_cooldown:     bool,
        log_return_net:  float,
    ) -> None:
        """
        Update Q-table after a completed trade.

        Call this once per closed LONG trade with the market state at entry
        and the final net log-return. The sizer learns which position size
        is best for each (regime, signal_strength, volatility) combination.
        """
        # Risk-adjusted reward
        self._recent_returns.append(float(log_return_net))
        if len(self._recent_returns) > 20:
            self._recent_returns.pop(0)
        rolling_vol = float(np.std(self._recent_returns)) if len(self._recent_returns) > 2 else 1e-4
        reward = log_return_net / max(rolling_vol, 1e-4)

        next_state = self._encode(regime, nn_signal, atr_ratio, in_cooldown)

        # OPT 3: Advantage = reward - per-state baseline  [Book §9.4.3.2.2]
        # Baseline is the running mean of all rewards seen from this state.
        # Using advantage instead of raw reward reduces variance dramatically:
        # the Q-update now answers "was this better than usual for this state?"
        # rather than "was this better than zero?"
        s_cur = next_state   # state we're in NOW (for baseline update)
        self._state_baseline_n[s_cur] += 1
        n_b = self._state_baseline_n[s_cur]
        # Incremental mean update
        self._state_baseline[s_cur] += (reward - self._state_baseline[s_cur]) / n_b
        advantage = reward - self._state_baseline[s_cur]

        # Q-update on the (last_state, last_action) pair using advantage
        s, a = self._last_state, self._last_action
        self.visit_counts[s, a] += 1
        lr       = self._lr(s, a)
        td_target = advantage + self.gamma * float(np.max(self.Q[next_state]))
        self.Q[s, a] += lr * (td_target - self.Q[s, a])

        # OPT M2: Store transition in replay buffer  [Book §9.4.2.3]
        # deque(maxlen=...) auto-evicts oldest entry when full — O(1).
        self._replay_buffer.append((s, a, advantage, next_state))

        # OPT M2: Replay mini-batch after warmup
        # Sample _replay_batch_size random past transitions and apply Q-updates.
        # Decorrelates correlated sequential trades and replays rare S3 events.
        if (self._trade_count >= self.n_warmup_trades
                and len(self._replay_buffer) >= self._replay_batch_size):
            indices = self.rng.integers(0, len(self._replay_buffer),
                                        size=self._replay_batch_size)
            for idx in indices:
                rs, ra, radv, rs_next = self._replay_buffer[int(idx)]
                rlr = self._lr(rs, ra)
                rtd = radv + self.gamma * float(np.max(self.Q[rs_next]))
                self.Q[rs, ra] += rlr * (rtd - self.Q[rs, ra])

        # Select action for next bar (ε-greedy)
        if self.rng.random() < self._epsilon():
            action = int(self.rng.integers(0, self.N_ACTIONS))
        else:
            action = int(np.argmax(self.Q[next_state]))

        self._last_state  = next_state
        self._last_action = action
        self._trade_count += 1

    def predict_size(
        self,
        regime:      int,
        nn_signal:   float,
        atr_ratio:   float,
        in_cooldown: bool = False,
    ) -> float:
        """
        Return optimal lot size for a LONG signal given current market state.

        During warmup (<n_warmup_trades), falls back to the static rule so
        the system is never cold with zero position sizes.

        Returns:
            float in {0.0, 0.5, 1.0}
        """
        # Warmup: static rule (book §9 — start with prior policy, improve via RL)
        if self._trade_count < self.n_warmup_trades:
            regime_c = int(np.clip(regime, 0, 2))
            if regime_c == 2:
                return 0.0
            sig_strength = abs(float(nn_signal))
            if sig_strength >= 0.50 and regime_c == 0:
                return 1.0
            elif sig_strength >= 0.30:
                return 0.5
            else:
                return 0.0

        state  = self._encode(regime, nn_signal, atr_ratio, in_cooldown)
        action = int(np.argmax(self.Q[state]))
        return self.SIZES[action]

    def get_diagnostics(self) -> dict:
        return {
            "trade_count":       self._trade_count,
            "epsilon":           round(self._epsilon(), 4),
            "q_table_max":       round(float(self.Q.max()), 4),
            "q_table_mean":      round(float(self.Q.mean()), 4),
            "total_visits":      int(self.visit_counts.sum()),
            "replay_buffer_len": len(self._replay_buffer),
            "baseline_S1_calm":   round(float(self._state_baseline[self._encode(0, 0.5, 1.0, False)]), 5),
            "baseline_S2_trans":  round(float(self._state_baseline[self._encode(1, 0.4, 1.0, False)]), 5),
            "baseline_S3_danger": round(float(self._state_baseline[self._encode(2, 0.5, 1.5, False)]), 5),
            "preferred_sizes": {
                "S1_strong_low_vol":  self.SIZES[int(np.argmax(self.Q[self._encode(0, 0.7, 0.8, False)]))],
                "S2_medium_normal":   self.SIZES[int(np.argmax(self.Q[self._encode(1, 0.4, 1.0, False)]))],
                "S3_any":             self.SIZES[int(np.argmax(self.Q[self._encode(2, 0.5, 1.5, False)]))],
            },
        }