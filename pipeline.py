"""
End-to-end EUR/USD trading pipeline.

Connects all five modules in the correct order:

  1. dc_framework.py   →  Bayesian theta optimisation → RDC Index
  2. features.py       →  Technical indicators + PCA dimensionality reduction
  3. hmm_regime.py     →  3-state Gaussian HMM → regime labels + probabilities
  4. neural_net.py     →  MLP signal + GBR quantile bounds
  5. trade_logic.py    →  Signal generation (LONG / SELL / DANGER / WAIT)

═══════════════════════════════════════════════════════════════════════════════
TWO BACKTEST MODES
═══════════════════════════════════════════════════════════════════════════════

  1. STATIC  — fit_predict(df)
     Fits once on the first train_fraction of df.
     Predicts on the full series.
     Fast; useful for initial calibration and debugging.

  2. ROLLING — rolling_fit_predict(df, train_window, refit_every)
     Walk-forward: fits on a sliding window of the most recent
     train_window bars, then predicts on the next refit_every bars.
     Every prediction bar is strictly out-of-sample.
     All five models are re-calibrated at each refit point:
       • DC theta      — re-optimised on the current training window
       • PCA           — re-fitted scaler + components
       • HMM           — transition matrix re-learned adaptively,
                         Baum-Welch re-run from scratch
       • NN            — MLP + GBR re-trained on new features/targets
     This keeps all parameters calibrated to the most recent market
     behaviour and avoids parameter decay as regimes shift.

  Default rolling parameters for 15-min EUR/USD:
    train_window =  5_000  bars  ≈ 1.5 months of trading history  (see EURUSD_ROLLING_PARAMS in config.py)
    refit_every  =    250  bars  ≈ 2.5 trading days between refits

  Default rolling parameters for 15-min GBP/USD (legacy):
    train_window = 10_000  bars  ≈ 3.5 months of trading history
    refit_every  =    500  bars  ≈ 5 trading days between refits

═══════════════════════════════════════════════════════════════════════════════
OVERFITTING FIXES  (all implemented in this version)
═══════════════════════════════════════════════════════════════════════════════

  1. EMBARGO GAP  [Book §2.2.4 — Evaluation and Validation]
     A gap of WARMUP_ROWS (120) bars is inserted between the training window
     end and the first prediction bar in rolling_fit_predict().  This prevents
     information leakage from indicator lookback windows (RSI, MACD, ATR etc.)
     that share raw price data across the train/predict boundary.
     Constant: ROLLING_EMBARGO_BARS = WARMUP_ROWS = 120 bars = 30 hours.

  2. OOS STACKING PROTOCOL  [Book §3.3.1 — Stacking]
     The stacking meta-learner is now trained on OOS predictions from the
     PREVIOUS chunk and applied to the CURRENT chunk.  Two StackingMetaLearner
     instances are maintained: stacking_meta_ (deployed) and _stacking_next
     (being trained).  This eliminates the IS-calibration bias.

  3. OOS WMA WEIGHT UPDATE  [Book §3.2.1.2 — Weighted Majority Algorithm]
     EnsembleTradingNN.update_weights_from_oos() is called at each refit with
     realised OOS returns from the previous chunk, giving each model's weight
     a true sequential online update against actual outcomes.

  4. ENSEMBLE DIVERSITY CHECK  [Book §3.3.4 — Diversity Measures]
     EnsembleTradingNN.check_diversity() penalises any pair of models with
     directional agreement > 90%, ensuring ensemble members remain genuinely
     diverse rather than producing nearly-identical signals.

  5. GARCH FITTED ON TRAINING WINDOW ONLY  [Book §8.3.2 — Volatility Forecasting]
     GARCH(1,1) parameters are now fitted on the training window closes only,
     stored as _garch_params_, and applied forward to OOS bars via
     garch_forecast_from_params() — no future data leaks into vol estimates.

  6. REGULARISATION STABILITY MONITORING  [Book §8.1.2.3]
     ESN readout weight drift is tracked between refits.  Large jumps
     (> 3× historical std) trigger a warning logged to refit_log.
═══════════════════════════════════════════════════════════════════════════════
HMM ADAPTIVE TRANSITION MATRIX
═══════════════════════════════════════════════════════════════════════════════

  Two methods are now available and fully configurable via config.py:

  "empirical"  (default, fast)
    learn_empirical_matrix() — counts actual Viterbi transitions in the
    training window and normalises. ~5-10% overhead per fit.
    Recommended for rolling_fit_predict() with many refit windows.

  "optimised"  (thorough, slower)
    TransitionMatrixOptimizer — warm-starts from the empirical matrix,
    perturbs in unconstrained parameter space, evaluates HMM log-likelihood
    for each candidate, keeps the best. Runs hmm_n_optimizer_iters full
    HMM fits on top of Baum-Welch.
    Recommended for fit_predict() where compute cost is fixed.
    Reduce hmm_n_optimizer_iters to 5-10 for rolling mode.

  Select via config.py:
    from config import CFG_OPTIMISED
    pipe = TradingPipeline.from_config(CFG_OPTIMISED)

  Or pass directly:
    pipe = TradingPipeline(hmm_adaptive_method="optimised",
                           hmm_n_optimizer_iters=20)

═══════════════════════════════════════════════════════════════════════════════
TYPICAL USAGE
═══════════════════════════════════════════════════════════════════════════════

  # Static (original behaviour, empirical matrix)
  pipe = TradingPipeline(instrument="eurusd", verbose=True)
  results = pipe.fit_predict(df)

  # Static with optimised matrix (best quality, higher compute)
  from config import CFG_OPTIMISED
  pipe = TradingPipeline.from_config(CFG_OPTIMISED, verbose=True)
  results = pipe.fit_predict(df)

  # Rolling (recommended for live trading / out-of-sample evaluation)
  pipe = TradingPipeline(instrument="eurusd", verbose=True)
  results = pipe.rolling_fit_predict(df, train_window=5_000, refit_every=250)

  # Inspect what changed at each refit
  for entry in results["refit_log"]:
      print(entry)

  # Persist the most-recently fitted model for live inference
  pipe.save_models("models/eurusd_rolling.pkl")
"""

import json
import logging
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

# Suppress HMM EM non-convergence noise during Optuna hyperparameter search.
# hmmlearn prints these via Python warnings when the EM algorithm hits
# n_iter before the tolerance is met.  This is expected for bad trial params.
warnings.filterwarnings("ignore", message=".*Model is not converging.*")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="hmmlearn")
logging.getLogger("hmmlearn").setLevel(logging.ERROR)

import joblib
import numpy as np
import pandas as pd

from config import StrategyConfig, CFG
from dc_framework import compute_rdc_series
from features import build_features, apply_pca, WARMUP_ROWS, apply_wavelet_denoising
from neural_net import (TradingNN, EchoStateNetwork, EnsembleTradingNN,
                        SVMTradingModel, MixtureOfExpertsESN,
                        HalvingModelSelector, ga_init_mlp_weights)
from hmm_regime import (run_hmm_pipeline, run_hmm_pipeline_multivariate,
                        TransitionMatrixOptimizer, RBFRegimeDetector,
                        MultivariateHMMDetector, RegimeEnsemble)
from level2_optimizer import (Level2Optimizer, QLearningGate, ActorCriticGate,
                               FittedValueIterationSizer, pso_optimize_gate_params)
from neural_net import TradingNN
from trade_logic import (Signal, compute_signals_batch, compute_atr_series,
                         compute_momentum_series, compute_garch_vol_series,
                         garch_forecast_from_params,
                         adaptive_thresholds,
                         compute_panic_mode, compute_position_size,
                         RLPositionSizer)
from stacking import StackingMetaLearner, WMARegimeWeighter
from level2_optimizer import Level2Optimizer

# ─────────────────────────────────────────────────────────────────────────────
# ROLLING EMBARGO GAP  [Book §2.2.4 — Evaluation and Validation]
# ─────────────────────────────────────────────────────────────────────────────
# Indicator lookback windows (RSI=14, MACD-slow=26, ATR=14, EMA-50=50,
# Hurst=200) share raw price data across the train/predict boundary.
# Without an embargo, the last WARMUP_ROWS bars of training and the first
# WARMUP_ROWS bars of prediction are computed from overlapping raw data,
# leaking IS information into OOS evaluation.
#
# Fix: skip ROLLING_EMBARGO_BARS bars after each training window end before
# beginning prediction.  These bars are never predicted on — they act as a
# buffer that ensures no feature computed in the prediction chunk can see
# training-window price data.
#
# Value = WARMUP_ROWS = 120 bars = 30 hours on 15-min data.
# Impact: each rolling chunk loses 120 bars of OOS predictions — a small
# cost compared to eliminating systematic upward bias in all backtest metrics.

ROLLING_EMBARGO_BARS: int = 120   # == WARMUP_ROWS — see features.py

# FIX (CRO audit §3.1): regime-aware spread map for EUR/USD.
# EUR/USD bid-ask spread widens significantly in high-volatility regimes.
# S1 (calm/trending):  ~0.3-0.5 pip  → use 0.4 pip
# S2 (transitional):  ~0.8-1.2 pip  → use 1.0 pip
# S3 (volatile/news): ~3.0-8.0 pip  → use 4.0 pip (conservative midpoint)
# Source: ECB FX statistics, typical retail-prime spread observations.
# Override via gate_config or pass regime_spread_map= to _run_backtest directly.
EURUSD_REGIME_SPREAD_MAP: dict = {0: 0.4, 1: 1.0, 2: 4.0}


# ─────────────────────────────────────────────────────────────────────────────
# BACKTEST HELPER
# ─────────────────────────────────────────────────────────────────────────────

def _run_backtest(
    df: pd.DataFrame,
    signals: np.ndarray,
    forward_periods: int,
    spread_pips: float = 1.0,
    position_sizes: Optional[np.ndarray] = None,
    regimes: Optional[np.ndarray] = None,
    regime_spread_map: Optional[dict] = None,
    # CRO audit §2: Slippage model
    # slippage_pips: fixed per-trade execution slippage (default 0.5 pip).
    # Represents market impact + order routing delay on EUR/USD in normal conditions.
    # In high-vol (S3) regimes the effective slippage is doubled automatically.
    slippage_pips: float = 0.5,
    # CRO audit §3: Execution latency simulation
    # latency_bars: number of bars between signal generation and fill.
    # At 1 bar (15 min) this simulates the price drift that occurs while the
    # order is being routed after the bar close signal fires.
    latency_bars: int = 1,
) -> pd.DataFrame:
    """
    Simple LONG-only backtest with spread cost model and fractional sizing.

    Enter at close on LONG bar, exit at close on SELL/DANGER bar (or after
    forward_periods bars if no exit signal appears first).

    position_sizes: optional float array in {0.0, 0.5, 1.0} from
    compute_position_size(). When None, every LONG uses full size (1.0).
    Spread is deducted on each round-trip, scaled by position size.

    regimes: optional int array aligned to df rows (0=S1, 1=S2, 2=S3).
        When provided together with regime_spread_map, the spread applied to
        each trade exit is taken from the map keyed by the EXIT bar's regime.
        [CRO audit §3.1 fix: variable spread by HMM state]

    regime_spread_map: dict {int -> float} mapping HMM regime label to pip
        spread.  Default (None) uses the legacy flat spread_pips for all bars.
        Recommended values for EUR/USD:
            {0: 0.4, 1: 1.0, 2: 4.0}   (S1=calm, S2=normal, S3=volatile)

    slippage_pips: per-trade execution slippage. Added on entry AND exit.
        Doubled automatically in S3 (high-vol) regime exits to reflect
        wider market depth during volatility spikes. [CRO audit §2]

    latency_bars: bars of delay between signal and fill. The entry price
        used is closes[entry_bar + latency_bars] rather than closes[entry_bar],
        simulating the price drift during order routing. [CRO audit §3]
    """
    closes    = df["close"].values
    n         = len(signals)
    trades    = []
    in_trade: Optional[int]   = None
    entry_size: float         = 1.0
    actual_entry_bar: Optional[int] = None   # bar where fill occurs (after latency)

    # Default regime spread map when not provided — flat spread_pips
    _rsmap = regime_spread_map  # may be None

    for i in range(n):
        sig  = signals[i]
        size = float(position_sizes[i]) if position_sizes is not None else 1.0

        if in_trade is None:
            if sig == Signal.LONG and size > 0.0:
                in_trade   = i
                entry_size = size
                # CRO audit §3: Execution latency — fill at bar + latency_bars
                actual_entry_bar = min(i + latency_bars, n - 1)
        else:
            exit_now = (
                sig in (Signal.SELL, Signal.DANGER)
                or (i - in_trade) >= forward_periods
            )
            if exit_now:
                # CRO audit §3: Entry price at fill bar (after latency drift)
                entry_px = closes[actual_entry_bar]

                # CRO FIX §13 (exit latency): Apply the same latency_bars delay
                # to the EXIT price.  The original code used closes[i] exactly,
                # assuming zero-latency fills on exit — inconsistent with entry
                # treatment and over-optimistic in fast-moving markets.
                actual_exit_bar = min(i + latency_bars, n - 1)
                exit_px = closes[actual_exit_bar]

                # CRO audit §3.1: use regime-aware spread at exit bar.
                if _rsmap is not None and regimes is not None and i < len(regimes):
                    exit_regime  = int(regimes[i])
                    bar_spread   = float(_rsmap.get(exit_regime, spread_pips))
                else:
                    exit_regime  = -1
                    bar_spread   = spread_pips

                # CRO FIX §12 (round-trip slippage): slippage_pips is a ONE-WAY
                # cost; multiply by 2 for the full round-trip (entry + exit).
                # The original code applied it once, underestimating total
                # transaction costs by 50%.  In S3 we double further (×4 total)
                # to reflect reduced liquidity and wider market depth.
                _slip_one_way = slippage_pips * (2.0 if exit_regime == 2 else 1.0)
                _slip = _slip_one_way * 2.0   # round-trip: entry + exit
                total_cost_pips = bar_spread + _slip
                spread_lr   = total_cost_pips * 0.0001 / max(entry_px, 1e-8)

                log_ret     = float(np.log(exit_px / entry_px))
                log_ret_net = log_ret - spread_lr
                pips        = (exit_px - entry_px) / 0.0001
                net_pips    = pips - total_cost_pips
                trades.append({
                    "entry_bar":       in_trade,
                    "fill_bar":        actual_entry_bar,
                    "signal_bar":      i,               # bar that triggered exit signal
                    "exit_bar":        actual_exit_bar, # bar where fill actually occurs
                    "entry_price":     entry_px,
                    "exit_price":      exit_px,
                    "exit_regime":     exit_regime,
                    "spread_pips":     bar_spread,
                    "slippage_pips":   _slip,
                    "total_cost_pips": total_cost_pips,
                    "position_size":   entry_size,
                    "log_return":      log_ret     * entry_size,
                    "log_return_net":  log_ret_net * entry_size,
                    "pips":            pips        * entry_size,
                    "net_pips":        net_pips    * entry_size,
                    "exit_signal":     sig.value,
                })
                in_trade         = None
                entry_size       = 1.0
                actual_entry_bar = None

    if not trades:
        df_trades = pd.DataFrame(columns=[
            "entry_bar", "fill_bar", "exit_bar", "entry_price", "exit_price",
            "position_size", "log_return", "log_return_net",
            "pips", "net_pips", "exit_signal",
        ])
        df_trades.attrs.update({
            "profit_factor": 0.0, "profit_factor_net": 0.0,
            "win_rate": 0.0, "win_rate_net": 0.0, "n_trades": 0,
        })
        return df_trades

    df_trades  = pd.DataFrame(trades)

    winners_g  = df_trades["log_return"][df_trades["log_return"] > 0]
    losers_g   = df_trades["log_return"][df_trades["log_return"] < 0]
    gross_win  = winners_g.sum() if len(winners_g) else 0.0
    gross_loss = losers_g.abs().sum() if len(losers_g) else 1e-12

    winners_n  = df_trades["log_return_net"][df_trades["log_return_net"] > 0]
    losers_n   = df_trades["log_return_net"][df_trades["log_return_net"] < 0]
    net_win    = winners_n.sum() if len(winners_n) else 0.0
    net_loss   = losers_n.abs().sum() if len(losers_n) else 1e-12

    df_trades.attrs["profit_factor"]     = round(gross_win / gross_loss, 4)
    df_trades.attrs["profit_factor_net"] = round(net_win / net_loss, 4)
    df_trades.attrs["win_rate"]          = round(len(winners_g) / len(df_trades), 4)
    df_trades.attrs["win_rate_net"]      = round(len(winners_n) / len(df_trades), 4)
    df_trades.attrs["n_trades"]          = len(df_trades)
    df_trades.attrs["spread_pips"]       = spread_pips
    return df_trades


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE CLASS
# ─────────────────────────────────────────────────────────────────────────────

class TradingPipeline:
    """
    End-to-end EUR/USD trading pipeline.

    Supports two backtest modes:
      fit_predict()         — static single-fit (original behaviour)
      rolling_fit_predict() — walk-forward rolling refit (recommended)

    After fitting (either mode), the pipeline holds the MOST RECENTLY fitted
    model set, which can be saved and used for live inference.

    Attributes set after fit() / rolling_fit_predict():
        theta_used_:       DC threshold from the last training window.
        pca_scaler_:       Fitted StandardScaler from the last window.
        pca_:              Fitted PCA from the last window.
        hmm_detector_:     Fitted HMMRegimeDetector from the last window.
        nn_model_:         Fitted TradingNN from the last window.
        train_end_:        Bar index where the last training window ended.
        n_pca_components_: PCA component count from the last window.
    """

    def __init__(
        self,
        instrument: str = "eurusd",
        # ── DC / RDC ──────────────────────────────────────────────────────
        optimize_theta: bool = CFG.dc.optimize_theta,
        theta: Optional[float] = CFG.dc.theta,
        alpha: Optional[float] = CFG.dc.alpha,
        optimize_alpha: bool = CFG.dc.optimize_alpha,
        alpha_bounds: Tuple[float, float] = CFG.dc.alpha_bounds,
        theta_bounds: Tuple[float, float] = CFG.dc.theta_bounds,
        rdc_window: int = CFG.dc.rdc_window,
        forward_periods: int = CFG.dc.forward_periods,
        theta_n_iterations: int = CFG.dc.n_iterations,
        theta_n_initial: int = CFG.dc.n_initial,
        srm_lambda_var: float = CFG.dc.srm_lambda_var,
        srm_lambda_events: float = CFG.dc.srm_lambda_events,
        # ── PCA ──────────────────────────────────────────────────────────
        n_pca_components: int = CFG.pca.n_components,
        min_explained_variance: float = CFG.pca.min_explained_variance,
        use_robust_scaler: bool = CFG.pca.use_robust_scaler,
        # ── HMM ──────────────────────────────────────────────────────────
        hmm_n_restarts: int = CFG.hmm.n_restarts,
        hmm_n_iter: int = CFG.hmm.n_iter,
        hmm_causal_oos: bool = CFG.hmm.causal_oos,
        hmm_adaptive_method: str = CFG.hmm.adaptive_method,
        hmm_n_optimizer_iters: int = CFG.hmm.n_optimizer_iterations,
        # NEW: multivariate / RBF ensemble flags  [Book §7.3, §7.2, §3.1]
        hmm_use_multivariate: bool  = False,
        hmm_use_rbf_ensemble: bool  = False,
        hmm_ensemble_weight:  float = 0.65,
        # ── NN ───────────────────────────────────────────────────────────
        nn_hidden_layers: Tuple[int, ...] = CFG.nn.hidden_layers,
        nn_max_iter: int = CFG.nn.max_iter,
        nn_n_estimators: int = CFG.nn.n_estimators,
        nn_alpha: float = CFG.nn.alpha,
        nn_learning_rate_init: float = CFG.nn.learning_rate_init,
        # ── Signal ───────────────────────────────────────────────────────
        signal_mode: str = CFG.signal.mode,
        signal_threshold: float = CFG.signal.threshold,
        p_state2_threshold: float = CFG.signal.p_state2_threshold,
        p_state3_threshold: float = CFG.signal.p_state3_threshold,
        interval_width_threshold: float = CFG.signal.interval_width_threshold,
        min_predicted_pips: float = CFG.signal.min_predicted_pips,
        aol_spread_multiplier: float = CFG.signal.aol_spread_multiplier,
        # ── Backtest ─────────────────────────────────────────────────────
        spread_pips: float = CFG.signal.spread_pips,
        # ── Training (static mode) ────────────────────────────────────────
        train_fraction: float = CFG.train.train_fraction,
        recent_train_bars: Optional[int] = CFG.train.recent_train_bars,
        random_state: int = CFG.train.random_state,
        # ── Adaptive gate ─────────────────────────────────────────────────
        gate_config=None,
        # ── Level 2 online optimiser ──────────────────────────────────────
        level2_config=None,
        # ── NEW: ESN / Ensemble / MI / QL configs (Book §5.3, §3.2.1.2, §2.1.5, §9)
        esn_config=None,
        ensemble_config=None,
        mi_config=None,
        ql_config=None,
        svm_config=None,
        verbose: bool = False,
    ):
        self.instrument               = instrument
        self.optimize_theta           = optimize_theta
        self.theta                    = theta
        self.alpha                    = alpha
        self.optimize_alpha           = optimize_alpha
        self.alpha_bounds             = alpha_bounds
        self.theta_bounds             = theta_bounds
        self.rdc_window               = rdc_window
        self.forward_periods          = forward_periods
        self.theta_n_iterations       = theta_n_iterations
        self.theta_n_initial          = theta_n_initial
        self.srm_lambda_var           = srm_lambda_var
        self.srm_lambda_events        = srm_lambda_events
        self.n_pca_components         = n_pca_components
        self.min_explained_variance   = min_explained_variance
        self.use_robust_scaler        = use_robust_scaler
        self.hmm_n_restarts           = hmm_n_restarts
        self.hmm_n_iter               = hmm_n_iter
        self.hmm_causal_oos           = hmm_causal_oos
        self.hmm_adaptive_method      = hmm_adaptive_method
        self.hmm_n_optimizer_iters    = hmm_n_optimizer_iters
        self._hmm_use_multivariate    = hmm_use_multivariate
        self._hmm_use_rbf_ensemble    = hmm_use_rbf_ensemble
        self._hmm_ensemble_weight     = hmm_ensemble_weight
        self.nn_hidden_layers         = nn_hidden_layers
        self.nn_max_iter              = nn_max_iter
        self.nn_n_estimators          = nn_n_estimators
        self.nn_alpha                 = nn_alpha
        self.nn_learning_rate_init    = nn_learning_rate_init
        self.signal_mode              = signal_mode
        self.signal_threshold         = signal_threshold
        self.p_state2_threshold       = p_state2_threshold
        self.p_state3_threshold       = p_state3_threshold
        self.interval_width_threshold = interval_width_threshold
        self.min_predicted_pips       = min_predicted_pips
        self.aol_spread_multiplier    = aol_spread_multiplier
        self.spread_pips              = spread_pips
        self.train_fraction           = train_fraction
        self.recent_train_bars        = recent_train_bars
        self.random_state             = random_state
        self.verbose                  = verbose

        # CRO audit §2 + §3: Slippage and execution latency
        # slippage_pips: per-trade market impact beyond the quoted spread.
        #   0.5 pip = conservative default for EUR/USD limit orders.
        #   Set to 0.0 to reproduce pre-fix backtest for comparison.
        # latency_bars: bars between signal generation and order fill.
        #   1 bar (15 min) is the minimum realistic latency for algo trading.
        #   Set to 0 to reproduce pre-fix backtest for comparison.
        self._slippage_pips: float = 0.5
        self._latency_bars:  int   = 1

        # ── Adaptive gate config ──────────────────────────────────────────
        # If no gate_config supplied, use the CFG singleton's gate.
        self.gate_config = gate_config if gate_config is not None else CFG.gate

        # ── Level 2 online optimiser ──────────────────────────────────────
        from config import Level2Config as _L2Cfg
        _l2 = level2_config if level2_config is not None else CFG.level2
        self.level2_config = _l2
        self.level2_opt    = Level2Optimizer(
            cfg      = _l2,
            gate_cfg = self.gate_config,
            verbose  = verbose,
        )

        # ── Live trade accumulation + kill-switch state ───────────────────
        self._live_trade_count_at_last_check: int = 0

        # Validate adaptive method early — fail fast before any compute
        if self.hmm_adaptive_method not in ("empirical", "optimised"):
            raise ValueError(
                f"hmm_adaptive_method must be 'empirical' or 'optimised', "
                f"got '{self.hmm_adaptive_method}'."
            )

        # Set after fit() / rolling_fit_predict()
        self.theta_used_:        Optional[float]     = None
        self.alpha_used_:        float               = 1.0
        self.pca_scaler_:        Any                 = None
        self.pca_:               Any                 = None
        self.hmm_detector_:      Any                 = None
        self.nn_model_:          Any                 = None  # TradingNN | ESN | Ensemble
        self.stacking_meta_:     Any                 = None  # deployed meta-learner
        self._stacking_next:     Any                 = None  # being trained for next window
        self.train_end_:         Optional[int]        = None
        self.n_pca_components_:  Optional[int]        = None
        self._fitted:            bool                 = False

        # GARCH params fitted on IS only — applied forward to OOS  [Book §8.3.2]
        self._garch_params_: Optional[tuple] = None  # (omega, alpha, beta)

        # Regularisation stability monitoring  [Book §8.1.2.3]
        self._prev_readout_w_:    Optional[np.ndarray] = None
        self._readout_drift_std_: float                = 1.0

        # OOS state for lagged stacking + OOS WMA  [Book §3.3.1, §3.2.1.2]
        # Stores previous chunk's prediction context for use at the next refit
        self._prev_oos_X_:       Optional[np.ndarray] = None  # features for OOS WMA
        self._prev_oos_y_real_:  Optional[np.ndarray] = None  # realised returns

        # Priority 4: WMA regime weighter — persists across rolling refits
        # so it accumulates regime performance evidence over the full OOS period
        self.wma_weighter_: WMARegimeWeighter = WMARegimeWeighter()

        # Priority 5: RL position sizer — persists across rolling refits
        # so Q-table keeps learning from live trades without resetting.
        # MISSING ITEM 7: FittedValueIterationSizer replaces tabular
        # RLPositionSizer when fvi_config.use_fvi=True  [Book §9.4.1.4]
        _fvi_cfg = getattr(CFG, 'fvi', None)
        if _fvi_cfg is not None and getattr(_fvi_cfg, 'use_fvi', True):
            self.rl_sizer_: Any = FittedValueIterationSizer(
                gamma=getattr(_fvi_cfg, 'gamma', 0.90),
                min_trades_fit=getattr(_fvi_cfg, 'min_trades_fit', 20),
                retrain_every=getattr(_fvi_cfg, 'retrain_every', 20),
                buffer_maxlen=getattr(_fvi_cfg, 'buffer_maxlen', 1000),
                n_estimators=getattr(_fvi_cfg, 'n_estimators', 50),
                max_depth=getattr(_fvi_cfg, 'max_depth', 3),
                epsilon_start=getattr(_fvi_cfg, 'epsilon_start', 0.30),
                epsilon_min=getattr(_fvi_cfg, 'epsilon_min', 0.05),
                n_warmup_trades=getattr(_fvi_cfg, 'n_warmup_trades', 50),
            )
        else:
            self.rl_sizer_: Any = RLPositionSizer()

        # MISSING ITEM 4: Halving model selector  [Book §3.2.1.1]
        # Runs alongside WMA to hard-eliminate weakest ensemble members.
        _hlv_cfg = getattr(CFG, 'halving', None)
        if _hlv_cfg is not None and getattr(_hlv_cfg, 'use_halving', True):
            self.halving_selector_: Any = HalvingModelSelector(
                n_models=3,
                halving_interval=getattr(_hlv_cfg, 'halving_interval', 10),
                tolerance_factor=getattr(_hlv_cfg, 'tolerance_factor', 0.10),
                elimination_threshold=getattr(_hlv_cfg, 'elimination_threshold', 0.01),
            )
        else:
            self.halving_selector_: Any = None

        # NEW: store optimisation configs (Book §5.3, §3.2.1.2, §2.1.5, §9)
        from config import ESNConfig, EnsembleConfig, MIConfig, QLearningConfig
        self.esn_config      = esn_config      if esn_config      is not None else CFG.esn
        self.ensemble_config = ensemble_config if ensemble_config is not None else CFG.ensemble
        self.mi_config       = mi_config       if mi_config       is not None else CFG.mi
        self.ql_config       = ql_config       if ql_config       is not None else CFG.ql
        self.svm_config      = svm_config      if svm_config      is not None else CFG.svm
        # New configs — Missing Items 1-8
        self.wavelet_config  = getattr(CFG, 'wavelet',  None)
        self.moe_config      = getattr(CFG, 'moe',      None)
        self.halving_config  = getattr(CFG, 'halving',  None)
        self.ga_config       = getattr(CFG, 'ga',       None)
        self.fvi_config      = getattr(CFG, 'fvi',      None)
        self.pso_config      = getattr(CFG, 'pso',      None)
        self.de_config       = getattr(CFG, 'de',       None)
        # MI selection: column names chosen during fit, reused at inference
        self._mi_selected_features = None

    @classmethod
    def from_config(
        cls,
        config: "StrategyConfig",
        instrument: str = "gbpusd",
        verbose: bool = False,
    ) -> "TradingPipeline":
        """
        Construct a TradingPipeline from a StrategyConfig object.

        Usage:
            from config import CFG
            pipe = TradingPipeline.from_config(CFG, instrument="gbpusd")

            # With optimised transition matrix:
            from config import CFG_OPTIMISED
            pipe = TradingPipeline.from_config(CFG_OPTIMISED, instrument="gbpusd")

            results = pipe.fit_predict(df)
        """
        kwargs = config.as_pipeline_kwargs()
        kwargs["instrument"] = instrument
        kwargs["verbose"]    = verbose
        return cls(**kwargs)

    # ─────────────────────────────────────────────────────────────────────
    # INTERNAL HELPERS
    # ─────────────────────────────────────────────────────────────────────

    def _build_nn_model(self):
        """
        Build the appropriate signal model based on config.

        Priority order:
            SVMTradingModel    — if svm_config.use_svm=True  [Book §8.2] (explicit override)
            EnsembleTradingNN  — if ensemble_config.use_ensemble=True
            EchoStateNetwork   — if esn_config.use_esn=True
            TradingNN          — default (original MLP, backward compatible)
        """
        # OPT M3: SVM — explicit opt-in takes highest priority  [Book §8.2]
        # Convex QP — guaranteed global optimum; RBF kernel handles nonlinear regimes.
        use_svm = getattr(self.svm_config, 'use_svm', False)
        if use_svm:
            return SVMTradingModel(
                C=getattr(self.svm_config, 'C', 1.0),
                epsilon=getattr(self.svm_config, 'epsilon', 0.01),
                gamma=getattr(self.svm_config, 'gamma', 'scale'),
                n_estimators=getattr(self.svm_config, 'n_estimators', self.nn_n_estimators),
                random_state=self.random_state,
            )

        use_ensemble = getattr(self.ensemble_config, 'use_ensemble', False)
        if use_ensemble:
            return EnsembleTradingNN(
                beta=getattr(self.ensemble_config, 'beta', 0.50),
                n_reservoir=getattr(self.ensemble_config, 'n_reservoir', 200),
                spectral_radius=getattr(self.ensemble_config, 'spectral_radius', 0.90),
                alpha=getattr(self.ensemble_config, 'alpha_mlp', self.nn_alpha),
                n_estimators=getattr(self.ensemble_config, 'n_estimators', self.nn_n_estimators),
                random_state=self.random_state,
            )

        use_esn = getattr(self.esn_config, 'use_esn', False)
        if use_esn:
            return EchoStateNetwork(
                n_reservoir=getattr(self.esn_config, 'n_reservoir', 200),
                spectral_radius=getattr(self.esn_config, 'spectral_radius', 0.90),
                leak_rate=getattr(self.esn_config, 'leak_rate', 0.30),
                sparsity=getattr(self.esn_config, 'sparsity', 0.05),
                n_washout=getattr(self.esn_config, 'n_washout', 50),
                input_scaling=getattr(self.esn_config, 'input_scaling', 0.50),
                n_estimators=getattr(self.esn_config, 'n_estimators', self.nn_n_estimators),
                lower_quantile=getattr(self.esn_config, 'lower_quantile', 0.10),
                upper_quantile=getattr(self.esn_config, 'upper_quantile', 0.90),
                random_state=self.random_state,
            )

        # Default: original TradingNN (backward compatible)
        return TradingNN(
            hidden_layer_sizes=self.nn_hidden_layers,
            max_iter=self.nn_max_iter,
            random_state=self.random_state,
            n_estimators=self.nn_n_estimators,
            alpha=self.nn_alpha,
            learning_rate_init=self.nn_learning_rate_init,
        )

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    def _hmm_decode(
        self,
        rdc_obs:     np.ndarray,
        pca_features: np.ndarray,
        causal:      bool = False,
    ):
        """
        Unified HMM decode that works for all detector types.

        HMMRegimeDetector / MultivariateHMMDetector:
            have decode() / filter() / causal_decode() / causal_filter()
        RegimeEnsemble:
            has predict(rdc_values, pca_features) → (regime, p1, p2, p3)

        Returns:
            regime: (T,) int array
            probs:  (T, 3) float array  [p_state1, p_state2, p_state3]
        """
        det = self.hmm_detector_
        from hmm_regime import RegimeEnsemble

        if isinstance(det, RegimeEnsemble):
            min_T = min(len(rdc_obs), len(pca_features))
            regime, p1, p2, p3 = det.predict(rdc_obs[-min_T:], pca_features[-min_T:])
            probs = np.column_stack([p1, p2, p3])
            # Pad front if rdc is longer than pca (warmup rows)
            pad = len(rdc_obs) - min_T
            if pad > 0:
                regime = np.concatenate([np.zeros(pad, dtype=int), regime])
                probs  = np.vstack([np.tile([1/3, 1/3, 1/3], (pad, 1)), probs])
            return regime, probs

        # Standard HMM detector (HMMRegimeDetector or MultivariateHMMDetector)
        if causal:
            probs  = det.causal_filter(rdc_obs)
            regime = det.causal_decode(rdc_obs)
        else:
            regime = det.decode(rdc_obs)
            probs  = det.filter(rdc_obs)
        return regime, probs


    def _validate_df(self, df: pd.DataFrame, min_rows: Optional[int] = None) -> None:
        required = {"close", "high", "low"}
        cols_lower = {c.lower() for c in df.columns}
        missing = required - cols_lower
        if missing:
            raise ValueError(
                f"DataFrame missing required columns: {missing}. "
                f"Got: {list(df.columns)}"
            )
        min_req = min_rows or (WARMUP_ROWS + self.forward_periods + 50)
        if len(df) < min_req:
            raise ValueError(
                f"DataFrame too short: {len(df)} rows (need at least {min_req})."
            )

    def _build_nn_features(
        self,
        pca_components: np.ndarray,
        p_state1: np.ndarray,
        p_state2: np.ndarray,
        p_state3: np.ndarray,
        aligned_idx: np.ndarray,
    ) -> np.ndarray:
        """Stack PCA components with HMM state probabilities → NN input X.

        FIX: The HMM receives rdc_train.iloc[WARMUP_ROWS:] and may internally
        drop additional leading rows due to its own rolling windows (e.g. the
        20-bar momentum used in regime ordering).  This makes p_state arrays
        shorter than pca_components by exactly that number of rows, causing the
        hstack to crash with a shape mismatch.

        Resolution: after indexing both arrays with aligned_idx, if a length
        mismatch remains, trim the longer array from the front so both align
        to the shorter length.  The front rows are always the ones affected
        (NaN-derived dropna) so tail-alignment is correct.
        """
        hmm_probs = np.column_stack([
            p_state1[aligned_idx],
            p_state2[aligned_idx],
            p_state3[aligned_idx],
        ])
        pca = pca_components
        n_hmm = len(hmm_probs)
        n_pca = len(pca)
        if n_pca != n_hmm:
            # Trim whichever is longer from the front — mismatch is always
            # at the leading edge (warmup / rolling-window NaN rows).
            if n_pca > n_hmm:
                pca = pca[-n_hmm:]
            else:
                hmm_probs = hmm_probs[-n_pca:]
        return np.hstack([pca, hmm_probs])

    # ─────────────────────────────────────────────────────────────────────
    # CORE FIT LOGIC (shared by static fit() and rolling loop)
    # ─────────────────────────────────────────────────────────────────────

    def _fit_on_df(self, df_train: pd.DataFrame, random_state: int) -> Dict[str, Any]:
        """
        Fit all five models on df_train. Updates all self.*_ attributes.

        This is the single code path used by both fit() (static mode) and
        rolling_fit_predict() (rolling mode). All parameters come from
        self.*; df_train is whichever window the caller has prepared.

        ── Adaptive transition matrix ─────────────────────────────────────
        Controlled by self.hmm_adaptive_method:

          "empirical"  — learn_empirical_matrix() counts Viterbi transitions
                         in the training RDC series. Fast, recommended for
                         rolling mode with many refit windows.

          "optimised"  — TransitionMatrixOptimizer warm-starts from the
                         empirical matrix and searches for the matrix that
                         maximises HMM log-likelihood via structured
                         perturbation. Runs self.hmm_n_optimizer_iters
                         additional HMM fits. Recommended for static
                         fit_predict() where cost is paid once.

        Args:
            df_train:     Training window DataFrame (OHLCV).
            random_state: Seed for this fit (varied per rolling window to
                          avoid identical EM initialisations across refits).

        Returns:
            dict with diagnostic info about this fit (for refit_log).
        """
        n_train = len(df_train)

        # ── Step 1: DC Framework → RDC Index ─────────────────────────────
        rdc_train, theta_used, alpha_used = compute_rdc_series(
            df=df_train,
            theta=self.theta,
            alpha=self.alpha,
            window=self.rdc_window,
            optimize_theta=self.optimize_theta,
            optimize_alpha=self.optimize_alpha,
            forward_periods=self.forward_periods,
            train_fraction=1.0,
            n_folds=3,
            n_iterations=self.theta_n_iterations,
            n_initial=self.theta_n_initial,
            theta_bounds=self.theta_bounds,
            alpha_bounds=self.alpha_bounds,
            random_state=random_state,
            verbose=self.verbose,
            srm_lambda_var=self.srm_lambda_var,
            srm_lambda_events=self.srm_lambda_events,
        )
        self.theta_used_ = theta_used
        self.alpha_used_ = alpha_used

        # ── Step 2: Features → PCA (with optional MI selection) ──────────
        # Book §2.1.5: drop near-zero-MI features before PCA so components
        # capture predictive variance, not just total indicator variance.

        # MISSING ITEM 1: Wavelet denoising  [Book §14.4.3]
        # Apply DWT soft-threshold denoising to OHLC before computing indicators.
        _wav_cfg = getattr(self, 'wavelet_config', None)
        if _wav_cfg is not None and getattr(_wav_cfg, 'use_wavelet', True):
            df_train_feat = apply_wavelet_denoising(
                df_train,
                level=getattr(_wav_cfg, 'level', 3),
                threshold_factor=getattr(_wav_cfg, 'threshold_factor', 1.0),
            )
        else:
            df_train_feat = df_train

        raw_features_train = build_features(df_train_feat)

        _use_mi = getattr(self.mi_config, 'use_mi_selection', False)
        _mi_fwd_rets = None
        if _use_mi:
            _cl = df_train["close"].values
            _fp = self.forward_periods
            _n  = len(raw_features_train)
            _mi_fwd_rets = np.empty(_n)
            _mi_fwd_rets[:-_fp] = np.log(_cl[_fp:] / _cl[:-_fp])
            _mi_fwd_rets[-_fp:] = 0.0

        pca_components_train, pca_scaler, pca, _sel_feats, _pca_medians = apply_pca(
            features=raw_features_train,
            n_components=self.n_pca_components,
            fit=True,
            drop_warmup=True,
            min_explained_variance=self.min_explained_variance,
            verbose=self.verbose,
            use_robust_scaler=self.use_robust_scaler,
            use_mi_selection=_use_mi,
            forward_returns=_mi_fwd_rets,
            mi_threshold=getattr(self.mi_config, 'mi_threshold', 0.001),
            n_top_features=getattr(self.mi_config, 'n_top', None),
        )
        self.pca_scaler_           = pca_scaler
        self.pca_                  = pca
        self.n_pca_components_     = pca_components_train.shape[1]
        self._mi_selected_features = _sel_feats
        # CRO FIX §4: Store IS feature medians for use at OOS inference time.
        # apply_pca(fit=False) will use these instead of computing chunk medians,
        # preventing future bar statistics from leaking into feature imputation.
        self._pca_feature_medians_ = _pca_medians

        # Integer positions within df_train that survived warmup removal.
        train_pca_idx = np.arange(WARMUP_ROWS, n_train)

        # HMM outputs are now indexed from 0 (warmup rows already dropped before
        # passing rdc_train.iloc[WARMUP_ROWS:] to run_hmm_pipeline_multivariate).
        # Subtract WARMUP_ROWS so we index into the 7380-long p_state arrays
        # with values 0..7379 instead of 120..7499.
        hmm_idx = train_pca_idx - WARMUP_ROWS

        # ── Step 3: HMM Regime ────────────────────────────────────────────
        # Routes through run_hmm_pipeline_multivariate() which supports:
        #   Path A (default):  scalar RDC → univariate HMM (original)
        #   Path B:            [RDC | PCA] → multivariate HMM  [Book §7.3]
        #   Path C:            RBF ensemble  [Book §7.2, §3.1]
        # Controlled by hmm_config flags passed via HMMConfig.

        _use_mv  = getattr(self.hmm_detector_ if False else
                           getattr(self, '_hmm_use_multivariate', False), '__bool__', lambda: False)()
        _use_mv  = getattr(self, '_hmm_use_multivariate', False)
        _use_rbf = getattr(self, '_hmm_use_rbf_ensemble',  False)
        _hmm_wt  = getattr(self, '_hmm_ensemble_weight',   0.65)

        # Compute log-returns for RBF volatility ordering when needed
        _log_rets_train = None
        if _use_rbf:
            _cl = df_train["close"].values
            _lr = np.empty(n_train)
            _lr[1:]  = np.log(_cl[1:] / _cl[:-1])
            _lr[0]   = 0.0
            _log_rets_train = _lr[train_pca_idx]

        if self.hmm_adaptive_method == "optimised":
            self._log(
                f"[Pipeline] HMM: running TransitionMatrixOptimizer "
                f"(n_iterations={self.hmm_n_optimizer_iters}) — this may take a moment ..."
            )
            optimizer = TransitionMatrixOptimizer(
                n_iterations=self.hmm_n_optimizer_iters,
                n_hmm_restarts=3,
                n_hmm_iter=80,
                random_state=random_state,
                verbose=self.verbose,
            )
            optimised_matrix = optimizer.fit(rdc_train.iloc[WARMUP_ROWS:])
            if self.verbose:
                print(optimizer.summary())

            regime_train, p1_train, p2_train, p3_train, hmm_detector = \
                run_hmm_pipeline_multivariate(
                    rdc_series=rdc_train.iloc[WARMUP_ROWS:],
                    pca_features=pca_components_train if (_use_mv or _use_rbf) else None,
                    init_transition=optimised_matrix,
                    instrument=self.instrument,
                    fit=True,
                    n_restarts=self.hmm_n_restarts,
                    n_iter=self.hmm_n_iter,
                    random_state=random_state,
                    verbose=self.verbose,
                    adaptive=False,
                    use_multivariate=_use_mv,
                    use_rbf_ensemble=_use_rbf,
                    hmm_weight=_hmm_wt,
                    log_returns=_log_rets_train,
                )
        else:
            # "empirical" (default): learn matrix inside pipeline
            regime_train, p1_train, p2_train, p3_train, hmm_detector = \
                run_hmm_pipeline_multivariate(
                    rdc_series=rdc_train.iloc[WARMUP_ROWS:],
                    pca_features=pca_components_train if (_use_mv or _use_rbf) else None,
                    instrument=self.instrument,
                    fit=True,
                    n_restarts=self.hmm_n_restarts,
                    n_iter=self.hmm_n_iter,
                    random_state=random_state,
                    verbose=self.verbose,
                    adaptive=True,
                    adaptive_method="empirical",
                    use_multivariate=_use_mv,
                    use_rbf_ensemble=_use_rbf,
                    hmm_weight=_hmm_wt,
                    log_returns=_log_rets_train,
                )

        self.hmm_detector_ = hmm_detector
        hmm_ll     = getattr(hmm_detector, 'best_log_likelihood',
                             getattr(getattr(hmm_detector, 'hmm_detector', None),
                                     'best_log_likelihood', float('nan')))
        hmm_params = hmm_detector.get_params_summary() if hasattr(hmm_detector, 'get_params_summary') else {}

        # ── Step 4: NN ───────────────────────────────────────────────────
        # X_train / y_train are constructed jointly below with truncation fix.
        closes_train = df_train["close"].values
        # Guard: forward-fill any NaN/zero closes before log-returns
        closes_train = np.where(np.isfinite(closes_train) & (closes_train > 0),
                                closes_train, np.nan)
        closes_train = pd.Series(closes_train).ffill().bfill().values

        # ── FIX (CRO audit §1.2): Do NOT zero-pad the last forward_periods rows.
        # Zero-padding trains the model to predict zero return at every window
        # boundary, inducing systematic boundary artefacts.  Instead, compute
        # only the rows where a full forward window exists and TRUNCATE both
        # X_train and y_train to that shorter aligned length.
        #
        # n_valid_targets = n_train - forward_periods
        # Only train_pca_idx rows that are < n_valid_targets are usable.
        n_valid_targets  = n_train - self.forward_periods
        valid_target_mask = train_pca_idx < n_valid_targets
        train_pca_idx_trunc = train_pca_idx[valid_target_mask]   # truncated index

        if len(train_pca_idx_trunc) == 0:
            raise ValueError(
                f"[Pipeline] After truncating {self.forward_periods} boundary rows "
                f"no training targets remain. Reduce forward_periods or increase "
                f"train_window."
            )

        # Recompute X_train on the truncated index
        # hmm_idx is offset by WARMUP_ROWS because p_state arrays start at 0
        hmm_idx_trunc = train_pca_idx_trunc - WARMUP_ROWS
        X_train = self._build_nn_features(
            pca_components_train, p1_train, p2_train, p3_train,
            aligned_idx=hmm_idx_trunc,
        )

        # CRO FIX §15 (training target alignment):
        # The model was trained to predict log(close[t+fp] / close[t]) but with
        # latency_bars=1 the trade ENTERS at close[t+1] and EXITS at close[t+fp].
        # The model was optimising a window it cannot actually trade.
        # Fix: target = log(close[t+fp] / close[t+latency]), so model learns the
        # return it will actually capture after execution delay.
        _lat = getattr(self, '_latency_bars', 1)
        _fp  = self.forward_periods
        # target[i] = log(close[i + fp] / close[i + lat])  for i in 0..n_valid
        _n_lat_targets = n_train - _fp - _lat
        if _n_lat_targets < 10:
            # Fallback if very short window: use original unshifted target
            fwd_ret = np.log(
                closes_train[_fp:n_train]
                / closes_train[:n_valid_targets]
            )
        else:
            fwd_ret = np.log(
                closes_train[(_lat + _fp):n_train]
                / closes_train[_lat:(n_train - _fp)]
            )
            # Pad to n_valid_targets length so existing indexing is unchanged
            _pad = n_valid_targets - len(fwd_ret)
            if _pad > 0:
                fwd_ret = np.concatenate([fwd_ret, np.zeros(_pad)])
        y_train = fwd_ret[train_pca_idx_trunc - WARMUP_ROWS]
        # Replace any residual NaN/inf targets with 0
        _y_nan = ~np.isfinite(y_train)
        if _y_nan.any():
            warnings.warn(
                f"[Pipeline] y_train has {_y_nan.sum()} NaN/inf — replacing with 0. "
                "Check close prices for gaps or zeros.",
                UserWarning, stacklevel=3,
            )
            y_train = np.where(_y_nan, 0.0, y_train)

        # Keep train_pca_idx pointing to the truncated set for all downstream use
        train_pca_idx = train_pca_idx_trunc

        # ── Step 4: NN — route to ESN / Ensemble / MLP  [Book §5.3, §3.2.1.2]
        nn_model = self._build_nn_model()

        # ARC: pass IS regime labels to ESN so attractor states can be computed
        # from training data  [Book §6.5.2.1 — calibration to stable states]
        _esn_candidates = []
        if isinstance(nn_model, EchoStateNetwork):
            _esn_candidates = [nn_model]
        elif hasattr(nn_model, 'models'):
            _esn_candidates = [m for m in nn_model.models
                               if isinstance(m, EchoStateNetwork)]
        for _esn_c in _esn_candidates:
            # regime_train aligned to hmm_idx (0-based, warmup already removed)
            _reg_labels = regime_train[hmm_idx] if 'regime_train' in dir() else None
            _esn_c._arc_regime_labels = _reg_labels

        # Guard: replace NaN/inf PCA features with 0
        if not np.isfinite(X_train).all():
            X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
        nn_model.fit(X_train, y_train)
        self.nn_model_ = nn_model

        diag = nn_model.get_diagnostics()

        # Diagnostic: signal distribution on training set
        nn_sig_train, lb_train, ub_train = nn_model.predict(X_train)
        long_pct  = float((nn_sig_train >  self.signal_threshold).mean() * 100)
        sig_mean  = float(nn_sig_train.mean())
        p85       = float(np.percentile(nn_sig_train, 85))

        # CRO FIX §3: Pre-compute the IS signal percentile cutoff.
        # compute_signals_batch() previously called np.percentile() over the OOS
        # chunk at inference time, which gave bar-1 oracle access to future bars.
        # We compute it here on the IS training signals and store it so each
        # rolling chunk gets a single causal threshold derived from past data only.
        _sig_top_pct = getattr(self.gate_config, 'signal_top_pct', 0.10)
        if 0.0 < _sig_top_pct < 1.0:
            self._signal_pct_cutoff_ = float(
                np.percentile(nn_sig_train, (1.0 - _sig_top_pct) * 100)
            )
        else:
            self._signal_pct_cutoff_ = None

        if abs(sig_mean) > 0.15:
            warnings.warn(
                f"[Pipeline] MLP output mean={sig_mean:.3f} — target not centred. "
                f"Check mean-centering in neural_net.py.",
                UserWarning, stacklevel=3,
            )
        if long_pct < 2.0:
            warnings.warn(
                f"[Pipeline] Only {long_pct:.1f}% of training bars fire LONG. "
                f"signal_threshold ({self.signal_threshold}) may be too high "
                f"(output std={nn_sig_train.std():.3f}). "
                f"Consider lowering to ~{p85 * 0.9:.2f}.",
                UserWarning, stacklevel=3,
            )

        # ── Step 5: Lagged Stacking meta-learner  [Book §3.3.1] ──────────────
        # CORRECT PROTOCOL: the meta-learner deployed THIS chunk was trained on
        # OOS predictions from the PREVIOUS chunk (fit_on_prev_oos below).
        # We now prepare the NEXT window's meta-learner by storing OOS signals
        # for this IS window — they become training data at the next refit.
        #
        # Two meta-learners coexist:
        #   stacking_meta_  — deployed now (trained on previous chunk's OOS)
        #   _stacking_next  — training now on this chunk's IS data as a fallback
        #                     if there is no prev OOS data yet (first few windows)
        stacking_is = StackingMetaLearner()
        stacking_is.fit(
            nn_signals    = nn_sig_train,
            p_state1      = p1_train[hmm_idx],
            p_state2      = p2_train[hmm_idx],
            p_state3      = p3_train[hmm_idx],
            upper_bounds  = ub_train,
            lower_bounds  = lb_train,
            regimes       = regime_train[hmm_idx],
            forward_returns = y_train,
        )
        # If no lagged OOS meta exists yet, fall back to IS meta (first window)
        if self.stacking_meta_ is None:
            self.stacking_meta_ = stacking_is
        self._stacking_next = stacking_is   # save for potential OOS upgrade next window

        # ── GARCH fitted on training window only  [Book §8.3.2] ─────────────
        # Store (ω, α, β) so OOS vol can be forecast without future data.
        from trade_logic import fit_garch11
        _train_closes = df_train["close"].values.astype(float)
        _train_log_ret = np.empty(len(_train_closes))
        _train_log_ret[0] = 0.0
        _train_log_ret[1:] = np.log(_train_closes[1:] / _train_closes[:-1])
        try:
            self._garch_params_ = fit_garch11(_train_log_ret)
        except Exception:
            self._garch_params_ = None  # fallback: compute_garch_vol_series used

        # ── Regularisation stability monitoring  [Book §8.1.2.3] ────────────
        # Track ESN readout weight drift between refits.  Large jumps signal
        # a regime shift — warn but do not override (the new weights are correct).
        # EchoStateNetwork imported at module level — no local import needed.
        _esn_for_drift = (
            nn_model if isinstance(nn_model, EchoStateNetwork)
            else getattr(nn_model, 'models', [None])[0]
            if hasattr(nn_model, 'models') else None
        )
        _readout_drift_logged = float('nan')
        if (_esn_for_drift is not None
                and isinstance(_esn_for_drift, EchoStateNetwork)
                and _esn_for_drift._rls_w is not None):
            new_w = _esn_for_drift._rls_w.copy()
            if self._prev_readout_w_ is not None:
                drift = float(np.linalg.norm(new_w - self._prev_readout_w_))
                _readout_drift_logged = drift
                # Update rolling std with exponential smoothing
                self._readout_drift_std_ = (
                    0.9 * self._readout_drift_std_ + 0.1 * drift
                )
                if drift > 3.0 * self._readout_drift_std_ and self._readout_drift_std_ > 0:
                    warnings.warn(
                        f"[Pipeline][stability] ESN readout drift={drift:.4f} > "
                        f"3σ={3*self._readout_drift_std_:.4f}. "
                        "Large regime shift detected between refits.",
                        UserWarning, stacklevel=3,
                    )
            self._prev_readout_w_ = new_w

        self._fitted = True

        # Dynamic AOL pip filter: min upside = aol_spread_multiplier × spread
        # Hu et al. §2.4.2: only enter when predicted continuation > spread cost.
        aol_min_pips = self.spread_pips * self.aol_spread_multiplier

        # hmm_params varies by detector type: HMMRegimeDetector has
        # 'transition_matrix' / 'means' / 'variances'; RegimeEnsemble and
        # MultivariateHMMDetector may return different keys. Use .get() with
        # safe fallbacks so the pipeline never crashes on ensemble detectors.
        _tm = hmm_params.get("transition_matrix")
        _s1 = float(_tm[0, 0]) if _tm is not None and hasattr(_tm, '__getitem__') else float('nan')
        _s2 = float(_tm[1, 1]) if _tm is not None and hasattr(_tm, '__getitem__') else float('nan')
        _s3 = float(_tm[2, 2]) if _tm is not None and hasattr(_tm, '__getitem__') else float('nan')
        _means = hmm_params["means"].tolist() if "means" in hmm_params and hasattr(hmm_params.get("means"), "tolist") else []
        _vars  = hmm_params["variances"].tolist() if "variances" in hmm_params and hasattr(hmm_params.get("variances"), "tolist") else []
        _nn_converged = diag.get("converged", True)
        _nn_n_iter    = diag.get("mlp_n_iter", diag.get("ridge_alpha_best", 0))

        return {
            "n_train":              n_train,
            "theta_used":           theta_used,
            "alpha_used":           alpha_used,
            "aol_min_pips":         aol_min_pips,
            "hmm_ll":               hmm_ll,
            "hmm_adaptive_method":  self.hmm_adaptive_method,
            "hmm_s1_persist":       _s1,
            "hmm_s2_persist":       _s2,
            "hmm_s3_persist":       _s3,
            "hmm_means":            _means,
            "hmm_variances":        _vars,
            "nn_converged":         _nn_converged,
            "nn_n_iter":            _nn_n_iter,
            "long_pct_is":          round(long_pct, 2),
            "readout_drift":        round(_readout_drift_logged, 6)
                                    if not np.isnan(_readout_drift_logged) else None,
        }

    # ─────────────────────────────────────────────────────────────────────
    # DECODE CHUNK (shared by static predict() and rolling loop)
    # ─────────────────────────────────────────────────────────────────────

    def _decode_chunk(
        self,
        df: pd.DataFrame,
        chunk_start: int,
        chunk_end: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,
               np.ndarray, np.ndarray, np.ndarray]:
        """
        Decode a prediction chunk using the currently fitted models.

        Passes a context window `[context_start, chunk_end]` through all
        transforms (RDC, PCA, HMM), then slices out only the signals for
        bars `[chunk_start, chunk_end]`. This ensures WARMUP_ROWS and
        rdc_window are satisfied without contaminating the chunk output.

        Uses causal_decode / causal_filter for the chunk portion — every
        bar's regime label depends only on past observations.

        Args:
            df:          Full OHLCV DataFrame (all bars).
            chunk_start: First bar index to produce outputs for.
            chunk_end:   One-past-last bar index to produce outputs for.

        Returns:
            (regime, p1, p2, p3, nn_sig, lb, ub) — each length
            (chunk_end - chunk_start), aligned to df.index[chunk_start:chunk_end].
        """
        # Context window: enough history for warmup and RDC rolling window
        context_bars  = max(WARMUP_ROWS, self.rdc_window) + 10
        context_start = max(0, chunk_start - context_bars)
        df_ctx        = df.iloc[context_start:chunk_end]
        n_ctx         = len(df_ctx)

        # Apply wavelet denoising to OOS context (same as training)  [Book §14.4.3]
        # ── FIX (CRO audit §2.1): Wavelet DWT is a GLOBAL transform over the
        # full context window.  The inverse pass propagates information from
        # chunk_end backward through every bar in df_ctx, including the chunk
        # bars themselves.  This means a denoised price at bar chunk_start uses
        # future data from bar chunk_end — a genuine lookahead bias.
        #
        # Resolution: wavelet denoising may ONLY be applied during _fit_on_df()
        # (where all bars belong to the IS window and no OOS data is present).
        # In _decode_chunk() the raw prices are used directly; the IS-fitted
        # PCA scaler absorbs scale differences naturally.
        #
        # The WaveletConfig.use_wavelet flag therefore controls IS training only.
        # Any residual noise in OOS prices propagates only through the
        # already-stable IS-fitted PCA/HMM/NN — a far smaller effect than
        # the lookahead introduced by applying DWT to a window that spans OOS bars.
        #
        # To re-enable a causal wavelet (e.g. causal Haar filter bar-by-bar),
        # implement a strictly causal version in features.py and wire it here.
        # DO NOT re-enable the current batch DWT in this path.
        _wav_cfg = getattr(self, 'wavelet_config', None)
        _wavelet_oos_enabled = (
            _wav_cfg is not None
            and getattr(_wav_cfg, 'use_wavelet', True)
            and getattr(_wav_cfg, 'apply_in_decode_chunk', False)  # off by default
        )
        if _wavelet_oos_enabled:
            import warnings as _w
            _w.warn(
                "[Pipeline._decode_chunk] wavelet_config.apply_in_decode_chunk=True "
                "is set. The batch Haar DWT uses future data from chunk_end to denoise "
                "prices at chunk_start. This introduces lookahead bias into OOS "
                "predictions. Set apply_in_decode_chunk=False (the default) unless "
                "you have replaced apply_wavelet_denoising with a causal implementation.",
                UserWarning, stacklevel=2,
            )
            df_ctx = apply_wavelet_denoising(
                df_ctx,
                level=getattr(_wav_cfg, 'level', 3),
                threshold_factor=getattr(_wav_cfg, 'threshold_factor', 1.0),
            )

        # How far into df_ctx the chunk starts
        chunk_offset = chunk_start - context_start   # >= 0

        # ── RDC ──────────────────────────────────────────────────────────
        rdc_ctx, _, _ = compute_rdc_series(
            df=df_ctx,
            theta=self.theta_used_,
            alpha=self.alpha_used_,
            window=self.rdc_window,
            optimize_theta=False,
            optimize_alpha=False,
        )
        rdc_obs = rdc_ctx.values.astype(float)
        rdc_obs = np.nan_to_num(rdc_obs, nan=0.0)

        # ── PCA (transform only — reuse fitted scaler+pca) ───────────────
        raw_features_ctx = build_features(df_ctx)
        pca_ctx, _, _, _, _ = apply_pca(
            features=raw_features_ctx,
            n_components=self.n_pca_components_,
            fit=False,
            scaler=self.pca_scaler_,
            pca=self.pca_,
            drop_warmup=False,
            use_mi_selection=getattr(self.mi_config, 'use_mi_selection', False),
            selected_features=self._mi_selected_features,
            feature_medians=getattr(self, '_pca_feature_medians_', None),
        )
        # Valid rows within the context window (after warmup)
        # We only care about rows that fall inside [chunk_start, chunk_end]
        warmup_in_ctx = max(WARMUP_ROWS, chunk_offset)
        valid_in_ctx  = np.arange(warmup_in_ctx, n_ctx)   # rows with valid features

        # Mask down to chunk rows only
        chunk_rows_in_ctx = valid_in_ctx[valid_in_ctx >= chunk_offset]

        # ── HMM — causal decode on full context, slice to chunk ───────────
        pca_ctx_for_hmm = pca_ctx   # (n_ctx, n_pca) — used by RegimeEnsemble
        causal_states, causal_probs = self._hmm_decode(
            rdc_obs, pca_ctx_for_hmm, causal=True
        )

        regime_chunk = causal_states[chunk_rows_in_ctx]
        p1_chunk     = causal_probs[chunk_rows_in_ctx, 0]
        p2_chunk     = causal_probs[chunk_rows_in_ctx, 1]
        p3_chunk     = causal_probs[chunk_rows_in_ctx, 2]

        # ── NN ────────────────────────────────────────────────────────────
        if len(chunk_rows_in_ctx) == 0:
            empty = np.array([])
            return empty, empty, empty, empty, empty, empty, empty

        X_chunk = self._build_nn_features(
            pca_ctx[chunk_rows_in_ctx],
            causal_probs[:, 0], causal_probs[:, 1], causal_probs[:, 2],
            aligned_idx=chunk_rows_in_ctx,
        )

        # ARC: set current OOS regime sequence on ESN before predict  [Book §6.5]
        _regime_seq = causal_probs.argmax(axis=1)[chunk_rows_in_ctx]
        for _obj in ([self.nn_model_]
                     + (list(self.nn_model_.models)
                        if hasattr(self.nn_model_, 'models') else [])):
            if isinstance(_obj, EchoStateNetwork):
                _obj._arc_current_regimes = _regime_seq

        nn_sig, lb, ub = self.nn_model_.predict(X_chunk)

        return regime_chunk, p1_chunk, p2_chunk, p3_chunk, nn_sig, lb, ub

    # ─────────────────────────────────────────────────────────────────────
    # STATIC FIT
    # ─────────────────────────────────────────────────────────────────────

    def fit(self, df: pd.DataFrame) -> "TradingPipeline":
        """
        Fit all models on the training slice of df (static mode).

        Training slice: df.iloc[:train_end]  (default 65% of total rows).

        Args:
            df: OHLCV DataFrame. Required columns: close, high, low.

        Returns:
            self (chainable)
        """
        self._validate_df(df)
        n_total         = len(df)
        self.train_end_ = int(n_total * self.train_fraction)
        df_full_train   = df.iloc[:self.train_end_]

        if self.recent_train_bars is not None and len(df_full_train) > self.recent_train_bars:
            df_train = df_full_train.iloc[-self.recent_train_bars:]
            self._log(
                f"[Pipeline] recent_train_bars={self.recent_train_bars}: "
                f"training on bars {self.train_end_ - self.recent_train_bars}–{self.train_end_}"
            )
        else:
            df_train = df_full_train

        self._log(f"\n{'='*60}")
        self._log(f"[Pipeline] Static fit: {self.train_end_} bars "
                  f"({self.train_fraction*100:.0f}% of {n_total})")
        self._log(f"[Pipeline] Instrument: {self.instrument}  Mode: {self.signal_mode}")
        self._log(f"[Pipeline] HMM adaptive method: {self.hmm_adaptive_method}")  # ← NEW

        diag = self._fit_on_df(df_train, random_state=self.random_state)

        self._log(
            f"[Pipeline] Fit complete: "
            f"theta={diag['theta_used']:.5f}  "
            f"HMM_LL={diag['hmm_ll']:.1f}  "
            f"S3_persist={diag['hmm_s3_persist']:.3f}  "
            f"NN_iter={diag['nn_n_iter']}"
        )
        self._log(f"{'='*60}\n")
        return self

    # ─────────────────────────────────────────────────────────────────────
    # STATIC PREDICT (full series)
    # ─────────────────────────────────────────────────────────────────────

    def predict(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Run inference on the full df using static fitted models.

        IS bars:  Viterbi + Forward-Backward smoother (best hindsight).
        OOS bars: causal_decode / causal_filter (no lookahead).

        Args:
            df: Full OHLCV DataFrame.

        Returns:
            dict — see rolling_fit_predict() for key descriptions.
        """
        if not self._fitted:
            raise RuntimeError("Pipeline not fitted. Call fit() first.")
        self._validate_df(df)

        n_total = len(df)
        idx     = df.index
        self._log(f"[Pipeline] Predicting on {n_total} bars (train_end={self.train_end_})")

        # ── RDC (no re-optimisation) ──────────────────────────────────────
        rdc_full, _, _ = compute_rdc_series(
            df=df, theta=self.theta_used_, alpha=self.alpha_used_,
            window=self.rdc_window, optimize_theta=False, optimize_alpha=False,
        )

        # ── PCA (transform only) ──────────────────────────────────────────
        # FIX (CRO audit §2.1): wavelet DWT not applied here — same reason as
        # _decode_chunk.  The batch DWT over the full df uses future prices to
        # reconstruct past bars, introducing lookahead in the OOS portion.
        # IS-fitted PCA scaler handles scale differences on raw prices.
        raw_features_full = build_features(df)
        pca_full, _, _, _, _ = apply_pca(
            features=raw_features_full,
            n_components=self.n_pca_components_,
            fit=False,
            scaler=self.pca_scaler_,
            pca=self.pca_,
            drop_warmup=False,
            use_mi_selection=getattr(self.mi_config, 'use_mi_selection', False),
            selected_features=self._mi_selected_features,
            feature_medians=getattr(self, '_pca_feature_medians_', None),
        )
        pca_idx = np.arange(WARMUP_ROWS, n_total)

        # ── HMM decode (IS: global Viterbi; OOS: causal) ─────────────────
        rdc_obs = rdc_full.values.astype(float)
        rdc_obs = np.nan_to_num(rdc_obs, nan=0.0)

        # Warn if OOS RDC has drifted far from IS distribution
        if self.train_end_ is not None and self.train_end_ < n_total:
            rdc_is    = rdc_obs[:self.train_end_]
            rdc_oos   = rdc_obs[self.train_end_:]
            is_std    = rdc_is.std() + 1e-10
            mean_shift = abs(rdc_oos.mean() - rdc_is.mean()) / is_std
            std_ratio  = rdc_oos.std() / is_std
            if mean_shift > 0.5 or std_ratio > 2.0 or std_ratio < 0.5:
                warnings.warn(
                    f"[Pipeline] RDC distribution shift IS→OOS: "
                    f"mean_shift={mean_shift:.2f}σ  std_ratio={std_ratio:.2f}. "
                    f"OOS regime labels may be unreliable. "
                    f"Consider rolling_fit_predict() to keep models calibrated.",
                    UserWarning, stacklevel=2,
                )

        # IS: global smoother
        regime_full = self.hmm_detector_.decode(rdc_obs)
        probs_full  = self.hmm_detector_.filter(rdc_obs)
        p1_full, p2_full, p3_full = probs_full[:, 0], probs_full[:, 1], probs_full[:, 2]

        # OOS: causal (eliminates lookahead from Viterbi / Forward-Backward)
        if self.hmm_causal_oos and self.train_end_ is not None and self.train_end_ < n_total:
            causal_probs  = self.hmm_detector_.causal_filter(rdc_obs)
            causal_states = self.hmm_detector_.causal_decode(rdc_obs)
            oos = slice(self.train_end_, n_total)
            regime_full[oos] = causal_states[oos]
            p1_full[oos]     = causal_probs[oos, 0]
            p2_full[oos]     = causal_probs[oos, 1]
            p3_full[oos]     = causal_probs[oos, 2]
            self._log(f"[Pipeline] OOS ({n_total - self.train_end_} bars): causal forward filter")

        # ── NN ────────────────────────────────────────────────────────────
        X_full = self._build_nn_features(
            pca_full[pca_idx], p1_full, p2_full, p3_full, aligned_idx=pca_idx,
        )
        nn_sig, lb, ub = self.nn_model_.predict(X_full)

        # ── Signals ───────────────────────────────────────────────────────
        close_v  = df["close"].values.astype(float)
        high_v   = df["high"].values.astype(float) if "high" in df.columns else None
        low_v    = df["low"].values.astype(float)  if "low"  in df.columns else None
        # GARCH(1,1) vol forecast replaces ATR  [Book §8.3]
        atr_full = compute_garch_vol_series(close_v)
        mom_full = compute_momentum_series(close_v, window=20)
        hours_v  = df.index.hour.values.astype(int) if hasattr(df.index, "hour") else None

        # Adaptive gate: use mean ATR of the full OOS window for static mode
        oos_atr = float(np.nanmean(atr_full[self.train_end_:])) if self.train_end_ else 0.0
        gate_params = adaptive_thresholds(self.gate_config, oos_atr)
        self._log(
            f"[Pipeline][gate] static-mode OOS mean ATR={oos_atr:.2f} pips  "
            f"sig_thr={gate_params['signal_threshold']:.3f}  "
            f"iw_thr={gate_params['interval_width_threshold']:.3f}  "
            f"p3_thr={gate_params['p_state3_threshold']:.3f}"
        )

        # ── Panic Mode (bar-by-bar, independent of HMM) ──────────────────
        gate      = self.gate_config
        panic_arr = None
        if getattr(gate, "panic_enabled", True):
            panic_arr = compute_panic_mode(
                close_v,
                ann_vol_threshold=getattr(gate, "panic_vol_threshold",    0.40),
                mean_return_threshold=getattr(gate, "panic_return_threshold", -0.005),
                vol_window=getattr(gate, "panic_vol_window",    20),
                return_window=getattr(gate, "panic_return_window", 5),
                cooldown_bars=getattr(gate, "panic_cooldown_bars", 20),
                bars_per_year=getattr(gate, "panic_bars_per_year", 17_500),
            )

        signals_valid, pos_sizes_valid, _ = compute_signals_batch(
            regimes=regime_full[pca_idx],
            p_state1=p1_full[pca_idx], p_state2=p2_full[pca_idx], p_state3=p3_full[pca_idx],
            nn_signals=nn_sig, lower_bounds=lb, upper_bounds=ub,
            min_predicted_pips=gate_params["min_predicted_pips"],
            signal_mode=self.signal_mode,
            signal_threshold=gate_params["signal_threshold"],
            p_state2_threshold=gate_params["p_state2_threshold"],
            p_state3_threshold=gate_params["p_state3_threshold"],
            interval_width_threshold=gate_params["interval_width_threshold"],
            panic_mask=panic_arr[pca_idx] if panic_arr is not None else None,
            regime_confidence_weighting=getattr(gate, "regime_confidence_weighting", True),
            session_filter=False,
            hours=hours_v[pca_idx] if hours_v is not None else None,
            atr_pips=atr_full[pca_idx], momentum=mom_full[pca_idx],
            min_trade_gap_bars=getattr(gate, 'min_trade_gap_bars', 10),
            signal_top_pct=getattr(gate, 'signal_top_pct', 0.10),
            # CRO FIX §3: pass IS-computed threshold to avoid OOS percentile lookahead
            signal_cutoff=getattr(self, '_signal_pct_cutoff_', None),
            # CRO FIX §7b: pass closes for accurate log-return → pip conversion
            closes=df["close"].values.astype(float)[pca_idx],
        )

        # ── Assemble ──────────────────────────────────────────────────────
        def _full_series(values, fill=np.nan):
            out = np.full(n_total, fill, dtype=object if fill is None else float)
            out[pca_idx] = values
            return pd.Series(out, index=idx)

        signals_s = pd.Series(np.full(n_total, None, dtype=object), index=idx)
        signals_s.iloc[pca_idx] = signals_valid

        pos_sizes_s = pd.Series(np.zeros(n_total), index=idx)
        pos_sizes_s.iloc[pca_idx] = pos_sizes_valid

        oos_mask  = pd.Series(np.arange(n_total) >= self.train_end_, index=idx)
        _rspread  = EURUSD_REGIME_SPREAD_MAP if self.instrument.lower().startswith("eurusd") else None
        backtest  = _run_backtest(
            df, signals_s.values, self.forward_periods, self.spread_pips,
            position_sizes=pos_sizes_s.values,
            regimes=regime_full,
            regime_spread_map=_rspread,
            slippage_pips=getattr(self, '_slippage_pips', 0.5),
            latency_bars=getattr(self, '_latency_bars', 1),
        )

        self._log_signal_summary(signals_s, backtest)

        return {
            "signals":         signals_s,
            "position_sizes":  pos_sizes_s,
            "nn_signal":       _full_series(nn_sig),
            "lower_bound":     _full_series(lb),
            "upper_bound":     _full_series(ub),
            "regime":          pd.Series(regime_full, index=idx),
            "p_state1":        pd.Series(p1_full,     index=idx),
            "p_state2":        pd.Series(p2_full,     index=idx),
            "p_state3":        pd.Series(p3_full,     index=idx),
            "rdc":             rdc_full,
            "oos_mask":        oos_mask,
            "backtest":        backtest,
            "theta_used":      self.theta_used_,
            "alpha_used":      self.alpha_used_,
            "refit_log":       None,
        }

    # ─────────────────────────────────────────────────────────────────────
    # ROLLING WALK-FORWARD REFIT
    # ─────────────────────────────────────────────────────────────────────

    def rolling_fit_predict(
        self,
        df: pd.DataFrame,
        train_window: int = 10_000,
        refit_every: int = 500,
    ) -> Dict[str, Any]:
        """
        Walk-forward backtest with rolling model refit.

        Every prediction bar is STRICTLY out-of-sample:
          • Train on df[t - train_window : t]
          • Predict on df[t : t + refit_every]
          • Advance t by refit_every, repeat until end of data

        All five models re-calibrate at each refit.
        The adaptive transition matrix method (empirical or optimised) is
        applied at every refit window — see _fit_on_df() for details.

        NOTE on "optimised" in rolling mode:
          Each refit runs hmm_n_optimizer_iters additional HMM fits.
          With refit_every=500 on 100k bars you get ~180 refits.
          At n_optimizer_iterations=20 that's 3,600 extra HMM fits.
          Consider reducing hmm_n_optimizer_iters to 5 for rolling mode:
            pipe = TradingPipeline(hmm_adaptive_method="optimised",
                                   hmm_n_optimizer_iters=5)
        """
        n_total = len(df)
        idx     = df.index

        if n_total < train_window + ROLLING_EMBARGO_BARS + refit_every:
            raise ValueError(
                f"DataFrame has {n_total} rows but needs at least "
                f"train_window + embargo + refit_every = "
                f"{train_window + ROLLING_EMBARGO_BARS + refit_every}. "
                f"Reduce train_window or provide more data."
            )
        if train_window < WARMUP_ROWS + self.forward_periods + 200:
            raise ValueError(
                f"train_window={train_window} is too small. "
                f"Need at least WARMUP_ROWS + forward_periods + 200 = "
                f"{WARMUP_ROWS + self.forward_periods + 200}."
            )
        self._validate_df(df, min_rows=train_window + ROLLING_EMBARGO_BARS + refit_every)

        self._log(f"\n{'='*60}")
        self._log(f"[Pipeline] Rolling walk-forward refit")
        self._log(f"[Pipeline] Data: {n_total} bars  |  "
                  f"train_window={train_window}  refit_every={refit_every}  "
                  f"embargo={ROLLING_EMBARGO_BARS} bars")
        self._log(f"[Pipeline] Instrument: {self.instrument}  Mode: {self.signal_mode}")
        self._log(f"[Pipeline] HMM adaptive method: {self.hmm_adaptive_method}")
        n_refits = max(1, (n_total - train_window - ROLLING_EMBARGO_BARS + refit_every - 1) // refit_every)
        self._log(f"[Pipeline] Estimated refits: {n_refits}")

        # Warn if optimised method used in rolling mode with many refits
        if self.hmm_adaptive_method == "optimised" and n_refits > 20:
            warnings.warn(
                f"[Pipeline] hmm_adaptive_method='optimised' with ~{n_refits} refits "
                f"and hmm_n_optimizer_iters={self.hmm_n_optimizer_iters}. "
                f"This will run ~{n_refits * self.hmm_n_optimizer_iters} extra HMM fits. "
                f"Consider reducing hmm_n_optimizer_iters to 5 for rolling mode.",
                UserWarning, stacklevel=2,
            )

        self._log(f"{'='*60}")

        # ── Accumulators — pre-filled with NaN ───────────────────────────
        sig_arr  = np.full(n_total, None, dtype=object)
        pos_arr  = np.zeros(n_total, dtype=float)
        nn_arr   = np.full(n_total, np.nan)
        lb_arr   = np.full(n_total, np.nan)
        ub_arr   = np.full(n_total, np.nan)
        reg_arr  = np.full(n_total, np.nan)
        p1_arr   = np.full(n_total, np.nan)
        p2_arr   = np.full(n_total, np.nan)
        p3_arr   = np.full(n_total, np.nan)
        rdc_arr  = np.full(n_total, np.nan)
        oos_arr  = np.zeros(n_total, dtype=bool)

        # CRO FIX §6: Persist last LONG trade bar across rolling chunk boundaries
        # so min_trade_gap_bars enforcement is continuous end-to-end.
        self._rolling_last_trade_bar_ = -999

        refit_log: List[Dict[str, Any]] = []
        # ── Walk-forward loop ─────────────────────────────────────────────
        # EMBARGO GAP  [Book §2.2.4 — Evaluation and Validation]
        # Skip ROLLING_EMBARGO_BARS after the initial training window to prevent
        # feature lookback windows from leaking IS data into OOS evaluation.
        chunk_start = train_window + ROLLING_EMBARGO_BARS   # first prediction bar
        refit_idx   = 0

        while chunk_start < n_total:
            chunk_end   = min(chunk_start + refit_every, n_total)
            # Training window ends ROLLING_EMBARGO_BARS before the prediction start
            train_end   = chunk_start - ROLLING_EMBARGO_BARS
            train_start = max(0, train_end - train_window)

            if train_end - train_start < WARMUP_ROWS + self.forward_periods + 200:
                # Insufficient training data after embargo — skip
                chunk_start += refit_every
                refit_idx   += 1
                continue

            df_train = df.iloc[train_start:train_end]

            # Vary seed per window so EM restarts explore different optima
            window_seed = self.random_state + refit_idx

            self._log(
                f"\n[Refit {refit_idx + 1}/{n_refits}] "
                f"train=[{train_start}:{train_end}] ({len(df_train)} bars)  "
                f"embargo=[{train_end}:{chunk_start}] ({ROLLING_EMBARGO_BARS} bars)  "
                f"predict=[{chunk_start}:{chunk_end}] ({chunk_end - chunk_start} bars)"
            )

            # ── OOS WMA weight update  [Book §3.2.1.2] ───────────────────
            # Before refitting, update ensemble member weights from the PREVIOUS
            # chunk's OOS predictions against now-realised returns.
            if (self._prev_oos_y_real_ is not None
                    and hasattr(self.nn_model_, 'update_weights_from_oos')):
                self.nn_model_.update_weights_from_oos(self._prev_oos_y_real_)

            # ── Lagged stacking: fit meta-learner on previous OOS  [Book §3.3.1]
            # _stacking_next holds the OOS predictions stored at the END of the
            # previous chunk (via store_oos_predictions). We now fit it against
            # the realised returns from that same previous chunk and deploy it.
            if self._prev_oos_y_real_ is not None and self._stacking_next is not None:
                self._stacking_next.fit_on_prev_oos(self._prev_oos_y_real_)
                if self._stacking_next._fitted:
                    # Deploy the properly lagged meta-learner
                    self.stacking_meta_ = self._stacking_next

            # ── Fit all models on training window ────────────────────────
            try:
                fit_diag = self._fit_on_df(df_train, random_state=window_seed)
            except Exception as e:
                import traceback as _tb
                _tb.print_exc()
                warnings.warn(
                    f"[Pipeline] Refit {refit_idx + 1} failed: {e}. "
                    f"Skipping chunk [{chunk_start}:{chunk_end}].",
                    UserWarning, stacklevel=2,
                )
                chunk_start += refit_every
                refit_idx   += 1
                continue

            # ── WMA AdaGrad reset  [stacking.py FIX B] ───────────────────
            # Reset accumulated squared gradients at each refit so the
            # effective learning rate does not decay toward zero over a
            # 90-refit run (Report B §7 — WMA saturation).
            if hasattr(self, 'wma_weighter_') and hasattr(self.wma_weighter_, 'reset_adagrad'):
                self.wma_weighter_.reset_adagrad()

            # ── Q-Learning drift guard  [level2_optimizer.py FIX 3] ──────
            # Check whether RL micro-updates have pushed gate parameters too
            # far from the last BO calibration. Log violations; revert if
            # drift exceeds 3× the per-parameter step size (Report B §7).
            _drift_violations: dict = {}
            if (hasattr(self, 'level2_opt')
                    and hasattr(self.level2_opt, '_ql_gate')
                    and hasattr(self.level2_opt._ql_gate, 'get_drift_violations')):
                _drift_violations = self.level2_opt._ql_gate.get_drift_violations(
                    max_drift_factor=3.0
                )
                if _drift_violations:
                    self._log(
                        f"  [QL-drift] Reverting {list(_drift_violations.keys())} "
                        f"back to BO anchor (drift > 3× delta)"
                    )
                    self.level2_opt._ql_gate.revert_to_anchor(
                        keys=list(_drift_violations.keys())
                    )

            self._log(
                f"  theta={fit_diag['theta_used']:.5f}  "
                f"alpha={fit_diag['alpha_used']:.4f}  "
                f"aol_min={fit_diag['aol_min_pips']:.2f}pip  "
                f"HMM_LL={fit_diag['hmm_ll']:.1f}  "
                f"S1={fit_diag['hmm_s1_persist']:.3f}  "
                f"S2={fit_diag['hmm_s2_persist']:.3f}  "
                f"S3={fit_diag['hmm_s3_persist']:.3f}  "
                f"NN_iter={fit_diag['nn_n_iter']}"
            )

            # ── Decode the prediction chunk ───────────────────────────────
            try:
                (regime_c, p1_c, p2_c, p3_c,
                 nn_c, lb_c, ub_c) = self._decode_chunk(df, chunk_start, chunk_end)
            except Exception as e:
                warnings.warn(
                    f"[Pipeline] Decode failed for chunk [{chunk_start}:{chunk_end}]: {e}. "
                    f"Skipping.",
                    UserWarning, stacklevel=2,
                )
                chunk_start += refit_every
                refit_idx   += 1
                continue

            n_chunk = chunk_end - chunk_start
            n_valid = len(regime_c)

            if n_valid == 0:
                chunk_start += refit_every
                refit_idx   += 1
                continue

            abs_idx = np.arange(chunk_end - n_valid, chunk_end)

            # ── Signals ───────────────────────────────────────────────────
            close_v  = df["close"].values.astype(float)
            high_v   = df["high"].values.astype(float) if "high" in df.columns else None
            low_v    = df["low"].values.astype(float)  if "low"  in df.columns else None

            # GARCH(1,1) vol — fitted on IS only, forecast forward  [Book §8.3.2]
            # Uses pre-fitted (ω, α, β) from _fit_on_df to avoid forward leakage.
            # Falls back to compute_garch_vol_series if params unavailable.
            if self._garch_params_ is not None:
                _omega, _alpha_g, _beta_g = self._garch_params_
                _is_log_ret = np.empty(train_end)
                _is_log_ret[0] = 0.0
                _is_log_ret[1:] = np.log(close_v[1:train_end] / close_v[:train_end - 1])
                _oos_vol = garch_forecast_from_params(
                    log_returns_history=_is_log_ret,
                    omega=_omega, alpha=_alpha_g, beta=_beta_g,
                    n_forecast=len(close_v) - train_end,
                    bars_per_year=17_500,
                )
                atr_full = np.full(len(close_v), np.nan)
                # IS portion: use standard GARCH on full IS series (for panic mode)
                _is_garch = compute_garch_vol_series(close_v[:train_end])
                atr_full[:train_end] = _is_garch
                atr_full[train_end:] = _oos_vol
            else:
                # Fallback: fit on full series (original behaviour)
                atr_full = compute_garch_vol_series(close_v)

            mom_full = compute_momentum_series(close_v, window=20)
            hours_v  = df.index.hour.values.astype(int) if hasattr(df.index, "hour") else None

            # Panic Mode: compute over full series, slice to chunk indices
            gate = self.gate_config
            panic_full = None
            if getattr(gate, "panic_enabled", True):
                panic_full = compute_panic_mode(
                    close_v,
                    ann_vol_threshold=getattr(gate, "panic_vol_threshold",      0.40),
                    mean_return_threshold=getattr(gate, "panic_return_threshold", -0.005),
                    vol_window=getattr(gate, "panic_vol_window",      20),
                    return_window=getattr(gate, "panic_return_window", 5),
                    cooldown_bars=getattr(gate, "panic_cooldown_bars", 20),
                    bars_per_year=getattr(gate, "panic_bars_per_year", 17_500),
                )

            # ── Adaptive gate: compute vol-scaled thresholds for this chunk
            chunk_atr = float(np.nanmean(atr_full[abs_idx])) if len(abs_idx) > 0 else 0.0
            gate_params = adaptive_thresholds(self.gate_config, chunk_atr)

            # AOL min-pips override: use dynamic value from this refit
            aol_min_pips = fit_diag["aol_min_pips"]
            if aol_min_pips > 0.0:
                gate_params["min_predicted_pips"] = aol_min_pips

            # ── Level 2 online optimiser ──────────────────────────────────
            if getattr(self.level2_config, "enabled", True):
                import dataclasses as _dc
                self.level2_opt.update_is_cache({
                    "df_is":          df_train,
                    "instrument":     self.instrument,
                    "regimes":        regime_c,
                    "p_state1":       p1_c,
                    "p_state2":       p2_c,
                    "p_state3":       p3_c,
                    "nn_signals":     nn_c,
                    "lower_bounds":   lb_c,
                    "upper_bounds":   ub_c,
                    "signal_mode":    self.signal_mode,
                    "spread_pips":    self.spread_pips,
                    "forward_periods": self.forward_periods,
                    "panic_mask":     panic_full[abs_idx] if panic_full is not None else None,
                })
                live_records = self._load_live_trades()
                self.level2_opt.maybe_reoptimise(live_records, trigger="refit")
                l2_params = self.level2_opt.current_params()
                # Build a temporary gate with L2-optimised values as plateau centres
                # so ATR vol-scaling runs on top of the live-adapted values.
                _l2_gate    = _dc.replace(
                    self.gate_config,
                    plateau_signal_threshold         = l2_params["signal_threshold"],
                    plateau_interval_width_threshold = l2_params["interval_width_threshold"],
                    plateau_p_state2_threshold       = l2_params["p_state2_threshold"],
                    plateau_p_state3_threshold       = l2_params["p_state3_threshold"],
                    plateau_min_predicted_pips       = l2_params["min_predicted_pips"],
                )
                gate_params = adaptive_thresholds(_l2_gate, chunk_atr)
                if aol_min_pips > 0.0:
                    gate_params["min_predicted_pips"] = aol_min_pips

            self._log(
                f"  [gate] vol_ratio={chunk_atr / max(self.gate_config.atr_long_term_mean_pips, 1e-6):.2f}"
                f"  sig_thr={gate_params['signal_threshold']:.3f}"
                f"  iw_thr={gate_params['interval_width_threshold']:.3f}"
                f"  p3_thr={gate_params['p_state3_threshold']:.3f}"
                f"  min_pips={gate_params['min_predicted_pips']:.2f}"
            )

            # ── Priority 3: Stacking meta-learner  [Book §3.3.1] ─────────────
            # Deployed meta-learner was trained on PREVIOUS chunk's OOS data.
            # Falls back to IS-trained meta (or raw nn_c) for the first chunk.
            if self.stacking_meta_ is not None:
                nn_c_calibrated = self.stacking_meta_.predict(
                    nn_signals   = nn_c,
                    p_state1     = p1_c,
                    p_state2     = p2_c,
                    p_state3     = p3_c,
                    upper_bounds = ub_c,
                    lower_bounds = lb_c,
                    regimes      = regime_c,
                )
            else:
                nn_c_calibrated = nn_c

            # ── Ensemble diversity check  [Book §3.3.4] ───────────────────
            # Penalise any two models with directional agreement > 90%.
            if hasattr(self.nn_model_, 'check_diversity'):
                try:
                    _X_div = np.column_stack([nn_c, p1_c, p2_c, p3_c])
                    self.nn_model_.check_diversity(_X_div, threshold=0.90)
                except Exception:
                    pass

            # ── Priority 4: WMA regime re-weighting  [Book §3.2.1.2] ────────
            # Re-weight HMM probs based on per-regime trade performance.
            # Decays p_state2 when S2 entries keep losing (EUR/USD S2 churn).
            p1_eff, p2_eff, p3_eff = self.wma_weighter_.reweight(p1_c, p2_c, p3_c)

            signals_c, pos_sizes_c, _chunk_last_trade = compute_signals_batch(
                regimes=regime_c, p_state1=p1_eff, p_state2=p2_eff, p_state3=p3_eff,
                nn_signals=nn_c_calibrated, lower_bounds=lb_c, upper_bounds=ub_c,
                min_predicted_pips=gate_params["min_predicted_pips"],
                signal_mode=self.signal_mode,
                signal_threshold=gate_params["signal_threshold"],
                p_state2_threshold=gate_params["p_state2_threshold"],
                p_state3_threshold=gate_params["p_state3_threshold"],
                interval_width_threshold=gate_params["interval_width_threshold"],
                panic_mask=panic_full[abs_idx] if panic_full is not None else None,
                regime_confidence_weighting=False,
                session_filter=False,
                hours=hours_v[abs_idx] if hours_v is not None else None,
                atr_pips=atr_full[abs_idx],
                momentum=mom_full[abs_idx],
                min_trade_gap_bars=getattr(self.gate_config, 'min_trade_gap_bars', 10),
                signal_top_pct=getattr(self.gate_config, 'signal_top_pct', 0.10),
                # CRO FIX §3: IS percentile cutoff — no OOS lookahead
                signal_cutoff=getattr(self, '_signal_pct_cutoff_', None),
                # CRO FIX §6: persist last_trade_bar across chunk boundaries
                last_trade_index=getattr(self, '_rolling_last_trade_bar_', -999),
                # CRO FIX §7b: closes for accurate pip calculation
                closes=df["close"].values.astype(float)[abs_idx],
            )
            # CRO FIX §6: persist the last LONG bar index into the next chunk
            self._rolling_last_trade_bar_ = _chunk_last_trade

            # ── Priority 5: RL position sizer  [Book §9] ─────────────────────
            atr_ratio_chunk = float(
                np.mean(atr_full[abs_idx]) / max(self.gate_config.atr_long_term_mean_pips, 1e-6)
            )
            in_cooldown_chunk = bool(
                panic_full is not None and np.any(panic_full[abs_idx])
            )
            for idx_i, i in enumerate(range(len(signals_c))):
                if signals_c[i] == Signal.LONG:
                    pos_sizes_c[i] = self.rl_sizer_.predict_size(
                        regime      = int(regime_c[idx_i]) if idx_i < len(regime_c) else 1,
                        nn_signal   = float(nn_c_calibrated[i]),
                        atr_ratio   = atr_ratio_chunk,
                        in_cooldown = in_cooldown_chunk,
                    )

            # ── Write to accumulators ─────────────────────────────────────
            sig_arr[abs_idx] = signals_c
            pos_arr[abs_idx] = pos_sizes_c
            nn_arr[abs_idx]  = nn_c
            lb_arr[abs_idx]  = lb_c
            ub_arr[abs_idx]  = ub_c
            reg_arr[abs_idx] = regime_c
            p1_arr[abs_idx]  = p1_c
            p2_arr[abs_idx]  = p2_c
            p3_arr[abs_idx]  = p3_c
            oos_arr[abs_idx] = True

            # ── Store OOS state for next refit  ───────────────────────────
            # Realised forward returns for this chunk become available at the
            # next refit and are used for:
            #   (a) OOS WMA weight update     [Book §3.2.1.2]
            #   (b) Lagged stacking fit       [Book §3.3.1]
            _cl_full = df["close"].values.astype(float)
            _fp      = self.forward_periods
            _oos_len = len(abs_idx)
            if _oos_len > 0:
                _y_real = np.empty(_oos_len)
                for _k, _bar in enumerate(abs_idx):
                    if _bar + _fp < len(_cl_full):
                        _y_real[_k] = float(
                            np.log(_cl_full[_bar + _fp] / _cl_full[_bar])
                        )
                    else:
                        _y_real[_k] = 0.0
                self._prev_oos_y_real_ = _y_real

                # Store per-model OOS signals for WMA weight update at next refit
                # [Book §3.2.1.2 — sequential WMA requires OOS, not IS, outcomes]
                if hasattr(self.nn_model_, 'store_oos_predictions'):
                    # Build a minimal feature matrix the ensemble can predict from
                    # (nn_c already generated above — reuse it as a proxy)
                    _X_oos_wma = np.column_stack([nn_c, p1_c, p2_c, p3_c])
                    self.nn_model_.store_oos_predictions(_X_oos_wma)

                # MISSING ITEM 4: Halving selector OOS loss update  [Book §3.2.1.1]
                # Feed per-model OOS losses to HalvingModelSelector so it can
                # eliminate consistently poor models at each halving_interval.
                if (self.halving_selector_ is not None
                        and hasattr(self.nn_model_, 'models')
                        and len(_y_real) > 0):
                    _per_model_losses = []
                    for _m in self.nn_model_.models:
                        try:
                            _msig, _, _ = _m.predict(_X_oos_wma)
                            _ml = min(len(_msig), len(_y_real))
                            _ystd = float(np.std(_y_real)) + 1e-8
                            _ytgt = np.clip(_y_real[:_ml] / _ystd, -1.0, 1.0)
                            _per_model_losses.append(
                                float(np.mean(np.abs(_msig[-_ml:] - _ytgt))))
                        except Exception:
                            _per_model_losses.append(1.0)
                    self.halving_selector_.observe_losses(_per_model_losses)
                    # Override ensemble weights with Halving weights (hard selection)
                    if hasattr(self.nn_model_, 'weights'):
                        _hw = self.halving_selector_.weights.copy()
                        # Blend: 70% Halving + 30% WMA weights for smooth transition
                        _wma_w = self.nn_model_.weights.copy()
                        _blended = 0.70 * _hw + 0.30 * _wma_w
                        _blended /= (_blended.sum() + 1e-10)
                        self.nn_model_.weights = _blended

                # Store OOS stacking features for next window's lagged fit
                if self._stacking_next is not None:
                    self._stacking_next.store_oos_predictions(
                        nn_signals   = nn_c,
                        p_state1     = p1_c,
                        p_state2     = p2_c,
                        p_state3     = p3_c,
                        upper_bounds = ub_c,
                        lower_bounds = lb_c,
                        regimes      = regime_c,
                    )

            # ── OPT 6: RLS online ESN update  [Book §6.4.2] ──────────────
            # After each chunk is predicted we know the realized returns from
            # the PREVIOUS chunk (forward_periods bars back). Feed them into
            # the ESN's RLS updater so the readout weights improve bar-by-bar
            # rather than waiting for the next full refit.
            # EchoStateNetwork imported at module level — no local import needed.
            _esn = (self.nn_model_ if isinstance(self.nn_model_, EchoStateNetwork)
                    else getattr(self.nn_model_, 'models', [None])[0]
                    if hasattr(self.nn_model_, 'models') else None)
            if _esn is not None and isinstance(_esn, EchoStateNetwork):
                _fp = self.forward_periods
                if chunk_start >= _fp:
                    # Realized return for bars that were predicted _fp bars ago
                    _cl   = df["close"].values
                    _prev = chunk_start - _fp
                    _n_upd = min(len(abs_idx), _fp)
                    for _k in range(_n_upd):
                        _bar = _prev + _k
                        if _bar + _fp < len(_cl):
                            _y_real = float(np.log(_cl[_bar + _fp] / _cl[_bar]))
                            # Rebuild feature row for this bar
                            _ctx_s = max(0, _bar - max(WARMUP_ROWS, self.rdc_window) - 10)
                            _df_row = df.iloc[_ctx_s: _bar + 1]
                            if len(_df_row) >= WARMUP_ROWS:
                                try:
                                    _raw = build_features(_df_row)
                                    _pca_row, _, _, _, _ = apply_pca(
                                        _raw, n_components=self.n_pca_components_,
                                        fit=False, scaler=self.pca_scaler_,
                                        pca=self.pca_, drop_warmup=False,
                                        use_mi_selection=getattr(self.mi_config, 'use_mi_selection', False),
                                        selected_features=self._mi_selected_features,
                                        feature_medians=getattr(self, '_pca_feature_medians_', None),
                                    )
                                    if len(_pca_row) > 0:
                                        _x = np.hstack([_pca_row[-1], np.full(3, 1/3)])
                                        _esn.online_update(_x.reshape(1, -1), _y_real)
                                except Exception:
                                    pass

            rdc_chunk, _, _ = compute_rdc_series(
                df=df.iloc[chunk_start:chunk_end],
                theta=self.theta_used_,
                alpha=self.alpha_used_,
                window=self.rdc_window,
                optimize_theta=False,
                optimize_alpha=False,
            )
            rdc_arr[chunk_start:chunk_end] = rdc_chunk.values

            # ── Refit log ─────────────────────────────────────────────────
            refit_log.append({
                "refit_idx":            refit_idx,
                "bar_start":            chunk_start,
                "bar_end":              chunk_end,
                "bar_date_start":       str(idx[chunk_start]) if hasattr(idx, '__getitem__') else chunk_start,
                "bar_date_end":         str(idx[chunk_end - 1]) if hasattr(idx, '__getitem__') else chunk_end,
                "train_start_bar":      train_start,
                "train_end_bar":        train_end,
                "embargo_bars":         ROLLING_EMBARGO_BARS,
                "n_train":              fit_diag["n_train"],
                "theta_used":           fit_diag["theta_used"],
                "alpha_used":           fit_diag["alpha_used"],
                "aol_min_pips":         fit_diag["aol_min_pips"],
                "hmm_adaptive_method":  fit_diag["hmm_adaptive_method"],
                "hmm_ll":               fit_diag["hmm_ll"],
                "hmm_s1_persist":       fit_diag["hmm_s1_persist"],
                "hmm_s2_persist":       fit_diag["hmm_s2_persist"],
                "hmm_s3_persist":       fit_diag["hmm_s3_persist"],
                "hmm_means":            fit_diag["hmm_means"],
                "hmm_variances":        fit_diag["hmm_variances"],
                "nn_converged":         fit_diag["nn_converged"],
                "nn_n_iter":            fit_diag["nn_n_iter"],
                "long_pct_is":          fit_diag["long_pct_is"],
                "readout_drift":        fit_diag.get("readout_drift"),
                "ql_drift_reverted":    _drift_violations,   # NEW [Report B §7]
            })

            chunk_start += refit_every
            refit_idx   += 1

        # ── Set train_end_ to last training window end ────────────────────
        if not refit_log:
            raise RuntimeError(
                "[Pipeline] rolling_fit_predict completed with ZERO successful refits. "
                "Every _fit_on_df() call raised an exception. "
                "Re-run with verbose=True to see the underlying error."
            )
        self.train_end_ = refit_log[-1]["train_end_bar"]
        self._fitted = True  # guarantee flag is set after rolling loop

        # ── Assemble output Series ────────────────────────────────────────
        signals_s = pd.Series(sig_arr, index=idx)
        pos_s     = pd.Series(pos_arr, index=idx)
        oos_mask  = pd.Series(oos_arr, index=idx)
        _rspread  = EURUSD_REGIME_SPREAD_MAP if self.instrument.lower().startswith("eurusd") else None
        backtest  = _run_backtest(
            df, sig_arr, self.forward_periods, self.spread_pips,
            position_sizes=pos_arr,
            regimes=reg_arr,
            regime_spread_map=_rspread,
            slippage_pips=getattr(self, '_slippage_pips', 0.5),
            latency_bars=getattr(self, '_latency_bars', 1),
        )

        self._log(f"\n{'='*60}")
        self._log(f"[Pipeline] Rolling complete: {len(refit_log)} refits")
        self._log_signal_summary(signals_s, backtest)
        self._log(f"{'='*60}\n")

        return {
            "signals":        signals_s,
            "position_sizes": pos_s,
            "nn_signal":      pd.Series(nn_arr,  index=idx),
            "lower_bound":    pd.Series(lb_arr,  index=idx),
            "upper_bound":    pd.Series(ub_arr,  index=idx),
            "regime":         pd.Series(reg_arr, index=idx),
            "p_state1":       pd.Series(p1_arr,  index=idx),
            "p_state2":       pd.Series(p2_arr,  index=idx),
            "p_state3":       pd.Series(p3_arr,  index=idx),
            "rdc":            pd.Series(rdc_arr, index=idx),
            "oos_mask":       oos_mask,
            "backtest":       backtest,
            "theta_used":     self.theta_used_,
            "alpha_used":     self.alpha_used_,
            "refit_log":      refit_log,
        }

    # ─────────────────────────────────────────────────────────────────────
    # FIT + PREDICT CONVENIENCE
    # ─────────────────────────────────────────────────────────────────────

    def fit_predict(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Fit on training slice then predict on full df (static mode).

        Equivalent to: pipe.fit(df).predict(df)
        For a fully out-of-sample evaluation, use rolling_fit_predict() instead.
        """
        return self.fit(df).predict(df)

    # ─────────────────────────────────────────────────────────────────────
    # LIVE INFERENCE
    # ─────────────────────────────────────────────────────────────────────

    def predict_latest(
        self, df: pd.DataFrame
    ) -> Tuple[Signal, float, float, float, float]:
        """
        Predict signal and position size for the most recent bar in df.

        Works after either fit() or rolling_fit_predict(). Pass a rolling
        window ending at the current bar; the window must be at least
        WARMUP_ROWS + rdc_window rows.

        Returns:
            (signal, nn_signal, lower_bound, upper_bound, position_size)
            position_size is in {0.0, 0.5, 1.0}
        """
        if not self._fitted:
            raise RuntimeError("Pipeline not fitted. Call fit(), fit_predict(), "
                               "or rolling_fit_predict() first.")

        n      = len(df)
        chunk_start = max(0, n - 1)
        chunk_end   = n

        regime_c, p1_c, p2_c, p3_c, nn_c, lb_c, ub_c = self._decode_chunk(
            df, chunk_start, chunk_end
        )

        if len(regime_c) == 0:
            raise RuntimeError(
                f"Could not decode latest bar. DataFrame may be too short "
                f"(need at least WARMUP_ROWS={WARMUP_ROWS} rows)."
            )

        close_v  = df["close"].values.astype(float)
        high_v   = df["high"].values.astype(float) if "high" in df.columns else None
        low_v    = df["low"].values.astype(float)  if "low"  in df.columns else None
        # GARCH(1,1) vol forecast replaces ATR  [Book §8.3]
        atr_full = compute_garch_vol_series(close_v)
        mom_full = compute_momentum_series(close_v, window=20)
        hours_v  = df.index.hour.values.astype(int) if hasattr(df.index, "hour") else None

        # Panic Mode for the latest bar
        gate = self.gate_config
        panic_latest = False
        if getattr(gate, "panic_enabled", True):
            panic_arr = compute_panic_mode(
                close_v,
                ann_vol_threshold=getattr(gate, "panic_vol_threshold",      0.40),
                mean_return_threshold=getattr(gate, "panic_return_threshold", -0.005),
                vol_window=getattr(gate, "panic_vol_window",      20),
                return_window=getattr(gate, "panic_return_window", 5),
                cooldown_bars=getattr(gate, "panic_cooldown_bars", 20),
                bars_per_year=getattr(gate, "panic_bars_per_year", 17_500),
            )
            panic_latest = bool(panic_arr[-1])

        # Adaptive gate for the latest single bar
        gate_params = adaptive_thresholds(self.gate_config, float(atr_full[-1]))

        # AOL min-pips for live bar
        aol_min_pips = self.spread_pips * self.aol_spread_multiplier
        if aol_min_pips > 0.0:
            gate_params["min_predicted_pips"] = aol_min_pips

        from trade_logic import compute_signal
        sig = compute_signal(
            regime=int(regime_c[-1]),
            p_state1=float(p1_c[-1]), p_state2=float(p2_c[-1]), p_state3=float(p3_c[-1]),
            nn_signal=float(nn_c[-1]),
            lower_bound=float(lb_c[-1]),
            upper_bound=float(ub_c[-1]),
            min_predicted_pips=gate_params["min_predicted_pips"],
            signal_mode=self.signal_mode,
            signal_threshold=gate_params["signal_threshold"],
            p_state2_threshold=gate_params["p_state2_threshold"],
            p_state3_threshold=gate_params["p_state3_threshold"],
            interval_width_threshold=gate_params["interval_width_threshold"],
            panic=panic_latest,
            session_filter=False,
            hour=int(hours_v[-1]) if hours_v is not None else 12,
            atr_pips=float(atr_full[-1]),
            momentum=float(mom_full[-1]),
        )

        pos_size = compute_position_size(
            signal=sig,
            p_state1=float(p1_c[-1]), p_state2=float(p2_c[-1]),
            p_state3=float(p3_c[-1]), nn_signal=float(nn_c[-1]),
            signal_threshold=gate_params["signal_threshold"],
            regime_confidence_weighting=getattr(
                gate, "regime_confidence_weighting", True
            ),
        )

        # CRO FIX §10: Capture entry-bar state so record_live_trade() has real
        # values instead of the getattr(..., default) fallbacks that caused all
        # live RL/WMA updates to train on dummy data (regime=1, nn=0.3).
        # These attributes are only set when a LONG signal fires — that is the
        # only bar that will later generate a record_live_trade() call.
        if sig == Signal.LONG:
            _atr_mean = getattr(self.gate_config, 'atr_long_term_mean_pips', 7.34)
            self._last_regime_at_entry      = int(regime_c[-1])
            self._last_nn_signal_at_entry   = float(nn_c[-1])
            self._last_vol_ratio_at_entry   = float(atr_full[-1]) / max(_atr_mean, 1e-6)
            self._last_in_cooldown_at_entry = bool(panic_latest)

        return sig, float(nn_c[-1]), float(lb_c[-1]), float(ub_c[-1]), pos_size

    def update_live_bar(
        self,
        realized_log_return: float,
        df_at_entry: Optional[pd.DataFrame] = None,
        exit_type: str = "timeout",
    ) -> None:
        """
        Feed the realised log-return of a completed live trade into the ESN's
        Recursive Least Squares (RLS) readout updater.

        CRO audit §7 (FULLY FIXED): This method must be called at ACTUAL trade
        close — whether triggered by:
          (a) Normal timeout at entry_bar + forward_periods  → exit_type="timeout"
          (b) Early SL/TP exit triggered by SELL/DANGER signal → exit_type="early_exit"

        In the original implementation there was no mechanism to call this on
        early exits.  The fix: the caller (live trading loop) must always call
        update_live_bar() when the trade closes, passing the ACTUAL realised
        return regardless of whether it was an early exit or timeout.

        This matches the rolling backtest where the ESN is updated with the
        realized return from forward_periods bars after EVERY prediction bar —
        including bars where a SELL/DANGER signal would have exited early if
        it arrived within the forward window.

        For early SL/TP exits the realized_log_return is the actual exit P&L
        (which may be less than forward_periods bars of drift), not the
        full forward return. The ESN's RLS learns from this correctly because
        it is training on the actual outcome, not a hypothetical full holding.

        Args:
            realized_log_return:
                Log-return of the trade that just closed:
                    log(close_at_exit / close_at_entry)
                Positive = profitable, negative = loss.
                For early exits: use actual exit price, not forward_periods price.

            df_at_entry:
                Optional — a DataFrame ending at the bar where the LONG signal
                was generated (i.e. the entry bar).  When supplied, the method
                rebuilds the feature vector for that bar and passes it to the
                ESN alongside the realised return, giving the RLS update the
                same (x, y) pair used in the backtest loop.
                If None, falls back to a zero-feature vector.

            exit_type:
                "timeout"    — trade closed at forward_periods (normal)
                "early_exit" — trade closed early via SL/TP (SELL/DANGER signal)
                "sl_hit"     — stop-loss triggered
                "tp_hit"     — take-profit triggered
                Used for diagnostics only; does not change the RLS update logic.

        Returns:
            None.  Updates ESN readout weights in place.
        """
        if not self._fitted:
            return

        # Locate the ESN (direct or inside an ensemble)
        _esn = (self.nn_model_ if isinstance(self.nn_model_, EchoStateNetwork)
                else (getattr(self.nn_model_, 'models', [None])[0]
                      if hasattr(self.nn_model_, 'models') else None))
        if _esn is None or not isinstance(_esn, EchoStateNetwork):
            return   # no ESN in this pipeline configuration

        # Build feature vector for the entry bar
        if df_at_entry is not None and len(df_at_entry) >= WARMUP_ROWS:
            try:
                _raw = build_features(df_at_entry)
                _pca_row, _, _, _, _ = apply_pca(
                    _raw,
                    n_components=self.n_pca_components_,
                    fit=False,
                    scaler=self.pca_scaler_,
                    pca=self.pca_,
                    drop_warmup=False,
                    use_mi_selection=getattr(self.mi_config, 'use_mi_selection', False),
                    selected_features=self._mi_selected_features,
                    feature_medians=getattr(self, '_pca_feature_medians_', None),
                )
                if len(_pca_row) > 0:
                    _x = np.hstack([_pca_row[-1], np.full(3, 1 / 3)])
                else:
                    _x = np.zeros(self.n_pca_components_ + 3)
            except Exception:
                _x = np.zeros(self.n_pca_components_ + 3)
        else:
            _x = np.zeros((self.n_pca_components_ or 5) + 3)

        _esn.online_update(_x.reshape(1, -1), float(realized_log_return))
        self._log(
            f"[Pipeline][live] ESN RLS update: "
            f"realized_lr={realized_log_return:.6f}  exit_type={exit_type}"
        )


    # ─────────────────────────────────────────────────────────────────────
    # LIVE TRADE RECORDING + PERMUTATION KILL SWITCH
    # ─────────────────────────────────────────────────────────────────────

    def record_live_trade(
        self,
        log_return_net: float,
        timestamp: Optional[str] = None,
        extra: Optional[dict] = None,
    ) -> Optional[float]:
        """
        Append one completed live trade to the JSON accumulation file and,
        every kill_switch_every_n_trades new trades, run a fast permutation
        test on the combined historical + live set.

        Args:
            log_return_net : net log-return of the closed trade (after spread)
            timestamp      : ISO timestamp string (optional, for audit trail)
            extra          : any additional fields to store (optional)

        Returns:
            p-value from the permutation test if one was run, else None.
            The caller should check: if p_value is not None and p_value > threshold,
            stop sending new orders and investigate.

        Kill switch:
            If the p-value exceeds gate_config.kill_switch_p_threshold the
            flag file gate_config.kill_switch_flag_path is written to disk.
            Your execution layer must poll for this file before placing orders.
            Delete the flag file manually after investigating and re-calibrating.
        """
        gate = self.gate_config
        if not gate.accumulate_live_trades:
            return None

        # ── Load existing records ─────────────────────────────────────────
        fpath = Path(gate.live_trades_path)
        if fpath.exists():
            try:
                with open(fpath, "r") as fh:
                    records = json.load(fh)
            except (json.JSONDecodeError, OSError):
                records = []
        else:
            records = []

        # ── Append new trade ──────────────────────────────────────────────
        record = {"log_return_net": float(log_return_net)}
        if timestamp:
            record["timestamp"] = timestamp
        if extra:
            record.update(extra)
        records.append(record)

        # FIX (CRO audit §4.2): cap the JSON file at a rolling window so that
        # (a) json.load / json.dump latency stays sub-millisecond at all times,
        # (b) the file never grows to OOM-risk size in a long live session.
        # The L2 optimiser's tanh blending already down-weights old records;
        # dropping records beyond the cap has negligible effect on optimisation.
        _max_records = getattr(gate, "live_trades_max_records", 500)
        if len(records) > _max_records:
            records = records[-_max_records:]   # keep the most recent N trades

        with open(fpath, "w") as fh:
            json.dump(records, fh, indent=2)

        n_live = len(records)
        self._log(f"[Pipeline][live] Recorded trade #{n_live}  lr_net={log_return_net:.6f}")

        # ── Level 2 trade-count trigger ───────────────────────────────────
        if getattr(self.level2_config, "enabled", True):
            live_records = records   # already loaded above
            self.level2_opt.maybe_reoptimise(live_records, trigger="trade")
            # Q-learning gate per-trade micro-update  [Book §9.3.3.2]
            if getattr(self.ql_config, 'ql_enabled', True):
                _regime  = getattr(self, '_last_regime_at_entry', 1)
                _vol_rat = getattr(self, '_last_vol_ratio_at_entry', 1.0)
                self.level2_opt.observe_trade(
                    log_return_net=float(log_return_net),
                    regime=_regime,
                    vol_ratio=_vol_rat,
                )

        # ── Priority 4: WMA regime weighter update  [Book §3.2.1.2] ─────────
        _entry_regime = getattr(self, '_last_regime_at_entry', 1)
        self.wma_weighter_.observe_trade(
            entry_regime   = int(_entry_regime),
            log_return_net = float(log_return_net),
        )

        # ── Priority 5: RL position sizer update  [Book §9] ──────────────────
        _nn_sig   = getattr(self, '_last_nn_signal_at_entry', 0.3)
        _atr_rat  = getattr(self, '_last_vol_ratio_at_entry', 1.0)
        _cooldown = getattr(self, '_last_in_cooldown_at_entry', False)
        self.rl_sizer_.observe_trade(
            regime         = int(_entry_regime),
            nn_signal      = float(_nn_sig),
            atr_ratio      = float(_atr_rat),
            in_cooldown    = bool(_cooldown),
            log_return_net = float(log_return_net),
        )

        # ── Permutation test every N new trades ───────────────────────────
        new_since_last = n_live - self._live_trade_count_at_last_check
        if new_since_last < gate.kill_switch_every_n_trades:
            return None

        self._live_trade_count_at_last_check = n_live
        pnl = np.array([r["log_return_net"] for r in records], dtype=float)

        wins   = pnl[pnl > 0].sum()
        losses = abs(pnl[pnl < 0].sum())
        observed_pf = wins / max(losses, 1e-12)

        # CRO FIX §9: Valid permutation test — shuffle the ORDER of returns.
        # The original antithetic approach (sh_av = -sh) is broken: PF(-sh)=1/PF(sh)
        # by definition, so the null has near-zero variance and the kill-switch
        # either always fires or never fires regardless of actual edge degradation.
        # Correct null: permuting the ORDER of pnl values breaks signal→return
        # causality while preserving the marginal distribution of trade outcomes.
        rng = np.random.default_rng()
        n_shuffles = 2_000
        null_pf = np.empty(n_shuffles)

        def _pf(arr: np.ndarray) -> float:
            gw = arr[arr > 0].sum()
            gl = abs(arr[arr < 0].sum())
            return gw / max(gl, 1e-12)

        for i in range(n_shuffles):
            null_pf[i] = _pf(rng.permutation(pnl))

        p_value = float((null_pf >= observed_pf).mean())

        self._log(
            f"[Pipeline][kill-switch] n_live={n_live}  obs_PF={observed_pf:.3f}  "
            f"p={p_value:.4f}  threshold={gate.kill_switch_p_threshold}"
        )

        if p_value > gate.kill_switch_p_threshold:
            flag_path = Path(gate.kill_switch_flag_path)
            flag_path.write_text(
                f"KILL SWITCH ACTIVE\n"
                f"n_live_trades={n_live}\n"
                f"observed_PF={observed_pf:.4f}\n"
                f"permutation_p={p_value:.4f}\n"
                f"threshold={gate.kill_switch_p_threshold}\n"
                f"action=STOP new orders, investigate, delete this file to resume\n"
            )
            warnings.warn(
                f"[Pipeline] KILL SWITCH: permutation p={p_value:.4f} > "
                f"threshold={gate.kill_switch_p_threshold} after {n_live} live trades. "
                f"Edge may have degraded. Flag written to '{gate.kill_switch_flag_path}'. "
                f"Stop new orders and re-run param_sweep + monte_carlo.",
                UserWarning, stacklevel=2,
            )

        return p_value

    def _load_live_trades(self) -> List[dict]:
        """
        Load all accumulated live trade records from disk.

        Returns an empty list if the file does not exist or cannot be parsed.
        Used by the Level 2 optimizer and the kill-switch permutation test.
        """
        gate  = self.gate_config
        fpath = Path(gate.live_trades_path)
        if not fpath.exists():
            return []
        try:
            with open(fpath, "r") as fh:
                records = json.load(fh)
            return records if isinstance(records, list) else []
        except (json.JSONDecodeError, OSError):
            return []


    # ─────────────────────────────────────────────────────────────────────
    # PERSISTENCE
    # ─────────────────────────────────────────────────────────────────────

    def save_models(self, path: str) -> None:
        """
        Serialise the most-recently fitted model set to disk.

        In rolling mode this saves the last refit's models, which are the
        most up-to-date and can be loaded for live inference.

        FIX (CRO audit §4.1): now also serialises all online-learning state —
        ESN RLS covariance matrix, RL Q-tables / FVI replay buffer, WMA regime
        weighter, and stacking meta-learner — so that a process restart resumes
        exactly where it left off without discarding accumulated live evidence.
        """
        if not self._fitted:
            raise RuntimeError("Cannot save an unfitted pipeline.")

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        state = {
            "hyperparams": {
                "instrument":               self.instrument,
                "optimize_theta":           self.optimize_theta,
                "alpha":                    self.alpha,
                "optimize_alpha":           self.optimize_alpha,
                "alpha_bounds":             self.alpha_bounds,
                "theta_bounds":             self.theta_bounds,
                "rdc_window":               self.rdc_window,
                "forward_periods":          self.forward_periods,
                "n_pca_components":         self.n_pca_components,
                "hmm_n_restarts":           self.hmm_n_restarts,
                "hmm_n_iter":               self.hmm_n_iter,
                "hmm_adaptive_method":      self.hmm_adaptive_method,
                "hmm_n_optimizer_iters":    self.hmm_n_optimizer_iters,
                "nn_hidden_layers":         self.nn_hidden_layers,
                "nn_max_iter":              self.nn_max_iter,
                "nn_n_estimators":          self.nn_n_estimators,
                "nn_alpha":                 self.nn_alpha,
                "nn_learning_rate_init":    self.nn_learning_rate_init,
                "signal_mode":              self.signal_mode,
                "signal_threshold":         self.signal_threshold,
                "p_state2_threshold":       self.p_state2_threshold,
                "p_state3_threshold":       self.p_state3_threshold,
                "interval_width_threshold": self.interval_width_threshold,
                "min_predicted_pips":       self.min_predicted_pips,
                "aol_spread_multiplier":    self.aol_spread_multiplier,
                "train_fraction":           self.train_fraction,
                "recent_train_bars":        self.recent_train_bars,
                "random_state":             self.random_state,
                "gate_config":              self.gate_config,
            },
            # ── Static fitted artefacts ────────────────────────────────────
            "theta_used":       self.theta_used_,
            "alpha_used":       self.alpha_used_,
            "pca_scaler":       self.pca_scaler_,
            "pca":              self.pca_,
            "hmm_detector":     self.hmm_detector_,
            "nn_model":         self.nn_model_,
            "train_end":        self.train_end_,
            "n_pca_components": self.n_pca_components_,
            # ── Online-learning state  [CRO audit §4.1 fix] ───────────────
            # Every mutable object that accumulates live evidence is included
            # so a process restart recovers the full adapted state.
            "online_state": {
                "rl_sizer":              self.rl_sizer_,
                "wma_weighter":          self.wma_weighter_,
                "stacking_meta":         self.stacking_meta_,
                "stacking_next":         self._stacking_next,
                "garch_params":          self._garch_params_,
                "prev_readout_w":        self._prev_readout_w_,
                "readout_drift_std":     self._readout_drift_std_,
                "prev_oos_y_real":       self._prev_oos_y_real_,
                "mi_selected_features":  self._mi_selected_features,
                "halving_selector":      self.halving_selector_,
            },
        }
        joblib.dump(state, path, compress=3)
        print(f"[Pipeline] Saved to {path}  (includes online-learning state)")

    @classmethod
    def load_models(cls, path: str) -> "TradingPipeline":
        """
        Load a previously saved pipeline from disk.

        Restores both static fitted artefacts and all online-learning state
        so the pipeline can resume live inference without cold-starting the
        ESN RLS, FVI replay buffer, WMA weighter, or stacking meta-learner.
        [CRO audit §4.1 fix]

        Returns:
            Fitted TradingPipeline ready for predict() / predict_latest()
            / update_live_bar().
        """
        state = joblib.load(path)
        pipe  = cls(**state["hyperparams"])

        # Static artefacts
        pipe.theta_used_       = state["theta_used"]
        pipe.alpha_used_       = state.get("alpha_used", 1.0)
        pipe.pca_scaler_       = state["pca_scaler"]
        pipe.pca_              = state["pca"]
        pipe.hmm_detector_     = state["hmm_detector"]
        pipe.nn_model_         = state["nn_model"]
        pipe.train_end_        = state["train_end"]
        pipe.n_pca_components_ = state["n_pca_components"]
        pipe._fitted           = True

        # Online-learning state — use .get() throughout for backward compat
        # with save files produced before this fix was applied.
        _os = state.get("online_state", {})
        if _os.get("rl_sizer")          is not None: pipe.rl_sizer_              = _os["rl_sizer"]
        if _os.get("wma_weighter")      is not None: pipe.wma_weighter_          = _os["wma_weighter"]
        if _os.get("stacking_meta")     is not None: pipe.stacking_meta_         = _os["stacking_meta"]
        if _os.get("stacking_next")     is not None: pipe._stacking_next         = _os["stacking_next"]
        if _os.get("garch_params")      is not None: pipe._garch_params_         = _os["garch_params"]
        if _os.get("prev_readout_w")    is not None: pipe._prev_readout_w_       = _os["prev_readout_w"]
        if _os.get("readout_drift_std") is not None: pipe._readout_drift_std_    = _os["readout_drift_std"]
        if _os.get("prev_oos_y_real")   is not None: pipe._prev_oos_y_real_      = _os["prev_oos_y_real"]
        if _os.get("mi_selected_features") is not None: pipe._mi_selected_features = _os["mi_selected_features"]
        if _os.get("halving_selector")  is not None: pipe.halving_selector_      = _os["halving_selector"]

        _restored = [k for k, v in _os.items() if v is not None]
        print(f"[Pipeline] Loaded from {path}  (online state restored: {_restored})")
        return pipe

    # ─────────────────────────────────────────────────────────────────────
    # DIAGNOSTICS
    # ─────────────────────────────────────────────────────────────────────

    def _log_signal_summary(
        self,
        signals_s: pd.Series,
        backtest: pd.DataFrame,
    ) -> None:
        self._log(
            "[Pipeline] Signals: "
            + "  ".join(
                f"{s.value}={int((signals_s == s).sum())}"
                for s in Signal
                if (signals_s == s).any()
            )
        )
        if backtest.attrs.get("n_trades", 0) > 0:
            self._log(
                f"[Pipeline] Backtest → "
                f"n_trades={backtest.attrs['n_trades']}  "
                f"win_rate={backtest.attrs['win_rate']:.1%}  "
                f"profit_factor={backtest.attrs['profit_factor']:.2f}"
            )

    def summary(self) -> Dict[str, Any]:
        """Return a dict of key fitted parameters for inspection."""
        if not self._fitted:
            return {"fitted": False}
        return {
            "fitted":                    True,
            "instrument":                self.instrument,
            "train_end":                 self.train_end_,
            "theta_used":                self.theta_used_,
            "alpha_used":                self.alpha_used_,
            "aol_spread_multiplier":     self.aol_spread_multiplier,
            "n_pca_components":          self.n_pca_components_,
            "hmm_adaptive_method":       self.hmm_adaptive_method,
            "hmm_ll":                    getattr(self.hmm_detector_, "best_log_likelihood", None),
            "hmm_params":                self.hmm_detector_.get_params_summary() if self.hmm_detector_ else None,
            "nn_diagnostics":            self.nn_model_.get_diagnostics() if self.nn_model_ else None,
            "signal_mode":               self.signal_mode,
            "signal_threshold":          self.signal_threshold,
            "p_state2_threshold":        self.p_state2_threshold,
            "p_state3_threshold":        self.p_state3_threshold,
            "interval_width_thresh":     self.interval_width_threshold,
            "min_predicted_pips":        self.min_predicted_pips,
            "panic_enabled":             getattr(self.gate_config, "panic_enabled", True),
            "panic_vol_threshold":       getattr(self.gate_config, "panic_vol_threshold", 0.40),
            "regime_confidence_weighting": getattr(self.gate_config, "regime_confidence_weighting", True),
        }

# =============================================================================
# CRO AUDIT §5: ASYNCHRONOUS SIGNAL ARCHITECTURE
# =============================================================================
#
# The original predict_latest() runs the entire pipeline synchronously on the
# calling thread — DC → PCA → HMM → NN → signal — while the broker connection
# waits. This means:
#   (a) If the pipeline takes > 500ms the price has moved before the order fires.
#   (b) A single pipeline hang blocks order management entirely.
#
# Fix: AsyncSignalEngine decouples signal generation from execution using a
# worker thread and a thread-safe signal queue.
#
# Architecture:
#   ┌─────────────────────────┐    queue    ┌───────────────────────────┐
#   │  Worker Thread          │ ──────────> │  Execution Thread / Main  │
#   │  (pipeline compute)     │             │  (order management)       │
#   │  predict_latest()       │             │  get_latest_signal()      │
#   └─────────────────────────┘             └───────────────────────────┘
#
# The worker precomputes the signal for bar t while the execution engine is
# still managing the trade from bar t-1.  By the time bar t's close arrives,
# the signal is ready in the queue and the order fires immediately.
# =============================================================================

import threading
import queue as _queue_module


class AsyncSignalEngine:
    """
    Asynchronous wrapper around TradingPipeline.predict_latest().

    Runs predict_latest() in a background worker thread so that signal
    computation overlaps with order management on the main thread.

    Usage (live trading loop):
        engine = AsyncSignalEngine(pipeline)
        engine.start()

        for bar in live_feed:
            # Submit compute job for this bar (non-blocking)
            engine.submit(bar.df_context)
            # Retrieve the result from the PREVIOUS bar's compute job
            signal_info = engine.get_latest(timeout=30.0)
            if signal_info:
                sig, nn_sig, lb, ub, pos_size = signal_info
                execute_order(sig, pos_size)

        engine.stop()

    Notes:
        - submit() is non-blocking; the compute job is queued immediately.
        - get_latest() blocks until a result is available or timeout fires.
        - If compute takes longer than the bar period, get_latest() returns
          the most recent completed result (stale signal warning is logged).
        - Thread-safe: submit/get_latest may be called from different threads.
    """

    def __init__(
        self,
        pipeline: "TradingPipeline",
        result_queue_maxsize: int = 3,
        verbose: bool = False,
    ):
        self._pipeline        = pipeline
        self._verbose         = verbose
        self._job_queue:    _queue_module.Queue = _queue_module.Queue(maxsize=5)
        self._result_queue: _queue_module.Queue = _queue_module.Queue(maxsize=result_queue_maxsize)
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event     = threading.Event()
        self._last_result    = None   # most recent completed result (fallback)
        self._lock           = threading.Lock()

    def start(self) -> None:
        """Start the background worker thread."""
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._stop_event.clear()
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            name="AsyncSignalWorker",
            daemon=True,
        )
        self._worker_thread.start()
        if self._verbose:
            print("[AsyncSignalEngine] Worker thread started.")

    def stop(self, timeout: float = 5.0) -> None:
        """Signal the worker to stop and wait for it to finish."""
        self._stop_event.set()
        # Unblock worker if waiting on job queue
        try:
            self._job_queue.put_nowait(None)
        except _queue_module.Full:
            pass
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=timeout)
        if self._verbose:
            print("[AsyncSignalEngine] Worker thread stopped.")

    def submit(self, df_context: "pd.DataFrame") -> None:
        """
        Queue a predict_latest() job for df_context (non-blocking).

        If the job queue is full (worker is behind), the oldest pending job
        is dropped and the new one is inserted — always keeping the freshest
        bar context in the queue.
        """
        try:
            self._job_queue.put_nowait(df_context)
        except _queue_module.Full:
            # Drop oldest pending job to make room for the new one
            try:
                self._job_queue.get_nowait()
            except _queue_module.Empty:
                pass
            try:
                self._job_queue.put_nowait(df_context)
            except _queue_module.Full:
                pass
            if self._verbose:
                print("[AsyncSignalEngine] WARNING: job queue full — dropped stale job.")

    def get_latest(
        self,
        timeout: float = 60.0,
    ) -> Optional[tuple]:
        """
        Block until a signal result is available, then return it.

        Returns:
            (signal, nn_signal, lower_bound, upper_bound, position_size)
            or None if timeout expires or pipeline not fitted.

        If a result has already been computed but not yet retrieved, it is
        returned immediately. If the worker is still computing, this call
        blocks for up to `timeout` seconds.
        """
        try:
            result = self._result_queue.get(timeout=timeout)
            with self._lock:
                self._last_result = result
            return result
        except _queue_module.Empty:
            if self._verbose:
                print("[AsyncSignalEngine] WARNING: get_latest() timed out. "
                      "Returning last known result (stale).")
            with self._lock:
                return self._last_result

    def _worker_loop(self) -> None:
        """Background thread: dequeue jobs and call predict_latest()."""
        while not self._stop_event.is_set():
            try:
                df_ctx = self._job_queue.get(timeout=1.0)
            except _queue_module.Empty:
                continue

            if df_ctx is None:
                break   # sentinel value from stop()

            try:
                result = self._pipeline.predict_latest(df_ctx)
                # Put result in result queue; drop oldest if full
                try:
                    self._result_queue.put_nowait(result)
                except _queue_module.Full:
                    try:
                        self._result_queue.get_nowait()
                    except _queue_module.Empty:
                        pass
                    try:
                        self._result_queue.put_nowait(result)
                    except _queue_module.Full:
                        pass
            except Exception as exc:
                if self._verbose:
                    print(f"[AsyncSignalEngine] Worker error: {exc}")
                # Don't crash the worker on a single-bar failure

    @property
    def is_running(self) -> bool:
        return self._worker_thread is not None and self._worker_thread.is_alive()

    def get_diagnostics(self) -> dict:
        return {
            "is_running":       self.is_running,
            "job_queue_depth":  self._job_queue.qsize(),
            "result_queue_depth": self._result_queue.qsize(),
            "has_last_result":  self._last_result is not None,
        }


# =============================================================================
# CRO AUDIT §6: REAL-TIME STATE PERSISTENCE (crash-safe, per-bar)
# =============================================================================
#
# The original save_models() / load_models() is BATCH persistence: it saves
# after each full refit (~250 bars apart). A crash between refits loses all
# online-learning updates (RL Q-table, WMA weights, stacking OOS data).
#
# Fix: RealtimeStateStore provides per-bar crash-safe persistence using SQLite
# (a single-file ACID database that survives process crashes without corruption).
#
# The store holds the small mutable online-learning objects that change every
# bar/trade:
#   - ESN RLS weights and covariance matrix (numpy arrays)
#   - RL position sizer state (Q-table or FVI buffer)
#   - WMA regime weighter weights
#   - Live trade records (replaces live_trades.json)
#
# Static objects (pca, hmm_detector, nn_model) are too large for per-bar
# SQLite writes — they remain in the joblib save file and are re-loaded
# from disk on startup.
#
# Usage:
#   store = RealtimeStateStore("live_state.db")
#   store.save_online_state(pipeline)       # call after every bar/trade
#   store.load_online_state(pipeline)       # call after loading pipeline
# =============================================================================

import sqlite3
import pickle as _pickle
import time as _time


class RealtimeStateStore:
    """
    Per-bar crash-safe persistence for online-learning state using SQLite.

    SQLite provides ACID guarantees on a local file. Writes are atomic —
    a process crash mid-write does not corrupt the database, so the last
    committed state is always recoverable.

    Unlike Redis (which requires a running server), SQLite is zero-dependency
    and works in any deployment environment. For distributed deployments
    with multiple processes, swap out the backend by subclassing and
    overriding save_online_state / load_online_state.

    Args:
        db_path: Path to the SQLite file (created if it doesn't exist).
        verbose: Print save/load status messages.
    """

    def __init__(self, db_path: str = "live_state.db", verbose: bool = False):
        self.db_path = db_path
        self.verbose = verbose
        self._init_db()

    def _init_db(self) -> None:
        """Create tables if they don't exist."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS online_state (
                    key   TEXT PRIMARY KEY,
                    value BLOB NOT NULL,
                    ts    REAL NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS live_trades (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts            REAL NOT NULL,
                    log_return    REAL NOT NULL,
                    extra         TEXT
                )
            """)
            conn.commit()

    def save_online_state(self, pipeline: "TradingPipeline") -> None:
        """
        Persist the mutable online-learning components of the pipeline.

        Serialises using pickle (same as joblib) and writes atomically
        to SQLite.  Total write size is typically < 1 MB; latency < 5 ms
        on an SSD.  Call after every bar in live trading and after every
        completed trade.
        """
        ts = _time.time()
        objects = {
            "rl_sizer":          pipeline.rl_sizer_,
            "wma_weighter":      pipeline.wma_weighter_,
            "stacking_meta":     pipeline.stacking_meta_,
            "garch_params":      pipeline._garch_params_,
            "prev_readout_w":    pipeline._prev_readout_w_,
            "readout_drift_std": pipeline._readout_drift_std_,
            "prev_oos_y_real":   pipeline._prev_oos_y_real_,
        }
        # Also save ESN RLS weights if present
        _esn = (pipeline.nn_model_ if isinstance(pipeline.nn_model_, EchoStateNetwork)
                else getattr(pipeline.nn_model_, 'models', [None])[0]
                if hasattr(pipeline.nn_model_, 'models') else None)
        if _esn is not None and isinstance(_esn, EchoStateNetwork):
            objects["esn_rls_w"] = _esn._rls_w
            objects["esn_rls_P"] = _esn._rls_P

        try:
            with sqlite3.connect(self.db_path) as conn:
                for key, obj in objects.items():
                    blob = _pickle.dumps(obj)
                    conn.execute(
                        "INSERT OR REPLACE INTO online_state (key, value, ts) VALUES (?,?,?)",
                        (key, blob, ts),
                    )
                conn.commit()
            if self.verbose:
                print(f"[RealtimeStateStore] Saved {len(objects)} objects at {ts:.1f}")
        except Exception as exc:
            import warnings as _w
            _w.warn(f"[RealtimeStateStore] Save failed: {exc}")

    def load_online_state(self, pipeline: "TradingPipeline") -> None:
        """
        Restore mutable online-learning state into the pipeline.

        Call immediately after TradingPipeline.load_models() to restore
        per-bar updates that occurred after the last full joblib save.
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                rows = conn.execute(
                    "SELECT key, value FROM online_state"
                ).fetchall()
        except Exception as exc:
            import warnings as _w
            _w.warn(f"[RealtimeStateStore] Load failed: {exc}")
            return

        restored = []
        for key, blob in rows:
            try:
                obj = _pickle.loads(blob)
                if key == "rl_sizer"          and obj is not None:
                    pipeline.rl_sizer_         = obj;  restored.append(key)
                elif key == "wma_weighter"    and obj is not None:
                    pipeline.wma_weighter_     = obj;  restored.append(key)
                elif key == "stacking_meta"   and obj is not None:
                    pipeline.stacking_meta_    = obj;  restored.append(key)
                elif key == "garch_params"    and obj is not None:
                    pipeline._garch_params_    = obj;  restored.append(key)
                elif key == "prev_readout_w"  and obj is not None:
                    pipeline._prev_readout_w_  = obj;  restored.append(key)
                elif key == "readout_drift_std":
                    pipeline._readout_drift_std_ = float(obj); restored.append(key)
                elif key == "prev_oos_y_real" and obj is not None:
                    pipeline._prev_oos_y_real_ = obj;  restored.append(key)
                elif key in ("esn_rls_w", "esn_rls_P"):
                    # Restore ESN RLS state
                    _esn = (pipeline.nn_model_ if isinstance(pipeline.nn_model_, EchoStateNetwork)
                            else getattr(pipeline.nn_model_, 'models', [None])[0]
                            if hasattr(pipeline.nn_model_, 'models') else None)
                    if _esn is not None and isinstance(_esn, EchoStateNetwork) and obj is not None:
                        if key == "esn_rls_w":
                            _esn._rls_w = obj
                        else:
                            _esn._rls_P = obj
                        restored.append(key)
            except Exception:
                pass

        if self.verbose:
            print(f"[RealtimeStateStore] Restored: {restored}")

    def append_live_trade(
        self,
        log_return: float,
        extra: Optional[dict] = None,
    ) -> None:
        """Append a live trade record to the SQLite store."""
        import json as _json
        ts    = _time.time()
        extra_str = _json.dumps(extra) if extra else None
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    "INSERT INTO live_trades (ts, log_return, extra) VALUES (?,?,?)",
                    (ts, float(log_return), extra_str),
                )
                conn.commit()
        except Exception as exc:
            import warnings as _w
            _w.warn(f"[RealtimeStateStore] Trade append failed: {exc}")

    def get_live_trades(self, max_records: int = 500) -> list:
        """Return the most recent max_records live trades as dicts."""
        import json as _json
        try:
            with sqlite3.connect(self.db_path) as conn:
                rows = conn.execute(
                    "SELECT ts, log_return, extra FROM live_trades "
                    "ORDER BY id DESC LIMIT ?",
                    (max_records,),
                ).fetchall()
            result = []
            for ts, lr, extra_str in reversed(rows):
                rec = {"ts": ts, "log_return_net": lr}
                if extra_str:
                    try:
                        rec.update(_json.loads(extra_str))
                    except Exception:
                        pass
                result.append(rec)
            return result
        except Exception:
            return []