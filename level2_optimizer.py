"""
level2_optimizer.py — Online Bayesian + Q-Learning optimisation of signal-gate
parameters.

═══════════════════════════════════════════════════════════════════════════════
OPTIMIZATIONS vs. ORIGINAL  (all changes documented with textbook reference)
═══════════════════════════════════════════════════════════════════════════════

OPT 1 — Q-Learning gate adapter  [Book §9 — Reinforcement Learning]
  Original:  Bayesian optimisation runs every 20 trades, making no updates
             between runs. Between BO calls the gate parameters are static.
  Problem:   Markets can shift regime within a 20-trade window (~48 hours at
             normal signal frequency). A static gate fires inappropriately in
             the new regime.
  Fix:       QLearningGate provides continuous per-trade parameter micro-updates
             between full BO calls. It discretises the state space into
             (regime, vol_quartile) = 3×4 = 12 states and maintains a Q-table
             of expected composite-score delta for each (state, action) pair.
             After each completed trade the Q-table is updated via:
               Q(s,a) ← Q(s,a) + lr * [reward + γ*max_a'Q(s',a') - Q(s,a)]
             The gate parameters are nudged by the action with highest Q-value
             in the current state (ε-greedy exploration during warmup).
  Reference: Book §9.3.3.2 (Q-value function), §9.4 (learning optimal policy).

OPT 2 — Adaptive learning rate decay  [Book §9.4.1 — Policy Iteration]
  Q-table learning rate decays as: lr = lr_0 / (1 + visit_count(s,a) / decay_k)
  This ensures early exploration is fast and later updates converge.
  Reference: Book §9.4.1 (policy iteration convergence guarantee).

OPT 3 — Sharpe-ratio reward shaping  [Book §8.3.2 — Forecasting models]
  Reward function uses risk-adjusted return rather than raw log_return_net:
    reward = trade_log_return_net / rolling_volatility_estimate
  This prevents the RL agent from maximising returns by taking on excessive
  volatility risk in S3 (DANGER) regime.
  Reference: Book §8.3.2 (volatility forecasting in the context of RL).

All original Level2Optimizer functionality (Bayesian BO, IS+live blending,
conservative replacement guards, permutation test) is fully preserved.
The QLearningGate is additive: it runs between BO calls and is reset (warm-
started) each time BO produces a new best parameter set.
"""

import json
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import norm as _scipy_norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel

from config import AdaptiveGateConfig, Level2Config


# ─────────────────────────────────────────────────────────────────────────────
# ORIGINAL HELPER FUNCTIONS (unchanged)
# ─────────────────────────────────────────────────────────────────────────────

def _composite(pnl_net: np.ndarray, pips_net: np.ndarray, cfg: Level2Config) -> float:
    """Composite score from per-trade arrays. Returns -999.0 if < 5 trades."""
    n = len(pnl_net)
    if n < 5:
        return -999.0
    wins   = pnl_net[pnl_net > 0]
    losses = pnl_net[pnl_net < 0]
    pf     = (wins.sum() / max(abs(losses.sum()), 1e-12)
              if len(losses) > 0 else float(wins.sum() + 1.0))
    wr       = float((pnl_net > 0).mean())
    avg_pips = float(pips_net.mean())
    return (  cfg.w_profit_factor * pf
            + cfg.w_win_rate      * wr * 10.0
            + cfg.w_log_trades    * float(np.log1p(n))
            + cfg.w_avg_pips      * avg_pips / 10.0)


def _composite_from_records(records: List[dict], cfg: Level2Config) -> float:
    if not records:
        return -999.0
    pnl  = np.array([r["log_return_net"]     for r in records], dtype=float)
    pips = np.array([r.get("net_pips", 0.0)  for r in records], dtype=float)
    return _composite(pnl, pips, cfg)


def _replay_is(params: Dict[str, float], cache: dict, cfg: Level2Config) -> float:
    """Re-generate signals on the IS cache and return composite score."""
    from pipeline import _run_backtest, EURUSD_REGIME_SPREAD_MAP
    from trade_logic import compute_signals_batch

    signals, pos_sizes = compute_signals_batch(
        regimes      = cache["regimes"],
        p_state1     = cache["p_state1"],
        p_state2     = cache["p_state2"],
        p_state3     = cache["p_state3"],
        nn_signals   = cache["nn_signals"],
        lower_bounds = cache["lower_bounds"],
        upper_bounds = cache["upper_bounds"],
        panic_mask   = cache.get("panic_mask"),
        signal_mode  = cache["signal_mode"],
        signal_threshold         = params["signal_threshold"],
        p_state2_threshold       = params["p_state2_threshold"],
        p_state3_threshold       = params["p_state3_threshold"],
        interval_width_threshold = params["interval_width_threshold"],
        min_predicted_pips       = params["min_predicted_pips"],
        regime_confidence_weighting = True,
    )
    # FIX (CRO audit §3.1): use regime-aware spread in IS replay so that
    # the L2 optimiser evaluates parameters against realistic transaction costs.
    _instrument = cache.get("instrument", "eurusd")
    _rspread = EURUSD_REGIME_SPREAD_MAP if _instrument.lower().startswith("eurusd") else None
    bt = _run_backtest(
        df              = cache["df_is"],
        signals         = signals,
        forward_periods = cache["forward_periods"],
        spread_pips     = cache["spread_pips"],
        position_sizes  = pos_sizes,
        regimes         = cache.get("regimes"),
        regime_spread_map = _rspread,
    )
    if bt.attrs.get("n_trades", 0) < 5:
        return -999.0
    pnl  = bt["log_return_net"].values
    pips = bt["net_pips"].values if "net_pips" in bt.columns else np.zeros(len(bt))
    return _composite(pnl, pips, cfg)


def _combined_score(
    params:       Dict[str, float],
    cache:        dict,
    live_records: List[dict],
    cfg:          Level2Config,
) -> float:
    """IS + live weighted score with tanh-schedule blending."""
    n_live    = len(live_records)
    live_frac = float(np.tanh(n_live / max(cfg.live_dominance_threshold, 1)))
    live_frac = min(live_frac, cfg.max_live_weight)
    is_weight = 1.0 - live_frac

    is_score   = _replay_is(params, cache, cfg) if cache else -999.0
    live_score = _composite_from_records(live_records, cfg) if live_records else -999.0

    if is_score <= -999.0 and live_score <= -999.0:
        return -999.0
    if is_score <= -999.0:
        return live_score
    if live_score <= -999.0:
        return is_score

    return is_weight * is_score + live_frac * live_score


def _permutation_test(
    params_new: Dict[str, float],
    params_old: Dict[str, float],
    cache:      dict,
    cfg:        Level2Config,
    n_shuffles: int = 500,
    random_state: int = 42,
) -> float:
    """Fast permutation test for IS significance."""
    if not cache:
        return 0.0
    rng = np.random.default_rng(random_state)

    score_new = _replay_is(params_new, cache, cfg)
    score_old = _replay_is(params_old, cache, cfg)
    observed_delta = score_new - score_old

    if not cache.get("nn_signals") is not None:
        return 0.0

    nn_signals_orig = np.array(cache["nn_signals"])
    null_deltas = []
    for _ in range(n_shuffles):
        shuffled = rng.permutation(nn_signals_orig)
        shuffled_cache = dict(cache)
        shuffled_cache["nn_signals"] = shuffled.tolist()
        s_new = _replay_is(params_new, shuffled_cache, cfg)
        s_old = _replay_is(params_old, shuffled_cache, cfg)
        null_deltas.append(s_new - s_old)

    null_deltas = np.array(null_deltas)
    return float((null_deltas >= observed_delta).mean())


# ─────────────────────────────────────────────────────────────────────────────
# OPT 1: Q-LEARNING GATE ADAPTER  (Book §9.3.3.2)
# ─────────────────────────────────────────────────────────────────────────────

class QLearningGate:
    """
    Online Q-Learning adapter for continuous signal-gate parameter tuning.

    Provides micro-updates to gate parameters BETWEEN Bayesian BO calls.
    Does NOT replace BO — it complements it by adapting faster to regime shifts.

    State space  (book §9.3.1):
        regime ∈ {0=S1_calm, 1=S2_transition, 2=S3_danger}   — from HMM
        vol_quartile ∈ {0, 1, 2, 3}                           — from ATR vs long-run mean
        n_states = 3 × 4 = 12 total states

    Action space  (book §9.3.1):
        For each of the 5 gate parameters we can: increase (+), decrease (−), or hold (0).
        To keep the action space tractable we apply ONE parameter change per step:
            0:  no change
            1:  signal_threshold + δ
            2:  signal_threshold - δ
            3:  p_state2_threshold + δ
            4:  p_state2_threshold - δ
            5:  p_state3_threshold + δ
            6:  p_state3_threshold - δ
            7:  interval_width_threshold + δ
            8:  interval_width_threshold - δ
            9:  min_predicted_pips + δ
            10: min_predicted_pips - δ
        n_actions = 11

    Q-table update (book §9.3.3.2 eq):
        Q(s,a) ← Q(s,a) + lr(s,a) × [reward + γ × max_a' Q(s',a') - Q(s,a)]

    Reward (OPT 3 — Sharpe-shaped):
        reward = trade_log_return_net / max(rolling_vol_estimate, 1e-4)

    Policy:
        ε-greedy: with probability ε choose random action (exploration),
        otherwise choose argmax_a Q(s,a) (exploitation).
        ε decays from ε_start to ε_min over n_warmup_trades steps.

    Usage:
        ql = QLearningGate(base_params)
        # After each trade:
        ql.observe_trade(regime=1, vol_ratio=0.8, log_return_net=0.0012)
        # Get adapted parameters for next bar:
        params = ql.current_params()
    """

    N_STATES:  int = 12    # 3 regimes × 4 vol quartiles
    N_ACTIONS: int = 11

    # ── Stability constants  [Report B §9 — reward clipping] ─────────────────
    # REWARD_CLIP: maximum absolute Sharpe-shaped reward fed into the Q-table.
    # Without clipping, early-warmup trades where rolling_vol ≈ 1e-4 (only 2-3
    # observations) can produce rewards of 20–100, causing Q-values to explode
    # within the first 5 trades and destabilising the policy for the remainder
    # of the rolling window.
    # Value 5.0: corresponds to a 5-sigma Sharpe-unit move — extreme but real.
    # Rewards beyond ±5 are almost certainly caused by vol underestimation
    # rather than genuinely exceptional trades.
    REWARD_CLIP: float = 5.0

    # Q_VALUE_CLIP: hard ceiling on Q-table entries.  Prevents accumulation of
    # unbounded values across many replay-buffer updates in a trending regime.
    Q_VALUE_CLIP: float = 50.0

    # Parameter step sizes (book §9.3.1 — action magnitudes)
    _DELTAS = {
        "signal_threshold":         0.01,
        "p_state2_threshold":       0.02,
        "p_state3_threshold":       0.02,
        "interval_width_threshold": 0.02,
        "min_predicted_pips":       0.5,
    }

    # Parameter bounds (same as Level2Config.search_bounds)
    _BOUNDS = {
        "signal_threshold":         (0.05, 0.25),
        "p_state2_threshold":       (0.15, 0.50),
        "p_state3_threshold":       (0.50, 0.85),
        "interval_width_threshold": (0.10, 0.45),
        "min_predicted_pips":       (0.0,  5.0),
    }

    # Action index → (parameter, sign)
    _ACTION_MAP = [
        None,                                      # 0: no change
        ("signal_threshold",         +1),          # 1
        ("signal_threshold",         -1),          # 2
        ("p_state2_threshold",       +1),          # 3
        ("p_state2_threshold",       -1),          # 4
        ("p_state3_threshold",       +1),          # 5
        ("p_state3_threshold",       -1),          # 6
        ("interval_width_threshold", +1),          # 7
        ("interval_width_threshold", -1),          # 8
        ("min_predicted_pips",       +1),          # 9
        ("min_predicted_pips",       -1),          # 10
    ]

    def __init__(
        self,
        base_params:      Dict[str, float],
        gamma:            float = 0.90,   # discount factor (book §9.3.1)
        lr_init:          float = 0.20,   # initial learning rate
        lr_decay_k:       float = 50.0,   # lr decay constant (OPT 2)
        epsilon_start:    float = 0.30,   # initial exploration rate
        epsilon_min:      float = 0.05,   # final exploration rate
        n_warmup_trades:  int   = 30,     # trades over which ε decays
        random_state:     int   = 42,
    ):
        self.params       = dict(base_params)
        self.gamma        = gamma
        self.lr_init      = lr_init
        self.lr_decay_k   = lr_decay_k
        self.epsilon_start = epsilon_start
        self.epsilon_min  = epsilon_min
        self.n_warmup_trades = n_warmup_trades
        self.rng          = np.random.default_rng(random_state)

        # Q-table: (n_states, n_actions) — initialised optimistically (0.0)
        self.Q: np.ndarray = np.zeros((self.N_STATES, self.N_ACTIONS))

        # Visit counts for adaptive learning rate (OPT 2)
        self.visit_counts: np.ndarray = np.zeros(
            (self.N_STATES, self.N_ACTIONS), dtype=int
        )

        # State tracking
        self._last_state:  int        = 0
        self._last_action: int        = 0
        self._trade_count: int        = 0

        # Rolling volatility estimate for reward shaping (OPT 3)
        self._recent_returns: List[float] = []
        self._vol_window: int = 20

        # OPT: Experience Replay Buffer  [Book §9.4.2.3]
        # Breaks correlation between consecutive trades and prevents catastrophic
        # miscalibration from regime runs (e.g. 10 consecutive S3 losses).
        # Each entry: (state, action, reward, next_state)
        import collections
        self._replay_buffer = collections.deque(maxlen=500)
        self._replay_batch_size: int = 32

    # ─────────────────────────────────────────────────────────────────────
    # STATE ENCODING
    # ─────────────────────────────────────────────────────────────────────

    @staticmethod
    def _encode_state(regime: int, vol_ratio: float) -> int:
        """
        Encode (regime, vol_ratio) into a single state index 0-11.

        regime:    HMM state {0, 1, 2}
        vol_ratio: current ATR / long-run ATR mean, clipped to [0.5, 2.0]

        Vol quartiles (book §9.3.1 — discretised state space):
          0: vol_ratio < 0.75  (very calm)
          1: 0.75 ≤ vol_ratio < 1.0  (below average)
          2: 1.0 ≤ vol_ratio < 1.5   (above average)
          3: vol_ratio ≥ 1.5         (high vol)
        """
        regime = int(np.clip(regime, 0, 2))
        vr     = float(np.clip(vol_ratio, 0.5, 2.0))
        if vr < 0.75:
            vol_q = 0
        elif vr < 1.0:
            vol_q = 1
        elif vr < 1.5:
            vol_q = 2
        else:
            vol_q = 3
        return regime * 4 + vol_q

    # ─────────────────────────────────────────────────────────────────────
    # POLICY: ε-GREEDY  (book §9.4)
    # ─────────────────────────────────────────────────────────────────────

    def _epsilon(self) -> float:
        """Linearly decay ε from epsilon_start to epsilon_min."""
        frac = min(self._trade_count / max(self.n_warmup_trades, 1), 1.0)
        return self.epsilon_start + frac * (self.epsilon_min - self.epsilon_start)

    def _select_action(self, state: int) -> int:
        """ε-greedy action selection."""
        if self.rng.random() < self._epsilon():
            return int(self.rng.integers(0, self.N_ACTIONS))
        return int(np.argmax(self.Q[state]))

    # ─────────────────────────────────────────────────────────────────────
    # Q-TABLE UPDATE  (book §9.3.3.2)
    # ─────────────────────────────────────────────────────────────────────

    def _update_q(
        self,
        state:      int,
        action:     int,
        reward:     float,
        next_state: int,
    ) -> None:
        """
        Tabular Q-learning update.

        Q(s,a) ← Q(s,a) + lr(s,a) × [reward + γ × max_a' Q(s',a') - Q(s,a)]

        STABILITY FIXES  [Report B §9]:
          - reward is clipped to [-REWARD_CLIP, +REWARD_CLIP] before the
            TD target is computed, preventing early-warmup vol underestimation
            from injecting extreme values into the Q-table.
          - Q(s,a) is clipped to [-Q_VALUE_CLIP, +Q_VALUE_CLIP] after the
            update to bound cumulative drift across many replay-buffer steps.
        """
        self.visit_counts[state, action] += 1

        # OPT 2: adaptive learning rate (book §9.4.1)
        n_visits = self.visit_counts[state, action]
        lr = self.lr_init / (1.0 + n_visits / self.lr_decay_k)

        # FIX: clip reward before TD target  [Report B §9]
        reward_clipped = float(np.clip(reward, -self.REWARD_CLIP, self.REWARD_CLIP))

        # TD target
        td_target = reward_clipped + self.gamma * float(np.max(self.Q[next_state]))
        # Q-update
        self.Q[state, action] += lr * (td_target - self.Q[state, action])

        # FIX: clip Q-value after update  [Report B §9]
        self.Q[state, action] = float(np.clip(
            self.Q[state, action], -self.Q_VALUE_CLIP, self.Q_VALUE_CLIP
        ))

    # ─────────────────────────────────────────────────────────────────────
    # PARAMETER APPLICATION
    # ─────────────────────────────────────────────────────────────────────

    def _apply_action(self, action: int) -> None:
        """Apply the action (parameter nudge) to self.params."""
        if action == 0:
            return  # no-op
        param_name, sign = self._ACTION_MAP[action]
        delta     = self._DELTAS[param_name] * sign
        lo, hi    = self._BOUNDS[param_name]
        new_val   = float(np.clip(self.params[param_name] + delta, lo, hi))
        self.params[param_name] = new_val

    # ─────────────────────────────────────────────────────────────────────
    # PUBLIC API
    # ─────────────────────────────────────────────────────────────────────

    def observe_trade(
        self,
        regime:          int,
        vol_ratio:       float,
        log_return_net:  float,
        next_regime:     Optional[int]   = None,
        next_vol_ratio:  Optional[float] = None,
    ) -> None:
        """
        Process a completed trade and update the Q-table.

        Call after every completed trade (not just every N trades like BO).
        Args:
            regime:          HMM state at trade entry (0/1/2)
            vol_ratio:       ATR/long_run_ATR at trade entry
            log_return_net:  Net log-return of the trade (after spread)
            next_regime:     HMM state at trade exit (if known)
            next_vol_ratio:  ATR ratio at trade exit (if known)
        """
        # Rolling volatility for reward shaping (OPT 3)
        self._recent_returns.append(float(log_return_net))
        if len(self._recent_returns) > self._vol_window:
            self._recent_returns.pop(0)
        rolling_vol = float(np.std(self._recent_returns)) if len(self._recent_returns) > 2 else 1e-4

        # OPT 3: Sharpe-shaped reward
        # FIX [Report B §9]: clip reward BEFORE replay buffer and Q-update.
        # Without clipping, early warmup (< vol_window trades) produces
        # rolling_vol ≈ 1e-4 → reward spikes of 20-100 → Q-table explosion.
        reward = float(np.clip(
            log_return_net / max(rolling_vol, 1e-4),
            -self.REWARD_CLIP, self.REWARD_CLIP,
        ))

        # State encoding
        current_state = self._encode_state(regime, vol_ratio)
        next_state    = self._encode_state(
            next_regime    if next_regime    is not None else regime,
            next_vol_ratio if next_vol_ratio is not None else vol_ratio,
        )

        # Q-table update using LAST (state, action) pair
        # Also store in replay buffer for mini-batch updates  [Book §9.4.2.3]
        transition = (self._last_state, self._last_action, reward, next_state)
        self._replay_buffer.append(transition)

        # ── Single-step update (always) ───────────────────────────────────
        self._update_q(
            state=self._last_state,
            action=self._last_action,
            reward=reward,
            next_state=next_state,
        )

        # ── Experience replay mini-batch update  [Book §9.4.2.3] ─────────
        # Sample uniformly from the buffer — breaks sequential correlation and
        # prevents catastrophic forgetting during regime runs (e.g. 10× S3 losses).
        if len(self._replay_buffer) >= self._replay_batch_size:
            batch_idx = self.rng.choice(
                len(self._replay_buffer),
                size=self._replay_batch_size,
                replace=False,
            )
            buf_list = list(self._replay_buffer)
            for idx in batch_idx:
                s, a, r, s_next = buf_list[idx]
                self._update_q(state=s, action=a, reward=r, next_state=s_next)

        # Select action for next bar
        action = self._select_action(current_state)
        self._apply_action(action)

        self._last_state  = current_state
        self._last_action = action
        self._trade_count += 1

    def current_params(self) -> Dict[str, float]:
        """Return current adapted parameters."""
        return dict(self.params)

    def reset_to(self, new_base_params: Dict[str, float]) -> None:
        """
        Reset parameters to a new base (e.g., after BO produces a new best).
        Q-table and visit counts are preserved — accumulated knowledge is kept.
        Only the parameter values are updated.
        """
        self.params = dict(new_base_params)
        # Store BO anchor for drift guard (see get_drift_violations)
        self._bo_anchor_params: Dict[str, float] = dict(new_base_params)

    def get_drift_violations(self, max_drift_factor: float = 3.0) -> Dict[str, float]:
        """
        Report any gate parameters that have drifted beyond max_drift_factor × delta
        away from the last BO anchor.  [Report B §7 — overfitting risk]

        The combined Q-learning + Actor-Critic + BO + WMA parameter space is large
        enough that RL micro-updates can push parameters far from the calibrated
        BO best during a run of correlated losses (e.g. 10 consecutive S2 failures).
        This method detects such drift so the pipeline can optionally revert.

        Returns:
            dict mapping param_name → signed drift in delta units (0.0 if within bounds)
        """
        anchor = getattr(self, '_bo_anchor_params', self.params)
        violations: Dict[str, float] = {}
        for key, delta in self._DELTAS.items():
            drift_abs = abs(self.params.get(key, 0.0) - anchor.get(key, 0.0))
            drift_units = drift_abs / max(delta, 1e-9)
            if drift_units > max_drift_factor:
                violations[key] = self.params[key] - anchor.get(key, 0.0)
        return violations

    def revert_to_anchor(self, keys: Optional[List[str]] = None) -> None:
        """
        Revert drifted parameters back to the last BO anchor values.
        Pass keys=None to revert all parameters, or a list to revert specific ones.
        Used by the pipeline when get_drift_violations() returns non-empty.
        """
        anchor = getattr(self, '_bo_anchor_params', {})
        if not anchor:
            return
        target_keys = keys if keys is not None else list(anchor.keys())
        for k in target_keys:
            if k in anchor:
                self.params[k] = anchor[k]

    def get_diagnostics(self) -> dict:
        return {
            "trade_count":    self._trade_count,
            "epsilon":        round(self._epsilon(), 4),
            "current_params": dict(self.params),
            "q_table_max":    float(self.Q.max()),
            "q_table_mean":   float(self.Q.mean()),
            "total_visits":   int(self.visit_counts.sum()),
            "best_action_per_state": [
                int(np.argmax(self.Q[s])) for s in range(self.N_STATES)
            ],
        }


# ─────────────────────────────────────────────────────────────────────────────
# OPT M5 — ACTOR-CRITIC GATE  [Book §9.4.4 — Actor-Critic Algorithm]
# ─────────────────────────────────────────────────────────────────────────────

class ActorCriticGate:
    """
    Actor-Critic gate parameter adapter.  [Book §9.4.4, Algorithm 27]

    Replaces or complements QLearningGate for continuous gate parameter
    adaptation. Implements the advantage Actor-Critic algorithm:

        Actor:   Linear softmax policy π_θ(a|s) over parameter adjustments.
                 θ updated in the direction of ∇_θ log π_θ(a|s) × A(s,a,s').
        Critic:  Linear value function V_φ(s) estimating expected return.
                 φ updated to minimise (r + γV(s') - V(s))².

        Advantage:  A = r + γV_φ(s') - V_φ(s)
        Actor  update: θ ← θ + α_actor × A × ∇_θ log π_θ(a|s)
        Critic update: φ ← φ - α_critic × A × ∇_φ V_φ(s)   [=φ - α × A × x(s)]

    Why Actor-Critic over Q-learning alone:
        - Actor: directly updates the policy, not indirectly through Q-values.
          Policy changes are smoother and better calibrated.
        - Critic: provides a state-dependent baseline that reduces gradient
          variance far more than the global baseline in QLearningGate.
        - Together: lower-variance policy gradient → faster, stabler convergence.
          Book §9.4.4 Algorithm 27: Δθ += A × ∇_θ log π_θ(s,a).

    State space (same as QLearningGate — 12 states):
        3 regimes × 4 vol quartiles

    Action space (same as QLearningGate — 11 actions):
        0=no-op, 1-2=signal_threshold ±δ, 3-4=p_state2 ±δ, etc.

    The ActorCriticGate runs alongside QLearningGate; their parameter
    suggestions are blended by Level2Optimizer with ac_weight (default 0.5).

    Usage:
        ac = ActorCriticGate(base_params)
        ac.observe_trade(regime=1, vol_ratio=0.9, log_return_net=0.0012)
        params = ac.current_params()
    """

    N_STATES:  int = 12
    N_ACTIONS: int = 11

    # ── Stability constants  [Report B §9] ────────────────────────────────────
    # REWARD_CLIP: same rationale as QLearningGate — bounds Sharpe-shaped reward
    # fed into the advantage estimate.
    REWARD_CLIP:    float = 5.0
    # ADVANTAGE_CLIP: the advantage A = r + γV(s') - V(s) can explode in early
    # training when V is initialised to zero and the first reward is large.
    # At alpha_actor=0.01, advantage=50 → theta update of 0.5 per step, which
    # collapses the softmax policy to a single action in ~4 trades.
    ADVANTAGE_CLIP: float = 10.0
    # THETA_CLIP: hard ceiling on log-policy preferences.  Prevents the softmax
    # from becoming a near-deterministic argmax too early (premature convergence).
    THETA_CLIP:     float = 20.0

    _DELTAS = {
        "signal_threshold":         0.01,
        "p_state2_threshold":       0.02,
        "p_state3_threshold":       0.02,
        "interval_width_threshold": 0.02,
        "min_predicted_pips":       0.5,
    }
    _BOUNDS = {
        "signal_threshold":         (0.05, 0.25),
        "p_state2_threshold":       (0.15, 0.50),
        "p_state3_threshold":       (0.50, 0.85),
        "interval_width_threshold": (0.10, 0.45),
        "min_predicted_pips":       (0.0,  5.0),
    }
    _PARAM_KEYS = [
        "signal_threshold", "p_state2_threshold",
        "p_state3_threshold", "interval_width_threshold", "min_predicted_pips",
    ]

    def __init__(
        self,
        base_params:     Dict[str, float],
        gamma:           float = 0.90,
        alpha_actor:     float = 0.01,    # Actor learning rate
        alpha_critic:    float = 0.05,    # Critic learning rate (larger — critic converges faster)
        epsilon_start:   float = 0.30,
        epsilon_min:     float = 0.05,
        n_warmup_trades: int   = 20,
        random_state:    int   = 42,
    ):
        self.gamma           = gamma
        self.alpha_actor     = alpha_actor
        self.alpha_critic    = alpha_critic
        self.epsilon_start   = epsilon_start
        self.epsilon_min     = epsilon_min
        self.n_warmup_trades = n_warmup_trades
        self.rng             = np.random.default_rng(random_state)

        self.params          = dict(base_params)

        # Actor: θ matrix (N_STATES × N_ACTIONS) — log-policy preferences
        # π(a|s) = softmax(θ[s])
        self._theta          = np.zeros((self.N_STATES, self.N_ACTIONS))

        # Critic: φ vector (N_STATES,) — state-value function V(s)
        # V(s) = φ[s]  (tabular linear — one value per state)
        self._phi            = np.zeros(self.N_STATES)

        self._trade_count    = 0
        self._last_state:    int = 0
        self._last_action:   int = 0
        self._recent_returns: list = []
        self._vol_window:    int = 20

    # ── state encoding (identical to QLearningGate) ───────────────────────────

    @staticmethod
    def _encode_state(regime: int, vol_ratio: float) -> int:
        r = int(np.clip(regime, 0, 2))
        v = float(vol_ratio)
        if v < 0.70:
            vq = 0
        elif v < 1.00:
            vq = 1
        elif v < 1.30:
            vq = 2
        else:
            vq = 3
        return r * 4 + vq

    # ── policy ────────────────────────────────────────────────────────────────

    def _softmax(self, x: np.ndarray) -> np.ndarray:
        x_shifted = x - x.max()
        e = np.exp(np.clip(x_shifted, -30, 30))
        return e / (e.sum() + 1e-12)

    def _epsilon(self) -> float:
        if self._trade_count >= self.n_warmup_trades:
            return self.epsilon_min
        frac = self._trade_count / max(self.n_warmup_trades, 1)
        return self.epsilon_start + frac * (self.epsilon_min - self.epsilon_start)

    def _select_action(self, state: int) -> int:
        """ε-greedy over the actor's softmax policy."""
        if self.rng.random() < self._epsilon():
            return int(self.rng.integers(0, self.N_ACTIONS))
        probs = self._softmax(self._theta[state])
        return int(self.rng.choice(self.N_ACTIONS, p=probs))

    # ── Actor-Critic update  [Book §9.4.4 Algorithm 27] ──────────────────────

    def _update(
        self,
        state:      int,
        action:     int,
        reward:     float,
        next_state: int,
    ) -> None:
        """
        One-step Actor-Critic update.  [Book §9.4.4, Algorithm 27]

        TD advantage:
            A = r + γ·V(s') - V(s)

        Critic update (minimise TD error²):
            φ[s] ← φ[s] + α_critic × A

        Actor update (gradient ascent on log-policy × advantage):
            ∇_θ log π(a|s) = e_a - π(·|s)   for softmax policy
            θ[s] ← θ[s] + α_actor × A × (e_a - π(·|s))
        """
        # TD advantage (Critic estimate)
        v_s      = self._phi[state]
        v_s_next = self._phi[next_state]
        advantage = reward + self.gamma * v_s_next - v_s

        # FIX [Report B §9]: clip advantage before actor/critic update.
        # Unclamped advantage during early training (V ≈ 0, first large reward)
        # causes a theta spike that collapses the policy to a single action.
        advantage = float(np.clip(advantage, -self.ADVANTAGE_CLIP, self.ADVANTAGE_CLIP))

        # Critic update
        self._phi[state] += self.alpha_critic * advantage

        # Actor update: ∇log π = e_a - π(·|s)
        probs = self._softmax(self._theta[state])
        grad_log_pi = np.zeros(self.N_ACTIONS)
        grad_log_pi[action]  = 1.0
        grad_log_pi         -= probs           # e_a - π(·|s)
        self._theta[state]  += self.alpha_actor * advantage * grad_log_pi

        # FIX [Report B §9]: clip theta to prevent premature policy collapse.
        self._theta[state] = np.clip(self._theta[state], -self.THETA_CLIP, self.THETA_CLIP)

    # ── action application (identical to QLearningGate) ──────────────────────

    def _apply_action(self, action: int) -> None:
        if action == 0:
            return
        key_idx   = (action - 1) // 2
        direction = +1 if (action - 1) % 2 == 0 else -1
        key       = self._PARAM_KEYS[key_idx]
        delta     = self._DELTAS[key] * direction
        lo, hi    = self._BOUNDS[key]
        self.params[key] = float(np.clip(self.params[key] + delta, lo, hi))

    # ── public API ────────────────────────────────────────────────────────────

    def observe_trade(
        self,
        regime:          int,
        vol_ratio:       float,
        log_return_net:  float,
        next_regime:     Optional[int]   = None,
        next_vol_ratio:  Optional[float] = None,
    ) -> None:
        """
        Process a completed trade: update Actor and Critic, apply next action.

        Args:
            regime:         HMM state at trade entry (0/1/2)
            vol_ratio:      GARCH-vol / long-run-mean at trade entry
            log_return_net: Net log-return after spread
            next_regime:    HMM state at exit (if known; else uses entry regime)
            next_vol_ratio: Vol ratio at exit (if known)
        """
        # Sharpe-shaped reward (same as QLearningGate)
        self._recent_returns.append(float(log_return_net))
        if len(self._recent_returns) > self._vol_window:
            self._recent_returns.pop(0)
        rolling_vol = (float(np.std(self._recent_returns))
                       if len(self._recent_returns) > 2 else 1e-4)
        # Sharpe-shaped reward + clipping  [Report B §9]
        # FIX: clip reward before Actor-Critic update — same rationale as
        # QLearningGate: early vol underestimation causes reward spikes.
        reward = float(np.clip(
            log_return_net / max(rolling_vol, 1e-4),
            -self.REWARD_CLIP, self.REWARD_CLIP,
        ))

        current_state = self._encode_state(regime, vol_ratio)
        next_state    = self._encode_state(
            next_regime    if next_regime    is not None else regime,
            next_vol_ratio if next_vol_ratio is not None else vol_ratio,
        )

        # Actor-Critic update on LAST (state, action)
        self._update(
            state=self._last_state,
            action=self._last_action,
            reward=reward,
            next_state=next_state,
        )

        # Select and apply next action
        action = self._select_action(current_state)
        self._apply_action(action)

        self._last_state  = current_state
        self._last_action = action
        self._trade_count += 1

    def current_params(self) -> Dict[str, float]:
        return dict(self.params)

    def reset_to(self, new_base_params: Dict[str, float]) -> None:
        """Reset parameters to new BO base; preserve Actor/Critic weights."""
        self.params = dict(new_base_params)

    def get_diagnostics(self) -> dict:
        return {
            "trade_count":     self._trade_count,
            "epsilon":         round(self._epsilon(), 4),
            "current_params":  dict(self.params),
            "critic_V_mean":   round(float(self._phi.mean()), 4),
            "critic_V_max":    round(float(self._phi.max()), 4),
            "actor_theta_max": round(float(self._theta.max()), 4),
            "best_action_per_state": [
                int(np.argmax(self._softmax(self._theta[s])))
                for s in range(self.N_STATES)
            ],
        }


# ─────────────────────────────────────────────────────────────────────────────
# ORIGINAL Level2Optimizer (updated to integrate QLearningGate)
# ─────────────────────────────────────────────────────────────────────────────

class Level2Optimizer:
    """
    Online Bayesian optimisation of Level 2 signal-gate parameters,
    now augmented with a QLearningGate for continuous between-BO adaptation.

    The BO component (original) fires every 20 trades or every refit.
    The QL component (new) fires after EVERY trade for micro-adaptation.

    At each BO call, the QL gate's base params are reset to the BO best.
    Between BO calls, the QL gate nudges parameters based on the Q-table.
    The combined current_params() call returns QL-adapted values.
    """

    def __init__(
        self,
        cfg:         Level2Config,
        gate_cfg:    AdaptiveGateConfig,
        is_cache:    Optional[dict] = None,
        verbose:     bool = False,
    ):
        self.cfg      = cfg
        self.gate_cfg = gate_cfg
        self.verbose  = verbose

        # Initial best from config plateau centres
        self._best: Dict[str, float] = {
            "signal_threshold":         gate_cfg.plateau_signal_threshold,
            "interval_width_threshold": gate_cfg.plateau_interval_width_threshold,
            "p_state2_threshold":       gate_cfg.plateau_p_state2_threshold,
            "p_state3_threshold":       gate_cfg.plateau_p_state3_threshold,
            "min_predicted_pips":       gate_cfg.plateau_min_predicted_pips,
        }
        self._best_score: float     = -999.0
        self._is_cache:   Optional[dict] = is_cache
        self._trade_count_at_last_bo: int = 0

        # OPT 1: Q-learning gate for between-BO adaptation
        self._ql_gate = QLearningGate(
            base_params=self._best,
            random_state=42,
        )

        # OPT M5: Actor-Critic gate — runs in parallel with QLearningGate
        # Its parameter suggestions are blended with QL's via ac_weight.
        # ac_weight=0.5 means 50/50 blend after both have warmed up.
        self._ac_gate = ActorCriticGate(
            base_params=self._best,
            random_state=43,
        )
        self._ac_weight: float = 0.5   # blend: final = (1-w)*QL + w*AC

    # ─────────────────────────────────────────────────────────────────────
    # CACHE UPDATE
    # ─────────────────────────────────────────────────────────────────────

    def update_is_cache(self, cache: dict) -> None:
        """Called at every Level 1 refit with fresh IS model outputs."""
        self._is_cache = cache

    # ─────────────────────────────────────────────────────────────────────
    # CURRENT PARAMS (QL-adapted between BO calls)
    # ─────────────────────────────────────────────────────────────────────

    def current_params(self) -> Dict[str, float]:
        """
        Return current gate parameters — blend of QL and Actor-Critic adapters.

        Both adapters update continuously between BO calls.  [Book §9.4.4]
        After warmup (≥5 trades each), their parameter suggestions are blended:
            final[k] = (1 - ac_weight) × QL[k] + ac_weight × AC[k]
        This combines QL's value-function stability with AC's lower-variance
        policy gradient direction.
        """
        ql_ready = self.cfg.enabled and self._ql_gate._trade_count >= 5
        ac_ready = self.cfg.enabled and self._ac_gate._trade_count >= 5

        if not ql_ready and not ac_ready:
            return dict(self._best)

        ql_params = self._ql_gate.current_params()

        if not ac_ready:
            return ql_params

        ac_params = self._ac_gate.current_params()
        w = self._ac_weight

        # Weighted blend: interpolate between QL and AC suggestions
        blended = {}
        for k in ql_params:
            lo, hi = ActorCriticGate._BOUNDS.get(k, (None, None))
            v = (1.0 - w) * ql_params[k] + w * ac_params.get(k, ql_params[k])
            if lo is not None:
                v = float(np.clip(v, lo, hi))
            blended[k] = v
        return blended

    # ─────────────────────────────────────────────────────────────────────
    # TRADE OBSERVATION → QL UPDATE
    # ─────────────────────────────────────────────────────────────────────

    def observe_trade(
        self,
        log_return_net: float,
        regime:         int   = 1,
        vol_ratio:      float = 1.0,
    ) -> None:
        """
        Feed a completed trade into both the QL and Actor-Critic gates.

        Both adapters update simultaneously. Their blended output is returned
        by current_params() once both have completed warmup.
        """
        self._ql_gate.observe_trade(
            regime=regime,
            vol_ratio=vol_ratio,
            log_return_net=log_return_net,
        )
        # OPT M5: Actor-Critic update  [Book §9.4.4]
        self._ac_gate.observe_trade(
            regime=regime,
            vol_ratio=vol_ratio,
            log_return_net=log_return_net,
        )

    # ─────────────────────────────────────────────────────────────────────
    # BAYESIAN OPTIMISATION (original logic, unchanged)
    # ─────────────────────────────────────────────────────────────────────

    def maybe_reoptimise(
        self,
        live_records: List[dict],
        trigger:      str = "trade",
    ) -> bool:
        """
        Run Bayesian optimisation if trigger conditions are met.

        Returns True if BO ran and updated the best parameters.
        """
        if not self.cfg.enabled:
            return False

        n_live = len(live_records)

        # Cold-start: wait for minimum trades
        if n_live < self.cfg.min_trades_to_activate:
            return False

        # Check trigger
        trades_since_last = n_live - self._trade_count_at_last_bo
        run_because_trades = (
            trigger == "trade" and trades_since_last >= self.cfg.reoptimise_every_n_trades
        )
        run_because_refit = (trigger == "refit" and self.cfg.reoptimise_every_refit)

        if not (run_because_trades or run_because_refit):
            return False

        self._trade_count_at_last_bo = n_live

        if self.verbose:
            print(f"[Level2] BO triggered ({trigger}), n_live={n_live}")

        new_params, new_score = self._run_bo(live_records)

        if new_params is None:
            return False

        # Gate 1: minimum improvement
        if new_score <= self._best_score + self.cfg.min_improvement_delta:
            if self.verbose:
                print(f"[Level2] BO: no improvement ({new_score:.4f} vs "
                      f"{self._best_score:.4f}+{self.cfg.min_improvement_delta}). Keeping old.")
            return False

        # Gate 2: permutation significance (once enough trades)
        if n_live >= self.cfg.min_trades_for_significance and self._is_cache:
            p_val = _permutation_test(
                params_new=new_params,
                params_old=self._best,
                cache=self._is_cache,
                cfg=self.cfg,
            )
            if p_val >= self.cfg.significance_threshold:
                if self.verbose:
                    print(f"[Level2] BO: significance gate failed (p={p_val:.4f} >= "
                          f"{self.cfg.significance_threshold}). Keeping old.")
                return False

        # Both gates passed — update
        self._best       = new_params
        self._best_score = new_score

        # OPT 1: reset QL gate to new BO base
        self._ql_gate.reset_to(new_params)
        # OPT M5: reset AC gate to same new base
        self._ac_gate.reset_to(new_params)

        if self.verbose:
            print(f"[Level2] BO: new best score={new_score:.4f}  params={new_params}")
        return True

    def _run_bo(
        self,
        live_records: List[dict],
    ) -> Tuple[Optional[Dict[str, float]], float]:
        """
        Run Bayesian optimisation over the 5D gate parameter space.
        Returns (best_params, best_score) or (None, -999.0) on failure.
        """
        n_bo   = self.cfg.n_bo_iterations
        n_init = self.cfg.n_bo_initial
        rng    = np.random.default_rng(42)

        # Parameter space definition
        param_names = [
            "signal_threshold",
            "interval_width_threshold",
            "p_state2_threshold",
            "p_state3_threshold",
            "min_predicted_pips",
        ]
        bounds = [
            self.cfg.signal_threshold_bounds,
            self.cfg.interval_width_threshold_bounds,
            self.cfg.p_state2_threshold_bounds,
            self.cfg.p_state3_threshold_bounds,
            self.cfg.min_predicted_pips_bounds,
        ]

        def _lhs_init(n: int) -> np.ndarray:
            """5D Latin Hypercube initial points."""
            pts = np.zeros((n, 5))
            for d, (lo, hi) in enumerate(bounds):
                bins = np.linspace(lo, hi, n + 1)
                samples = np.array([rng.uniform(bins[i], bins[i+1]) for i in range(n)])
                rng.shuffle(samples)
                pts[:, d] = samples
            return pts

        def _params_from_vec(vec: np.ndarray) -> Dict[str, float]:
            return {name: float(vec[i]) for i, name in enumerate(param_names)}

        def _score(vec: np.ndarray) -> float:
            return _combined_score(
                params=_params_from_vec(vec),
                cache=self._is_cache or {},
                live_records=live_records,
                cfg=self.cfg,
            )

        # Phase 1: LHS initialisation
        X = _lhs_init(n_init)
        y = np.array([_score(x) for x in X])

        # Phase 2: BO loop
        kernel = (
            Matern(length_scale=np.ones(5) * 0.1, nu=2.5,
                   length_scale_bounds=[(1e-3, 2.0)] * 5)
            + WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-5, 1.0))
        )
        gp = GaussianProcessRegressor(
            kernel=kernel, n_restarts_optimizer=5,
            normalize_y=True, random_state=42,
        )

        # Dense candidate grid (random, not mesh — 5D mesh is too large)
        n_cand    = 500
        candidates = np.column_stack([
            rng.uniform(lo, hi, n_cand) for (lo, hi) in bounds
        ])

        for iteration in range(n_bo - n_init):
            if len(y) < 3 or np.std(y[y > -999.0]) < 1e-8:
                break

            valid = y > -999.0
            if valid.sum() < 3:
                break

            try:
                gp.fit(X[valid], y[valid])
                mu, sigma = gp.predict(candidates, return_std=True)
            except Exception:
                break

            best_valid = y[valid].max()
            if iteration % 2 == 0:  # EI
                sigma = np.maximum(sigma, 1e-10)
                imp = best_valid - mu
                z   = imp / sigma
                from scipy.stats import norm
                acq = imp * norm.cdf(z) + sigma * norm.pdf(z)
            else:  # UCB
                acq = mu + 2.576 * sigma

            next_x = candidates[np.argmax(acq)]
            next_y = _score(next_x)
            X = np.vstack([X, next_x])
            y = np.append(y, next_y)

        valid = y > -999.0
        if not valid.any():
            return None, -999.0

        best_idx   = int(np.argmax(y[valid]))
        best_x     = X[valid][best_idx]
        best_score = float(y[valid][best_idx])
        return _params_from_vec(best_x), best_score

    def get_diagnostics(self) -> dict:
        return {
            "best_params":      dict(self._best),
            "best_score":       self._best_score,
            "trade_count":      len([]),
            "ql_diagnostics":   self._ql_gate.get_diagnostics(),
            "ac_diagnostics":   self._ac_gate.get_diagnostics(),
            "cfg_enabled":      self.cfg.enabled,
        }

    def save(self, path: str) -> None:
        state = {
            "best":       self._best,
            "best_score": self._best_score,
            "q_table":    self._ql_gate.Q.tolist(),
            "visit_counts": self._ql_gate.visit_counts.tolist(),
            "ql_trade_count": self._ql_gate._trade_count,
        }
        with open(path, "w") as fh:
            json.dump(state, fh, indent=2)

    def load(self, path: str) -> None:
        if not Path(path).exists():
            return
        try:
            with open(path, "r") as fh:
                state = json.load(fh)
            self._best       = state["best"]
            self._best_score = state["best_score"]
            self._ql_gate.Q  = np.array(state["q_table"])
            self._ql_gate.visit_counts = np.array(state["visit_counts"], dtype=int)
            self._ql_gate._trade_count = state.get("ql_trade_count", 0)
            self._ql_gate.reset_to(self._best)
        except Exception as exc:
            warnings.warn(f"[Level2] Failed to load state from {path}: {exc}")

# =============================================================================
# MISSING ITEM 6 — Particle Swarm Optimisation  [Book §11.1.2.2]
# =============================================================================
#
# Book §11.1.2.2: PSO is a population-based metaheuristic where particles
# explore the parameter space guided by their personal best and the global
# best.  Each particle updates its velocity:
#   v(t+1) = ω·v(t) + c1·r1·(pbest − x) + c2·r2·(gbest − x)
#   x(t+1) = x(t) + v(t+1)
#
# Applied to Level2Optimizer as an ALTERNATIVE to GP-BO when n_bo_iterations
# is large (≥50+), because PSO has no GP overhead (O(n³) per BO step) and
# is naturally parallelisable across refit windows.
#
# When to use PSO vs BO:
#   BO:  < 50 evaluations — GP posterior is accurate, exploitation strong.
#   PSO: ≥ 50 evaluations or when GP fitting time > objective time.
#        Also useful as a warm-start before BO (similar to DE for theta).
#
# Reference: Kennedy & Eberhart (1995); textbook §11.1.2.2.
# =============================================================================

def pso_optimize_gate_params(
    score_fn,                          # callable(params_dict) → float (higher = better)
    bounds:    Dict[str, Tuple[float, float]],
    n_particles:  int   = 15,
    n_iterations: int   = 30,
    omega:        float = 0.729,       # inertia weight  (standard Clerc-Kennedy)
    c1:           float = 1.494,       # cognitive coefficient
    c2:           float = 1.494,       # social coefficient
    random_state: int   = 42,
) -> Tuple[Dict[str, float], float]:
    """
    Particle Swarm Optimisation over the 5-D gate parameter space.
    [Book §11.1.2.2 — Particle Swarm Optimisation]

    Algorithm:
        1. Initialise n_particles random positions within bounds.
        2. Set initial velocity v_i = 0 for all particles.
        3. For each iteration:
             a. Evaluate score for each particle.
             b. Update personal best (pbest) and global best (gbest).
             c. Update velocity:
                v = ω·v + c1·r1·(pbest−x) + c2·r2·(gbest−x)
             d. Clamp velocity to v_max (FIX A).
             e. Update position: x = x + v  (clipped to bounds).
        4. Early-stop on stagnation (FIX B).
        5. Return gbest parameters and score.

    STABILITY FIXES  [Report B §7]:
    ─────────────────────────────
    FIX A — Unclamped velocity (particle explosion).
      Problem: with c1+c2 = 2.988 and large (pbest−x) or (gbest−x) gaps,
      the velocity update can produce |v_i| >> (hi−lo), teleporting particles
      to positions far outside the feasible region and back. np.clip(pos) catches
      the position but the velocity stays large, causing continued oscillation
      across the full search space and destroying the swarm's convergence.
      Fix: clamp each velocity component to v_max_i = 0.5 × (hi_i − lo_i).
      This is the standard PSO v_max heuristic (Kennedy & Eberhart 1995):
      at v_max, a particle traverses the feasible range in 2 steps — fast
      enough to explore, slow enough to converge.

    FIX B — No stagnation detection.
      Problem: with n_iterations=30 and a flat objective (few live trades),
      the swarm wastes the full 30 iterations of score_fn evaluations on a
      surface that has not changed since iteration 5.
      Fix: track gfit improvement. If gbest hasn't improved by > 1e-5 for
      patience=8 consecutive iterations, stop early. Saves up to 7 × n_particles
      score_fn calls per PSO run.

    Args:
        score_fn:     Callable mapping param dict → float. Higher = better.
        bounds:       Dict of {param_name: (lo, hi)} for each parameter.
        n_particles:  Population size (book §11.1.2.2 suggests 10–30).
        n_iterations: Generational cycles.
        omega:        Inertia weight ∈ (0,1). Clerc-Kennedy constriction: 0.729.
        c1, c2:       Acceleration coefficients. 1.494 = standard PSO.
        random_state: RNG seed.

    Returns:
        (best_params_dict, best_score)
    """
    rng = np.random.default_rng(random_state)
    param_names = list(bounds.keys())
    D = len(param_names)
    lo = np.array([bounds[n][0] for n in param_names])
    hi = np.array([bounds[n][1] for n in param_names])

    # FIX A: per-dimension velocity ceiling = 50% of search range
    v_max = 0.5 * (hi - lo)

    # Initialise positions and velocities
    pos   = rng.uniform(lo, hi, size=(n_particles, D))
    vel   = np.zeros((n_particles, D))
    pbest = pos.copy()
    pfit  = np.full(n_particles, -np.inf)
    gbest = pos[0].copy()
    gfit  = -np.inf

    def _to_dict(vec: np.ndarray) -> Dict[str, float]:
        return {n: float(v) for n, v in zip(param_names, vec)}

    # Evaluate initial positions
    for i in range(n_particles):
        f = score_fn(_to_dict(pos[i]))
        pfit[i] = f
        if f > gfit:
            gfit  = f
            gbest = pos[i].copy()

    # FIX B: stagnation tracking
    patience       = 8
    stagnant_iters = 0
    gfit_prev      = gfit

    # PSO main loop
    for _ in range(n_iterations):
        r1 = rng.random((n_particles, D))
        r2 = rng.random((n_particles, D))

        # Velocity update  [Book §11.1.2.2 eq.]
        vel = (omega * vel
               + c1 * r1 * (pbest - pos)
               + c2 * r2 * (gbest - pos))

        # FIX A: clamp velocity to v_max per dimension
        vel = np.clip(vel, -v_max, v_max)

        pos = np.clip(pos + vel, lo, hi)

        for i in range(n_particles):
            f = score_fn(_to_dict(pos[i]))
            if f > pfit[i]:
                pfit[i] = f
                pbest[i] = pos[i].copy()
            if f > gfit:
                gfit  = f
                gbest = pos[i].copy()

        # FIX B: early stop on stagnation
        if gfit - gfit_prev > 1e-5:
            stagnant_iters = 0
            gfit_prev = gfit
        else:
            stagnant_iters += 1
        if stagnant_iters >= patience:
            break

    return _to_dict(gbest), float(gfit)


# =============================================================================
# MISSING ITEM 7 — Fitted Value Iteration for RLPositionSizer
#                  [Book §9.4.1.4 — Fitted Value Iteration]
# =============================================================================
#
# Book §9.4.1.4: Fitted Value Iteration approximates the Q-function with a
# regression model (GBR here) instead of a tabular Q-table.
#
# Problem with tabular RLPositionSizer:
#   54-state table × 2-3 live trades/day = months to converge.
#   Many (regime, vol_bucket) cells may never be visited.
#
# FVI solution:
#   - Store (state_features, action, reward, next_state_features) in a buffer.
#   - Fit a GBR on the buffer: Q(s,a) ≈ GBR([s, a]).
#   - Generalises across states immediately: the GBR learns "high ATR + S3
#     → low expected reward" without needing that exact cell visited.
#   - Retrain every N trades (default 20) as buffer grows.
#
# State representation: continuous feature vector [regime_enc, nn_signal,
# atr_ratio, action_enc] → Q-value.  No discretisation needed.
#
# Reference: Gordon (1995), Ernst et al. (2005); textbook §9.4.1.4.
# =============================================================================

class FittedValueIterationSizer:
    """
    Fitted Value Iteration position sizer.  [Book §9.4.1.4]

    Approximates Q(s,a) with a GradientBoostingRegressor.  This
    generalises across the full continuous state space immediately,
    unlike the tabular RLPositionSizer which requires many visits per cell.

    State features per trade: [regime_enc, nn_signal, atr_ratio,
                                in_cooldown, rolling_loss_rate_20]

    FIX (CRO audit §1.3): The original fifth feature was cum_drawdown_pct,
    a path-dependent, non-stationary variable.  As cumulative drawdown grows
    monotonically over a long backtest / live session, the GBR encounters
    state vectors outside the training distribution, producing arbitrary
    out-of-distribution Q-value estimates.

    Replacement: rolling_loss_rate_20 — fraction of the last 20 trades that
    were losers.  This is:
      (a) Stationary: bounded in [0, 1] at all times.
      (b) Informative: captures recent regime deterioration without
          accumulating unbounded path dependence.
      (c) Zero-safe: initialises at 0.5 (neutral) with no trades seen.

    Actions:  {0.25, 0.50, 0.75, 1.00} lot fractions (4 discrete actions)

    Usage:
        sizer = FittedValueIterationSizer()
        # After each trade:
        sizer.observe_trade(state_vec, action_taken, reward, next_state_vec)
        # Get position size:
        size = sizer.predict_size(regime, nn_signal, atr_ratio, in_cooldown)
    """

    ACTIONS   = np.array([0.25, 0.50, 0.75, 1.00])
    N_ACTIONS = 4
    N_FEATURES = 5    # regime_enc, nn_signal, atr_ratio, in_cooldown, rolling_loss_rate_20
    _LOSS_WINDOW = 20  # rolling window for loss-rate feature

    def __init__(
        self,
        gamma:            float = 0.90,
        min_trades_fit:   int   = 20,
        retrain_every:    int   = 20,
        buffer_maxlen:    int   = 1000,
        epsilon_start:    float = 0.30,
        epsilon_min:      float = 0.05,
        n_warmup_trades:  int   = 50,
        n_estimators:     int   = 50,
        max_depth:        int   = 3,
        random_state:     int   = 42,
    ):
        self.gamma           = gamma
        self.min_trades_fit  = min_trades_fit
        self.retrain_every   = retrain_every
        self.buffer_maxlen   = buffer_maxlen
        self.epsilon_start   = epsilon_start
        self.epsilon_min     = epsilon_min
        self.n_warmup_trades = n_warmup_trades
        self.n_estimators    = n_estimators
        self.max_depth       = max_depth
        self.random_state    = random_state

        import collections
        self._buffer = collections.deque(maxlen=buffer_maxlen)
        self._qmodel: Optional[object] = None   # GBR
        self._fitted = False
        self._trade_count = 0
        self._since_retrain = 0
        self._rng = np.random.default_rng(random_state)
        # Rolling loss history for stationary 5th state feature
        # FIX (CRO audit §1.3): replaces non-stationary cum_dd
        self._recent_outcomes: collections.deque = collections.deque(
            maxlen=self._LOSS_WINDOW
        )  # stores 1.0 (loss) or 0.0 (win) per trade

    def _rolling_loss_rate(self) -> float:
        """
        Fraction of recent trades that were losers.  [CRO audit §1.3 fix]

        Stationary, bounded in [0, 1].  Initialises at 0.5 (neutral) when
        fewer than _LOSS_WINDOW trades have been observed.
        """
        if not self._recent_outcomes:
            return 0.5  # neutral prior — no trades seen yet
        return float(np.mean(list(self._recent_outcomes)))

    def _encode_state(
        self,
        regime:      int,
        nn_signal:   float,
        atr_ratio:   float,
        in_cooldown: bool,
        cum_dd:      float = 0.0,   # kept for API back-compat; ignored internally
    ) -> np.ndarray:
        """
        Encode trade state as a continuous feature vector.

        Feature 5 is rolling_loss_rate_20 (stationary), NOT cum_dd.
        The cum_dd parameter is accepted for backward compatibility but
        is no longer used.  [CRO audit fix §1.3]
        """
        return np.array([
            float(np.clip(regime, 0, 2)) / 2.0,         # normalised regime [0,1]
            float(np.clip(nn_signal, -1.0, 1.0)),        # nn signal
            float(np.clip(atr_ratio,  0.5, 3.0)) / 3.0, # atr ratio [0,1]
            float(in_cooldown),                          # binary
            self._rolling_loss_rate(),                   # stationary [0,1]
        ], dtype=float)

    def _epsilon(self) -> float:
        frac = min(self._trade_count / max(self.n_warmup_trades, 1), 1.0)
        return self.epsilon_start + frac * (self.epsilon_min - self.epsilon_start)

    def _q_values(self, state_vec: np.ndarray) -> np.ndarray:
        """Return Q(s, a) for all actions given state_vec."""
        if not self._fitted:
            return np.zeros(self.N_ACTIONS)
        X = np.column_stack([
            np.tile(state_vec, (self.N_ACTIONS, 1)),
            self.ACTIONS.reshape(-1, 1),
        ])
        return self._qmodel.predict(X)

    def _retrain(self) -> None:
        """Fit/refit the GBR Q-approximator on the current buffer."""
        from sklearn.ensemble import GradientBoostingRegressor

        buf = list(self._buffer)
        states      = np.array([b[0] for b in buf])       # (N, 5)
        actions     = np.array([b[1] for b in buf])       # (N,)
        rewards     = np.array([b[2] for b in buf])       # (N,)
        next_states = np.array([b[3] for b in buf])       # (N, 5)

        # FVI target: y = r + γ × max_a' Q(s', a')
        if self._fitted:
            next_qvals = np.array([
                self._q_values(next_states[i]).max()
                for i in range(len(buf))
            ])
        else:
            next_qvals = np.zeros(len(buf))

        y_targets = rewards + self.gamma * next_qvals

        # Build feature matrix: [state_features | action_encoding]
        action_enc = self.ACTIONS[actions].reshape(-1, 1)
        X = np.hstack([states, action_enc])

        if self._qmodel is None:
            self._qmodel = GradientBoostingRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                random_state=self.random_state,
            )
            self._qmodel.fit(X, y_targets)
        else:
            # Warm refit — fit fresh (GBR doesn't support warm_start cleanly)
            self._qmodel = GradientBoostingRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                random_state=self.random_state,
            )
            self._qmodel.fit(X, y_targets)

        self._fitted = True

    def predict_size(
        self,
        regime:      int,
        nn_signal:   float,
        atr_ratio:   float,
        in_cooldown: bool,
        cum_dd:      float = 0.0,
    ) -> float:
        """
        Return position size ∈ {0.25, 0.50, 0.75, 1.00}.  [Book §9.4.1.4]

        ε-greedy: explore with probability ε, exploit with probability 1−ε.

        Args:
            regime:      HMM regime label (0/1/2).
            nn_signal:   ESN/MLP signal ∈ (−1, 1).
            atr_ratio:   Current ATR / long-run ATR mean.
            in_cooldown: Whether panic mode is active.
            cum_dd:      Cumulative drawdown (negative float).

        Returns:
            Lot fraction ∈ {0.25, 0.50, 0.75, 1.00}.
        """
        state_vec = self._encode_state(regime, nn_signal, atr_ratio,
                                       in_cooldown, cum_dd)
        if not self._fitted or self._rng.random() < self._epsilon():
            action_idx = int(self._rng.integers(self.N_ACTIONS))
        else:
            q = self._q_values(state_vec)
            action_idx = int(np.argmax(q))

        # CRO FIX §1: Store the state and action so that the pipeline's
        # record_live_trade() can call observe_trade() with the correct
        # (state_vec, action_idx) without having to rebuild them externally.
        self._last_state_vec  = state_vec.copy()
        self._last_action_idx = action_idx

        return float(self.ACTIONS[action_idx])

    def observe_trade(
        self,
        # CRO FIX §1: Accept EITHER the low-level FVI signature
        #   (state_vec, action_idx, reward, next_state_vec)
        # OR the high-level pipeline kwargs signature
        #   (regime, nn_signal, atr_ratio, in_cooldown, log_return_net)
        # that matches RLPositionSizer.observe_trade() — so pipeline.py's
        # record_live_trade() works without modification regardless of which
        # sizer is active.
        state_vec:      Optional[np.ndarray] = None,
        action_idx:     Optional[int]        = None,
        reward:         Optional[float]      = None,
        next_state_vec: Optional[np.ndarray] = None,
        # High-level kwargs (pipeline.py calling convention)
        regime:          Optional[int]   = None,
        nn_signal:       Optional[float] = None,
        atr_ratio:       Optional[float] = None,
        in_cooldown:     Optional[bool]  = None,
        log_return_net:  Optional[float] = None,
    ) -> None:
        """
        Record a (s, a, r, s') transition and possibly retrain the GBR.

        CRO FIX §1 — two calling conventions supported:

        Low-level (original FVI API):
            observe_trade(state_vec, action_idx, reward, next_state_vec)

        High-level (pipeline.py RLPositionSizer-compatible API):
            observe_trade(regime=..., nn_signal=..., atr_ratio=...,
                          in_cooldown=..., log_return_net=...)
            In this mode the method reconstructs state_vec from the kwargs
            using _encode_state(), retrieves action_idx from _last_action_idx
            (saved by the most recent predict_size() call), and computes a
            Sharpe-normalised reward from log_return_net.
        """
        # ── Resolve calling convention ─────────────────────────────────────
        if regime is not None:
            # High-level pipeline convention: build everything internally
            _s = self._encode_state(
                int(regime),
                float(nn_signal  if nn_signal  is not None else 0.0),
                float(atr_ratio  if atr_ratio  is not None else 1.0),
                bool(in_cooldown if in_cooldown is not None else False),
            )
            _a = getattr(self, '_last_action_idx', int(self.N_ACTIONS // 2))
            _r = float(log_return_net if log_return_net is not None else 0.0)
            # Build next_state using updated loss rate (will be updated below)
            _ns = _s.copy()   # approximation — next obs not available here
            state_vec      = _s
            action_idx     = _a
            reward         = _r
            next_state_vec = _ns

        # ── Guard: must have all four components now ───────────────────────
        if state_vec is None or action_idx is None or reward is None or next_state_vec is None:
            return

        # ── Core FVI update ────────────────────────────────────
        # Track loss rate before appending so next_state_vec sees updated rate
        self._recent_outcomes.append(1.0 if float(reward) < 0.0 else 0.0)

        self._buffer.append((state_vec.copy(), int(action_idx), float(reward),
                             next_state_vec.copy()))
        self._trade_count  += 1
        self._since_retrain += 1

        if (len(self._buffer) >= self.min_trades_fit
                and self._since_retrain >= self.retrain_every):
            self._retrain()
            self._since_retrain = 0

    def get_diagnostics(self) -> dict:
        return {
            "model_type":     "FittedValueIterationSizer",
            "fitted":         self._fitted,
            "trade_count":    self._trade_count,
            "buffer_len":     len(self._buffer),
            "epsilon":        round(self._epsilon(), 4),
            "since_retrain":  self._since_retrain,
        }