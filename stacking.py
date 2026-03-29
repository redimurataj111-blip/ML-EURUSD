"""
stacking.py — Priority 3 & 4 from the optimisation guide.

═══════════════════════════════════════════════════════════════════════════════
PRIORITY 3 — Stacking Meta-Learner  (Book §3.3.1)
═══════════════════════════════════════════════════════════════════════════════

Guide spec:
  "Instead of trade_logic.py using hard-coded threshold logic, train a
   lightweight meta-model on [signal, p_state1, p_state2, upper_bound,
   lower_bound] → forward_return. This sits on top of your existing
   architecture with no rewrites."

Implementation:
  StackingMetaLearner takes the five raw model outputs from each bar and
  predicts the forward log-return directly. The predicted return replaces
  nn_signal in trade_logic.compute_signal() — the same downstream threshold
  logic fires, but now driven by a calibrated meta-prediction rather than
  the raw MLP output.

  Meta-learner: Ridge regression (book §3.3.1 — "even linear regression").
  Input features per bar: [nn_signal, p_state1, p_state2, upper_bound,
                            lower_bound, p_state3, interval_width, regime_enc]
  Target: forward log-return (same as the NN training target)

  Training: fitted on the IS window at each rolling refit, same as the NN.
  Inference: called per bar in place of raw nn_signal for signal generation.

LAGGED STACKING PROTOCOL  (Book §3.3.1 — correct stacking definition)
═══════════════════════════════════════════════════════════════════════════════

  The book's stacking requires that the meta-learner trains on OOS predictions,
  NOT IS predictions of the same data.  The correct protocol is:

    Window k:   fit base models on IS_k, generate OOS_k predictions,
                store them for the next window.
    Window k+1: fit new meta-learner on (OOS_k predictions, realised_k returns),
                deploy meta-learner trained on window k for inference in k+1.

  This is implemented via two cooperating methods:
    store_oos_predictions()  — called after predict() on the current OOS chunk
    fit_on_prev_oos()        — called at the next refit with the stored OOS data

  The pipeline holds two StackingMetaLearner instances:
    stacking_meta_        — deployed for inference (trained on previous chunk)
    _stacking_next        — being trained on current chunk for next deployment

═══════════════════════════════════════════════════════════════════════════════
PRIORITY 4 — WMA for HMM Regime Weighting  (Book §3.2.1.2)
═══════════════════════════════════════════════════════════════════════════════

Guide spec:
  "Chapter 3.2.1 introduces the Weighted Majority Algorithm, which up-weights
   experts that perform better on recent bars and down-weights those that
   don't. This plugs directly into your Level2Config reoptimisation logic and
   would make the gate more responsive to the EUR/USD S2 instability
   (P(S2→S1)=0.662)."

Implementation:
  WMARegimeWeighter maintains one weight per HMM regime state. After each
  completed trade it updates the weight of the regime that was active at
  entry: winning trades increase the regime's weight; losing trades decrease
  it via the WMA rule w_j ← w_j × β^loss_j.

  These weights are then used inside compute_signals_batch() to re-scale
  the HMM state probabilities before the regime gate fires:
    p_state2_effective = p_state2 × w_S2 / (w_S1×p1 + w_S2×p2 + w_S3×p3)

  Effect on EUR/USD S2 instability: when S2 repeatedly produces losing trades
  (P(S2→S1)=0.662 means S2 entries often fail), w_S2 decays automatically
  and the regime gate requires a higher raw P(S2) before granting entry.
  This is exactly what the guide describes: "make the gate more responsive
  to EUR/USD S2 instability."
"""

import warnings
from typing import Optional, Tuple

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import RobustScaler


# ─────────────────────────────────────────────────────────────────────────────
# PRIORITY 3: STACKING META-LEARNER  (Book §3.3.1)
# ─────────────────────────────────────────────────────────────────────────────

class StackingMetaLearner:
    """
    Ridge regression meta-learner on top of HMM + NN + GBR outputs.
    [Book §3.3.1 — Stacking]

    Input features (8 per bar):
        nn_signal       — raw MLP/ESN/Ensemble directional signal
        p_state1        — P(S1=calm)
        p_state2        — P(S2=transition)
        p_state3        — P(S3=danger)
        upper_bound     — GBR 90th-pct forward return
        lower_bound     — GBR 10th-pct forward return
        interval_width  — upper - lower (uncertainty width)
        regime_enc      — HMM Viterbi state {0,1,2} normalised to [0,1]

    Target: forward log-return (same scale as NN training target)

    Output: calibrated_signal — same range as nn_signal, passed directly
            to compute_signal() / compute_signals_batch() in trade_logic.py.

    The meta-learner learns the linear combination of model outputs that
    best predicts the forward return. This is stricter than the raw NN
    signal because it incorporates regime certainty (p_state2, p_state3)
    and bound width (uncertainty) directly into the prediction.
    """

    def __init__(
        self,
        ridge_alphas: Tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0),
        random_state: int = 42,
    ):
        self.ridge_alphas = ridge_alphas
        self.random_state = random_state
        self.scaler_      = RobustScaler()
        self.model_       = RidgeCV(alphas=ridge_alphas, cv=5)
        self.y_mean_:  float = 0.0
        self.y_std_:   float = 1.0
        self._fitted:  bool  = False

    def _build_features(
        self,
        nn_signals:   np.ndarray,
        p_state1:     np.ndarray,
        p_state2:     np.ndarray,
        p_state3:     np.ndarray,
        upper_bounds: np.ndarray,
        lower_bounds: np.ndarray,
        regimes:      np.ndarray,
    ) -> np.ndarray:
        """Stack model outputs into the meta-feature matrix.

        FIX: The HMM and NN pipelines may produce arrays of slightly different
        lengths due to internal rolling-window dropna() calls (e.g. the 20-bar
        momentum used in regime ordering).  The mismatch is always at the
        leading edge, so we align all arrays to the shortest length by trimming
        from the front before stacking.
        """
        arrays = [nn_signals, p_state1, p_state2, p_state3,
                  upper_bounds, lower_bounds, regimes]
        min_len = min(len(a) for a in arrays)
        (nn_signals, p_state1, p_state2, p_state3,
         upper_bounds, lower_bounds, regimes) = [a[-min_len:] for a in arrays]

        interval_width = upper_bounds - lower_bounds
        regime_enc     = np.asarray(regimes, dtype=float) / 2.0   # normalise to [0, 1]
        return np.column_stack([
            nn_signals,
            p_state1,
            p_state2,
            p_state3,
            upper_bounds,
            lower_bounds,
            interval_width,
            regime_enc,
        ])

    def fit(
        self,
        nn_signals:    np.ndarray,
        p_state1:      np.ndarray,
        p_state2:      np.ndarray,
        p_state3:      np.ndarray,
        upper_bounds:  np.ndarray,
        lower_bounds:  np.ndarray,
        regimes:       np.ndarray,
        forward_returns: np.ndarray,
    ) -> "StackingMetaLearner":
        """
        Fit the meta-learner on IS model outputs + forward returns.

        Args:
            nn_signals / p_state* / upper_bounds / lower_bounds / regimes:
                IS model output arrays, all shape (T,)
            forward_returns:
                Actual forward log-returns, shape (T,) — the meta-learner's target.

        Returns:
            self (chainable)
        """
        T = len(nn_signals)
        if T < 20:
            warnings.warn("[Stacking] Too few samples to fit meta-learner. "
                          "Returning unfitted (will fall back to raw nn_signal).")
            return self

        X = self._build_features(
            nn_signals, p_state1, p_state2, p_state3,
            upper_bounds, lower_bounds, regimes,
        )

        # Adaptive z-score target scaling (same convention as TradingNN)
        self.y_mean_ = float(forward_returns.mean())
        self.y_std_  = float(forward_returns.std()) + 1e-8
        y_scaled     = np.clip((forward_returns - self.y_mean_) / self.y_std_, -1.0, 1.0)

        X_scaled = self.scaler_.fit_transform(X)
        self.model_.fit(X_scaled, y_scaled)
        self._fitted = True
        return self

    def predict(
        self,
        nn_signals:   np.ndarray,
        p_state1:     np.ndarray,
        p_state2:     np.ndarray,
        p_state3:     np.ndarray,
        upper_bounds: np.ndarray,
        lower_bounds: np.ndarray,
        regimes:      np.ndarray,
    ) -> np.ndarray:
        """
        Return calibrated signal array, same shape and scale as nn_signals.

        When not fitted (warmup or too few samples), returns raw nn_signals
        unchanged so the downstream logic is unaffected.
        """
        if not self._fitted:
            return np.asarray(nn_signals, dtype=float)

        X = self._build_features(
            nn_signals, p_state1, p_state2, p_state3,
            upper_bounds, lower_bounds, regimes,
        )
        X_scaled         = self.scaler_.transform(X)
        calibrated        = self.model_.predict(X_scaled)
        # Tanh squash to keep in [-1, +1] matching raw nn_signal range
        return np.tanh(calibrated)

    def get_diagnostics(self) -> dict:
        if not self._fitted:
            return {"fitted": False}
        coef = self.model_.coef_
        labels = ["nn_signal", "p_state1", "p_state2", "p_state3",
                  "upper_bound", "lower_bound", "interval_width", "regime_enc"]
        return {
            "fitted":         True,
            "ridge_alpha":    float(self.model_.alpha_),
            "feature_weights": {l: round(float(c), 4) for l, c in zip(labels, coef)},
        }

    # ─────────────────────────────────────────────────────────────────────
    # LAGGED STACKING PROTOCOL  [Book §3.3.1]
    # ─────────────────────────────────────────────────────────────────────

    def store_oos_predictions(
        self,
        nn_signals:   np.ndarray,
        p_state1:     np.ndarray,
        p_state2:     np.ndarray,
        p_state3:     np.ndarray,
        upper_bounds: np.ndarray,
        lower_bounds: np.ndarray,
        regimes:      np.ndarray,
    ) -> None:
        """
        Store the OOS model outputs from the CURRENT chunk.

        These will become the training features for the meta-learner fitted
        at the NEXT refit window (fit_on_prev_oos), ensuring that the
        meta-learner always trains on genuine OOS predictions.

        Call this immediately after generating OOS signals for the current chunk,
        before advancing to the next refit.
        """
        self._stored_oos = self._build_features(
            nn_signals, p_state1, p_state2, p_state3,
            upper_bounds, lower_bounds, regimes,
        )

    def fit_on_prev_oos(
        self,
        y_oos_realised: np.ndarray,
    ) -> "StackingMetaLearner":
        """
        Fit the meta-learner on OOS predictions from the PREVIOUS chunk.  [Book §3.3.1]

        Call at the START of a new refit window BEFORE generating new predictions.
        The stored OOS features (from store_oos_predictions() last window) are
        paired with the now-realised forward returns as targets.

        This implements the correct stacking protocol: meta-learner trains on
        OOS data, not IS data from the same window it will be applied to.

        Args:
            y_oos_realised: Actual forward log-returns for the previous OOS
                            chunk. Shape must match stored OOS features length.

        Returns:
            self (chainable)
        """
        stored = getattr(self, '_stored_oos', None)
        if stored is None or len(stored) < 20:
            return self  # no previous chunk data yet; stay unfitted

        min_len = min(len(stored), len(y_oos_realised))
        if min_len < 20:
            return self

        X = stored[:min_len]
        y = y_oos_realised[:min_len]

        self.y_mean_ = float(y.mean())
        self.y_std_  = float(y.std()) + 1e-8
        y_scaled     = np.clip((y - self.y_mean_) / self.y_std_, -1.0, 1.0)

        X_scaled = self.scaler_.fit_transform(X)
        self.model_.fit(X_scaled, y_scaled)
        self._fitted = True
        return self


# ─────────────────────────────────────────────────────────────────────────────
# PRIORITY 4: WMA REGIME WEIGHTER  (Book §3.2.1.2)
# ─────────────────────────────────────────────────────────────────────────────

class WMARegimeWeighter:
    """
    Weighted Majority Algorithm for HMM regime probability re-weighting.
    [Book §3.2.1.2 — Weighted Majority Algorithm]

    Maintains one weight per regime state {S1, S2, S3}. After every
    completed trade, the weight of the active entry regime is updated:
        w_j ← w_j × β^loss_j     (WMA update rule, book §3.2.1.2)
    where loss_j = 1 if trade was a loss, 0 if trade was a win.

    At inference time, raw HMM probabilities are re-weighted:
        p_j_eff = (w_j × p_j) / Σ_k(w_k × p_k)

    Effect on EUR/USD S2 instability:
    S2 is "NOT sticky" — P(S2→S1)=0.662. Many S2 entries end up as losses
    because the regime reverts to S1 quickly. WMA detects this pattern:
    repeated S2 losses decay w_S2 below w_S1, so p_state2_effective falls
    below the entry threshold sooner, skipping marginal S2 entries.
    This is the guide's exact intent: gate more responsive to S2 churn.

    Usage:
        weighter = WMARegimeWeighter()
        # After each closed trade:
        weighter.observe_trade(entry_regime=1, log_return_net=-0.0003)
        # At signal generation:
        p1_eff, p2_eff, p3_eff = weighter.reweight(p1, p2, p3)
        # Pass p*_eff to compute_signals_batch() instead of raw p*
    """

    def __init__(
        self,
        beta:            float = 0.85,   # WMA decay per losing trade (book §3.2.1.2)
        min_weight:      float = 0.10,   # floor — no regime completely silenced
        win_boost:       float = 1.02,   # gentle upweight on winning trades
        n_warmup_trades: int   = 10,     # uniform weights during warmup
        # OPT M4: AdaGrad parameters  [Book §3.2.2 — Online convex optimisation]
        adagrad_lr:      float = 0.10,   # base learning rate η
        adagrad_eps:     float = 1e-6,   # numerical stability ε (avoids div/0)
    ):
        self.beta            = float(np.clip(beta, 0.5, 0.99))
        self.min_weight      = float(min_weight)
        self.win_boost       = float(win_boost)
        self.n_warmup_trades = n_warmup_trades
        self.adagrad_lr      = float(adagrad_lr)
        self.adagrad_eps     = float(adagrad_eps)

        self.weights         = np.ones(3, dtype=float)   # [w_S1, w_S2, w_S3]
        self._trade_count    = 0

        # OPT M4: AdaGrad accumulated squared gradients  [Book §3.2.2]
        # G[j] = Σ_t grad_j(t)²  — adapts the effective LR per regime:
        #   lr_eff(j) = η / sqrt(G[j] + ε)
        # Regimes with large cumulative gradient history (many losses) get
        # smaller updates — they've already converged. Stable regimes that
        # suddenly start losing get larger updates — they need correction fast.
        self._adagrad_G      = np.zeros(3, dtype=float)  # accumulated sq. grads

    def observe_trade(
        self,
        entry_regime:    int,
        log_return_net:  float,
    ) -> None:
        """
        Update regime weight using AdaGrad adaptive learning rate.  [Book §3.2.2]

        Original WMA rule: w_j ← w_j × β^loss  (fixed decay β per losing trade)
        Problem: β is the same regardless of how often regime j has been losing.
        If S2 has already decayed heavily, each new loss should produce a smaller
        correction (it's already converged low). If S1 suddenly starts losing after
        a long winning streak, that new signal deserves a larger step.

        AdaGrad fix (Book §3.2.2 — Bregman divergence / online convex optimisation):
            G[j] += grad_j²          — accumulate squared gradient
            lr_eff = η / √(G[j] + ε) — adaptive effective learning rate
            w_j   -= lr_eff × grad_j  — gradient step

        Gradient definition:
            - Losing trade in regime j:  grad_j = +1.0  (push weight down)
            - Winning trade in regime j: grad_j = -1.0  (push weight up symmetrically)

        STABILITY FIXES  [Report B §7]:
        ─────────────────────────────
        FIX A — Near-zero win gradient.
          Original: grad = -win_boost + 1.0 = -0.02. This is 50× smaller than the
          loss gradient (+1.0), making wins almost invisible to the weight update.
          After a long losing run, the weights never recover because win corrections
          are negligible. Fix: use ±1.0 symmetric gradients; win_boost is applied
          as a multiplier (grad = -1.0 * win_boost), not as an offset.

        FIX B — AdaGrad G saturation across rolling windows.
          Problem: G accumulates across ALL trades without reset. Over a 90-refit
          run, G[j] → large, making lr_eff → near-zero. By refit 50, weight updates
          are ~100× smaller than at refit 1, effectively freezing the WMA.
          Fix: cap G[j] at a maximum value (G_MAX = 100.0) so lr_eff never falls
          below η / √G_MAX = 0.10 / 10 = 0.01. This preserves responsiveness.

        FIX C — Weight collapse guard.
          After a very long losing streak in one regime the weight can pin against
          min_weight and remain there even after recovery. The existing floor at
          min_weight handles this, but when ALL three weights collapse toward their
          floor, the normalisation in reweight() still works but all effective
          probabilities become approximately equal — the WMA loses all information.
          Fix: after each update, renormalise so max(weights) = 1.0, keeping the
          relative ordering while preventing all weights from pinning at the floor.

        Args:
            entry_regime:   HMM state at entry {0=S1, 1=S2, 2=S3}
            log_return_net: Net log-return of the completed trade
        """
        G_MAX = 100.0   # FIX B: cap accumulated squared gradient

        j = int(np.clip(entry_regime, 0, 2))

        # FIX A: symmetric ±1.0 gradient, win_boost as multiplier not offset
        if log_return_net < 0:
            grad = 1.0                       # losing trade — push weight down
        else:
            grad = -1.0 * self.win_boost     # winning trade — push weight up

        # OPT M4: AdaGrad accumulated squared gradient update
        # FIX B: cap G to prevent lr_eff → 0 across long run
        self._adagrad_G[j] = min(self._adagrad_G[j] + grad ** 2, G_MAX)

        # Adaptive effective learning rate: decays as G accumulates
        lr_eff = self.adagrad_lr / np.sqrt(self._adagrad_G[j] + self.adagrad_eps)

        # Gradient descent step on the weight
        self.weights[j] = float(np.clip(
            self.weights[j] - lr_eff * grad,
            self.min_weight,
            2.0,
        ))

        # FIX C: renormalise so max weight = 1.0 — prevents all-floor collapse
        w_max = self.weights.max()
        if w_max > 1e-9:
            self.weights = self.weights / w_max   # preserves relative ordering
            # Re-apply floor after normalisation (division can push near-zero below floor)
            self.weights = np.maximum(self.weights, self.min_weight)

        self._trade_count += 1

    def reset_adagrad(self) -> None:
        """
        Reset AdaGrad accumulated gradients.  [FIX B — Report B §7]

        Call at the start of each rolling refit window to prevent AdaGrad G
        from saturating across the full run. Weights are preserved — only
        the learning rate history is cleared.

        Usage in pipeline:
            self.wma_weighter_.reset_adagrad()   # inside rolling_fit_predict loop
        """
        self._adagrad_G = np.zeros(3, dtype=float)

    def reweight(
        self,
        p_state1: np.ndarray,
        p_state2: np.ndarray,
        p_state3: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Apply WMA weights to raw HMM probabilities.

        During warmup, returns the input arrays unchanged.
        After warmup, scales each p_j by w_j and renormalises.

        Args:
            p_state1/2/3: HMM state probability arrays, shape (T,)

        Returns:
            (p1_eff, p2_eff, p3_eff) — re-weighted, still sum to ~1.0
        """
        if self._trade_count < self.n_warmup_trades:
            return (np.asarray(p_state1), np.asarray(p_state2), np.asarray(p_state3))

        p1 = np.asarray(p_state1, dtype=float)
        p2 = np.asarray(p_state2, dtype=float)
        p3 = np.asarray(p_state3, dtype=float)

        w1, w2, w3 = self.weights

        p1_w = p1 * w1
        p2_w = p2 * w2
        p3_w = p3 * w3

        total = p1_w + p2_w + p3_w + 1e-10
        return p1_w / total, p2_w / total, p3_w / total

    def get_diagnostics(self) -> dict:
        return {
            "trade_count": self._trade_count,
            "weights":     {"S1": round(self.weights[0], 4),
                            "S2": round(self.weights[1], 4),
                            "S3": round(self.weights[2], 4)},
            "beta":        self.beta,
            "in_warmup":   self._trade_count < self.n_warmup_trades,
        }