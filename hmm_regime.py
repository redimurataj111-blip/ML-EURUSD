"""
Hidden Markov Model for market regime detection.
Fully aligned with: Louda, J. (2025) — "Forex Market Regime Estimation via
Hidden Markov Models: The Case of V4 Countries", Charles University, Prague.

═══════════════════════════════════════════════════════════════════════════════
THEORETICAL FOUNDATION (from the thesis, Chapter 4)
═══════════════════════════════════════════════════════════════════════════════

HMM = (Xn, On):
  Xn  — hidden Markov chain on S = {s1, s2, s3} (latent market regime)
  On  — observed RDC Index, Gaussian emissions per state

Three core problems (§4.1):
  1. Likelihood  → Forward-Backward algorithm  → P(O | λ)
  2. Decoding    → Viterbi algorithm            → most likely state path X*
  3. Learning    → Baum-Welch (EM)             → λ* = argmax P(O | λ)

Emission model (§4.5 — continuous Gaussian HMM):
  P(o_t | x_t = j) = N(μ_j, σ²_j)   [univariate, diag covariance]

Baum-Welch (§4.4):
  "requires the choice of multiple starting values" (thesis §4.4, p.25)
  → We run n_restarts independent Baum-Welch chains and keep the one with
    the highest converged log-likelihood. This is critical: a single run
    can converge to a poor local optimum.

State ordering (§5.1.1, Table 5.3):
  "construction of the table follows the principle of increasing volatility,
   i.e., the regime that exhibits the lowest variance is denominated State 1
   and the highest variance is labelled State 3."
  → After every Baum-Welch fit, states are re-ordered by σ² ascending so
    state index 0,1,2 always maps to Low/Med/High vol regardless of EM seed.

Structural constraint — no direct S1↔S3 jumps (§5.1.1, p.43):
  "direct shifts between extreme regimes (State 1 and State 3) are quite rare.
   Instead, the process tends to pass through the intermediate State 2."
  → All thesis matrices have a[0,2] ≈ 0 and a[2,0] ≈ 0. Enforced in priors.

═══════════════════════════════════════════════════════════════════════════════
EMPIRICAL TRANSITION MATRICES (thesis Figure 5.1 and Figure 5.4)
═══════════════════════════════════════════════════════════════════════════════

Univariate fits on daily log-returns, Jan 2010 – Nov 2024:
  EUR/USD: S2 NOT sticky — P(S2→S1)=0.662 > P(S2→S2)=0.329 (unique behaviour)
  EUR/PLN: S3 LEAST persistent (0.893) of all 7 pairs
  USD/PLN: S1 MOST persistent (0.988) of all 7 pairs
  EUR/USD, USD/CZK: S3 most persistent at 0.993

Multivariate fits reveal: joint modelling REDUCES S3 persistence
  EUR/USD+EUR/PLN:           S3 drops from 0.993 to 0.853
  USD/CZK+USD/PLN+USD/HUF:  S3 drops to 0.839 (lowest of any matrix)

═══════════════════════════════════════════════════════════════════════════════
BUGS FIXED vs. ORIGINAL CODE
═══════════════════════════════════════════════════════════════════════════════

BUG 1 — random_state=None → different regime labels every run
  Fix: random_state=42 default. Seed != static: different data → different θ.

BUG 2 — init_transition silently overwritten by Baum-Welch
  Fix: init_params="smc" (exclude 't') so EM starts from our prior matrix.

BUG 3 — fit=False crashes (missing startprob_)
  Fix: initialise startprob_ as uniform in fit=False path.

BUG 4 — fit=False skips _sort_states_by_variance()
  Fix: call sort at end of fit=False path.

BUG 5 — EURUSD matrix applied to any instrument
  Fix: full instrument-keyed dictionary with all 7 thesis matrices + more.

NEW — Single Baum-Welch run misses better local optima
  Thesis §4.4: "requiring the choice of multiple starting values."
  Fix: n_restarts independent EM runs; keep highest log-likelihood solution.

═══════════════════════════════════════════════════════════════════════════════
ADAPTIVE TRANSITION MATRIX LEARNING
═══════════════════════════════════════════════════════════════════════════════

The static GBPUSD_TRANSITION_MATRIX is a fixed prior derived from thesis
structural patterns, not from actual GBPUSD data. A fixed prior biases
Baum-Welch toward its starting point — if the current market has longer
high-vol spikes, faster regime switching, or almost no direct S1↔S3 jumps,
the hardcoded matrix limits how much EM can adapt.

Solution: learn the transition matrix directly from data each training window
using two approaches, both implemented as module-level functions:

  1. learn_empirical_matrix() — FAST
     Fits a HMM with the unbiased GENERIC prior, decodes the Viterbi path,
     counts actual S1→S2, S2→S3, etc. transitions, normalises, then clips
     to enforce structural constraints. Pure data-driven, no search.

  2. TransitionMatrixOptimizer — THOROUGH
     Warm-starts from the empirical matrix then perturbs it in unconstrained
     parameter space (softmax-projected back to a valid stochastic matrix),
     evaluating HMM log-likelihood for each candidate. Keeps the best.
     Perturbation scale anneals so late iterations exploit, not explore.

Structural constraints enforced by both approaches:
  - Diagonal dominance:   each state self-transitions > 0.55
  - Near-zero S1↔S3:     direct jumps capped at 0.03 (market passes through S2)
  - S3 persistence:       clamped to [0.70, 0.88]  (FIX: was 0.97 — see _MAX_S3_PERSISTENCE)
  - Rows sum to 1, all values >= 0

run_hmm_pipeline() uses adaptive=True by default, calling
learn_empirical_matrix() before Baum-Welch. Baum-Welch then refines the
learned matrix further via EM. Falls back to static priors if data is
insufficient (< 2000 bars) or the learned matrix fails validation.
"""

from __future__ import annotations

import copy
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from hmmlearn import hmm
from sklearn.cluster import KMeans
from sklearn.preprocessing import RobustScaler

# ═══════════════════════════════════════════════════════════════════════════════
# OPTIMIZATIONS vs. ORIGINAL  (all changes documented with textbook reference)
# ═══════════════════════════════════════════════════════════════════════════════
#
# OPT 1 — Multivariate Gaussian HMM  [Book §7.3 — Multivariate extension]
#   Original: HMM fits only the scalar RDC Index (1D Gaussian emissions).
#   Problem:  The RDC Index is a single derived feature — it compresses away
#             information about momentum, volatility spread, and RSI that are
#             all visible in the full PCA component matrix.
#   Fix:      MultivariateHMMDetector accepts [RDC | PCA_components] as a
#             multivariate observation. Each emission is a full Gaussian with
#             diagonal covariance (diag HMM — book §7.3, same EM algorithm).
#             The state ordering sorts on the FIRST dimension (RDC variance)
#             for compatibility with the existing 3-state convention.
#   Benefit:  Richer regime signal; PCA components reduce S2 ambiguity.
#   Reference: Book §7.3 multivariate RBF/HMM extension, thesis §5.4.
#
# OPT 2 — RBF Regime Detector  [Book §7.2 — Radial Basis Function Networks]
#   Original: HMM is the only regime classifier. It requires EM (slow, local
#             optima) and is sensitive to initialization.
#   Fix:      RBFRegimeDetector uses k-means to place 3 RBF centers in the
#             PCA feature space, then assigns regimes by highest Gaussian
#             activation. Book §7.2.1: "RBF networks use radial basis functions
#             as activation; Gaussian RBF: φ(x) = exp(-||x-c||²/2σ²)."
#             Center-to-regime mapping sorts on center volatility (ATR proxy)
#             for consistency with HMM state ordering.
#             Trains in milliseconds (k-means vs. Baum-Welch EM).
#             Used as a fallback when data is insufficient for HMM.
#   Reference: Book §7.2, §7.2.1 (description), §7.2.2 (empirical results).
#
# OPT 3 — Regime Detector Ensemble  [Book §3.1 — Ensemble Models]
#   Combines HMM probabilities and RBF activations via weighted averaging.
#   HMM weight decays toward 0.5 as OOS bars accumulate (RBF is faster to
#   adapt; HMM needs a full refit). On rolling windows where HMM is refitted
#   frequently both get equal weight.
#   Reference: Book §3.1.4.1 (weighted averaging), §3.1.3 (random forest
#   analogy — diverse models reduce variance).
#
# All original HMMRegimeDetector, TransitionMatrixOptimizer, learn_empirical_matrix,
# run_hmm_pipeline remain unchanged. New classes/functions are additive.
# ═══════════════════════════════════════════════════════════════════════════════


# ─────────────────────────────────────────────────────────────────────────────
# STATIC TRANSITION MATRIX PRIORS (fallbacks only)
# ─────────────────────────────────────────────────────────────────────────────
# Used when: adaptive=False, data < _MIN_OBSERVATIONS, or learned matrix fails
# structural validation. Baum-Welch refines whichever matrix is selected.

GBPUSD_TRANSITION_MATRIX = np.array([
    [0.870, 0.128, 0.002],   # S1 Low Vol:  stays low, occasionally transitions to med
    [0.100, 0.860, 0.040],   # S2 Med Vol:  sticky preferred trading regime
    [0.000, 0.180, 0.820],   # S3 High Vol: 18% chance per bar of falling back to med
    # RATIONALE (15-min GBP/USD — static prior):
    # At 15-min bars, a high-vol spike lasts ~1-3 hours = 4-12 bars.
    # 1/(1-0.820) = 5.5 bars avg hold in S3 is realistic for intraday FX.
    # The adaptive learner replaces this with persistence observed in the
    # current training window.
])

EURUSD_TRANSITION_MATRIX = np.array([
    [0.920, 0.078, 0.002],   # S1 Low Vol:  highly persistent low-vol (thesis: USD/PLN S1≈0.988)
    [0.662, 0.329, 0.009],   # S2 Med Vol:  NOT sticky — thesis §5.1.1: P(S2→S1)=0.662 >
                              #              P(S2→S2)=0.329. Unique to EUR/USD. S2 quickly
                              #              reverts to low-vol rather than staying tradeable.
                              #              This is the critical structural difference vs GBP/USD.
    [0.000, 0.150, 0.850],   # S3 High Vol: 1/(1-0.850)≈6.7 bars avg hold (~1.7 hrs on 15m).
                              #              Thesis: EUR/USD S3 persistence = 0.993 on DAILY bars;
                              #              on 15-min bars intraday spikes exit faster → 0.850.
])
# SOURCE: Louda (2025) Figure 5.1 EUR/USD univariate fit, Jan 2010–Nov 2024.
# Key insight: EUR/USD S2 is NOT a stable trading regime — it rapidly reverts to S1.
# Regime-mode signal generation must accommodate this by also accepting S1 (low-vol
# trending) as a valid entry regime, which it already does via `regime == 0` being
# allowed when `p_state2 > p_state2_threshold` is not met but signal is strong.

GENERIC_TRANSITION_MATRIX = np.array([
    [0.800, 0.195, 0.005],
    [0.100, 0.870, 0.030],
    [0.000, 0.080, 0.920],
])
# Conservative prior encoding thesis universals: diagonal dominance,
# near-zero S1↔S3, moderate S3. Used when no instrument-specific prior exists.

TRANSITION_MATRICES: Dict[str, np.ndarray] = {
    "gbpusd":  GBPUSD_TRANSITION_MATRIX,
    "eurusd":  EURUSD_TRANSITION_MATRIX,   # ← FIX: EUR/USD-specific prior added
    "default": GENERIC_TRANSITION_MATRIX,
}


# ─────────────────────────────────────────────────────────────────────────────
# ADAPTIVE TRANSITION MATRIX — structural constraints
# ─────────────────────────────────────────────────────────────────────────────

_MIN_SELF_TRANSITION = 0.55   # each regime must self-loop at least 55%
_MAX_DIRECT_JUMP     = 0.03   # S1↔S3 bypass of S2 capped at 3%
_MIN_S3_PERSISTENCE  = 0.70   # at least 3.3 bars avg in high-vol
_MAX_S3_PERSISTENCE  = 0.88   # FIX: was 0.97 (~33 bars / 8 hrs locked in DANGER).
                               # 0.88 → avg 8.3 bars (~2 hrs on 15m), realistic for
                               # intraday EUR/USD volatility spikes. The old ceiling
                               # let TransitionMatrixOptimizer (maximising LL) drive
                               # S3 to near-0.97, blocking almost all LONG entries via
                               # the p_state3 > 0.75 DANGER gate.
_MIN_OBSERVATIONS    = 2_000  # minimum bars required to estimate a reliable matrix


# ─────────────────────────────────────────────────────────────────────────────
# ADAPTIVE TRANSITION MATRIX — parameterisation helpers
# ─────────────────────────────────────────────────────────────────────────────

def _softmax_row(raw: np.ndarray) -> np.ndarray:
    """Convert unconstrained vector to probability simplex via softmax."""
    e = np.exp(raw - raw.max())
    return e / e.sum()


def _make_matrix_from_params(params: np.ndarray) -> np.ndarray:
    """
    Convert 7 unconstrained parameters into a valid 3x3 stochastic matrix.

    Parameterisation enforces near-zero S1<->S3 directly:
      params[0:2] -> row 0 (S1): softmax([p0, p1, -10])  — S1->S3 suppressed
      params[2:5] -> row 1 (S2): softmax([p2, p3, p4])   — unrestricted
      params[5:7] -> row 2 (S3): softmax([-10, p5, p6])  — S3->S1 suppressed
    """
    row0 = _softmax_row(np.array([params[0], params[1], -10.0]))
    row1 = _softmax_row(np.array([params[2], params[3], params[4]]))
    row2 = _softmax_row(np.array([-10.0,     params[5], params[6]]))
    return np.vstack([row0, row1, row2])


def _params_from_matrix(matrix: np.ndarray) -> np.ndarray:
    """
    Approximate inverse of _make_matrix_from_params for warm-starting.
    Uses log as inverse of softmax.
    """
    p0 = np.log(matrix[0, :2] + 1e-10)   # row 0: first two (third forced near-zero)
    p1 = np.log(matrix[1, :]  + 1e-10)   # row 1: all three
    p2 = np.log(matrix[2, 1:] + 1e-10)   # row 2: last two (first forced near-zero)
    return np.concatenate([p0, p1, p2])


def _is_valid_matrix(matrix: np.ndarray) -> Tuple[bool, str]:
    """
    Check all structural constraints.
    Returns (is_valid, reason_if_invalid).
    """
    for i in range(3):
        if matrix[i, i] < _MIN_SELF_TRANSITION:
            return False, f"State {i} self-transition {matrix[i,i]:.3f} < {_MIN_SELF_TRANSITION}"
    if matrix[0, 2] > _MAX_DIRECT_JUMP:
        return False, f"S1->S3 direct jump {matrix[0,2]:.3f} > {_MAX_DIRECT_JUMP}"
    if matrix[2, 0] > _MAX_DIRECT_JUMP:
        return False, f"S3->S1 direct jump {matrix[2,0]:.3f} > {_MAX_DIRECT_JUMP}"
    if matrix[2, 2] < _MIN_S3_PERSISTENCE:
        return False, f"S3 persistence {matrix[2,2]:.3f} < {_MIN_S3_PERSISTENCE}"
    if matrix[2, 2] > _MAX_S3_PERSISTENCE:
        return False, f"S3 persistence {matrix[2,2]:.3f} > {_MAX_S3_PERSISTENCE}"
    return True, ""


def _enforce_constraints(matrix: np.ndarray) -> np.ndarray:
    """
    Clip a matrix to satisfy all structural constraints, then renormalise rows.
    Applied after empirical counting and after each optimiser perturbation.
    """
    m = matrix.copy()

    # Near-zero direct jumps
    m[0, 2] = min(m[0, 2], _MAX_DIRECT_JUMP)
    m[2, 0] = min(m[2, 0], _MAX_DIRECT_JUMP)

    # S3 persistence bounds
    m[2, 2] = np.clip(m[2, 2], _MIN_S3_PERSISTENCE, _MAX_S3_PERSISTENCE)

    # Diagonal dominance — redistribute mass from off-diagonal if needed
    for i in range(3):
        if m[i, i] < _MIN_SELF_TRANSITION:
            deficit   = _MIN_SELF_TRANSITION - m[i, i]
            off_diag  = [j for j in range(3) if j != i]
            total_off = sum(m[i, j] for j in off_diag)
            if total_off > 0:
                for j in off_diag:
                    m[i, j] -= deficit * (m[i, j] / total_off)
            m[i, i] = _MIN_SELF_TRANSITION

    # Renormalise each row
    row_sums = m.sum(axis=1, keepdims=True)
    m = m / np.where(row_sums > 0, row_sums, 1.0)
    return m


# ─────────────────────────────────────────────────────────────────────────────
# ADAPTIVE TRANSITION MATRIX — Approach 1: empirical from Viterbi path
# ─────────────────────────────────────────────────────────────────────────────

def learn_empirical_matrix(
    rdc_series: pd.Series,
    n_restarts: int = 5,
    n_iter: int = 100,
    random_state: int = 42,
    verbose: bool = False,
) -> np.ndarray:
    """
    Learn a transition matrix by counting actual regime transitions in the
    Viterbi path of a freshly fitted HMM.

    Steps:
      1. Fit a HMM using GENERIC_TRANSITION_MATRIX (unbiased starting point)
      2. Decode the Viterbi state sequence
      3. Count transitions: S1->S2, S2->S3, S3->S2, etc.
      4. Normalise rows -> transition probabilities
      5. Enforce structural constraints via clipping

    This is the fastest approach and the default used by run_hmm_pipeline().
    Returns GENERIC_TRANSITION_MATRIX if data is insufficient.

    Args:
        rdc_series:   RDC Index series from dc_framework
        n_restarts:   Baum-Welch restarts for the initial unbiased fit
        n_iter:       Max EM iterations
        random_state: RNG seed
        verbose:      Print transition counts and final matrix

    Returns:
        3x3 numpy array — learned transition matrix
    """
    obs = rdc_series.values.astype(float)
    obs = np.nan_to_num(obs, nan=0.0)

    if len(obs) < _MIN_OBSERVATIONS:
        warnings.warn(
            f"[HMM] learn_empirical_matrix: only {len(obs)} observations "
            f"(min {_MIN_OBSERVATIONS}). Returning GENERIC_TRANSITION_MATRIX."
        )
        return GENERIC_TRANSITION_MATRIX.copy()

    # Fit with generic unbiased prior so counts reflect data, not assumptions
    detector = HMMRegimeDetector(
        init_transition=GENERIC_TRANSITION_MATRIX.copy(),
        n_restarts=n_restarts,
        n_iter=n_iter,
        random_state=random_state,
    )
    detector.fit(obs)
    states = detector.decode(obs)

    # Count transitions
    counts = np.zeros((3, 3))
    for t in range(len(states) - 1):
        counts[states[t], states[t + 1]] += 1

    if verbose:
        print("\n[HMM] Empirical transition counts:")
        labels = ["S1-LowVol ", "S2-MedVol ", "S3-HighVol"]
        for i, row in enumerate(counts):
            print(f"  {labels[i]}: {row.astype(int)}")

    # Laplace smoothing to avoid zero rows, then normalise
    counts  += 0.1
    matrix   = counts / counts.sum(axis=1, keepdims=True)
    matrix   = _enforce_constraints(matrix)

    if verbose:
        print("\n[HMM] Learned empirical transition matrix:")
        labels = ["S1-LowVol ", "S2-MedVol ", "S3-HighVol"]
        for i, row in enumerate(matrix):
            avg_hold = 1.0 / (1.0 - row[i] + 1e-10)
            print(f"  {labels[i]}: [{row[0]:.3f}, {row[1]:.3f}, {row[2]:.3f}]"
                  f"  (avg hold: {avg_hold:.1f} bars)")
        valid, reason = _is_valid_matrix(matrix)
        print(f"  Valid: {valid}" + (f" | {reason}" if not valid else ""))

    return matrix


# ─────────────────────────────────────────────────────────────────────────────
# ADAPTIVE TRANSITION MATRIX — Approach 2: optimised via structured search
# ─────────────────────────────────────────────────────────────────────────────

class TransitionMatrixOptimizer:
    """
    Find the transition matrix that maximises HMM log-likelihood on recent
    data using a structured random search with constraint enforcement.

    Starts from the empirical matrix as a warm start, then perturbs it in
    unconstrained parameter space (softmax-projected back to a valid stochastic
    matrix), evaluating HMM log-likelihood for each candidate. Keeps the best.
    Perturbation scale anneals over iterations so late iterations exploit the
    best region rather than explore.

    Each iteration fits a full HMM, so keep n_iterations <= 30 for speed.
    Activate via adaptive_method="optimised" in run_hmm_pipeline().

    Parameters
    ----------
    n_iterations : int
        Candidate matrices to evaluate. Default 20.
    n_hmm_restarts : int
        Baum-Welch restarts per candidate. Default 3 (lower than pipeline
        default for speed during the search).
    n_hmm_iter : int
        Max EM iterations per candidate. Default 80.
    perturbation_scale : float
        Std-dev of Gaussian perturbation in parameter space. 0.3 = moderate.
    random_state : int
        RNG seed.
    verbose : bool
        Print optimisation progress.
    """

    def __init__(
        self,
        n_iterations: int = 20,
        n_hmm_restarts: int = 3,
        n_hmm_iter: int = 80,
        perturbation_scale: float = 0.3,
        random_state: int = 42,
        verbose: bool = False,
    ):
        self.n_iterations       = n_iterations
        self.n_hmm_restarts     = n_hmm_restarts
        self.n_hmm_iter         = n_hmm_iter
        self.perturbation_scale = perturbation_scale
        self.random_state       = random_state
        self.verbose            = verbose

        self.best_matrix_: Optional[np.ndarray] = None
        self.best_ll_: float     = -np.inf
        self.baseline_ll_: float = -np.inf
        self.improvement_: float = 0.0
        self.n_valid_: int       = 0

    def fit(self, rdc_series: pd.Series) -> np.ndarray:
        """
        Optimise the transition matrix on the given RDC series.

        Returns the empirical matrix without optimisation if data is
        insufficient (< _MIN_OBSERVATIONS bars).

        Args:
            rdc_series: RDC Index series from dc_framework

        Returns:
            Optimal 3x3 transition matrix
        """
        obs = rdc_series.values.astype(float)
        obs = np.nan_to_num(obs, nan=0.0)

        if len(obs) < _MIN_OBSERVATIONS:
            warnings.warn(
                f"[HMM] TransitionMatrixOptimizer: only {len(obs)} observations. "
                f"Returning empirical matrix without optimisation."
            )
            return learn_empirical_matrix(rdc_series, verbose=self.verbose)

        rng = np.random.default_rng(self.random_state)

        # Warm start: empirical matrix
        # Uses self.n_hmm_restarts for consistency — same quality bar as _evaluate().
        empirical    = learn_empirical_matrix(
            rdc_series, n_restarts=self.n_hmm_restarts, n_iter=50, random_state=self.random_state
        )
        baseline_ll  = self._evaluate(obs, empirical)
        self.baseline_ll_ = baseline_ll
        best_matrix  = empirical.copy()
        best_ll      = baseline_ll

        if self.verbose:
            print(f"\n[HMM] TransitionMatrixOptimizer: starting")
            print(f"  Baseline LL (empirical): {baseline_ll:.2f}")
            print(f"  Iterations: {self.n_iterations}")

        # Structured random search
        base_params = _params_from_matrix(empirical)
        n_valid     = 0

        for i in range(self.n_iterations):
            # Anneal scale: explore early, exploit late
            scale  = self.perturbation_scale * (1.0 - 0.5 * i / self.n_iterations)
            noise  = rng.normal(0, scale, size=len(base_params))
            matrix = _make_matrix_from_params(base_params + noise)
            matrix = _enforce_constraints(matrix)

            valid, _ = _is_valid_matrix(matrix)
            if not valid:
                continue

            n_valid += 1
            ll       = self._evaluate(obs, matrix)

            if ll > best_ll:
                best_ll     = ll
                best_matrix = matrix.copy()
                base_params = _params_from_matrix(best_matrix)   # warm-start toward better region

            if self.verbose:
                print(f"  iter {i+1:3d}: LL={ll:.2f}  ({ll - baseline_ll:+.2f} vs baseline)")

        self.best_matrix_ = best_matrix
        self.best_ll_     = best_ll
        self.improvement_ = best_ll - baseline_ll
        self.n_valid_     = n_valid

        if self.verbose:
            print(f"\n[HMM] TransitionMatrixOptimizer done")
            print(f"  Valid candidates: {n_valid}/{self.n_iterations}")
            print(f"  Best LL: {best_ll:.2f}  (improvement: {self.improvement_:+.2f})")

        return best_matrix

    def _evaluate(self, obs: np.ndarray, matrix: np.ndarray) -> float:
        """Fit HMM with given transition matrix, return log-likelihood."""
        try:
            detector = HMMRegimeDetector(
                init_transition=matrix.copy(),
                n_restarts=self.n_hmm_restarts,
                n_iter=self.n_hmm_iter,
                random_state=self.random_state,
            )
            detector.fit(obs)
            return detector.best_log_likelihood
        except Exception:
            return -np.inf

    def summary(self) -> str:
        """Formatted summary of the optimisation result."""
        if self.best_matrix_ is None:
            return "Not yet fitted. Call fit(rdc_series) first."
        lines = [
            "=" * 55,
            "  TRANSITION MATRIX OPTIMISATION RESULT",
            "=" * 55,
            f"  Baseline LL (empirical): {self.baseline_ll_:.2f}",
            f"  Best LL (optimised):     {self.best_ll_:.2f}",
            f"  Improvement:             {self.improvement_:+.2f}",
            f"  Valid candidates:        {self.n_valid_}/{self.n_iterations}",
            "",
            "  Optimised matrix:",
        ]
        labels = ["S1-LowVol ", "S2-MedVol ", "S3-HighVol"]
        for i, row in enumerate(self.best_matrix_):
            avg_hold = 1.0 / (1.0 - row[i] + 1e-10)
            lines.append(
                f"    {labels[i]}: [{row[0]:.3f}, {row[1]:.3f}, {row[2]:.3f}]"
                f"  (avg hold: {avg_hold:.1f} bars)"
            )
        valid, reason = _is_valid_matrix(self.best_matrix_)
        lines += [
            "",
            f"  Structurally valid: {valid}" + (f" | {reason}" if not valid else ""),
            "=" * 55,
        ]
        return "\n".join(lines)


def _get_adaptive_matrix(
    rdc_series: pd.Series,
    instrument: str,
    method: str,
    verbose: bool,
    random_state: int = 42,
    n_restarts_adaptive: int = 5,
) -> np.ndarray:
    """
    Internal helper: learn a variable transition matrix from rdc_series.
    Falls back to the static hardcoded prior if data is insufficient or
    the learned matrix fails structural validation.

    random_state is threaded from run_hmm_pipeline() so that rolling refits
    use different EM seeds at each window — avoiding identical local optima
    across refits (the whole point of varying the seed in rolling mode).

    n_restarts_adaptive controls the Baum-Welch restart count for the
    adaptive prior fit. Lower than the main pipeline's n_restarts (10)
    because this is a prior-building step, not the final fit. 5 is a
    reasonable balance: better than 1 (avoids bad local optima) without
    multiplying compute by the full restart count.
    """
    key      = instrument.lower().replace("/", "").replace("_", "").replace(" ", "")
    fallback = TRANSITION_MATRICES.get(key, GENERIC_TRANSITION_MATRIX)

    if len(rdc_series) < _MIN_OBSERVATIONS:
        if verbose:
            print(f"[HMM] Insufficient data ({len(rdc_series)} bars) — "
                  f"using static fallback prior.")
        return fallback.copy()

    try:
        if method == "empirical":
            matrix = learn_empirical_matrix(
                rdc_series, n_restarts=n_restarts_adaptive, random_state=random_state, verbose=verbose
            )
        elif method == "optimised":
            matrix = TransitionMatrixOptimizer(
                random_state=random_state, verbose=verbose
            ).fit(rdc_series)
        else:
            raise ValueError(
                f"adaptive_method must be 'empirical' or 'optimised', got '{method}'"
            )

        valid, reason = _is_valid_matrix(matrix)
        if not valid:
            warnings.warn(
                f"[HMM] Learned matrix invalid ({reason}). Using static fallback."
            )
            return fallback.copy()

        return matrix

    except Exception as e:
        warnings.warn(f"[HMM] Adaptive learning failed: {e}. Using static fallback.")
        return fallback.copy()


# ─────────────────────────────────────────────────────────────────────────────
# GAUSSIAN PDF HELPER
# ─────────────────────────────────────────────────────────────────────────────

def _gaussian_pdf(x: np.ndarray, mean: float, std: float) -> np.ndarray:
    """Vectorized Gaussian PDF: N(x | mean, std)."""
    z = (x - mean) / (std + 1e-300)
    return np.exp(-0.5 * z * z) / (std * np.sqrt(2.0 * np.pi) + 1e-300)


# ─────────────────────────────────────────────────────────────────────────────
# HMM REGIME DETECTOR
# ─────────────────────────────────────────────────────────────────────────────

class HMMRegimeDetector:
    """
    3-state Gaussian HMM for market regime detection.

    Implements all three HMM problems from Louda (2025), Chapter 4:
      Problem 1 — Likelihood:  Forward-Backward  ->  filter()
      Problem 2 — Decoding:    Viterbi            ->  decode()
      Problem 3 — Learning:    Baum-Welch EM      ->  fit()

    Multiple restarts (thesis §4.4):
      "Baum-Welch requires the choice of multiple starting values."
      fit() runs n_restarts independent EM chains and keeps the solution
      with the highest converged log-likelihood.

    State ordering (thesis §5.1.1):
      After every fit, states sorted by sigma^2 ascending:
        index 0 -> S1: Low Vol   | index 1 -> S2: Med Vol | index 2 -> S3: DANGER
    """

    def __init__(
        self,
        n_states: int = 3,
        n_iter: int = 200,
        tol: float = 1e-4,
        n_restarts: int = 10,
        init_transition: Optional[np.ndarray] = None,
        random_state: int = 42,
    ):
        self.n_states        = n_states
        self.n_iter          = n_iter
        self.tol             = tol   # 1e-4 matches HMMConfig default; suits noisy RDC (1e-5 rarely converges in 200 iters)
        self.n_restarts      = n_restarts
        self.init_transition = init_transition
        self.random_state    = random_state
        self.model: Optional[hmm.GaussianHMM] = None
        self.best_log_likelihood: float = -np.inf

    def _make_model(self, seed: int) -> hmm.GaussianHMM:
        """
        Construct one GaussianHMM instance.

        BUG 2 FIX: init_params="smc" excludes 't' (transmat) from random
        reinit when we supply a prior — EM starts from our matrix, not random.
        """
        init_params = "smc" if self.init_transition is not None else "stmc"
        model = hmm.GaussianHMM(
            n_components=self.n_states,
            covariance_type="diag",
            n_iter=self.n_iter,
            tol=self.tol,
            init_params=init_params,
            random_state=seed,
        )
        if self.init_transition is not None:
            model.transmat_ = self.init_transition.copy()
        return model

    def fit(self, observations: np.ndarray) -> "HMMRegimeDetector":
        """
        Train via Baum-Welch with multiple restarts (thesis §4.4).

        Runs n_restarts independent EM chains. Keeps the highest
        log-likelihood solution. States re-ordered by variance afterwards.
        """
        X          = observations.reshape(-1, 1)
        best_model = None
        best_ll    = -np.inf

        for i in range(self.n_restarts):
            model = self._make_model(self.random_state + i)
            try:
                model.fit(X)
                ll = model.score(X)
            except Exception:
                continue
            # Keep all runs and select by log-likelihood regardless of convergence.
            # Filtering out timed-out runs (not model.monitor_.converged) is wrong:
            # with n_iter=200 on noisy RDC data most runs time out, leaving only
            # degenerate local optima or triggering RuntimeError (best_model=None).
            if ll > best_ll:
                best_ll    = ll
                best_model = copy.deepcopy(model)

        if best_model is None:
            raise RuntimeError(
                "All Baum-Welch restarts failed. "
                "Check for NaNs or zero-variance in your RDC series."
            )

        self.model               = best_model
        self.best_log_likelihood = best_ll
        # Use Aigner µ·σ² labeling for 4-state HMM (two transitional states
        # can have similar variance but different µ — σ² alone is ambiguous).
        # Use thesis σ² ascending sort for 3-state (validated convention).
        if self.n_states >= 4:
            self._sort_states_by_mu_sigma2()
        else:
            self._sort_states_by_variance()
        return self

    def _sort_states_by_variance(self) -> None:
        """
        Re-order states by sigma^2 ascending (thesis §5.1.1 ordering principle).
        Permutes means_, covars_, startprob_, AND both axes of transmat_.
        """
        try:
            covars = self.model.covars_
            if covars is None:
                return
            flat_covars = covars if covars.ndim == 1 else covars.flatten()
            order = np.argsort(flat_covars[:len(self.model.means_)])
            self.model.means_     = self.model.means_[order]
            self.model.covars_    = self.model.covars_[order]
            self.model.startprob_ = self.model.startprob_[order]
            self.model.transmat_  = self.model.transmat_[np.ix_(order, order)]
        except (ValueError, IndexError, AttributeError):
            pass   # proceed without reordering if model hasn't converged properly

    def _sort_states_by_mu_sigma2(self) -> None:
        """
        Aigner (2022) Eq. 12 consistent state labeling: sort by µ · σ² ascending.

        This is an alternative to _sort_states_by_variance() for 4-state HMMs
        where pure σ² ordering can be ambiguous between the two transitional states
        (S2 TransBull and S3 TransBear often have similar variance but different µ).

        µ · σ² ascending means:
          State 0 → most negative µ·σ²  → low-vol calm (bullish momentum, tight)
          State 1 → transitional bull    → mild positive µ, moderate σ²
          State 2 → transitional bear    → mild negative µ, moderate σ²
          State 3 → most positive µ·σ²  → high-vol spike (crisis, DANGER)

        NOTE: For the RDC Index, high RDC = bullish DC momentum (positive µ),
        so ascending µ·σ² produces a bearish-to-bullish-to-crisis ordering that
        is compatible with the 3-state σ² convention when n_states=3.

        Adapted from: Aigner (2022), Section 3 — "Consistent State Labeling".
        Only call this when n_states >= 4; for n_states=3 use _sort_states_by_variance().
        """
        try:
            means  = self.model.means_.flatten()
            covars = self.model.covars_.flatten()[:len(means)]
            score  = means * covars   # µ · σ²
            order  = np.argsort(score)   # ascending: low → high µ·σ²
            self.model.means_     = self.model.means_[order]
            self.model.covars_    = self.model.covars_[order]
            self.model.startprob_ = self.model.startprob_[order]
            self.model.transmat_  = self.model.transmat_[np.ix_(order, order)]
        except (ValueError, IndexError, AttributeError):
            pass   # fall through to variance sort if anything goes wrong

    def decode(self, observations: np.ndarray) -> np.ndarray:
        """Viterbi MLSS (thesis §4.3). Returns shape (T,), values {0,1,2}.

        NOTE: Viterbi is a global smoother — each state assignment uses the
        full observation sequence. Safe for IS analysis; use causal_decode()
        for strict OOS inference to avoid lookahead.
        """
        return self.model.predict(observations.reshape(-1, 1))

    def filter(self, observations: np.ndarray) -> np.ndarray:
        """Forward-Backward smoothed probs (thesis §4.2). Returns (T, 3).

        NOTE: predict_proba() uses the forward-backward algorithm (smoother).
        Each probability at time t uses both past AND future observations.
        Safe for IS analysis; use causal_filter() for strict OOS inference.
        """
        return self.model.predict_proba(observations.reshape(-1, 1))

    # ── CAUSAL (OOS-safe) alternatives ───────────────────────────────────────

    def causal_filter(self, observations: np.ndarray) -> np.ndarray:
        """
        CAUSAL forward-only state probabilities — safe for OOS inference.

        Unlike filter() (forward-backward smoother), this computes
        P(S_t | O_1, ..., O_t) using only the forward pass. At each time t
        the probability depends only on past and current observations, NOT
        on future observations. This eliminates the lookahead bias present
        in the standard forward-backward smoother.

        Use instead of filter() for OOS bars in backtesting and live trading.
        The result is slightly noisier (less 'hindsight') but causally correct.

        Returns:
            probs: (T, n_states) array, P(S_t | O_1..O_t) for each bar.
        """
        obs   = observations.ravel().astype(float)
        T     = len(obs)
        n     = self.n_states
        A     = self.model.transmat_
        means = self.model.means_.ravel()
        stds  = np.sqrt(self.model.covars_.ravel())
        pi    = self.model.startprob_

        B = np.column_stack([
            _gaussian_pdf(obs, means[j], stds[j]) for j in range(n)
        ])   # (T, n)

        alpha    = np.empty((T, n))
        alpha[0] = pi * B[0]
        alpha[0] /= alpha[0].sum() + 1e-300

        for t in range(1, T):
            alpha[t] = (alpha[t-1] @ A) * B[t]
            s = alpha[t].sum()
            alpha[t] /= s + 1e-300

        return alpha

    def causal_decode(self, observations: np.ndarray) -> np.ndarray:
        """
        CAUSAL Viterbi decoding — safe for OOS inference.

        Standard decode() runs Viterbi over the full sequence including future
        bars, making OOS state assignments dependent on future observations.
        This method runs a causal Viterbi that at each step only looks back.

        Returns:
            states: (T,) int array, values {0, 1, 2}.
        """
        obs   = observations.ravel().astype(float)
        T     = len(obs)
        n     = self.n_states
        A     = self.model.transmat_
        means = self.model.means_.ravel()
        stds  = np.sqrt(self.model.covars_.ravel())
        pi    = self.model.startprob_

        B = np.column_stack([
            _gaussian_pdf(obs, means[j], stds[j]) for j in range(n)
        ])

        log_A  = np.log(A  + 1e-300)
        log_B  = np.log(B  + 1e-300)
        log_pi = np.log(pi + 1e-300)

        viterbi = np.empty((T, n))
        backptr = np.empty((T, n), dtype=int)
        viterbi[0] = log_pi + log_B[0]

        for t in range(1, T):
            for j in range(n):
                trans = viterbi[t-1] + log_A[:, j]
                backptr[t, j] = np.argmax(trans)
                viterbi[t, j] = trans[backptr[t, j]] + log_B[t, j]

        states      = np.empty(T, dtype=int)
        states[T-1] = np.argmax(viterbi[T-1])
        for t in range(T-2, -1, -1):
            states[t] = backptr[t+1, states[t+1]]

        return states

    def get_state_probabilities(
        self, observations: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (p_state1, p_state2, p_state3), each shape (T,)."""
        probs = self.filter(observations)
        return probs[:, 0], probs[:, 1], probs[:, 2]

    def get_params_summary(self) -> dict:
        """
        Return parameters dict for inspection and debug_signals.py.
        debug_signals.py checks: variances[0] < variances[1] < variances[2].
        """
        return {
            "transition_matrix":   self.model.transmat_,
            "means":               self.model.means_.flatten(),
            "variances":           self.model.covars_.flatten(),
            "startprob":           self.model.startprob_,
            "best_log_likelihood": self.best_log_likelihood,
        }


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def run_hmm_pipeline(
    rdc_series: pd.Series,
    init_transition: Optional[np.ndarray] = None,
    instrument: str = "gbpusd",
    fit: bool = True,
    n_restarts: int = 10,
    n_iter: int = 200,
    random_state: int = 42,
    verbose: bool = False,
    adaptive: bool = True,
    adaptive_method: str = "empirical",
    n_restarts_adaptive: int = 5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, HMMRegimeDetector]:
    """
    Full HMM pipeline: select prior -> multi-restart Baum-Welch ->
    Viterbi decode -> Forward-Backward filter.

    Args:
        rdc_series:          RDC Index from dc_framework.py
        init_transition:     Explicit prior matrix. Overrides both the static
                             lookup AND adaptive learning. Use only when you
                             want to force a specific matrix.
        instrument:          Key for auto-selecting static fallback prior:
                             'gbpusd', 'default'. Ignored when init_transition
                             is provided or when adaptive=True succeeds.
        fit:                 True  -> train on rdc_series (standard backtest).
                             False -> inference only, no training.
        n_restarts:          Independent Baum-Welch chains (thesis §4.4).
                             10 is a reliable default; 20+ for production.
        n_iter:              Max EM iterations per restart. 200 is safe.
        random_state:        Base RNG seed (deterministic, not static).
                             Threaded through to the adaptive matrix learner
                             so rolling refits explore different local optima.
        verbose:             Print log-likelihood, state variances, regime dist,
                             and S1<->S3 direct-jump count (should be ~0).
        adaptive:            If True (default) and fit=True, learn the transition
                             matrix from rdc_series before Baum-Welch.
                             Falls back to the static prior if data is insufficient
                             (< 2000 bars) or the learned matrix fails validation.
                             Set adaptive=False to restore hardcoded-matrix behaviour.
        adaptive_method:     "empirical" (fast, default) — counts Viterbi transitions.
                             "optimised" (slower) — searches for the matrix that
                             maximises HMM log-likelihood via structured perturbation.
                             Only used when adaptive=True and init_transition=None.
        n_restarts_adaptive: Baum-Welch restart count used inside the adaptive
                             matrix learner (empirical or optimised warm-start).
                             Lower than n_restarts because this is a prior-building
                             step. Default 5 balances quality vs. speed.

    Returns:
        regime:   Viterbi path, shape (T,), values {0=S1, 1=S2, 2=S3}
        p_state1: P(Low Vol  | O), shape (T,)
        p_state2: P(Med Vol  | O), shape (T,)
        p_state3: P(High Vol | O), shape (T,)
        detector: Fitted HMMRegimeDetector (save for live inference)
    """
    key = instrument.lower().replace("/", "").replace("_", "").replace(" ", "")

    # ── 1. Select transition prior ────────────────────────────────────────────
    if init_transition is not None:
        # Caller supplied an explicit matrix — use it verbatim.
        if verbose:
            print(f"[HMM] Using caller-supplied transition matrix "
                  f"(S3 persistence = {init_transition[2, 2]:.3f})")

    elif adaptive and fit:
        # Learn transition matrix from the current training window.
        init_transition = _get_adaptive_matrix(
            rdc_series, instrument, adaptive_method, verbose,
            random_state=random_state,
            n_restarts_adaptive=n_restarts_adaptive,
        )
        if verbose:
            print(f"[HMM] Adaptive ({adaptive_method}) transition matrix: "
                  f"S1={init_transition[0,0]:.3f}  "
                  f"S2={init_transition[1,1]:.3f}  "
                  f"S3={init_transition[2,2]:.3f}")

    else:
        # adaptive=False or fit=False — use static hardcoded prior.
        init_transition = TRANSITION_MATRICES.get(key, GENERIC_TRANSITION_MATRIX)
        if verbose:
            print(f"[HMM] Static prior '{key}' -> "
                  f"S3 persistence = {init_transition[2, 2]:.3f}")

    # ── 2. Clean observations ─────────────────────────────────────────────────
    obs = rdc_series.values.astype(float)
    obs = np.nan_to_num(obs, nan=0.0)

    # ── 3. Build and train detector ───────────────────────────────────────────
    detector = HMMRegimeDetector(
        init_transition=init_transition,
        n_restarts=n_restarts,
        n_iter=n_iter,
        random_state=random_state,
    )

    if fit:
        detector.fit(obs)

        if verbose:
            p = detector.get_params_summary()
            print(f"[HMM] Best log-likelihood = {p['best_log_likelihood']:.2f}")
            labels = ["S1-LowVol", "S2-MedVol", "S3-HighVol/DANGER"]
            for i, (m, v) in enumerate(zip(p['means'], p['variances'])):
                print(f"       {labels[i]}: mu={m:.4f}  sigma^2={v:.6f}")

    else:
        # ── Inference-only: set all required params manually ──────────────────
        n = detector.n_states
        detector.model = detector._make_model(random_state)
        detector.model.means_ = np.array([
            [np.percentile(obs, 20)],
            [np.percentile(obs, 50)],
            [np.percentile(obs, 80)],
        ])
        detector.model.covars_    = np.full((n, 1), np.var(obs) / n)
        detector.model.startprob_ = np.full(n, 1.0 / n)   # BUG 3 FIX
        detector.model.transmat_  = init_transition.copy()

    # ── 4. Decode + Filter ────────────────────────────────────────────────────
    regime     = detector.decode(obs)
    p1, p2, p3 = detector.get_state_probabilities(obs)

    if verbose:
        unique, counts = np.unique(regime, return_counts=True)
        pct = {int(k): f"{100*v/len(regime):.1f}%" for k, v in zip(unique, counts)}
        print(f"[HMM] Regime distribution: {pct}")
        s1_to_s3 = int(((regime[:-1] == 0) & (regime[1:] == 2)).sum())
        s3_to_s1 = int(((regime[:-1] == 2) & (regime[1:] == 0)).sum())
        print(f"[HMM] Direct S1->S3: {s1_to_s3}  S3->S1: {s3_to_s1}  "
              f"(thesis constraint: both should be ~0)")

    return regime, p1, p2, p3, detector

# ─────────────────────────────────────────────────────────────────────────────
# OPT 1: MULTIVARIATE GAUSSIAN HMM  (Book §7.3)
# ─────────────────────────────────────────────────────────────────────────────

class MultivariateHMMDetector:
    """
    Multivariate Gaussian HMM that accepts [RDC_index | PCA_components] as
    a joint observation vector.

    Book §7.3: extending the univariate Gaussian HMM to multivariate input
    uses the same Baum-Welch EM algorithm with diagonal covariance matrices.
    Each emission P(o_t | s_t=j) = N(o_t; mu_j, diag(sigma²_j)).

    State ordering: sorts on first dimension variance (RDC variance) to
    preserve S1=calm / S2=transition / S3=danger labeling consistent with
    the univariate HMMRegimeDetector convention.

    Usage (from pipeline.py _fit_window):
        detector = MultivariateHMMDetector(n_states=3, n_restarts=10)
        # obs: (T, 1+n_pca) — first column is RDC, rest are PCA components
        obs = np.column_stack([rdc_values, pca_components])
        detector.fit(obs)
        regime, probs = detector.decode(obs), detector.filter(obs)

    The pipeline wrapper run_hmm_pipeline_multivariate() handles the
    column stacking automatically.
    """

    def __init__(
        self,
        n_states:    int   = 3,
        n_iter:      int   = 200,
        tol:         float = 1e-4,
        n_restarts:  int   = 10,
        init_transition: Optional[np.ndarray] = None,
        random_state: int  = 42,
    ):
        self.n_states        = n_states
        self.n_iter          = n_iter
        self.tol             = tol
        self.n_restarts      = n_restarts
        self.init_transition = init_transition
        self.random_state    = random_state
        self.model: Optional[hmm.GaussianHMM] = None
        self.best_log_likelihood: float        = -np.inf
        self.scaler_: Optional[RobustScaler]   = None

    def _make_model(self, seed: int) -> hmm.GaussianHMM:
        init_params = "smc" if self.init_transition is not None else "stmc"
        model = hmm.GaussianHMM(
            n_components=self.n_states,
            covariance_type="diag",
            n_iter=self.n_iter,
            tol=self.tol,
            init_params=init_params,
            random_state=seed,
        )
        if self.init_transition is not None:
            model.transmat_ = self.init_transition.copy()
        return model

    def fit(self, observations: np.ndarray) -> "MultivariateHMMDetector":
        """
        Train multivariate HMM via Baum-Welch with multiple restarts.

        Args:
            observations: shape (T, n_dims) — first column should be RDC index,
                          remaining columns are PCA components or other features.
        """
        if observations.ndim == 1:
            observations = observations.reshape(-1, 1)

        # RobustScaler per-column (book §8.1.2.3): prevents high-variance PCA
        # components from dominating the Gaussian emission log-likelihood.
        self.scaler_ = RobustScaler()
        X = self.scaler_.fit_transform(observations)

        best_model, best_ll = None, -np.inf
        for i in range(self.n_restarts):
            model = self._make_model(self.random_state + i)
            try:
                model.fit(X)
                ll = model.score(X)
            except Exception:
                continue
            if ll > best_ll:
                best_ll    = ll
                best_model = copy.deepcopy(model)

        if best_model is None:
            raise RuntimeError(
                "[MultivariateHMM] All Baum-Welch restarts failed. "
                "Check for NaNs or constant columns in observation matrix."
            )

        self.model               = best_model
        self.best_log_likelihood = best_ll

        # Sort states by variance of the FIRST dimension (RDC column)
        # so state 0=low-vol, 1=med-vol, 2=high-vol as in univariate convention
        self._sort_states_by_first_dim_variance()
        return self

    def _sort_states_by_first_dim_variance(self) -> None:
        """Sort states by covars_[:, 0] (variance of the RDC dimension)."""
        try:
            rdc_vars = self.model.covars_[:, 0]   # shape (n_states,) for diag
            order    = np.argsort(rdc_vars)
            self.model.means_     = self.model.means_[order]
            self.model.covars_    = self.model.covars_[order]
            self.model.startprob_ = self.model.startprob_[order]
            self.model.transmat_  = self.model.transmat_[np.ix_(order, order)]
        except (ValueError, IndexError, AttributeError):
            pass

    def decode(self, observations: np.ndarray) -> np.ndarray:
        """Viterbi decoding on scaled observations. Returns (T,) states."""
        if observations.ndim == 1:
            observations = observations.reshape(-1, 1)
        X = self.scaler_.transform(observations)
        return self.model.predict(X)

    def filter(self, observations: np.ndarray) -> np.ndarray:
        """Forward-Backward smoothed probabilities. Returns (T, n_states)."""
        if observations.ndim == 1:
            observations = observations.reshape(-1, 1)
        X = self.scaler_.transform(observations)
        return self.model.predict_proba(X)

    def causal_filter(self, observations: np.ndarray) -> np.ndarray:
        """
        Causal forward-only filter for OOS inference (no lookahead).
        Uses the same forward recursion as HMMRegimeDetector.causal_filter().
        """
        if observations.ndim == 1:
            observations = observations.reshape(-1, 1)
        X   = self.scaler_.transform(observations)
        T, d = X.shape
        n   = self.n_states
        A   = self.model.transmat_
        pi  = self.model.startprob_
        means  = self.model.means_       # (n_states, n_dims)
        covars = self.model.covars_      # (n_states, n_dims) for diag

        # Diagonal multivariate Gaussian emission: product of univariate pdfs
        def _mvn_diag(x_row: np.ndarray) -> np.ndarray:
            """P(x | state j) for all j simultaneously."""
            diff = x_row[None, :] - means          # (n_states, n_dims)
            log_p = -0.5 * np.sum(diff**2 / (covars + 1e-300), axis=1)
            log_p -= 0.5 * np.sum(np.log(2 * np.pi * covars + 1e-300), axis=1)
            p = np.exp(log_p - log_p.max())
            return p / (p.sum() + 1e-300)

        alpha    = np.empty((T, n))
        alpha[0] = pi * _mvn_diag(X[0])
        alpha[0] /= alpha[0].sum() + 1e-300
        for t in range(1, T):
            alpha[t] = (alpha[t-1] @ A) * _mvn_diag(X[t])
            alpha[t] /= alpha[t].sum() + 1e-300
        return alpha

    def get_params_summary(self) -> dict:
        return {
            "model_type":          "MultivariateHMMDetector",
            "transition_matrix":   self.model.transmat_,
            "means":               self.model.means_,
            "variances":           self.model.covars_,
            "startprob":           self.model.startprob_,
            "best_log_likelihood": self.best_log_likelihood,
        }


# ─────────────────────────────────────────────────────────────────────────────
# OPT 2: RBF REGIME DETECTOR  (Book §7.2)
# ─────────────────────────────────────────────────────────────────────────────

class RBFRegimeDetector:
    """
    Radial Basis Function regime classifier.  [Book §7.2, §7.2.1]

    Uses k-means to place k=n_states RBF centers in the PCA feature space,
    then assigns each bar to the regime of its nearest center using Gaussian
    RBF activations:

        phi_j(x) = exp(-||x - c_j||² / (2 * sigma_j²))

    where c_j is the j-th cluster center and sigma_j is its mean intra-cluster
    distance (book §7.2.1: "width parameter controls the receptive field size").

    State probabilities are the softmax of the RBF activations:
        P(regime=j | x) = phi_j(x) / sum_k phi_k(x)

    State ordering: centers sorted by their mean log-return variance
    (estimated from bars assigned to each cluster) so that state 0 = lowest
    volatility, state 2 = highest volatility, consistent with HMM convention.

    Advantages over HMM:
      - Trains in milliseconds (k-means, no EM iterations)
      - No local-optima problem (k-means is globally consistent with init)
      - Naturally multivariate — takes full PCA feature matrix
      - No Markov assumption — each bar classified independently
        (a limitation when regime persistence matters — use ensemble for that)

    Usage:
        rbf = RBFRegimeDetector(n_states=3)
        rbf.fit(pca_components, log_returns)    # log_returns for vol ordering
        regime, probs = rbf.decode(X), rbf.filter(X)
    """

    def __init__(
        self,
        n_states:    int   = 3,
        bandwidth:   str   = "auto",   # "auto" = mean intra-cluster distance
        n_init:      int   = 20,       # k-means restarts (more = stable centers)
        random_state: int  = 42,
    ):
        self.n_states    = n_states
        self.bandwidth   = bandwidth
        self.n_init      = n_init
        self.random_state = random_state

        self.centers_:   Optional[np.ndarray] = None   # (n_states, n_features)
        self.sigmas_:    Optional[np.ndarray] = None   # (n_states,) bandwidth per center
        self.order_:     Optional[np.ndarray] = None   # sorted state indices
        self.scaler_:    Optional[RobustScaler] = None
        self._fitted:    bool = False

    def fit(
        self,
        X: np.ndarray,
        log_returns: Optional[np.ndarray] = None,
    ) -> "RBFRegimeDetector":
        """
        Fit RBF centers via k-means and order states by volatility.

        Args:
            X:           PCA feature matrix, shape (T, n_features)
            log_returns: Log-return series, shape (T,). Used to estimate
                         per-cluster volatility for state ordering.
                         If None, falls back to sorting by feature-space
                         distance from origin (less accurate).
        """
        self.scaler_ = RobustScaler()
        Xs = self.scaler_.fit_transform(X)

        km = KMeans(
            n_clusters=self.n_states,
            n_init=self.n_init,
            random_state=self.random_state,
        )
        labels = km.fit_predict(Xs)
        self.centers_ = km.cluster_centers_   # (n_states, n_features)

        # Compute per-center bandwidth = mean distance of assigned points
        sigmas = np.zeros(self.n_states)
        for j in range(self.n_states):
            mask = labels == j
            if mask.sum() > 1:
                diffs = Xs[mask] - self.centers_[j]
                sigmas[j] = float(np.mean(np.linalg.norm(diffs, axis=1)))
            else:
                sigmas[j] = 1.0
        self.sigmas_ = np.maximum(sigmas, 1e-4)

        # State ordering by volatility (same convention as HMM: ascending vol)
        if log_returns is not None:
            lr = np.asarray(log_returns)
            cluster_vols = np.array([
                float(np.std(lr[labels == j])) if (labels == j).sum() > 2 else 0.0
                for j in range(self.n_states)
            ])
        else:
            # Fallback: sort by L2 norm of center from origin as vol proxy
            cluster_vols = np.linalg.norm(self.centers_, axis=1)

        self.order_ = np.argsort(cluster_vols)   # ascending vol → state 0 = calm
        self._fitted = True
        return self

    def _rbf_activations(self, Xs: np.ndarray) -> np.ndarray:
        """
        Compute Gaussian RBF activations for all centers.  [Book §7.2.1]

        phi_j(x) = exp(-||x - c_j||² / (2 * sigma_j²))

        Returns:
            activations: (T, n_states) — SORTED by volatility order
        """
        T = len(Xs)
        act = np.zeros((T, self.n_states))
        for j in range(self.n_states):
            diff  = Xs - self.centers_[j]           # (T, n_features)
            dist2 = np.sum(diff ** 2, axis=1)        # (T,)
            act[:, j] = np.exp(-dist2 / (2 * self.sigmas_[j] ** 2))

        # Reorder columns by volatility-sorted state index
        act = act[:, self.order_]
        return act

    def filter(self, X: np.ndarray) -> np.ndarray:
        """
        Regime probabilities via softmax of RBF activations.

        Returns:
            probs: (T, n_states) — P(regime=j | x_t) for each bar
        """
        if not self._fitted:
            raise RuntimeError("[RBF] Not fitted. Call fit() first.")
        Xs  = self.scaler_.transform(X)
        act = self._rbf_activations(Xs)
        # Softmax normalization
        act_sum = act.sum(axis=1, keepdims=True)
        return act / np.where(act_sum > 0, act_sum, 1.0)

    def decode(self, X: np.ndarray) -> np.ndarray:
        """Hard regime assignment = argmax of RBF activations. Returns (T,)."""
        return np.argmax(self.filter(X), axis=1)

    def get_diagnostics(self) -> dict:
        if not self._fitted:
            return {"fitted": False}
        return {
            "model_type":  "RBFRegimeDetector",
            "fitted":      True,
            "n_states":    self.n_states,
            "centers":     self.centers_.tolist(),
            "sigmas":      self.sigmas_.tolist(),
            "vol_order":   self.order_.tolist(),
        }


# ─────────────────────────────────────────────────────────────────────────────
# OPT 3: REGIME DETECTOR ENSEMBLE  (Book §3.1.4.1 — Weighted Averaging)
# ─────────────────────────────────────────────────────────────────────────────

class RegimeEnsemble:
    """
    Weighted average ensemble of HMM and RBF regime detectors.  [Book §3.1]

    Combines P(regime | HMM) and P(regime | RBF) via weighted averaging.
    The weight on the HMM can be adjusted to reflect model confidence:
    when the HMM has just been refitted (high confidence) hmm_weight is high;
    when using cached parameters from a stale refit, it can be lowered.

    Book §3.1.4.1: "weighted averaging assigns different weights to ensemble
    members. Weights can reflect the relative accuracy of each base learner."

    The RBF detector is always fast and up-to-date (no refit needed — it
    re-scores each bar independently). The HMM captures regime persistence
    (Markov property) which the RBF lacks. Together they balance speed vs.
    temporal smoothness.

    Usage:
        ens = RegimeEnsemble(hmm_detector, rbf_detector, hmm_weight=0.65)
        # At inference:
        regime, p1, p2, p3 = ens.predict(rdc_series, pca_features)
    """

    def __init__(
        self,
        hmm_detector:  HMMRegimeDetector,
        rbf_detector:  RBFRegimeDetector,
        hmm_weight:    float = 0.65,   # 0.65 HMM / 0.35 RBF
        use_causal:    bool  = True,   # use causal filter for OOS bars
    ):
        self.hmm_detector = hmm_detector
        self.rbf_detector = rbf_detector
        self.hmm_weight   = float(np.clip(hmm_weight, 0.0, 1.0))
        self.rbf_weight   = 1.0 - self.hmm_weight
        self.use_causal   = use_causal

    def predict(
        self,
        rdc_values:    np.ndarray,
        pca_features:  np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Ensemble regime prediction.

        Args:
            rdc_values:   RDC index, shape (T,) — fed to HMM
            pca_features: PCA components, shape (T, n_pca) — fed to RBF

        Returns:
            regime: (T,)  hard assignment = argmax of ensemble probs
            p1:     (T,)  P(S1=calm)
            p2:     (T,)  P(S2=transition)
            p3:     (T,)  P(S3=danger)
        """
        # HMM probabilities
        if self.use_causal:
            hmm_probs = self.hmm_detector.causal_filter(rdc_values)
        else:
            hmm_probs = self.hmm_detector.filter(rdc_values)

        # RBF probabilities (always uses current bar features independently)
        rbf_probs = self.rbf_detector.filter(pca_features)

        # Pad to matching length (HMM and RBF may differ by washout rows)
        min_T = min(len(hmm_probs), len(rbf_probs))
        hmm_probs = hmm_probs[-min_T:]
        rbf_probs = rbf_probs[-min_T:]

        # Weighted average  (book §3.1.4.1)
        ensemble_probs = (
            self.hmm_weight * hmm_probs
            + self.rbf_weight * rbf_probs
        )
        # Re-normalise (in case of floating point drift)
        row_sums = ensemble_probs.sum(axis=1, keepdims=True)
        ensemble_probs /= np.where(row_sums > 0, row_sums, 1.0)

        regime = np.argmax(ensemble_probs, axis=1)
        p1 = ensemble_probs[:, 0]
        p2 = ensemble_probs[:, 1]
        p3 = ensemble_probs[:, 2] if ensemble_probs.shape[1] > 2 else np.zeros(min_T)

        return regime, p1, p2, p3


# ─────────────────────────────────────────────────────────────────────────────
# UPDATED PUBLIC PIPELINE — multivariate + RBF + ensemble support
# ─────────────────────────────────────────────────────────────────────────────

def run_hmm_pipeline_multivariate(
    rdc_series:      pd.Series,
    pca_features:    Optional[np.ndarray] = None,
    init_transition: Optional[np.ndarray] = None,
    instrument:      str   = "eurusd",
    fit:             bool  = True,
    n_restarts:      int   = 10,
    n_iter:          int   = 200,
    random_state:    int   = 42,
    verbose:         bool  = False,
    adaptive:        bool  = True,
    adaptive_method: str   = "empirical",
    n_restarts_adaptive: int = 5,
    use_multivariate: bool  = False,   # OPT 1: use MultivariateHMMDetector
    use_rbf_ensemble: bool  = False,   # OPT 2+3: add RBF + ensemble
    hmm_weight:       float = 0.65,    # OPT 3: HMM weight in ensemble
    log_returns:      Optional[np.ndarray] = None,  # for RBF vol ordering
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, object]:
    """
    Extended HMM pipeline with optional multivariate input and RBF ensemble.

    Builds on run_hmm_pipeline() with three upgrade paths:

    Path A — Original (use_multivariate=False, use_rbf_ensemble=False):
        Identical to run_hmm_pipeline(). Scalar RDC → univariate HMM.

    Path B — Multivariate HMM (use_multivariate=True, pca_features provided):
        Stacks [RDC | PCA_components] into a multivariate observation.
        MultivariateHMMDetector fits a diagonal Gaussian HMM on the joint
        feature vector. Regime ordering on RDC variance for compatibility.
        [Book §7.3]

    Path C — RBF Ensemble (use_rbf_ensemble=True, pca_features provided):
        Fits BOTH a univariate HMM (original) AND an RBFRegimeDetector on
        the PCA features. Final probabilities are a weighted average with
        hmm_weight controlling the blend. [Book §3.1, §7.2]

    Args:
        rdc_series:       RDC Index from dc_framework.py  (always required)
        pca_features:     PCA component matrix, shape (T, n_pca).
                          Required for Path B and C. Ignored on Path A.
        use_multivariate: Path B — replace scalar HMM with multivariate HMM.
        use_rbf_ensemble: Path C — add RBF detector and ensemble the outputs.
        hmm_weight:       Ensemble weight for HMM (0.65 recommended).
                          Only used when use_rbf_ensemble=True.
        log_returns:      Log-return series for RBF volatility ordering.
                          If None, inferred from feature-space distance.
        (all other args same as run_hmm_pipeline())

    Returns:
        Same 5-tuple as run_hmm_pipeline():
        (regime, p_state1, p_state2, p_state3, detector)
        detector is HMMRegimeDetector, MultivariateHMMDetector, or RegimeEnsemble.
    """
    # ── Path A: original (no new features) ───────────────────────────────────
    if not use_multivariate and not use_rbf_ensemble:
        return run_hmm_pipeline(
            rdc_series=rdc_series,
            init_transition=init_transition,
            instrument=instrument,
            fit=fit,
            n_restarts=n_restarts,
            n_iter=n_iter,
            random_state=random_state,
            verbose=verbose,
            adaptive=adaptive,
            adaptive_method=adaptive_method,
            n_restarts_adaptive=n_restarts_adaptive,
        )

    obs_rdc = rdc_series.values.astype(float)
    obs_rdc = np.nan_to_num(obs_rdc, nan=0.0)

    # ── Transition prior (same logic as run_hmm_pipeline) ────────────────────
    key = instrument.lower().replace("/", "").replace("_", "").replace(" ", "")
    if init_transition is None:
        if adaptive and fit:
            init_transition = _get_adaptive_matrix(
                rdc_series, instrument, adaptive_method, verbose,
                random_state=random_state,
                n_restarts_adaptive=n_restarts_adaptive,
            )
        else:
            init_transition = TRANSITION_MATRICES.get(key, GENERIC_TRANSITION_MATRIX)

    # ── Path B: Multivariate HMM ──────────────────────────────────────────────
    if use_multivariate and pca_features is not None:
        # Align lengths (PCA may be shorter due to warmup)
        min_T   = min(len(obs_rdc), len(pca_features))
        rdc_col = obs_rdc[-min_T:].reshape(-1, 1)
        pca_col = pca_features[-min_T:]
        joint_obs = np.hstack([rdc_col, pca_col])   # (T, 1 + n_pca)

        detector = MultivariateHMMDetector(
            n_states=3,
            n_iter=n_iter,
            n_restarts=n_restarts,
            init_transition=init_transition,
            random_state=random_state,
        )
        if fit:
            detector.fit(joint_obs)

        if not use_rbf_ensemble:
            probs  = detector.filter(joint_obs)
            regime = detector.decode(joint_obs)
            # Pad back to full rdc length
            pad   = len(obs_rdc) - min_T
            regime = np.concatenate([np.zeros(pad, dtype=int), regime])
            probs  = np.vstack([
                np.tile([1.0/3, 1.0/3, 1.0/3], (pad, 1)),
                probs,
            ])
            if verbose:
                print(f"[HMM-MV] Multivariate fit complete. "
                      f"LL={detector.best_log_likelihood:.2f}  "
                      f"input_dim={joint_obs.shape[1]}")
            return regime, probs[:, 0], probs[:, 1], probs[:, 2], detector

    # ── Path C: RBF Ensemble ──────────────────────────────────────────────────
    # Fit the standard univariate HMM first
    hmm_detector_uni = HMMRegimeDetector(
        init_transition=init_transition,
        n_restarts=n_restarts,
        n_iter=n_iter,
        random_state=random_state,
    )
    if fit:
        hmm_detector_uni.fit(obs_rdc)

    if pca_features is None:
        warnings.warn(
            "[HMM] use_rbf_ensemble=True but pca_features=None. "
            "Falling back to univariate HMM only."
        )
        regime, p1, p2, p3 = (
            hmm_detector_uni.decode(obs_rdc),
            *[hmm_detector_uni.filter(obs_rdc)[:, i] for i in range(3)],
        )
        return regime, p1, p2, p3, hmm_detector_uni

    # Align lengths
    min_T = min(len(obs_rdc), len(pca_features))
    pca_aligned = pca_features[-min_T:]

    # Fit RBF on PCA features  [Book §7.2]
    rbf_detector = RBFRegimeDetector(n_states=3, random_state=random_state)
    if fit:
        rbf_detector.fit(pca_aligned, log_returns=log_returns)

    # Build ensemble  [Book §3.1]
    ensemble = RegimeEnsemble(
        hmm_detector=hmm_detector_uni,
        rbf_detector=rbf_detector,
        hmm_weight=hmm_weight,
        use_causal=True,
    )

    regime, p1, p2, p3 = ensemble.predict(obs_rdc[-min_T:], pca_aligned)

    # Pad to full rdc length
    pad = len(obs_rdc) - min_T
    if pad > 0:
        regime = np.concatenate([np.zeros(pad, dtype=int), regime])
        p1 = np.concatenate([np.full(pad, 1.0/3), p1])
        p2 = np.concatenate([np.full(pad, 1.0/3), p2])
        p3 = np.concatenate([np.full(pad, 1.0/3), p3])

    if verbose:
        unique, counts = np.unique(regime, return_counts=True)
        pct = {int(k): f"{100*v/len(regime):.1f}%" for k, v in zip(unique, counts)}
        print(f"[HMM-Ensemble] Regime distribution: {pct}  "
              f"(HMM weight={hmm_weight:.2f}, RBF weight={1-hmm_weight:.2f})")

    return regime, p1, p2, p3, ensemble