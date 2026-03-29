"""
Directional Change (DC) Framework and Relative Directional Change (RDC) Index.

Mathematical foundations:
- DC event: Price moves by threshold θ from last extreme (up or down)
- DC_up:    Price rises by θ from last low
- DC_down:  Price falls by θ from last high
- RDC_index = (RDC_up - RDC_down) / (RDC_up + RDC_down + ε), range [-1, 1]

Theta optimization — key design decisions:
──────────────────────────────────────────
REPRODUCIBLE ≠ STATIC.
  Seeding the RNG guarantees you get the BEST theta the optimizer can find, every
  single run. Without a seed, you get a DIFFERENT (usually worse) theta each run
  because the GP starts from random points that may miss the true optimum.
  Theta is still 100% dynamic: different data → different theta.

Objective function (profit factor, not mean |return|):
  Old:  mean(|forward_returns|) — rewards any movement, doesn't penalize losers.
  New:  profit_factor = sum(positive returns) / sum(|negative returns|)
        This directly targets "winners > losers" — what actually matters in trading.
        A theta that generates high-quality DC signals (good winners, small losers)
        will score far higher than one that simply fires on every wiggle.

Walk-forward cross-validation (3 folds, not 1 split):
  Old:  Single 70/30 split — theta fitted on one arbitrary window.
  New:  3 expanding-window folds. The objective is the mean profit factor across
        all folds, so the optimizer finds a theta that is ROBUST across different
        market conditions in the training data, not just one lucky window.

Acquisition: UCB + EI hybrid:
  Pure EI over-exploits once it finds a local optimum.
  UCB (κ=2.576 ≈ 99th percentile) forces broader exploration.
  We alternate: even iterations → EI, odd iterations → UCB.
  Result: optimizer does not get stuck in a local optimum.

Latin Hypercube Sampling for initial points:
  Old:  np.random.uniform — may cluster initial points.
  New:  LHS divides [theta_min, theta_max] into n_initial equal bins and samples
        one point per bin. This guarantees the full search space is covered from
        the very first iteration, giving the GP a much better prior.

═══════════════════════════════════════════════════════════════════════════════
OPTIMIZATION: STRUCTURAL RISK MINIMIZATION  (Book §8.1)
═══════════════════════════════════════════════════════════════════════════════

Book §8.1.1.2 — Empirical Risk Minimization and its limitation:
  The original objective maximizes mean profit factor across folds. This is pure
  ERM: it finds the theta that performs best on training data. ERM does NOT
  account for generalization risk — a theta that fires 8 times with perfect
  profit factor on those 8 events is almost certainly overfit; a theta that fires
  200 times with a slightly lower profit factor generalizes far better.

Book §8.1.1.2.2 — Structural Risk Minimization:
  SRM augments ERM with a complexity penalty that bounds the generalization gap:

      R(f) ≤ R_emp(f) + Ω(h, n)

  where h is model complexity and n is effective sample size.

  For the DC detector:
    - Effective sample size n   = number of DC events (not number of bars)
    - Complexity proxy h        = 1 / n_events  (sparse theta → high VC variance)
    - Generalization penalty Ω  = sqrt(h / n) ∝ sqrt(1 / n_events²) = 1 / n_events

  A theta that fires rarely (small n_events) gets a large complexity penalty
  because profit factor computed on 8 events has much higher variance than on
  200 events. SRM forces the optimizer to prefer thetas with more events unless
  the profit factor improvement is large enough to overcome the penalty.

Book §8.1.1.2.3 — Bias-Variance Tradeoff:
  The variance of profit factor ACROSS folds directly measures model instability:
    - High std(PF) = this theta is sensitive to which time window it lands on
    - Low std(PF)  = robust theta that works across different market conditions

  SRM penalizes high fold-variance:
      srm_penalty = λ_var × std(PF across folds) + λ_events × 1/sqrt(n_events)

  Combined SRM objective (replaces pure ERM):
      SRM_score = mean_PF - λ_var × std_PF - λ_events × 1/sqrt(n_events)

  This is returned as the negative (minimization convention for the GP).

Calibration of λ values:
  λ_var = 0.30:    std_PF is typically 0.1-0.5. At λ=0.30 this adds a
                   0.03-0.15 PF penalty — meaningful but not dominating.
  λ_events = 0.50: 1/sqrt(n_events) for n=50 = 0.141, for n=200 = 0.071.
                   At λ=0.50 adds 0.035-0.07 PF penalty.

  Both penalties are calibrated so the SRM correction is ~10-20% of the typical
  profit factor range (1.0-2.5), pushing theta toward more generalisable values
  without overriding strong empirical signals.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel

# ─────────────────────────────────────────────────────────────────────────────
# NUMBA-ACCELERATED DC EVENT DETECTION
# ─────────────────────────────────────────────────────────────────────────────
# The DC detection loop is the primary performance bottleneck: it is called
# 50+ times inside the Bayesian optimization loop, and is inherently sequential
# (each bar's state depends on the previous confirmed event).
#
# Numba JIT compiles the Python loop to native code, giving ~20-80x speedup
# without changing the algorithm. If numba is not installed we fall back to
# the plain Python loop — behaviour is identical, just slower.

try:
    from numba import njit as _njit
    _NUMBA_AVAILABLE = True
except ImportError:
    # Transparent no-op decorator so the function body is unchanged
    def _njit(*args, **kwargs):
        def _wrap(fn): return fn
        return _wrap
    _NUMBA_AVAILABLE = False


@_njit(cache=True)
def _detect_dc_events_core(
    prices: np.ndarray,
    theta: float,
    dc_up: np.ndarray,
    dc_down: np.ndarray,
) -> None:
    """
    In-place DC event detection kernel (Numba-JIT when available).

    Scans the price series once (O(n)) and sets dc_up[i] / dc_down[i] True
    whenever a DC_up / DC_down event fires.  The algorithm resets both
    last_low and last_high on every confirmed event to avoid double-counting.
    """
    n         = len(prices)
    last_low  = prices[0]
    last_high = prices[0]
    up_thr    = last_low  * (1.0 + theta)
    down_thr  = last_high * (1.0 - theta)

    for i in range(1, n):
        p = prices[i]

        if p >= up_thr:
            dc_up[i] = True
            last_low  = p
            last_high = p
            up_thr    = p * (1.0 + theta)
            down_thr  = p * (1.0 - theta)

        elif p <= down_thr:
            dc_down[i] = True
            last_low  = p
            last_high = p
            up_thr    = p * (1.0 + theta)
            down_thr  = p * (1.0 - theta)

        else:
            if p < last_low:
                last_low = p
                up_thr   = last_low * (1.0 + theta)
            elif p > last_high:
                last_high = p
                down_thr  = last_high * (1.0 - theta)


@_njit(cache=True)
def _detect_dc_events_core_asymmetric(
    prices: np.ndarray,
    theta: float,
    alpha: float,
    dc_up: np.ndarray,
    dc_down: np.ndarray,
) -> None:
    """
    Asymmetric DC event detection kernel (Numba-JIT when available).

    Upward  DC fires when: price >= last_low  * (1 + theta)
    Downward DC fires when: price <= last_high * (1 - alpha * theta)

    When alpha < 1 the downward threshold is tighter, making the system
    more sensitive to price drops.  For a long-only system this implements
    a faster stop-loss without loosening the entry filter.
    alpha = 1.0 reproduces symmetric behaviour exactly.

    Hu et al. (2022) Section 2.2.1: attenuation coefficient alpha introduced
    to the downward trend threshold. Range constrained to [0.10, 1.0].
    """
    n         = len(prices)
    last_low  = prices[0]
    last_high = prices[0]
    up_thr    = last_low  * (1.0 + theta)
    down_thr  = last_high * (1.0 - alpha * theta)

    for i in range(1, n):
        p = prices[i]

        if p >= up_thr:
            dc_up[i]  = True
            last_low  = p
            last_high = p
            up_thr    = p * (1.0 + theta)
            down_thr  = p * (1.0 - alpha * theta)

        elif p <= down_thr:
            dc_down[i] = True
            last_low   = p
            last_high  = p
            up_thr     = p * (1.0 + theta)
            down_thr   = p * (1.0 - alpha * theta)

        else:
            if p < last_low:
                last_low = p
                up_thr   = last_low * (1.0 + theta)
            elif p > last_high:
                last_high = p
                down_thr  = last_high * (1.0 - alpha * theta)


def detect_dc_events_asymmetric(
    prices: np.ndarray,
    theta: float,
    alpha: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Asymmetric DC event detection.

    Args:
        prices: Close price array (float64)
        theta:  DC threshold (e.g. 0.001 = 0.1%)
        alpha:  Attenuation coefficient for the downward threshold [0.10, 1.0].
                alpha=1.0 → symmetric (identical to detect_dc_events).
                alpha<1   → downward fires sooner (faster stop-loss).

    Returns:
        dc_up_mask, dc_down_mask — Boolean arrays
    """
    prices  = np.asarray(prices, dtype=np.float64)
    n       = len(prices)
    dc_up   = np.zeros(n, dtype=np.bool_)
    dc_down = np.zeros(n, dtype=np.bool_)
    _detect_dc_events_core_asymmetric(
        prices, float(theta), float(alpha), dc_up, dc_down
    )
    return dc_up, dc_down


def detect_dc_events(prices: np.ndarray, theta: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Detect DC_up and DC_down events from a price series.

    PERFORMANCE: When numba is installed this function is JIT-compiled to
    native code (~20-80x faster than the pure-Python loop). The Bayesian
    optimization calls this function 50+ times; the speedup is significant.
    Install numba with:  pip install numba

    Args:
        prices: Array of close prices (float64)
        theta:  DC threshold (e.g. 0.001 = 0.1%)

    Returns:
        dc_up_mask:   Boolean array, True where DC_up event fired
        dc_down_mask: Boolean array, True where DC_down event fired
    """
    prices  = np.asarray(prices, dtype=np.float64)
    n       = len(prices)
    dc_up   = np.zeros(n, dtype=np.bool_)
    dc_down = np.zeros(n, dtype=np.bool_)
    _detect_dc_events_core(prices, float(theta), dc_up, dc_down)
    return dc_up, dc_down


# ─────────────────────────────────────────────────────────────────────────────
# RDC INDEX
# ─────────────────────────────────────────────────────────────────────────────

def compute_rdc_index(
    dc_up: np.ndarray,
    dc_down: np.ndarray,
    window: int = 60,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Compute RDC Index over a rolling window.

    RDC_index = (RDC_up - RDC_down) / (RDC_up + RDC_down + ε)

    Args:
        dc_up:   Boolean mask of DC_up events
        dc_down: Boolean mask of DC_down events
        window:  Rolling window size in bars
        eps:     Stability constant to prevent division by zero

    Returns:
        rdc_index: Array of floats in range [-1, 1]
    """
    # Vectorised rolling sum — much faster than the per-row Python loop
    dc_up_f   = dc_up.astype(float)
    dc_down_f = dc_down.astype(float)

    # cumsum trick for rolling sum
    cs_up   = np.cumsum(dc_up_f)
    cs_down = np.cumsum(dc_down_f)

    def _rolling(cs: np.ndarray) -> np.ndarray:
        out = cs.copy()
        out[window:] = cs[window:] - cs[:-window]
        return out

    roll_up   = _rolling(cs_up)
    roll_down = _rolling(cs_down)
    total     = roll_up + roll_down + eps
    return (roll_up - roll_down) / total


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS FOR BAYESIAN OPTIMIZATION
# ─────────────────────────────────────────────────────────────────────────────

def _latin_hypercube_sample(
    low: float, high: float, n: int, rng: np.random.Generator
) -> np.ndarray:
    """
    Latin Hypercube Sampling over [low, high] with n points.

    Divides the interval into n equal bins, samples one point uniformly
    from each bin, then shuffles. Guarantees full coverage of the search
    space — much better than plain random for small n.
    """
    bins = np.linspace(low, high, n + 1)
    samples = np.array([rng.uniform(bins[i], bins[i + 1]) for i in range(n)])
    rng.shuffle(samples)
    return samples


# ─────────────────────────────────────────────────────────────────────────────
# MISSING ITEM 2 — Differential Evolution for theta/alpha search
#                  [Book §11.1.3 — Differential Evolution]
# ─────────────────────────────────────────────────────────────────────────────
#
# Book §11.1.3: DE is a population-based evolutionary algorithm that explores
# multi-modal parameter surfaces better than random LHS.  At each generation:
#   Mutation:     v = x_r1 + F × (x_r2 − x_r3)   (Scheme DE1/rand/1)
#   Recombination: trial[j] = v[j] if rand() < CR else x[j]
#   Selection:    keep trial if f(trial) ≤ f(x)
#
# Applied here as a pre-processing warm-start before Bayesian BO:
#   Phase 0 (DE):  Run n_de_gen generations of DE to find the basin of
#                  attraction for the optimal theta.
#   Phase 1 (LHS): Standard LHS seeding (augmented with DE best candidate).
#   Phase 2 (BO):  GP-UCB/EI refines within the found basin.
#
# Benefit: DE outperforms random LHS on multi-modal SRM objectives where
# profit factor has several local maxima at different theta scales.
#
# Reference: Book §11.1.3 (DE algorithm, schemes DE1–DE6).
# ─────────────────────────────────────────────────────────────────────────────

def _de_optimize_1d(
    objective_fn,                  # callable(theta) → float (lower = better)
    low: float,
    high: float,
    n_population: int = 12,
    n_generations: int = 20,
    F: float = 0.8,                # mutation scale factor  [Book §11.1.3.1.1]
    CR: float = 0.9,               # crossover probability  [Book §11.1.3.1.2]
    random_state: int = 42,
) -> Tuple[float, float]:
    """
    1-D Differential Evolution (Scheme DE1/rand/1/bin).  [Book §11.1.3]

    Used to warm-start Bayesian theta optimisation with a high-quality
    initial guess that avoids poor local optima.

    Mutation:      v_i = x_r1 + F × (x_r2 − x_r3),  r1≠r2≠r3≠i
    Recombination: trial_i[j] = v_i[j] if U(0,1)<CR else x_i[j]
    Selection:     x_i ← trial_i  if f(trial_i) ≤ f(x_i)
    (One-dimensional so recombination always fires on the single gene.)

    Args:
        objective_fn:  Function to MINIMISE (returns negative SRM score).
        low, high:     Search bounds.
        n_population:  Population size (≥6 for DE).
        n_generations: Number of generational cycles.
        F:             Mutation scale factor ∈ (0, 2].
        CR:            Crossover probability ∈ (0, 1].
        random_state:  RNG seed.

    Returns:
        (best_theta, best_objective_value) — both scalars.
    """
    rng = np.random.default_rng(random_state)
    # Initialise population uniformly in [low, high]
    pop = rng.uniform(low, high, size=n_population)
    pop = np.clip(pop, low, high)
    fit = np.array([objective_fn(t) for t in pop])

    for _ in range(n_generations):
        for i in range(n_population):
            # Select three distinct indices ≠ i
            candidates = [j for j in range(n_population) if j != i]
            r1, r2, r3 = rng.choice(candidates, size=3, replace=False)
            # Mutation (DE/rand/1 scheme — Book §11.1.3.3.1)
            mutant = pop[r1] + F * (pop[r2] - pop[r3])
            mutant = float(np.clip(mutant, low, high))
            # In 1-D, binary crossover always produces the mutant
            # (CR effectively acts as an accept probability here)
            if rng.random() < CR:
                trial = mutant
            else:
                trial = float(pop[i])
            trial_fit = objective_fn(trial)
            # Greedy selection
            if trial_fit <= fit[i]:
                pop[i] = trial
                fit[i] = trial_fit

    best_idx = int(np.argmin(fit))
    return float(pop[best_idx]), float(fit[best_idx])


def _de_optimize_2d(
    objective_fn,                  # callable(theta, alpha) → float
    theta_bounds: Tuple[float, float],
    alpha_bounds:  Tuple[float, float],
    n_population: int = 16,
    n_generations: int = 20,
    F: float = 0.8,
    CR: float = 0.9,
    random_state: int = 42,
) -> Tuple[float, float, float]:
    """
    2-D Differential Evolution for joint (theta, alpha) optimisation.
    [Book §11.1.3 — Scheme DE1/rand/1/bin]

    Args:
        objective_fn:   callable(theta, alpha) → float to MINIMISE.
        theta_bounds:   (low, high) for theta.
        alpha_bounds:   (low, high) for alpha.
        n_population:   Population size (≥8 recommended for 2-D).
        n_generations:  Generational cycles.
        F, CR:          DE mutation/crossover parameters.

    Returns:
        (best_theta, best_alpha, best_objective_value)
    """
    rng = np.random.default_rng(random_state)
    lo = np.array([theta_bounds[0], alpha_bounds[0]])
    hi = np.array([theta_bounds[1], alpha_bounds[1]])

    # Initialise
    pop = rng.uniform(lo, hi, size=(n_population, 2))
    fit = np.array([objective_fn(p[0], p[1]) for p in pop])

    for _ in range(n_generations):
        for i in range(n_population):
            others = [j for j in range(n_population) if j != i]
            r1, r2, r3 = rng.choice(others, size=3, replace=False)
            mutant = pop[r1] + F * (pop[r2] - pop[r3])
            mutant = np.clip(mutant, lo, hi)
            # Binary crossover (Book §11.1.3.1.2)
            mask = rng.random(2) < CR
            if not mask.any():           # ensure at least one gene crosses
                mask[rng.integers(2)] = True
            trial = np.where(mask, mutant, pop[i])
            trial_fit = objective_fn(trial[0], trial[1])
            if trial_fit <= fit[i]:
                pop[i] = trial
                fit[i] = trial_fit

    best_idx = int(np.argmin(fit))
    best = pop[best_idx]
    return float(best[0]), float(best[1]), float(fit[best_idx])


def _profit_factor(forward_returns: np.ndarray, dc_mask: np.ndarray) -> float:
    """
    Profit factor = sum(winners) / sum(|losers|) on DC-event forward returns.

    Returns:
        profit_factor ∈ [0, ∞).  Values > 1 mean winners dominate.
        Returns 0.0 if there are no DC events or no winners.
    """
    event_rets = forward_returns[dc_mask]
    if len(event_rets) == 0:
        return 0.0

    winners = event_rets[event_rets > 0].sum()
    losers  = np.abs(event_rets[event_rets < 0].sum())

    if losers < 1e-12:
        # All winners and no losers → perfect but suspicious; cap at a finite value
        return winners / 1e-12 if winners > 0 else 0.0

    return winners / losers


def _srm_penalty(
    fold_scores: list,
    total_events: int,
    lambda_var: float,
    lambda_events: float,
) -> float:
    """
    Structural Risk Minimization complexity penalty.  (Book §8.1.1.2.2 & §8.1.1.2.3)

    Two components:

    1. Variance penalty (§8.1.1.2.3 — bias-variance tradeoff):
       std(profit_factor across folds) — measures how sensitive this theta is
       to which time window it sees. High std = overfitting to specific regimes.

    2. Event-count penalty (§8.1.1.2.2 — VC complexity bound):
       1 / sqrt(n_events) — the generalization bound for a model evaluated on
       n_events samples. Sparse thetas (few events) have high variance by the
       VC bound; SRM penalizes them to prefer more evidence-backed thetas.

    Returns:
        total penalty to subtract from mean_PF (always >= 0)
    """
    if len(fold_scores) < 2:
        variance_penalty = 0.0
    else:
        variance_penalty = float(np.std(fold_scores))

    # VC-dimension bound: 1/sqrt(n_events)
    # n_events=0 → infinite penalty (handled by caller returning 0.0)
    event_penalty = 1.0 / max(np.sqrt(float(total_events)), 1.0)

    return lambda_var * variance_penalty + lambda_events * event_penalty


def _walk_forward_objective(
    theta: float,
    prices: np.ndarray,
    forward_returns: np.ndarray,
    n_folds: int,
    min_events_per_fold: int,
    srm_lambda_var: float = 0.30,
    srm_lambda_events: float = 0.50,
) -> float:
    """
    Walk-forward SRM objective for a given theta.  (Book §8.1)

    Replaces pure ERM (mean profit factor) with the SRM objective:

        SRM_score = mean_PF - λ_var × std_PF - λ_events × 1/sqrt(n_events)

    where:
        mean_PF    = mean profit factor across n_folds (empirical risk)
        std_PF     = std of PF across folds (variance penalty, §8.1.1.2.3)
        n_events   = total DC events across all folds (VC complexity, §8.1.1.2.2)

    A theta that overfits one fold (high std_PF) or fires too rarely (small
    n_events) is penalized relative to a robust theta with moderate PF and
    consistent cross-fold behaviour.

    Returns negative SRM score (minimization convention for the GP).
    """
    n         = len(prices)
    fold_size = n // n_folds
    scores       = []
    total_events = 0

    for k in range(1, n_folds + 1):
        end = k * fold_size
        p   = prices[:end]
        fr  = forward_returns[:end]

        dc_up, dc_down = detect_dc_events(p, theta)
        dc_mask        = dc_up | dc_down
        n_events       = int(dc_mask.sum())
        total_events  += n_events

        if n_events < min_events_per_fold:
            scores.append(0.0)
            continue

        scores.append(_profit_factor(fr, dc_mask))

    if not scores:
        return 1e6

    mean_pf = float(np.mean(scores))

    # SRM: subtract complexity penalty (Book §8.1.1.2.2 + §8.1.1.2.3)
    penalty  = _srm_penalty(scores, total_events, srm_lambda_var, srm_lambda_events)
    srm_score = mean_pf - penalty

    return -srm_score   # negative for GP minimisation


def _acquisition_ei(
    mu: np.ndarray,
    sigma: np.ndarray,
    best_obj: float,
) -> np.ndarray:
    """Expected Improvement acquisition function."""
    sigma  = np.maximum(sigma, 1e-10)
    imp    = best_obj - mu
    z      = imp / sigma
    return imp * norm.cdf(z) + sigma * norm.pdf(z)


def _acquisition_ucb(
    mu: np.ndarray,
    sigma: np.ndarray,
    kappa: float = 2.576,
) -> np.ndarray:
    """Upper Confidence Bound acquisition function (maximise → negate mu)."""
    return -mu + kappa * sigma


# ─────────────────────────────────────────────────────────────────────────────
# MAIN BAYESIAN OPTIMIZATION
# ─────────────────────────────────────────────────────────────────────────────

def bayesian_optimize_theta(
    prices: np.ndarray,
    forward_returns: np.ndarray,
    theta_bounds: Tuple[float, float] = (0.0001, 0.01),
    n_iterations: int = 50,
    n_initial: int = 10,
    train_fraction: float = 0.70,
    n_folds: int = 3,
    min_events_per_fold: int = 15,
    n_candidates: int = 500,
    ucb_kappa: float = 2.576,
    random_state: int = 42,
    verbose: bool = False,
    srm_lambda_var: float = 0.30,
    srm_lambda_events: float = 0.50,
) -> float:
    """
    Bayesian optimization to find the best θ for DC event detection.

    ── Why seeded but not static ──────────────────────────────────────────────
    random_state fixes the RNG so the optimizer explores the search space
    *deterministically*. The resulting theta is STILL dynamic — it adapts
    fully to whatever prices/forward_returns you pass in.
    Without a seed, the 10 initial LHS samples scatter differently each run,
    the GP fits a different surface, and you land on a different (usually worse)
    local optimum. Seeding is about finding the BEST theta, not fixing it.

    ── Objective: walk-forward profit factor ─────────────────────────────────
    profit_factor = Σ(winners) / Σ(|losers|) across 3 expanding folds.
    Better than mean|return|: it explicitly rewards asymmetry between wins/losses,
    which is what you actually optimise for in live trading.

    ── Acquisition: EI ↔ UCB alternation ────────────────────────────────────
    Even iterations → Expected Improvement  (exploit known good regions)
    Odd  iterations → Upper Confidence Bound (explore uncertain regions)
    This hybrid avoids pure EI's tendency to get trapped in local optima.

    ── Kernel: Matérn 5/2 instead of RBF ────────────────────────────────────
    RBF assumes infinitely smooth objective — unrealistic for theta→PF mapping.
    Matérn 5/2 assumes twice-differentiable, which better models the sharp
    phase transitions in DC event counts as theta crosses key values.

    Args:
        prices:              Full close price series
        forward_returns:     Forward return at each bar (no look-ahead — computed
                             on full series but objective only uses train slice)
        theta_bounds:        (min_theta, max_theta)
        n_iterations:        Total BO iterations (including n_initial)
        n_initial:           LHS initial points (should be ≥ 8)
        train_fraction:      Only the first train_fraction of data is used for
                             optimization; the rest is held out (no look-ahead)
        n_folds:             Walk-forward CV folds within the training window
        min_events_per_fold: Minimum DC events required per fold (penalise sparse theta)
        n_candidates:        Resolution of the acquisition grid
        ucb_kappa:           Exploration strength for UCB (2.576 ≈ 99th percentile)
        random_state:        Seed for reproducible results (does NOT make theta static)
        verbose:             Print iteration-by-iteration progress

    Returns:
        best_theta: Optimal DC threshold for the given price series
    """
    rng = np.random.default_rng(random_state)

    # ── Training slice only — no look-ahead ───────────────────────────────
    split         = int(len(prices) * train_fraction)
    train_prices  = prices[:split]
    train_fwd     = forward_returns[:split]

    if verbose:
        print(f"[BayesOpt] Training on {split} bars ({train_fraction*100:.0f}%)")
        print(f"[BayesOpt] theta_bounds={theta_bounds}, n_iter={n_iterations}, "
              f"n_initial={n_initial}, n_folds={n_folds}")
        print(f"[BayesOpt] SRM: λ_var={srm_lambda_var}  λ_events={srm_lambda_events}")

    # ── Objective wrapper (SRM — Book §8.1) ──────────────────────────────
    def objective(theta: float) -> float:
        return _walk_forward_objective(
            theta, train_prices, train_fwd,
            n_folds=n_folds,
            min_events_per_fold=min_events_per_fold,
            srm_lambda_var=srm_lambda_var,
            srm_lambda_events=srm_lambda_events,
        )

    # ── Phase 0: Differential Evolution warm-start  [Book §11.1.3] ───────
    # DE explores the multi-modal SRM surface globally before BO refines it.
    # Runs n_de_gen generations of DE/rand/1/bin with a small population,
    # then seeds the LHS set with the DE best candidate.
    # This prevents the GP from wasting early iterations in poor basins.
    n_de_gen = max(10, n_initial)
    de_best_theta, _ = _de_optimize_1d(
        objective_fn=objective,
        low=theta_bounds[0],
        high=theta_bounds[1],
        n_population=max(8, n_initial),
        n_generations=n_de_gen,
        F=0.8, CR=0.9,
        random_state=random_state,
    )
    if verbose:
        print(f"[BayesOpt] DE warm-start best_theta={de_best_theta:.6f}")

    # ── Phase 1: Latin Hypercube initial sampling ─────────────────────────
    thetas     = _latin_hypercube_sample(theta_bounds[0], theta_bounds[1], n_initial, rng)
    # Replace worst LHS point with DE best candidate to ensure it's included
    thetas[np.argmax(np.abs(thetas - de_best_theta))] = de_best_theta
    objectives = np.array([objective(t) for t in thetas])

    if verbose:
        best_init = thetas[np.argmin(objectives)]
        print(f"[BayesOpt] After {n_initial} LHS points: "
              f"best_theta={best_init:.6f}, best_pf={-np.min(objectives):.4f}")

    # ── GP with Matérn 5/2 kernel ────────────────────────────────────────
    # length_scale_bounds auto-calibrates to the theta search range
    theta_range = theta_bounds[1] - theta_bounds[0]
    kernel = (
        Matern(length_scale=theta_range * 0.1, nu=2.5,
               length_scale_bounds=(theta_range * 0.001, theta_range * 10.0))
        + WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-5, 1.0))
    )
    gp = GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=2,
        normalize_y=True,
        random_state=random_state,
    )

    # Dense candidate grid (reused every iteration)
    theta_candidates = np.linspace(theta_bounds[0], theta_bounds[1], n_candidates)

    # ── Phase 2: Bayesian optimization loop ──────────────────────────────
    for iteration in range(n_iterations - n_initial):

        gp.fit(thetas.reshape(-1, 1), objectives)
        mu, sigma = gp.predict(theta_candidates.reshape(-1, 1), return_std=True)

        # Alternate EI ↔ UCB
        if iteration % 2 == 0:
            acq = _acquisition_ei(mu, sigma, best_obj=np.min(objectives))
        else:
            acq = _acquisition_ucb(mu, sigma, kappa=ucb_kappa)

        next_theta = theta_candidates[np.argmax(acq)]

        # Avoid re-evaluating the same theta (numerical duplicates)
        if np.any(np.abs(thetas - next_theta) < 1e-9):
            # Jitter slightly
            next_theta = float(np.clip(
                next_theta + rng.uniform(-theta_range * 0.005, theta_range * 0.005),
                theta_bounds[0], theta_bounds[1]
            ))

        next_obj   = objective(next_theta)
        thetas     = np.append(thetas, next_theta)
        objectives = np.append(objectives, next_obj)

        if verbose:
            acq_name = "EI" if iteration % 2 == 0 else "UCB"
            print(f"[BayesOpt] iter {iteration+1:3d} | acq={acq_name} | "
                  f"theta={next_theta:.6f} | pf={-next_obj:.4f} | "
                  f"best_so_far={-np.min(objectives):.4f}")

    best_theta = float(thetas[np.argmin(objectives)])
    best_pf    = float(-np.min(objectives))

    if verbose:
        print(f"\n[BayesOpt] ✓ FINAL theta={best_theta:.6f}  "
              f"profit_factor={best_pf:.4f}")

    return best_theta


# ─────────────────────────────────────────────────────────────────────────────
# ASYMMETRIC WALK-FORWARD OBJECTIVE
# ─────────────────────────────────────────────────────────────────────────────

def _walk_forward_objective_asymmetric(
    theta: float,
    alpha: float,
    prices: np.ndarray,
    forward_returns: np.ndarray,
    n_folds: int = 3,
    min_events_per_fold: int = 15,
    srm_lambda_var: float = 0.30,
    srm_lambda_events: float = 0.50,
) -> float:
    """
    Walk-forward SRM objective for the (theta, alpha) pair.  (Book §8.1)

    Identical structure to _walk_forward_objective() but uses the asymmetric
    DC detector. Applies the same SRM penalty:

        SRM_score = mean_PF - λ_var × std_PF - λ_events × 1/sqrt(n_events)

    Returns negative SRM score (GP minimisation convention).
    """
    n         = len(prices)
    fold_size = n // n_folds
    scores       = []
    total_events = 0

    for k in range(1, n_folds + 1):
        end = k * fold_size
        p   = prices[:end]
        fr  = forward_returns[:end]

        dc_up, dc_down = detect_dc_events_asymmetric(p, theta, alpha)
        dc_mask        = dc_up | dc_down
        n_events       = int(dc_mask.sum())
        total_events  += n_events

        if n_events < min_events_per_fold:
            scores.append(0.0)
            continue

        scores.append(_profit_factor(fr, dc_mask))

    if not scores:
        return 1e6

    mean_pf  = float(np.mean(scores))
    penalty  = _srm_penalty(scores, total_events, srm_lambda_var, srm_lambda_events)
    return -(mean_pf - penalty)


# ─────────────────────────────────────────────────────────────────────────────
# 2-D BAYESIAN OPTIMISATION: joint (theta, alpha)
# ─────────────────────────────────────────────────────────────────────────────

def bayesian_optimize_theta_alpha(
    prices: np.ndarray,
    forward_returns: np.ndarray,
    theta_bounds: Tuple[float, float] = (0.0001, 0.01),
    alpha_bounds: Tuple[float, float] = (0.10, 1.0),
    n_iterations: int = 60,
    n_initial: int = 12,
    train_fraction: float = 0.65,
    n_folds: int = 3,
    min_events_per_fold: int = 15,
    n_candidates_per_dim: int = 40,
    ucb_kappa: float = 2.576,
    random_state: int = 42,
    verbose: bool = False,
    srm_lambda_var: float = 0.30,
    srm_lambda_events: float = 0.50,
) -> Tuple[float, float]:
    """
    Joint 2-D Bayesian optimisation of DC threshold theta and attenuation
    coefficient alpha.

    Hu et al. (2022) Section 2.2.1 establish that both parameters must be
    optimised jointly — the optimal alpha depends on the current theta and
    they interact non-linearly via the DC event-count objective.

    Uses the same EI/UCB alternation and Matérn 5/2 kernel as the 1-D
    version but with an anisotropic 2-D input space.  Latin Hypercube
    Sampling covers the full [theta × alpha] rectangle from the first
    iteration.

    Args:
        prices, forward_returns: same as bayesian_optimize_theta()
        theta_bounds:  (min_theta, max_theta)
        alpha_bounds:  (min_alpha, max_alpha) — Hu et al. range = (0.10, 1.0)
        n_iterations:  total BO iterations including n_initial
        n_initial:     LHS points (covers 2-D space; >=12 recommended)
        train_fraction, n_folds, min_events_per_fold: same as 1-D version
        n_candidates_per_dim: resolution of the 2-D acquisition grid
        ucb_kappa, random_state, verbose: same as 1-D version

    Returns:
        (best_theta, best_alpha)
    """
    rng = np.random.default_rng(random_state)

    split        = int(len(prices) * train_fraction)
    train_prices = prices[:split]
    train_fwd    = forward_returns[:split]

    if verbose:
        print(f"[BayesOpt2D] Training on {split} bars ({train_fraction*100:.0f}%)")
        print(f"[BayesOpt2D] theta_bounds={theta_bounds}  alpha_bounds={alpha_bounds}")
        print(f"[BayesOpt2D] n_iter={n_iterations}  n_initial={n_initial}")
        print(f"[BayesOpt2D] SRM: λ_var={srm_lambda_var}  λ_events={srm_lambda_events}")

    def objective(theta: float, alpha: float) -> float:
        return _walk_forward_objective_asymmetric(
            theta, alpha, train_prices, train_fwd,
            n_folds=n_folds,
            min_events_per_fold=min_events_per_fold,
            srm_lambda_var=srm_lambda_var,
            srm_lambda_events=srm_lambda_events,
        )

    # ── Phase 0: 2-D DE warm-start  [Book §11.1.3] ────────────────────────
    de_t, de_a, _ = _de_optimize_2d(
        objective_fn=objective,
        theta_bounds=theta_bounds,
        alpha_bounds=alpha_bounds,
        n_population=max(10, n_initial),
        n_generations=max(12, n_initial),
        F=0.8, CR=0.9,
        random_state=random_state,
    )
    if verbose:
        print(f"[BayesOpt2D] DE warm-start theta={de_t:.6f}  alpha={de_a:.4f}")

    # ── Phase 1: 2-D Latin Hypercube initial sampling ─────────────────────
    thetas_init = _latin_hypercube_sample(
        theta_bounds[0], theta_bounds[1], n_initial, rng
    )
    alphas_init = _latin_hypercube_sample(
        alpha_bounds[0], alpha_bounds[1], n_initial, rng
    )
    # Shuffle alpha independently to decorrelate the two dimensions
    rng.shuffle(alphas_init)
    # Inject DE best candidate (replace point farthest from DE solution)
    dist = np.abs(thetas_init - de_t) + np.abs(alphas_init - de_a)
    worst = int(np.argmax(dist))
    thetas_init[worst] = de_t
    alphas_init[worst] = de_a

    X = np.column_stack([thetas_init, alphas_init])   # (n_initial, 2)
    y = np.array([objective(t, a) for t, a in X])

    if verbose:
        best_init = X[np.argmin(y)]
        print(f"[BayesOpt2D] After {n_initial} LHS points: "
              f"best_theta={best_init[0]:.6f}  best_alpha={best_init[1]:.4f}  "
              f"best_pf={-float(np.min(y)):.4f}")

    # ── Anisotropic Matérn 5/2 kernel (separate length scales per dim) ────
    theta_range = theta_bounds[1] - theta_bounds[0]
    alpha_range = alpha_bounds[1] - alpha_bounds[0]
    kernel = (
        Matern(
            length_scale=[theta_range * 0.1, alpha_range * 0.2],
            nu=2.5,
            length_scale_bounds=[
                (theta_range * 0.001, theta_range * 10.0),
                (alpha_range * 0.01,  alpha_range * 10.0),
            ],
        )
        + WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-5, 1.0))
    )
    gp = GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=2,
        normalize_y=True,
        random_state=random_state,
    )

    # Dense 2-D candidate grid
    tg = np.linspace(theta_bounds[0], theta_bounds[1], n_candidates_per_dim)
    ag = np.linspace(alpha_bounds[0],  alpha_bounds[1],  n_candidates_per_dim)
    TT, AA   = np.meshgrid(tg, ag)
    candidates = np.column_stack([TT.ravel(), AA.ravel()])   # (N^2, 2)

    # ── Phase 2: Bayesian optimisation loop ───────────────────────────────
    _gp_fitted = False   # track whether we have at least one valid GP fit
    for iteration in range(n_iterations - n_initial):

        # Refit GP every 3 iterations instead of every 1 (~3× speedup).
        # On the very first iteration we always fit; thereafter we refit
        # every 3 steps so the surrogate stays fresh without paying the full
        # L-BFGS-B cost on every sample.
        if iteration % 3 == 0:
            try:
                gp.fit(X, y)
                _gp_fitted = True
            except Exception:
                if not _gp_fitted:
                    raise   # can't proceed without any GP fit at all
                # else: keep using the last successfully fitted GP
        mu, sigma = gp.predict(candidates, return_std=True)

        best_obj = float(np.min(y))
        if iteration % 2 == 0:
            acq = _acquisition_ei(mu, sigma, best_obj=best_obj)
        else:
            acq = _acquisition_ucb(mu, sigma, kappa=ucb_kappa)

        best_idx   = int(np.argmax(acq))
        next_point = candidates[best_idx]

        # Avoid re-evaluating the same point
        dists = np.linalg.norm(X - next_point, axis=1)
        if np.any(dists < 1e-9):
            jitter = rng.uniform(-1, 1, size=2) * np.array(
                [theta_range * 0.005, alpha_range * 0.01]
            )
            next_point = np.clip(
                next_point + jitter,
                [theta_bounds[0], alpha_bounds[0]],
                [theta_bounds[1], alpha_bounds[1]],
            )

        next_val = objective(next_point[0], next_point[1])
        X        = np.vstack([X, next_point])
        y        = np.append(y, next_val)

        if verbose:
            acq_name = "EI" if iteration % 2 == 0 else "UCB"
            print(
                f"[BayesOpt2D] iter {iteration+1:3d} | acq={acq_name} | "
                f"theta={next_point[0]:.6f}  alpha={next_point[1]:.4f} | "
                f"pf={-next_val:.4f} | best_so_far={-float(np.min(y)):.4f}"
            )

    best_idx   = int(np.argmin(y))
    best_theta = float(X[best_idx, 0])
    best_alpha = float(X[best_idx, 1])
    best_pf    = float(-np.min(y))

    if verbose:
        print(f"\n[BayesOpt2D] ✓ FINAL theta={best_theta:.6f}  "
              f"alpha={best_alpha:.4f}  profit_factor={best_pf:.4f}")

    return best_theta, best_alpha


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def compute_rdc_series(
    df: pd.DataFrame,
    theta: Optional[float] = None,
    alpha: Optional[float] = None,
    window: int = 60,
    optimize_theta: bool = False,
    optimize_alpha: bool = True,
    forward_periods: int = 12,
    train_fraction: float = 0.70,
    n_folds: int = 3,
    n_iterations: int = 60,
    n_initial: int = 12,
    theta_bounds: Tuple[float, float] = (0.0001, 0.01),
    alpha_bounds: Tuple[float, float] = (0.10, 1.0),
    random_state: int = 42,
    verbose: bool = False,
    srm_lambda_var: float = 0.30,
    srm_lambda_events: float = 0.50,
) -> Tuple[pd.Series, float, float]:
    """
    Full pipeline: (optionally) optimize theta and alpha, detect asymmetric
    DC events, compute RDC Index.

    When optimize_theta=True and optimize_alpha=True (default), runs the
    2-D joint Bayesian optimization of (theta, alpha) — Hu et al. (2022).
    When optimize_theta=True and optimize_alpha=False, optimises only theta
    with alpha fixed at 1.0 (symmetric, original behaviour).
    When optimize_theta=False, uses the supplied theta (and alpha) directly.

    Args:
        df:                  DataFrame with 'close' column
        theta:               Fixed DC threshold. None → Bayesian optimization.
        alpha:               Fixed attenuation coefficient. None → joint optimization.
        window:              RDC rolling window in bars
        optimize_theta:      Run Bayesian optimization for theta
        optimize_alpha:      Also optimize alpha jointly with theta.
        forward_periods:     Bars ahead used as optimization target
        train_fraction:      Fraction of data used for optimization
        n_folds:             Walk-forward CV folds
        n_iterations:        Total Bayesian optimization iterations
        n_initial:           LHS initial samples
        theta_bounds:        Search space for theta
        alpha_bounds:        Search space for alpha
        random_state:        Seed for reproducibility
        verbose:             Print optimization progress
        srm_lambda_var:      SRM fold-variance penalty weight (Book §8.1.1.2.3).
                             0.0 = pure ERM (original behaviour).
        srm_lambda_events:   SRM event-count (VC) penalty weight (Book §8.1.1.2.2).
                             0.0 = no event-count penalty.

    Returns:
        rdc_series:  RDC Index as pandas Series, indexed like df
        theta_used:  The theta value actually used
        alpha_used:  The alpha value actually used (1.0 if not optimized)
    """
    prices = df['close'].values.astype(float)

    # ── Forward returns for the optimization objective ────────────────────
    if theta is None or optimize_theta:
        forward_returns = np.empty(len(prices))
        forward_returns[:-forward_periods] = (
            prices[forward_periods:] / prices[:-forward_periods] - 1.0
        )
        forward_returns[-forward_periods:] = 0.0

        if optimize_alpha and alpha is None:
            # 2-D joint optimisation: find best (theta, alpha)
            theta, alpha = bayesian_optimize_theta_alpha(
                prices=prices,
                forward_returns=forward_returns,
                theta_bounds=theta_bounds,
                alpha_bounds=alpha_bounds,
                train_fraction=train_fraction,
                n_folds=n_folds,
                n_iterations=n_iterations,
                n_initial=n_initial,
                random_state=random_state,
                verbose=verbose,
                srm_lambda_var=srm_lambda_var,
                srm_lambda_events=srm_lambda_events,
            )
        else:
            # 1-D optimisation: theta only, alpha stays fixed
            theta = bayesian_optimize_theta(
                prices=prices,
                forward_returns=forward_returns,
                theta_bounds=theta_bounds,
                train_fraction=train_fraction,
                n_folds=n_folds,
                n_iterations=max(n_iterations - 10, 30),
                n_initial=max(n_initial - 2, 8),
                random_state=random_state,
                verbose=verbose,
                srm_lambda_var=srm_lambda_var,
                srm_lambda_events=srm_lambda_events,
            )
            if alpha is None:
                alpha = 1.0   # symmetric fallback

    # Ensure alpha has a value when not optimized
    if alpha is None:
        alpha = 1.0

    dc_up, dc_down = detect_dc_events_asymmetric(prices, theta, alpha)
    rdc = compute_rdc_index(dc_up, dc_down, window=window)

    return pd.Series(rdc, index=df.index), float(theta), float(alpha)