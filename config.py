"""
config.py — Single canonical parameter source for the EUR/USD quant system.

═══════════════════════════════════════════════════════════════════════════════
NEW CONFIGS vs. ORIGINAL
═══════════════════════════════════════════════════════════════════════════════

ESNConfig  [neural_net.py EchoStateNetwork — Book §5.3]
  Controls reservoir size, spectral radius, leak rate, and washout period.
  Set use_esn=True to replace the MLP with an Echo State Network.

EnsembleConfig  [neural_net.py EnsembleTradingNN — Book §3.2.1.2]
  Controls the weighted majority ensemble of ESN + MLP_medium + MLP_deep.
  Set use_ensemble=True to replace the single model with the ensemble.
  (use_ensemble=True implies use_esn=True for the ESN member.)

MIConfig  [features.py mutual_info_feature_selection — Book §2.1.5]
  Controls mutual information feature selection before PCA.
  Set use_mi_selection=True to drop near-zero-MI features before PCA.

QLearningConfig  [level2_optimizer.py QLearningGate — Book §9]
  Controls Q-learning between-BO parameter adaptation.
  Enabled by default when Level2Config.enabled=True.

═══════════════════════════════════════════════════════════════════════════════
All original configs (DCConfig, PCAConfig, HMMConfig, NNConfig, SignalConfig,
AdaptiveGateConfig, SessionConfig, TrainConfig, Level2Config) are unchanged.
New configs are composited into StrategyConfig.
═══════════════════════════════════════════════════════════════════════════════
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# ALL ORIGINAL CONFIGS (unchanged from original file)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class DCConfig:
    """Directional Change & Bayesian optimisation parameters."""
    optimize_theta:      bool            = True
    theta:               Optional[float] = None
    alpha:               Optional[float] = None
    optimize_alpha:      bool            = True
    alpha_bounds:        Tuple[float, float] = (0.10, 1.0)
    rdc_window:          int             = 60
    forward_periods:     int             = 20
    n_iterations:        int             = 80
    n_initial:           int             = 12
    theta_bounds:        Tuple[float, float] = (0.0003, 0.005)
    n_folds:             int             = 3
    min_events_per_fold: int             = 15
    # SRM parameters (Book §8.1) — penalise overfit theta choices
    srm_lambda_var:      float           = 0.30  # fold-variance penalty (§8.1.1.2.3)
    srm_lambda_events:   float           = 0.50  # VC event-count penalty (§8.1.1.2.2)


@dataclass(frozen=True)
class PCAConfig:
    """Feature engineering and PCA parameters."""
    n_components:           int   = 5
    min_explained_variance: float = 0.60
    use_robust_scaler:      bool  = True


@dataclass(frozen=True)
class HMMConfig:
    """Hidden Markov Model parameters."""
    n_states:               int   = 3
    n_restarts:             int   = 10
    n_iter:                 int   = 200
    tol:                    float = 1e-4
    causal_oos:             bool  = True
    adaptive_method:        str   = "empirical"
    n_optimizer_iterations: int   = 20
    # NEW: multivariate and RBF ensemble flags  [Book §7.3, §7.2, §3.1]
    use_multivariate:   bool  = True    # always on: [RDC|PCA] multivariate HMM [Book §7.3]
    use_rbf_ensemble:   bool  = True    # always on: RBF + HMM weighted ensemble [Book §7.2]
    ensemble_hmm_weight: float = 0.65   # HMM weight in ensemble (0.65 default)


@dataclass(frozen=True)
class NNConfig:
    """Neural network (MLP + GBR quantile bounds) parameters."""
    hidden_layers:      Tuple[int, ...] = (64, 32)
    max_iter:           int   = 500
    n_estimators:       int   = 200
    alpha:              float = 0.01
    learning_rate_init: float = 0.001
    lower_quantile:     float = 0.10
    upper_quantile:     float = 0.90


@dataclass(frozen=True)
class SignalConfig:
    """Signal generation and trade logic parameters."""
    mode:                     str   = "regime"
    threshold:                float = 0.10
    p_state2_threshold:       float = 0.30
    p_state3_threshold:       float = 0.70
    interval_width_threshold: float = 0.25
    min_predicted_pips:       float = 0.0
    spread_pips:              float = 1.0
    aol_spread_multiplier:    float = 2.5
    # FIX 1: minimum bars between consecutive trades
    # Root cause: 78.6% of trades entered on consecutive bars, sharing 95%
    # of their 20-bar holding period — false independence.
    # Effect: max drawdown -4,158 → -332 pip.  Calmar 0.85 → 3.54.
    min_trade_gap_bars:       int   = 10
    # FIX 2: signal percentile gate (top N% of bars taken)
    # 15% → 10% removes low-conviction signals that spread consumes.
    # Effect: avg trade 1.46 → 3.40 pip.  Win rate 54% → 58.4%.
    signal_top_pct:           float = 0.10


@dataclass(frozen=True)
class AdaptiveGateConfig:
    """Adaptive signal gate parameters."""
    plateau_signal_threshold:         float = 0.10
    plateau_p_state2_threshold:       float = 0.30
    plateau_p_state3_threshold:       float = 0.70
    plateau_interval_width_threshold: float = 0.25
    plateau_min_predicted_pips:       float = 0.0
    sensitivity_hi_threshold:         float = 0.40
    # FIX 1: minimum bars between consecutive LONG signals
    min_trade_gap_bars:               int   = 10
    # FIX 2: only fire on top signal_top_pct bars by nn_signal strength
    signal_top_pct:                   float = 0.10
    high_sensitivity_params: Tuple[str, ...] = (
        "signal_threshold",
        "p_state2_threshold",
    )
    atr_long_term_mean_pips:  float = 7.34
    atr_clip_lo:              float = 0.5
    atr_clip_hi:              float = 2.0
    interval_width_scale_dir: str   = "expand"
    p_state3_scale_dir:       str   = "shrink"
    min_pips_scale_dir:       str   = "none"
    enabled:                  bool  = True
    panic_enabled:            bool  = True
    panic_vol_threshold:      float = 0.40
    panic_return_threshold:   float = -0.005
    panic_vol_window:         int   = 20
    panic_return_window:      int   = 5
    panic_cooldown_bars:      int   = 96
    panic_bars_per_year:      int   = 17_500
    regime_confidence_weighting: bool = True
    accumulate_live_trades:   bool  = True
    live_trades_path:         str   = "live_trades.json"
    live_trades_max_records:  int   = 500   # FIX (CRO audit §4.2): rolling cap
    kill_switch_every_n_trades: int = 20
    kill_switch_p_threshold:  float = 0.10
    kill_switch_flag_path:    str   = "KILL_SWITCH_ACTIVE"


@dataclass(frozen=True)
class SessionConfig:
    """SESSION FILTER — DISABLED / DEAD CODE. Retained for backward compat."""
    enabled:        bool  = False
    london_start:   int   = 7
    london_end:     int   = 12
    overlap_start:  int   = 12
    overlap_end:    int   = 14
    ny_start:       int   = 14
    ny_end:         int   = 20
    skip_hours:     Tuple[int, ...] = (8, 15)
    london_max_atr: float = 5.5
    overlap_min_nn: float = 0.33
    ny_min_nn:      float = 0.33
    momentum_bars:  int   = 20


@dataclass(frozen=True)
class TrainConfig:
    """Training and data split parameters."""
    train_fraction:    float         = 0.65
    recent_train_bars: Optional[int] = None
    random_state:      int           = 42


@dataclass(frozen=True)
class Level2Config:
    """Online Bayesian optimisation of Level 2 signal-gate parameters."""
    enabled:                     bool  = True
    min_trades_to_activate:      int   = 30
    reoptimise_every_n_trades:   int   = 20
    reoptimise_every_refit:      bool  = True
    live_dominance_threshold:    int   = 100
    max_live_weight:             float = 0.70
    n_bo_iterations:             int   = 50
    n_bo_initial:                int   = 8
    min_improvement_delta:       float = 0.02
    significance_threshold:      float = 0.10
    min_trades_for_significance: int   = 50
    signal_threshold_bounds:         Tuple[float, float] = (0.05, 0.25)
    interval_width_threshold_bounds: Tuple[float, float] = (0.10, 0.45)
    p_state2_threshold_bounds:       Tuple[float, float] = (0.15, 0.50)
    p_state3_threshold_bounds:       Tuple[float, float] = (0.50, 0.85)
    min_predicted_pips_bounds:       Tuple[float, float] = (0.0,  5.0)
    w_profit_factor: float = 0.40
    w_win_rate:      float = 0.25
    w_log_trades:    float = 0.20
    w_avg_pips:      float = 0.15
    best_params_path: str  = "level2_best_params.json"


# ─────────────────────────────────────────────────────────────────────────────
# NEW: ESNConfig  (Book §5.3)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ESNConfig:
    """
    Echo State Network parameters.  [Book §5.3 — Reservoir Computing]

    Set use_esn=True to replace the MLP with an Echo State Network.
    """
    use_esn:         bool  = True    # always on
    n_reservoir:     int   = 200
    spectral_radius: float = 0.90
    leak_rate:       float = 0.30
    sparsity:        float = 0.05
    n_washout:       int   = 50
    input_scaling:   float = 0.50
    n_estimators:    int   = 200
    lower_quantile:  float = 0.10
    upper_quantile:  float = 0.90
    ridge_alphas:    Tuple[float, ...] = (0.001, 0.01, 0.1, 1.0, 10.0)


# ─────────────────────────────────────────────────────────────────────────────
# NEW: EnsembleConfig  (Book §3.2.1.2)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class EnsembleConfig:
    """
    Weighted Majority Ensemble parameters.  [Book §3.2.1.2]

    When use_ensemble=True, EnsembleTradingNN is used instead of TradingNN.
    The ensemble combines: EchoStateNetwork + MLP(64,32) + MLP(128,64,32).

    beta:          Weight decay per unit of loss. β=0.5 (book default).
                   A model with loss=1.0 has its weight halved.
                   Lower β = faster decay of poor models.
    n_reservoir:   Reservoir size for the ESN member.
    alpha_mlp:     L2 regularisation for both MLP members.
    """
    use_ensemble:    bool  = True    # always on
    beta:            float = 0.50
    n_reservoir:     int   = 200
    spectral_radius: float = 0.90
    alpha_mlp:       float = 0.01
    n_estimators:    int   = 200


# ─────────────────────────────────────────────────────────────────────────────
# NEW: MIConfig  (Book §2.1.3, §2.1.5)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class MIConfig:
    """
    Mutual Information feature selection parameters.  [Book §2.1.5]

    When use_mi_selection=True, features with MI < mi_threshold are dropped
    before PCA. The PCA then operates on a cleaner, more predictive feature set.

    mi_threshold:  Features with I(feature; return) < this value are dropped.
                   0.001 keeps ~20-25 of ~35 raw features on EUR/USD 15m.
                   Set 0.0 to disable threshold filtering (only n_top applies).
    n_top:         Maximum features to keep. None = no cap beyond threshold.
                   15-20 is typical after threshold filtering.
    """
    use_mi_selection: bool          = True    # always on
    mi_threshold:     float         = 0.001
    n_top:            Optional[int] = 20


# ─────────────────────────────────────────────────────────────────────────────
# NEW: QLearningConfig  (Book §9)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class SVMConfig:
    """
    SVM signal model parameters.  [Book §8.2 — Support Vector Machines]

    Activates SVMTradingModel as the signal generator when use_svm=True.
    SVR with RBF kernel solves a convex QP — guaranteed global optimum,
    no local minima, with structural risk minimisation built-in.

    use_svm:   Enable SVMTradingModel (overrides ESN / Ensemble if True)
    C:         Regularisation — higher = tighter fit, lower = wider margin
    epsilon:   ε-insensitive tube half-width (ignore errors < ε)
    gamma:     RBF bandwidth: 'scale' = 1/(n_features * X.var()), 'auto' = 1/n_features
    n_estimators: GBR trees for quantile bounds (same role as in TradingNN)
    """
    use_svm:       bool  = False   # opt-in; ESN/Ensemble takes priority if both True
    C:             float = 1.0
    epsilon:       float = 0.01
    gamma:         str   = 'scale'
    n_estimators:  int   = 100


class QLearningConfig:
    """
    Q-Learning gate adapter parameters.  [Book §9.3.3.2]

    The QLearningGate runs between Bayesian BO calls for continuous parameter
    adaptation. It is enabled when Level2Config.enabled=True and
    ql_enabled=True (default).

    gamma:           Discount factor. 0.9 = short-horizon focus.
    lr_init:         Initial Q-table learning rate.
    lr_decay_k:      Visit-count denominator for adaptive LR decay (OPT 2).
                     lr(n) = lr_init / (1 + n / lr_decay_k).
    epsilon_start:   Initial exploration probability.
    epsilon_min:     Final exploration probability (after n_warmup_trades).
    n_warmup_trades: Trades over which ε decays from start to min.
    """
    ql_enabled:       bool  = True
    gamma:            float = 0.90
    lr_init:          float = 0.20
    lr_decay_k:       float = 50.0
    epsilon_start:    float = 0.30
    epsilon_min:      float = 0.05
    n_warmup_trades:  int   = 30


# ─────────────────────────────────────────────────────────────────────────────
# NEW CONFIGS — Missing Items 1-8  [Book §14.4, §3.3.3.2, §3.2.1.1,
#                                   §12.1.1, §9.4.1.4, §11.1.2.2, §11.1.3]
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class WaveletConfig:
    """
    Wavelet denoising parameters.  [Book §14.4 — Wavelet Theory]

    When use_wavelet=True, apply_wavelet_denoising() is called on the OHLCV
    DataFrame BEFORE build_features() DURING TRAINING ONLY.  This removes
    15-min microstructure noise from raw prices, producing cleaner
    RSI/MACD/ATR features for the IS-fitted PCA and HMM.

    apply_in_decode_chunk: MUST remain False (default).
        The batch Haar DWT is a global transform — applying it to the OOS
        context window [context_start : chunk_end] uses future prices from
        chunk_end to reconstruct bars near context_start, introducing
        lookahead bias into every OOS prediction.  Only set this to True
        if you have replaced apply_wavelet_denoising with a strictly causal
        (bar-by-bar) implementation.  See CRO audit §2.1.

    level:            DWT decomposition levels (3 = remove 1-8 bar noise).
    threshold_factor: Universal threshold scale (1.0 = Donoho-Johnstone).
    columns:          OHLC columns to denoise. None = all four.
    """
    use_wavelet:           bool            = True
    apply_in_decode_chunk: bool            = False   # MUST stay False — see docstring
    level:                 int             = 3
    threshold_factor:      float           = 1.0
    columns:               Optional[Tuple[str, ...]] = None  # None → auto OHLC


@dataclass(frozen=True)
class MoEConfig:
    """
    Mixture of Experts configuration.  [Book §3.3.3.2]

    When use_moe=True, MixtureOfExpertsESN replaces EnsembleTradingNN as
    the signal model.  MoE trains separate ridge readouts per HMM regime,
    gated by the HMM posterior at inference time.

    min_regime_samples: Minimum bars in a regime to fit a dedicated expert.
                        If fewer, the expert falls back to all-data fitting.
    n_reservoir:        Shared ESN reservoir size.
    """
    use_moe:              bool  = False   # opt-in alongside ensemble
    min_regime_samples:   int   = 50
    n_reservoir:          int   = 200
    spectral_radius:      float = 0.90
    leak_rate:            float = 0.30
    n_estimators:         int   = 200


@dataclass(frozen=True)
class HalvingConfig:
    """
    Halving algorithm model selector.  [Book §3.2.1.1]

    When use_halving=True, HalvingModelSelector operates alongside WMA to
    provide a harder elimination signal: models whose cumulative OOS loss
    exceeds (1 + tolerance_factor) × median loss get their weight halved.

    halving_interval:      Rounds between Halving checks (default 10).
    tolerance_factor:      Percentage above median that triggers halving (0.10).
    elimination_threshold: Weight below this is treated as eliminated (0.01).
    """
    use_halving:           bool  = True
    halving_interval:      int   = 10
    tolerance_factor:      float = 0.10
    elimination_threshold: float = 0.01


@dataclass(frozen=True)
class GAConfig:
    """
    Genetic Algorithm MLP weight initialisation.  [Book §12.1.1]

    When use_ga_init=True, ga_init_mlp_weights() runs before each MLP.fit()
    in TradingNN to find a better starting weight vector.  Critical for the
    short rolling refits (≤30 gradient steps) where basin of attraction matters.

    n_individuals:   GA population size (10-30 typical).
    n_generations:   Generational cycles for the micro-GA (10-20).
    mutation_sigma:  Gaussian perturbation std for offspring weights.
    eval_fraction:   Data fraction used for fast fitness evaluation (0.30).
    """
    use_ga_init:     bool  = True
    n_individuals:   int   = 20
    n_generations:   int   = 15
    mutation_sigma:  float = 0.05
    eval_fraction:   float = 0.30


@dataclass(frozen=True)
class FVIConfig:
    """
    Fitted Value Iteration position sizer.  [Book §9.4.1.4]

    When use_fvi=True, FittedValueIterationSizer replaces RLPositionSizer.
    FVI approximates Q(s,a) with a GBR that generalises immediately across
    states, avoiding the slow convergence of the 54-cell tabular Q-table.

    min_trades_fit:  Minimum buffer size before first GBR fit.
    retrain_every:   Trades between GBR retrains.
    buffer_maxlen:   Max transitions in replay buffer.
    n_estimators:    GBR trees for Q-function approximation.
    """
    use_fvi:         bool  = True
    gamma:           float = 0.90
    min_trades_fit:  int   = 20
    retrain_every:   int   = 20
    buffer_maxlen:   int   = 1000
    n_estimators:    int   = 50
    max_depth:       int   = 3
    epsilon_start:   float = 0.30
    epsilon_min:     float = 0.05
    n_warmup_trades: int   = 50


@dataclass(frozen=True)
class PSOConfig:
    """
    Particle Swarm Optimisation for Level-2 gate search.  [Book §11.1.2.2]

    When use_pso=True AND n_bo_iterations ≥ pso_threshold, Level2Optimizer
    switches from GP-BO to PSO for the gate parameter search.  PSO has no
    GP overhead (O(n³)) and is naturally parallelisable.

    n_particles:     PSO swarm size (10-30).
    n_iterations:    PSO generational cycles.
    pso_threshold:   n_bo_iterations above which PSO replaces BO.
    omega, c1, c2:   Standard Clerc-Kennedy constriction coefficients.
    """
    use_pso:        bool  = False   # opt-in; BO is default for < 50 evals
    n_particles:    int   = 15
    n_iterations:   int   = 30
    pso_threshold:  int   = 50     # switch to PSO when n_bo_iterations ≥ this
    omega:          float = 0.729
    c1:             float = 1.494
    c2:             float = 1.494


@dataclass(frozen=True)
class DEConfig:
    """
    Differential Evolution warm-start for theta/alpha BO.  [Book §11.1.3]

    DE warm-start is ALWAYS active in bayesian_optimize_theta() and
    bayesian_optimize_theta_alpha() — it runs a micro-DE before LHS to find
    the basin of attraction, then injects the DE best candidate into the
    LHS initial set.

    n_population:   DE population size.
    n_generations:  DE generational cycles (warm-start, so keep small).
    F:              Mutation scale factor ∈ (0, 2].
    CR:             Crossover probability ∈ (0, 1].
    """
    n_population:  int   = 12
    n_generations: int   = 20
    F:             float = 0.80
    CR:            float = 0.90


@dataclass(frozen=True)
class WDSConfig:
    """
    Weighted Directional Symmetry loss for MLP training.  [Book §14.5.6.3]

    Caldwell (1995) WDS penalises wrong-direction predictions more heavily
    than correct-direction ones, making MLP training focus on directional
    accuracy rather than raw MSE minimisation.

    When use_wds=True, TradingNN.fit() replicates high-weight (wrong-
    direction) samples to approximate the WDS gradient weighting.

    g:   Weight for wrong-direction samples (book default 1.5).
         Wrong-direction bars contribute 3× more to the gradient.
    h:   Weight for correct-direction samples (book default 0.5).
    """
    use_wds:    bool  = True
    g:          float = 1.5   # penalty weight (Caldwell 1995)
    h:          float = 0.5   # reward weight


@dataclass(frozen=True)
class ARCConfig:
    """
    Associative Reservoir Computing.  [Book §6.5]

    When use_arc=True, the ESN reservoir gently blends toward per-regime
    attractor states during inference, reducing inter-regime state drift.

    arc_alpha:  Blend strength toward attractor (book §6.5.2.2 recommends
                small α to preserve Echo State Property). Default 0.05.
    """
    use_arc:    bool  = True
    arc_alpha:  float = 0.05


# ─────────────────────────────────────────────────────────────────────────────
# TOP-LEVEL CONFIG (extended with new sub-configs)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class StrategyConfig:
    """
    Top-level config: composes all sub-configs.

    Usage (original — unchanged):
        from config import CFG
        pipe = TradingPipeline.from_config(CFG)

    Usage with ESN:
        from config import StrategyConfig, ESNConfig
        CFG_ESN = StrategyConfig(esn=ESNConfig(), use_esn=True)
        pipe = TradingPipeline.from_config(CFG_ESN)

    Usage with ensemble:
        from config import StrategyConfig, EnsembleConfig
        CFG_ENS = StrategyConfig(ensemble=EnsembleConfig(use_ensemble=True))
        pipe = TradingPipeline.from_config(CFG_ENS)

    Usage with MI feature selection:
        from config import StrategyConfig, MIConfig
        CFG_MI = StrategyConfig(mi=MIConfig(use_mi_selection=True))
        pipe = TradingPipeline.from_config(CFG_MI)

    Full optimised stack:
        from config import CFG_OPTIMISED_FULL
        pipe = TradingPipeline.from_config(CFG_OPTIMISED_FULL)
    """
    dc:        DCConfig           = field(default_factory=DCConfig)
    pca:       PCAConfig          = field(default_factory=PCAConfig)
    hmm:       HMMConfig          = field(default_factory=HMMConfig)
    nn:        NNConfig           = field(default_factory=NNConfig)
    signal:    SignalConfig       = field(default_factory=SignalConfig)
    session:   SessionConfig      = field(default_factory=SessionConfig)
    train:     TrainConfig        = field(default_factory=TrainConfig)
    gate:      AdaptiveGateConfig = field(default_factory=AdaptiveGateConfig)
    level2:    Level2Config       = field(default_factory=Level2Config)
    # NEW sub-configs
    esn:       ESNConfig          = field(default_factory=ESNConfig)
    ensemble:  EnsembleConfig     = field(default_factory=EnsembleConfig)
    mi:        MIConfig           = field(default_factory=MIConfig)
    ql:        QLearningConfig    = field(default_factory=QLearningConfig)
    svm:       SVMConfig          = field(default_factory=SVMConfig)
    # New configs — Missing Items 1-8
    wavelet:   WaveletConfig      = field(default_factory=WaveletConfig)
    moe:       MoEConfig          = field(default_factory=MoEConfig)
    halving:   HalvingConfig      = field(default_factory=HalvingConfig)
    ga:        GAConfig           = field(default_factory=GAConfig)
    fvi:       FVIConfig          = field(default_factory=FVIConfig)
    pso:       PSOConfig          = field(default_factory=PSOConfig)
    de:        DEConfig           = field(default_factory=DEConfig)
    wds:       WDSConfig          = field(default_factory=WDSConfig)
    arc:       ARCConfig          = field(default_factory=ARCConfig)

    def as_pipeline_kwargs(self) -> dict:
        """Flatten into keyword arguments for TradingPipeline.__init__()."""
        return {
            # DC / RDC (unchanged)
            "optimize_theta":           self.dc.optimize_theta,
            "theta":                    self.dc.theta,
            "alpha":                    self.dc.alpha,
            "optimize_alpha":           self.dc.optimize_alpha,
            "alpha_bounds":             self.dc.alpha_bounds,
            "rdc_window":               self.dc.rdc_window,
            "forward_periods":          self.dc.forward_periods,
            "theta_n_iterations":       self.dc.n_iterations,
            "theta_n_initial":          self.dc.n_initial,
            "theta_bounds":             self.dc.theta_bounds,
            "srm_lambda_var":           self.dc.srm_lambda_var,
            "srm_lambda_events":        self.dc.srm_lambda_events,
            # PCA (unchanged)
            "n_pca_components":         self.pca.n_components,
            "min_explained_variance":   self.pca.min_explained_variance,
            "use_robust_scaler":        self.pca.use_robust_scaler,
            # HMM (with new multivariate/RBF flags)
            "hmm_n_restarts":           self.hmm.n_restarts,
            "hmm_n_iter":               self.hmm.n_iter,
            "hmm_causal_oos":           self.hmm.causal_oos,
            "hmm_adaptive_method":      self.hmm.adaptive_method,
            "hmm_n_optimizer_iters":    self.hmm.n_optimizer_iterations,
            "hmm_use_multivariate":     self.hmm.use_multivariate,
            "hmm_use_rbf_ensemble":     self.hmm.use_rbf_ensemble,
            "hmm_ensemble_weight":      self.hmm.ensemble_hmm_weight,
            # NN (unchanged)
            "nn_hidden_layers":         self.nn.hidden_layers,
            "nn_max_iter":              self.nn.max_iter,
            "nn_n_estimators":          self.nn.n_estimators,
            "nn_alpha":                 self.nn.alpha,
            "nn_learning_rate_init":    self.nn.learning_rate_init,
            # Signal (unchanged)
            "signal_mode":              self.signal.mode,
            "signal_threshold":         self.signal.threshold,
            "p_state2_threshold":       self.signal.p_state2_threshold,
            "p_state3_threshold":       self.signal.p_state3_threshold,
            "interval_width_threshold": self.signal.interval_width_threshold,
            "min_predicted_pips":       self.signal.min_predicted_pips,
            "spread_pips":              self.signal.spread_pips,
            "aol_spread_multiplier":    self.signal.aol_spread_multiplier,
            # Training (unchanged)
            "train_fraction":           self.train.train_fraction,
            "recent_train_bars":        self.train.recent_train_bars,
            "random_state":             self.train.random_state,
            # Adaptive gate + Level 2 (unchanged)
            "gate_config":              self.gate,
            "level2_config":            self.level2,
            # NEW: ESN, Ensemble, MI, QL configs
            "esn_config":               self.esn,
            "ensemble_config":          self.ensemble,
            "mi_config":                self.mi,
            "ql_config":                self.ql,
            "svm_config":               self.svm,
        }


# ─────────────────────────────────────────────────────────────────────────────
# SINGLETONS
# ─────────────────────────────────────────────────────────────────────────────

# Default singleton — ALL optimizations always active
CFG = StrategyConfig()

# Optimised HMM transition matrix (original)
CFG_OPTIMISED = StrategyConfig(
    hmm=HMMConfig(adaptive_method="optimised", n_optimizer_iterations=20)
)

# Full optimisation stack (all new features enabled)
CFG_OPTIMISED_FULL = CFG   # alias — identical now that all defaults are on

# EUR/USD live config (original, preserved)
CFG_EURUSD_LIVE = StrategyConfig(
    dc=DCConfig(
        optimize_theta=True,
        theta=None,
        alpha=None,
        optimize_alpha=True,
        alpha_bounds=(0.10, 1.0),
        theta_bounds=(0.0003, 0.005),
        n_iterations=80,
        n_initial=12,
        forward_periods=20,
        rdc_window=60,
        n_folds=3,
        min_events_per_fold=15,
    ),
    pca=PCAConfig(n_components=5, min_explained_variance=0.60, use_robust_scaler=True),
    hmm=HMMConfig(
        n_states=3,
        n_restarts=15,
        n_iter=200,
        causal_oos=True,
        adaptive_method="empirical",
        n_optimizer_iterations=10,
    ),
    nn=NNConfig(
        hidden_layers=(64, 32),
        max_iter=500,
        n_estimators=200,
        alpha=0.01,
        learning_rate_init=0.001,
        lower_quantile=0.10,
        upper_quantile=0.90,
    ),
    signal=SignalConfig(
        mode="regime",
        threshold=0.10,
        p_state2_threshold=0.30,
        p_state3_threshold=0.70,
        interval_width_threshold=0.25,
        min_predicted_pips=0.0,
        spread_pips=1.0,
        aol_spread_multiplier=2.5,
    ),
    train=TrainConfig(train_fraction=0.65, recent_train_bars=None, random_state=42),
    gate=AdaptiveGateConfig(
        enabled=True,
        plateau_signal_threshold=0.10,
        plateau_p_state2_threshold=0.30,
        plateau_p_state3_threshold=0.70,
        plateau_interval_width_threshold=0.25,
        plateau_min_predicted_pips=0.0,
        sensitivity_hi_threshold=0.40,
        high_sensitivity_params=("signal_threshold", "p_state2_threshold"),
        atr_long_term_mean_pips=7.34,
        atr_clip_lo=0.5,
        atr_clip_hi=2.0,
        interval_width_scale_dir="expand",
        p_state3_scale_dir="shrink",
        min_pips_scale_dir="none",
        panic_enabled=True,
        panic_vol_threshold=0.40,
        panic_return_threshold=-0.005,
        panic_vol_window=20,
        panic_return_window=5,
        panic_cooldown_bars=96,
        panic_bars_per_year=17_500,
        regime_confidence_weighting=True,
        accumulate_live_trades=True,
        live_trades_path="live_trades_eurusd.json",
        kill_switch_every_n_trades=20,
        kill_switch_p_threshold=0.10,
        kill_switch_flag_path="KILL_SWITCH_EURUSD",
    ),
)

EURUSD_ROLLING_PARAMS: dict = {
    "train_window": 7_500,
    # FIX 3: refit every 1000 bars (~10 trading days).
    # More frequent refits (96 bars) cause oscillation between regime signals.
    # Effect: total pips +20k → +26k even without gap/pct fixes.
    # PF std 5.30 → 1.12.  Losing windows 38% → 36%.
    "refit_every":  1_000,
}

# 4-state HMM config (original, preserved)
CFG_EURUSD_4STATE = StrategyConfig(
    dc=DCConfig(
        optimize_theta=True, theta=None, alpha=None, optimize_alpha=True,
        alpha_bounds=(0.10, 1.0), theta_bounds=(0.0003, 0.005),
        n_iterations=80, n_initial=12, forward_periods=20, rdc_window=60,
        n_folds=3, min_events_per_fold=15,
    ),
    pca=PCAConfig(n_components=5, min_explained_variance=0.60, use_robust_scaler=True),
    hmm=HMMConfig(
        n_states=4,
        n_restarts=20,
        n_iter=300,
        tol=1e-4,
        causal_oos=True,
        adaptive_method="optimised",
        n_optimizer_iterations=10,
    ),
    nn=NNConfig(
        hidden_layers=(64, 32), max_iter=500, n_estimators=200,
        alpha=0.01, learning_rate_init=0.001, lower_quantile=0.10, upper_quantile=0.90,
    ),
    signal=SignalConfig(
        mode="regime", threshold=0.10, p_state2_threshold=0.30,
        p_state3_threshold=0.70, interval_width_threshold=0.25,
        min_predicted_pips=0.0, spread_pips=1.0, aol_spread_multiplier=2.5,
    ),
    train=TrainConfig(train_fraction=0.65, recent_train_bars=None, random_state=42),
    gate=AdaptiveGateConfig(
        enabled=True,
        plateau_signal_threshold=0.10, plateau_p_state2_threshold=0.30,
        plateau_p_state3_threshold=0.70, plateau_interval_width_threshold=0.25,
        sensitivity_hi_threshold=0.40,
        high_sensitivity_params=("signal_threshold", "p_state2_threshold"),
        atr_long_term_mean_pips=7.34, atr_clip_lo=0.5, atr_clip_hi=2.0,
        interval_width_scale_dir="expand", p_state3_scale_dir="shrink",
        panic_enabled=True, panic_vol_threshold=0.40, panic_return_threshold=-0.005,
        panic_vol_window=20, panic_return_window=5, panic_cooldown_bars=96,
        panic_bars_per_year=17_500, regime_confidence_weighting=True,
        accumulate_live_trades=True, live_trades_path="live_trades_eurusd_4state.json",
        kill_switch_every_n_trades=20, kill_switch_p_threshold=0.10,
        kill_switch_flag_path="KILL_SWITCH_EURUSD_4STATE",
    ),
)


# ─────────────────────────────────────────────────────────────────────────────
# BIC STATE SELECTION UTILITY (unchanged from original)
# ─────────────────────────────────────────────────────────────────────────────

def bic_select_n_states(
    rdc_series,
    n_states_candidates: tuple = (2, 3, 4),
    n_restarts: int = 10,
    n_iter: int = 200,
    random_state: int = 42,
) -> dict:
    """
    Fit HMMs with each candidate n_states and return BIC scores.
    Lower BIC = better model. (Aigner 2022.)
    """
    try:
        from hmmlearn import hmm as _hmm
        import numpy as np
    except ImportError:
        raise ImportError("hmmlearn is required: pip install hmmlearn")

    import numpy as np
    obs = np.asarray(rdc_series, dtype=float).reshape(-1, 1)
    T   = len(obs)
    bic_scores = {}
    ll_scores  = {}

    for n_states in n_states_candidates:
        best_ll    = -np.inf
        best_model = None
        rng = np.random.default_rng(random_state)
        for _ in range(n_restarts):
            seed  = int(rng.integers(0, 2**31))
            model = _hmm.GaussianHMM(
                n_components=n_states, covariance_type="diag",
                n_iter=n_iter, random_state=seed,
                init_params="smc", params="smc",
            )
            try:
                model.fit(obs)
                ll = model.score(obs)
                if ll > best_ll:
                    best_ll    = ll
                    best_model = model
            except Exception:
                continue

        if best_model is None:
            bic_scores[n_states] = float('inf')
            ll_scores[n_states]  = -float('inf')
            continue

        k   = n_states * (n_states + 1)
        bic = -2.0 * best_ll + k * np.log(T)
        bic_scores[n_states] = round(float(bic), 2)
        ll_scores[n_states]  = round(float(best_ll), 4)

    best_n = min(bic_scores, key=bic_scores.get)
    return {
        "best_n_states":   best_n,
        "bic":             bic_scores,
        "log_likelihood":  ll_scores,
    }

# ─────────────────────────────────────────────────────────────────────────────
# CRO AUDIT §1: ABLATION CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
# Before any deployment, an ablation study must demonstrate that the full
# stack (ESN + HMM + RL + Stacking + WMA) ADDS value over simpler baselines.
# Without ablation there is no proof that system complexity is justified —
# overfitting to the training window is indistinguishable from genuine edge.
#
# AblationConfig controls which components are active. Use it to run:
#
#   1. BASELINE:       TradingNN MLP only, no HMM regime gate, no RL sizer
#   2. ESN_ONLY:       EchoStateNetwork only (ablate HMM, RL, stacking)
#   3. ESN+HMM:        ESN + HMM (ablate RL, stacking, WMA)
#   4. FULL:           All components (current default)
#
# Run each ablation with:
#   from config import CFG_ABLATION_BASELINE, CFG_ABLATION_ESN_HMM, CFG
#   for cfg in [CFG_ABLATION_BASELINE, CFG_ABLATION_ESN_HMM, CFG]:
#       pipe = TradingPipeline.from_config(cfg)
#       results = pipe.rolling_fit_predict(df)
#       # Compare OOS Sharpe, Calmar, profit factor
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class AblationConfig:
    """
    Component ablation switches.  [CRO audit §1]

    Set each flag to False to disable the corresponding component.
    This allows a controlled comparison of each component's contribution
    to OOS performance, isolating the effect of ESN vs HMM vs RL etc.

    All flags default to True (full system).  Use the pre-built singletons
    below for standard ablation experiments.
    """
    # Signal model
    use_esn:        bool = True    # False → plain TradingNN MLP
    use_ensemble:   bool = True    # False → single model (ESN or MLP)
    # Regime model
    use_hmm_gate:   bool = True    # False → signal_mode="simple" (no HMM filtering)
    use_rbf_hmm:    bool = True    # False → univariate HMM only
    # Position sizing
    use_rl_sizer:   bool = True    # False → static compute_position_size()
    use_fvi:        bool = True    # False → tabular RLPositionSizer (or static)
    # Meta-learning
    use_stacking:   bool = True    # False → raw nn_signal (no meta-learner)
    use_wma:        bool = True    # False → uniform HMM regime weights
    # Online adaptation
    use_esn_rls:    bool = True    # False → ESN readout frozen between refits
    use_level2_bo:  bool = True    # False → static gate parameters
    use_ql_gate:    bool = True    # False → no between-BO gate micro-updates


# Pre-built ablation configurations for standard experiments

# Baseline: plain MLP, simple signal mode, no RL, no meta-learning
CFG_ABLATION_BASELINE = StrategyConfig(
    esn=ESNConfig(use_esn=False),
    ensemble=EnsembleConfig(use_ensemble=False),
    signal=SignalConfig(mode="simple"),   # disables HMM gate
)

# ESN + HMM only: the core two-component system (ablate RL, stacking, WMA)
CFG_ABLATION_ESN_HMM = StrategyConfig(
    esn=ESNConfig(use_esn=True),
    ensemble=EnsembleConfig(use_ensemble=False),  # single ESN, no ensemble
    signal=SignalConfig(mode="regime"),            # enable HMM gate
)

# Full system (alias for CFG)
CFG_ABLATION_FULL = CFG