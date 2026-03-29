"""
run_optuna.py
─────────────────────────────────────────────────────────────────────────────
Extends the original run_optuna.py by adding Optuna search over every
parameter that was previously hardcoded / static in config.py.

WHAT IS SEARCHED HERE (net-new, not covered by optuna_integration.py)
──────────────────────────────────────────────────────────────────────
  static_params_eurusd      Outer TPE study — one trial = one full mini
                            rolling backtest.  Searches:

  PCA
    n_pca_components        int  3 → 8
    min_explained_variance  float 0.50 → 0.85

  HMM
    hmm_n_restarts          int  5 → 20
    ensemble_hmm_weight     float 0.40 → 0.85

  MLP architecture / training
    nn_hidden_layer_0       int  32 → 128   (first hidden layer width)
    nn_hidden_layer_1       int  16 → 64    (second hidden layer width)
    nn_alpha                float 1e-4 → 0.1  (log scale)
    nn_learning_rate_init   float 1e-4 → 1e-2 (log scale)

  ESN reservoir
    n_reservoir             int  100 → 400
    spectral_radius         float 0.60 → 1.20
    leak_rate               float 0.10 → 0.80
    sparsity                float 0.01 → 0.20
    input_scaling           float 0.10 → 1.50

  Ensemble WMA
    ensemble_beta           float 0.20 → 1.00

  GA weight initialisation
    ga_n_individuals        int  10 → 40
    ga_n_generations        int  5  → 30
    ga_mutation_sigma       float 0.01 → 0.20

  Differential Evolution (DC warm-start)
    de_n_population         int  8  → 24
    de_n_generations        int  10 → 40
    de_F                    float 0.40 → 1.20
    de_CR                   float 0.50 → 1.00

  WDS loss weighting
    wds_g                   float 1.0 → 3.0
    wds_h                   float 0.10 → 1.0

  ARC reservoir blending
    arc_alpha               float 0.01 → 0.20

  Halving model selector
    halving_interval        int  5  → 20
    halving_tolerance       float 0.05 → 0.30

  FVI position sizer
    fvi_gamma               float 0.70 → 0.99
    fvi_n_estimators        int  20  → 100

  Q-Learning gate
    ql_gamma                float 0.70 → 0.99
    ql_lr_init              float 0.05 → 0.50
    ql_epsilon_start        float 0.10 → 0.50

  MI feature selection
    mi_threshold            float 0.0001 → 0.01 (log scale)
    mi_n_top                int  10 → 30

  Signal / trade filters
    spread_pips             float 0.3 → 2.0
    min_trade_gap_bars      int  5  → 20
    signal_top_pct          float 0.05 → 0.25

  Rolling window
    train_window            int  5000 → 10000
    refit_every             int  500  → 2000

OBJECTIVE
─────────
  Profit factor (net) of a mini rolling backtest on a 3 000-bar slice of df.
  Using net profit factor balances return against spread/slippage cost.

  A mini-window (3 000 bars ≈ 31 days of 15-min data) keeps each trial
  under ~60 s on a modern CPU.  Increase MINI_WINDOW for higher fidelity
  at the cost of longer wall-clock time.

USAGE
─────
  python run_optuna.py                  # 200 trials, storage=db.sqlite3
  python run_optuna.py --n-trials 500   # more trials
  python run_optuna.py --mini-window 5000

  After the run:
    optuna-dashboard sqlite:///db.sqlite3
"""

from __future__ import annotations

import argparse
import warnings
from typing import Any

import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Optuna search over static parameters")
    p.add_argument("--n-trials",    type=int, default=200,   help="Optuna trials (default 200)")
    p.add_argument("--mini-window", type=int, default=3_000, help="Bars per mini-backtest (default 3000)")
    p.add_argument("--storage",     type=str, default="db.sqlite3")
    p.add_argument("--instrument",  type=str, default="eurusd")
    p.add_argument("--csv-path",    type=str, default="EURUSD15.csv")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# OBJECTIVE
# ─────────────────────────────────────────────────────────────────────────────

def _make_ql_config(gamma: float, lr_init: float, epsilon_start: float):
    """
    QLearningConfig is a plain class (no @dataclass decorator) so it cannot
    be constructed with keyword arguments.  Instantiate it and then set the
    trial-sampled attributes directly on the instance.
    """
    from config import QLearningConfig
    ql = QLearningConfig()
    ql.gamma         = gamma
    ql.lr_init       = lr_init
    ql.epsilon_start = epsilon_start
    # keep defaults for everything else
    return ql


def build_objective(df: pd.DataFrame, mini_window: int):
    """
    Returns an Optuna objective function that:
      1. Samples all static parameters via trial.suggest_*
      2. Builds a fresh StrategyConfig from those values
      3. Runs a mini rolling backtest on df[-mini_window:]
      4. Returns net profit factor as the score (maximize)
    """

    # Use only the last mini_window bars so each trial is fast
    df_mini = df.iloc[-mini_window:].copy()

    def objective(trial):
        # ── PCA ──────────────────────────────────────────────────────────
        n_pca          = trial.suggest_int  ("n_pca_components",       3,      8)
        min_var        = trial.suggest_float("min_explained_variance",  0.50,   0.85)

        # ── HMM ──────────────────────────────────────────────────────────
        hmm_restarts   = trial.suggest_int  ("hmm_n_restarts",          5,      20)
        hmm_ens_weight = trial.suggest_float("ensemble_hmm_weight",      0.40,   0.85)

        # ── MLP architecture / training ───────────────────────────────────
        hl0            = trial.suggest_int  ("nn_hidden_layer_0",       32,     128)
        hl1            = trial.suggest_int  ("nn_hidden_layer_1",       16,     64)
        nn_alpha       = trial.suggest_float("nn_alpha",                1e-4,   0.10,   log=True)
        nn_lr          = trial.suggest_float("nn_learning_rate_init",   1e-4,   1e-2,   log=True)

        # ── ESN reservoir ─────────────────────────────────────────────────
        n_reservoir    = trial.suggest_int  ("n_reservoir",             100,    400)
        spec_radius    = trial.suggest_float("spectral_radius",          0.60,   1.20)
        leak_rate      = trial.suggest_float("leak_rate",                0.10,   0.80)
        sparsity       = trial.suggest_float("sparsity",                 0.01,   0.20)
        input_scaling  = trial.suggest_float("input_scaling",            0.10,   1.50)

        # ── Ensemble WMA ──────────────────────────────────────────────────
        ens_beta       = trial.suggest_float("ensemble_beta",            0.20,   1.00)

        # ── GA weight initialisation ──────────────────────────────────────
        ga_individuals = trial.suggest_int  ("ga_n_individuals",        10,     40)
        ga_generations = trial.suggest_int  ("ga_n_generations",         5,     30)
        ga_sigma       = trial.suggest_float("ga_mutation_sigma",        0.01,   0.20)

        # ── Differential Evolution ────────────────────────────────────────
        de_pop         = trial.suggest_int  ("de_n_population",          8,     24)
        de_gen         = trial.suggest_int  ("de_n_generations",        10,     40)
        de_F           = trial.suggest_float("de_F",                     0.40,   1.20)
        de_CR          = trial.suggest_float("de_CR",                    0.50,   1.00)

        # ── WDS loss weighting ────────────────────────────────────────────
        wds_g          = trial.suggest_float("wds_g",                    1.0,    3.0)
        wds_h          = trial.suggest_float("wds_h",                    0.10,   1.0)

        # ── ARC reservoir blending ────────────────────────────────────────
        arc_alpha      = trial.suggest_float("arc_alpha",                0.01,   0.20)

        # ── Halving model selector ────────────────────────────────────────
        halving_int    = trial.suggest_int  ("halving_interval",         5,     20)
        halving_tol    = trial.suggest_float("halving_tolerance",        0.05,   0.30)

        # ── FVI position sizer ────────────────────────────────────────────
        fvi_gamma      = trial.suggest_float("fvi_gamma",                0.70,   0.99)
        fvi_estimators = trial.suggest_int  ("fvi_n_estimators",        20,    100)

        # ── Q-Learning gate ───────────────────────────────────────────────
        ql_gamma       = trial.suggest_float("ql_gamma",                 0.70,   0.99)
        ql_lr_init     = trial.suggest_float("ql_lr_init",               0.05,   0.50)
        ql_eps_start   = trial.suggest_float("ql_epsilon_start",         0.10,   0.50)

        # ── MI feature selection ──────────────────────────────────────────
        mi_threshold   = trial.suggest_float("mi_threshold",             1e-4,   1e-2,  log=True)
        mi_n_top       = trial.suggest_int  ("mi_n_top",                10,     30)

        # ── Signal / trade filters ────────────────────────────────────────
        spread         = trial.suggest_float("spread_pips",              0.30,   2.0)
        min_gap        = trial.suggest_int  ("min_trade_gap_bars",        5,     20)
        sig_top_pct    = trial.suggest_float("signal_top_pct",           0.05,   0.25)

        # ── Rolling window ────────────────────────────────────────────────
        train_window   = trial.suggest_int  ("train_window",          5_000,  10_000)
        refit_every    = trial.suggest_int  ("refit_every",             500,   2_000)

        # ── Build StrategyConfig from trial values ────────────────────────
        from config import (
            StrategyConfig, DCConfig, PCAConfig, HMMConfig, NNConfig,
            SignalConfig, AdaptiveGateConfig, TrainConfig, Level2Config,
            ESNConfig, EnsembleConfig, MIConfig,
            GAConfig, DEConfig, WDSConfig, ARCConfig, HalvingConfig,
            FVIConfig,
        )

        cfg = StrategyConfig(
            dc=DCConfig(),   # DC theta/alpha still handled by optuna_integration
            pca=PCAConfig(
                n_components=n_pca,
                min_explained_variance=min_var,
                use_robust_scaler=True,
            ),
            hmm=HMMConfig(
                n_states=3,
                n_restarts=hmm_restarts,
                n_iter=200,
                tol=1e-4,
                causal_oos=True,
                adaptive_method="empirical",
                n_optimizer_iterations=20,
                use_multivariate=True,
                use_rbf_ensemble=True,
                ensemble_hmm_weight=hmm_ens_weight,
            ),
            nn=NNConfig(
                hidden_layers=(hl0, hl1),
                max_iter=500,
                n_estimators=200,
                alpha=nn_alpha,
                learning_rate_init=nn_lr,
                lower_quantile=0.10,
                upper_quantile=0.90,
            ),
            signal=SignalConfig(
                mode="regime",
                threshold=0.10,
                spread_pips=spread,
                min_trade_gap_bars=min_gap,
                signal_top_pct=sig_top_pct,
            ),
            train=TrainConfig(train_fraction=0.65, random_state=42),
            esn=ESNConfig(
                use_esn=True,
                n_reservoir=n_reservoir,
                spectral_radius=spec_radius,
                leak_rate=leak_rate,
                sparsity=sparsity,
                n_washout=50,
                input_scaling=input_scaling,
                n_estimators=200,
            ),
            ensemble=EnsembleConfig(
                use_ensemble=True,
                beta=ens_beta,
                n_reservoir=n_reservoir,
                spectral_radius=spec_radius,
                alpha_mlp=nn_alpha,
                n_estimators=200,
            ),
            mi=MIConfig(
                use_mi_selection=True,
                mi_threshold=mi_threshold,
                n_top=mi_n_top,
            ),
            ql=_make_ql_config(ql_gamma, ql_lr_init, ql_eps_start),
            ga=GAConfig(
                use_ga_init=True,
                n_individuals=ga_individuals,
                n_generations=ga_generations,
                mutation_sigma=ga_sigma,
                eval_fraction=0.30,
            ),
            de=DEConfig(
                n_population=de_pop,
                n_generations=de_gen,
                F=de_F,
                CR=de_CR,
            ),
            wds=WDSConfig(
                use_wds=True,
                g=wds_g,
                h=wds_h,
            ),
            arc=ARCConfig(
                use_arc=True,
                arc_alpha=arc_alpha,
            ),
            halving=HalvingConfig(
                use_halving=True,
                halving_interval=halving_int,
                tolerance_factor=halving_tol,
                elimination_threshold=0.01,
            ),
            fvi=FVIConfig(
                use_fvi=True,
                gamma=fvi_gamma,
                min_trades_fit=20,
                retrain_every=20,
                buffer_maxlen=1000,
                n_estimators=fvi_estimators,
                max_depth=3,
                epsilon_start=0.30,
                epsilon_min=0.05,
                n_warmup_trades=50,
            ),
        )

        # ── Run mini rolling backtest ─────────────────────────────────────
        # Guard: train_window must leave room for at least one refit chunk
        # plus the embargo gap (120 bars) after the training window.
        safe_train = min(train_window, len(df_mini) - refit_every - 200)
        if safe_train < 500:
            return 0.0  # not enough data for this combo

        try:
            from pipeline import TradingPipeline
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pipe = TradingPipeline.from_config(cfg, instrument="eurusd", verbose=False)
                results = pipe.rolling_fit_predict(
                    df_mini,
                    train_window=safe_train,
                    refit_every=refit_every,
                )
        except Exception:
            # Any pipeline failure (shape mismatch, HMM non-convergence, etc.)
            # returns 0.0 so the trial is marked COMPLETE and Optuna can learn
            # from it rather than crashing the whole study.
            return 0.0

        trades = results.get("trades")
        if trades is None or len(trades) < 5:
            return 0.0  # no trades generated — neutral score

        pf = trades.attrs.get("profit_factor_net", 0.0)
        # Clamp to a sane range so outlier trials don't distort TPE
        pf = float(pf) if np.isfinite(pf) else 0.0
        return float(np.clip(pf, 0.0, 10.0))

    return objective


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args = _parse_args()

    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.INFO)
    except ImportError:
        raise ImportError("Install optuna first:  pip install optuna optuna-dashboard")

    from data_loader import load_eurusd_data
    from optuna_integration import patch_all
    from pipeline import TradingPipeline
    from config import CFG

    # Load data
    df = load_eurusd_data(source="csv", csv_path=args.csv_path)

    # ── Static-param study ────────────────────────────────────────────────
    storage_url = f"sqlite:///{args.storage}"
    study_name  = f"static_params_{args.instrument}"

    study = optuna.create_study(
        study_name=study_name,
        storage=storage_url,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            n_startup_trials=20,       # more random start for a large param space
            n_ei_candidates=48,
            multivariate=True,
            seed=42,
        ),
        pruner=optuna.pruners.NopPruner(),
        load_if_exists=True,
    )

    objective = build_objective(df, mini_window=args.mini_window)
    study.optimize(
        objective,
        n_trials=args.n_trials,
        show_progress_bar=True,
        gc_after_trial=True,
        catch=(Exception,),   # log failures as FAIL trials, never crash the study
    )

    # ── Also run the original patch_all instrumented study ────────────────
    pipe = TradingPipeline.from_config(CFG, instrument=args.instrument, verbose=True)
    patch_all(pipe, storage_path=args.storage, instrument=args.instrument)
    results = pipe.rolling_fit_predict(df, train_window=7_500, refit_every=1_000)

    # ── Summary ───────────────────────────────────────────────────────────
    print("\n" + "─" * 65)
    print(f"  static_params study: {len(study.trials)} trials")
    if study.best_trial:
        print(f"  best net profit factor : {study.best_value:.4f}")
        print("  best parameters:")
        for k, v in study.best_params.items():
            print(f"    {k:<35} {v}")
    print("─" * 65)
    print(f"\nDashboard:  optuna-dashboard sqlite:///{args.storage}")
    print("Done")


if __name__ == "__main__":
    main()