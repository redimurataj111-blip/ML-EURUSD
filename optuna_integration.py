"""
optuna_integration.py
─────────────────────
Single file that instruments EVERY optimization loop in the pipeline
and persists all trials to one SQLite file (db.sqlite3 by default).

Studies created in the dashboard
─────────────────────────────────
  dc_theta_alpha_eurusd      bayesian_optimize_theta_alpha  (dc_framework.py)
  dc_theta_eurusd            bayesian_optimize_theta        (dc_framework.py)
  level2_gate_eurusd         Level2Optimizer._run_bo        (level2_optimizer.py)
  hmm_transition_eurusd      TransitionMatrixOptimizer.fit  (hmm_regime.py)
  bic_state_selection_eurusd bic_select_n_states            (config.py)
  esn_ridge_alpha_eurusd     RidgeCV readout selection      (neural_net.py)
  ga_mlp_init_eurusd         ga_init_mlp_weights            (neural_net.py)

Usage
─────
    from optuna_integration import patch_all
    from pipeline import TradingPipeline
    from config import CFG

    pipe = TradingPipeline.from_config(CFG, instrument="eurusd", verbose=True)
    patch_all(pipe, storage_path="db.sqlite3", instrument="eurusd")
    results = pipe.rolling_fit_predict(df)

BUGS FIXED vs original
───────────────────────
  1. _patch_hmm_regime used 6 trial params (r0l0..r2l1) but _params_from_matrix
     returns 7 values (2+3+2). Added missing "r1l2" (row 1, param 2).

  2. _patch_bic_select tried to mutate trial.params["n_states"] after study.ask().
     Optuna trials are frozen after ask() — assignment was silently ignored.
     Fix: use study.add_trial() with a pre-built FrozenTrial.

  3. _patch_esn_ridge had the same frozen-params mutation bug. Fixed same way.

  4. _patch_ga_mlp used trial.params.update() after study.ask() — same bug.
     Fixed same way.
"""

from __future__ import annotations

import datetime
import types
import warnings
from typing import Dict, Optional

import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# Optuna availability guard
# ─────────────────────────────────────────────────────────────────────────────

try:
    import optuna
    from optuna.trial import FrozenTrial, TrialState
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    _OPTUNA_OK = True
except ImportError:
    _OPTUNA_OK = False


def _warn_missing() -> None:
    warnings.warn(
        "[optuna_integration] optuna not installed — all patches are no-ops.\n"
        "Install with:  pip install optuna optuna-dashboard",
        ImportWarning, stacklevel=3,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Shared study factory
# ─────────────────────────────────────────────────────────────────────────────

_STORAGE_URL: Optional[str] = None
_INSTRUMENT:  str           = "eurusd"


def _study(name: str, direction: str = "maximize") -> "optuna.Study":
    return optuna.create_study(
        study_name=name,
        storage=_STORAGE_URL,
        direction=direction,
        sampler=optuna.samplers.TPESampler(
            n_startup_trials=10,
            n_ei_candidates=24,
            multivariate=True,
            seed=42,
        ),
        pruner=optuna.pruners.NopPruner(),
        load_if_exists=True,
    )


def _add_completed_trial(
    study: "optuna.Study",
    params: Dict[str, float],
    distributions: Dict[str, "optuna.distributions.BaseDistribution"],
    value: float,
) -> None:
    """
    Add a pre-completed trial directly to a study without going through ask/tell.

    BUG FIX: study.ask() returns a frozen Trial whose .params dict cannot be
    mutated after creation. The original code tried to set trial.params["key"] = v
    post-ask, which was silently ignored and produced empty-param trials in the DB.
    Use add_trial() with a fully-built FrozenTrial instead — the correct Optuna API
    for injecting external results into a study for dashboard display.
    """
    now = datetime.datetime.now()
    trial = FrozenTrial(
        number=-1,
        trial_id=-1,
        state=TrialState.COMPLETE,
        value=value,
        values=None,
        datetime_start=now,
        datetime_complete=now,
        params=params,
        distributions=distributions,
        user_attrs={},
        system_attrs={},
        intermediate_values={},
    )
    study.add_trial(trial)


# ─────────────────────────────────────────────────────────────────────────────
# 1. dc_framework.py
# ─────────────────────────────────────────────────────────────────────────────

def _patch_dc_framework() -> None:
    import dc_framework as _dcf

    _orig_2d = _dcf.bayesian_optimize_theta_alpha
    _orig_1d = _dcf.bayesian_optimize_theta

    def _optuna_theta_alpha(
        prices, forward_returns,
        theta_bounds=(0.0003, 0.005), alpha_bounds=(0.10, 1.0),
        n_iterations=80, n_initial=12,
        train_fraction=0.70, n_folds=3, min_events_per_fold=15,
        n_candidates_per_dim=50, ucb_kappa=2.576,
        random_state=42, verbose=False,
        srm_lambda_var=0.30, srm_lambda_events=0.50,
        **kwargs,
    ):
        if not _OPTUNA_OK:
            return _orig_2d(
                prices, forward_returns,
                theta_bounds=theta_bounds, alpha_bounds=alpha_bounds,
                n_iterations=n_iterations, n_initial=n_initial,
                train_fraction=train_fraction, n_folds=n_folds,
                srm_lambda_var=srm_lambda_var,
                srm_lambda_events=srm_lambda_events,
                random_state=random_state, verbose=verbose,
            )
        split = int(len(prices) * train_fraction)
        p_tr  = prices[:split]
        r_tr  = forward_returns[:split]
        study = _study(f"dc_theta_alpha_{_INSTRUMENT}")

        def _obj(trial):
            theta = trial.suggest_float("theta", theta_bounds[0], theta_bounds[1], log=True)
            alpha = trial.suggest_float("alpha", alpha_bounds[0], alpha_bounds[1])
            score = _dcf._walk_forward_objective_asymmetric(
                theta=theta, alpha=alpha,
                prices=p_tr, forward_returns=r_tr,
                n_folds=n_folds, min_events_per_fold=min_events_per_fold,
                srm_lambda_var=srm_lambda_var, srm_lambda_events=srm_lambda_events,
            )
            return float(-score)

        study.optimize(_obj, n_trials=n_iterations,
                       show_progress_bar=verbose, gc_after_trial=False)
        best_theta = float(study.best_params["theta"])
        best_alpha = float(study.best_params["alpha"])
        if verbose:
            print(f"[Optuna] dc_theta_alpha best={best_theta:.6f}/{best_alpha:.4f} "
                  f"pf={study.best_value:.4f} trials={len(study.trials)}")
        return best_theta, best_alpha

    def _optuna_theta(
        prices, forward_returns,
        theta_bounds=(0.0001, 0.01),
        n_iterations=50, n_initial=10,
        train_fraction=0.70, n_folds=3, min_events_per_fold=15,
        n_candidates=500, ucb_kappa=2.576,
        random_state=42, verbose=False,
        srm_lambda_var=0.30, srm_lambda_events=0.50,
        **kwargs,
    ):
        if not _OPTUNA_OK:
            return _orig_1d(
                prices, forward_returns,
                theta_bounds=theta_bounds,
                n_iterations=n_iterations, n_initial=n_initial,
                train_fraction=train_fraction, n_folds=n_folds,
                srm_lambda_var=srm_lambda_var,
                srm_lambda_events=srm_lambda_events,
                random_state=random_state, verbose=verbose,
            )
        split = int(len(prices) * train_fraction)
        p_tr  = prices[:split]
        r_tr  = forward_returns[:split]
        study = _study(f"dc_theta_{_INSTRUMENT}")

        def _obj(trial):
            theta = trial.suggest_float("theta", theta_bounds[0], theta_bounds[1], log=True)
            score = _dcf._walk_forward_objective(
                theta=theta, prices=p_tr, forward_returns=r_tr,
                n_folds=n_folds, min_events_per_fold=min_events_per_fold,
                srm_lambda_var=srm_lambda_var, srm_lambda_events=srm_lambda_events,
            )
            return float(-score)

        study.optimize(_obj, n_trials=n_iterations,
                       show_progress_bar=verbose, gc_after_trial=False)
        best_theta = float(study.best_params["theta"])
        if verbose:
            print(f"[Optuna] dc_theta best={best_theta:.6f} "
                  f"pf={study.best_value:.4f} trials={len(study.trials)}")
        return best_theta

    _dcf.bayesian_optimize_theta_alpha = _optuna_theta_alpha
    _dcf.bayesian_optimize_theta       = _optuna_theta


# ─────────────────────────────────────────────────────────────────────────────
# 2. level2_optimizer.py
# ─────────────────────────────────────────────────────────────────────────────

def _patch_level2(optimizer_instance) -> None:
    from level2_optimizer import _combined_score

    def _optuna_run_bo(self, live_records):
        if not _OPTUNA_OK:
            from level2_optimizer import Level2Optimizer as _L2
            return _L2._run_bo(self, live_records)
        n_bo   = self.cfg.n_bo_iterations
        bounds = {
            "signal_threshold":         self.cfg.signal_threshold_bounds,
            "interval_width_threshold": self.cfg.interval_width_threshold_bounds,
            "p_state2_threshold":       self.cfg.p_state2_threshold_bounds,
            "p_state3_threshold":       self.cfg.p_state3_threshold_bounds,
            "min_predicted_pips":       self.cfg.min_predicted_pips_bounds,
        }
        study = _study(f"level2_gate_{_INSTRUMENT}")

        def _obj(trial):
            params = {n: trial.suggest_float(n, lo, hi) for n, (lo, hi) in bounds.items()}
            score  = _combined_score(
                params=params, cache=self._is_cache or {},
                live_records=live_records, cfg=self.cfg,
            )
            return float(score) if score > -999.0 else float("nan")

        study.optimize(_obj, n_trials=n_bo, show_progress_bar=False, gc_after_trial=False)
        completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if not completed:
            return None, -999.0
        best   = study.best_trial
        params = {k: float(v) for k, v in best.params.items()}
        if self.verbose:
            print(f"[Optuna] level2_gate score={best.value:.4f} trials={len(study.trials)}")
        return params, float(best.value)

    optimizer_instance._run_bo = types.MethodType(_optuna_run_bo, optimizer_instance)


# ─────────────────────────────────────────────────────────────────────────────
# 3. hmm_regime.py — TransitionMatrixOptimizer
# ─────────────────────────────────────────────────────────────────────────────

def _patch_hmm_regime() -> None:
    import hmm_regime as _hmm_mod
    from hmm_regime import (
        _params_from_matrix, _make_matrix_from_params,
        _enforce_constraints, _is_valid_matrix, _MIN_OBSERVATIONS,
        learn_empirical_matrix,
    )
    _OrigTMO = _hmm_mod.TransitionMatrixOptimizer

    class _OptunaTMO(_OrigTMO):
        def fit(self, rdc_series):
            if not _OPTUNA_OK:
                return super().fit(rdc_series)

            obs = rdc_series.values.astype(float)
            obs = np.nan_to_num(obs, nan=0.0)
            if len(obs) < _MIN_OBSERVATIONS:
                warnings.warn(
                    f"[HMM] TransitionMatrixOptimizer: only {len(obs)} obs. "
                    "Returning empirical matrix."
                )
                return learn_empirical_matrix(rdc_series, verbose=self.verbose)

            empirical   = learn_empirical_matrix(
                rdc_series, n_restarts=self.n_hmm_restarts,
                n_iter=50, random_state=self.random_state,
            )
            baseline_ll = self._evaluate(obs, empirical)
            self.baseline_ll_ = baseline_ll
            base_params = _params_from_matrix(empirical)
            # NOTE: _params_from_matrix returns 7 values:
            #   [p0,p1] (row 0) + [p2,p3,p4] (row 1) + [p5,p6] (row 2) = 7
            # BUG FIX: original used only 6 keys — missing "r1l2" for row 1 param 2.
            study = _study(f"hmm_transition_{_INSTRUMENT}")

            def _obj(trial):
                p = np.array([
                    trial.suggest_float("r0l0", -3.0, 3.0),
                    trial.suggest_float("r0l1", -3.0, 3.0),
                    trial.suggest_float("r1l0", -3.0, 3.0),
                    trial.suggest_float("r1l1", -3.0, 3.0),
                    trial.suggest_float("r1l2", -3.0, 3.0),  # ← ADDED
                    trial.suggest_float("r2l0", -3.0, 3.0),
                    trial.suggest_float("r2l1", -3.0, 3.0),
                ])
                n_done = len(study.trials)
                scale  = self.perturbation_scale * max(
                    0.1, 1.0 - 0.5 * n_done / max(self.n_iterations, 1)
                )
                matrix = _enforce_constraints(
                    _make_matrix_from_params(base_params + p * scale)
                )
                valid, _ = _is_valid_matrix(matrix)
                if not valid:
                    return baseline_ll - 1.0
                return self._evaluate(obs, matrix)

            study.optimize(_obj, n_trials=self.n_iterations,
                           show_progress_bar=self.verbose, gc_after_trial=False)

            completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
            if not completed:
                self.best_matrix_ = empirical
                self.best_ll_     = baseline_ll
                self.improvement_ = 0.0
                return empirical

            best_trial  = study.best_trial
            best_p      = np.array([
                best_trial.params[k]
                for k in ["r0l0", "r0l1", "r1l0", "r1l1", "r1l2", "r2l0", "r2l1"]
            ])
            best_matrix = _enforce_constraints(
                _make_matrix_from_params(base_params + best_p * self.perturbation_scale)
            )
            self.best_matrix_ = best_matrix
            self.best_ll_     = float(best_trial.value)
            self.improvement_ = self.best_ll_ - baseline_ll
            self.n_valid_     = len(completed)

            if self.verbose:
                print(f"[Optuna] hmm_transition best_ll={self.best_ll_:.2f} "
                      f"improvement={self.improvement_:+.2f} trials={len(study.trials)}")
            return best_matrix

    _hmm_mod.TransitionMatrixOptimizer = _OptunaTMO


# ─────────────────────────────────────────────────────────────────────────────
# 4. config.py — bic_select_n_states
# ─────────────────────────────────────────────────────────────────────────────

def _patch_bic_select() -> None:
    import config as _cfg_mod
    _orig = _cfg_mod.bic_select_n_states

    def _optuna_bic(
        rdc_series,
        n_states_candidates=(2, 3, 4),
        n_restarts=10, n_iter=200, random_state=42,
    ):
        result = _orig(
            rdc_series,
            n_states_candidates=n_states_candidates,
            n_restarts=n_restarts, n_iter=n_iter,
            random_state=random_state,
        )
        if not _OPTUNA_OK:
            return result

        study = _study(f"bic_state_selection_{_INSTRUMENT}", direction="minimize")
        dist  = optuna.distributions.IntDistribution(2, 6)
        for n_states, bic_val in result["bic"].items():
            if bic_val == float("inf"):
                continue
            try:
                _add_completed_trial(
                    study=study,
                    params={"n_states": int(n_states)},
                    distributions={"n_states": dist},
                    value=float(bic_val),
                )
            except Exception:
                pass
        return result

    _cfg_mod.bic_select_n_states = _optuna_bic


# ─────────────────────────────────────────────────────────────────────────────
# 5. neural_net.py — ESN RidgeCV alpha
# ─────────────────────────────────────────────────────────────────────────────

def _patch_esn_ridge() -> None:
    import neural_net as _nn_mod
    _OrigESN = _nn_mod.EchoStateNetwork

    class _OptunaESN(_OrigESN):
        def fit(self, X, y):
            result = super().fit(X, y)
            if not _OPTUNA_OK or self.W_out_ is None:
                return result
            selected_alpha = float(getattr(self.W_out_, "alpha_", float("nan")))
            if not np.isfinite(selected_alpha):
                return result
            try:
                loo_score = float(getattr(self.W_out_, "best_score_", 0.0))
                study     = _study(f"esn_ridge_alpha_{_INSTRUMENT}", direction="maximize")
                dist      = optuna.distributions.FloatDistribution(-3.0, 2.0)
                _add_completed_trial(
                    study=study,
                    params={"log_alpha": float(np.log10(selected_alpha + 1e-12))},
                    distributions={"log_alpha": dist},
                    value=loo_score,
                )
            except Exception:
                pass
            return result

    _nn_mod.EchoStateNetwork = _OptunaESN


# ─────────────────────────────────────────────────────────────────────────────
# 6. neural_net.py — ga_init_mlp_weights
# ─────────────────────────────────────────────────────────────────────────────

def _patch_ga_mlp() -> None:
    import neural_net as _nn_mod
    _orig_ga = _nn_mod.ga_init_mlp_weights

    def _optuna_ga(
        mlp, X, y,
        n_individuals=20, n_generations=15,
        mutation_sigma=0.05, eval_fraction=0.30,
        random_state=42,
    ):
        result = _orig_ga(
            mlp, X, y,
            n_individuals=n_individuals, n_generations=n_generations,
            mutation_sigma=mutation_sigma, eval_fraction=eval_fraction,
            random_state=random_state,
        )
        if not _OPTUNA_OK:
            return result
        try:
            rng_e  = np.random.default_rng(random_state + 7)
            n_eval = max(20, int(len(X) * eval_fraction))
            idx_e  = rng_e.choice(len(X), size=n_eval, replace=False)
            preds  = mlp.predict(X[idx_e])
            mse    = float(np.mean((preds - y[idx_e]) ** 2))
            study  = _study(f"ga_mlp_init_{_INSTRUMENT}", direction="maximize")
            dists  = {
                "n_generations":  optuna.distributions.IntDistribution(5, 50),
                "n_individuals":  optuna.distributions.IntDistribution(5, 50),
                "mutation_sigma": optuna.distributions.FloatDistribution(0.01, 0.30),
            }
            _add_completed_trial(
                study=study,
                params={
                    "n_generations":  int(n_generations),
                    "n_individuals":  int(n_individuals),
                    "mutation_sigma": float(mutation_sigma),
                },
                distributions=dists,
                value=-mse,
            )
        except Exception:
            pass
        return result

    _nn_mod.ga_init_mlp_weights = _optuna_ga


# ─────────────────────────────────────────────────────────────────────────────
# Master entry point
# ─────────────────────────────────────────────────────────────────────────────

def patch_all(
    pipeline_instance,
    storage_path: str = "db.sqlite3",
    instrument:   str = "eurusd",
) -> None:
    """
    Instrument all optimization loops and write every trial to storage_path.

    Args:
        pipeline_instance:  TradingPipeline (or any object with .level2_opt)
        storage_path:       SQLite file — use the same name as your VS Code db
        instrument:         Appended to study names ("eurusd", "gbpusd", ...)
    """
    global _STORAGE_URL, _INSTRUMENT

    if not _OPTUNA_OK:
        _warn_missing()
        return

    _STORAGE_URL = f"sqlite:///{storage_path}"
    _INSTRUMENT  = instrument

    _patch_dc_framework()
    _patch_bic_select()
    _patch_hmm_regime()
    _patch_esn_ridge()
    _patch_ga_mlp()

    if hasattr(pipeline_instance, 'level2_opt'):
        _patch_level2(pipeline_instance.level2_opt)

    if getattr(pipeline_instance, 'verbose', False):
        print(f"\n[optuna_integration] All optimization loops patched.")
        print(f"  Storage  : {_STORAGE_URL}")
        studies = [
            f"dc_theta_alpha_{instrument}",
            f"level2_gate_{instrument}",
            f"hmm_transition_{instrument}",
            f"bic_state_selection_{instrument}",
            f"esn_ridge_alpha_{instrument}",
            f"ga_mlp_init_{instrument}",
        ]
        for s in studies:
            print(f"    • {s}")
        print(f"  Dashboard: optuna-dashboard sqlite:///{storage_path}\n")


# ─────────────────────────────────────────────────────────────────────────────
# Utility
# ─────────────────────────────────────────────────────────────────────────────

def print_summary(storage_path: str = "db.sqlite3") -> None:
    """Print all studies and trial counts from the database."""
    if not _OPTUNA_OK:
        _warn_missing()
        return
    try:
        summaries = optuna.get_all_study_summaries(storage=f"sqlite:///{storage_path}")
    except Exception as e:
        print(f"[optuna_integration] Could not read {storage_path}: {e}")
        return
    if not summaries:
        print(f"No studies yet in {storage_path}. Run the pipeline first.")
        return
    print(f"\n{'─'*65}")
    print(f"  {storage_path}")
    print(f"{'─'*65}")
    for s in sorted(summaries, key=lambda x: x.study_name):
        best = f"  best={s.best_trial.value:.5f}" if s.best_trial else ""
        print(f"  {s.study_name:<45} {s.n_trials:>5} trials{best}")
    print(f"{'─'*65}\n")