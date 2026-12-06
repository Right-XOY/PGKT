# Fixed practice-law forms: three-part logit (law + nuisance) design matrices, fitting, NLL eval.

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .panel import Panel

_SCALES = {
    "log_n": np.log1p(50.0),
    "n": 50.0,
    "sqrt_n": np.sqrt(50.0),
    "log_t": np.log1p(30.0),
    "t": 30.0,
    "log_gap": np.log1p(60.0),
    "gap": 60.0,
}
_TERM_FN: dict[str, Callable[[Panel], np.ndarray]] = {
    "log_n": lambda p: np.log1p(p.n_prior) / _SCALES["log_n"],
    "n": lambda p: p.n_prior / _SCALES["n"],
    "sqrt_n": lambda p: np.sqrt(p.n_prior) / _SCALES["sqrt_n"],
    "log_t": lambda p: np.log1p(p.t_days) / _SCALES["log_t"],
    "t": lambda p: p.t_days / _SCALES["t"],
    "log_gap": lambda p: np.log1p(p.gap_min) / _SCALES["log_gap"],
    "gap": lambda p: p.gap_min / _SCALES["gap"],
    "exp_gap_1d": lambda p: np.exp(-p.gap_min / 1440.0),
    "exp_gap_7d": lambda p: np.exp(-p.gap_min / 10080.0),
}

_ABILITY_SCALE = 20.0
_DIFF_SCALE = 20.0


@dataclass(frozen=True)
class Form:
    name: str
    terms: tuple[str, ...]
    claim: str
    fns: tuple[Callable[[Panel], np.ndarray], ...] = ()

    @property
    def n_params(self) -> int:
        return len(self.fns) if self.fns else len(self.terms)


FORMS: tuple[Form, ...] = (
    Form("practice_log", ("log_n",), "幂律练习效应（Newell & Rosenbloom）"),
    Form("practice_lin", ("n",), "线性练习效应"),
    Form("practice_sqrt", ("sqrt_n",), "平方根练习效应"),
    Form("power_memory", ("log_n", "log_gap"), "幂律练习 + 幂律遗忘（Wickelgren 简化）"),
    Form("exp_forget_1d", ("log_n", "exp_gap_1d"), "幂律练习 + 日尺度指数遗忘"),
    Form("exp_forget_7d", ("log_n", "exp_gap_7d"), "幂律练习 + 周尺度指数遗忘"),
    Form("wickelgren", ("log_n", "log_gap", "gap"), "Wickelgren 记忆强度式"),
    Form("spacing", ("log_n", "log_gap", "log_t"), "练习 + 间隔 + 学习龄"),
)

FORMS_BY_NAME = {f.name: f for f in FORMS}
NULL_FORM = Form("null", (), "零信息基线：截距 + 能力 + 难度")


def design_law(panel: Panel, form: Form) -> np.ndarray:
    if form.fns:
        return np.column_stack([_apply(fn, panel) for fn in form.fns])
    if not form.terms:
        return np.zeros((len(panel), 0), dtype=np.float64)
    return np.column_stack([_TERM_FN[t](panel) for t in form.terms])


def _apply(fn: Callable[[Panel], np.ndarray], panel: Panel) -> np.ndarray:
    out = np.asarray(fn(panel), dtype=np.float64)
    if out.shape != (len(panel),):
        out = np.broadcast_to(out, (len(panel),)).astype(np.float64, copy=True)
    return np.where(np.isfinite(out), out, 0.0)


def design_ctrl(panel: Panel) -> np.ndarray:
    return np.column_stack(
        [panel.u_ability * _ABILITY_SCALE, panel.i_diff * _DIFF_SCALE]
    )


def _expit(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def nll(y: np.ndarray, z: np.ndarray) -> float:
    p = np.clip(_expit(z), 1e-9, 1.0 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def _subsample(n: int, max_rows: int | None, seed: int) -> np.ndarray | None:
    if max_rows is None or n <= max_rows:
        return None
    rng = np.random.default_rng(seed)
    return rng.choice(n, max_rows, replace=False)


def fit(panel: Panel, form: Form, max_rows: int | None = None, seed: int = 0) -> dict:
    idx = _subsample(len(panel), max_rows, seed)
    if idx is not None:
        panel = panel.subset(idx)
    Xl = design_law(panel, form)
    Xc = design_ctrl(panel)
    y = panel.y.astype(np.float64)

    if Xl.shape[1] == 0:
        b, c = refit_nuisance(panel, form, np.zeros(0))
        return {"law": np.zeros(0), "ctrl": c, "intercept": b, "n_rows": int(len(panel))}

    X = np.hstack([Xl, Xc])
    coef, intercept = fit_logistic(X, y)
    k = Xl.shape[1]
    return {
        "law": coef[:k],
        "ctrl": coef[k:],
        "intercept": intercept,
        "n_rows": int(y.size),
    }


def refit_nuisance(
    panel: Panel, form: Form, law_slopes: np.ndarray, ridge: float = 1e-6
) -> tuple[float, np.ndarray]:
    z_law = design_law(panel, form) @ law_slopes if law_slopes.size else np.zeros(len(panel))
    Z = design_ctrl(panel)
    X = np.column_stack([np.ones(len(panel)), Z])
    y = panel.y.astype(np.float64)
    n = float(len(panel))

    beta = np.zeros(X.shape[1])
    for _ in range(100):
        p = _expit(z_law + X @ beta)
        g = X.T @ (p - y) / n
        w = p * (1.0 - p)
        H = (X * w[:, None]).T @ X / n + ridge * np.eye(X.shape[1])
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        beta -= step
        if float(np.max(np.abs(step))) < 1e-9:
            break
    return float(beta[0]), beta[1:]


def predict_z(
    panel: Panel, form: Form, law: np.ndarray, ctrl: np.ndarray, intercept: float
) -> np.ndarray:
    z = np.full(len(panel), float(intercept))
    if law.size:
        z = z + design_law(panel, form) @ law
    if ctrl.size:
        z = z + design_ctrl(panel) @ ctrl
    return z


def nll_of(
    panel: Panel, form: Form, law: np.ndarray, ctrl: np.ndarray, intercept: float
) -> float:
    return nll(panel.y.astype(np.float64), predict_z(panel, form, law, ctrl, intercept))


def nuisance_baseline(panel: Panel) -> tuple[float, np.ndarray]:
    return refit_nuisance(panel, NULL_FORM, np.zeros(0))


def intercept_only(y: np.ndarray) -> float:
    p = np.clip(float(np.mean(y)), 1e-6, 1.0 - 1e-6)
    return float(np.log(p / (1.0 - p)))


def fit_logistic(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    from sklearn.linear_model import LogisticRegression

    if y.min() == y.max():
        return np.zeros(X.shape[1]), intercept_only(y)

    lr = LogisticRegression(penalty="l2", C=1e4, solver="lbfgs", max_iter=2000, tol=1e-8)
    lr.fit(X, y)
    if int(lr.n_iter_[0]) >= lr.max_iter:
        lr = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=2000, tol=1e-8)
        lr.fit(X, y)
    return lr.coef_[0].astype(np.float64), float(lr.intercept_[0])
