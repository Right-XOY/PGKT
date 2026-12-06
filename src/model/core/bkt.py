# Standard BKT baseline: two-state HMM with Baum-Welch (EM) fitted per knowledge component.

from __future__ import annotations

import numpy as np

from .dataset import pad_batch

EPS = 1e-4
MAX_PROB = 1.0 - 1e-3


def _emission(obs: np.ndarray, guess: float, slip: float) -> np.ndarray:
    b = np.empty(obs.shape + (2,), dtype=np.float64)
    b[..., 0] = np.where(obs == 1, guess, 1.0 - guess)
    b[..., 1] = np.where(obs == 1, 1.0 - slip, slip)
    return b


def _forward(obs, mask, pi, A, b):
    B, T = obs.shape
    a = np.zeros((B, T, 2))
    c = np.ones((B, T))
    prev = np.broadcast_to(pi, (B, 2)).copy()
    for t in range(T):
        at = (prev if t == 0 else prev @ A) * b[:, t, :]
        at = np.where(mask[:, t : t + 1], at, prev)
        s = np.maximum(at.sum(axis=1, keepdims=True), 1e-300)
        a[:, t, :] = at / s
        c[:, t] = np.where(mask[:, t], s[:, 0], 1.0)
        prev = a[:, t, :]
    return a, c


def _backward(b, mask, A, c):
    B, T = b.shape[0], b.shape[1]
    bt = np.zeros((B, T, 2))
    bt[:, T - 1, :] = 1.0
    for t in range(T - 2, -1, -1):
        term = (b[:, t + 1, :] * bt[:, t + 1, :]) / np.maximum(c[:, t + 1 : t + 2], 1e-300)
        v = term @ A.T
        bt[:, t, :] = np.where(mask[:, t + 1 : t + 2], v, 1.0)
    return bt


def _sufficient_stats(obs, mask, params):
    l0, learn, guess, slip = params
    pi = np.array([1.0 - l0, l0])
    A = np.array([[1.0 - learn, learn], [0.0, 1.0]])
    b = _emission(obs, guess, slip)

    a, c = _forward(obs, mask, pi, A, b)
    bt = _backward(b, mask, A, c)

    loglik = np.log(np.maximum(c, 1e-300))[mask].sum()

    gamma = a * bt
    gamma = gamma / np.maximum(gamma.sum(axis=2, keepdims=True), 1e-300)
    m = mask.astype(np.float64)

    l0_num = (gamma[:, 0, 1] * m[:, 0]).sum()

    if obs.shape[1] > 1:
        xi01 = (
            a[:, :-1, 0]
            * A[0, 1]
            * b[:, 1:, 1]
            * bt[:, 1:, 1]
            / np.maximum(c[:, 1:], 1e-300)
        )
        pair = (mask[:, 1:] & mask[:, :-1]).astype(np.float64)
        t_num = (xi01 * pair).sum()
        t_den = (gamma[:, :-1, 0] * pair).sum()
    else:
        t_num = t_den = 0.0

    g_den = (gamma[..., 0] * m).sum()
    g_num = (gamma[..., 0] * obs * m).sum()
    s_den = (gamma[..., 1] * m).sum()
    s_num = (gamma[..., 1] * (1.0 - obs) * m).sum()

    return l0_num, t_num, t_den, g_num, g_den, s_num, s_den, loglik


def _length_batches(seqs: list[np.ndarray], batch_size: int):
    order = np.argsort([len(s) for s in seqs], kind="stable")
    for i in range(0, len(order), batch_size):
        idx = order[i : i + batch_size]
        yield [seqs[j] for j in idx]


def _m_step(stats, n_seq, prev):
    l0_n, t_n, t_d, g_n, g_d, s_n, s_d, _ = stats
    l0 = l0_n / max(n_seq, 1.0)
    learn = t_n / t_d if t_d > 0 else prev[1]
    guess = g_n / g_d if g_d > 0 else prev[2]
    slip = s_n / s_d if s_d > 0 else prev[3]

    l0 = float(np.clip(l0, EPS, MAX_PROB))
    learn = float(np.clip(learn, EPS, MAX_PROB))
    guess = float(np.clip(guess, EPS, 0.5))
    slip = float(np.clip(slip, EPS, 0.5))
    if guess + slip >= 0.999:
        s = 0.999 / (guess + slip)
        guess, slip = guess * s, slip * s
    return np.array([l0, learn, guess, slip])


def fit_bkt(
    seqs: list[np.ndarray],
    max_iters: int = 20,
    tol: float = 1e-4,
    batch_size: int = 1024,
    init: tuple[float, float, float, float] = (0.3, 0.2, 0.2, 0.1),
    max_seqs: int | None = 2000,
    seed: int = 0,
    min_seq_len: int = 2,
) -> dict:
    data = [s for s in seqs if s.size >= min_seq_len]
    if max_seqs is not None and len(data) > max_seqs:
        rng = np.random.default_rng(seed)
        pick = rng.choice(len(data), max_seqs, replace=False)
        data = [data[i] for i in np.sort(pick)]
    if not data:
        return {"params": None, "n_seq": 0, "iters": 0, "loglik": float("nan")}

    params = np.array(init, dtype=np.float64)
    prev_ll: float | None = None
    ll = float("nan")
    iters = 0
    for it in range(max_iters):
        stats = np.zeros(8)
        for batch in _length_batches(data, batch_size):
            obs, mask = pad_batch(batch)
            stats += np.asarray(_sufficient_stats(obs, mask, params))
        ll = float(stats[7])
        params = _m_step(stats, float(len(data)), params)
        iters = it + 1
        if prev_ll is not None and abs(ll - prev_ll) <= tol * max(1.0, abs(prev_ll)):
            break
        prev_ll = ll

    return {
        "params": params,
        "n_seq": len(data),
        "iters": iters,
        "loglik": float(ll),
    }


def predict_matrix(obs: np.ndarray, mask: np.ndarray, params: np.ndarray) -> np.ndarray:
    l0, learn, guess, slip = params
    pi = np.array([1.0 - l0, l0])
    A = np.array([[1.0 - learn, learn], [0.0, 1.0]])
    b = _emission(obs, guess, slip)
    a, _ = _forward(obs, mask, pi, A, b)

    post = np.empty_like(a)
    post[:, 0, :] = np.broadcast_to(pi, (a.shape[0], 2))
    post[:, 1:, :] = a[:, :-1, :] @ A
    emit_correct = np.array([guess, 1.0 - slip])
    return post @ emit_correct


def predict_sequences(
    seqs: list[np.ndarray], params: np.ndarray, batch_size: int = 4096
) -> np.ndarray:
    order = np.argsort([len(s) for s in seqs], kind="stable")
    preds: list[np.ndarray | None] = [None] * len(seqs)
    for i in range(0, len(order), batch_size):
        idx = order[i : i + batch_size]
        batch = [seqs[j] for j in idx]
        obs, mask = pad_batch(batch)
        p = predict_matrix(obs, mask, params)
        for pos, (j, s) in enumerate(zip(idx, batch)):
            preds[j] = p[pos, : s.size]
    out = [p for p in preds if p is not None]
    return np.concatenate(out) if out else np.zeros(0)


def metrics(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> dict:
    y = y.astype(np.float64)
    p = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)

    nll = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    acc = float(np.mean((p >= 0.5) == (y >= 0.5)))

    auc = float("nan")
    if len(np.unique(y)) > 1:
        from sklearn.metrics import roc_auc_score

        auc = float(roc_auc_score(y, p))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for k in range(n_bins):
        m = idx == k
        if not m.any():
            continue
        ece += m.mean() * abs(y[m].mean() - p[m].mean())

    return {"auc": auc, "nll": nll, "acc": acc, "ece": float(ece), "n": int(y.size)}
