# Sequence channel and sequence baselines: windowed causal Transformer / DKT / SAKT.

from __future__ import annotations

import numpy as np

from ... import common as C

LOG = C.get_logger("model.PGKT.backbone")

MODES = ("none", "resid", "resid_plus_time", "full", "full_core")
_BANK_CACHE: dict[str, object] = {}
_DEVICE: str | None = None


def device() -> str:
    global _DEVICE
    if _DEVICE is None:
        import os

        import torch

        # Optional override: PGKT_DEVICE=cpu/cuda; otherwise prefer CUDA when available.
        want = os.environ.get("PGKT_DEVICE", "").strip()
        if want:
            _DEVICE = want
        else:
            _DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        LOG.info("torch 设备：%s", _DEVICE)
    return _DEVICE


def seed_torch(seed: int) -> None:
    import torch

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_scheduler(opt, block: dict, epochs: int):
    if not bool(block.get("cosine", False)):
        return None
    import torch

    return torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, int(epochs)), eta_min=float(block.get("lr_min", 0.0)))


def bank_of(dataset: str):
    from ..core.dataset import SequenceBank

    if dataset not in _BANK_CACHE:
        _BANK_CACHE[dataset] = SequenceBank.open(dataset)
    return _BANK_CACHE[dataset]


def numeric_cols(panel, mode: str, core_term: np.ndarray | None = None,
                 dt_min: np.ndarray | None = None) -> np.ndarray:
    from . import calib

    if mode not in MODES:
        raise ValueError(f"未知 mode: {mode}")
    cols = []
    if mode in ("full", "full_core"):
        cols.append(calib.logit(np.asarray(panel.u_ability, dtype=np.float64)))
        cols.append(calib.logit(np.asarray(panel.i_diff, dtype=np.float64)))
    if mode in ("resid", "resid_plus_time", "full", "full_core"):
        cols.append(np.log1p(np.asarray(panel.t_days, dtype=np.float64)))
    if mode in ("resid_plus_time", "full", "full_core"):
        cols.append(np.log1p(np.asarray(panel.n_prior, dtype=np.float64)))
        cols.append(np.log1p(np.asarray(panel.gap_min, dtype=np.float64)))
    if mode == "full":
        d = np.zeros(len(panel)) if dt_min is None else np.asarray(dt_min, dtype=np.float64)
        cols.append(np.log1p(np.maximum(d, 0.0)))
    if mode == "full_core" and core_term is None:
        raise ValueError('mode="full_core" 需要 core_term（结构核逐行时间项）')
    if mode == "full_core":
        cols.append(np.asarray(core_term, dtype=np.float64))
    if not cols:
        return np.zeros((len(panel), 0), dtype=np.float32)
    X = np.column_stack(cols)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def build_windows(
    view,
    cfg: dict,
    mode: str = "resid",
    users: np.ndarray | None = None,
    max_windows_per_user: int | None = None,
    seed: int = 0,
    core_term: np.ndarray | None = None,
) -> list[dict]:
    panel = view.panel
    n = len(panel)
    if n == 0:
        return []
    bb = cfg["backbone"]
    block = int(bb["block"])
    ctx = int(bb["context"])

    bank = bank_of(C.dataset_of(view.platform))
    dt_rows = None
    if mode == "full":
        dt_ms = np.asarray(bank.arrays["dt_ms"], dtype=np.float64)
        base_all = np.asarray(bank.offsets, dtype=np.int64)[np.asarray(panel.user, dtype=np.int64)]
        dt_rows = dt_ms[base_all + np.asarray(panel.event_pos, dtype=np.int64)] / 60_000.0
    x_num = numeric_cols(panel, mode, core_term=core_term, dt_min=dt_rows)

    order = np.lexsort((np.asarray(panel.event_pos), np.asarray(panel.user)))
    u_sorted = np.asarray(panel.user)[order]
    starts = np.flatnonzero(np.r_[True, u_sorted[1:] != u_sorted[:-1]])
    ends = np.r_[starts[1:], order.size]

    is_train = view.train
    keep_users = None if users is None else np.isin(np.asarray(panel.user), users)
    rng = np.random.default_rng(seed)

    windows: list[dict] = []
    for s, e in zip(starts, ends):
        idx = order[s:e]
        T = idx.size
        if T == 0 or (keep_users is not None and not keep_users[idx[0]]):
            continue
        starts_w = list(range(0, T, block))
        cap = int(max_windows_per_user) if max_windows_per_user is not None else None
        if cap is not None and len(starts_w) > cap and bool(is_train[idx[0]]):
            pick = rng.choice(len(starts_w), cap, replace=False)
            starts_w = sorted(starts_w[int(i)] for i in pick)
        for st in starts_w:
            c0 = max(0, st - ctx)
            c1 = min(st + block, T)
            if c1 <= c0:
                continue
            rows = idx[c0:c1]
            base = int(bank.offsets[int(panel.user[rows[0]])])
            pos = np.asarray(panel.event_pos)[rows].astype(np.int64)
            prev = np.zeros(pos.size, dtype=np.int64)
            has = pos > 0
            if has.any():
                pc = np.asarray(bank.arrays["correct"])[base + pos[has] - 1].astype(np.int64)
                prev[has] = np.where(pc == 1, 2, np.where(pc == 0, 1, 0))
            windows.append({
                "rows": rows.astype(np.int64),
                "item": (np.asarray(panel.item)[rows] + 1).clip(min=0).astype(np.int64),
                "kc": np.asarray(panel.kc)[rows].astype(np.int64),
                "prev": prev,
                "num": x_num[rows],
                "y": np.asarray(panel.y)[rows].astype(np.float32),
                "pred_from": int(st - c0),
                "train_user": bool(is_train[rows[0]]),
            })
    LOG.info("窗口：%d 个（block=%d, ctx=%d, mode=%s）", len(windows), block, ctx, mode)
    return windows


def make_model(n_items: int, n_kc: int, n_num: int, cfg: dict, arch: str = "transformer"):
    import torch
    from torch import nn

    bb = cfg["backbone"]

    class TransformerKT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            dm = int(bb["d_model"])
            self.item_emb = nn.Embedding(n_items + 2, min(48, dm), padding_idx=0)
            self.kc_emb = nn.Embedding(n_kc + 2, min(24, dm), padding_idx=0)
            self.prev_emb = nn.Embedding(3, 8)
            self.num_proj = nn.Linear(n_num, max(8, dm // 4)) if n_num else None
            inp = min(48, dm) + min(24, dm) + 8 + (max(8, dm // 4) if n_num else 0)
            self.inp = nn.Linear(inp, dm)
            self.pos = nn.Embedding(int(bb["max_seq"]) + 8, dm)
            layer = nn.TransformerEncoderLayer(
                d_model=dm, nhead=int(bb["nhead"]), dim_feedforward=2 * dm,
                dropout=float(bb["dropout"]), batch_first=True, norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, int(bb["layers"]), enable_nested_tensor=False)
            self.norm = nn.LayerNorm(dm)
            self.head = nn.Linear(dm, 1)

        def forward(self, item, kc, prev, num, mask):
            t = item.shape[1]
            parts = [self.item_emb(item), self.kc_emb(kc + 1), self.prev_emb(prev)]
            if self.num_proj is not None:
                parts.append(self.num_proj(num))
            h = self.inp(torch.cat(parts, dim=-1))
            h = h + self.pos(torch.arange(t, device=item.device)).unsqueeze(0)
            causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=item.device), diagonal=1)
            h = self.encoder(h, mask=causal, src_key_padding_mask=~mask)
            return self.head(self.norm(h)).squeeze(-1)

    class DKT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            dm = int(bb["d_model"])
            self.item_emb = nn.Embedding(n_items + 2, dm, padding_idx=0)
            self.kc_emb = nn.Embedding(n_kc + 2, dm // 2, padding_idx=0)
            self.prev_emb = nn.Embedding(3, dm // 4)
            self.drop = nn.Dropout(float(bb["dropout"]))
            self.rnn = nn.LSTM(dm + dm // 2 + dm // 4 + (max(8, dm // 4) if n_num else 0),
                               dm, num_layers=1, batch_first=True)
            self.num_proj = nn.Linear(n_num, max(8, dm // 4)) if n_num else None
            self.head = nn.Linear(dm, 1)

        def forward(self, item, kc, prev, num, mask):
            parts = [self.item_emb(item), self.kc_emb(kc + 1), self.prev_emb(prev)]
            if self.num_proj is not None:
                parts.append(self.num_proj(num))
            h, _ = self.rnn(self.drop(torch.cat(parts, dim=-1)))
            return self.head(h).squeeze(-1).masked_fill(~mask, 0.0)

    class SAKT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            dm = int(bb["d_model"])
            self.item_emb = nn.Embedding(n_items + 2, dm, padding_idx=0)
            self.prev_emb = nn.Embedding(3, dm)
            self.num_proj = nn.Linear(n_num, dm) if n_num else None
            self.pos = nn.Embedding(int(bb["max_seq"]) + 8, dm)
            self.attn = nn.ModuleList([
                nn.MultiheadAttention(dm, int(bb["nhead"]), dropout=float(bb["dropout"]),
                                      batch_first=True)
                for _ in range(int(bb["layers"]))
            ])
            self.ffn = nn.ModuleList([
                nn.Sequential(nn.Linear(dm, 2 * dm), nn.GELU(), nn.Linear(2 * dm, dm))
                for _ in range(int(bb["layers"]))
            ])
            self.nq = nn.ModuleList([nn.LayerNorm(dm) for _ in range(int(bb["layers"]))])
            self.nkv = nn.ModuleList([nn.LayerNorm(dm) for _ in range(int(bb["layers"]))])
            self.head = nn.Linear(dm, 1)

        def forward(self, item, kc, prev, num, mask):
            t = item.shape[1]
            k = self.item_emb(item) + self.prev_emb(prev)
            v = k
            if self.num_proj is not None:
                k = k + self.num_proj(num)
            h = self.item_emb(item) + self.pos(torch.arange(t, device=item.device)).unsqueeze(0)
            causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=item.device), diagonal=1)
            for attn, ffn, nq, nkv in zip(self.attn, self.ffn, self.nq, self.nkv):
                a, _ = attn(nq(h), nkv(k), v, attn_mask=causal,
                            key_padding_mask=~mask, need_weights=False)
                h = h + a
                h = h + ffn(h)
            return self.head(h).squeeze(-1).masked_fill(~mask, 0.0)

    if arch == "dkt":
        return DKT()
    if arch == "sakt":
        return SAKT()
    return TransformerKT()


def _pad(windows, idx, mu, sd, dev=None):
    import torch

    b = len(idx)
    t = max(windows[i]["item"].size for i in idx)
    n_num = windows[idx[0]]["num"].shape[1]
    item = np.zeros((b, t), np.int64)
    kc = np.zeros((b, t), np.int64)
    prev = np.zeros((b, t), np.int64)
    num = np.zeros((b, t, n_num), np.float32)
    y = np.zeros((b, t), np.float32)
    mask = np.zeros((b, t), bool)
    pred = np.zeros((b, t), bool)
    for r, i in enumerate(idx):
        g = windows[i]
        L = g["item"].size
        item[r, :L] = g["item"]
        kc[r, :L] = g["kc"]
        prev[r, :L] = g["prev"]
        num[r, :L] = (g["num"] - mu) / sd
        y[r, :L] = g["y"]
        mask[r, :L] = True
        pred[r, g["pred_from"]:L] = True
    return tuple(torch.from_numpy(a).to(dev) if dev is not None else torch.from_numpy(a)
                 for a in (item, kc, prev, num, y, mask, pred))


def _norm_stats(windows, idx) -> tuple[np.ndarray, np.ndarray]:
    n_num = windows[idx[0]]["num"].shape[1]
    if n_num == 0:
        return np.zeros(0, np.float32), np.ones(0, np.float32)
    allx = np.concatenate([windows[i]["num"] for i in idx], axis=0)
    return allx.mean(axis=0), allx.std(axis=0) + 1e-6


def train_seq(
    windows: list[dict], cfg: dict, row_weight: np.ndarray | None = None,
    arch: str = "transformer", seed: int | None = None, epochs: int | None = None,
    n_items: int | None = None, n_kc: int | None = None,
) -> tuple[object, np.ndarray, np.ndarray, list[dict]]:
    import torch

    bb = cfg["backbone"]
    seed = int(bb["seed"] if seed is None else seed)
    seed_torch(seed)
    np.random.seed(seed)
    tr = [i for i, w in enumerate(windows) if w["train_user"]]
    if not tr:
        raise ValueError("没有训练窗口")
    mu, sd = _norm_stats(windows, tr)
    ni = int(n_items if n_items is not None else max(int(w["item"].max()) for w in windows) + 1)
    nk = int(n_kc if n_kc is not None else max(int(w["kc"].max()) for w in windows) + 1)
    model = make_model(ni, nk, windows[tr[0]]["num"].shape[1], cfg, arch=arch)
    dev = device()
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=float(bb["lr"]), weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    bs = int(bb["batch_windows"])
    n_ep = int(epochs if epochs is not None else bb["n_epochs"])
    sched = make_scheduler(opt, bb, n_ep)
    lossf = torch.nn.functional.binary_cross_entropy_with_logits
    hist = []
    for ep in range(n_ep):
        model.train()
        perm = rng.permutation(np.asarray(tr))
        tot, cnt = 0.0, 0.0
        for s in range(0, perm.size, bs):
            idx = perm[s:s + bs].tolist()
            if not idx:
                continue
            item, kc, prev, num, y, mask, pred = _pad(windows, idx, mu, sd, dev)
            z = model(item, kc, prev, num, mask)
            if row_weight is None:
                ww = pred.float()
            else:
                wmat = np.zeros(tuple(pred.shape), dtype=np.float32)
                for r, i in enumerate(idx):
                    rows = windows[i]["rows"]
                    wmat[r, windows[i]["pred_from"]:rows.size] = row_weight[rows[windows[i]["pred_from"]:]]
                ww = torch.from_numpy(wmat).to(dev) * pred.float()
            raw = lossf(z, y, reduction="none")
            loss = (raw * ww).sum() / ww.sum().clamp_min(1e-6)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.detach()) * float(ww.sum())
            cnt += float(ww.sum())
        hist.append({"epoch": ep + 1, "loss": tot / max(cnt, 1.0),
                     "lr": float(opt.param_groups[0]["lr"])})
        LOG.info("序列 %s epoch %d/%d loss=%.5f lr=%.2e", arch, ep + 1, n_ep,
                 hist[-1]["loss"], hist[-1]["lr"])
        if sched is not None:
            sched.step()
    return model, mu, sd, hist


def predict_seq(
    model, windows: list[dict], n_rows: int, mu: np.ndarray, sd: np.ndarray,
    batch: int = 64,
) -> np.ndarray:
    import torch

    out = np.full(int(n_rows), np.nan, dtype=np.float64)
    model.eval()
    dev = next(model.parameters()).device
    with torch.no_grad():
        for s in range(0, len(windows), batch):
            idx = list(range(s, min(s + batch, len(windows))))
            item, kc, prev, num, _, mask, pred = _pad(windows, idx, mu, sd, dev)
            z = model(item, kc, prev, num, mask).cpu().numpy()
            pm = pred.cpu().numpy()
            for r, i in enumerate(idx):
                L = windows[i]["rows"].size
                keep = pm[r][:L]
                out[windows[i]["rows"][keep]] = z[r][:L][keep]
    return out
