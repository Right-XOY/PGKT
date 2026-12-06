# Four-term additive head: logit = a_u + b_i + g_k(n) + r_t.

from __future__ import annotations

import numpy as np

from ... import common as C

LOG = C.get_logger("model.PGKT.addhead")


def _batch_arrays(view, windows, idx, mu, sd, dev=None):
    import torch

    panel = view.panel
    from . import calib

    b = len(idx)
    t = max(windows[i]["item"].size for i in idx)
    n_num = windows[idx[0]]["num"].shape[1]
    out = {k: np.zeros((b, t), dt) for k, dt in (
        ("item", np.int64), ("kc", np.int64), ("prev", np.int64),
        ("u", np.float32), ("i", np.float32),
        ("n", np.float32), ("y", np.float32),
    )}
    out["num"] = np.zeros((b, t, n_num), np.float32)
    valid = np.zeros((b, t), bool)
    mask = np.zeros((b, t), bool)
    pred = np.zeros((b, t), bool)
    n_prior = np.asarray(panel.n_prior)
    for r, i in enumerate(idx):
        g = windows[i]
        L = g["item"].size
        rows = g["rows"]
        out["item"][r, :L] = g["item"]
        out["kc"][r, :L] = g["kc"]
        out["prev"][r, :L] = g["prev"]
        out["num"][r, :L] = (g["num"] - mu) / sd
        out["u"][r, :L] = calib.logit(np.asarray(panel.u_ability, dtype=np.float64)[rows])
        out["i"][r, :L] = calib.logit(np.asarray(panel.i_diff, dtype=np.float64)[rows])
        out["n"][r, :L] = n_prior[rows].astype(np.float32)
        valid[r, :L] = n_prior[rows] > 0
        out["y"][r, :L] = g["y"]
        mask[r, :L] = True
        pred[r, g["pred_from"]:L] = True
    out["valid"] = valid
    out["mask"] = mask
    out["pred"] = pred
    return {k: (torch.from_numpy(v).to(dev) if dev is not None else torch.from_numpy(v))
            for k, v in out.items()}


def joint_model(state, cfg, n_items: int, n_kc: int, n_num: int,
                use_core: bool = True, use_res: bool = True,
                arch: str = "transformer", requires_grad: bool = True):
    import torch
    from torch import nn

    from . import backbone, curves

    core = curves.core_module(state, cfg, requires_grad=requires_grad)
    res = backbone.make_model(n_items, n_kc, n_num, cfg, arch=arch) if use_res else None
    wa = nn.Parameter(torch.tensor(float(state["wa"]), dtype=torch.float32))
    wb = nn.Parameter(torch.tensor(float(state["wb"]), dtype=torch.float32))
    for p in (wa, wb):
        p.requires_grad_(requires_grad)

    class Joint(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.core = core
            self.res = res
            self.wa = wa
            self.wb = wb
            self.use_core = use_core
            self.use_res = use_res

        def forward(self, b):
            term = torch.zeros_like(b["y"])
            r = torch.zeros_like(b["y"])
            if self.use_core:
                term, _ = self.core(b["kc"], b["n"], b["valid"])
            if self.use_res:
                r = self.res(b["item"], b["kc"], b["prev"], b["num"], b["mask"])
            return self.wa * b["u"] + self.wb * b["i"] + term + r, term, r

    return Joint()


def _make_opt(model, s2: dict):
    import torch

    lr = float(s2["lr"])
    wd = float(s2["weight_decay"])
    mult = float(s2.get("core_lr_mult", 1.0))
    core_ids = {id(p) for p in (model.core.parameters() if getattr(model, "use_core", True) else [])}
    core, rest = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (core if id(p) in core_ids else rest).append(p)
    groups = []
    names = []
    if core:
        groups.append({"params": core, "lr": lr * mult, "weight_decay": wd})
        names.append("core")
    if rest:
        groups.append({"params": rest, "lr": lr, "weight_decay": wd})
        names.append("rest")
    if not groups:
        raise ValueError("没有可训练参数")
    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=wd)
    opt.group_names = names
    return opt


def train_joint(
    bundle, view, windows: list[dict], state: dict, cfg: dict,
    use_core: bool = True, use_res: bool = True, arch: str = "transformer",
    mode: str = "resid", row_weight: np.ndarray | None = None,
    seed: int | None = None,
) -> tuple[dict, list[dict]]:
    import torch

    from . import backbone, curves

    s2 = cfg["s2"]
    seed = int(s2["seed"] if seed is None else seed)
    backbone.seed_torch(seed)
    np.random.seed(seed)
    tr = [i for i, w in enumerate(windows) if w["train_user"]]
    if not tr:
        raise ValueError("没有训练窗口")
    mu, sd = backbone._norm_stats(windows, tr)
    n_items = int(max(int(w["item"].max()) for w in windows) + 1)

    model = joint_model(state, cfg, n_items, int(len(bundle.names)),
                        windows[tr[0]]["num"].shape[1],
                        use_core=use_core, use_res=use_res, arch=arch)
    dev = backbone.device()
    model = model.to(dev)
    opt = _make_opt(model, s2)
    rng = np.random.default_rng(seed)
    bs = int(s2["batch_windows"])
    n_ep = int(s2["epochs"])
    freeze_n = int(s2["freeze_core_epochs"]) if use_core else 0
    sched = backbone.make_scheduler(opt, s2, n_ep)
    lossf = torch.nn.functional.binary_cross_entropy_with_logits
    hist = []
    for ep in range(n_ep):
        if use_core:
            for p in model.core.parameters():
                p.requires_grad_(ep >= freeze_n)
        model.train()
        perm = rng.permutation(np.asarray(tr))
        tot, cnt = 0.0, 0.0
        for s in range(0, perm.size, bs):
            idx = perm[s:s + bs].tolist()
            if not idx:
                continue
            b = _batch_arrays(view, windows, idx, mu, sd, dev=dev)
            z, _, _ = model(b)
            if row_weight is None:
                ww = b["pred"].float()
            else:
                wmat = np.zeros(tuple(b["pred"].shape), dtype=np.float32)
                for r, i in enumerate(idx):
                    rows = windows[i]["rows"]
                    pf = windows[i]["pred_from"]
                    wmat[r, pf:rows.size] = row_weight[rows[pf:]]
                ww = torch.from_numpy(wmat).to(dev) * b["pred"].float()
            raw = lossf(z, b["y"], reduction="none")
            loss = (raw * ww).sum() / ww.sum().clamp_min(1e-6)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], float(s2["grad_clip"])
            )
            opt.step()
            tot += float(loss.detach()) * float(ww.sum())
            cnt += float(ww.sum())
        _gn = getattr(opt, "group_names", [])
        _gi = {n: k for k, n in enumerate(_gn)}
        lr_core = (float(opt.param_groups[_gi["core"]]["lr"]) if "core" in _gi
                   else float(opt.param_groups[0]["lr"]))
        lr_rest = (float(opt.param_groups[_gi["rest"]]["lr"]) if "rest" in _gi
                   else lr_core)
        hist.append({"epoch": ep + 1, "loss": tot / max(cnt, 1.0),
                     "core_frozen": ep < freeze_n,
                     "lr": lr_rest, "lr_core": lr_core})
        LOG.info("S2 epoch %d/%d loss=%.5f lr=%.2e core_lr=%.2e core_frozen=%s",
                 ep + 1, n_ep, hist[-1]["loss"], lr_rest, lr_core, ep < freeze_n)
        if sched is not None:
            sched.step()

    state = curves.state_from_core(model.core, state, model.wa.item(), model.wb.item())
    state["history_s2"] = hist
    state["model"] = model
    state["norm"] = (mu, sd)
    state["mode"] = mode
    return state, hist


def predict_joint(
    state: dict, view, windows: list[dict], cfg: dict, batch: int = 64,
) -> dict:
    import torch

    from . import calib, curves

    model = state["model"]
    mu, sd = state["norm"]
    use_core = bool(getattr(model, "use_core", True))
    n = len(view.panel)
    parts = {k: np.full(n, np.nan) for k in ("a", "b", "g", "term", "r", "logit", "n")}
    model.eval()
    dev = next(model.parameters()).device
    with torch.no_grad():
        for s in range(0, len(windows), batch):
            idx = list(range(s, min(s + batch, len(windows))))
            b = _batch_arrays(view, windows, idx, mu, sd, dev=dev)
            z, term, r = model(b)
            z = z.cpu().numpy()
            term = term.cpu().numpy()
            r = r.cpu().numpy()
            pm = b["pred"].cpu().numpy()
            u = b["u"].cpu().numpy()
            ii = b["i"].cpu().numpy()
            kc = b["kc"].cpu().numpy()
            nn = b["n"].cpu().numpy()
            for row, i in enumerate(idx):
                L = windows[i]["rows"].size
                keep = pm[row][:L]
                rows = windows[i]["rows"][keep]
                parts["a"][rows] = model.wa.item() * u[row][:L][keep]
                parts["b"][rows] = model.wb.item() * ii[row][:L][keep]
                parts["term"][rows] = term[row][:L][keep]
                parts["r"][rows] = r[row][:L][keep]
                parts["logit"][rows] = z[row][:L][keep]
                kk, nv = kc[row][:L][keep], nn[row][:L][keep]
                g = np.zeros_like(kk, dtype=np.float64)
                if use_core:
                    g = curves.core_terms(state, kk, nv)["g"]
                parts["g"][rows] = g
                parts["n"][rows] = nv
    parts["p"] = calib.sigmoid(parts["logit"])
    return parts
