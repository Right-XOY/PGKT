# Practice panel: expand (user, KC) response sequences into the panel used by PGKT.

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DAY_MS = 86_400_000.0


@dataclass
class Panel:
    user: np.ndarray
    kc: np.ndarray
    item: np.ndarray
    y: np.ndarray
    n_prior: np.ndarray
    t_days: np.ndarray
    gap_min: np.ndarray
    u_ability: np.ndarray = field(default_factory=lambda: np.zeros(0))
    i_diff: np.ndarray = field(default_factory=lambda: np.zeros(0))
    problem_number: np.ndarray = field(default_factory=lambda: np.zeros(0))
    bundle_code: np.ndarray = field(default_factory=lambda: np.zeros(0))
    event_pos: np.ndarray = field(default_factory=lambda: np.zeros(0))
    practice_repeat: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))

    def __len__(self) -> int:
        return int(self.y.size)

    def subset(self, mask: np.ndarray) -> "Panel":
        rep = self.practice_repeat
        if rep.size == len(self):
            rep = rep[mask]
        return Panel(
            user=self.user[mask],
            kc=self.kc[mask],
            item=self.item[mask],
            y=self.y[mask],
            n_prior=self.n_prior[mask],
            t_days=self.t_days[mask],
            gap_min=self.gap_min[mask],
            u_ability=self.u_ability[mask],
            i_diff=self.i_diff[mask],
            problem_number=self.problem_number[mask],
            bundle_code=self.bundle_code[mask],
            event_pos=self.event_pos[mask],
            practice_repeat=rep,
        )

    def take_users(self, rows: np.ndarray) -> "Panel":
        return self.subset(np.isin(self.user, rows))

    def to_frame(self):
        import polars as pl

        d = {
            "user": self.user,
            "kc": self.kc,
            "item": self.item,
            "y": self.y,
            "n_prior": self.n_prior,
            "t_days": self.t_days,
            "gap_min": self.gap_min,
            "u_ability": self.u_ability,
            "i_diff": self.i_diff,
            "problem_number": self.problem_number,
            "bundle_code": self.bundle_code,
            "event_pos": self.event_pos,
        }
        if self.practice_repeat.size == len(self):
            d["practice_repeat"] = self.practice_repeat
        return pl.DataFrame(d)

    @classmethod
    def from_frame(cls, df) -> "Panel":
        def col(name: str, dtype):
            return df[name].to_numpy().astype(dtype)

        def opt(name: str, dtype):
            return df[name].to_numpy().astype(dtype) if name in df.columns else np.zeros(df.height, dtype=dtype)

        rep = (df["practice_repeat"].to_numpy().astype(bool)
               if "practice_repeat" in df.columns else np.zeros(0, dtype=bool))
        return cls(
            user=col("user", np.int64),
            kc=col("kc", np.int32),
            item=col("item", np.int64),
            y=col("y", np.int8),
            n_prior=col("n_prior", np.int32),
            t_days=col("t_days", np.float64),
            gap_min=col("gap_min", np.float64),
            u_ability=opt("u_ability", np.float64),
            i_diff=opt("i_diff", np.float64),
            problem_number=opt("problem_number", np.int32),
            bundle_code=opt("bundle_code", np.int32),
            event_pos=opt("event_pos", np.int32),
            practice_repeat=rep,
        )


def build_panel(
    bank,
    kc_of_item: list[np.ndarray],
    user_rows: np.ndarray,
    min_n_prior: int = 1,
) -> Panel:
    items = bank.arrays["item_code"]
    corr = bank.arrays["correct"]
    dt = bank.arrays["dt_ms"]
    pnums = bank.arrays.get("problem_number")
    bcodes = bank.arrays.get("bundle_code")
    off = bank.offsets

    counts = np.fromiter((a.size for a in kc_of_item), dtype=np.int64, count=len(kc_of_item))
    kc_flat = np.concatenate(kc_of_item) if counts.sum() > 0 else np.zeros(0, dtype=np.int32)
    kc_off = np.zeros(len(kc_of_item) + 1, dtype=np.int64)
    np.cumsum(counts, out=kc_off[1:])
    n_items = len(kc_of_item)

    users, itms, tms, ys, pns, bcs, poss = [], [], [], [], [], [], []
    for r in np.asarray(user_rows, dtype=np.int64):
        s, e = int(off[r]), int(off[r + 1])
        if e - s < 2:
            continue
        c = np.asarray(items[s:e], dtype=np.int64)
        y = np.asarray(corr[s:e], dtype=np.int8)
        d = np.asarray(dt[s:e], dtype=np.int64).copy()
        d[d < 0] = 0
        t = np.cumsum(d)

        in_range = (c >= 0) & (c < n_items)
        n_tags = np.where(in_range, counts[np.where(in_range, c, 0)], 0)
        valid = (n_tags > 0) & (y >= 0)
        if not valid.any():
            continue
        users.append(np.full(int(valid.sum()), r, dtype=np.int64))
        itms.append(c[valid].astype(np.int64))
        tms.append(t[valid])
        ys.append(y[valid].astype(np.int8))
        pns.append(
            np.asarray(pnums[s:e], dtype=np.int32)[valid] if pnums is not None
            else np.full(int(valid.sum()), -1, np.int32)
        )
        bcs.append(
            np.asarray(bcodes[s:e], dtype=np.int32)[valid] if bcodes is not None
            else np.full(int(valid.sum()), -1, np.int32)
        )
        poss.append(np.flatnonzero(valid).astype(np.int32))

    if not users:
        return _empty()

    user = np.concatenate(users)
    item = np.concatenate(itms)
    t_ms = np.concatenate(tms)
    y = np.concatenate(ys)
    pn = np.concatenate(pns)
    bc = np.concatenate(bcs)
    ep = np.concatenate(poss)

    uniq, inv = np.unique(item, return_inverse=True)
    inv = inv.astype(np.int64)
    sums = np.bincount(inv, weights=y.astype(np.float64))
    cnts = np.bincount(inv)
    s_row = sums[inv] - y
    n_row = cnts[inv] - 1
    i_diff = np.where(n_row > 0, s_row / np.maximum(n_row, 1), 0.5)

    chrono = np.lexsort((ep, user))
    user_c = user[chrono]
    y_c = y.astype(np.float64)[chrono]
    u_starts = np.flatnonzero(np.r_[True, user_c[1:] != user_c[:-1]])
    u_lens = np.diff(np.r_[u_starts, user.size])
    prev_sum = np.cumsum(y_c) - y_c
    block_base = np.repeat(prev_sum[u_starts], u_lens)
    prior_sum = prev_sum - block_base
    prior_n = np.arange(user.size) - np.repeat(u_starts, u_lens)
    u_chrono = np.where(prior_n > 0, prior_sum / np.maximum(prior_n, 1), 0.5)
    u_ability = np.empty(user.size, dtype=np.float64)
    u_ability[chrono] = u_chrono

    tag_counts = counts[item]
    n_total = int(tag_counts.sum())
    if n_total == 0:
        return _empty()
    reps = np.repeat(np.arange(item.size), tag_counts)
    base = np.repeat(kc_off[item], tag_counts)
    within = np.arange(n_total) - np.repeat(np.cumsum(tag_counts) - tag_counts, tag_counts)
    kc = kc_flat[base + within].astype(np.int32)

    user = user[reps]
    item = item[reps]
    t_ms = t_ms[reps]
    y = y[reps]
    pn = pn[reps]
    bc = bc[reps]
    ep = ep[reps]
    u_ability = u_ability[reps]
    i_diff = i_diff[reps]

    order = np.lexsort((t_ms, kc, user))
    user, kc, item, t_ms, y = user[order], kc[order], item[order], t_ms[order], y[order]
    pn, bc, ep = pn[order], bc[order], ep[order]
    u_ability, i_diff = u_ability[order], i_diff[order]

    new_grp = np.r_[True, (user[1:] != user[:-1]) | (kc[1:] != kc[:-1])]
    starts = np.flatnonzero(new_grp)
    grp = np.cumsum(new_grp) - 1
    grp_first_idx = starts[grp]

    n_prior = (np.arange(user.size) - grp_first_idx).astype(np.int32)
    t_days = (t_ms - t_ms[grp_first_idx]) / DAY_MS

    prev = np.r_[t_ms[0], t_ms[:-1]]
    prev[starts] = t_ms[starts]
    gap_min = (t_ms - prev) / 60_000.0

    panel = Panel(
        user=user,
        kc=kc,
        item=item,
        y=y,
        n_prior=n_prior,
        t_days=t_days,
        gap_min=gap_min.astype(np.float64),
        u_ability=np.clip(u_ability, 0.01, 0.99),
        i_diff=np.clip(i_diff, 0.01, 0.99),
        problem_number=pn.astype(np.int32),
        bundle_code=bc.astype(np.int32),
        event_pos=ep.astype(np.int32),
    )
    if min_n_prior > 0:
        panel = panel.subset(panel.n_prior >= min_n_prior)
    return panel


def _event_index(panel: Panel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = np.asarray(panel.user, dtype=np.int64)
    e = np.asarray(panel.event_pos, dtype=np.int64)
    uniq, first, inv = np.unique(np.stack([u, e], axis=1), axis=0,
                                 return_index=True, return_inverse=True)
    first = first.astype(np.int64)
    inv = inv.astype(np.int64)
    cnt = np.bincount(inv, minlength=uniq.shape[0]).astype(np.float64)
    return first, inv, cnt


def _cold_event_mask(panel: Panel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    first, inv, cnt = _event_index(panel)
    if first.size == 0:
        return first, inv, np.zeros(0, dtype=bool)
    zero = (np.asarray(panel.n_prior) <= 0).astype(np.float64)
    cnt0 = np.bincount(inv, weights=zero, minlength=first.size)
    return first, inv, cnt0 >= cnt


def cold_event_rows(panel: Panel) -> np.ndarray:
    first, inv, cold_ev = _cold_event_mask(panel)
    if first.size == 0:
        return np.zeros(len(panel), dtype=bool)
    return cold_ev[inv]


def cold_ability(panel: Panel) -> np.ndarray:
    n = len(panel)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    first, inv, cold_ev = _cold_event_mask(panel)
    if first.size == 0:
        return np.full(n, 0.5, dtype=np.float64)

    ev_user = np.asarray(panel.user, dtype=np.int64)[first]
    ev_pos = np.asarray(panel.event_pos, dtype=np.int64)[first]
    ev_y = np.asarray(panel.y, dtype=np.float64)[first]
    order = np.lexsort((ev_pos, ev_user))
    u = ev_user[order]
    yy = ev_y[order]
    c = cold_ev[order].astype(np.float64)

    starts = np.flatnonzero(np.r_[True, u[1:] != u[:-1]])
    lens = np.diff(np.r_[starts, u.size])
    yc = yy * c
    cum_s = np.cumsum(yc) - yc
    cum_c = np.cumsum(c) - c
    prior_s = cum_s - np.repeat(cum_s[starts], lens)
    prior_c = cum_c - np.repeat(cum_c[starts], lens)
    ab = np.where(prior_c > 0, prior_s / np.maximum(prior_c, 1.0), 0.5)

    ev_val = np.empty(ab.size, dtype=np.float64)
    ev_val[order] = ab
    return np.clip(ev_val[inv], 0.01, 0.99)


def primary_event_rows(panel: Panel) -> np.ndarray:
    n = len(panel)
    if n == 0:
        return np.zeros(0, dtype=bool)
    order = np.lexsort((panel.kc, panel.event_pos, panel.user))
    u = panel.user[order]
    e = panel.event_pos[order]
    first = np.r_[True, (u[1:] != u[:-1]) | (e[1:] != e[:-1])]
    keep = np.zeros(n, dtype=bool)
    keep[order[first]] = True
    return keep


def i_diff_from_train(
    panel: "Panel", train_mask: np.ndarray, row_mask: np.ndarray | None = None
) -> np.ndarray:
    if len(panel) == 0:
        return np.zeros(0)
    tr = np.asarray(train_mask, dtype=bool)
    if not tr.any():
        raise ValueError("train_mask 为空，无法统计题目难度")
    y = panel.y.astype(np.float64)
    key_mask = np.ones(len(panel), dtype=bool) if row_mask is None else np.asarray(row_mask, bool)
    in_pool = tr & key_mask

    ev = primary_event_rows(panel)
    ev_y = y[ev]
    uniq, ev_inv = np.unique(panel.item[ev], return_inverse=True)
    ev_inv = ev_inv.astype(np.int64)
    w = in_pool[ev].astype(np.float64)
    sums = np.bincount(ev_inv, weights=ev_y * w, minlength=uniq.size)
    cnts = np.bincount(ev_inv, weights=w, minlength=uniq.size)
    glob = float(ev_y[in_pool[ev]].mean()) if in_pool.any() else float(ev_y[tr[ev]].mean())

    _, row_inv = np.unique(panel.item, return_inverse=True)
    row_inv = row_inv.astype(np.int64)

    rate_out = np.where(cnts[row_inv] > 0, sums[row_inv] / np.maximum(cnts[row_inv], 1.0), glob)

    s_row = sums[row_inv] - np.where(in_pool, y, 0.0)
    n_row = cnts[row_inv] - np.where(in_pool, 1.0, 0.0)
    rate_in = np.where(n_row > 0, s_row / np.maximum(n_row, 1.0), rate_out)

    return np.clip(np.where(in_pool, rate_in, rate_out), 0.01, 0.99)


def with_train_i_diff(panel: "Panel", train_mask: np.ndarray,
                      row_mask: np.ndarray | None = None) -> "Panel":
    return Panel(
        user=panel.user,
        kc=panel.kc,
        item=panel.item,
        y=panel.y,
        n_prior=panel.n_prior,
        t_days=panel.t_days,
        gap_min=panel.gap_min,
        u_ability=panel.u_ability,
        i_diff=i_diff_from_train(panel, train_mask, row_mask=row_mask),
        problem_number=panel.problem_number,
        bundle_code=panel.bundle_code,
        event_pos=panel.event_pos,
        practice_repeat=panel.practice_repeat,
    )


def matched_item_difficulty(
    panel: "Panel",
    train_mask: np.ndarray,
    n_bins: int = 5,
    prior_cell: float = 10.0,
    prior_item: float = 20.0,
    ref_idiff: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    n = len(panel)
    if n == 0:
        return np.zeros(0), {}

    y = panel.y.astype(np.float64)
    u = np.clip(panel.u_ability.astype(np.float64), 0.0, 1.0)
    tr = np.asarray(train_mask, dtype=bool)
    if not tr.any():
        raise ValueError("train_mask 为空，无法统计难度")

    qs = np.quantile(u[tr], np.linspace(0.0, 1.0, n_bins + 1))
    edges = np.unique(qs[1:-1])
    bins = np.searchsorted(edges, u, side="right").astype(np.int64)
    n_bin = int(edges.size + 1)

    ev = primary_event_rows(panel)
    ev_item = panel.item[ev]
    ev_y = y[ev]
    ev_tr = tr[ev]
    ev_bins = bins[ev]

    items, ev_inv = np.unique(ev_item, return_inverse=True)
    ev_inv = ev_inv.astype(np.int64)
    n_item = int(items.size)
    ev_key = ev_inv * n_bin + ev_bins
    n_key = n_item * n_bin

    w = ev_tr.astype(np.float64)
    cell_s = np.bincount(ev_key, weights=ev_y * w, minlength=n_key)
    cell_n = np.bincount(ev_key, weights=w, minlength=n_key)
    item_s = np.bincount(ev_inv, weights=ev_y * w, minlength=n_item)
    item_n = np.bincount(ev_inv, weights=w, minlength=n_item)

    _, row_inv = np.unique(panel.item, return_inverse=True)
    row_inv = row_inv.astype(np.int64)
    key = row_inv * n_bin + bins

    glob = float(ev_y[ev_tr].mean())
    item_rate = (item_s + prior_item * glob) / (item_n + prior_item)
    item_rate_row = (
        (item_s[row_inv] - np.where(tr, y, 0.0) + prior_item * glob)
        / (np.maximum(item_n[row_inv] - np.where(tr, 1.0, 0.0), 0.0) + prior_item)
    )
    item_prior_row = np.where(tr, item_rate_row, item_rate[row_inv])

    s = cell_s[key].copy()
    nn = cell_n[key].copy()
    s = np.where(tr, s - y, s)
    nn = np.where(tr, nn - 1.0, nn)
    nn = np.maximum(nn, 0.0)

    rate = (s + prior_cell * item_prior_row) / (nn + prior_cell)
    rate = np.clip(rate, 0.01, 0.99)

    ref = panel.i_diff if ref_idiff is None else ref_idiff
    diag = {
        "n_bins": n_bin,
        "prior_cell": prior_cell,
        "prior_item": prior_item,
        "share_empty_cell": float((cell_n[key] <= 0).mean()),
        "share_cell_below_prior": float((cell_n[key] < prior_cell).mean()),
        "share_item_below_prior": float((item_n[row_inv] < prior_item).mean()),
        "corr_with_global_idiff": float(np.corrcoef(rate, ref)[0, 1])
        if n > 2 else float("nan"),
        "mean_abs_diff": float(np.mean(np.abs(rate - ref))),
        "mean_rate": float(rate.mean()),
        "global_rate": glob,
    }
    return rate, diag


def _empty() -> Panel:
    z = np.zeros(0)
    return Panel(
        user=z.astype(np.int64),
        kc=z.astype(np.int32),
        item=z.astype(np.int64),
        y=z.astype(np.int8),
        n_prior=z.astype(np.int32),
        t_days=z,
        gap_min=z,
        u_ability=z,
        i_diff=z,
        problem_number=z.astype(np.int32),
        bundle_code=z.astype(np.int32),
        event_pos=z.astype(np.int32),
    )


def junyi_topic_map(bank, topics: list[str]) -> tuple[list[np.ndarray], list[str]]:
    import polars as pl

    from ... import common as C

    nodes = pl.read_parquet(C.GRAPH_DIR / "junyi_nodes.parquet")
    ex2topic = dict(zip(nodes["node_id"].to_list(), nodes["parent_id"].to_list()))

    topic_idx = {t: i for i, t in enumerate(topics)}
    kc_of_item: list[list[int]] = [[] for _ in range(bank.n_items)]
    for code, it in zip(bank.vocab["item_code"].to_list(), bank.vocab["item_id"].to_list()):
        parent = ex2topic.get(f"exercise:{it}")
        if not parent:
            continue
        name = str(parent).replace("topic:", "")
        if name in topic_idx:
            kc_of_item[int(code)].append(topic_idx[name])
    kc_of_item = [np.asarray(v, dtype=np.int32) for v in kc_of_item]
    return kc_of_item, list(topics)


def ednet_tag_map(bank) -> tuple[list[np.ndarray], list[str]]:
    import polars as pl

    from ... import common as C

    ik = pl.read_parquet(C.GRAPH_DIR / "ednet_kt3_item_kc.parquet")
    ik = ik.filter(pl.col("node_id") != "tag:-1")
    ik = ik.unique(subset=["item_id", "node_id"])
    ik = ik.join(bank.vocab, on="item_id", how="inner").sort(["item_id", "node_id"])
    tags = sorted(ik["node_id"].unique().to_list())
    pos = {t: i for i, t in enumerate(tags)}

    kc_of_item: list[list[int]] = [[] for _ in range(bank.n_items)]
    for code, node in zip(ik["item_code"].to_list(), ik["node_id"].to_list()):
        if node in pos:
            kc_of_item[int(code)].append(pos[node])
    kc_of_item = [np.asarray(v, dtype=np.int32) for v in kc_of_item]
    return kc_of_item, tags


def assist12_skill_map(bank) -> tuple[list[np.ndarray], list[str]]:
    import polars as pl

    from ... import common as C

    ik = pl.read_parquet(C.GRAPH_DIR / "assist12_item_kc.parquet")
    ik = (
        ik.sort(["item_id", "node_id"])
        .unique(subset=["item_id"], keep="first")
        .join(bank.vocab, on="item_id", how="inner")
    )
    skills = sorted(ik["node_id"].unique().to_list())
    pos = {t: i for i, t in enumerate(skills)}

    kc_of_item: list[list[int]] = [[] for _ in range(bank.n_items)]
    for code, node in zip(ik["item_code"].to_list(), ik["node_id"].to_list()):
        if node in pos:
            kc_of_item[int(code)].append(pos[node])
    kc_of_item = [np.asarray(v, dtype=np.int32) for v in kc_of_item]
    return kc_of_item, skills
