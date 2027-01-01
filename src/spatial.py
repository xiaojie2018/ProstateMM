"""The two single-task spatial networks used in the manuscript."""

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
PT = ["T2a", "T2b", "T2c", "T3a", "T3b", "T4", "UNKNOWN"]
PN = ["N0", "N1", "UNKNOWN"]
CLINICAL_DIM = 15
SEEDS = (2026, 2027, 2028)


class SpatialPool(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(768, dim), nn.ReLU())
        self.query = nn.Parameter(torch.randn(dim) / math.sqrt(dim))
        self.position = nn.Sequential(nn.Linear(2, dim), nn.GELU(), nn.Linear(dim, dim))
        self.cls = nn.Parameter(torch.randn(1, 1, dim) / math.sqrt(dim))
        layer = nn.TransformerEncoderLayer(
            dim, 4, dim * 2, 0.25, "gelu", batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(
            layer, 1, norm=nn.LayerNorm(dim), enable_nested_tensor=False
        )
        self.slide_score = nn.Linear(dim, 1)
        self.dim = dim

    def slide(self, patches, xy):
        h = self.projection(patches)
        scores = h.float() @ self.query.float() / math.sqrt(self.dim)
        cells = (xy * 4).long().clamp(0, 3)
        labels = cells[:, 0] + 4 * cells[:, 1]
        tokens, positions = [], []
        for label in torch.unique(labels, sorted=True):
            mask = labels == label
            tokens.append(torch.softmax(scores[mask], 0) @ h[mask].float())
            positions.append(torch.stack(((label % 4 + 0.5) / 4, (label // 4 + 0.5) / 4)))
        x = torch.stack(tokens) + self.position(torch.stack(positions))
        return self.transformer(torch.cat((self.cls, x.unsqueeze(0)), 1))[0, 0]

    def forward(self, x, xy, slide_ids):
        slides = torch.stack(
            [
                self.slide(x[slide_ids == s], xy[slide_ids == s])
                for s in torch.unique(slide_ids, sorted=True)
            ]
        )
        weights = torch.softmax(self.slide_score(slides).float().squeeze(-1), 0)
        return (weights[:, None] * slides.float()).sum(0)


def adapter():
    return nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 128), nn.GELU(), nn.Dropout(0.25))


class Model(nn.Module):
    def __init__(self, task):
        super().__init__()
        assert task in ("grade", "bcr")
        self.task = task
        self.pathology = SpatialPool()
        if task == "grade":
            self.gg_adapter = adapter()
            self.gg_head = nn.Linear(128, 4)
        if task == "bcr":
            self.bcr_adapter = adapter()
            self.clinical = nn.Sequential(nn.Linear(CLINICAL_DIM, 32), nn.GELU(), nn.Dropout(0.25))
            self.arne = nn.Sequential(nn.Linear(2, 16), nn.GELU())
            self.bcr_head = nn.Sequential(
                nn.Linear(176, 64), nn.GELU(), nn.Dropout(0.25), nn.Linear(64, 1)
            )

    def forward(self, x, xy, slide_ids, clinical, arne):
        h = self.pathology(x, xy, slide_ids)
        out = {}
        if hasattr(self, "gg_head"):
            out["gg"] = self.gg_head(self.gg_adapter(h))
        if hasattr(self, "bcr_head"):
            z = torch.cat((self.bcr_adapter(h), self.clinical(clinical), self.arne(arne)))
            out["bcr"] = self.bcr_head(z).squeeze(-1)
        return out


def ranking(logits, labels):
    observed = labels >= 0
    x, y = logits[observed], labels[observed]
    pos, neg = x[y == 1], x[y == 0]
    if pos.numel() == 0 or neg.numel() == 0:
        return logits.sum() * 0
    return F.softplus(neg[None, :] - pos[:, None]).mean()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def derived_seed(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def encode(row, transform):
    v = (np.array([row["age"], *row["arne"]]) - transform["mean"]) / transform["sd"]
    pt = row["pT"] if row["pT"] in PT else "UNKNOWN"
    pn = row["pN"] if row["pN"] in PN else "UNKNOWN"
    clinical = [v[0]] + [float(row["gg"] == i) for i in range(4)]
    clinical += [float(pt == k) for k in PT] + [float(pn == k) for k in PN]
    return torch.tensor(clinical, dtype=torch.float32), torch.tensor(v[1:], dtype=torch.float32)


def normalized_xy(coords):
    lo, hi = coords.min(0), coords.max(0)
    xy = (coords - lo) / np.maximum(hi - lo, 1)
    xy[:, hi == lo] = 0.5
    return xy.astype(np.float32)


def cells_for(xy):
    c = np.clip(np.floor(xy * 4).astype(int), 0, 3)
    return c[:, 0] + 4 * c[:, 1]


def sample_indices(groups, cap, seed):
    """Proportional sampling with at least one patch per nonempty slide-region."""
    if len(groups) <= cap:
        return np.arange(len(groups))
    unique, counts = np.unique(groups, return_counts=True)
    if len(unique) > cap:
        raise ValueError("Cap cannot preserve every slide-region")
    quotas = np.ones(len(unique), dtype=int)
    remaining = cap - len(unique)
    room = counts - 1
    allocation = remaining * room / room.sum()
    extra = np.floor(allocation).astype(int)
    quotas += extra
    residual = remaining - extra.sum()
    order = np.argsort(-(allocation - extra), kind="stable")
    quotas[order[:residual]] += 1
    rng = np.random.default_rng(seed)
    result = np.concatenate(
        [rng.choice(np.flatnonzero(groups == g), q, replace=False) for g, q in zip(unique, quotas)]
    )
    assert len(result) == cap and len(np.unique(result)) == cap
    return np.sort(result)


def make_windows(rows, seed, size=16):
    """Each patient exactly once; spread observed positives across windows."""
    rng = np.random.default_rng(seed)
    positives = [i for i, r in enumerate(rows) if r["bcr"] == 1]
    negatives = [i for i, r in enumerate(rows) if r["bcr"] == 0]
    unknown = [i for i, r in enumerate(rows) if r["bcr"] < 0]
    for pool in (positives, negatives, unknown):
        rng.shuffle(pool)
    count = (len(rows) + size - 1) // size
    windows = [[] for _ in range(count)]
    # Equal capacities, all <= size. Positive and negative allocations are independent.
    caps = np.full(count, len(rows) // count, dtype=int)
    caps[: len(rows) % count] += 1
    for pool in (positives, negatives, unknown):
        for i in pool:
            candidates = [k for k in range(count) if len(windows[k]) < caps[k]]
            k = min(
                candidates,
                key=lambda k: (
                    sum(rows[j]["bcr"] == rows[i]["bcr"] for j in windows[k]),
                    len(windows[k]),
                    k,
                ),
            )
            windows[k].append(i)
    for w in windows:
        rng.shuffle(w)
    rng.shuffle(windows)
    assert sorted(i for w in windows for i in w) == list(range(len(rows)))
    return windows


def batch_input(row, transform, directory, device, sampling=None, cap=4096):
    features, coords, slides, groups = [], [], [], []
    for j, name in enumerate(row["slides"]):
        with np.load(directory / "tiles" / (name + ".npz"), allow_pickle=False) as packet:
            x = packet["features"].astype(np.float32)
            xy = normalized_xy(packet["coords"].astype(float))
        features.append(x)
        coords.append(xy)
        slides.append(np.full(len(x), j, dtype=np.int64))
        groups.append(j * 16 + cells_for(xy))
    keep = (
        slice(None)
        if sampling is None
        else sample_indices(np.concatenate(groups), cap, int(sampling))
    )
    inputs = [
        torch.from_numpy(np.concatenate(arr)[keep]).to(device) for arr in (features, coords, slides)
    ]
    if transform is None:
        return (*inputs, None, None)
    clinical, scores = encode(row, transform)
    return (*inputs, clinical.to(device), scores.to(device))


def load_model(task, seed, device="cpu", folder=ROOT / "models"):
    p = folder / ("grade/histology" if task == "grade" else "bcr/F")
    ck = torch.load(p.with_name(p.name + f"_{seed}.pt"), map_location="cpu", weights_only=True)
    assert ck["model"] == ("GB" if task == "grade" else "R2") and ck["seed"] == seed
    net = Model(task)
    net.load_state_dict(
        {k.removeprefix("base."): v for k, v in ck["state_dict"].items()}, strict=True
    )
    return net.to(device).eval(), (ck["transform"] if task == "bcr" else None)


@torch.no_grad()
def predict(task, directory, rows, device="cpu", folder=ROOT / "models"):
    nets, transforms = zip(*(load_model(task, seed, device, folder) for seed in SEEDS))
    assert all(t == transforms[0] for t in transforms)
    result = []
    for r in rows:
        args = batch_input(r, transforms[0], directory, device)
        y = [net(*args) for net in nets]
        if task == "grade":
            p = [v["gg"].softmax(0).tolist() for v in y]
        else:
            p = [v["bcr"].sigmoid().item() for v in y]
        result.append(p)
    return np.asarray(result).swapaxes(0, 1)


def segment_softmax(scores, groups, n):
    peak = scores.new_full((n,), -torch.inf)
    peak.scatter_reduce_(0, groups, scores.detach(), reduce="amax", include_self=True)
    numer = torch.exp(scores - peak[groups])
    denom = scores.new_zeros(n).scatter_add_(0, groups, numer)
    return numer / denom[groups], denom > 0


def packed(model, inputs):
    """F development only. Pad the regional grid and mask cells without tiles."""
    base = model
    pooled = base.pathology
    xx, groups, owners, clinical, arne = [], [], [], [], []
    for i, (x, xy, slides, c, r) in enumerate(inputs):
        cell = (xy * 4).long().clamp(0, 3)
        groups.append(cell[:, 0] + 4 * cell[:, 1] + 16 * (slides + len(owners)))
        owners.extend([i] * (int(slides.max()) + 1))
        xx.append(x)
        clinical.append(c)
        arne.append(r)
    device = xx[0].device
    x = torch.cat(xx)
    g = torch.cat(groups)
    owner = torch.as_tensor(owners, device=device)
    n = len(owners) * 16
    h = pooled.projection(x)
    attention, seen = segment_softmax(
        (h.float() * pooled.query.float()).sum(1) / math.sqrt(pooled.dim), g, n
    )
    values = torch.zeros((n, pooled.dim), dtype=torch.float32, device=device)
    values.index_add_(0, g, attention[:, None] * h.float())
    k = torch.arange(16, device=device)
    centers = torch.stack(((k % 4 + 0.5) / 4, (k // 4 + 0.5) / 4), dim=1)
    tokens = values.reshape(-1, 16, pooled.dim) + pooled.position(centers)[None]
    tok = torch.cat((pooled.cls.expand(len(owners), -1, -1), tokens), dim=1)
    valid = torch.cat(
        (torch.ones(len(owners), 1, device=device, dtype=torch.bool), seen.view(-1, 16)), dim=1
    )
    slide = pooled.transformer(tok, src_key_padding_mask=~valid)[:, 0]
    sw, _ = segment_softmax(pooled.slide_score(slide).squeeze(-1).float(), owner, len(inputs))
    patient = torch.zeros((len(inputs), pooled.dim), device=device).index_add_(
        0, owner, sw[:, None] * slide.float()
    )
    z = torch.cat(
        (
            base.bcr_adapter(patient),
            base.clinical(torch.stack(clinical)),
            base.arne(torch.stack(arne)),
        ),
        dim=1,
    )
    return base.bcr_head(z).squeeze(1).float()


def train(task, seed, inputs, device, dest, development=None):
    """Fit the final model. Stored per-patient selection seeds replace private identifiers."""
    rows = json.loads((inputs / "patients.json").read_text())
    grade = task == "grade"
    assert [r["split"] for r in rows] == ["fit"] * 316 + ["evaluation"] * 79
    sel = [i for i, r in enumerate(rows[:316]) if grade or r["bcr"] >= 0]
    if development is not None:
        assert (
            not grade
            and len(development) == len(set(development)) == 179
            and set(development) <= set(sel)
        )
        sel = development
    data = [rows[j] for j in sel]
    assert len(data) == (316 if grade else (269 if development is None else 179))
    if grade:
        transform = None
    else:
        a = np.asarray([[r["age"], *r["arne"]] for r in data], float)
        transform = {"mean": a.mean(0).tolist(), "sd": np.maximum(a.std(0), 1e-8).tolist()}
    epochs, cap, label, nclass = (54, 8192, "gg", 4) if grade else (12, 4096, "bcr", 2)
    with np.load(inputs / "tile_seeds.npz") as z:
        samples = z["seeds"][SEEDS.index(seed)]
    count = np.bincount([r[label] for r in data], minlength=nclass)
    weights = torch.tensor(len(data) / (nclass * count), dtype=torch.float32, device=device)
    seed_all(seed)
    net = Model(task).to(device)
    seed_all(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=1e-3)
    for epoch in range(1, epochs + 1):
        net.train()
        for win in make_windows(data, derived_seed(seed, epoch, "windows")):
            opt.zero_grad(set_to_none=True)
            y = torch.tensor([data[i][label] for i in win], device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                values = []
                for i in win:
                    args = batch_input(
                        data[i], transform, inputs, device, samples[epoch - 1, sel[i]], cap
                    )
                    values.append(args if development is not None else net(*args)[label])
                out = (
                    packed(net, values) if development is not None else torch.stack(values).float()
                )
            if grade:
                loss = (weights[y] * F.cross_entropy(out, y, reduction="none")).mean()
            else:
                loss = (
                    weights[y]
                    * F.binary_cross_entropy_with_logits(out, y.float(), reduction="none")
                ).mean() + 0.1 * ranking(out, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        print(task, seed, epoch, flush=True)
    checkpoint = {
        "state_dict": {"base." + k: v.cpu() for k, v in net.state_dict().items()},
        "transform": transform,
        "seed": seed,
        "model": "GB" if grade else "R2",
        "epoch": epochs,
    }
    with dest.open("xb") as f:
        torch.save(checkpoint, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["grade", "bcr"])
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=2026)
    parser.add_argument(
        "--fit",
        type=Path,
        help="Write a new checkpoint. Omit to replay saved validation predictions.",
    )
    args = parser.parse_args()
    if args.fit:
        train(args.task, args.seed, args.inputs, torch.device(args.device), args.fit)
    else:
        rows = json.loads((args.inputs / "patients.json").read_text())
        rows = [
            r
            for r in rows
            if r["split"] == "evaluation" and (args.task == "grade" or r["bcr"] >= 0)
        ]
        pred = predict(args.task, args.inputs, rows, args.device)
        with np.load(
            args.inputs / ("grading_eval.npz" if args.task == "grade" else "bcr_eval.npz")
        ) as f:
            expected = f["members"]
        # CPU and CUDA reductions need not be bit-identical. Also verify the paper decisions.
        np.testing.assert_allclose(pred, expected, atol=1e-4, rtol=0)
        if args.task == "grade":
            np.testing.assert_array_equal(pred.mean(0).argmax(1), expected.mean(0).argmax(1))
        else:
            np.testing.assert_array_equal(
                np.sort(np.argsort(pred.mean(0))[-20:]), np.sort(np.argsort(expected.mean(0))[-20:])
            )
        print(args.task, len(rows), "patients, largest difference", np.max(abs(pred - expected)))
