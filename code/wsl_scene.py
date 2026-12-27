"""wsl_scene.py - weakly supervised LiDAR segmentation with sparse point labels, first-pass check (S-train).

    python p4/wsl_scene.py --model sqn        # sqn psd pointmatch gaia
Data: data/p4_scene.npz (prep_p4pts.py). Weak labels, fixed for all seeds: per train scan at most 3 labelled points of every
object class present + 8 background points (about 0.1 % of the points). Metric: point mIoU (background, vehicle, pedestrian,
cyclist) on the val list. Reference: the same U-Net and number of steps trained with the weak labels only.
Pass: loss decreased and mIoU above the reference. Backbone: the dense 3D U-Net of ptssl_scene.py.
Compact re-implementations of the main idea of each paper, not the authors' code.
"""
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from p4common import DATA, finish, gpu_note, guarded, loss_decreased, make_run, seed
from ptssl_scene import UNet, augment, sample, voxelize

NOTES = {
    "sqn": "SQN (Hu et al. 2022): labelled points query the features of every encoder level by interpolation, an MLP classifies "
           "the concatenation. Workshop: voxel encoder instead of RandLA-Net",
    "psd": "PSD (Zhang et al. 2021): original and perturbed branch, prediction consistency (Jensen-Shannon) + feature affinity of "
           "each point to its neighbours. Workshop: affinity over 16 sampled neighbours of 1024 points",
    "pointmatch": "PointMatch (Wu et al. 2022): confident predictions of one view supervise the other view, votes shared inside "
                  "super-points. Workshop: super-points are 1.6 x 1.6 x 1 m blocks",
    "gaia": "GaIA (Lee et al. 2023): entropy of the prediction splits reliable and uncertain points; uncertain points follow "
            "reliable neighbours, embeddings use an additive angular margin to class anchors",
}
N = 4


class Net(nn.Module):
    def __init__(self, sqn=False):
        super().__init__()
        self.u, self.sqn = UNet(), sqn
        d = 48 + 96 + 192 + 256 if sqn else self.u.dim
        self.head = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, N))
        self.anchor = nn.Parameter(torch.randn(N, self.u.dim))

    def feats(self, p, q=None):
        """point features of the scan p at the points q"""
        v, q = voxelize(p), p if q is None else q
        if not self.sqn:
            return sample(self.u(v), q)
        h = self.u.inp(v)
        out = [sample(h, q)]
        for d in self.u.down:
            h = d(h)
            out.append(sample(h, q))
        return torch.cat(out, -1)

    def forward(self, p, q=None):
        f = self.feats(p, q)
        return self.head(f).float(), f.float()


def weak(y, per_obj=3, bg=8):
    """index [n, 17] and label [n, 17] (-1 = padding) of the labelled points"""
    g = np.random.default_rng(777)
    I, L = np.zeros((len(y), bg + 3 * per_obj), np.int64), np.full((len(y), bg + 3 * per_obj), -1, np.int64)
    for i, r in enumerate(y):
        k = 0
        for c, m in ((0, bg), (1, per_obj), (2, per_obj), (3, per_obj)):
            j = np.where(r == c)[0]
            j = g.choice(j, min(m, len(j)), replace=False)
            I[i, k:k + len(j)], L[i, k:k + len(j)] = j, c
            k += len(j)
    return I, L


def take(x, i):
    return x[torch.arange(len(x), device=x.device)[:, None], i]


def js(a, b):
    m = ((a + b) / 2).clamp_min(1e-6).log()
    return 0.5 * ((a * (a.clamp_min(1e-6).log() - m)).sum(-1) + (b * (b.clamp_min(1e-6).log() - m)).sum(-1))


def blocks(p):
    """super-point id of every point inside its own scan"""
    q = ((p - torch.tensor([0.0, -25.6, -3.0], device=p.device)) / torch.tensor([1.6, 1.6, 1.0], device=p.device)).floor().long()
    q = q.clamp_min(0).minimum(torch.tensor([31, 31, 3], device=p.device))
    return q[..., 0] * 128 + q[..., 1] * 4 + q[..., 2]


def extra(m, net, p, i, y, w):
    """loss of the method beyond the weak cross entropy; returns (cross entropy, extra)"""
    ok = y >= 0
    ce = lambda o: F.cross_entropy(take(o, i)[ok], y[ok], weight=w)                                       # noqa: E731
    if m == "sqn":
        o, _ = net(p, take(p, i))
        return F.cross_entropy(o[ok], y[ok], weight=w), 0.0
    if m == "psd":
        a, b = augment(p), augment(p) + 0.02 * torch.randn_like(p)
        (oa, fa), (ob, fb) = net(a), net(b)
        s = torch.randint(p.shape[1], (1024,), device=p.device)
        c = torch.randint(p.shape[1], (4096,), device=p.device)
        nb = torch.cdist(p[:, s], p[:, c]).topk(16, largest=False).indices
        aff = lambda f: (F.normalize(f[:, s], dim=-1)[:, :, None] * F.normalize(take(f[:, c], nb.flatten(1)).view(*nb.shape, -1), dim=-1)).sum(-1)  # noqa: E731,E501
        return (ce(oa) + ce(ob)) / 2, js(oa.softmax(-1), ob.softmax(-1)).mean() + F.mse_loss(aff(fa), aff(fb))
    if m == "pointmatch":
        oa, _ = net(augment(p))
        ob, _ = net(augment(p) + 0.02 * torch.randn_like(p))
        with torch.no_grad():
            conf, pl = oa.softmax(-1).max(-1)
            g = blocks(p) + torch.arange(len(p), device=p.device)[:, None] * 4096
            vote = torch.zeros(len(p) * 4096, N, device=p.device)
            sel = conf > 0.95
            vote.index_put_((g[sel], pl[sel]), torch.ones(int(sel.sum()), device=p.device), accumulate=True)
            tot, maj = vote.sum(1), vote.argmax(1)
            pure = (vote.max(1).values > 0.9 * tot) & (tot >= 5)
            tgt = torch.where(sel, pl, torch.where(pure[g], maj[g], torch.full_like(pl, -1)))
        u = tgt >= 0
        return (ce(oa) + ce(ob)) / 2, F.cross_entropy(ob[u], tgt[u], weight=w) if u.any() else 0.0
    o, f = net(augment(p))                                                                                # gaia
    s = torch.randint(p.shape[1], (2048,), device=p.device)
    pr, xy = o[:, s].softmax(-1), p[:, s]
    ent = -(pr * pr.clamp_min(1e-6).log()).sum(-1) / np.log(N)
    nb = torch.cdist(xy, xy).topk(9, largest=False).indices[..., 1:]
    with torch.no_grad():
        rel = 1 - take(ent, nb.flatten(1)).view(nb.shape)
        q = (take(pr, nb.flatten(1)).view(*nb.shape, N) * rel[..., None]).sum(2) / rel.sum(-1, keepdim=True).clamp_min(1e-6)
        sure, unc = rel.mean(-1) > 0.8, ent > ent.mean()
    k = sure & unc
    prop = js(pr[k], q[k]).mean() if k.any() else 0.0
    cos = (F.normalize(take(f, i)[ok], dim=-1) @ F.normalize(net.anchor, dim=-1).T).clamp(-1 + 1e-4, 1 - 1e-4)
    th = torch.where(F.one_hot(y[ok], N).bool(), torch.cos(torch.acos(cos) + 0.3), cos)
    return ce(o), prop + 0.1 * F.cross_entropy(16 * th, y[ok], weight=w)


def test(net, d, dev, amp):
    net.eval()
    C = torch.zeros(N, N, device=dev)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=amp):
        for i in range(0, len(d["x_val"]), 8):
            p = net(d["x_val"][i:i + 8].float() / 100)[0].argmax(-1).flatten()
            C += torch.bincount(d["y_val"][i:i + 8].flatten().long() * N + p, minlength=N * N).view(N, N).float()
    net.train()
    iou = C.diag() / (C.sum(0) + C.sum(1) - C.diag()).clamp_min(1)
    return iou[C.sum(1) > 0].mean().item(), [round(v, 3) for v in iou.tolist()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["sqn", "psd", "pointmatch", "gaia"])
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max-min", type=float, default=240)
    a = ap.parse_args()
    run = make_run(f"wsl4_{a.model}", "P4_WSL3D", "S-train", a.max_min)

    def go():
        s = seed()
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp = dev.type == "cuda"
        z = np.load(DATA / "p4_scene.npz")
        d = {k: torch.from_numpy(z[k]).to(dev) for k in z.files}
        I, L = (torch.from_numpy(t).to(dev) for t in weak(z["y_train"]))
        cnt = torch.bincount(L[L >= 0], minlength=N).float().clamp_min(1)
        w = (cnt.sum() / cnt) ** 0.5
        w = w / w.mean()

        def fit(m, key):
            torch.manual_seed(s)
            rng = np.random.default_rng(s)
            net = Net(m == "sqn").to(dev)
            opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.01)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.steps + 1, pct_start=0.05)
            for step in range(a.steps):
                j = torch.from_numpy(rng.integers(len(I), size=a.bs)).to(dev)
                p = d["x_train"][j].float() / 100
                with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                    if m == "ref":
                        o, _ = net(augment(p))
                        ok = L[j] >= 0
                        ce, ex = F.cross_entropy(take(o, I[j])[ok], L[j][ok], weight=w), 0.0
                    else:
                        ce, ex = extra(m, net, p, I[j], L[j], w)
                    loss = ce + min(1.0, step / (0.2 * a.steps)) * ex                                     # ramp-up
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 10)
                opt.step()
                sch.step()
                if step % 25 == 0:
                    run.log(step, **{key: ce.item(), key + "_method": float(ex)})                          # weak CE = S rule
                if run.out_of_time():
                    break
            return test(net, d, dev, amp), step + 1
        (ref, ri), _ = fit("ref", "loss_ref")
        if run.out_of_time():
            return finish(run, "blocked", "time cap reached in the reference", notes=NOTES[a.model])
        (val, vi), n = fit(a.model, "loss")
        conv = loss_decreased(run)
        ok = conv and val > ref
        return finish(run, "pass" if ok else "fail", "converged, above the weak-label-only reference" if ok else
                      ("no loss decrease" if not conv else "not above the weak-label-only reference"),
                      "val point mIoU (4 classes)", round(val, 4), round(ref, 4),
                      f"{NOTES[a.model]}; class IoU {vi}, reference {ri}; {n} steps, batch {a.bs}, {int((L >= 0).sum())} labelled "
                      f"points{gpu_note()}")
    guarded(run, NOTES[a.model], go)


if __name__ == "__main__":
    main()
