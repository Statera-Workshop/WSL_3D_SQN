"""ptssl_scene.py - self-supervised learning on whole LiDAR scans, first-pass check (S-train).

    python p4/ptssl_scene.py --model pointcontrast  # pointcontrast depthcontrast also voxel_mae occupancy_mae
Pre-training: KITTI object scans of the train list (data/p4_scene.npz, 16384 points, 51.2 x 51.2 x 4 m, labels unused).
Probe: frozen point features -> linear layer (class-balanced loss), background / vehicle / pedestrian / cyclist, mIoU on the
val list. Reference: the same probe on the same architecture with random weights. Pass: loss decreased, probe above it.
Backbone: dense 3D U-Net on 0.4 x 0.4 x 0.25 m voxels (128 x 128 x 16; mean offset + occupancy), 48 / 96 / 192 / 256
channels, features read at the points by trilinear interpolation. No sparse convolution library is used.
Compact re-implementations from the papers, not the authors' code.
"""
import argparse
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from p4common import DATA, finish, gpu_note, guarded, loss_decreased, make_run, seed

NOTES = {
    "pointcontrast": "PointContrast (Xie et al. 2020): PointInfoNCE (tau 0.07) over 1024 matched points of two views. "
                     "Workshop: both views from one scan (rotation, scale, flip, independent point dropout); the paper uses "
                     "two partial scans of an indoor scene",
    "depthcontrast": "DepthContrast (Zhang et al. 2021): instance discrimination of whole scans, momentum encoder 0.999, "
                     "queue 8192, tau 0.1. Workshop: voxel branch only (paper: also a point branch and cross terms)",
    "also": "ALSO (Boulch et al. 2023): occupancy of query points before / behind each return along the LiDAR ray, decoded "
            "from the nearest point features",
    "voxel_mae": "Voxel-MAE (Hess et al. 2023): 70 % of the occupied 2 x 2 x 2 voxel blocks masked; decoder predicts occupancy, "
                 "number of points and the mean offset of the masked voxels",
    "occupancy_mae": "Occupancy-MAE (Min et al. 2023): range-aware random masking (90 / 70 / 50 % at 0-20 / 20-35 / > 35 m), 3D "
                     "occupancy prediction with a balanced binary loss",
}
LO, SIZE, GRID = (0.0, -25.6, -3.0), (0.4, 0.4, 0.25), (128, 128, 16)


def cb(i, o, s=1):
    return nn.Sequential(nn.Conv3d(i, o, 3, s, 1, bias=False), nn.BatchNorm3d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, ch=(48, 96, 192, 256), out=64):
        super().__init__()
        self.inp = cb(5, ch[0])
        self.down = nn.ModuleList([nn.Sequential(cb(a, b, 2), cb(b, b)) for a, b in zip(ch, ch[1:])])
        self.up = nn.ModuleList([cb(b + a, a) for a, b in zip(ch, ch[1:])])
        self.out = nn.Conv3d(ch[0], out, 1)
        self.dim, self.top = out, ch[-1]

    def forward(self, v, deep=False):
        hs = [self.inp(v)]
        for d in self.down:
            hs.append(d(hs[-1]))
        h = hs[-1]
        for i in range(len(self.up) - 1, -1, -1):
            h = self.up[i](torch.cat([F.interpolate(h, size=hs[i].shape[2:], mode="nearest"), hs[i]], 1))
        return (self.out(h), hs[-1]) if deep else self.out(h)


def cells(p):
    lo, sz, g = (torch.tensor(t, device=p.device) for t in (LO, SIZE, GRID))
    q = (p - lo) / sz
    i = q.floor().long()
    ok = ((i >= 0) & (i < g)).all(-1)
    return i.clamp_min(0).minimum(g - 1), q - q.floor() - 0.5, ok


def voxelize(p, valid=None):
    """p [B, N, 3] m -> [B, 5, X, Y, Z]: mean offset (3), occupancy, log count"""
    B = len(p)
    i, off, ok = cells(p)
    if valid is not None:
        ok = ok & valid
    X, Y, Z = GRID
    f = (torch.arange(B, device=p.device)[:, None] * X * Y * Z + i[..., 0] * Y * Z + i[..., 1] * Z + i[..., 2])[ok]
    n = B * X * Y * Z
    cnt = torch.zeros(n, device=p.device).index_add_(0, f, torch.ones(len(f), device=p.device))
    s = torch.zeros(n, 3, device=p.device).index_add_(0, f, off[ok].float())
    v = torch.cat([s / cnt.clamp_min(1)[:, None], (cnt > 0).float()[:, None], torch.log1p(cnt)[:, None]], 1)
    return v.view(B, X, Y, Z, 5).permute(0, 4, 1, 2, 3)


def sample(f, p):
    """trilinear features of the volume f [B C X Y Z] at the points p [B N 3] -> [B N C]"""
    lo, sz, g = (torch.tensor(t, device=p.device, dtype=torch.float) for t in (LO, SIZE, GRID))
    q = (p - lo) / (sz * g) * 2 - 1
    return F.grid_sample(f.float(), q.flip(-1)[:, :, None, None], align_corners=False)[..., 0, 0].transpose(1, 2)


def augment(p):
    """rotation about the vertical axis (+-45 deg around the scan centre), flip in y, scale"""
    B, dev = len(p), p.device
    a = (torch.rand(B, device=dev) - 0.5) * np.pi / 2
    c, s, o, u = a.cos(), a.sin(), torch.zeros_like(a), torch.ones_like(a)
    R = torch.stack([c, -s, o, s, c, o, o, o, u], 1).view(-1, 3, 3)
    ctr = torch.tensor([25.6, 0.0, 0.0], device=dev)
    q = (p - ctr) @ R * (0.95 + 0.1 * torch.rand(B, 1, 1, device=dev))
    q = q * torch.stack([u, torch.where(torch.rand(B, device=dev) < 0.5, -u, u), u], 1)[:, None]
    return q + ctr


class Base(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = UNet()

    def points(self, p):
        return sample(self.net(voxelize(p)), p)


class PointContrast(Base):
    def loss(self, p):
        i = torch.randint(p.shape[1], (1024,), device=p.device)
        fs, oks = [], []
        for _ in range(2):
            q = augment(p)
            keep = torch.rand(q.shape[:2], device=p.device) < 0.6
            keep[:, i] = True
            fs.append(F.normalize(sample(self.net(voxelize(q, keep)), q[:, i]), dim=-1))
            oks.append(cells(q[:, i])[2])
        ok = oks[0] & oks[1]
        loss = 0
        for a, b, o in zip(fs[0], fs[1], ok):
            a, b = a[o], b[o]
            loss = loss + F.cross_entropy(a @ b.T / 0.07, torch.arange(len(a), device=a.device)) / len(p)
        return loss


class DepthContrast(Base):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(self.net.top + self.net.dim, 256), nn.ReLU(), nn.Linear(256, 128))
        self.t_net, self.t_head = (copy.deepcopy(k).requires_grad_(False) for k in (self.net, self.head))
        self.register_buffer("queue", F.normalize(torch.randn(8192, 128), dim=1))

    @staticmethod
    def embed(net, head, p):
        o, top = net(voxelize(p, torch.rand(p.shape[:2], device=p.device) < 0.8), deep=True)
        return F.normalize(head(torch.cat([top.amax((2, 3, 4)), o.mean((2, 3, 4))], 1)).float(), dim=1)

    def loss(self, p):
        q = self.embed(self.net, self.head, augment(p))
        with torch.no_grad():
            for t, s in ((self.t_net, self.net), (self.t_head, self.head)):
                for x, y in zip(t.parameters(), s.parameters()):
                    x.mul_(0.999).add_(y, alpha=0.001)
            k = self.embed(self.t_net, self.t_head, augment(p))
        lo = torch.cat([(q * k).sum(1, keepdim=True), q @ self.queue.clone().T], 1) / 0.1
        self.queue = torch.cat([k, self.queue[: -len(k)]])
        return F.cross_entropy(lo, torch.zeros(len(q), dtype=torch.long, device=q.device))


class ALSO(Base):
    def __init__(self):
        super().__init__()
        self.dec = nn.Sequential(nn.Linear(self.net.dim + 3, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1))

    def loss(self, p):
        i = torch.randint(p.shape[1], (2048,), device=p.device)
        s = p[:, i]
        r = s.norm(dim=-1, keepdim=True).clamp_min(1)                               # sensor at the origin
        u = torch.rand(*s.shape[:2], 1, device=p.device)
        front = -(0.1 + u * (r * 0.1).clamp(0.5, 3.0))                                # empty: in front of the return
        behind = 0.02 + 0.18 * u                                                      # full: just behind it
        full = torch.rand_like(u) < 0.5
        q = s + s / r * torch.where(full, behind, front)
        q = q + 0.05 * torch.randn_like(q) * (~full)
        f = self.net(voxelize(p))
        a = p[:, torch.randint(p.shape[1], (4096,), device=p.device)]                 # support points near the query
        d, j = torch.cdist(q, a).min(-1)
        b = torch.arange(len(p), device=p.device)[:, None]
        z = torch.cat([sample(f, a[b, j]), q - a[b, j]], -1)
        w = (d < 2.0).float()
        return (F.binary_cross_entropy_with_logits(self.dec(z).float()[..., 0], full[..., 0].float(), reduction="none") * w).sum() \
            / w.sum().clamp_min(1)


class VoxelMAE(Base):
    def __init__(self):
        super().__init__()
        self.head = nn.Conv3d(self.net.dim, 5, 1)

    def loss(self, p):
        v = voxelize(augment(p))
        m = (torch.rand(len(p), 1, *[g // 2 for g in GRID], device=p.device) < 0.7).float()
        m = F.interpolate(m, scale_factor=2, mode="nearest")
        o = self.head(self.net(v * (1 - m))).float()
        occ, m = v[:, 3], m[:, 0]
        neg = m * (1 - occ) * (torch.rand_like(occ) < (occ * m).sum() / ((1 - occ) * m).sum().clamp_min(1))
        w = m * occ + neg                                                               # balanced masked voxels
        l_occ = (F.binary_cross_entropy_with_logits(o[:, 3], occ, reduction="none") * w).sum() / w.sum().clamp_min(1)
        w = m * occ
        l_off = (F.smooth_l1_loss(o[:, :3], v[:, :3], reduction="none").sum(1) * w).sum() / w.sum().clamp_min(1)
        l_cnt = (F.smooth_l1_loss(o[:, 4], v[:, 4], reduction="none") * w).sum() / w.sum().clamp_min(1)
        return l_occ + l_off + l_cnt


class OccupancyMAE(Base):
    def __init__(self):
        super().__init__()
        self.head = nn.Conv3d(self.net.dim, 1, 1)

    def loss(self, p):
        v = voxelize(augment(p))
        x = (torch.arange(GRID[0], device=p.device) + 0.5) * SIZE[0] + LO[0]
        y = (torch.arange(GRID[1], device=p.device) + 0.5) * SIZE[1] + LO[1]
        r = (x[:, None] ** 2 + y[None] ** 2).sqrt()
        ratio = torch.where(r < 20, 0.9, torch.where(r < 35, 0.7, 0.5))[None, None, :, :, None]
        m = (torch.rand(len(p), 1, *GRID, device=p.device) < ratio).float()
        o = self.head(self.net(v * (1 - m))).float()[:, 0]
        occ = v[:, 3]
        pw = ((1 - occ).sum() / occ.sum().clamp_min(1)).clamp(max=20)
        return F.binary_cross_entropy_with_logits(o, occ, pos_weight=pw)


NETS = {"pointcontrast": PointContrast, "depthcontrast": DepthContrast, "also": ALSO, "voxel_mae": VoxelMAE,
        "occupancy_mae": OccupancyMAE}


def probe(net, d, dev, amp, steps, seed_=777):
    """linear layer on frozen point features; mIoU over the 4 classes"""
    torch.manual_seed(seed_)
    net.eval()
    g = np.random.default_rng(seed_)
    head = nn.Sequential(nn.BatchNorm1d(net.net.dim), nn.Linear(net.net.dim, 4)).to(dev)
    opt = torch.optim.Adam(head.parameters(), 3e-3)
    cnt = torch.bincount(d["y_train"].flatten().long(), minlength=4).float().clamp_min(1)
    w = (cnt.sum() / cnt) ** 0.5
    w = w / w.mean()

    def feat(x):
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=amp):
            return net.points(x.float() / 100).float()
    for _ in range(steps):
        i = torch.from_numpy(g.integers(len(d["x_train"]), size=8)).to(dev)
        loss = F.cross_entropy(head(feat(d["x_train"][i]).flatten(0, 1)), d["y_train"][i].flatten().long(), weight=w)
        opt.zero_grad()
        loss.backward()
        opt.step()
    head.eval()
    C = torch.zeros(4, 4, device=dev)
    with torch.no_grad():
        for i in range(0, len(d["x_val"]), 8):
            p = head(feat(d["x_val"][i:i + 8]).flatten(0, 1)).argmax(1)
            C += torch.bincount(d["y_val"][i:i + 8].flatten().long() * 4 + p, minlength=16).view(4, 4).float()
    net.train()
    iou = C.diag() / (C.sum(0) + C.sum(1) - C.diag()).clamp_min(1)
    return iou[C.sum(1) > 0].mean().item(), [round(v, 3) for v in iou.tolist()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--probe-steps", type=int, default=1500)
    ap.add_argument("--max-min", type=float, default=240)
    a = ap.parse_args()
    run = make_run(f"pt4s_{a.model}", "P4_SSL3D", "S-train", a.max_min)

    def go():
        s = seed()
        rng = np.random.default_rng(s)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp = dev.type == "cuda"
        z = np.load(DATA / "p4_scene.npz")
        d = {k: torch.from_numpy(z[k]).to(dev) for k in z.files}
        net = NETS[a.model]().to(dev)
        ref, _ = probe(net, d, dev, amp, a.probe_steps)
        torch.manual_seed(s)
        opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], 1e-3, weight_decay=0.01)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.steps + 1, pct_start=0.05)
        for step in range(a.steps):
            x = d["x_train"][torch.from_numpy(rng.integers(len(d["x_train"]), size=a.bs)).to(dev)].float() / 100
            with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                loss = net.loss(x)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 10)
            opt.step()
            sch.step()
            if step % 25 == 0:
                run.log(step, loss=loss.item())
            if run.out_of_time():
                run.log(step, stopped="time cap")
                break
        val, ious = probe(net, d, dev, amp, a.probe_steps)
        conv = loss_decreased(run)
        ok = conv and val > ref
        return finish(run, "pass" if ok else "fail", "converged, above the random-weight reference" if ok else
                      ("no loss decrease" if not conv else "not above the random-weight reference"),
                      "linear probe point mIoU (background, vehicle, pedestrian, cyclist)", round(val, 4), round(ref, 4),
                      f"{NOTES[a.model]}; class IoU {ious}; {step + 1} steps, batch {a.bs}, {len(d['x_train'])} scans{gpu_note()}")
    guarded(run, NOTES[a.model], go)


if __name__ == "__main__":
    main()
