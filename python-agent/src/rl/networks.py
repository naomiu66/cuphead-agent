"""Branching Rainbow network: one distributional dueling Q-head per action component.

Action Branching (Tavakoli et al. 2018): instead of one Q-value per joint action (3*3*2*2*2*2 = 144),
the network outputs Q_d(s, a_d) for each component d (horizontal, vertical, jump, dash, lock, ex) on top
of a shared state value. The greedy joint action is the per-branch argmax. Combined here with the Rainbow
pieces that matter for the network: dueling (shared V, per-branch advantages), distributional C51
(51 atoms per Q), and noisy linear layers for exploration.

Inputs (from the replay / actor):
    image     (B, stack, H, W, C) uint8   optional (use_image=False drops the CNN)
    state     (B, 16) float32
    entities  (B, K, 10) float32
Output: logits (B, D, A, atoms), A = max actions per branch; padded actions are masked out.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class NoisyLinear(nn.Module):
    """Factorized Gaussian noisy layer (Fortunato et al. 2018), as in Rainbow."""

    def __init__(self, in_features: int, out_features: int, sigma0: float = 0.5):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))
        self.register_buffer("eps_in", torch.zeros(in_features))
        self.register_buffer("eps_out", torch.zeros(out_features))
        bound = 1 / math.sqrt(in_features)
        nn.init.uniform_(self.weight_mu, -bound, bound)
        nn.init.uniform_(self.bias_mu, -bound, bound)
        nn.init.constant_(self.weight_sigma, sigma0 / math.sqrt(in_features))
        nn.init.constant_(self.bias_sigma, sigma0 / math.sqrt(in_features))
        self.reset_noise()

    @staticmethod
    def _f(x):
        return x.sign() * x.abs().sqrt()

    def reset_noise(self):
        self.eps_in.copy_(self._f(torch.randn(self.in_features, device=self.eps_in.device)))
        self.eps_out.copy_(self._f(torch.randn(self.out_features, device=self.eps_out.device)))

    def forward(self, x):
        w = self.weight_mu + self.weight_sigma * torch.outer(self.eps_out, self.eps_in)
        b = self.bias_mu + self.bias_sigma * self.eps_out
        return F.linear(x, w, b)


class BranchLinear(nn.Module):
    """D independent linear layers (one per action branch) computed as one batched matmul.

    Input (B, D, in), output (B, D, out). Optionally noisy (factorized Gaussian per branch). Branches with
    fewer outputs simply ignore the padded columns (they are masked downstream)."""

    def __init__(self, branches: int, in_features: int, out_features: int, noisy: bool, sigma0: float = 0.5):
        super().__init__()
        self.noisy = noisy
        bound = 1 / math.sqrt(in_features)
        self.weight_mu = nn.Parameter(torch.empty(branches, out_features, in_features).uniform_(-bound, bound))
        self.bias_mu = nn.Parameter(torch.empty(branches, out_features).uniform_(-bound, bound))
        if noisy:
            s = sigma0 / math.sqrt(in_features)
            self.weight_sigma = nn.Parameter(torch.full((branches, out_features, in_features), s))
            self.bias_sigma = nn.Parameter(torch.full((branches, out_features), s))
            self.register_buffer("eps_in", torch.zeros(branches, in_features))
            self.register_buffer("eps_out", torch.zeros(branches, out_features))

    def forward(self, x):
        w, b = self.weight_mu, self.bias_mu
        if self.noisy:
            w = w + self.weight_sigma * (self.eps_out[:, :, None] * self.eps_in[:, None, :])
            b = b + self.bias_sigma * self.eps_out
        return torch.einsum("bdi,doi->bdo", x, w) + b


def _noise_buffers(module: nn.Module):
    """(module, buffer name) of every noise buffer, in a fixed order."""
    out = []
    for m in module.modules():
        if isinstance(m, (NoisyLinear, BranchLinear)) and getattr(m, "eps_in", None) is not None:
            out += [(m, "eps_in"), (m, "eps_out")]
    return out


class RandomShift(nn.Module):
    """DrQ image augmentation: pad by `pad` pixels (edge replicate) and crop back at a random offset,
    independently per sample. Works on (B, C, H, W) float images; same idea as DrQ / DrQ-v2."""

    def __init__(self, pad: int = 4):
        super().__init__()
        self.pad = pad

    def forward(self, x):
        b, c, h, w = x.shape
        x = F.pad(x, (self.pad,) * 4, mode="replicate")
        # base grid over the unpadded image, in the padded image's normalized coordinates
        eps_h, eps_w = 1.0 / (h + 2 * self.pad), 1.0 / (w + 2 * self.pad)
        ys = torch.linspace(-1 + eps_h, 1 - eps_h, h + 2 * self.pad, device=x.device)[:h]
        xs = torch.linspace(-1 + eps_w, 1 - eps_w, w + 2 * self.pad, device=x.device)[:w]
        grid = torch.stack(torch.meshgrid(ys, xs, indexing="ij")[::-1], -1)  # (h, w, 2) as (x, y)
        grid = grid.unsqueeze(0).expand(b, h, w, 2)
        shift = torch.randint(0, 2 * self.pad + 1, (b, 1, 1, 2), device=x.device, dtype=x.dtype)
        shift = shift * torch.tensor([2.0 * eps_w, 2.0 * eps_h], device=x.device, dtype=x.dtype)
        return F.grid_sample(x, grid + shift, padding_mode="zeros", align_corners=False)


class BranchingRainbow(nn.Module):
    def __init__(self, *, nvec, state_dim: int, entity_shape, image_shape=None, stack: int = 4,
                 atoms: int = 51, v_min: float = -10.0, v_max: float = 10.0, noisy: bool = True,
                 hidden: int = 512, branch_hidden: int = 128):
        super().__init__()
        self.nvec = list(nvec)
        self.num_branches = len(self.nvec)
        self.max_actions = max(self.nvec)
        self.atoms = atoms
        self.use_image = image_shape is not None
        self.noisy = noisy
        self.v_min, self.v_max = float(v_min), float(v_max)
        self.register_buffer("support", torch.linspace(v_min, v_max, atoms))
        mask = torch.zeros(self.num_branches, self.max_actions, dtype=torch.bool)
        for d, n in enumerate(self.nvec):
            mask[d, :n] = True
        self.register_buffer("action_mask", mask)  # (D, A) True = real action

        vec_dim = state_dim + int(entity_shape[0] * entity_shape[1])
        self.vec = nn.Sequential(nn.Linear(vec_dim, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())
        trunk_in = 256
        if self.use_image:
            h, w, c = image_shape
            in_ch = stack * c
            self.cnn = nn.Sequential(  # Nature DQN encoder
                nn.Conv2d(in_ch, 32, 8, 4), nn.ReLU(), nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
                nn.Conv2d(64, 64, 3, 1), nn.ReLU(), nn.Flatten())
            with torch.no_grad():
                trunk_in += self.cnn(torch.zeros(1, in_ch, h, w)).shape[1]
        self.trunk = nn.Sequential(nn.Linear(trunk_in, hidden), nn.ReLU())

        lin = NoisyLinear if noisy else nn.Linear
        self.value = nn.Sequential(lin(hidden, 256), nn.ReLU(), lin(256, atoms))
        self.adv_hidden = lin(hidden, branch_hidden * self.num_branches)  # all branches in one matmul
        self.adv_out = BranchLinear(self.num_branches, branch_hidden, self.max_actions * atoms, noisy)
        self.branch_hidden = branch_hidden
        self.augment = None  # set to RandomShift(...) for DrQ; applied only when augment=True is passed
        self._noise_flat = None

    def reset_noise(self):
        """Resample all noise with two kernels: the noise buffers are views into one flat tensor."""
        if not self.noisy:
            return
        bufs = _noise_buffers(self)
        if self._noise_flat is None or self._noise_flat.device != bufs[0][0].eps_in.device:
            total = sum(getattr(m, n).numel() for m, n in bufs)
            self._noise_flat = flat = torch.empty(total, device=bufs[0][0].eps_in.device)
            off = 0
            for m, n in bufs:
                t = getattr(m, n)
                m._buffers[n] = flat[off:off + t.numel()].view_as(t)
                off += t.numel()
        flat = self._noise_flat
        flat.normal_()
        torch.mul(flat.sign(), flat.abs().sqrt_(), out=flat)

    def encode(self, obs: dict, augment: bool = False):
        vec = torch.cat([obs["state"], obs["entities"].flatten(1)], 1)
        feats = [self.vec(vec)]
        if self.use_image:
            img = obs["image"]                                   # (B, S, H, W, C) uint8
            b, s, h, w, c = img.shape
            x = img.permute(0, 1, 4, 2, 3).reshape(b, s * c, h, w).float().div_(255.0)
            if augment and self.augment is not None:
                x = self.augment(x)
            feats.append(self.cnn(x))
        return self.trunk(torch.cat(feats, 1))

    def forward(self, obs: dict, augment: bool = False):
        """Returns logits (B, D, A, atoms); padded actions hold -inf-like logits and must be masked."""
        z = self.encode(obs, augment)
        b = z.shape[0]
        v = self.value(z).view(b, 1, 1, self.atoms)
        hid = F.relu(self.adv_hidden(z)).view(b, self.num_branches, self.branch_hidden)
        adv = self.adv_out(hid).view(b, self.num_branches, self.max_actions, self.atoms)
        mask = self.action_mask.view(1, self.num_branches, self.max_actions, 1)
        adv_mean = (adv * mask).sum(2, keepdim=True) / mask.sum(2, keepdim=True)
        logits = v + adv - adv_mean                               # dueling, per branch
        return logits.masked_fill(~mask, -1e9)

    def q_values(self, logits):
        """Expected Q (B, D, A) from logits; padded actions are -inf."""
        q = (logits.softmax(-1) * self.support).sum(-1)
        return q.masked_fill(~self.action_mask, float("-inf"))

    @torch.no_grad()
    def act(self, obs: dict):
        return self.q_values(self(obs)).argmax(-1)               # (B, D)


def project_distribution(next_probs, returns, discounts, support, v_min=None, v_max=None):
    """C51 projection of r + discount * z onto the fixed support.

    next_probs (B, atoms), returns (B,), discounts (B,) (0 for terminal), support (atoms,).
    Pass v_min / v_max as floats to avoid two GPU->CPU syncs.
    """
    if v_min is None or v_max is None:
        v_min, v_max = support[0].item(), support[-1].item()
    atoms = support.numel()
    dz = (v_max - v_min) / (atoms - 1)
    tz = (returns[:, None] + discounts[:, None] * support[None, :]).clamp(v_min, v_max)
    b = (tz - v_min) / dz
    lower, upper = b.floor().long(), b.ceil().long()
    # if b is an exact atom, lower == upper: give the whole mass to it
    lower[(upper > 0) & (lower == upper)] -= 1
    upper[(lower < atoms - 1) & (lower == upper)] += 1
    m = torch.zeros_like(next_probs)
    m.scatter_add_(1, lower, next_probs * (upper.float() - b))
    m.scatter_add_(1, upper, next_probs * (b - lower.float()))
    return m


def rainbow_loss(online: BranchingRainbow, target: BranchingRainbow, batch: dict, augment: bool = False):
    """Branching distributional double-DQN loss.

    Target: per branch d, the online net picks a*_d at the next state and the target net evaluates it.
    The branch targets are averaged into one distribution (BDQ's "mean" target), so all branches
    learn the same state value, then shifted by the n-step return and projected (C51).
    Returns (weighted loss, per-sample loss for the new priorities).
    """
    n = batch["return"].shape[0]
    # online net on obs and next obs in one pass (same noise sample, half the kernel launches)
    both = {k: torch.cat([batch["obs"][k], batch["next_obs"][k]]) for k in batch["obs"]}
    logits = online(both, augment)
    with torch.no_grad():
        a_star = online.q_values(logits[n:]).argmax(-1)                           # (B, D)
        next_logp = target(batch["next_obs"], augment).log_softmax(-1)            # (B, D, A, atoms)
        idx = a_star[..., None, None].expand(-1, -1, 1, online.atoms)
        next_probs = next_logp.gather(2, idx).squeeze(2).exp().mean(1)            # (B, atoms)
        m = project_distribution(next_probs, batch["return"], batch["discount"], online.support,
                                 online.v_min, online.v_max)

    logp = logits[:n].log_softmax(-1)                                             # (B, D, A, atoms)
    idx = batch["action"][..., None, None].expand(-1, -1, 1, online.atoms)
    logp_a = logp.gather(2, idx).squeeze(2)                                       # (B, D, atoms)
    per_branch = -(m[:, None, :] * logp_a).sum(-1)                                # (B, D)
    per_sample = per_branch.mean(1)
    return (batch["weight"] * per_sample).mean(), per_sample.detach()
