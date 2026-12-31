"""The part shared by the grid networks and PointRow: a 1D U-Net along the height of the stem, with stochastic depth."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DropPath(nn.Module):
    """Stochastic depth: skip a residual branch for a whole sample with probability `rate` and rescale the others. Does
    nothing in eval mode. own: a fixed rate that set_drop does not change."""

    def __init__(self, own=None):
        super().__init__()
        self.rate, self.own = own or 0.0, own

    def forward(self, x):
        if not self.training or not self.rate:
            return x
        keep = torch.rand((x.shape[0],) + (1,) * (x.dim() - 1), device=x.device) >= self.rate
        return x * keep.to(x.dtype) / (1 - self.rate)


def set_drop(net, rate):
    """Set the rate of all residual branches that have no fixed rate. With None, no branch is skipped at all."""
    for module in net.modules():
        if isinstance(module, DropPath):
            module.rate = 0.0 if rate is None else rate if module.own is None else module.own


def pointwise(wide_in, wide):
    return nn.Sequential(nn.Conv1d(wide_in, wide, 1, bias=False), nn.BatchNorm1d(wide), nn.GELU())


class Residual(nn.Module):
    def __init__(self, wide, dilation=1):
        super().__init__()
        self.c1 = nn.Conv1d(wide, wide, 5, padding=2 * dilation, dilation=dilation, bias=False)
        self.b1 = nn.BatchNorm1d(wide)
        self.c2 = nn.Conv1d(wide, wide, 5, padding=2 * dilation, dilation=dilation, bias=False)
        self.b2 = nn.BatchNorm1d(wide)
        self.dp = DropPath()

    def forward(self, x):
        return F.gelu(x + self.dp(self.b2(self.c2(F.gelu(self.b1(self.c1(x)))))))


class Granularity(nn.Module):
    """Residual block on height tokens (batch, height, d). It combines two window widths, weighted by the neighbourhood,
    with a branch weighted by the mean of the crop, followed by a feed-forward layer."""

    def __init__(self, d, window=3, ratio=3):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.fc, self.phi = nn.Linear(d, d), nn.Linear(d, d)
        self.conv_w, self.psi = (nn.Conv1d(d, d, window, padding=window // 2, groups=d) for _ in range(2))
        self.conv_kw = nn.Conv1d(d, d, ratio * window, padding=ratio * window // 2, groups=d)
        self.gn = nn.GroupNorm(16, d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.dp1, self.dp2 = DropPath(), DropPath()

    def forward(self, x):
        token = self.ln(x)
        along = token.transpose(1, 2)
        windows = self.psi(along) * (self.conv_w(along) + self.conv_kw(along))
        instant = F.relu(self.phi(token.mean(1, keepdim=True))) * self.fc(token)
        x = x + self.dp1(instant + windows.transpose(1, 2))
        return x + self.dp2(self.ff(self.gn(x.transpose(1, 2)).transpose(1, 2)))


class Trunk(nn.Module):
    """U-Net from (batch, 128, rows) to (batch, 128, rows). The number of rows must be a multiple of 16."""

    def __init__(self, wide=(128, 128, 192, 256, 256)):
        super().__init__()
        self.lev0 = Residual(wide[0])
        self.down = nn.ModuleList(
            nn.Sequential(nn.Conv1d(wide[i - 1], wide[i], 2, stride=2, bias=False), nn.BatchNorm1d(wide[i]), nn.GELU(),
                          Residual(wide[i])) for i in range(1, 5))
        self.mid = nn.Sequential(*(Residual(wide[4], dilation) for dilation in (1, 2, 4, 8)))
        self.sgp = nn.Sequential(Granularity(wide[4]), Granularity(wide[4]))
        self.up = nn.ModuleList(nn.Sequential(*pointwise(wide[i] + wide[i - 1], wide[i - 1]), Residual(wide[i - 1]))
                                for i in range(4, 0, -1))

    def forward(self, y):
        skips = [self.lev0(y)]
        for down in self.down:
            skips.append(down(skips[-1]))
        y = self.sgp(self.mid(skips[-1]).transpose(1, 2)).transpose(1, 2)
        for i, up in zip(range(3, -1, -1), self.up):
            y = up(torch.cat([y.repeat_interleave(2, -1), skips[i]], 1))  # nearest-neighbour upsampling
        return y
