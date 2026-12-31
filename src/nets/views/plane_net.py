"""PlaneNet: a network that follows the branches back to the stem on vertical half planes around it."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from common import SOURCES

WIDE, ROWS_WIDE, DROP = 40, 160, 0.15  # channels on the planes, channels along the stem, dropout along the stem
# Outputs per row: density of labels, below the lowest label, above the highest label, difference between stem and bark
# radius (cm), label within TOL, and the whorl heat that is used for the vote
OUTPUTS = ("density", "below", "above", "radius", "near", "heat")


def norm(wide):
    return nn.GroupNorm(min(8, wide // 8), wide)


class Conv(nn.Module):
    """3 x 3 convolution, dilated along the height. ring: treat the last axis as a closed circle around the stem."""

    def __init__(self, wide_in, wide, dilation=1, ring=False):
        super().__init__()
        self.conv = nn.Conv2d(wide_in, wide, 3, dilation=(dilation, 1), bias=False)
        self.dilation, self.ring = dilation, ring

    def forward(self, x):
        x = F.pad(x, (1, 1, 0, 0), mode="circular" if self.ring else "constant")
        return self.conv(F.pad(x, (0, 0, self.dilation, self.dilation)))


class Block(nn.Module):
    def __init__(self, wide, dilation=1):
        super().__init__()
        self.seq = nn.Sequential(norm(wide), nn.GELU(), Conv(wide, wide, dilation), norm(wide), nn.GELU(),
                                 Conv(wide, wide))

    def forward(self, x):
        return x + (checkpoint(self.seq, x, use_reentrant=False) if self.training else self.seq(x))


class Along(nn.Module):
    """Residual layers along the height of the stem."""

    def __init__(self, wide, dilation):
        super().__init__()
        self.seq = nn.Sequential(norm(wide), nn.GELU(), nn.Conv1d(wide, wide, 3, padding=dilation, dilation=dilation),
                                 norm(wide), nn.GELU(), nn.Dropout(DROP), nn.Conv1d(wide, wide, 3, padding=1))

    def forward(self, x):
        return x + self.seq(x)


class PlaneNet(nn.Module):
    """The network. Input: planes (trees, 4, half planes, rows of 2 cm, columns), context (trees, 7, rows of 1 cm) and
    the source. Output: (trees, OUTPUTS, rows of 1 cm)."""

    def __init__(self):
        super().__init__()
        one, two, three = WIDE, 2 * WIDE, 3 * WIDE
        self.planes = nn.Sequential(
            Conv(5, one), Block(one), Block(one, 2), nn.Conv2d(one, two, (1, 2), (1, 2)), Block(two), Block(two, 4),
            nn.Conv2d(two, three, (1, 2), (1, 2)), Block(three), Block(three, 4))
        self.look = nn.Conv2d(three, 1, 1)
        self.around = nn.Sequential(Conv(6 * WIDE, 4 * WIDE, ring=True), nn.GELU(), Conv(4 * WIDE, 4 * WIDE, ring=True))
        self.up = nn.ConvTranspose1d(8 * WIDE, 5 * WIDE, 2, 2)
        self.context, self.source = nn.Conv1d(7, 32, 1), nn.Embedding(len(SOURCES), 32)
        self.join = nn.Conv1d(5 * WIDE + 64, ROWS_WIDE, 1)
        self.fine = nn.Sequential(*(Along(ROWS_WIDE, dilation) for dilation in (1, 2, 4, 8)))
        self.far = nn.Sequential(nn.Conv1d(ROWS_WIDE, ROWS_WIDE, 4, 4),
                                 *(Along(ROWS_WIDE, dilation) for dilation in (1, 2, 4, 8, 16) * 2),
                                 nn.ConvTranspose1d(ROWS_WIDE, ROWS_WIDE, 4, 4))
        self.last = nn.Sequential(*(Along(ROWS_WIDE, dilation) for dilation in (1, 2, 4)), norm(ROWS_WIDE), nn.GELU())
        self.out = nn.Conv1d(ROWS_WIDE, len(OUTPUTS), 1)
        nn.init.zeros_(self.out.weight)
        with torch.no_grad():
            self.out.bias.copy_(torch.tensor([-3.7, 1.0, 1.0, 0.0, -1.0, -1.5]))

    def forward(self, planes, context, source):
        trees, _, around, rows, columns = planes.shape
        place = torch.linspace(0, 1, columns, device=planes.device).expand(trees * around, 1, rows, columns)
        x = self.planes(torch.cat([planes.transpose(1, 2).flatten(0, 1), place], 1))
        x = torch.cat([(x * self.look(x).softmax(3)).sum(3), x.amax(3)], 1)
        x = self.around(x.view(trees, around, -1, rows).permute(0, 2, 3, 1))
        x = self.up(torch.cat([x.mean(3), x.amax(3)], 1))
        kind = self.source(source)[..., None].expand(-1, -1, 2 * rows)
        x = self.fine(self.join(torch.cat([x, self.context(context), kind], 1)))
        return self.out(self.last(x + self.far(x)))
