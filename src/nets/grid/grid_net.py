"""The grid networks: NearNet, MetreNet, both teachers and RadiusNet. Each has an encoder for its kind of input and a
U-Net along the height (trunk.py). All operations have a deterministic backward pass."""
import torch
import torch.nn as nn

from channels import CHANNELS, CONTEXT, ROW_CHANNELS
from config import BARK_EDGES, RHO_MAX, RHYTHM_GAPS
from encoders import WIDE, BarkConv, PointCells, Shell, bark_stack, ring_stack
from trunk import Trunk, pointwise

BAND_EDGES = (*BARK_EDGES, 1.9, RHO_MAX)  # edges of the distance bands for cells learnt from points


class GridNet(nn.Module):
    """Network with one output per row. forward returns the whorl logits (batch, rows) and None; RadiusNet returns the
    mean and log scale of the difference between the true stem radius and the bark radius in the table (cm). sparse: the
    input has one more channel that marks sparse scans."""

    precision = torch.float16

    def __init__(self, kind, radius=False, sparse=False):
        super().__init__()
        self.kind, self.radius = kind, radius
        wide = 4 * WIDE
        if kind == "ring":
            self.enc = ring_stack(CHANNELS["ring"])
        elif kind == "bark":
            self.enc = bark_stack(CHANNELS["bark"])
        elif kind == "shell":
            self.enc = Shell(CHANNELS["shell"], CHANNELS["plane"] + sparse)
        else:
            each = {"shell_points": 8, "bark_points": 30}[kind]
            self.cells = PointCells(each, BAND_EDGES if kind == "shell_points" else None)
            self.enc = (Shell(2 * each + 2, CHANNELS["plane"]) if kind == "shell_points" else
                        bark_stack(2 * each + 2 + 2 + CONTEXT))
            wide += ROW_CHANNELS
        self.proj = pointwise(wide, 128)
        self.trunk = Trunk()
        self.head = nn.Conv1d(128, 2 if radius else 1, 1)
        with torch.no_grad():
            self.head.bias.fill_(0.0 if radius else -3.0)

    def forward(self, inputs):
        if self.kind == "shell_points":
            y = self.enc(self.cells(inputs["points"]), inputs["plane"])
        elif self.kind == "bark_points":
            y = self.enc(torch.cat([self.cells(inputs["points"]), inputs["plane"]], 1))
        else:
            y = self.enc(*inputs["images"])
        y = y.squeeze(-1) if y.dim() == 4 else y
        if "points" in inputs:
            y = torch.cat([y, inputs["row"].to(y.dtype)], 1)
        y = self.head(self.trunk(self.proj(y)))
        return (y[:, 0], y[:, 1]) if self.radius else (y[:, 0], None)


class RhythmNet(nn.Module):
    """The bark network with two additional tasks: the sector of the labelled branch, and the distribution of the
    internode lengths (`dur`, one per source, used by rhythm_loss.py)."""

    precision = torch.float16

    def __init__(self):
        super().__init__()
        wide = 4 * WIDE
        self.enc0 = nn.Sequential(BarkConv(CHANNELS["bark"], WIDE), BarkConv(WIDE, WIDE))
        self.enc1 = nn.Sequential(BarkConv(WIDE, 2 * WIDE, 2), BarkConv(2 * WIDE, 2 * WIDE, 2),
                                  BarkConv(2 * WIDE, wide, 2), BarkConv(wide, wide, 2), BarkConv(wide, wide, 2))
        self.trunk = Trunk()
        self.head = nn.Conv1d(wide, 1, 1)
        self.proj = nn.Conv1d(wide, WIDE, 1)
        self.head2 = nn.Sequential(BarkConv(2 * WIDE, WIDE), nn.Conv2d(WIDE, 1, 1))
        self.dur = nn.Parameter(torch.zeros(3, RHYTHM_GAPS[1] - RHYTHM_GAPS[0] + 1))
        with torch.no_grad():
            self.head.bias.fill_(-3.0)

    def forward(self, inputs, sectors=False):
        """With `sectors`, also return the logits (batch, rows, sectors) for the position of the labelled branch."""
        early = self.enc0(*inputs["images"])
        y = self.trunk(self.enc1(early).squeeze(-1))
        logit = self.head(y)[:, 0]
        if not sectors:
            return logit, None
        spread = self.proj(y)[..., None].expand(-1, -1, -1, early.shape[-1])
        return logit, self.head2(torch.cat([early, spread], 1))[:, 0]


def build(cfg):
    """Create the grid network for the settings cfg."""
    if cfg["net"] == "point_rows":
        from point_rows import PointRows
        return PointRows()
    if cfg["net"] == "rhythm":
        return RhythmNet()
    return GridNet(cfg["net"], cfg["learns"] == "stem", cfg.get("free_shift", False))
