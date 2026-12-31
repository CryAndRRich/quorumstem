"""PointRow: a network on the single points of a crop, grouped into cells of 2 cm. An encoder uses convolutions on the
fine grids and attention on the coarse ones, and a decoder returns to the finest grid. The features are then collected
per row of 1 cm, in four rings around the bark and with four learnt queries, and passed to the U-Net of the grid
networks. All operations are deterministic."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

from channels import CONTEXT, ROW_CHANNELS
from trunk import DropPath, Trunk, pointwise
from sparse_levels import ATTENTION, GRIDS, levels
from sparse_sums import Children, GroupSum, IntoPatches, OutOfPatches, Parent, SparseConv, halvings

SCALE = 2.5  # scales the coordinates so that a crop looks like a tree on a 5 cm grid
WIDTH, DEPTH, HEADS = (36, 72, 144, 252, 504), (2, 2, 2, 6, 2), (2, 4, 8, 14, 28)  # encoder, finest grid first
UP_WIDTH, UP_HEADS = (72, 72, 144, 252), (4, 4, 8, 14)  # decoder
DROP = 0.3  # stochastic depth of the last block
RINGS = (0.03, 0.3, 0.9)  # m from the bark
QUERIES = 4


class Kernel(nn.Module):

    def __init__(self, c):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(c, 27, c))
        self.bias = nn.Parameter(torch.zeros(c))
        nn.init.normal_(self.weight, std=(27 * c) ** -0.5)

    def forward(self, x, near):
        return SparseConv.apply(x, near, self.weight) + self.bias


class ConvBlock(nn.Module):

    def __init__(self, c):
        super().__init__()
        self.conv = nn.ModuleList([Kernel(c), nn.Linear(c, c), nn.LayerNorm(c)])

    def forward(self, x, level, _):
        return x + self.conv[2](self.conv[1](self.conv[0](x, level["near"])))


def turn(t, pos):
    """Apply rotary position encoding (base 100) to t (P, H, K, D). pos: cell positions (P, K, 3)."""
    d = t.shape[-1] // 3
    freq = 100.0 ** (-torch.arange(0, d, 2, device=t.device).float() / d)
    angle = (pos[..., None].float() * freq).repeat(1, 1, 1, 2).flatten(2)[:, None]  # shape (P, 1, K, 3 d)
    a, b = t.float().unflatten(-1, (3, 2, d // 2)).unbind(-2)
    return (t * angle.cos() + torch.stack([-b, a], -2).flatten(-3) * angle.sin()).to(t.dtype)


class AttentionBlock(nn.Module):

    def __init__(self, c, heads, drop):
        super().__init__()
        self.norm0, self.norm1, self.norm2 = (nn.LayerNorm(c) for _ in range(3))
        self.qkv, self.out, self.heads = nn.Linear(c, 3 * c), nn.Linear(c, c), heads
        self.mlp = nn.Sequential(nn.Linear(c, 4 * c), nn.GELU(), nn.Linear(4 * c, c))
        self.path = DropPath(drop)

    def attend(self, x, level, turn_no):
        take, groups, back, twice = level["patches"][turn_no % 4]
        qkv, cells, out = IntoPatches.apply(self.qkv(x), take, back, twice), level["cell"][take], []
        sizes = [n * k for n, k in groups]
        for (n, k), y, pos in zip(groups, qkv.split(sizes), cells.split(sizes)):
            query, key, value = y.view(n, k, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
            pos = pos.view(n, k, 3)
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION if x.is_cuda else SDPBackend.MATH):  # the default choice
                y = F.scaled_dot_product_attention(turn(query, pos), turn(key, pos), value)  # stores K x K maps
            out.append(y.transpose(1, 2).flatten(0, 1).flatten(1))
        return self.out(OutOfPatches.apply(torch.cat(out), back))

    def forward(self, x, level, turn_no):
        x = self.norm0(x)
        x = x + self.path(self.attend(self.norm1(x), level, turn_no))
        return x + self.path(self.mlp(self.norm2(x)))


def again(part, *args):
    """Run part(*args) without storing its intermediate values and compute them again in the backward pass. This saves
    memory on the two finest grids."""
    if not torch.is_grad_enabled():
        return part(*args)
    return checkpoint(part, *args, use_reentrant=False, preserve_rng_state=False)


class Down(nn.Module):

    def __init__(self, a, b):
        super().__init__()
        self.proj, self.norm = nn.Linear(a, b), nn.ModuleList([nn.LayerNorm(b)])

    def forward(self, x, fine):
        x = self.proj(x)
        x = Children.apply(x, fine["child"], fine["place"], torch.finfo(x.dtype).min).amax(1)
        return F.gelu(self.norm[0](x))


class Join(nn.Module):

    def __init__(self, below, skip, c):
        super().__init__()
        self.below, self.skip = (nn.Sequential(nn.Linear(d, c), nn.LayerNorm(c), nn.GELU()) for d in (below, skip))

    def forward(self, x, skip, level):
        return self.skip(skip) + Parent.apply(self.below(x), level["up"], level["child"])


class PointRows(nn.Module):
    """The network. Input: cells and row channels. Output: logits per row (batch, rows) and, in training, for each cell
    whether a whorl is near its height and at which distance (loss.cell_loss). decay and sam are its own optimiser
    settings (loop.Loop)."""

    precision, decay, sam = torch.bfloat16, 0.05, False

    def __init__(self):
        super().__init__()
        extra = 4 + CONTEXT
        self.embed, self.embed_norm = nn.Linear(3, WIDTH[0]), nn.LayerNorm(WIDTH[0])
        self.extra = nn.Linear(extra, WIDTH[0])
        nn.init.zeros_(self.extra.weight)
        nn.init.zeros_(self.extra.bias)
        rate = torch.linspace(0, DROP, sum(DEPTH)).tolist()
        first = [sum(DEPTH[:s]) for s in range(GRIDS)]
        self.down = nn.ModuleList(Down(WIDTH[s - 1], WIDTH[s]) for s in range(1, GRIDS))
        self.enc = nn.ModuleList(nn.ModuleList(
            ConvBlock(c) if s < ATTENTION else AttentionBlock(c, HEADS[s], rate[first[s] + b]) for b in range(DEPTH[s]))
            for s, c in enumerate(WIDTH))
        below = (*UP_WIDTH[1:], WIDTH[-1])
        self.join = nn.ModuleList(Join(below[s], WIDTH[s], c) for s, c in enumerate(UP_WIDTH))
        self.dec = nn.ModuleList(ConvBlock(c) if s < ATTENTION else AttentionBlock(c, UP_HEADS[s], DROP)
                                 for s, c in enumerate(UP_WIDTH))
        c = UP_WIDTH[0]
        self.query = nn.Sequential(nn.Linear(c + extra, 32), nn.GELU(), nn.Linear(32, QUERIES))
        self.cell_head = nn.Linear(c, 2)
        groups = len(RINGS) + 1
        self.proj, self.trunk = pointwise((groups + QUERIES) * c + groups + ROW_CHANNELS, 128), Trunk()
        self.head = nn.Conv1d(128, 1, 1)
        nn.init.constant_(self.head.bias, -3.0)
        for m in self.trunk.modules():
            if isinstance(m, DropPath):
                m.own = 0.0
        tent = torch.tensor([1., 2., 3., 2., 1.]).view(1, 1, 5) / 3  # rows within 3 cm
        self.register_buffer("tent", tent, persistent=False)

    def smooth(self, total, crops):
        """Turn sums per row (all rows, channels) into (crops, channels, rows), added up over the rows within 3 cm."""
        total = total.view(crops, -1, total.shape[1]).transpose(1, 2)
        return F.conv1d(total.flatten(0, 1)[:, None], self.tent, padding=2).view_as(total)

    def readout(self, x, cells, ring, plans, crops, length):
        """Collect the cell features per row: mean and log count for each ring, and a weighted mean for each query.
        ring: combined index of the row and ring of every cell. Output: (batch, channels, rows)."""
        x, rows, rings = x.float(), crops * length, len(RINGS) + 1
        with torch.autocast("cuda", enabled=False):
            total = GroupSum.apply(torch.cat([x, x.new_ones(len(x), 1)], 1), ring, rows * rings, plans[0])
            total = self.smooth(total.view(rows, -1), crops).unflatten(1, (rings, -1))
            count = total[:, :, -1:]
            out = [(total[:, :, :-1] / count.clamp(min=1).sqrt()).flatten(1, 2), torch.log1p(count[:, :, 0])]
            score = self.query(torch.cat([x, cells["extra"]], 1)).clamp(-8, 8).exp()
            for query in range(QUERIES):
                weight = score[:, query:query + 1]
                total = GroupSum.apply(torch.cat([x * weight, weight], 1), cells["row"], rows, plans[1])
                total = self.smooth(total, crops)
                out.append(total[:, :-1] / total[:, -1:].clamp(min=1e-5))
        return torch.cat(out, 1)

    def rise(self, s, x, skip, level):
        return self.dec[s](self.join[s](x, skip, level), level, 0)

    def features(self, cells, crops):
        """Run the encoder and decoder. Returns the features on the finest grid."""
        level = levels(cells["key"], crops, self.training)
        x = F.gelu(self.embed_norm(self.embed(cells["xyz"] * SCALE) + self.extra(cells["extra"])))
        skips = []
        for s, blocks in enumerate(self.enc):
            x = self.down[s - 1](x, level[s - 1]) if s else x
            for k, block in enumerate(blocks):
                x = again(block, x, level[s], k) if s < 2 else block(x, level[s], k)
            skips.append(x)
        for s in (3, 2, 1, 0):
            part = (self.rise, s, x, skips[s], level[s])
            x = again(*part) if s < 2 else part[0](*part[1:])
        return x

    def forward(self, inputs):
        cells = inputs["cells"]
        crops, _, length = inputs["row"].shape
        x = self.features(cells, crops)
        ring = cells["row"] * (len(RINGS) + 1) + torch.bucketize(cells["off"], cells["off"].new_tensor(RINGS))
        plans = halvings(ring), halvings(cells["row"])
        y = torch.cat([again(self.readout, x, cells, ring, plans, crops, length), inputs["row"].float()], 1)
        return self.head(self.trunk(self.proj(y)))[:, 0], self.cell_head(x) if self.training else None
