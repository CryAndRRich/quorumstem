"""The sparse grids of PointRow: the occupied cells of a batch at five cell sizes. Fine grids store the 27 neighbours of
every cell, coarse grids store attention patches along four space-filling curves, and each grid stores the links to the
next coarser one."""
import torch

from curves import hilbert, z_order

SPAN = 2048  # largest number of cells per axis; 41 m at 2 cm
GRIDS, ATTENTION = 5, 3  # number of grids; index of the first grid that uses attention
PATCH = 1024  # cells per attention patch
STEPS27 = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]


def split(key):
    """Return the cell (V, 3) and the crop of every key."""
    return torch.stack([key // SPAN ** 2 % SPAN, key // SPAN % SPAN, key % SPAN], 1), key // SPAN ** 3


def coarser(key):
    """Return the sorted keys of the cells that are twice as large, and the index of the larger cell for every cell.
    Cells start at 1, so the key of a neighbour always stays in the same crop."""
    cell, crop = split(key)
    half = (cell + 1) // 2
    return torch.unique(((crop * SPAN + half[:, 0]) * SPAN + half[:, 1]) * SPAN + half[:, 2], return_inverse=True)


def neighbours(key):
    """Return the index of the 27 neighbours of every cell (27, V), with V for empty cells. The keys must be sorted."""
    out = []
    for a, b, c in STEPS27:
        want = key + (a * SPAN + b) * SPAN + c
        at = torch.searchsorted(key, want).clamp(max=len(key) - 1)
        out.append(torch.where(key[at] == want, at, len(key)))
    return torch.stack(out).int()


def patches(cell, crop, crops, mix):
    """Divide the cells into attention patches along each curve. Returns the cells of all patches, the number of patches
    by length, the position of every cell, and the positions at which a cell is repeated. A crop with fewer than PATCH
    cells forms one short patch; otherwise its last patch consists of its last PATCH cells. mix: use the curves in
    random order."""
    depth, swap = int(cell.max() + 1).bit_length(), cell[:, [1, 0, 2]]
    codes = [z_order(cell, depth), z_order(swap, depth), hilbert(cell, depth), hilbert(swap, depth)]
    parts, first = {}, 0  # length -> (first cell of the patch, number of its last cells that take their result from it)
    for size in torch.bincount(crop, minlength=crops).tolist():
        for k in range(0, size, PATCH):
            end = min(k + PATCH, size)
            start = max(end - PATCH, 0)
            parts.setdefault(end - start, []).append((first + start, end - k))
        first += size
    groups = [(len(group), length) for length, group in parts.items()]
    start, own, length = torch.tensor([(a, b, n) for n, group in parts.items() for a, b in group],
                                      device=cell.device).unbind(1)
    patch = torch.repeat_interleave(torch.arange(len(length), device=cell.device), length)
    place = torch.arange(len(patch), device=cell.device) - (torch.cumsum(length, 0) - length)[patch]
    mine = place >= (length - own)[patch]
    row = start[patch] + place
    out = []
    for m in (torch.randperm(4).tolist() if mix else range(4)):
        take = torch.argsort(codes[m] + (crop << 3 * depth), stable=True)[row]
        back = torch.empty(len(cell), dtype=torch.long, device=cell.device)
        back[take[mine]] = torch.nonzero(mine)[:, 0]
        out.append((take, groups, back, torch.nonzero(~mine)[:, 0]))
    return out


def levels(key, crops, mix):
    """Build all grids of a batch from the sorted keys of its finest cells: cells, neighbours or patches, and the links
    between a cell and the next coarser one."""
    out = []
    for s in range(GRIDS):
        cell, crop = split(key)
        level = {"cell": cell}
        if s < ATTENTION:
            level["near"] = neighbours(key)
        else:
            level["patches"] = patches(cell, crop, crops, mix)
        out.append(level)
        up_key, up = coarser(key)
        side = (cell + 1) % 2
        child = torch.full((len(up_key) * 8,), len(key), device=key.device)
        place = up * 8 + side[:, 0] * 4 + side[:, 1] * 2 + side[:, 2]
        child[place] = torch.arange(len(key), device=key.device)
        level["up"], level["child"], level["place"] = up, child.view(-1, 8), place
        key = up_key
    return out
