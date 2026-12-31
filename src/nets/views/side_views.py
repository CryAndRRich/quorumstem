"""Creates the inputs of SideNet: pictures of the straightened tree from the side with pixels of 1 cm, drawn on the GPU
from the points of a table. For SideNet-Mask, patches of the bark are hidden in training and one more channel shows some
of the whorls."""
import numpy as np
import torch

from config import AZ, CACHE

WAYS, WIDE, NEAR = 8, 256, 0.25  # directions over half a turn, columns, half depth of the second picture (m)
STEPS = 32768  # number of azimuth steps of the table in a full circle
THIN = (0.3, 0.05)  # share of thinned crops, smallest share kept
PATCH = {"share": 0.5, "depth": (0.05, 0.4), "most": 3, "rows": (30, 302), "sectors": (3, 12)}  # hidden bark (m)


def patch_draw(rng, rows):
    """Choose the hidden patches of a crop at random: first and last row, first sector, number of sectors, and depth (m
    from the bark)."""
    depth, out = rng.uniform(*PATCH["depth"]), []
    for _ in range(rng.integers(1, PATCH["most"] + 1)):
        high = int(rng.integers(PATCH["rows"][0], PATCH["rows"][1] + 1))
        low = int(rng.integers(max(rows - high, 1)))
        out.append((low, low + high, int(rng.integers(AZ)), int(rng.integers(PATCH["sectors"][0],
                                                                              PATCH["sectors"][1] + 1)), depth))
    return out


def shown_channel(views):
    """Add an empty channel to the views, in which the shown whorls are marked later (show)."""
    return torch.cat([views, torch.zeros_like(views[:1])])


def show(views, rows):
    """Write one value per row of 2 cm into the channel of the shown whorls."""
    views[-1, 0::2, 0, 0] = rows


class SideViews:
    def __init__(self, dev):
        def load(name):
            return torch.from_numpy(np.load(CACHE / f"{name}.npy")).to(dev)
        self.dev, self.first = dev, np.load(CACHE / "pts_ptr.npy")
        self.count = torch.from_numpy(np.diff(self.first)).to(dev)
        self.angle, self.bark = load("pts_a"), load("rows_rs").float()
        self.off = load("pts_r").float()  # m from the bark
        turn = np.arange(STEPS) * (2 * np.pi / STEPS) - np.arange(WAYS)[:, None] * np.pi / WAYS
        self.cos, self.sin = (torch.from_numpy(wave(turn)).to(dev) for wave in (np.cos, np.sin))

    def draw(self, first, rows, ways, kept=None, patches=()):
        """Draw the rows from `first` on, seen from the directions `ways`. Returns (ways, rows, WIDE, 2): the counts of
        all points and of the points near the plane through the axis. kept: a mask of the points; patches: hidden bark
        (patch_draw)."""
        points = slice(int(self.first[first]), int(self.first[first + rows]))
        row = torch.arange(rows, device=self.dev).repeat_interleave(self.count[first:first + rows])
        angle, off = self.angle[points].long(), self.off[points]
        distance = off + self.bark[first + row]
        if patches:
            sector, deep, hidden = angle // (STEPS // AZ), distance - self.bark[first + row], torch.zeros_like(row) > 0
            for low, high, start, wide, depth in patches:
                hidden |= (row >= low) & (row < high) & ((sector - start) % AZ < wide) & (deep <= depth)
            kept = ~hidden
        distance = distance.double()
        if kept is not None:
            row, angle, distance = row[kept], angle[kept], distance[kept]
        ways = torch.as_tensor(ways, device=self.dev)
        column = torch.floor(distance * self.cos[ways][:, angle] * 100).long() + WIDE // 2
        cells = len(ways) * rows * WIDE
        cell = (torch.arange(len(ways), device=self.dev)[:, None] * rows + row) * WIDE + column
        cell = torch.where((column >= 0) & (column < WIDE), cell, cells)  # one more cell for points outside
        close = torch.where((distance * self.sin[ways][:, angle]).abs() < NEAR, cell, cells)
        both = [torch.bincount(some.view(-1), minlength=cells + 1)[:cells].clamp(max=255) for some in (cell, close)]
        return torch.stack(both, 1).view(len(ways), rows, WIDE, 2).float()

    def whole(self, tree, keep=1.0, rng=None):
        """Draw a whole tree from all directions. If it is thinned, the same points are missing in all of them."""
        rows, kept = tree["rows"] // 2 * 2, None
        if keep < 1:
            points = self.first[tree["off"] + rows] - self.first[tree["off"]]
            kept = torch.from_numpy(rng.random(points) < keep).to(self.dev)
        return self.draw(tree["off"], rows, np.arange(WAYS), kept)

    def crop(self, tree, at, rng, patches=()):
        """Draw an augmented training crop: the rows `at` (of 2 cm, may lie outside the tree) from four directions, each
        mirrored at random. Thinning removes the same share of points in both pictures."""
        ways = (rng.integers(WAYS) + np.arange(0, WAYS, 2)) % WAYS
        flip = torch.from_numpy(rng.random(len(ways)) < 0.5).to(self.dev)
        fine, last = np.stack([2 * at, 2 * at + 1], 1).ravel(), tree["rows"] // 2 * 2 - 1
        inside = torch.from_numpy((fine >= 0) & (fine <= last)).to(self.dev)
        fine = fine.clip(0, last)
        views = self.draw(tree["off"] + int(fine[0]), int(fine[-1] - fine[0]) + 1, ways, patches=patches)
        views = views[:, torch.from_numpy(fine - fine[0]).to(self.dev)] * inside[:, None, None]
        views = torch.where(flip[:, None, None, None], views.flip(2), views)
        if rng.random() < THIN[0]:
            keep = torch.tensor(np.exp(rng.uniform(np.log(THIN[1]), 0)), device=self.dev, dtype=torch.float32)
            near, far = (torch.binomial(part, keep.expand_as(part))
                         for part in (views[..., 1], views[..., 0] - views[..., 1]))
            views = torch.stack([near + far, near], 3)
        return views


def looks(views, at):
    """Return the rows `at` (of 2 cm) of a whole tree twice, seen from the four even and the four odd directions. Any
    further channels are added to both."""
    fine = torch.from_numpy(np.stack([2 * at, 2 * at + 1], 1).ravel()).to(views.device)
    return [torch.cat([views[start:WAYS:2, fine], views[WAYS:, fine]]) for start in range(2)]
