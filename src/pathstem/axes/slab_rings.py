"""Searches for rings in the slabs of a terrestrial scan. Each slab is divided into thin layers, and a cell gets the
share of layers in which it contains a point. The stem is present in all layers, branches and foliage are not. Rings of
every radius are compared with these maps by FFT, and the best sequence of rings from slab to slab gives the coarse
stem."""
import numpy as np
from numba import njit
from scipy import fft

RADII = np.array([0.02, 0.03, 0.04, 0.05, 0.065, 0.08, 0.10, 0.12, 0.14, 0.165, 0.19, 0.22, 0.25, 0.28])
CELL = 0.02  # m
SLAB, LAYER = 0.5, 0.02  # m
BARK = 0.013  # m: width of a ring
CHOICES = 60  # rings kept a slab


def bounds(heights):
    """Return the lowest point (ignoring stray points) and the highest point of a cloud sorted by height."""
    return float(np.quantile(heights, 0.0005)), float(heights[-1])


def generic_taper(above, height, breast):
    """Return the typical radius (m) at a height above the ground for a tree with the given height and radius at 1.3
    m."""
    left = np.clip((height - above) / max(height - 1.3, 1.0), 0.0, 1.2)
    return np.maximum(breast * left**0.75, 0.01)


@njit(cache=True)
def persistence(points, corner_x, corner_y, columns, lines, floor, slabs):
    """Return the share of layers in which each cell contains a point (slabs, columns, lines). The points must be sorted
    by height."""
    share = np.zeros((slabs, columns, lines), np.float32)
    last = np.full((slabs, columns, lines), -1, np.int32)
    for i in range(len(points)):
        slab = int((points[i, 2] - floor) / SLAB)
        if slab < 0 or slab >= slabs:
            continue
        column = int((points[i, 0] - corner_x) / CELL)
        line = int((points[i, 1] - corner_y) / CELL)
        if column < 0 or line < 0 or column >= columns or line >= lines:
            continue
        layer = int((points[i, 2] - floor - slab * SLAB) / LAYER)
        if last[slab, column, line] != layer:
            last[slab, column, line] = layer
            share[slab, column, line] += 1.0
    return share / int(round(SLAB / LAYER))


def ring_kernels(size):
    """Return the templates of all radii on a periodic grid of size x size cells: positive on the ring, negative
    inside."""
    along = np.fft.fftfreq(size) * size * CELL
    away = np.hypot(along[:, None], along[None])
    kernels = []
    for radius in RADII:
        ring = np.exp(-0.5 * ((away - radius) / BARK) ** 2)
        ring /= ring.sum()
        inside = (away < max(radius - 2.2 * BARK, 0.0)).astype(float)
        if inside.sum() > 0:
            inside /= inside.sum()
        kernels.append(ring - 0.7 * inside)
    return np.array(kernels, np.float32)


class SlabRings:
    """Scores of all rings: fits[slab] is an array (radii, columns, lines)."""

    def __init__(self, points):
        self.floor, self.top = bounds(points[:, 2])
        slabs = max(int(np.ceil((self.top - self.floor) / SLAB)), 2)
        across, along = (np.quantile(points[::7, axis], [0.002, 0.998]) for axis in (0, 1))
        self.corner = across[0] - 0.4, along[0] - 0.4
        columns, lines = (int((ends[1] - ends[0] + 0.8) / CELL) + 1 for ends in (across, along))
        self.middle = 0.5 * (across[0] + across[1]), 0.5 * (along[0] + along[1])
        self.heights = self.floor + (np.arange(slabs) + 0.5) * SLAB
        self.columns = self.corner[0] + (np.arange(columns) + 0.5) * CELL
        self.lines = self.corner[1] + (np.arange(lines) + 0.5) * CELL
        maps = persistence(points, *self.corner, columns, lines, self.floor, slabs)
        size = fft.next_fast_len(max(columns, lines) + 32)
        kernels = np.conj(fft.rfft2(ring_kernels(size), workers=1))
        self.fits = [fft.irfft2(fft.rfft2(one, s=(size, size), workers=1)[None] * kernels, s=(size, size),
                                workers=1)[:, :columns, :lines] for one in maps]

    def best(self, fits, low, high, mask=None):
        """Return the best rings of a slab as (x, y, radius, fit), with a radius between low and high. mask: allowed
        cells."""
        allowed = (RADII >= low) & (RADII <= high)
        if not allowed.any():
            allowed = np.zeros(len(RADII), bool)
            allowed[np.abs(RADII - 0.5 * (low + high)).argmin()] = True
        fits, radii = fits[allowed], RADII[allowed]
        strongest = fits.max(0)
        if mask is not None:
            strongest = np.where(mask, strongest, -1e3)
        count = max(min(CHOICES, int((strongest > -1e2).sum())), 1)
        cells = np.argpartition(strongest.ravel(), -count)[-count:]
        column, line = np.unravel_index(cells, strongest.shape)
        radius = radii[fits[:, column, line].argmax(0)]
        return np.c_[self.corner[0] + (column + 0.5) * CELL, self.corner[1] + (line + 0.5) * CELL, radius,
                     strongest[column, line]]


def ring_path(rings, costs):
    """Choose one ring per slab with the lowest total cost. The cost of a step between slabs is low if the centre hardly
    moves and the radius slowly decreases upwards. rings: list of arrays (n, 4); costs: cost of every ring."""
    total, back = costs[0], []
    for below, here, cost in zip(rings, rings[1:], costs[1:]):
        shift = np.hypot(here[:, None, 0] - below[None, :, 0], here[:, None, 1] - below[None, :, 1])
        growth = here[:, None, 2] - below[None, :, 2]
        step = (np.maximum(shift - 0.02, 0) / (0.10 * SLAB + 0.02)) ** 2
        step += (np.maximum(growth, 0) / 0.03) ** 2 + (np.maximum(-growth - 0.02, 0) / 0.05) ** 2
        step = np.minimum(step, 25.0) * 0.25 + total[None]
        back.append(step.argmin(1))
        total = step.min(1) + cost
    return follow(rings, back, int(total.argmin()))


def follow(choices, back, last):
    """Return the best path by following the stored choices back from its last element."""
    path = [last]
    for before in reversed(back):
        path.append(int(before[path[-1]]))
    return np.array([rows[place] for rows, place in zip(choices, reversed(path))])
