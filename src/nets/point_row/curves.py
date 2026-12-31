"""Position of grid cells along two space-filling curves, Z-order and Hilbert, computed with integers."""
import torch


def z_order(cell, bits):
    """Return the Z-order key of every cell (V, 3) with coordinates of `bits` bits. The first axis provides the highest
    of each three bits."""
    key = torch.zeros_like(cell[:, 0])
    for i in range(bits):
        for axis in range(3):
            key |= ((cell[:, axis] >> i) & 1) << (3 * i + 2 - axis)
    return key


def hilbert(cell, bits):
    """Return the Hilbert key of every cell (V, 3)."""
    x = list(cell.unbind(1))
    for i in range(bits - 1, -1, -1):
        low = (1 << i) - 1
        for axis in range(3):
            on = (x[axis] >> i) & 1
            swap = (x[0] ^ x[axis]) & low * (1 - on)
            x[0] = x[0] ^ (low * on) ^ swap
            if axis:
                x[axis] = x[axis] ^ swap
    key = z_order(torch.stack(x, 1), bits)  # Gray code: every bit is the parity of the bits above it
    for shift in (32, 16, 8, 4, 2, 1):
        key ^= key >> shift
    return key
