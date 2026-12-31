"""Sums, lookups and convolution on the occupied cells of a sparse grid, each with its own backward pass. The standard
gradient of an index operation is very slow in the deterministic mode of PyTorch; here every sum has a fixed order
instead."""
import torch


def padded(x, fill=0.0):
    return torch.cat([x, x.new_full((1, x.shape[1]), fill)])


class Children(torch.autograd.Function):
    """Look up the children of every coarser cell: x (V, C) -> (P, 8, C), with `fill` for missing children. place:
    position of every cell in the output."""

    @staticmethod
    def forward(ctx, x, child, place, fill):
        ctx.place = place
        return padded(x, fill)[child]

    @staticmethod
    def backward(ctx, g):
        return g.flatten(0, 1)[ctx.place], None, None, None


class Parent(torch.autograd.Function):
    """Look up the coarser cell of every cell: x (P, C) -> x[up] (V, C). child: the inverse table."""

    @staticmethod
    def forward(ctx, x, up, child):
        ctx.child = child
        return x[up]

    @staticmethod
    def backward(ctx, g):
        return padded(g)[ctx.child].sum(1), None, None


class IntoPatches(torch.autograd.Function):
    """Arrange the cells in patches: x (V, C) -> x[take] (T, C). back: position of every cell in take; twice: the few
    positions that repeat a cell."""

    @staticmethod
    def forward(ctx, x, take, back, twice):
        ctx.saved = take, back, twice
        return x[take]

    @staticmethod
    def backward(ctx, g):
        take, back, twice = ctx.saved
        out = g[back]
        cell = take[twice]  # a cell is repeated at most once, so nothing has to be added up
        out[cell] = out[cell] + g[twice]
        return out, None, None, None


class OutOfPatches(torch.autograd.Function):
    """Return from patches to cells: x (T, C) -> x[back] (V, C). Every position is read at most once."""

    @staticmethod
    def forward(ctx, x, back):
        ctx.saved = len(x), back
        return x[back]

    @staticmethod
    def backward(ctx, g):
        n, back = ctx.saved
        out = g.new_zeros(n, g.shape[1])
        out[back] = g
        return out, None


def halvings(at):
    """Prepare a GroupSum: sort the cells by group and plan how neighbours within a group are added in pairs until one
    value per group is left."""
    order = torch.argsort(at, stable=True)
    group, steps = at[order], []
    while True:
        n = len(group)
        first = torch.ones(n, dtype=torch.bool, device=at.device)
        first[1:] = group[1:] != group[:-1]
        if bool(first.all()):
            return order, steps, group
        i = torch.arange(n, device=at.device)
        place = i - torch.cummax(torch.where(first, i, 0), 0).values
        left = torch.nonzero(place % 2 == 0)[:, 0]
        right = (left + 1).clamp(max=n - 1)
        steps.append((left, torch.where((right > left) & (group[right] == group[left]), right, n)))
        group = group[left]


class GroupSum(torch.autograd.Function):
    """Sum the cells of every group: x (V, C) -> (n, C). plan: the result of halvings."""

    @staticmethod
    def forward(ctx, x, at, n, plan):
        ctx.at = at
        order, steps, group = plan
        y = x[order]
        for left, right in steps:
            y = y[left] + padded(y)[right]
        out = x.new_zeros(n, x.shape[1])
        out[group] = y
        return out

    @staticmethod
    def backward(ctx, g):
        return g[ctx.at], None, None, None


class SparseConv(torch.autograd.Function):
    """Convolution over the 27 neighbours of every occupied cell: y_v = sum_j K_j x_(v + o_j). Only x and the neighbour
    table are stored for the backward pass."""

    @staticmethod
    def forward(ctx, x, near, kernel):
        ctx.save_for_backward(x, near, kernel)
        pad, k = torch.cat([x, x.new_zeros(1, x.shape[1])]), kernel.to(x.dtype)
        y = torch.zeros(len(x), k.shape[0], device=x.device)
        for j in range(27):
            y += pad[near[j]] @ k[:, j].T
        return y

    @staticmethod
    def backward(ctx, grad):
        x, near, kernel = ctx.saved_tensors
        zero = grad.new_zeros(1, grad.shape[1])
        pad_g, pad_x = torch.cat([grad, zero]), torch.cat([x, x.new_zeros(1, x.shape[1])]).to(grad.dtype)
        gx, gk = (torch.zeros(v.shape, dtype=grad.dtype, device=x.device) for v in (x, kernel))
        for j in range(27):
            gx += pad_g[near[26 - j]] @ kernel[:, j].to(grad.dtype)
            gk[:, j] = grad.T @ pad_x[near[j]]
        return gx.to(x.dtype), None, gk.to(kernel.dtype)
