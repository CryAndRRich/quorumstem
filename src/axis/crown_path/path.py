"""Finds the best path through a series of score maps, one map per slab. Dynamic programming with a quadratic penalty on
sideways steps gives the best cells, and a local average then gives positions finer than the grid."""
import torch
import torch.nn.functional as F

from stem_config import AXIS


def best_path(score, lam):
    """Return the cells (S, 2) of the path with the highest total score. score: maps (S, W, W); lam: penalty per squared
    cell of a sideways step. A step is at most AXIS reach cells."""
    s, w, _ = score.shape
    k = AXIS["reach"]
    d = torch.arange(-k, k + 1, device=score.device)
    step = torch.stack(torch.meshgrid(d, d, indexing="ij"), -1).view(-1, 2)
    cost = lam * step.square().sum(1).to(score)
    total, back = score[0], []
    for i in range(1, s):
        near = F.pad(total[None, None], (k,) * 4, value=-1e9).unfold(2, 2 * k + 1, 1).unfold(3, 2 * k + 1, 1)
        best, arg = (near[0, 0].reshape(w, w, -1) - cost).max(-1)
        back.append(arg)
        total = score[i] + best
    j = int(total.argmax())
    cell = torch.tensor([j // w, j % w], device=score.device)
    out = [cell]
    for arg in reversed(back):
        cell = cell + step[arg[cell[0], cell[1]]]
        out.append(cell)
    return torch.stack(out[::-1])


def offsets(score, cells, temp=1.0):
    """Return the position of the path relative to the centre of the maps (S, 2; m), as a softmax average over 5 x 5
    cells around each path cell. temp scales the scores."""
    s, w, _ = score.shape
    d = torch.arange(-2, 3, device=score.device)
    near = cells[:, None, None] + torch.stack(torch.meshgrid(d, d, indexing="ij"), -1)
    inside = ((near >= 0) & (near < w)).all(-1)
    q = near.clamp(0, w - 1)
    v = score[torch.arange(s, device=score.device)[:, None, None], q[..., 0], q[..., 1]] * temp
    p = v.masked_fill(~inside, -1e9).view(s, -1).softmax(-1)
    return ((near.view(s, -1, 2) * p[..., None]).sum(1) - (w - 1) / 2) * AXIS["cell"]
