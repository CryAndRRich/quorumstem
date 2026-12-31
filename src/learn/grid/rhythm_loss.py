"""Two additional losses of the rhythm network: the sector of the labelled branch, and the sequence of whorls as a
semi-Markov chain with a learnt distribution of the internode lengths per source."""
import torch
import torch.nn.functional as F

from config import AZ, RHYTHM_BIN, RHYTHM_GAPS

NEVER = -1e4
SHORTEST, LONGEST = RHYTHM_GAPS


def clicked_sector(table, rows, valid, turn, mirror):
    """Return the sector of the labelled branch for every row, rotated like the input, or -1 if there is none."""
    label, turn = table.row["azlab"][rows], table.gpu(turn)[:, None]
    sector = torch.where(table.gpu(mirror)[:, None], turn - label, label - turn) % AZ
    return torch.where((label >= 0) & (valid > 0), sector, torch.full_like(label, -1))


def sector_loss(logit, sector):
    """Cross-entropy over the sectors for rows with a labelled branch. The target is 0.6 for its sector and 0.2 for each
    neighbour."""
    known = sector >= 0
    if not known.any():
        return logit.sum() * 0
    share = F.log_softmax(logit[known], -1)
    target = sum(weight * F.one_hot((sector[known] + step) % AZ, AZ).float()
                 for step, weight in ((-1, 0.2), (0, 0.6), (1, 0.2)))
    return -(target * share).sum(-1).mean()


def log_partition(score, gaps):
    """Return the log sum of the scores of all possible whorl sequences (batch, bins). Computed in blocks of SHORTEST
    bins."""
    batch, bins = score.shape
    dev, choices = score.device, LONGEST - SHORTEST + 1
    back = LONGEST - SHORTEST + torch.arange(SHORTEST, device=dev)[:, None] - torch.arange(choices, device=dev)[None]
    history = torch.full((batch, LONGEST), NEVER, device=dev)
    blocks = []
    for low in range(0, bins, SHORTEST):
        size = min(SHORTEST, bins - low)
        reach = torch.logsumexp(history[:, back[:size]] + gaps[:, None], -1)
        blocks.append(score[:, low:low + size] + F.softplus(reach))
        history = torch.cat([history[:, size:], blocks[-1]], 1)
    return F.softplus(torch.logsumexp(torch.cat(blocks, 1), 1))


def log_labelled(score, gaps, whorl):
    """Return the log sum of the scores of all sequences that match the labels within one bin, the number of labels, and
    whether all their internodes have a possible length. The product of 3 x 3 matrices is computed in pairs."""
    (batch, bins), dev = score.shape, score.device
    count = whorl.sum(1)
    place = torch.where(whorl, torch.arange(bins, device=dev), bins).sort(1).values
    gap = place.diff(1)
    pair = torch.arange(1, bins, device=dev) < count[:, None]
    possible = (count > 0) & ((gap >= SHORTEST) & (gap <= LONGEST) | ~pair).all(1)
    most = min(bins, bins // SHORTEST + 1)
    real = torch.arange(most, device=dev) < count[:, None]
    near = (place[:, :most, None] + torch.arange(-1, 2, device=dev)).clamp(0, bins - 1)
    own = torch.gather(score, 1, near.view(batch, -1)).view(batch, most, 3)
    gap = near[:, 1:, None, :] - near[:, :-1, :, None]
    prior = torch.gather(gaps, 1, (gap - SHORTEST).clamp(0, LONGEST - SHORTEST).view(batch, -1)).view(gap.shape)
    chain = torch.where((gap >= SHORTEST) & (gap <= LONGEST), prior, NEVER) + own[:, 1:, None, :]
    same = torch.full((3, 3), NEVER, device=dev).fill_diagonal_(0)
    chain = torch.where(real[:, 1:, None, None], chain, same)
    while chain.shape[1] > 1:
        if chain.shape[1] % 2:
            chain = torch.cat([chain, same.expand(batch, 1, 3, 3)], 1)
        chain = torch.logsumexp(chain[:, 0::2, :, :, None] + chain[:, 1::2, None], 3)
    return torch.logsumexp((own[:, 0, :, None] + chain[:, 0]).view(batch, -1), 1), count, possible


def chain_loss(logit, whorl, weight, source, durations):
    """Return the negative log likelihood of the labelled whorls, divided by the number of labels. Crops with an
    impossible internode are left out."""
    batch = len(logit)
    score = logit.view(batch, -1, RHYTHM_BIN).amax(-1)
    labelled, whorl = (v.view(batch, -1, RHYTHM_BIN).amax(-1) > 0 for v in (weight, whorl))
    score = torch.where(labelled, score, torch.full_like(score, NEVER))
    gaps = F.log_softmax(durations, -1)[source]
    every = log_partition(score, gaps)
    ours, count, possible = log_labelled(score, gaps, whorl)
    loss = (every - ours) / count.clamp(min=1)
    return (loss * possible).sum() / possible.sum().clamp(min=1)
