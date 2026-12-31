"""SideNet: reads side views of the whole tree with the first three stages of a ConvNeXt-Tiny that was pretrained on
photographs and is trained further. The views from different directions are combined by their mean, maximum and standard
deviation. SideNet-Mask has one more input channel that shows some of the whorls."""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from timm.layers import DropPath
from torch.utils.checkpoint import checkpoint

import common
from config import PHOTO_WEIGHTS

STAGE_WIDTHS = (96, 192, 384)
CELL = 8  # rows of 1 cm per cell of the coarsest feature map


class RowLayers(nn.Module):
    """Turn the features of rows of 2 cm (batch, wide, rows) into one logit per row, using 1.2 m above and below. shown:
    one more input channel, whose weights start at 0."""

    def __init__(self, wide, shown, inner=48):
        super().__init__()
        reach = (1, 2, 4, 8, 16)
        self.seq = nn.ModuleList(nn.Conv1d(wide if i == 0 else inner, inner, 5, padding=2 * k, dilation=k, bias=False)
                                 for i, k in enumerate(reach))
        self.bn = nn.ModuleList(nn.BatchNorm1d(inner) for _ in reach)
        self.head = nn.Conv1d(inner, 1, 1)
        if shown:
            self.seq[0].weight = nn.Parameter(F.pad(self.seq[0].weight.detach(), (0, 0, 0, 1)))

    def forward(self, y):
        for i, (conv, norm) in enumerate(zip(self.seq, self.bn)):
            step = F.gelu(norm(conv(y)))
            y = step if i == 0 else y + step
        return self.head(y)[:, 0]


class SideNet(nn.Module):
    """The network. Input: point counts (trees, directions, rows of 1 cm, columns, 2 pictures). Output: logits (trees,
    rows of 2 cm). masked: the last direction holds the whorls that are shown to the network."""

    def __init__(self, cfg):
        super().__init__()
        photo = timm.create_model("convnext_tiny", num_classes=0)
        weights = load_file(common.INPUT / PHOTO_WEIGHTS[cfg["photos"]])
        photo.load_state_dict({name: value for name, value in weights.items() if not name.startswith("head.fc.")})
        self.cfg, neck = cfg, cfg["neck"]
        self.stem, self.stages = photo.stem, photo.stages[:len(STAGE_WIDTHS)]
        self.less = nn.ModuleList(nn.Conv2d(width, neck, 1, bias=False) for width in (1, *STAGE_WIDTHS))
        self.bn = nn.BatchNorm2d(neck)
        self.trunk = RowLayers(2 * 3 * neck, cfg["masked"])
        blocks = [block for stage in self.stages for block in stage.blocks]
        for i, block in enumerate(blocks if cfg["drop"] else ()):
            block.drop_path = DropPath(cfg["drop"] * i / (len(blocks) - 1))

    def groups(self):
        """Return the parameter groups with their learning rates: the last pretrained stage, half its rate for the
        earlier stages, and the new layers."""
        layers = [self.stem, *self.stages]
        rates = [self.cfg["photo_rate"] * 0.5 ** (len(layers) - 1 - i) for i in range(len(layers))]
        return [*({"params": list(layer.parameters()), "lr": rate} for layer, rate in zip(layers, rates)),
                {"params": [p for part in (self.less, self.bn, self.trunk) for p in part.parameters()],
                 "lr": self.cfg["new_rate"]}]

    def forward(self, views):
        rows = views.shape[2]
        views = F.pad(views, (0, 0, 0, 0, 0, -rows % CELL))  # pad to whole cells
        if self.cfg["masked"]:
            views, shown = views[:, :-1], views[:, -1, 0::2, 0, 0][:, None]
        trees, ways = views.shape[:2]
        every, near = views.flatten(0, 1).unbind(3)
        x = torch.stack([every, near, every - near], 1).sqrt()
        level = F.avg_pool1d(x.mean(3), 101, 1, 50, count_include_pad=False)  # mean over 1 m of height
        x = ((x / (level[..., None] + 0.1)).clamp(max=8) / 8 - 0.45) / 0.225
        with torch.autocast(x.device.type, torch.bfloat16):
            x = self.stem(x.repeat_interleave(2, 2))
            size = x.shape[2:]
            place = ((torch.arange(size[1], device=x.device) + 0.5) / size[1] * 2 - 1).abs()  # distance from the stem
            joined = self.less[0](place.expand(1, 1, *size))
            for stage, less in zip(self.stages, self.less[1:]):
                x = stage.downsample(x)
                for block in stage.blocks:
                    x = checkpoint(block, x, use_reentrant=False) if self.training else block(x)
                joined = joined + F.interpolate(less(x), size=size, mode="nearest")
            x = F.gelu(self.bn(joined))
        x = x.float()
        y = torch.cat([x.mean(3), x.amax(3)], 1).view(trees, ways, 2 * self.cfg["neck"], -1)
        spread = (y.var(1, correction=0) + 1e-4).sqrt()
        y = torch.cat([y.mean(1), y.amax(1), spread], 1)
        return self.trunk(torch.cat([y, shown], 1) if self.cfg["masked"] else y)[:, :rows // 2]
