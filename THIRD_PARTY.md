# Third-party code, weights and data

## Code in this repository

These files are ported from other projects or build on their code. All of them were changed to be compatible with the rest of the codebase. The licence texts are in `licenses/`.

| part, in `src/` | origin | licence | what was taken |
|---|---|---|---|
| `stems/fsct_net.py`, `roles/wood_role.py` | [FSCT](https://github.com/SKrisanski/FSCT) @68e2f1e, `scripts/{model,preprocessing,inference,other_parameters}.py` | GPL-3.0, `LICENSE` | the network and the inference steps, ported to plain PyTorch. The point operations behave like PyG 1.7.2 and torch-cluster 1.5.9 on CUDA. Two changes make the result reproducible: point sampling starts at index 0, and boxes with too many points are subsampled with a fixed seed |
| `stems/measures/vertical.py` | [dendromatics](https://github.com/3DFin/dendromatics) @af169c1, `stripe.verticality_clustering_iteration`; [pgeof](https://github.com/drprojects/point_geometric_features) @ab8f14e, `compute_features_selected` | GPL-3.0, `LICENSE`; MIT, `licenses/pgeof.txt` | the verticality filter (voxels of 2 cm, radius 0.1 m, threshold 0.7), rewritten |
| `nets/point_row/point_rows.py` | LitePT as in [ForPT](https://github.com/prs-eth/ForPT) @a06dfd8, `forpt/models/litept/litept_v1m1.py` | MIT, `licenses/ForPT.txt` | the layout of the encoder and decoder, rewritten with deterministic operations. The decoder uses LayerNorm instead of BatchNorm |
| `nets/point_row/curves.py` | [Pointcept](https://github.com/Pointcept/Pointcept), `serialization/{z_order,hilbert}.py` | MIT, `licenses/Pointcept.txt` | the order of the cells along both curves, computed with integers instead of bit arrays |
| `learn/grid/schedule_free.py` | [schedule_free](https://github.com/facebookresearch/schedule_free) | Apache-2.0, `licenses/schedule_free.txt` | the AdamW optimiser, rewritten and shortened |

Because the FSCT port is GPL code, the whole repository is licensed under the GNU GPL, version 3 (`LICENSE`).

## Published methods

These parts implement or build on ideas from published papers.

| part, in `src/` | method | source |
|---|---|---|
| `stems/fsct_net.py` | segmentation of forest point clouds | Krisanski et al. 2021, [10.3390/rs13081413](https://doi.org/10.3390/rs13081413) |
| `stems/measures/vertical.py` | stem stripe of 3DFin | Laino et al. 2024, [10.1093/forestry/cpae020](https://doi.org/10.1093/forestry/cpae020) |
| `stems/measures/slices.py`, `hyper` | circle fit without essential bias | Al-Sharadqah and Chernov 2009, [10.1214/09-EJS419](https://doi.org/10.1214/09-EJS419) |
| `stems/taper/taper_parts.py`, `kozak`; `KOZAK` in `stems/stem_config.py` | taper curve; its values for Norway spruce over bark (eq. 1, table 2) | Pukkala et al. 2019, [10.14214/sf.10187](https://doi.org/10.14214/sf.10187) |
| `tables/cloud.py`, `relief_origin` | branch origins on the unrolled bark | Yrttimaa et al. 2024, [10.1093/forestry/cpad062](https://doi.org/10.1093/forestry/cpad062) |
| `nets/grid/trunk.py`, `Granularity` | scalable-granularity layer of TriDet (eq. 1 to 3) | Shi et al. 2023, [10.1109/CVPR52729.2023.01808](https://doi.org/10.1109/CVPR52729.2023.01808) |
| `nets/point_row/point_rows.py` | LitePT | Yue et al. 2025, [arXiv 2512.13689](https://arxiv.org/abs/2512.13689) |
| `nets/point_row/curves.py` | Hilbert curve | Skilling 2004, [10.1063/1.1751381](https://doi.org/10.1063/1.1751381) |
| `nets/views/side_net.py` | ConvNeXt; ConvNeXt-Tiny weights of DINOv3; views joined as in MVCNN | Liu et al. 2022, [arXiv 2201.03545](https://arxiv.org/abs/2201.03545); Simeoni et al. 2025, [arXiv 2508.10104](https://arxiv.org/abs/2508.10104); Su et al. 2015, [arXiv 1505.00880](https://arxiv.org/abs/1505.00880) |
| `learn/grid/loop.py` | sharpness-aware steps; precise statistics of batch norms | Foret et al. 2021, [arXiv 2010.01412](https://arxiv.org/abs/2010.01412); Wu and Johnson 2021, [arXiv 2105.07576](https://arxiv.org/abs/2105.07576) |
| `learn/grid/schedule_free.py` | AdamW without a schedule | Defazio et al. 2024, [arXiv 2405.15682](https://arxiv.org/abs/2405.15682) |
| `learn/grid/rhythm_loss.py` | semi-Markov loss with learnt durations | Yoshinaga et al. 2025, [10.1109/LSP.2024.3509336](https://doi.org/10.1109/LSP.2024.3509336) |
| `learn/grid/radius_targets.py` | likelihood whose scale the network gives | Kendall and Gal 2017, [arXiv 1703.04977](https://arxiv.org/abs/1703.04977) |
| `whorls/unblur.py` | Richardson-Lucy method | Richardson 1972, [10.1364/JOSA.62.000055](https://doi.org/10.1364/JOSA.62.000055); Lucy 1974, [10.1086/111605](https://doi.org/10.1086/111605) |
| `whorls/one_step.py` | cross-entropy method | Rubinstein 1999, [10.1023/A:1010091220143](https://doi.org/10.1023/A:1010091220143) |
| `targets/pairs.py` | labels mixed with the opinion of a teacher | Li et al. 2017, [arXiv 1703.02391](https://arxiv.org/abs/1703.02391) |

## Pretrained weights

| file | origin | licence |
|---|---|---|
| `fsct-model/model.pth` | FSCT repository, `model/model.pth` | GPL-3.0 |
| `dinov3-weights/convnext_tiny.dinov3_lvd1689m.safetensors` | [timm copy](https://huggingface.co/timm/convnext_tiny.dinov3_lvd1689m) of DINOv3 (Simeoni et al. 2025, arXiv 2508.10104) | DINOv3 License, shipped beside the file |
| `convnext-weights/convnext_tiny.fb_in22k.safetensors` | [timm copy](https://huggingface.co/timm/convnext_tiny.fb_in22k) of ConvNeXt-Tiny trained on ImageNet-22k (Liu et al. 2022, arXiv 2201.03545) | Apache-2.0 |

The user downloads these files separately. The DINOv3 weights have their own licence and are not covered by the GPL.

## Data

| data | origin and licence | used for |
|---|---|---|
| FOR-wood v2 | [Zenodo 24083541](https://doi.org/10.5281/zenodo.24083541), CC BY-SA 4.0 | labels, training and test clouds |
| SYSSIFOSS single trees | [PANGAEA 942856](https://doi.org/10.1594/PANGAEA.942856), CC BY-SA 4.0 | clouds without labels |
| FOR-species20K | [Zenodo 13255198](https://zenodo.org/records/13255198), GPL-3.0-or-later by its record, CC BY-NC by its paper | clouds without labels; 275 of them originally come from FOR-instance |

All SYSSIFOSS and FOR-species20K clouds that show a tree of FOR-wood were removed (`src/extdata/external.py`).
