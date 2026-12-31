# QuorumStem

QuorumStem finds the whorl heights and stem diameters of conifers in terrestrial and airborne laser scans. It was built for the FOR-wood challenge ([CodaBench 18295](https://www.codabench.org/competitions/18295/)). Each tree is unrolled around its stem, and 25 networks of six kinds vote on where the whorls are. The stem diameters are the mean of two independent measurements.

Nam Hai Tran, Hanoi University of Science and Technology (HUST), hai.tn2400103@sis.hust.edu.vn

## Layout

```
quorumstem/
├── LICENSE                        GPL-3.0
├── THIRD_PARTY.md                 origin and licence of code, weights and data from other projects
├── licenses/                      licence texts of the third-party code
│
├── requirements.txt               exact package versions; every step checks them
├── checksums.txt                  SHA-256 checksums of the input files
├── reproduce.sh                   runs all steps from the raw clouds to submission.zip
├── server.sh                      runs a single step
│
└── src/
    ├── main.py                    entry point of every step
    ├── base/                      constants, list of networks, table of a run
    │   ├── common.py              log, sources of the trees, folder of the clouds
    │   ├── config.py              constants shared by table, networks and vote
    │   ├── members.py             definition of the 30 networks
    │   ├── run_table.py           loads and checks the table; assigns the folds
    │   └── scores.py              statistics of network outputs
    │    
    ├── tables/                    StemFrame and StemTable
    │   ├── cloud.py               reading of a cloud, coarse axis, cells and points around the stem
    │   ├── frame.py               StemFrame: axis and bark radius on slabs of 5 cm
    │   ├── data.py                StemTable of the 253 trees, with targets
    │   └── table_report.py        what the log says of a new table
    │
    ├── extdata/                   additional training clouds from other datasets
    │   ├── outside_clouds.py      which clouds are used, and their download
    │   ├── remote_zip.py          downloads single files out of a remote zip
    │   └── external.py            builds their table; removes trees that are also in FOR-wood
    │
    ├── axis/                      finds the right trunk and corrects its axis
    │   ├── class_axis.py          ClassAxis
    │   ├── pines.py               corrects the axis of the additional pine clouds
    │   ├── ring_line.py           RingLine
    │   ├── merge.py               a table with some trees replaced
    │   ├── window/                clouds that contain several trees
    │   │   ├── centre.py          CentreTrunk
    │   │   └── own.py             SoloTree
    │   └── crown_path/            axis inside the crown
    │       ├── realign.py         CrownPath: rebuilds the tables on the corrected axis
    │       ├── ring.py            ring score of a slab
    │       ├── path.py            best path through score maps
    │       └── slabs.py           point grids of the slabs around an axis
    │
    ├── nets/                      what the networks see, and the networks
    │   ├── grid/                  networks on crops of the unrolled stem
    │   │   ├── table.py           StemTable on the GPU
    │   │   ├── augment.py         random crops, thinning, hidden spans
    │   │   ├── cells.py           inputs from the cells around the stem
    │   │   ├── channels.py        images of ring, bark and shell
    │   │   ├── points.py          inputs from single points
    │   │   ├── encoders.py        encoders of the grid networks
    │   │   ├── trunk.py           1D U-Net along the height
    │   │   └── grid_net.py        NearNet, MetreNet, both teachers, RadiusNet
    │   ├── point_row/             network on single points
    │   │   ├── point_rows.py      PointRow
    │   │   ├── curves.py          space-filling curves
    │   │   ├── sparse_levels.py   sparse grids at five widths
    │   │   └── sparse_sums.py     deterministic sums on sparse grids
    │   └── views/                 networks on whole trees
    │       ├── side_views.py      what SideNet sees
    │       ├── side_net.py        SideNet, SideNet-Mask
    │       ├── plane_clouds.py    what PlaneNet sees
    │       └── plane_net.py       PlaneNet
    │
    ├── targets/                   training targets from the teachers
    │   ├── outside.py             LabelTeacher's targets for the additional clouds
    │   ├── pairs.py               PairTeacher's second opinion
    │   ├── align.py               HeightAlign
    │   └── store.py               reads the stored targets
    │
    ├── learn/                     training and reading
    │   ├── job.py                 runs one job in its own process
    │   ├── case.py                which trees a job may train on
    │   ├── runfiles.py            output files of a network
    │   ├── grid/                  grid networks and PointRow
    │   │   ├── grid_job.py        job definitions
    │   │   ├── grid_train.py      training loop
    │   │   ├── grid_read.py       prediction on whole trees
    │   │   ├── loop.py            optimiser steps
    │   │   ├── loss.py            batches and losses
    │   │   ├── rhythm_loss.py     branch sector and order of the whorls
    │   │   ├── radius_targets.py  targets and loss of RadiusNet
    │   │   ├── steps.py           evaluation, early stopping, choice of the best step
    │   │   ├── resume.py          saves and resumes a training
    │   │   └── schedule_free.py   AdamW without a schedule
    │   └── views/                 SideNet and PlaneNet
    │       ├── view_job.py        job definitions
    │       ├── side_train.py      training of SideNet
    │       └── plane_train.py     training of PlaneNet
    │
    ├── whorls/                    from the networks to a list of whorls
    │   ├── net_rows.py            loads the predictions of the networks
    │   ├── log_vote.py            LogVote
    │   ├── height_trust.py        HeightTrust
    │   ├── unblur.py              Unblur
    │   ├── window_pick.py         WindowPick
    │   ├── one_step.py            OneStep
    │   ├── plot_level.py          PlotLevel
    │   └── whorl_config.py        constants of vote and reading
    │
    ├── stems/                     stem diameters
    │   ├── fsct_net.py            FSCT, finds the wood points
    │   ├── neighbour_pull.py      NeighbourPull, StemCurve
    │   ├── stem_metric.py         heights and errors of the metric
    │   ├── stem_config.py         constants of axis and stem
    │   ├── measures/              what is measured on a tree
    │   │   ├── slices.py          circle fit in each slice
    │   │   ├── vertical.py        upright points of a crown slice
    │   │   ├── ring_path.py       best radius path along the stem
    │   │   ├── scans.py           the scans of a Finnish tree
    │   │   ├── joint.py           one stem radius from several displaced scans
    │   │   ├── crown.py           crown features for the stem regression
    │   │   └── no_size.py         size of a Norwegian tree
    │   └── taper/                 TaperStem
    │       ├── taper_stem.py      TaperStem
    │       ├── taper_parts.py     taper curve, calibration, regressions
    │       └── taper_features.py  features of the boosted regressions
    │
    ├── pathstem/                  PathStem, the second measurement of the stem
    │   ├── path_stem.py           PathStem from measurements to profiles, WidthAnchor
    │   ├── tree_paths.py          all measurements of one tree
    │   ├── axes/                  axis and radius of a tree
    │   │   ├── axis_forms.py      the eight sets of constants for the axis
    │   │   ├── slab_rings.py      ring search in the slabs of a terrestrial scan
    │   │   ├── ground_axis.py     axis and radius of a terrestrial scan
    │   │   ├── airborne_axis.py   axis and radius of an airborne scan
    │   │   └── scan_sway.py       sway of the stem between scans
    │   ├── circles/               circle fits and diameters
    │   │   ├── circle_search.py   many circle fits in each slice
    │   │   ├── circle_path.py     the best sequence of circles
    │   │   └── bark_measures.py   diameters and their reliability at each height
    │   └── models/                from measurements to profiles
    │       ├── ground_model.py    regressions for Finland and Sweden
    │       └── airborne_model.py  size and shape for Norway
    │
    └── roles/                     one file per step
        ├── table_role.py          table
        ├── wood_role.py           wood
        ├── train_role.py          train
        ├── predict_role.py        predict
        ├── teach_role.py          teach
        ├── stem_role.py           stem
        ├── submit_role.py         submit
        └── run/                   code shared by the steps
            ├── env.py             input paths, package check, log
            ├── handoff.py         output folders passed on to later steps
            └── job_queue.py       distributes jobs over the GPUs
```

Not in this repository:

| what | where |
|---|---|
| trained weights and predictions (~8 GB) | Hugging Face, [CryAndrich/QuorumStem](https://huggingface.co/datasets/CryAndrich/QuorumStem) |
| FOR-wood v2 (253 laz files and 2 csv files) | [Zenodo 24083541](https://doi.org/10.5281/zenodo.24083541) |
| pretrained weights of FSCT, DINOv3 and ConvNeXt | downloaded by the commands below |
| additional training clouds | downloaded during training |

## Setup and run

The code needs Python 3.13 and at least one NVIDIA GPU. It was developed and tested on Ubuntu 24.04 with NVIDIA H100 cards (80 GB). It does not run directly on Windows, because it starts its parallel processes with `fork`, which Windows does not have. WSL2 should work, but this has not been tested. Run all commands from the root of this repository.

Choose a folder for the data and set `FORWOOD_ROOT` to it. Its subfolder `input/` must contain four folders before you start:

| folder in `input/` | content |
|---|---|
| `forwood-data/` | the 253 laz files and 2 csv files of FOR-wood v2, without subfolders; download them from Zenodo |
| `fsct-model/` | pretrained weights of FSCT; the commands below download them |
| `dinov3-weights/` | pretrained weights of DINOv3; the commands below download them |
| `convnext-weights/` | pretrained weights of ConvNeXt; the commands below download them |

`checksums.txt` lists every file in these folders, and `reproduce.sh` checks them before it starts. The tables built from the clouds take 17 GB of disk space, or 28 GB if you also train the networks.

There are two ways to run the method. `reproduce.sh predict` uses the published weights and does not train anything. `reproduce.sh` without an argument trains all networks from the beginning; it downloads the additional training clouds by itself.

```bash
python3.13 -m venv env                                       # create the environment
env/bin/pip install -r requirements.txt                      # install the exact package versions
export FORWOOD_ROOT=/data/forwood                            # the data folder that contains input/
export FORWOOD_PY=$PWD/env/bin/python                        # the python that runs every step
export FORWOOD_GPUS=0:70,1:70                                # GPUs to use and the GB allowed on each
fsct=https://github.com/SKrisanski/FSCT/raw/68e2f1e/model/model.pth
dino=https://huggingface.co/timm/convnext_tiny.dinov3_lvd1689m/resolve/main
convnext=https://huggingface.co/timm/convnext_tiny.fb_in22k/resolve/main
curl -L --create-dirs -o $FORWOOD_ROOT/input/fsct-model/model.pth $fsct
curl -L --create-dirs -o $FORWOOD_ROOT/input/dinov3-weights/convnext_tiny.dinov3_lvd1689m.safetensors $dino/model.safetensors
curl -L -o $FORWOOD_ROOT/input/dinov3-weights/LICENSE.md $dino/LICENSE.md
curl -L --create-dirs -o $FORWOOD_ROOT/input/convnext-weights/convnext_tiny.fb_in22k.safetensors $convnext/model.safetensors

# option 1: use the published weights
env/bin/hf download CryAndrich/QuorumStem --repo-type dataset --local-dir $FORWOOD_ROOT/input  # download the weights
bash reproduce.sh predict                                    # write submission.zip without training

# option 2: train everything
bash reproduce.sh                                            # train all networks, then write submission.zip

# optional test before a full training
FORWOOD_TOY=1 bash server.sh train teachers                  # train each teacher twice for a few steps and compare
```

The result is `$FORWOOD_ROOT/out/quorumstem/submit/submission.zip`. Each step writes its log to `$FORWOOD_ROOT/out/quorumstem/<step>/console.log`. If a run is interrupted, start the same command again and it continues where it stopped.

`reproduce.sh` runs the steps below. To run a single step, copy its arguments from `reproduce.sh`, for example `bash server.sh table plain`.

| step | what it does | output | runs on |
|---|---|---|---|
| `table plain`, `centre`, `crown`, `class`, `solo` | builds the tables of the FOR-wood trees | `input/forwood-table*` | CPU |
| `table outside`, `pines` | downloads the additional training clouds and builds their tables; training only | `input/forwood-ext*` | CPU |
| `wood` | finds the stem points with FSCT | `input/forwood-wood-*` | GPU |
| `train teachers` | trains the four teacher networks | `input/forwood-quorumstem-label_*`, `-pair_*` | GPU |
| `teach` | computes the training targets from the teachers | `input/forwood-quorumstem-targets` | GPU |
| `train voters,radius` | trains the 25 voting networks and RadiusNet | `input/forwood-quorumstem-<network>` | GPU |
| `predict voters,radius` | replaces the three training steps: reads all trees with the published weights | the same folders | GPU |
| `stem` | computes the stem diameters | `out/quorumstem/stem/stem_references.csv` | CPU |
| `submit` | combines the votes into whorl heights and writes the submission | `out/quorumstem/submit/submission.zip` | CPU |

## Method

**1. Unrolling the tree**

| part | what it does |
|---|---|
| **StemFrame** | Fits circles in slabs of 5 cm along the stem. They give the stem axis and the bark radius at every height. |
| *CentreTrunk* | Some Finnish clouds are square cut-outs with several trees. This step makes sure that the trunk in the middle is used. |
| *CrownPath* | Corrects the axis inside the crown for the Finnish trees and for the additional pine clouds. |
| *RingLine* | Gives a Swedish tree a new axis from the rings of bark points, but only where the axis of StemFrame has clearly left the stem. |
| *ClassAxis* | Gives the Norwegian trees a second axis, computed from the points that the data provider labelled as stem. |
| *SoloTree* | Removes the points of neighbouring trees. Only the stem measurements use this version. |
| **StemTable** | Stores each tree as a grid around its stem: rows of 1 cm in height, 32 sectors and 15 distance bands around the bark, together with the single points within 2.8 m of the axis. |

**2. Training targets**

| part | what it does |
|---|---|
| **LabelTeacher** (2 networks) | Learns from the labelled trees and predicts whorls in 1,088 additional clouds that have no labels. NearNet and MetreNet also learn from these predictions. |
| **PairTeacher** (2 networks) | Gives a second opinion on the Norwegian labels. It only predicts trees that it did not see in training. |
| **HeightAlign** | In Norway, the whorl heights measured in the field are a few centimetres off the point clouds. This step shifts all labels of a tree together to where PairTeacher sees the whorls. |

**3. Whorl heights**

| part | what it does |
|---|---|
| **NearNet** (6 networks) | Looks at the bark and the first metre of the branches. The six networks use different inputs: ring, bark, shell, rhythm, bark points and shell points. |
| **MetreNet** (3) | The shell version of NearNet with a different sampling of the training crops: each country is drawn in proportion to the total length of its labelled stems instead of equally often. |
| **PointRow** (2) | Reads single points in cells of 2 cm, with convolutions and attention. |
| **SideNet** (4) | Looks at images of the whole tree from the side. Its first layers were pretrained on photographs. |
| **SideNet-Mask** (6) | A SideNet that is also shown some of the whorls and has to find the others. During training, patches of the bark are hidden. Four of the six networks start from DINOv3 weights and two from ConvNeXt weights trained on ImageNet-22k. |
| **PlaneNet** (4) | Follows the branches back to the stem on 16 vertical half planes around it. Two of the four networks use the second axis for the Norwegian trees. |
| **LogVote** | Combines the six kinds of networks. Each kind has one weight per country, fitted by log loss on trees that the networks did not see in training. |
| **HeightTrust** | Finland only: lets the weight of each kind change from the foot of a tree to its top. It is also fitted by log loss. |
| **Unblur** | The networks learn whorls that were widened to bell curves, so their predictions are blurred. This step removes the blur with the Richardson-Lucy method. |
| **WindowPick** | Turns the combined vote into a list of whorls by choosing the best set of non-overlapping windows of 11 cm. Its threshold is tuned on F1, separately for each country and always on other folds. For Norway, the threshold is lower in the lower half of a tree. |
| **OneStep** | Finland only: fits the weights of the kinds and the rule that picks the whorls together, directly on F1. It starts from the results of the steps above. Norway and Sweden have too few labelled trees for this step. |
| **PlotLevel** | Norway only: shifts the whorls of a test tree by the height offset that the labelled trees of the same plot share. |

**4. Stem diameters**

| part | what it does |
|---|---|
| **TaperStem** | Fits circles in slices of 10 cm and a taper curve through the reliable ones. Boosted regression trees then correct the curve, using features of the crown, the whorls and the predictions of **RadiusNet**, a network that estimates the stem radius. |
| **PathStem** | Fits many circles at each height and follows the best path through them. This is done eight times with different random circles and a different set of constants for the stem axis, and the eight results are averaged. For Norwegian trees, *WidthAnchor* tests how reliable the measured stem width is. The less reliable it is, the more the result relies on tree height, crown width and number of points. |
| **TwinMean** | Averages the two measurements. |
| **NeighbourPull** | Moves each diameter towards the straight line between its neighbours 1 m above and below. How far it moves is learnt for each country. |
| **StemCurve** | Norway only, in place of NeighbourPull: moves each diameter towards one smooth curve through the whole stem. |

All 30 networks start from random weights, except for the first layers of SideNet. Five-fold cross-validation is used throughout: no network predicts a tree, or writes a training target for it, if that tree was in its training data.

## Results

The held-out F1 comes from five-fold cross-validation on the labelled trees. The test Skill comes from the leaderboard entry 1214558.

| source | F1, held out | Skill, test |
|---|---|---|
| Finland | 0.864 | 0.762 |
| Norway | 0.477 | 0.192 |
| Sweden | 0.846 | 0.659 |
| mean Skill | | **0.538** |

On the test trees, precision is 0.785, recall is 0.863, the mean height error is 1.6 cm and the stem RMSE is 0.99 cm. In cross-validation, the stem RMSE is 0.81 cm: 0.81 cm for Finland, 0.99 cm for Norway and 0.43 cm for Sweden.

## Reproducibility

`reproduce.sh predict` reproduces the whorl file of the submission exactly from the published weights. The stem file agrees within 0.15 cm at every height, with a root mean square difference of 0.017 cm. The submission used predictions of RadiusNet that were made before RingLine moved the axes of four Swedish trees, and `predict` makes them again on the new axes. The roles `stem` and `submit`, run on the published predictions without `predict`, reproduce both files exactly.

The published networks were trained before RingLine was added, so they saw three labelled Swedish trees on their old axes. A new training uses the new axes of these trees and will therefore give slightly different networks.

All random seeds are fixed, and the networks use deterministic operations only. Results can differ in the last digits on another GPU type, processor or library version.

## Data use and limitations

- No test labels were used. The test clouds were used without labels for three things: to compute their own stem frames, to weight the training trees by the tree heights of the test set, and to scale the network inputs.
- The Norwegian files contain a class for each point. The points of the stem class are used for the second axis and to estimate the size of the tree.
- The Norwegian test trees have fewer points than the labelled ones. The labelled Norwegian trees are therefore thinned to the same density before they are used for evaluation.
- The additional training clouds come from SYSSIFOSS and FOR-species20K. They are used without labels. FOR-species20K includes clouds from FOR-instance.
- Three sets of pretrained weights are used: FSCT to find the stem points, DINOv3 as the starting point of SideNet and of four SideNet-Mask networks, and ConvNeXt trained on ImageNet-22k as the starting point of the other two SideNet-Mask networks.

[THIRD_PARTY.md](THIRD_PARTY.md) lists the origin and licence of all code, weights and data from other projects.

## License

GPL-3.0, see `LICENSE`. The data and the pretrained weights have their own licences, see `THIRD_PARTY.md`.
