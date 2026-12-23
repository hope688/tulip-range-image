# Beam Placement and Output Registration in LiDAR Range-Image Upsampling

How much of a reconstruction error comes from assigning the wrong direction to a range? This repository separates the assignment of input beams, the registration of output rows and the recovery of missing physical returns.

**Reproduction scope.** The included summaries regenerate seven table bodies, the graphical abstract and three quantitative figures. With external inputs you can also score a frozen prediction, draw its side view and rerun the E30 interpolation experiment on CPU. Training and GPU inference are outside this package.

## Quick start

From the repository root with Python 3.10 or newer, run

~~~sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python experiments/tables.py
python experiments/joint.py
python experiments/plots.py
~~~

Generated files go to the ignored directory `output/`. These commands require no private data or GPU. See the [reproduction guide](docs/reproduction.md) for external inputs, individual tables, figures and checks.

## Placement and registration

On nine simulated beams, calibrating a row shift after elevation placement increased mean 10 cm voxel IoU by 32.3–47.4% relative to placement alone across TULIP and ILN on KITTI 08 and 00. [Frame scores](results/E31/) support paired comparisons and block intervals. [Threshold summaries](results/E32/) cover all 27 conditions.

## Missing beams

On the last 200 scans of the NSH recording, the fraction of withheld ranges recovered within 10 cm rose from 38.54% with linear interpolation to 47.80% with one-sided gating. Plane alone had lower mean absolute error on that segment. On the simulated KITTI beams, Plane also achieved a higher hit rate than Gated. The two NSH segments belong to the same recording.

| Component | Contents |
|---|---|
| [experiments](experiments/) | Placement, registration, per-frame scoring, tables and plots |
| [e30](e30/) | Held-out physical beam evaluation and fixed decision rules |
| [Results](results/e21-e30/) | Aggregate numeric tables, including the two sequence checks |
| [Tests](tests/) | Common support, masks, planar geometry and reporting checks |
| [Earlier study](docs/v1.md) | Original v1 documentation. Legacy files are available in the repository history |

## Citation and licensing

Author metadata is in [CITATION.cff](CITATION.cff). The code uses the [MIT license](LICENSE). See the archived v1 documentation for the terms of the earlier tables. External datasets, model software and checkpoints remain subject to their respective terms. No raw scans or weights are bundled.
