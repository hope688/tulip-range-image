# Reproducing the experiments

Run all commands from the repository root. Use the same frame IDs, beam angles, masks and reference projection as the study. The archived notes under [v1](v1.md) describe the earlier study only.

## From summary files

`python experiments/tables.py` reads [the CSV summaries](../results/e21-e30/) and writes six LaTeX table bodies. To check an existing local manuscript instead, run `python experiments/tables.py --check /path/to/manuscript`. A mismatch exits with a nonzero status. This check tests the numerical reporting layer, not the underlying model inference.

| Table | Output | Input and interpretation |
|---|---|---|
| I | registration.tex | E24 and E25 in audit.csv, sequence 08, common 58 rows |
| II | blocks.tex | Matched minus unshifted IoU from audit.csv and temporal extrema from sequence.csv |
| III | newrows.tex | E27 sequence 00 in sequence.csv. This is a TULIP training sequence |
| IV | placement.tex | E22 and E26 full image in audit.csv. E21 and E23 are auxiliary controls |
| V | realrows.tex | E29 in summary29.csv, one measured ring withheld at a time |
| VI | rows30.tex | E30 in means.csv, average over scan–ring pairs |

`python experiments/plots.py` writes the graphical abstract and figures 2, 4 and 5 to output/. The shift sweep uses audit.csv. Distance reductions use bands.csv. Ten successive 20-scan blocks use blocks.csv. Fonts fall back to DejaVu if necessary. Figure 1 is a manually assembled protocol diagram.

## From frozen outputs

Provide two 64 x 1024 NumPy arrays in meters. The prediction for Fig. 3 uses phase 2 on KITTI sequence 08 frame 000005. The prediction and reference must share the column order. Prediction values outside 2–80 m are reset to zero.

~~~sh
python experiments/score.py prediction.npy reference.npy
python experiments/side_view.py prediction.npy reference.npy
~~~

The first command reports IoU at 5, 10 and 20 cm, range MAE and the sum of the two directed mean distances. Target row r takes prediction row r minus s, with no wraparound. The default region is 3–60 inclusive. Use --margin 6 for 6–57. The second command recreates the phase-2 side views. The frame's 10 cm IoUs round to 0.0446 and 0.2189 before and after registration.

[geometry.py](../experiments/geometry.py) implements the nine-beam input variants. Its place function uses nine 1024-column range rows ordered by increasing elevation from -15 to +1 degrees in steps of 2 degrees. The interpolation variants of Table IV operate on model inputs. The direct predictors of Table VI operate on physical neighbors.

## From external measurements

See the [E30 evaluator](../e30/README.md). The NSH recording must be the uncompressed single-topic input with 869 scans to reproduce the reference values. The first 200 scans and final 200 scans are evaluated independently. For KITTI use E21_inputs.npz with the prepared nine-bin range arrays. No withheld measurements enter the predictor. Each scan–ring pair contributes one rate regardless of the number of valid reference bins. E30's edge key corresponds to Gated.

Data access and redistribution permissions must be obtained from the respective providers. Inference logs, server details, personal files, publisher artwork and the submission bundle are excluded.
