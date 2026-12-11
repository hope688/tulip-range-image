# Separating Sparsity from Angular Misalignment in LiDAR Range-Image Upsampling

Code and derived data for the manuscript of the same title.
Every number in the paper is traceable to `results/summary.csv` and to the
experiment records it names.

## What is here

```
scripts/
  evaluation_metrics.py    IoU (0.1 m voxel), Chamfer distance, MAE; the implementation used for every table
  range_projection.py      point cloud <-> range image, the grid definition (64x1024, -24.8..+2 deg, 80 m)
  sample_frames.py         frame selection from KITTI odometry
  range2bin.py             range image -> .bin point cloud
  make_drop9.py            drop nine of sixteen rows on the re-projection pipeline
  make_drop9_gt.py         the same deletion on the GT-slice pipeline
  make_grid9.py            nine real beams snapped to their nearest grid slots
  make_warp.py             nine real beams moved to grid slots (the training-free correction)
  make_warp_eps.py         the same, with a systematic elevation error added (calibration sweep)
  e12_perframe.py          per-frame evaluation for the bootstrap
  e12_aggregate.py         bootstrap aggregation (95% CI, paired test)
  e14_selftest.py          self-test for the calibration sweep
  clip_cloud.py            ROI clipping used by the qualitative figures
results/
  summary.csv              every reported value, with its group name, source record and command
  validate_summary.py      checks the CSV against the records and the manuscript
  validate_summary_selftest.py   nine negative/positive cases for the validator
实验记录/                  the nine experiment records the CSV rows point to
```

## Requirements

Python 3.8 or newer, with `numpy` and `scipy`. No deep-learning framework is
needed to check the numbers in the tables: every construction is built from
KITTI range images, and the table values are read from the released CSV.

Reproducing the network outputs additionally requires the TULIP checkpoint and
a GPU; see the manuscript's Appendix B for the mapping between our script names
and the commands that produced each row.

## Checking the numbers

```bash
cd results
python validate_summary.py            # expects: PASS
python validate_summary_selftest.py   # expects: ALL CHECKS PASSED
```

The validator fails if a reported group is missing, if a row cites a record that
does not exist, or if a number in the manuscript cannot be traced to the CSV.

## What is not here

- **KITTI data.** Download from the official odometry benchmark; we use
  sequence 08 (evaluation) and sequence 00 (the in-distribution check).
- **Model weights.** TULIP's released KITTI checkpoint is used unmodified; the
  two conditioned checkpoints are described in the manuscript.
- **Prediction dumps.** Several GB; regenerate with the commands in Appendix B.

## Licence

MIT for the code (see `LICENSE`). The derived tables in `results/` are released
under CC BY 4.0.

## Citation

If you use this code, please cite the manuscript. The Zenodo DOI of the release
is given in the paper.

