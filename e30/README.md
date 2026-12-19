# E30 held-out beam evaluation

Run from the repository root with Python 3.10+ and NumPy. The two inputs are optional individually. For example, to check both against the published aggregates, run

    python e30/evaluate.py --bag /path/to/nsh_indoor_outdoor.bag --kitti /path/to/E21_inputs.npz --check

The evaluator prints the aggregate results to standard output. Omit --check to use other compatible inputs. The bag reader targets this uncompressed, single-topic ROS1 recording with 32-byte PointCloud2 records. The KITTI input must contain the prepared float32 array ranges with shape (200, 9, 1024), elevations from -15 to +1 degrees in two-degree steps and missing ranges set to zero. Raw recordings, prepared input arrays, model weights and private paths are excluded. Reviewer access to the inputs is separate.

The early and late conditions refer to the first and last 200 scans of one recording. For each of seven held-out rings, all predictors see the remaining eight rows. The edge method is Gated in the paper. See method.py and protocol.md. No GPU is required.

## Tables in results/e21-e30

- audit.csv contains the E21–E26 condition means. Blank fields indicate metrics not recorded for that condition.
- sequence.csv and bands.csv summarize E27–E28. ref denotes sequence 08 and seq00 denotes sequence 00.
- summary29.csv, rings29.csv and blocks29.csv cover the E29 model and interpolation tests. n_valid and hits columns in summaries are fractions. sum_abs_all is a mean absolute error in meters.
- means.csv, blocks.csv and rings.csv cover E30. Coverage and hit rates are fractions. Block gains are paired differences in fractions.
- The E30 evaluator reproduces means.csv. Other files are summaries of the archived runs and do not include GPU inference software or per-frame predictions.

