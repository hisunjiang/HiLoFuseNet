# Revision contents

- Removed the old manuscript PDF and summarized changes since the TechRxiv version in the README. The revised manuscript and supplement are not distributed here. Replaced the architecture figure.
- Added the revised gated-concatenation model and human feature/fusion comparison runners.
- Added macaque preprocessing, within-session evaluation, and leave-one-session-out evaluation.
- Added six revised analysis notebooks and 1,110 saved correlation arrays under `results/source_data`.
- Replaced the old avatar demo with subject-1 ground truth, HiLoFuseNet prediction, and LSTM prediction clips. The LSTM clip was encoded from the provided 1,500 frames at 25 fps; MP4 metadata is stripped.
- Retained original result files and archived the original model, preprocessing, training, and loss implementations under `finger_regression/models/legacy`. Historical entry points import those archived modules.
- Removed personal machine paths, email notification addresses, and site-specific Slurm account, partition, cluster, and working-directory directives. Notebook execution outputs and cell metadata were cleared.
- Removed tracked Python bytecode caches, which can retain local build paths.
- Corrected the feature-control test's obsolete 100 Hz baseline expectation to the revised 70 Hz cutoff, and replaced the cluster-partition assertion with portable-launcher checks.

The existing human test suite (28 tests) and macaque test suite (3 tests) passed on synthetic inputs. Full scientific experiments and MATLAB preprocessing were not rerun. Revised trajectory archives, trained checkpoints, and raw participant recordings are not added by this update. Existing published history is unchanged.
