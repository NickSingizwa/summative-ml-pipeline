# Training data

The full training split is 3,153 ten-second clips (2,810 normal, 343 abnormal, about 970 MB), which is too big for
GitHub. Only 8 examples are committed here: one normal and one abnormal clip from each of the four pumps.

To get the whole split:

    python scripts/download_data.py

This downloads the DCASE 2020 Task 2 pump data from Zenodo and rebuilds `train/`, `test/` and `new_batch/`.
`data/manifest.csv` lists every clip and the split it belongs to.
