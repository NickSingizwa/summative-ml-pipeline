# Test data

The held-out test split is 631 clips (563 normal, 68 abnormal, about 195 MB). It is never used for training. Every
model, including each retrained version, is evaluated on it. The spectrograms of all 631 clips are in
`data/processed/test_features.npz`, which is what the app uses to evaluate models in production.

8 examples are committed here (one normal and one abnormal clip per pump), and 8 more are in `data/samples/` for the
demo. Any of them can be uploaded in the app's Predict tab. Run `python scripts/download_data.py` to get the full split.
