# DLC Assignment 1: Intrusion Detection on CIC-IDS2017
Author: Nazarkhan Amir, group CS-2408
Git repository: [add link]
Notebook: DLC_A1_full.ipynb (executed, with outputs)

## Run (Google Colab, Python 3.10+)
1. Zip the `src` folder as `src.zip` and upload it to `/content`.
2. Open `DLC_A1_full.ipynb` and choose Runtime > Run all.

## Data
CIC-IDS2017 GeneratedLabelledFlows, Parquet mirror `bvsam/cic-ids-2017` (Hugging Face), originally from the Canadian Institute for Cybersecurity. Downloaded by the notebook.

## Reproducibility
- Subset: up to 60,000 BENIGN rows per capture and 40,000 rows per attack class (seed 2026).
- Split seed 42; training seeds 42, 1024, 2026.
- Shift slice: Friday afternoon PortScan capture.

## Outputs
results.csv, results_mean_std.csv, split_distribution.csv, curves.png, confusion.png

## AI use and reused code
AI assistant (Claude): adapted the `src` code to the dataset, built the notebook, drafted this README and the report.
Verified by me: [describe what you checked]
Other reused code: [cite it or write "none"]
