# DLC Assignment 2: Operation Night Shift

Team Armani, group CS-2408: Alisher Yerkenov, Amir Nazarkhan

Run order: 01_urls_baseline, 02_char_cnn, 03_redteam, 04_hdfs_rnn, 05_handover.

## Datasets (not included)
Put these files in `data/` next to the notebooks. Notebooks 01 and 04 download them if they are missing.
- `PhiUSIIL_Phishing_URL_Dataset.csv` (UCI, id 967)
- `Event_traces.csv`, `anomaly_label.csv`, `HDFS.log_templates.csv` (from `HDFS_v1.zip`, folder `preprocessed`, Zenodo record 8196385)

## Setup
`pip install -r requirements.txt` (versions used for the saved outputs; they need Python 3.12 or newer).
Run on CPU with seed 42. In Google Colab keep all files in `MyDrive/DLC_A2/`.

## Scoring new data
`python predict.py input.csv output.csv`

The input needs a column `url` or a column `events` (for example `E5 E22 E5 E11 E9`). The output adds `score` (0 to 1) and `alert` (0 or 1). Run it from this folder, because it loads `models/cnn.pt` or `models/rnn.pt`.

## Content
- `models/`: CNN, GRU and both baselines, with vocabularies and validation thresholds
- `redteam_urls.csv`, `outputs/redteam_scored.csv`: red team list and its scores
- `outputs/`: figures, results.json and predict.py outputs
