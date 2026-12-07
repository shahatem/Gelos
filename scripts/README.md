# Scripts

Run these scripts from the repository root. Paths default to `data/` and `outputs/`.

```
scripts/
├── dataset/
│   ├── ingest_meta.py          # Scan WAV corpus → data/interim/files.csv
│   └── curate_sets.py          # Quality-filter + split into 4 balanced sets
├── ground_truth/
│   └── bayesian_labels.py      # Bayesian A/B labels from crowd annotations
├── classification/
│   └── classify_laughter.py    # Send audio to OpenAI / Gemini, save predictions
├── analysis/
│   ├── acoustic_error_analysis.py         # Acoustic features, baseline and error correlates
│   └── rerun_reproducibility_analysis.py  # Compare five runs for each of two models
└── README.md
```

## Quick reference

| Step | Command |
|------|---------|
| Ingest metadata | `python scripts/dataset/ingest_meta.py --input-dir data/raw/laughter_only --meta data/raw/meta/all_meta.csv --out data/interim/files.csv` |
| Curate sets     | `python scripts/dataset/curate_sets.py` |
| Ground truth    | `python scripts/ground_truth/bayesian_labels.py` |
| Classify (one)  | `python scripts/classification/classify_laughter.py --provider openai --model gpt-4o-audio-preview` |
| Main results and Table 6 | `make analysis` |
| Acoustic analyses from cached features | `python scripts/analysis/acoustic_error_analysis.py` |
| Five-run stability | `python scripts/analysis/rerun_reproducibility_analysis.py` |

Or use the **Makefile** at the repo root: `make dataset`, `make ground-truth`, `make classify-all`, `make all`.

The dataset, reference-label, classification, and acoustic analysis scripts accept `--help`.
