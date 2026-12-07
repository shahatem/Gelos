# Gelos

*[Gelos](https://www.theoi.com/Daimon/Gelos.html) (Ancient Greek Γέλως, “laughter”) is the divine personification of laughter in Greek mythology.*

Gelos is the companion repository for *Reading Between the Laughs: A Human-Referenced Audio Evaluation of MLLMs for Social Robotics* by **Sahan Hatemo, Dr. Katharina Kühne, and Prof. Dr. Oliver Bendel** (ICSR + Art 2026).

How closely do six multimodal large language models agree with listeners about whether laughter sounds authentic? Listeners rated 200 clips, and 131 met the study’s agreement threshold. This repository contains the [131 evaluation clips and their reference labels](outputs/classify_input/), [model predictions](outputs/classification/), and [analysis code](outputs/analysis/analysis_pipeline.ipynb).

[Chapter DOI](https://doi.org/10.1007/978-981-92-6788-0_36) · [Cite the paper](#citation)

## Quick start

To reproduce the main model comparison, run these commands from the repository root. The notebook uses the saved predictions and listener labels, so the analysis runs offline after setup.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas matplotlib seaborn ipykernel nbconvert
make analysis
```

Five models produced valid predictions for all 131 clips and `gpt-audio-mini` produced 28. The Holm-adjusted *p*-value for `gpt-4o-audio-preview` rounds to **0.043**. The notebook also reproduces Table 6 by applying the Holm correction to all 60 saved acoustic tests before selecting the pitch results.

| In the paper | Where to find the results |
|---|---|
| Table 1 | [Listener votes and posterior summaries by clip](outputs/analysis/file_classification_bayes.csv) |
| Table 2 and Figure 1 | [Model performance](outputs/analysis/model_level_metrics.csv) and [confusion matrices](outputs/analysis/confusion_matrices_grid_rowpct.svg) |
| Table 3 | [Five-fold acoustic baseline](outputs/analysis/acoustic_baseline_logreg_summary.csv) |
| Table 4 | [Permutation tests for balanced accuracy](outputs/analysis/balanced_accuracy_permutation_test.csv) |
| Table 5 | [Performance across five runs](outputs/reruns/analysis/rerun_metrics_summary.csv) and [clips whose predictions changed](outputs/reruns/analysis/rerun_instability_appendix.csv) |
| Table 6 | [Pitch-related errors, raw and Holm-adjusted p-values, and Cohen’s d](outputs/analysis/table6_pitch_error_correlates.csv) |
| Figures 2 and 3 | [Acoustic correlates of errors](outputs/analysis/acoustic_error_heatmap.svg) and [pitch by speaker sex](outputs/analysis/acoustic_f0_by_sex.svg) |

---

## Overview

This repository contains the code, data artifacts, and analysis needed to reproduce the results reported in the paper. The work consists of three stages:

1. **Dataset curation** -- A reproducible pipeline that selects 200 quality-filtered laughter audio clips from a large corpus and organises them into four balanced sets (50 files each, 25 male + 25 female speakers).

2. **Listener reference labels.** A clip receives a label when the posterior probability of a listener majority for either response reaches 95% under a Jeffreys prior. Of the 200 clips, 57 were labelled authentic, 74 non-authentic, and 69 unclear.

3. **Model evaluation.** Six multimodal models from OpenAI and Google classify the 131 clear clips. Balanced accuracy measures agreement with the listener reference labels. The analysis also reports class-specific metrics, confusion matrices, and permutation tests with Holm correction.

---

## Repository Structure

```
gelos/
├── scripts/
│   ├── dataset/
│   │   ├── ingest_meta.py              # Scan WAV corpus → files.csv
│   │   └── curate_sets.py              # Quality-filter + balanced sets
│   ├── ground_truth/
│   │   └── bayesian_labels.py          # Bayesian A/B labels from annotations
│   ├── classification/
│   │   └── classify_laughter.py        # Paper classifier (OpenAI / Gemini)
│   └── analysis/                       # Acoustic baseline, error analysis, reruns
│
├── data/
│   ├── raw/meta/all_meta.csv           # Speaker metadata
│   └── interim/
│       ├── subsample.csv               # 200-file subsample with audio features
│       └── sets.csv                    # Final set assignments (4 × 50 files)
│
├── outputs/
│   ├── classify_input/                 # 131 MP3s sorted into A/ and B/
│   ├── classification/                 # Raw LLM predictions (one CSV per model)
│   ├── reruns/                         # Five runs for one model per provider
│   └── analysis/
│       ├── analysis_pipeline.ipynb     # Main analysis (paper figures & tables)
│       ├── file_classification_bayes.csv
│       ├── llm_vs_groundtruth_wide.csv
│       ├── accuracy_permutation_test.csv
│       ├── balanced_accuracy_permutation_test.csv
│       ├── table6_pitch_error_correlates.csv
│       └── confusion_matrices_grid_rowpct.svg
│
├── Makefile
├── requirements.txt
└── .gitignore
```

---

## Reproducing Results

### Prerequisites

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# ffmpeg is needed for MP3 conversion
brew install ffmpeg          # macOS
# apt-get install ffmpeg     # Linux
```

Convenience commands via Makefile:

```bash
make dataset          # ingest + curate sets
make ground-truth     # Bayesian labels
make classify-all     # all 6 LLMs
make all              # everything above
```

### 1. Dataset Curation

The evaluation set contains 57 clips listeners judged authentic and 74 they judged non-authentic. The clips were selected from VocalSound and converted from WAV to MP3 for playback and model inference. To repeat the selection, download the 16 kHz [VocalSound corpus](https://github.com/YuanGongND/vocalsound#download-vocalsound), place the laughter WAV files in `data/raw/laughter_only/` and run:

```bash
python scripts/dataset/ingest_meta.py \
    --input-dir data/raw/laughter_only \
    --meta      data/raw/meta/all_meta.csv \
    --out       data/interim/files.csv

python scripts/dataset/curate_sets.py
```

This creates four balanced sets of 50 MP3 files each, applying quality filters (duration, SNR, effective span) and replacing 11 manually flagged problematic files. All parameters default to the values used in the paper.

### 2. Listener reference labels

The release includes aggregate vote counts and reference labels. Repeating the aggregation from individual responses requires the study annotation spreadsheet at `data/raw/annotations/laughter_cleaned_all.xlsx`.

```bash
python scripts/ground_truth/bayesian_labels.py
```

The script reports a posterior probability and a 95% credible interval for each clip. It assigns A (authentic) or B (non-authentic) at the 95% posterior-certainty threshold and marks the remaining clips as unclear.

### 3. LLM Classification

Set your API keys in a `.env` file at the repository root:

```
OPENAI_API_KEY=sk-...
GEMINI_API_KEY=...
```

Then run classification for each model:

```bash
# OpenAI
python scripts/classification/classify_laughter.py --provider openai --model gpt-4o-audio-preview
python scripts/classification/classify_laughter.py --provider openai --model gpt-audio
python scripts/classification/classify_laughter.py --provider openai --model gpt-audio-mini

# Gemini
python scripts/classification/classify_laughter.py --provider gemini --model gemini-2.5-pro
python scripts/classification/classify_laughter.py --provider gemini --model gemini-3-flash-preview
python scripts/classification/classify_laughter.py --provider gemini --model gemini-3-pro-preview
```

The six primary runs are saved under their model names in `outputs/classification/`. New API runs write timestamped CSVs by default. The paper uses the classifier under `scripts/classification/`. The root-level `classify_laughter.py` is the earlier three-category prototype.

### 4. Analysis

`make analysis` executes the [analysis notebook](outputs/analysis/analysis_pipeline.ipynb) and refreshes Tables 2, 4 and 6 and Figure 1. Table 6 uses the [60 saved Mann–Whitney tests](outputs/analysis/acoustic_error_by_model.csv). With the full study dependencies installed, `python scripts/analysis/acoustic_error_analysis.py` regenerates those tests and the acoustic baseline from the saved features.

### Run-to-run stability

The study evaluated `gpt-audio` and `gemini-2.5-pro` five times each at temperature zero. For each model, run 1 is the same prediction file used for the primary comparison. Across the five runs, 12 of 131 clips changed label at least once for `gpt-audio` and 29 for `gemini-2.5-pro`. Run `python scripts/analysis/rerun_reproducibility_analysis.py` with the full study dependencies to regenerate the [stability results](outputs/reruns/analysis/) from the saved predictions.

---

## Key Parameters

| Parameter | Value | Description |
|---|---|---|
| `--seed` | 67 | Random seed for sampling and set splitting |
| `--replacement-seed` | 8050 | Random seed for QA replacement selection |
| `--min-duration` | 4.0 s | Minimum clip duration |
| `--max-duration` | 8.0 s | Maximum clip duration |
| `--min-snr-db` | 5.0 dB | Minimum signal-to-noise ratio |
| Bayesian prior | Beta(0.5, 0.5) | Jeffreys prior for authenticity probability |
| Label threshold | 95% | Minimum posterior probability of a majority for the assigned label |
| LLM temperature | 0.0 | Requested for all six models, with observed variation across repeated calls |

---

## Citation

Sahan Hatemo, Katharina Kühne, and Oliver Bendel. “Reading Between the Laughs: A Human-Referenced Audio Evaluation of MLLMs for Social Robotics.” In *Social Robotics + Art*, ICSR + Art 2026, Proceedings, Part I, vol. 16771. Springer, 2027.
[Chapter DOI](https://doi.org/10.1007/978-981-92-6788-0_36) · [Springer proceedings](https://link.springer.com/book/9789819267873)

```bibtex
@inproceedings{hatemo2027reading,
  author    = {Hatemo, Sahan and Kühne, Katharina and Bendel, Oliver},
  title     = {Reading Between the Laughs: A Human-Referenced Audio Evaluation
               of {MLLMs} for Social Robotics},
  booktitle = {Social Robotics + Art},
  series    = {Lecture Notes in Computer Science},
  volume    = {16771},
  publisher = {Springer},
  address   = {Singapore},
  year      = {2027},
  doi       = {10.1007/978-981-92-6788-0_36}
}
```

---

## License

The project code is available under the [MIT License](LICENSE).

The evaluation clips and original speaker metadata come from VocalSound by Yuan Gong, Jin Yu, and James Glass. We selected the laughter recordings, assigned study filenames, and converted them from WAV to MP3. The clips and source metadata are distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). [VocalSound dataset and citation](https://github.com/YuanGongND/vocalsound)
