PYTHON ?= python3

.PHONY: setup dataset ground-truth classify classify-all all analysis clean

# ─── Setup ──────────────────────────────────────────────────────────────
setup:
	$(PYTHON) -m pip install -r requirements.txt

# ─── 1. Dataset curation ────────────────────────────────────────────────
dataset:
	$(PYTHON) scripts/dataset/ingest_meta.py \
		--input-dir data/raw/laughter_only \
		--meta      data/raw/meta/all_meta.csv \
		--out       data/interim/files.csv
	$(PYTHON) scripts/dataset/curate_sets.py

# ─── 2. Human ground truth (Bayesian labels) ───────────────────────────
ground-truth:
	$(PYTHON) scripts/ground_truth/bayesian_labels.py

# ─── 3. LLM classification ─────────────────────────────────────────────
#     Single model:  make classify PROVIDER=openai MODEL=gpt-4o-audio-preview
#     All six models: make classify-all
classify:
	$(PYTHON) scripts/classification/classify_laughter.py \
		--provider $(PROVIDER) --model $(MODEL)

classify-all:
	$(PYTHON) scripts/classification/classify_laughter.py --provider openai --model gpt-4o-audio-preview
	$(PYTHON) scripts/classification/classify_laughter.py --provider openai --model gpt-audio
	$(PYTHON) scripts/classification/classify_laughter.py --provider openai --model gpt-audio-mini
	$(PYTHON) scripts/classification/classify_laughter.py --provider gemini --model gemini-2.5-pro
	$(PYTHON) scripts/classification/classify_laughter.py --provider gemini --model gemini-3-flash-preview
	$(PYTHON) scripts/classification/classify_laughter.py --provider gemini --model gemini-3-pro-preview

# ─── Full pipeline ──────────────────────────────────────────────────────
all: dataset ground-truth classify-all

# ─── Analysis notebook ──────────────────────────────────────────────────
analysis:
	$(PYTHON) -m nbconvert --to notebook --execute --inplace \
		--ExecutePreprocessor.timeout=600 --ExecutePreprocessor.record_timing=False \
		outputs/analysis/analysis_pipeline.ipynb
	@echo "Results in outputs/analysis/: model_level_metrics.csv (Table 2), balanced_accuracy_permutation_test.csv (Table 4), table6_pitch_error_correlates.csv (Table 6), confusion_matrices_grid_rowpct.svg (Figure 1)"

# ─── Housekeeping ───────────────────────────────────────────────────────
clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	rm -rf .mplconfig
