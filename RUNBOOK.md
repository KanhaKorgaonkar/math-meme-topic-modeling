# Reproduce the project

Run commands from the repository root. The committed OCR data, model JSON, PNG figures, example meme panels, and PDF decks can be viewed immediately. The 10,003-image dataset archive is external.

## 1. Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For Pix2Text, BERTopic, zero-shot classification, and every notebook:

```bash
python -m pip install -r requirements-full.txt
```

Install the `tesseract` executable separately (for example, `brew install tesseract` on macOS). The full OCR and transformer stages can take hours and may download model weights.

## 2. Point to the dataset

Copy `.env.example` to `.env` and replace the placeholder with the absolute path to the original `archive.zip`:

```bash
cp .env.example .env
```

The runner reads `.env`. You can also pass `--dataset /absolute/path/archive.zip` to any command. The archive should contain files named `math_meme_1.jpg` through `math_meme_10003.jpg`; it does not need to be copied into this repository.

Verify the path and Tesseract on one image:

```bash
python scripts/check_dataset.py --dataset /absolute/path/archive.zip
```

## 3. Rerun experiments and figures

The included OCR JSONL files let the model experiments run without the archive:

```bash
python scripts/reproduce.py --stage models
```

Regenerate the figures, including panels that show actual meme images:

```bash
python scripts/reproduce.py --stage charts
```

The `charts` stage needs the dataset path from `.env` or `--dataset`. Outputs are written to `outputs/` and `output/png/`. The LDA and NMF slide figures are in `output/png/lda_matplotlib_evidence/` and `output/png/nmf_matplotlib_evidence/`; the reviewed meme panels are in `output/png/lda_human_audit/` and `output/png/nmf_meme_evidence/`.

Rerun the other stages as needed:

```bash
python scripts/reproduce.py --stage pilot
python scripts/reproduce.py --stage milestone5
python scripts/reproduce.py --stage ocr
python scripts/reproduce.py --stage notebooks
```

`ocr` and `notebooks` require the archive. The standard Pix2Text OCR stage processes the 495-image pilot used in the report; set `PIX2TEXT_SAMPLE_SIZE=2000` to extend it to the full sampled set. `pilot`, `milestone5`, and `notebooks` require `requirements-full.txt`. Notebook execution saves outputs directly into the `.ipynb` files in `notebooks/`.

To rerun every stage in order:

```bash
python scripts/reproduce.py --stage all
```

Preview the exact script order without running it:

```bash
python scripts/reproduce.py --stage all --dry-run
```

Each script's console output goes to `results/reproduction_logs/`. After a stage finishes, `results/run_index.csv` is rebuilt from saved JSON results.
