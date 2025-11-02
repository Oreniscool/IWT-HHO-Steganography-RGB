# CNS Steganography Project

Organized outputs and evaluation/benchmark tooling for grayscale and RGB steganography.

## Folder structure

- `impl.py` – core algorithms and CLI (`embed`/`extract`)
- `evaluate.py` – run a single evaluation and produce a JSON report
- `benchmark.py` – run evaluations across multiple images and produce graphs, CSV, and summaries
- `artifacts/`
  - `images/` – saved images (cover, secret, stego, extracted)
  - `metadata/` – metadata per run (e.g., `stego_meta.json`)
  - `reports/` – JSON reports and CSVs (`evaluation_report.json`, `benchmark.csv`, etc.)
  - `graphs/` – PNG bar charts (PSNR, SSIM, ΔE, runtime)

## Quick start

1. Create venv and install requirements

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

2. Single evaluation

```bash
python3 evaluate.py --trials 1 --max-iter 2 --search-agents 10 --k 4 \
  --report-out artifacts/reports/evaluation_report.json
```

3. Benchmark and graphs

```bash
python3 benchmark.py --images astronaut coffee rocket chelsea camera \
  --trials 1 --max-iter 2 --search-agents 10 --k 4
```

Artifacts will be saved under `artifacts/`.

## CLI examples

Embed RGB (defaults to saving under `artifacts/`):

```bash
python3 impl.py embed --mode rgb --max-iter 2 --search-agents 10 --k 4
```

Extract using metadata:

```bash
python3 impl.py extract --stego artifacts/images/stego.png --metadata artifacts/metadata/stego_meta.json \
  --secret-out artifacts/images/extracted.png
```

## Notes

- The benchmark uses scikit-image’s sample images for reproducibility.
- Increase `--trials` and set `--seed` for averaged, reproducible results.
- Adjust `--k`, `--secret-size`, and `--cover-size` to explore capacity-distortion trade-offs.
