# Milestone 6 reproducibility check

| Item | Value |
| --- | --- |
| Verification owner | Vikram Singh Negi |
| Date | 10 December 2026 |
| Source | Team `milestone-6` at [`49530ad`](https://github.com/thehimanshhu/Group-3-DS-and-AI-Lab-Project/tree/49530ad099f4c8080d1299d45922aeb78d18a1b3) |
| Environment | Fresh HTTPS clone, Arch Linux x86-64, CPython 3.11.18 in an isolated environment, PyTorch 2.15.0 CPU build |
| Model and manifest release | [`8c341c7` on Hugging Face](https://huggingface.co/TarikaHedaoo/indic-deepfake-voice-detection/tree/8c341c75fc1327dd9778a66515b859b37219783c) |

The check covers the release downloads, bundled samples, tests and evaluation from saved predictions. It does not cover retraining or GPU rescoring from the full audio datasets.

## Setup findings

| Attempt | Result |
| --- | --- |
| Plain `git clone` from the README, then `make -n setup` | The clone checked out `main` at `a21f3e8`. It has no `setup` target. In the fresh clone, switching to `49530ad` made the Milestone 6 targets available. |
| `make setup` with the system interpreter, then with `BOOTSTRAP_PYTHON` set to Python 3.11.18 | The system interpreter was Python 3.14.10. On Linux, both installs began downloading a CUDA build of PyTorch. I stopped the downloads. Setup succeeded with Python 3.11.18 and the CPU index from `requirements-app.txt`. |
| `make test` after installing only `requirements.txt` | 82 tests reported, with one error and one skip. `tests/test_server.py` could not import `gradio`. The app dependencies are in `requirements-app.txt`. |
| `make test` after installing `requirements-app.txt` into the same environment | `Ran 96 tests`, `OK (skipped=1)`. The optional Milestone 3 audio test class skipped because `M3_DATA_DIR` and `M3_CHECKPOINT` were unset. |
| `make -n reproduce-eval` | The target lists the evaluation script and two Milestone 5 notebooks. It omits the Milestone 6 notebook, which needs a separate run. |

The successful setup command was:

```bash
PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu \
  make setup BOOTSTRAP_PYTHON=python3.11
```

Use the path to your Python 3.11 executable if `python3.11` is not on `PATH`.

To rerun the tests while preserving the versions from the CPU setup:

```bash
mkdir -p runs
.venv/bin/python -m pip freeze > runs/cpu-setup-constraints.txt
.venv/bin/python -m pip install -c runs/cpu-setup-constraints.txt -r requirements-app.txt
make test
```

## Release downloads

`make data` and `make weights` downloaded the 39.6 MB manifest and all six checkpoints (5.05 GB total) without a token. For these targets I used the `PYTHON` override with a separate Python 3.11 environment containing `huggingface-hub==2.4.0`, the version pinned in the project. Each of the 122,247 F-01 prediction rows matched one row in the 151,200-row manifest. The manifest and all six checkpoints matched the SHA-256 hashes in release `8c341c7`.

## Sample inference

| README check | Result |
| --- | --- |
| `GET /health` | HTTP 200, `status: ok`, model `F-01`. |
| `POST /api/predict` with `app/examples/fake_mms_hi.wav` | HTTP 200, `likely AI-generated`, `p_fake=0.999967`, threshold `0.00106`, matching the README example. |
| `python -m src.inference app/examples/*.wav` | All six local verdicts matched the [documented sample outputs](app/examples/README.md), including the missed Tamil IndicF5 fake. Five scores matched to five decimal places. The Parler-TTS clip scored `0.22016` rather than `0.22017`; its verdict was unchanged. |

## Milestone 5 evaluation

`make reproduce-eval` completed. All six generated `results/milestone5_*.csv` files matched `49530ad` byte for byte, and the text outputs from both executed notebooks matched the committed outputs.

The sweeps notebook reproduced the Holm correction: 18 of 24 comparisons were significant before correction and 13 after. Three of the four adopted settings remained significant: XLS-R learning rate `3e-5`, dropout `0.5`, and phone-channel augmentation.

Twenty-two regenerated PNG files differed byte for byte from the committed figures.

## Milestone 6 notebook

The first run of `01_threshold_selection.ipynb` stopped with `NoSuchKernel: No such kernel named m4venv`. Selecting the fresh environment's `python3` kernel let the notebook run without editing it:

```bash
source .venv/bin/activate
python -m jupyter nbconvert --to notebook --execute \
  --output-dir runs/reproduce-m6 --ExecutePreprocessor.timeout=1800 \
  --ExecutePreprocessor.kernel_name=python3 \
  notebooks/Milestone-6/01_threshold_selection.ipynb
```

All four generated CSVs (splits, thresholds, leave-one-generator-out and recalibration), both figures, and `configs/deploy.yaml` matched `49530ad` byte for byte.

## Independent check from saved scores

I ran [`src.metrics.eer`](src/metrics.py) on the saved F-01 predictions. It matched the Milestone 5 table on all five full test sets: 0.016667% in-domain, 6.852423% unseen generators, 0.033333% phone channel, 6.913087% In-the-Wild and 5.416654% ASVspoof eval.

I joined [`results/F-01/predictions_full.csv.gz`](results/F-01/predictions_full.csv.gz) to the committed [Milestone 6 split assignments](results/milestone6_splits.csv) and applied `p_fake >= 0.00106`. The clip counts and point estimates matched [`results/milestone6_thresholds.csv`](results/milestone6_thresholds.csv) for all five sets. I used the full in-domain and phone-channel sets.

| Test set | Fakes missed | Real clips flagged |
| --- | ---: | ---: |
| In-the-Wild | 491 / 4,568 (10.75%) | 485 / 10,755 (4.51%) |
| ASVspoof eval | 1,114 / 29,444 (3.78%) | 388 / 3,313 (11.71%) |
| Unseen generators | 896 / 2,819 (31.78%) | 2 / 1,115 (0.18%) |
| In-domain | 0 / 3,000 (0.00%) | 5 / 3,000 (0.17%) |
| Phone channel | 0 / 3,000 (0.00%) | 15 / 3,000 (0.50%) |
