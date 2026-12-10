# Team Contribution Tracker: Milestone 6

**Project:** Deepfake Voice Detection for Indian Languages

This document tracks the work completed and responsibilities assigned for Milestone 6, and summarises each member's contributions across all milestones.

---

## 1. Himanshu Saini

### Contributions in Milestone 6

- Planned Milestone 6 and divided the work among the team.
- Reworked the decision threshold in answer to the Milestone-5 review (`notebooks/Milestone-6/01_threshold_selection.ipynb`): split In-the-Wild, ASVspoof eval and the unseen-generator set by speaker into development and held-out halves, chose thresholds at 1%, 5% and 10% false alarms for F-01 to F-03 and D-01 with speaker-bootstrap intervals on the held-out halves, ran leave-one-generator-out and cross-domain recalibration, and chose the deployment threshold and uncertain band (`configs/deploy.yaml`, `results/milestone6_*.csv`).
- Built the Gradio app (`app/app.py`) with the Check a clip, Examples and About tabs, and the scoring helper it shares with the command line (`src/inference.py`), with unit tests.
- Changed checkpoint loading so that the pretrained XLS-R weights are not downloaded before the checkpoint replaces them.
- Selected the six sample clips with a fixed seed and documented their sources and licences (`app/examples/`).
- Checked the app's scores against the stored test predictions, measured CPU timings and tested int8 quantisation.
- Wrote the Space builder (`app/build_space.py`) and tried to deploy the Hugging Face Space.
- Wrote `requirements-app.txt` and `.env.example`, rewrote the README, and wrote `docs/overview.md` and `docs/api_doc.md`.
- Wrote the Milestone-6 report and this worklog.

---

## 2. Tarika Subhash Hedaoo

### Contributions in Milestone 6

- Cleaned up the repository and audited it for hard-coded paths; added `.dockerignore`.
- Wrote the `Makefile` and `scripts/run_pipeline.sh`, and pinned `requirements.txt`.
- Moved `regenerate_evaluation.py` to `scripts/`.
- Built the separate table of threshold-dependent metrics (`results/milestone6_threshold_dependent_metrics.csv`).
- Wrote `docs/technical_doc.md` (data pipeline, training, evaluation and inference) and `docs/licenses.md`.
- Wrote the final-report sections on the dataset and methodology, model development, and evaluation, and the consolidated references (`docs/final_report/`).

---

## 3. Pal Amitkumar Shish

### Contributions in Milestone 6

- Created the Telegram bot (`@DSAIGroup3VoiceBot`) with @BotFather for the deployed service's webhook.
- Reviewed and verified the Milestone-6 report and the documentation.

---

## 4. Vikram Singh Negi

### Contributions in Milestone 6

- Ran the independent fresh-clone check of the team `milestone-6` branch (`49530ad`), recorded in `REPRODUCIBILITY.md`: followed the README from a clean clone, documented the setup blockers and the workarounds that worked (checking out the Milestone 6 branch, a Python 3.11.18 CPU environment, installing `requirements-app.txt` for the tests, and selecting the `python3` kernel for the threshold notebook), verified the manifest and checkpoint hashes against the Hugging Face release, checked the sample clips locally and against the live service, and compared the regenerated Milestone 5 and 6 results with the committed tables.
- Wrote `docs/user_guide.md` with screenshots captured from the live app: trying a sample clip, checking an uploaded recording, reading the verdict bands and `p_fake`, and interpreting the saliency plot.
- Produced the saliency comparison requested in the Milestone-5 review (Figure 3 in `Milestone-6.md`): a correct Hindi IndicF5 detection next to the missed Tamil IndicF5 fake, exported from `/api/explain?format=png`.
- Wrote the final-report literature review (`docs/final_report/literature_review.md`) and the conclusion and future work section (`docs/final_report/conclusion.md`), condensing Milestone 1 and tracing how the project changed across milestones.
- Added the future work and contact section to `docs/overview.md`, the last part of the shared documentation on limitations, future work, retraining and contact.
- Built the bonus scam-call review application (`bonus/`): a Streamlit app that transcribes a two-speaker English call with speaker labels (AssemblyAI), rates scam risk against eight fixed indicators with readable keyword and pattern rules plus one structured LLM call, shows timestamped evidence linked to the recording, and sends eligible diarised turns to the hosted voice detector on demand. It includes CLI scripts (`transcribe`, `analyze`, `check_apis`), example transcript/analysis/label files, local result caching, and a test suite that runs on mocked providers without credentials.
- Deployed the bonus app on Render as a free Python web service via the repo-root `render.yaml` Blueprint (`rootDir: bonus`, `uv sync --locked --no-dev`, Streamlit bound to `$PORT`/`0.0.0.0`), with an `APP_PASSWORD` gate so the public URL cannot spend the hosted API keys: <https://scam-call-review.onrender.com/>.

---

## Contributions Across All Milestones

| Milestone | Himanshu Saini | Tarika Subhash Hedaoo | Pal Amitkumar Shish | Vikram Singh Negi |
| --- | --- | --- | --- | --- |
| 1. Problem definition and literature review | Literature review of detection systems from GMM to XLS-R, benchmark results, gaps | Project objective, existing datasets, the case for our own fake dataset, presentation | Research on AASIST, ASVspoof and XLS-R, candidate datasets, bot integration | Problem statement, related papers, architecture diagram and illustrations, literature comparison |
| 2. Dataset preparation | IndicSynth EDA, shared preprocessing script, report | Generated dataset pipeline (Indic Parler-TTS, IndicF5, MMS-TTS), 6,480 clips, generated-set EDA | Kathbath EDA, speaker overlap analysis, Kathbath report | ASVspoof and In-the-Wild EDA, augmentation ideas |
| 3. Model architecture and pipeline check | Planning, data preparation notebook and 3,018-clip subset, m4a decoding fix, ASVspoof train/dev data, architecture diagram, report, presentation | End-to-end pipeline notebook (XLS-R 300M), Kaggle run, evaluation, report sections | Kathbath download, speaker split and preprocessing, preprocessing analysis, onset audit | Full ASVspoof 2019 LA source, ASVspoof and In-the-Wild preprocessing, In-the-Wild split, augmentation, classifier comparison |
| 4. Model training | Planning and run workflow, `src/preprocess.py`, training and test data, click fix, final config, F-01, `src/score.py`, final notebook, report | Training code (`src/model.py`, `src/dataset.py`, `src/train.py`) with tests, sweep configs, 14 sweeps, D-01, cross-language runs | `src/metrics.py`, `src/evaluate.py`, `src/explain.py`, LFCC-LCNN and AASIST-L baselines, A-01, A-02, F-02 | `src/augment.py` with tests, V-01 to V-11 configs and runs, training notebook checks, F-03 |
| 5. Evaluation and analysis | Planning, full test sets and leakage checks, faster scoring, F-01 full scoring, Hugging Face release, error and calibration notebook, onset check, report, AI disclosure | D-01 and cross-language scoring, 26 sweep checkpoints, `src/compare.py`, Holm correction, seed spread | Batched fp16 scoring, F-02 and baseline scoring, metrics tables, `src/calibrate.py`, evaluation figures | F-03 full scoring, error-analysis notebook, full-set onset check, listening review, report sections |
| 6. Deployment and documentation | Planning, threshold rework, Gradio app and `src/inference.py`, sample clips, timings, Space builder, README, `docs/overview.md`, `docs/api_doc.md`, report | Clean-up and path audit, `Makefile`, `run_pipeline.sh`, pinned requirements, script move, threshold-dependent metrics table, `docs/technical_doc.md`, `docs/licenses.md`, final-report sections and references | Telegram bot (`@DSAIGroup3VoiceBot`), review of the Milestone-6 report and documentation | Fresh-clone verification (`REPRODUCIBILITY.md`), `docs/user_guide.md` with screenshots, saliency comparison for the M5 review, final-report literature review and conclusion, future work and contact section in `docs/overview.md`, bonus scam-call review app (`bonus/`), bonus app deployed on Render |
