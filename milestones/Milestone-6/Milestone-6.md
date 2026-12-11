# Deepfake Voice Detection for Indian Languages using Deep Learning and Generative AI

**Milestone 6: Deployment, Documentation and Reproducibility**

---

## 1. Overview

This milestone makes the project usable and reproducible by someone new to it: a deployed app, a rewritten README, the `/docs` folder, a one-command pipeline, and a new decision threshold that answers the main point of the Milestone-5 review.

| | Result |
| --- | --- |
| App | Gradio app (`app/app.py`): upload or record a clip, get a verdict in three bands, `p_fake`, the threshold and a saliency plot; six sample clips; an About tab with the threshold's held-out error rates and the limitations |
| Deployment | One Google Cloud Run service (<https://deepfake-voice-detector-360982786159.asia-south1.run.app>) serves the Gradio app, a REST API (`/api/predict`) and a Telegram webhook; it scales to zero when idle. Also runs locally on any CPU |
| Speed | A 10 s clip in 9.9 to 10.4 s on 2 CPU threads, 5.2 to 5.7 s on 12 threads (fp32). The Milestone-1 target of 5 s on a free CPU is not met |
| New threshold | F-01 flags a clip as fake when `p_fake` ≥ 0.00106 (5% false alarms on speaker-split development data), with an uncertain band from 0.00094 to 0.00346 |
| Held-out effect | Missed fakes drop from 32.0% to 10.7% on In-the-Wild, 18.9% to 3.8% on ASVspoof and 71.3% to 31.8% on unseen generators, against the old `valid` threshold 0.994; false alarms rise to 4.51%, 11.71% and 0.18% |
| Generalisation checks | A false-alarm threshold transfers to a left-out generator only partly (IndicF5: 44.5% missed). Recalibration fitted on one source lowers ECE on another source much less than on its own |
| Documentation | README (deployment and quick start first), `docs/overview.md`, `technical_doc.md`, `user_guide.md`, `api_doc.md`, `licenses.md`; `.env.example`; pinned requirements |
| Reproducibility | `Makefile` and `scripts/run_pipeline.sh`; the independent fresh-clone check is documented in `REPRODUCIBILITY.md` |

The detailed documentation is in [`docs/`](../../docs/); this report sums up each part and gives the results that are new in this milestone.

---

## 2. Setup

| Item | Value |
| --- | --- |
| Python | 3.11 for the app, tests and analysis; Kaggle (Python 3.13, 2 × T4) for training and full-set scoring |
| Install | `make setup` (`requirements.txt`, pinned) or `pip install -r requirements-app.txt` for the app alone (pinned, CPU build of PyTorch) |
| Tests | `make test` or `python -m unittest discover -s tests`: 96 tests on a CPU in about 1 min, no data or GPU needed (`tests/test_server.py` checks the web service with a tiny model and a mocked Telegram API) |
| Weights | `make weights`: six checkpoints from the [Hugging Face release](https://huggingface.co/TarikaHedaoo/indic-deepfake-voice-detection) (CC-BY-NC-4.0) |
| Environment variables | All optional (`.env.example`): `HF_TOKEN` (only for a private model copy), `MODEL_REVISION`, `APP_QUANTIZE`, `APP_THREADS`, `PORT`; for the web service `DAILY_REQUEST_LIMIT`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_WEBHOOK_SECRET` |

Full instructions: [README](../../README.md#setup) and [`docs/technical_doc.md`](../../docs/technical_doc.md).

---

## 3. Data Pipeline

Real speech comes from Kathbath (Hindi, Tamil, Telugu) and ASVspoof 2019 LA (Wang et al., 2020; English); fake speech from IndicSynth, ASVspoof and our own clips generated with Indic Parler-TTS, IndicF5 and MMS-TTS. In-the-Wild (Müller et al., 2022) is used only for testing. Every clip goes through `src/preprocess.py`: mono, 16 kHz, edge-silence trimming, a 30 ms cut at the start (removes a recording click that gave real Kathbath clips away), at least 1 s left, -20 dBFS.

| Split | Clips |
| --- | ---: |
| `train` | 28,953 |
| `valid` | 3,952 |
| Five test sets (in-domain, unseen generators, phone channel, In-the-Wild, ASVspoof eval) | 118,295 |

Speakers are disjoint across splits and no processed clip appears twice (SHA-1). The audio is rebuilt from the public sources by the data notebooks of Milestones 4 and 5; the manifest is on the Hugging Face Hub (`make data`).

---

## 4. Model and Training

The detector is XLS-R 300M (Babu et al., 2021) with mean pooling over the frames that hold audio, dropout 0.5 and a linear layer to two logits (315.4 M parameters). The final config (encoder learning rate 3e-5, weight decay 0.1, phone-channel augmentation) was chosen in Milestone 4 by paired bootstrap on `valid` and trained with three seeds (F-01 to F-03, 3 to 4.5 h each on 2 × T4). The baselines are LFCC-LCNN (A-01) and AASIST-L (A-02). F-01 is the deployed model.

---

## 5. Evaluation

EER (%) on the full test sets, from Milestone 5:

| Model | In-domain | Unseen generators | Phone channel | In-the-Wild | ASVspoof eval |
| --- | ---: | ---: | ---: | ---: | ---: |
| F-01 | 0.02 | 6.85 | 0.03 | 6.91 | 5.42 |
| A-02 (AASIST-L) | 5.97 | 21.44 | 13.77 | 19.35 | 30.12 |
| A-01 (LFCC-LCNN) | 1.23 | 29.10 | 43.17 | 83.62 | 29.34 |

| Milestone-1 target | Result | Met |
| --- | --- | --- |
| In-domain EER at most 5% | 0.00 to 0.02% (three seeds) | Yes |
| Unseen-generator and phone-channel EER below 15% | 6.85 to 9.80% and 0.03 to 0.08% | Yes |
| ASVspoof 2019 LA EER at most 2% | 5.42 to 16.08% | No |
| Lower EER than both baselines on every test set | 12 to 77 points lower on the hard sets | Yes |
| Verdict, confidence and saliency for a 10 s clip within 5 s on a free CPU | Verdict in 9.9 to 10.4 s on 2 threads; saliency 22 to 24 s | No |

The threshold-dependent metrics (accuracy, precision, recall, F1) are now reported in a separate table, at each model's `valid` threshold and at the new deployment threshold (`results/milestone6_threshold_dependent_metrics.csv`, shown in [`docs/technical_doc.md`](../../docs/technical_doc.md)), marked as not comparable across models at the `valid` thresholds.

---

## 6. Inference

`src/inference.py` scores one file exactly as the reported results were produced: `src/preprocess.py`, then 4 s windows every 2 s from `src/evaluate.py`, `p_fake` = mean over the windows. It returns the verdict band, `p_fake`, `is_fake` at the decision threshold, and the audio length. It is used by the app and from the shell (`python -m src.inference <file>`).

Checked on the six example clips: scored without a second preprocessing, the app path matches the stored test predictions within 0.0007 (the stored scores were computed in fp16 on a GPU, the app runs in fp32 on a CPU). A unit test checks the helper against `src.evaluate` with a small random model.

---

## 7. Response to the Milestone-5 Review

| Review point | What was done |
| --- | --- |
| The `valid` threshold (0.994) does not generalise | New threshold from speaker-split development data at a fixed false-alarm rate, tested on held-out speakers (Section 7.1) |
| Leave-one-generator-out | Section 7.2 |
| Split In-the-Wild and ASVspoof by speaker into development and held-out halves | Section 7.1 |
| Test the "10% recalibration" claim on another generator or domain | Section 7.3 |
| F1 and recall at very different thresholds in one table | Moved to a separate table marked threshold-dependent (Section 5) |
| `regenerate_evaluation.py` in the scratchpad | Moved to `scripts/regenerate_evaluation.py` and run by `make reproduce-eval` |
| A saliency example of a correct prediction | Correct Hindi IndicF5 detection (`p_fake` 0.98195) shown next to the missed Tamil IndicF5 fake (0.00006) in Figure 3 (Section 8.1) |

All threshold work is in [`notebooks/Milestone-6/01_threshold_selection.ipynb`](../../notebooks/Milestone-6/01_threshold_selection.ipynb), on CPU from the saved full-set predictions; outputs in `results/milestone6_*.csv`.

### 7.1 Speaker Split and Fixed False-Alarm Thresholds

In-the-Wild, ASVspoof eval and the unseen-generator set were split by speaker (seed 6) into a development half and a held-out half, halving within strata so that both halves keep real and fake clips (ASVspoof: speakers with both classes and speakers with real clips only; unseen generators: the 60 Kathbath speakers, and each generator's voices). No speaker is in both halves. The in-domain and phone-channel sets stay fully held out.

| Test set | Development: real / fake clips (speakers) | Held-out: real / fake clips (speakers) |
| --- | --- | --- |
| In-the-Wild | 8,067 / 6,676 (27) | 10,755 / 4,568 (27) |
| ASVspoof eval | 3,612 / 31,221 (34 with real clips) | 3,313 / 29,444 (33 with real clips) |
| Unseen generators | 1,045 / 3,660 | 1,115 / 2,819 |

A threshold at false-alarm rate α is the lowest score at which at most α of the development real clips are flagged. The three development sources are weighted equally, so the large In-the-Wild set does not set the threshold alone. Such a threshold depends only on real clips and needs no assumption about where future fakes come from. Intervals are 95% percentile bootstrap intervals (Efron & Tibshirani, 1993) over held-out speakers (2,000 resamples), because clips of one speaker are not independent.

**F-01, old threshold against the new one, on the same held-out clips:**

| Held-out test set | Old `valid` threshold 0.994: missed / flagged | 5% threshold 0.00106: missed | 5% threshold: flagged |
| --- | --- | --- | --- |
| In-the-Wild | 32.0% / 0.47% | 10.7% [4.9, 20.5] | 4.51% [1.66, 10.72] |
| ASVspoof eval | 18.9% / 0.21% | 3.8% [2.4, 5.4] | 11.71% [8.06, 15.74] |
| Unseen generators | 71.3% / 0.00% | 31.8% [22.4, 51.6] | 0.18% [0.00, 0.44] |
| In-domain | 0.0% / 0.00% | 0.0% [0.0, 0.0] | 0.17% [0.05, 0.34] |
| Phone channel | 0.2% / 0.03% | 0.0% [0.0, 0.0] | 0.50% [0.21, 0.91] |

Across the three hard held-out sets together, 6.8% [5.0, 9.3] of the fakes are missed and 5.76% [3.27, 10.09] of the real clips are flagged, close to the 5% target. Per source the false-alarm rate is not held: the real ASVspoof clips sit in a narrow cluster just around the threshold, so 11.71% of them are flagged, while the Kathbath speakers of the unseen-generator set are flagged at 0.18%. A threshold chosen on the ASVspoof development half alone gives 5.07% [3.30, 7.13] on its held-out half, so the target holds within a source but not across sources.

**All four models, pooled thresholds** (missed fakes / real clips flagged, %, held-out halves):

| Model | Threshold | Unseen generators | In-the-Wild | ASVspoof eval |
| --- | --- | --- | --- | --- |
| F-01 | `valid` 0.99385 | 71.3 / 0.00 | 32.0 / 0.47 | 18.9 / 0.21 |
| F-01 | 5% FA, 0.00106 | 31.8 / 0.18 | 10.7 / 4.51 | 3.8 / 11.71 |
| F-02 | `valid` 0.01821 | 56.6 / 0.00 | 27.0 / 1.00 | 29.6 / 0.15 |
| F-02 | 5% FA, 0.00313 | 37.9 / 0.09 | 12.5 / 7.54 | 19.9 / 9.75 |
| F-03 | `valid` 0.95927 | 82.7 / 0.00 | 62.9 / 0.24 | 27.7 / 0.03 |
| F-03 | 5% FA, 0.00038 | 29.8 / 0.36 | 13.7 / 9.60 | 9.7 / 6.94 |
| D-01 | `valid` 0.50106 | 56.8 / 0.00 | 49.5 / 0.24 | 26.1 / 0.03 |
| D-01 | 5% FA, 0.00030 | 22.4 / 0.36 | 18.4 / 4.97 | 9.7 / 12.53 |

For every model the new threshold misses far fewer fakes on every hard set, at the cost of more false alarms on the English sets. The thresholds of the four models are now all between 0.0003 and 0.0031, where the `valid` thresholds ranged from 0.018 to 0.994. The 1% and 10% thresholds are in `results/milestone6_thresholds.csv`.

<div align="center">
  <img src="../../assets/infographics/Milestone-6/valid_vs_fixed_fa.png" alt="Figure 1: Missed fakes and flagged real clips on the held-out halves, at each model's old valid threshold and at the 5% false-alarm threshold from development data." width="800">
  <br>
  <em>Figure 1: Missed fakes (left) and flagged real clips (right) on the held-out halves, at each model's old <code>valid</code> threshold (solid) and at the 5% false-alarm threshold from development data (hatched).</em>
</div>

### 7.2 Leave-One-Generator-Out

For each generator of the unseen-generator set, the development data held the development halves of In-the-Wild and ASVspoof, the development Kathbath speakers and the development fakes of the other two generators; the test data held the held-out Kathbath speakers and every fake of the left-out generator. Two thresholds were chosen on the development data: the pooled 5% false-alarm threshold (the same in every fold, since it depends only on real clips) and the EER point of the two remaining generators against the development Kathbath clips (which depends on the fakes).

| F-01, left-out generator | Test EER | 5% FA threshold: missed / flagged | EER threshold of the two other generators: missed / flagged | Old `valid` threshold: missed |
| --- | ---: | --- | --- | ---: |
| Indic Parler-TTS | 2.21% | 23.4% [13.0, 39.2] / 0.18% | 1.3% [0.4, 2.1] / 4.22% | 56.0% |
| IndicF5 | 14.26% | 44.5% [34.0, 55.3] / 0.18% | 23.1% [15.6, 31.7] / 1.88% | 83.1% |
| MMS-TTS | 2.62% | 21.1% [2.6, 43.1] / 0.18% | 2.0% [0.0, 4.2] / 4.22% | 61.2% |

The 5% threshold transfers on false alarms (0.18% in every fold) but misses 21 to 45% of the left-out generator's fakes. Tuning on two generators (EER threshold, 0.0001) catches most Parler-TTS and MMS-TTS fakes at about 4% false alarms, but still misses 23.1% of IndicF5 fakes, the voice-cloning generator. The other three models show the same order (IndicF5 hardest in every fold; `results/milestone6_logo.csv`). The MMS-TTS interval is wide because its fakes come from three voices, one per language.

### 7.3 Cross-Domain Recalibration

Milestone 5 reported that Platt scaling fitted on 10% of a test set brought ECE on unseen generators from 37.8 to 2.9 points, but fitted and tested on the same source. Here Platt scaling (Platt, 1999) was fitted on the development half of one source and tested on the held-out halves of the others (ECE (Guo et al., 2017) in points, 15 bins; decision at calibrated `p_fake` ≥ 0.5):

| F-01, fitted on | Tested on | ECE raw | ECE after | Missed | Flagged |
| --- | --- | ---: | ---: | ---: | ---: |
| In-the-Wild | In-the-Wild (same source) | 6.40 | 3.65 | 16.6% | 1.99% |
| In-the-Wild | ASVspoof eval | 14.52 | 9.86 | 14.6% | 0.48% |
| In-the-Wild | Unseen generators | 38.28 | 27.21 | 39.8% | 0.18% |
| ASVspoof eval | ASVspoof eval (same source) | 14.52 | 1.41 | 2.6% | 19.89% |
| ASVspoof eval | In-the-Wild | 6.40 | 5.60 | 10.5% | 4.81% |
| ASVspoof eval | Unseen generators | 38.28 | 22.21 | 31.3% | 0.27% |

Recalibration does not transfer well. On its own source it brings ECE close to the Milestone-5 figures (1.4 and 3.7 points); on another source it removes only part of the error (unseen generators stay at 22 to 27 points). Platt scaling also learns the share of fakes of the source it is fitted on (30% for In-the-Wild, 90% for ASVspoof), which moves the decision on the other source. For F-02 and F-03, the mapping fitted on ASVspoof makes In-the-Wild worse (ECE from 13.0 to 33.0 and from 15.3 to 22.0). The Milestone-5 statement that 10% labelled data fixes the problem therefore holds only for data from the same source as the target.

### 7.4 Deployment Threshold

The app uses F-01 with the pooled 5% threshold as its decision (`p_fake` ≥ 0.00106) and three verdict bands:

| Verdict | `p_fake` | Chosen as |
| --- | --- | --- |
| Likely real | below 0.00094 | 10% false alarms on development data |
| Uncertain | 0.00094 to 0.00346 | Between the two |
| Likely AI-generated | 0.00346 or above | 1% false alarms on development data |

The band marks the range where the development data says the evidence is weak: above it, at most 1 in 100 development real clips score as high; below it, more than 1 in 10 do. On the held-out halves, 2.4% of In-the-Wild real clips and 3.7% of its fakes fall in the band; on ASVspoof 27.6% of the real clips do, because they cluster there. On the probability scale the band is narrow and close to 0 because both real clips and many new fakes score near 0 (Figure 2). The values are written by the notebook to `configs/deploy.yaml`, with the held-out rates, and shown in the app's About tab.

<div align="center">
  <img src="../../assets/infographics/Milestone-6/heldout_scores.png" alt="Figure 2: F-01 score distributions on the held-out halves (logit scale), with the deployment threshold, the uncertain band and the old valid threshold." width="800">
  <br>
  <em>Figure 2: F-01 score distributions on the held-out halves (logit of <code>p_fake</code>), with the 5% false-alarm threshold (black), the uncertain band (grey) and the old <code>valid</code> threshold (red, dashed).</em>
</div>

---

## 8. Deployment

### 8.1 The App

The app is built with Gradio (Abid et al., 2019).

| Tab | Content |
| --- | --- |
| Check a clip | Upload (wav, mp3, m4a, ogg) or microphone, 2 to 60 s. Output: verdict band, `p_fake`, the decision threshold and band, audio length and processing time; a separate button computes the saliency plot over the waveform |
| Examples | Six test clips that may be shared: two real Kathbath clips (CC BY 4.0) and four fakes from our generated set (MMS-TTS, Indic Parler-TTS, two IndicF5 clones), drawn with a fixed seed; one IndicF5 clip is a missed fake |
| About | Model, preprocessing, thresholds and held-out rates, limitations ("a score is not proof that a recording is fake"), licences |

The app reads `configs/deploy.yaml`, downloads the checkpoint once through the Hugging Face cache, and exposes `/predict` and `/explain` as HTTP endpoints ([`docs/api_doc.md`](../../docs/api_doc.md)). Loading a checkpoint no longer downloads the pretrained XLS-R weights first (`src/model.py`), which halves the first download to 1.26 GB.

<div align="center">
  <img src="../../assets/infographics/Milestone-6/saliency_correct.png" alt="Figure 3a: Waveform and saliency for the Hindi IndicF5 example clip, a correct AI-generated verdict at p_fake 0.98195." width="800">
  <br>
  <img src="../../assets/infographics/Milestone-6/saliency_missed.png" alt="Figure 3b: Waveform and saliency for the Tamil IndicF5 example clip, a missed fake at p_fake 0.00006 with a likely real verdict." width="800">
  <br>
  <em>Figure 3: Saliency (orange, scaled to each clip's maximum) over the preprocessed waveform (grey) for two IndicF5 example clips from <code>app/examples/</code>, produced by <code>POST /api/explain?format=png</code>. Top: Hindi clip, correctly labelled likely AI-generated (<code>p_fake</code> 0.98195). Bottom: Tamil clip, a missed fake labelled likely real (<code>p_fake</code> 0.00006). The peaks show where each score is most sensitive; they do not show which parts are fake, and because each plot is scaled separately their heights are not comparable.</em>
</div>

### 8.2 Hosting

The plan was a Gradio Space on the free Hugging Face CPU tier. Creating it was refused by the Hub (HTTP 402: Gradio and Docker Spaces on the free CPU tier need a paid plan), so the app moved to Google Cloud Run. `app/build_space.py` still assembles the Space.

`app/server.py` is a FastAPI application that loads F-01 once and serves three front ends from it: the Gradio app of Section 8.1 mounted at `/` (its `/gradio_api` endpoints unchanged), `POST /api/predict` for a plain multipart upload with a JSON answer, `POST /api/explain` for the same verdict with a saliency summary (or the saliency figure as PNG), and `POST /telegram/webhook` for a Telegram bot. The REST routes have response models and real examples on the OpenAPI page (`/docs`). The `Dockerfile` builds a `python:3.11-slim` image with ffmpeg and the CPU build of PyTorch and downloads the F-01 checkpoint into the image at build time, so a new container does not download 1.26 GB.

| Item | Value |
| --- | --- |
| URL | <https://deepfake-voice-detector-360982786159.asia-south1.run.app> |
| Region and resources | asia-south1, 2 vCPU, 4 GiB per container, startup CPU boost |
| Scaling | 0 to 2 containers, 4 concurrent requests per container, session affinity, scale to zero when idle, 300 s request timeout |
| Accepted clips | 2 to 60 s of decoded audio on every route by default, set in `configs/deploy.yaml` and overridable with `MIN_CLIP_SECONDS` and `MAX_CLIP_SECONDS` on the service; shorter or longer clips get a message with the measured length (HTTP 422 on the REST API) |
| Daily limit | 300 scored clips per container per UTC day over all routes (`DAILY_REQUEST_LIMIT`); HTTP 429 or a message in the app beyond it |
| Bonus app | The two-speaker scam-call review app (`bonus/`) runs as a separate free Render web service at <https://scam-call-review.onrender.com/> (`render.yaml`). It asks for a password before accepting an upload, because each call uses paid transcription and LLM APIs; the password and keys are set in Render, not in the repository, and reviewers receive the password with the submission |
| Telegram | Live as [@DSAIGroup3VoiceBot](https://t.me/DSAIGroup3VoiceBot): the bot token and webhook secret are set on the service and the webhook is registered with `setWebhook`; tested with a mocked Bot API and end to end with voice notes. Bot API calls use IPv4 with retries, because Cloud Run has no outbound IPv6 ([`docs/api_doc.md`](../../docs/api_doc.md)) |

The deployment ran into two problems. First, the container went over the 4 GiB memory limit while loading the checkpoint (4,182 MiB used): the checkpoint was read into memory and then copied into the model. Loading it with memory mapping (`torch.load(mmap=True)` and `load_state_dict(assign=True)` in `src/model.py`) lowers the peak while loading from 2.9 GB to 1.7 GB with the same scores. Second, the first forward pass of a new container took 23 s against 6 to 8 s afterwards, so the server now scores 4 s of noise once at startup. Cloud Run also answers `/healthz` itself, so the health check is `/health`.

### 8.3 Timings

Measured on an Intel Core i5-11400H, PyTorch 2.15 CPU build, F-01 in fp32. The 10 s test clip is a Kathbath recording (9.7 s after trimming, 5 windows).

| Step | 2 threads (size of a free cloud CPU) | 12 threads |
| --- | ---: | ---: |
| Load F-01 from the local cache | 15.1 s | 16.2 s |
| Verdict for the 10 s clip | 9.9 to 10.4 s | 5.2 to 5.7 s |
| Verdict, int8 linear layers | 5.0 to 5.1 s | 2.8 to 3.3 s |
| Saliency for the 10 s clip | 22.3 s | 24.1 s |
| Verdict for the 4.5 to 6.9 s example clips through the app API | 6.9 to 9.5 s | |

On the Cloud Run service (2 vCPU, 4 GiB, F-01 in fp32), measured from the client, request to response:

| Step | Time |
| --- | ---: |
| Container start to ready (load F-01 from the image, one warm-up pass) | 43 to 55 s (4 starts) |
| `/api/predict`, 5.7 s and 6.9 s example clips | 5.3 s, 6.8 to 7.1 s |
| `/api/predict`, 10 s and 30 s clips | 11.0 s, 36.2 s |
| `/api/explain` (saliency), 5.7 s, 10 s and 30 s clips | 13.5 s, 24.0 s, 79.1 s |
| Gradio `/predict` through `gradio_client`, 5.3 s and 5.7 s example clips | 5.6 s each |

Int8 dynamic quantisation of the linear layers halves the time but changed `p_fake` of the borderline Parler-TTS example from 0.469 to 0.002 (maximum difference over the six examples 0.467; the other five moved by at most 0.023), which moves it from "likely AI-generated" to "uncertain". It was therefore not adopted; `APP_QUANTIZE=1` turns it on. The Milestone-1 target of a verdict within 5 s for a 10 s clip on a free CPU is not met in fp32; on a 12-thread CPU it is close. The app's memory use was about 1.9 GB.

---

## 9. Reproducibility

| Step | Command |
| --- | --- |
| Environment and tests | `make setup`, `make test` |
| Manifest and weights | `make data`, `make weights` |
| Milestone-5 tables and figures, Milestone-6 threshold results | `make reproduce-eval` (CPU, from `results/<run>/predictions_full.csv.gz`) |
| Full rescoring from audio | `make score-full` (needs the rebuilt audio and a GPU) |
| App | `make app` |
| Everything in order | `bash scripts/run_pipeline.sh` (setup, test, data, weights, reproduce-eval) |

The independent check, a fresh clone by a member who did not set up the repository, following only the README, is documented in [`REPRODUCIBILITY.md`](../../REPRODUCIBILITY.md) with the date, whether the results matched, and the issues found and fixed. The repository holds no secrets (`.env` is ignored, `.env.example` lists the optional variables), no audio beyond the six sample clips, and no weights.

---

## 10. Limitations

| Limitation | Effect |
| --- | --- |
| New voice-cloning generators | 47.8% of held-out IndicF5 fakes are missed at the deployment threshold; IndicF5 is the hardest generator in every leave-one-out fold |
| False alarms differ by source | 0.18% on held-out Kathbath speakers, 4.51% on In-the-Wild, 11.71% on ASVspoof eval at the same threshold |
| Recalibration is source-specific | A mapping fitted on one source leaves most of the calibration error on another |
| Thresholds near 0 | Real speech scores around 0.0001 to 0.001, so the thresholds are small numbers; the stored predictions are rounded to five decimals, which limits how finely a threshold can be placed |
| Few speakers per held-out half | 27 In-the-Wild speakers per half give wide intervals (for example 4.9 to 20.5% missed) |
| CPU speed | 5 s for a 10 s clip is not met in fp32 on 2 threads; saliency takes 22 to 24 s |
| Hosting | One Cloud Run service with at most 2 containers and 300 scored clips per container per day; a request after an idle period waits 43 to 55 s for a container to start |
| Scope | Real vs synthetic only; no speaker verification, scam detection or live calls. A score is not proof that a recording is fake |

Future work: development data with more generators and English real sources for the threshold, a faster model for CPU (distillation or a smaller encoder), and a fuller two-speaker call analysis (a first version is the bonus app in `bonus/`).

---

## 11. Artifacts

| Artifact | Location |
| --- | --- |
| Threshold notebook | `notebooks/Milestone-6/01_threshold_selection.ipynb` |
| Threshold results | `results/milestone6_splits.csv`, `milestone6_thresholds.csv`, `milestone6_logo.csv`, `milestone6_recalibration.csv` |
| Deployment settings | `configs/deploy.yaml` |
| App, web service and Space builder | `app/app.py`, `app/server.py`, `Dockerfile`, `app/build_space.py`, `app/examples/` |
| Scoring helper and tests | `src/inference.py`, `tests/test_inference.py`, `tests/test_server.py` |
| Requirements and environment | `requirements.txt`, `requirements-app.txt`, `.env.example` |
| Pipeline | `Makefile`, `scripts/run_pipeline.sh`, `scripts/regenerate_evaluation.py` |
| Documentation | `README.md`, `docs/`, `REPRODUCIBILITY.md` |
| Final project report | [`docs/final_report/final_report.pdf`](../../docs/final_report/final_report.pdf) (source: [`final_report.md`](../../docs/final_report/final_report.md)) |
| Figures | `assets/infographics/Milestone-6/` |

---

## 12. References

1. Babu, A., Wang, C., Tjandra, A., et al. (2021). _XLS-R: Self-supervised Cross-lingual Speech Representation Learning at Scale_. arXiv. <https://arxiv.org/abs/2111.09296>
2. Müller, N. M., Czempin, P., Dieckmann, F., et al. (2022). _Does Audio Deepfake Detection Generalize?_. Interspeech 2022. <https://arxiv.org/abs/2203.16263>
3. Wang, X., Yamagishi, J., Todisco, M., et al. (2020). _ASVspoof 2019: A large-scale public database of synthesized, converted and replayed speech_. Computer Speech & Language. <https://arxiv.org/abs/1911.01601>
4. Platt, J. (1999). _Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods_. Advances in Large Margin Classifiers. <https://www.researchgate.net/publication/2594015>
5. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). _On Calibration of Modern Neural Networks_. ICML 2017. <https://arxiv.org/abs/1706.04599>
6. Efron, B., & Tibshirani, R. J. (1993). _An Introduction to the Bootstrap_. Chapman & Hall. <https://doi.org/10.1201/9780429246593>
7. Abid, A., Abdalla, A., Abid, A., et al. (2019). _Gradio: Hassle-Free Sharing and Testing of ML Models in the Wild_. arXiv. <https://arxiv.org/abs/1906.02569>
