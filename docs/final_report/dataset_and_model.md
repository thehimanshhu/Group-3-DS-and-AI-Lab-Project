# Dataset and Methodology

## Overview

A real-vs-fake speech detector for Indian languages needs speech labelled real or AI-generated, in Hindi, Tamil, Telugu and English, from many speakers and several voice generators. It also needs test data that the model has not seen in any form: new speakers, new generators, new recording conditions. No single public dataset provides this, so we combined four public datasets with one set we generated ourselves (Figure 1).

<div align="center">
  <img src="../../assets/infographics/Milestone-2/data_flow.png" alt="Figure 1: How the five datasets are used. Kathbath's training speakers and their IndicSynth fakes are split by speaker; Kathbath's test speakers and our generated set form the unseen-generator test; ASVspoof keeps its official protocol and In-the-Wild is a real-world test." width="800">
  <br>
  <em>Figure 1: How the five datasets are used. Kathbath's training speakers and their IndicSynth fakes are split by speaker; Kathbath's test speakers and our generated set form the unseen-generator test; ASVspoof keeps its official protocol and In-the-Wild is a real-world test.</em>
</div>

## Data Sources

| Dataset | Language | Real / fake | Role | Size explored |
| --- | --- | --- | --- | --- |
| Kathbath (Javed et al., 2023) | Hi, Ta, Te | Real | Real Indian-language read speech | 266,487 clips (train and valid) |
| IndicSynth (Sharma et al., 2025) | Hi, Ta, Te | Fake | Training fakes from XTTS-v2 and FreeVC24 | 658,146 clips |
| ASVspoof 2019 LA (Wang et al., 2020) | English | Both | English training data and benchmark | 25,380 train, 24,844 dev, 71,237 eval |
| In-the-Wild (Müller et al., 2022) | English | Both | Real-world test set | 31,779 clips |
| Our generated set | Hi, Ta, Te | Fake | Unseen-generator test | 6,480 clips |

Each source was checked against its published figures before use: row counts matched, labels and speaker fields had no missing values, and no duplicate files were found.

Two findings from this exploration shaped the rest of the project. First, IndicSynth was built only from Kathbath's training speakers: its fakes imitate those speakers and use their recordings as references. A speaker's real and fake clips therefore have to stay in the same split, and Kathbath's separate test speakers can supply only real clips. Second, the sources differ in sample rate (16, 24 and 44.1 kHz), sample format, loudness, edge silence and clip length, and several of these differences line up with the label. For example, IndicF5 normalises every clip to -20 dBFS and XTTS-v2 Hindi clips end with about 0.56 s of silence. A model could learn such properties instead of the voice and would then fail on new data.

## The Generated Set

IndicSynth covers only two generators. To measure how the detector handles generators it never saw, we built a test-only set with three open-source generators that support Hindi, Tamil and Telugu and are not used in IndicSynth: Indic Parler-TTS (voices described by text), IndicF5 (voice cloning from a reference recording) and MMS-TTS (one VITS voice per language).

| Generator | Clips | Hours | Native rate | Voices |
| --- | ---: | ---: | --- | --- |
| Indic Parler-TTS | 2,160 | 3.76 | 44.1 kHz | 3 to 4 per language |
| IndicF5 | 2,160 | 3.38 | 24 kHz | 10 per language (5 F, 5 M) |
| MMS-TTS | 2,160 | 4.11 | 16 kHz | 1 per language |
| Total | 6,480 | 11.25 | | 40 |

The design choices follow from what the set must test:

- Sentences come only from Kathbath's test speakers, and any sentence also used in Kathbath's other splits is removed, so no training text reaches the test set.
- Every sentence is spoken by all three generators (720 per language), so differences between generators are not caused by different text.
- IndicF5 clones voices from IndicVoices-R (Sankar et al., 2024), which was released for text-to-speech. No Kathbath speaker was cloned.
- Each clip has a fixed seed and is stored as FLAC at the generator's native rate. Fifteen clips per generator regenerated in a separate run were byte-identical to the stored ones.

Seventeen automatic checks found no failures, duplicates or clipping; one Parler clip is silent and is excluded.

## Splits

The Indian-language data is split by speaker. Kathbath's training speakers are divided 70/15/15 into `train`, `valid` and `test_indomain` with seed 42, separately for female and male speakers. A real clip follows its speaker, and an IndicSynth fake is kept only if every speaker it involves is in the same split (for FreeVC24 both the source and the target speaker). This rule drops about 47% of FreeVC24 clips, which is affordable given the size of IndicSynth. Kathbath's own validation split was not used, because all its speakers also appear in its training split.

| Test set | What it measures | Clips |
| --- | --- | ---: |
| `test_indomain` | New speakers, known generators | 6,000 |
| `test_unseen_gen` | Our generated set and the Kathbath test speakers' recordings of the same sentences | 8,639 |
| `test_phone` | `test_indomain` through a simulated phone channel (300 to 3,400 Hz, 8 kHz, G.711) | 6,000 |
| `test_itw` | In-the-Wild, real-world English | 30,066 |
| `test_asvspoof` | ASVspoof 2019 LA eval, attacks A07 to A19, none seen in training | 67,590 |

ASVspoof keeps its official partitions (train, dev, eval) and In-the-Wild is used only for testing. The training split has 28,953 clips and `valid` 3,952. A fixed, stratified 5,000-clip part of `train` serves as the tuning subset for hyperparameter sweeps. The leakage checks on the final manifest are all 0: no speaker in two splits (FreeVC24 source speakers included), no duplicate clip by SHA-1 of the processed audio, no ASVspoof speaker in two partitions, and no unseen-generator sentence in `train`.

## Preprocessing

Every clip, real or fake, passes through the same function (`src/preprocess.py`), so the shortcuts found during exploration are removed before any model sees the data:

| Step | Setting | Removes |
| --- | --- | --- |
| Decode, mix to mono | m4a through `ffmpeg` | Container differences |
| Resample | 16 kHz, the rate XLS-R was pretrained on | Sample-rate and bandwidth shortcut |
| Trim edge silence | 20 ms frames more than 40 dB below the loudest | Silence shortcut |
| Cut the first 30 ms and trim again | Added in Milestone 4 | The recording click (below) |
| Drop short clips | Less than 1 s left | Clips with too little speech |
| Normalise loudness | -20 dBFS RMS, peak at most 0.99 | Loudness shortcut |
| Store | 16-bit PCM WAV, SHA-1 hash | Format shortcut; exact duplicates |

When a clip is loaded it is cropped or padded to 4 s, scaled to zero mean and unit variance, and given an attention mask that marks padding. Nothing in preprocessing is fitted on data; only the class weights (from `train`) and the decision threshold (from `valid`) are learned from data.

The first build exposed a decoding bug: 28 Kathbath test recordings decoded to nothing when `ffmpeg` read them from a pipe, because those m4a files keep their index at the end. Decoding from a temporary file fixed it.

## Pipeline Check

Before full training, Milestone 3 ran the whole workflow once on a seeded 3,018-clip subset (4.73 hours) that covered every source, language and test condition: preprocessing, one training epoch of XLS-R with its head, scoring and evaluation. One epoch of 1,492 clips took 3.0 minutes on one T4, and the loss fell from 0.701 to 0.610. After this single epoch the model already ranked fakes above real clips on every test split (ROC AUC 0.735 to 0.924; EER 17.7% on new speakers and 20.6% on unseen generators). These numbers confirmed that data, model and optimiser worked together; they were not meant as performance results. The check also showed two problems that stayed with the project: IndicF5 was the hardest generator (26.7% of its fakes caught), and a threshold chosen on `valid` did not carry over to ASVspoof eval.

# Model Development and Hyperparameter Tuning

## Architecture

The detector is the pretrained speech encoder XLS-R 300M (Babu et al., 2021) followed by mean pooling over the frames that hold audio, dropout and one linear layer to two logits; the softmax gives `p_fake` (Figure 2). The model has 315.4 M parameters, of which 311.2 M are trained; the convolutional feature encoder stays frozen.

<div align="center">
  <img src="../../assets/infographics/Milestone-3/architecture.png" alt="Figure 2: The detector from raw audio to verdict, with the output shape of each stage." width="800">
  <br>
  <em>Figure 2: The detector from raw audio to verdict, with the output shape of each stage.</em>
</div>

XLS-R was chosen for three reasons. It was pretrained on 128 languages, including Hindi, Tamil and Telugu. Self-supervised encoders generalise to unseen attacks far better than models trained from scratch: on ASVspoof 2021 DF, adding XLS-R to AASIST lowered EER from 21.06% to 7.69% (Tak et al., 2022). And the 300M version fits a free T4 GPU. The simple head keeps the comparison focused on the encoder.

Two baselines from Milestone 1 were trained with the same script, data, crops, class weights and early stopping: LFCC-LCNN (Lavrentyeva et al., 2019), a light CNN on LFCC features, and AASIST-L (Jung et al., 2022), an 85K-parameter graph-attention model on the raw waveform.

## Training Setup

The loss is cross-entropy on the two logits, with each class weighted by `N / (2 x N_class)` from `train`. EER on `valid` is used for early stopping and for every choice of settings; the test sets were never used for choosing. Training uses AdamW with separate learning rates for the encoder and the head, 10% linear warmup then cosine decay, fp16 mixed precision, gradient clipping at 1.0 and batch size 8, on Kaggle with 2 x T4. One full epoch takes about 35 minutes. Every run is defined by one YAML file in `configs/` and records the git commit it used.

## The Click Finding

Milestone 3 had noted a peak about 47 ms into real Kathbath recordings. On the full data it turned out to be a recording click at the start of 97 to 100% of real Kathbath clips and of no fake clip. Because silence trimming stops at the first loud frame, the click always sat 5 to 10 ms into the processed clip, and the first 20 ms alone separated real from fake with ROC AUC 1.000. Cutting the first 30 ms and trimming again removed it (AUC 0.80 afterwards, the level any 20 ms of a clip gives); 96 clips became too short and were dropped (Figure 3).

<div align="center">
  <img src="../../assets/infographics/Milestone-4/click_check.png" alt="Figure 3: Mean loudness of the first 200 ms of 600 real and 600 fake training clips, before and after the fix." width="800">
  <br>
  <em>Figure 3: Mean loudness of the first 200 ms of 600 real and 600 fake training clips, before and after the fix. Before, real clips show a sharp peak about 6 ms in; after, it is gone.</em>
</div>

In practice the click mattered little: the random 4 s crop hid it from most training crops, and the default sweep retrained on fixed data changed its validation EER by only 0.25 points. The lesson was broader. A near-perfect label marker sat in the data unnoticed through two milestones, and only a targeted check found it. Milestone 5 repeated such a check for the first second of each clip and found no remaining shortcut.

## Hyperparameter Sweeps

Each sweep run changed one setting of the default config and trained on the 5,000-clip tuning subset for 3 epochs (about 20 minutes per run).

| Hyperparameter | Values tried (default first) | Validation EER (%) | Final value |
| --- | --- | --- | --- |
| XLS-R learning rate | 1e-5, 3e-6, 3e-5, 1e-4 | 1.09, 4.11, 0.30, 0.20 | 3e-5 |
| Head learning rate | 1e-3, 1e-4, 1e-2 | 1.09, 1.39, 0.73 | 1e-3 |
| Crop length | 4, 2, 6 s | 1.09, 2.10, 0.73 | 4 s |
| Frozen transformer layers | 0, 6, 12, 18 | 1.09, 4.22, 6.36, 4.95 | 0 |
| Effective batch | 8, 16, 32 | 1.09, 1.41, 2.40 | 8 |
| Pooling | mean, attentive statistics | 1.09, 0.45 | mean |

<div align="center">
  <img src="../../assets/infographics/Milestone-4/hyperparameter_sweeps.png" alt="Figure 4: Training EER and validation EER against the value of each hyperparameter. The dashed line marks the value in the final config." width="800">
  <br>
  <em>Figure 4: Training EER (green) and validation EER (red) against the value of each hyperparameter. The dashed line marks the value in the final config.</em>
</div>

The encoder learning rate mattered most, and freezing even the bottom 6 of 24 layers cost about 3 points: the encoder has to be fine-tuned fully. Most other differences were 0.2 to 0.9 points on a validation set where one point is about 40 clips, so each run was compared with its baseline on the same clips with a paired bootstrap, and a change counted only if its whole 95% interval showed an improvement. A head learning rate of 1e-2 and 6 s crops gave small gains that were not adopted (worse on the Indian-language part of `valid`, and about 20% slower, respectively). Attentive pooling gave a clear gain but would have changed the architecture, so it was kept as a finding for later. The encoder learning rate 3e-5 was chosen over 1e-4 because the two were equal within noise and the lower rate is gentler for final runs six times longer than the sweeps.

## Regularization and Augmentation

These runs used the click-free data and were compared with the default config on that data (1.34% validation EER).

| Change | Validation EER | Difference (95% interval) | Adopted |
| --- | ---: | --- | --- |
| Dropout 0.5 (default 0.1) | 0.78% | -0.56 [-0.94, -0.30] | Yes |
| Weight decay 0.1 (default 0.01) | 0.89% | -0.46 [-0.86, -0.13] | Yes |
| Phone-channel augmentation | 0.61% | -0.73 [-1.21, -0.46] | Yes |
| Noise and gain | 1.47% | +0.13, includes 0 | No |
| RawBoost | 1.47% | +0.13, includes 0 | No |
| Speed, pitch and reverberation | 4.58% | +3.24 | No |
| All augmentations together | 20.70% | +19.36 | No |

Dropout narrowed the gap between training and validation EER, which was widest without dropout (0.2% against 1.3%). Only the phone channel helped among the augmentations, and it matches the use case of detecting cloned voices in calls. Heavy augmentation was still improving at epoch 3, so the short sweep protocol penalised it. Removing warmup and clipping also looked better in the sweeps, probably because warmup slows the first epoch; both were kept for the longer final runs, where stability matters more.

## Final Configuration

The final config combines the four clear gains: encoder learning rate 3e-5, dropout 0.5, weight decay 0.1 and phone-channel augmentation on half of the training crops, trained for up to 8 epochs with early stopping after 2 epochs without improvement. It was trained with three seeds to measure training randomness.

| Run | Seed | Epochs | Best epoch | Validation EER | Training time |
| --- | ---: | ---: | ---: | ---: | ---: |
| F-01 | 42 | 5 | 3 | 0.00% | 267 min |
| F-02 | 43 | 4 | 2 | 0.03% | 182 min |
| F-03 | 44 | 6 | 4 | 0.00% | 249 min |

On the Milestone-4 test sample, XLS-R was 12 to 23 EER points better than the best baseline on every hard test set, and models trained without one Indian language reached 2.7 to 3.9% EER on it. The tuning, however, helped less than validation suggested. Validation EER reached 0 for the final runs and could no longer separate settings, while In-the-Wild EER for F-01 rose from 6.7% to 11.0% between epochs 3 and 5: the model kept fitting the sources it knew, and `valid`, which holds only known generators, could not show it.

## Follow-up in Milestone 5: Holm Correction and Seed Spread

The final settings had been chosen from 24 paired-bootstrap comparisons at the 5% level, where about one false positive is expected by chance. A Holm correction (Holm, 1979) reduced the significant comparisons from 18 to 13:

| Adopted setting | Validation EER change (points) | Holm-adjusted p | Still significant |
| --- | --- | ---: | --- |
| XLS-R learning rate 3e-5 | -0.78 [-1.36, -0.53] | 0.02 | Yes |
| Dropout 0.5 | -0.56 [-0.94, -0.30] | 0.02 | Yes |
| Phone-channel augmentation | -0.73 [-1.17, -0.46] | 0.02 | Yes |
| Weight decay 0.1 | -0.46 [-0.86, -0.10] | 0.10 | No |

Weight decay lost significance on `valid`, yet it lowered test EER on In-the-Wild and ASVspoof against its own baseline when the sweep checkpoints were scored on the test sample. The rank correlation between validation and test EER across the click-free sweeps was 0.90 on the phone channel and 0.87 on ASVspoof, but only 0.46 on unseen generators: validation ranks settings well for conditions it resembles and poorly for new generators.

The seed mattered more than most tuning decisions (Figure 5). On the full test sets the three final seeds reached 6.85, 9.73 and 9.80% EER on unseen generators and 5.42, 16.08 and 8.46% on ASVspoof eval. On ASVspoof the range across seeds (10.66 points) was 20 times the width of one run's clip-bootstrap interval, so an interval from a single run understates the real uncertainty. Against the default config, the final config was clearly better only on the phone channel, the condition its augmentation targets; on unseen generators the untuned default (6.85%) was as good as or better than every final seed.

<div align="center">
  <img src="../../assets/infographics/Milestone-5/seed_spread.png" alt="Figure 5: EER of the three final seeds on each full test set, with 95% clip-bootstrap intervals." width="800">
  <br>
  <em>Figure 5: EER of the three final seeds on each full test set, with 95% clip-bootstrap intervals. On ASVspoof the seeds lie far outside each other's intervals.</em>
</div>

## What We Learned

- Multilingual pretraining is what generalises. The baselines did well on known data but fell apart on new generators and real-world audio, where XLS-R stayed far ahead.
- Checking the data for shortcuts is part of the method. Matching sample rate, loudness and silence across sources was planned from the start; the click was found only by a targeted check.
- A validation set that holds only known generators saturates. It ranked settings well for conditions it resembled, poorly for new generators, and gave a decision threshold that did not transfer (analysed in the evaluation chapter).
- Training randomness has to be measured. Several seeds per setting, and a correction for multiple comparisons, change which conclusions can be trusted.

## References

1. Babu, A., Wang, C., Tjandra, A., et al. (2021). _XLS-R: Self-supervised Cross-lingual Speech Representation Learning at Scale_. arXiv. <https://arxiv.org/abs/2111.09296>
2. Holm, S. (1979). _A Simple Sequentially Rejective Multiple Test Procedure_. Scandinavian Journal of Statistics. <https://www.jstor.org/stable/4615733>
3. Javed, T., Bhogale, K. S., Raman, A., et al. (2023). _IndicSUPERB: A Speech Processing Universal Performance Benchmark for Indian Languages_. AAAI 2023. <https://arxiv.org/abs/2208.11761>
4. Jung, J., Heo, H. S., Tak, H., et al. (2022). _AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks_. ICASSP 2022. <https://arxiv.org/abs/2110.01200>
5. Lavrentyeva, G., Novoselov, S., Tseren, A., et al. (2019). _STC Antispoofing Systems for the ASVspoof2019 Challenge_. Interspeech 2019. <https://arxiv.org/abs/1904.05576>
6. Müller, N. M., Czempin, P., Dieckmann, F., et al. (2022). _Does Audio Deepfake Detection Generalize?_. Interspeech 2022. <https://arxiv.org/abs/2203.16263>
7. Sankar, A., Anand, S., Varadhan, P. K., et al. (2024). _IndicVoices-R: Unlocking a Massive Multilingual Multi-speaker Speech Corpus for Scaling Indian TTS_. NeurIPS 2024 Datasets and Benchmarks. <https://arxiv.org/abs/2409.05356>
8. Sharma, D. V., Ekbote, V., & Gupta, A. (2025). _IndicSynth: A Large-Scale Multilingual Synthetic Speech Dataset for Low-Resource Indian Languages_. ACL 2025. <https://aclanthology.org/2025.acl-long.1070>
9. Tak, H., Todisco, M., Wang, X., et al. (2022). _Automatic Speaker Verification Spoofing and Deepfake Detection using wav2vec 2.0 and Data Augmentation_. Odyssey 2022. <https://arxiv.org/abs/2202.12233>
10. Wang, X., Yamagishi, J., Todisco, M., et al. (2020). _ASVspoof 2019: A large-scale public database of synthesized, converted and replayed speech_. Computer Speech & Language, 64. <https://arxiv.org/abs/1911.01601>
