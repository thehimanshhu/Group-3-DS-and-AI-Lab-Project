# Evaluation and Analysis

## Overview

Milestone 5 evaluated the models trained in Milestone 4 on the full test sets, about 25 times more clips than the Milestone-4 sample, and analysed where and why they fail. No model was retrained or changed; every number comes from scoring saved checkpoints. Against the four targets set in Milestone 1, the final model meets three: in-domain EER below 5%, unseen-generator and phone-channel EER below 15%, and a lower EER than both baselines on every test set. It misses the fourth, an ASVspoof 2019 LA EER of 2% or below (best seed 5.42%).

## Test Sets

The five test sets were fixed in Milestone 4 and used unchanged. Together they hold 118,295 clips; a further 3,952 validation clips are used only to set each model's decision threshold.

| Test set | What it measures | Real | Fake | Total |
| --- | --- | ---: | ---: | ---: |
| In-domain | New speakers, known generators (Kathbath real, IndicSynth fakes) | 3,000 | 3,000 | 6,000 |
| Unseen generators | Indic Parler-TTS, IndicF5 and MMS-TTS, never used in training | 2,160 | 6,479 | 8,639 |
| Phone channel | In-domain clips through a simulated phone channel | 3,000 | 3,000 | 6,000 |
| In-the-Wild | Real-world English recordings of 54 public figures (Müller et al., 2022) | 18,822 | 11,244 | 30,066 |
| ASVspoof eval | ASVspoof 2019 LA attacks A07 to A19, none seen in training (Wang et al., 2020) | 6,925 | 60,665 | 67,590 |

Each test set answers one question from Milestone 1. All leakage checks on the full sets are 0. Every clip went through the same preprocessing as the training data. Each clip is scored as the mean `p_fake` over 4 s windows taken every 2 s.

## Metrics

EER is the headline metric. It is the error rate at the threshold where the share of fakes accepted equals the share of real clips rejected. It needs no chosen threshold, it is not distorted by the class imbalance of In-the-Wild and ASVspoof, and it is the standard measure in anti-spoofing work, so our results can be compared with published ones. ROC AUC and PR AUC describe how well the scores rank fakes above real clips. Accuracy, precision, recall and F1 describe what a deployed detector does at one fixed threshold; Milestone 5 used each model's EER threshold on `valid`. Missed fakes at 1% and 5% false alarms describe operating points a service would use. ECE measures whether `p_fake` can be read as a probability. Differences between models were tested with paired bootstrap intervals over clips.

## Results Across Models

The threshold-free metrics compare models fairly, because they do not depend on where any threshold sits:

| Model | In-domain | Unseen generators | Phone channel | In-the-Wild | ASVspoof eval |
| --- | ---: | ---: | ---: | ---: | ---: |
| F-01 (final, seed 42) | 0.02 [0.00, 0.12] | 6.85 [6.27, 7.51] | 0.03 [0.00, 0.17] | 6.91 [6.56, 7.25] | 5.42 [5.26, 5.67] |
| F-02 (final, seed 43) | 0.02 [0.00, 0.10] | 9.73 [9.02, 10.39] | 0.03 [0.00, 0.13] | 9.36 [8.97, 9.68] | 16.08 [15.74, 16.44] |
| F-03 (final, seed 44) | 0.00 [0.00, 0.00] | 9.80 [9.05, 10.50] | 0.08 [0.00, 0.13] | 9.55 [9.17, 9.93] | 8.46 [8.26, 8.74] |
| D-01 (default config) | 0.05 [0.00, 0.17] | 6.85 [6.24, 7.43] | 0.55 [0.37, 0.85] | 9.79 [9.44, 10.19] | 10.20 [9.59, 10.42] |
| A-02 (AASIST-L) | 5.97 [5.50, 6.67] | 21.44 [20.44, 22.49] | 13.77 [12.88, 14.62] | 19.35 [18.88, 19.85] | 30.12 [29.65, 30.60] |
| A-01 (LFCC-LCNN) | 1.23 [0.98, 1.57] | 29.10 [28.00, 30.09] | 43.17 [42.50, 43.85] | 83.62 [83.20, 84.06] | 29.34 [28.91, 29.73] |

EER in %, with 95% bootstrap intervals over clips. ROC AUC of F-01 is 0.972 on unseen generators, 0.978 on In-the-Wild and 0.984 on ASVspoof; the full table with PR AUC is in `docs/technical_doc.md`, Section 5.

<div align="center">
  <img src="../../assets/infographics/Milestone-5/roc_det.png" alt="Figure 1: ROC (top) and DET (bottom) curves of all six models on each full test set." width="800">
  <br>
  <em>Figure 1: ROC (top) and DET (bottom) curves of all six models on each full test set. The DET axes are normal deviates, so differences at low error rates are visible.</em>
</div>

XLS-R is 12 to 77 points of EER ahead of the two baselines on every hard test set. In-domain, where every model sees generators it was trained on, the gap is small: LFCC-LCNN reaches 1.23%. The baselines learn the sources they are trained on and fail outside them. LFCC-LCNN is inverted on In-the-Wild (ROC AUC 0.131): its features separate the training sources in a direction that is reversed on real-world recordings. The full-set EERs are within about one point of the Milestone-4 sample for every model, so the Milestone-4 conclusions hold.

Models trained without one Indian language reached 3.60% (Hindi), 3.64% (Tamil) and 5.64% (Telugu) EER on that language, close to the 3.75 to 4.77% of the default model that saw all three. XLS-R's multilingual pretraining carries over between these languages.

## Seeds and Configurations

The three final seeds share one config, yet their EER on ASVspoof ranges from 5.42% to 16.08%. That spread (10.66 points) is 20 times the width of one run's bootstrap interval, so a single run's interval understates how uncertain a result is. Against the default config, the final config is clearly better only on the phone channel, the condition its augmentation was added for. On unseen generators the default (6.85%) is as good as or better than every final seed. A Holm correction of the 24 validation comparisons behind the final settings left 3 of the 4 adopted settings significant (weight decay 0.1 dropped out), and validation EER ranked settings well for conditions it resembles (rank correlation 0.90 with phone-channel test EER) and poorly for unseen generators (0.46). The chapter "Model Development and Hyperparameter Tuning" shows these results in detail.

## The Threshold Does Not Transfer

The main finding of Milestone 5 is a gap between ranking and deciding. At its `valid` threshold (`p_fake` at least 0.994), F-01 misses 66.8% of unseen-generator fakes, 24.5% of In-the-Wild fakes and 18.8% of ASVspoof fakes, while it flags at most 0.5% of real clips. Its ROC AUC on the same clips is 0.97 to 0.98.

<div align="center">
  <img src="../../assets/infographics/Milestone-5/score_distributions.png" alt="Figure 2: F-01 score distributions per test set, with the valid threshold and each test set's own EER threshold." width="800">
  <br>
  <em>Figure 2: F-01 score distributions per test set (log scale), with the `valid` threshold (dashed) and each test set's own EER threshold (dotted).</em>
</div>

`valid` holds only generators seen in training, and the model separates them almost perfectly, so the EER point on `valid` sits at the very top of the score range. Fakes from new generators score lower: mostly still above the real clips, which keeps the AUC high, but below 0.994. Set on the test data to flag 5% of real clips, F-01 misses only 8.2% of unseen-generator fakes, 8.1% of In-the-Wild fakes and 5.7% of ASVspoof fakes. The models rank new fakes well; the errors come from where the threshold sits.

This also means the threshold-dependent metrics in Milestone 5 cannot be compared across models. Each model's `valid` threshold falls somewhere in a wide empty gap between real and fake scores: 0.994 for F-01, 0.959 for F-03, but 0.018 for F-02. F-01's F1 on unseen generators (0.50) is lower than AASIST-L's (0.76) although AASIST-L ranks much worse, only because AASIST-L's threshold happens to sit in a better place. These metrics describe one model at one operating point. Milestone 6 revisits how the threshold is chosen.

## Calibration

`p_fake` is not a usable confidence on new data. F-01's expected calibration error on unseen generators is 37.8 points. Platt scaling fitted on `valid` makes it worse (43.8), and temperature scaling on `valid` (Guo et al., 2017) leaves it unchanged (37.6), because `valid` is separated almost perfectly and the fit only sharpens the scores. Platt scaling fitted on 10% of the target test set cuts the error to 2.9 points and raises accuracy on unseen generators from 49.8% to 92.9%. A small labelled sample from the target data fixes most of the decision problem; `valid` is no substitute.

<div align="center">
  <img src="../../assets/infographics/Milestone-5/reliability.png" alt="Figure 3: F-01 reliability diagrams per test set, raw and after Platt scaling on 10% of the target test set." width="800">
  <br>
  <em>Figure 3: F-01 reliability diagrams, raw (blue) and after Platt scaling on 10% of each test set (orange). The diagonal is perfect calibration.</em>
</div>

## Where the Errors Are

| Error pattern | Evidence |
| --- | --- |
| IndicF5 is the hardest generator | EER 15.60% for F-01, 12.11 to 15.90% for every XLS-R model, 34.42% for AASIST-L; against 3.06% (Parler) and 3.59% (MMS-TTS) for F-01 |
| MMS-TTS in Telugu is missed at the threshold | F-01 catches 6.7% of these fakes although its EER on them is 5.0%: a threshold problem, not a ranking problem |
| Two ASVspoof attacks dominate | A10 (19.67%) and A11 (12.51%) for F-01; both are Tacotron-style neural TTS systems. A16 and A19, the same systems as training attacks A04 and A06, are below 1% |
| Short clips | On In-the-Wild, F-01's EER is 15.0% for clips of 1 to 2 s, 9.0% for 2 to 3 s and about 3% for 4 to 10 s |
| Old archival recordings in In-the-Wild | Per-speaker EER has a median of 3.6% and ranges from 0.0% to 18.0%; the worst speakers are mostly heard in noisy, band-limited archival audio. Speaker and recording condition cannot be separated |

IndicF5 clones a real speaker from a reference recording, which is the threat the project is about, and it stays the weak point from Milestone 3 to Milestone 5. A listening review of six confident mistakes found no common location in their saliency maps; the audible cues noted (synthetic-sounding segments, robotic prosody, room reverberation) are one listener's hypotheses, not a perceptual study.

## Onset Check

Milestone 4's saliency view showed the model reacting to the first second of a real clip, and the start of a clip had already given the label away once (the click). All three final seeds were rescored with the first second cut. Real-clip scores barely moved (mean change at most 0.007), and on the Indian-language sets at most 0.2% of decisions changed. Where EER rose, it was on short English clips, where one second is a large share of the speech, and mainly because fake clips lost evidence. No onset shortcut remains.

## What the Evaluation Shows

| Good | Poor |
| --- | --- |
| Known generators on new speakers in all three Indian languages (EER at most 0.2%) | Fakes from new voice-cloning generators, IndicF5 above all |
| Phone-channel audio (EER at most 0.1%) | The ASVspoof attacks A10 and A11 |
| Languages left out of training (3.6 to 5.6%) | Clips under 2 s |
| Ranking on every hard set (ROC AUC 0.96 to 0.98) | The decision threshold and the confidence on any new source |
| Very few false alarms at the `valid` threshold | Results that depend strongly on the training seed |

The ASVspoof target of 2% came from published systems trained on the full ASVspoof training set (Tak et al., 2022). Our model saw 5,160 ASVspoof training clips among about 29,000 mostly Indian-language clips, and none of the 13 evaluation attacks.

The limitations follow from the data. The validation set holds only known generators, so thresholds, calibration and setting choices do not transfer to new ones. Only the final config was trained with several seeds. The sweeps were scored on a test sample of about 1,000 clips per set, so their test differences show direction, not exact values. Audio is evaluated after loudness normalisation, so original loudness and noise cannot be studied. And the model judges only real against fake: a score is not proof that a recording is fake.

The fixed-threshold results above depend on how the threshold is chosen. Because `valid` contains only known generators, its threshold is not a good operating point for new sources. Milestone 6 revisits how the threshold is chosen.

## References

1. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). _On Calibration of Modern Neural Networks_. ICML 2017. <https://arxiv.org/abs/1706.04599>
2. Müller, N. M., Czempin, P., Dieckmann, F., et al. (2022). _Does Audio Deepfake Detection Generalize?_. Interspeech 2022. <https://arxiv.org/abs/2203.16263>
3. Tak, H., Todisco, M., Wang, X., et al. (2022). _Automatic Speaker Verification Spoofing and Deepfake Detection using wav2vec 2.0 and Data Augmentation_. Odyssey 2022. <https://arxiv.org/abs/2202.12233>
4. Wang, X., Yamagishi, J., Todisco, M., et al. (2020). _ASVspoof 2019: A large-scale public database of synthesized, converted and replayed speech_. Computer Speech & Language, 64. <https://arxiv.org/abs/1911.01601>
