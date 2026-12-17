# Recorded-call evaluation

**Baseline started:** 2026-12-17T08:54:03.550308+00:00

**Baseline app revision:** `ea9f7c433f0c8a727218010ffbb9072d3acee31d`

**Models:** `saaras:v4` and `sarvam-105b`. The [baseline metadata](../../.cache/evaluation/2026-12-17-baseline/run.json) and [rerun metadata](../../.cache/evaluation/2026-12-17-timing-fix-rerun/run.json) record the model settings and input hashes.

The baseline supplied 38 risk results. The app initially rejected the transcripts for English EV-G04 and Tamil EV-G03 because a speaker turn extended past the audio. This report uses the rerun risk results for those two calls after the app began clipping timestamp overruns of up to 500 ms.

- Returned a risk rating: **40/40**. Failed: **0**; pending: **0**.
- Correct out of planned: **40/40 (100.0%)**. Correct among returned ratings: **40/40 (100.0%)**.
- High on scam: **20/20 (100.0%)**; High on genuine: **0/20 (0.0%)**; Low on scam: **0**; Medium (inconclusive): **0**.
- Scam calls among High alerts: **20/20 (100.0%)**.
- Local Sarvam spend reservation: **₹54.80** for the baseline and **₹2.79** for the two-call rerun. Including diagnostic attempts, the cumulative estimate was **₹60.80** against the ₹90 cap.

## Scam risk

High on scam and Low on genuine count as correct. Failed and pending calls remain visible in the planned denominator.

| Language | Expected | Low | Medium | High | Failed | Pending |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| All | scam | 0 | 0 | 20 | 0 | 0 |
| All | genuine | 20 | 0 | 0 | 0 | 0 |
| English | scam | 0 | 0 | 5 | 0 | 0 |
| English | genuine | 5 | 0 | 0 | 0 | 0 |
| Hindi | scam | 0 | 0 | 5 | 0 | 0 |
| Hindi | genuine | 5 | 0 | 0 | 0 | 0 |
| Tamil | scam | 0 | 0 | 5 | 0 | 0 |
| Tamil | genuine | 5 | 0 | 0 | 0 | 0 |
| Telugu | scam | 0 | 0 | 5 | 0 | 0 |
| Telugu | genuine | 5 | 0 | 0 | 0 | 0 |

English EV-G04 and Tamil EV-G03 both received the expected Low rating on rerun.

![Risk counts](imgs/risk-counts.svg)

![Risk outcomes for each matching case](imgs/risk-by-case.svg)

## Evidence

- **72 accepted** and **19 rejected** evidence items.
- **20/20** scripted scam calls had at least one verified quote. **0** High judgments became Medium because none passed verification.
- Verification checks exact wording, speaker ID, and turn timestamps against the transcript. It does not establish that the quote supports the scam indicator or that the transcript is accurate.
- Evidence relevance was not systematically or independently verified. The examples below are a transcript-level spot check. Tamil and Telugu evidence was scored for exact matching only.

| Language | Accepted | Rejected |
| --- | ---: | ---: |
| English | 21 | 3 |
| Hindi | 23 | 4 |
| Tamil | 14 | 6 |
| Telugu | 14 | 6 |

[English EV-S01](../../.cache/evaluation/2026-12-17-baseline/calls/call-21543a38e891.json) illustrates useful evidence: the caller requested the six-digit code, pressed the recipient to act, and discouraged calling the bank directly. Two other cases show where exact verification falls short. In [English EV-S04](../../.cache/evaluation/2026-12-17-baseline/calls/call-f35f45d534c7.json), the recipient offered to read a card number, but that offer was cited as a credential request. In [Hindi EV-S02](../../.cache/evaluation/2026-12-17-baseline/calls/call-e128a6bb343e.json), a line about collecting an engineer's fee was tagged as discouraging verification. Both calls still received the expected High rating.

## Voice detection

The [full voice-only rerun](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/run.json) reused saved diarization for all 40 calls and attempted all 80 speaker clips. Combined speech of 30 seconds or longer was trimmed to the first 25 seconds. Shorter clips were sent unchanged. The previous results combine the baseline, timing-fix rerun, and two-call 55-second pilot.

| Measure | Previous report | 30 s → 25 s rerun |
| --- | ---: | ---: |
| Returned a verdict (including Uncertain) | 58/80 (72.5%) | 80/80 (100.0%) |
| No verdict | 22/80 (27.5%) | 0/80 (0.0%) |
| HTTP 503 | 16 | 0 |
| Length rejection | 6 | 0 |
| Correct label among all speakers | 52/80 (65.0%) | 72/80 (90.0%) |
| Correct label among returned verdicts | 52/58 (89.7%) | 72/80 (90.0%) |

| Combined speech before trimming | Previous verdict coverage | Rerun verdict coverage |
| --- | ---: | ---: |
| 30 s or longer | 16/38 (42.1%) | 38/38 (100.0%) |
| Below 30 s | 42/42 (100.0%) | 42/42 (100.0%) |

All **22** previously unavailable speakers received a verdict, and every previously scored speaker received one again. The hosted runs took place at different times, so the comparison does not isolate the effect of trimming.

Of the 80 rerun verdicts, 72 matched the known voice source. The detector labeled six human speakers as Likely AI-Generated and two AI speakers as Uncertain.

- Analyzer roles agreed with automated script matching on **40/40** calls. The CSV's caller and recipient predictions follow the analyzer's speaker labels.
- AI: **48/50 (96.0%)** of planned instances correctly matched; **48/50 (96.0%)** among returned verdicts.
- Human: **24/30 (80.0%)** of planned instances correctly matched; **24/30 (80.0%)** among returned verdicts.

| Language | Known source | Likely AI-Generated | Likely Real | Uncertain | No verdict | Unscored role |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| English | AI | 4 | 0 | 1 | 0 | 0 |
| English | Human | 4 | 11 | 0 | 0 | 0 |
| Hindi | AI | 4 | 0 | 1 | 0 | 0 |
| Hindi | Human | 2 | 13 | 0 | 0 | 0 |
| Tamil | AI | 20 | 0 | 0 | 0 | 0 |
| Tamil | Human | 0 | 0 | 0 | 0 | 0 |
| Telugu | AI | 20 | 0 | 0 | 0 | 0 |
| Telugu | Human | 0 | 0 | 0 | 0 | 0 |

![Voice verdicts by recorded source](imgs/voice-confusion.svg)

Tamil and Telugu were recorded AI–AI. Their results cannot estimate human-voice false positives. Differences by language may also reflect the recording setup. The 40 recordings reuse ten scenarios and do not estimate accuracy on real-world calls.

## Per-call results

See [results.csv](results.csv) for all predictions and errors.

| Language | Case | Clip Duration | Expected Intent | Predicted Intent | Expected Risk | Predicted Risk | Actual Voice Setup | Predicted Caller Voice | Predicted Recipient Voice | Errors |
| --- | --- | ---: | --- | --- | --- | --- | --- | --- | --- | --- |
| English | [EV-S01](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-21543a38e891.json) | 61.3 s | Scam | Scam | High | High | AI-Human | AI | Human |  |
| English | [EV-S02](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-f2d3d0ccc30f.json) | 93.2 s | Scam | Scam | High | High | AI-Human | AI | Human |  |
| English | [EV-S03](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-6912b3114a5c.json) | 91.3 s | Scam | Scam | High | High | AI-Human | AI | Human |  |
| English | [EV-S04](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-f35f45d534c7.json) | 79.1 s | Scam | Scam | High | High | Human-Human | AI | Human |  |
| English | [EV-S05](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-2cdb41513e68.json) | 70.2 s | Scam | Scam | High | High | Human-Human | AI | Human |  |
| English | [EV-G01](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-cdf430bf7b87.json) | 60.9 s | Genuine | Genuine | Low | Low | AI-Human |  | Human | Caller voice: Uncertain |
| English | [EV-G02](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-f140f56dc158.json) | 69.6 s | Genuine | Genuine | Low | Low | AI-Human | AI | Human |  |
| English | [EV-G03](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-955879eaf663.json) | 96.3 s | Genuine | Genuine | Low | Low | Human-Human | Human | Human |  |
| English | [EV-G04](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-d5ee1bd0f9eb.json) | 68.8 s | Genuine | Genuine | Low | Low | Human-Human | AI | Human |  |
| English | [EV-G05](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-8cd7e6bc6d0c.json) | 64.3 s | Genuine | Genuine | Low | Low | Human-Human | AI | Human |  |
| Hindi | [EV-S01](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-a72c5476eb6f.json) | 72.5 s | Scam | Scam | High | High | AI-Human | AI | Human |  |
| Hindi | [EV-S02](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-e128a6bb343e.json) | 108.0 s | Scam | Scam | High | High | AI-Human | AI | Human |  |
| Hindi | [EV-S03](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-306a541abe1c.json) | 93.2 s | Scam | Scam | High | High | AI-Human | AI | Human |  |
| Hindi | [EV-S04](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-a16cda5b5a7b.json) | 78.3 s | Scam | Scam | High | High | Human-Human | Human | Human |  |
| Hindi | [EV-S05](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-5f977cdb84e5.json) | 84.2 s | Scam | Scam | High | High | Human-Human | Human | Human |  |
| Hindi | [EV-G01](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-fd26f6a39e0a.json) | 72.0 s | Genuine | Genuine | Low | Low | AI-Human | AI | Human |  |
| Hindi | [EV-G02](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-16422da16438.json) | 90.0 s | Genuine | Genuine | Low | Low | AI-Human |  | Human | Caller voice: Uncertain |
| Hindi | [EV-G03](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-cc787a7ce4a1.json) | 94.2 s | Genuine | Genuine | Low | Low | Human-Human | AI | Human |  |
| Hindi | [EV-G04](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-4182dbd76471.json) | 92.0 s | Genuine | Genuine | Low | Low | Human-Human | Human | Human |  |
| Hindi | [EV-G05](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-e4e0caaa28da.json) | 71.2 s | Genuine | Genuine | Low | Low | Human-Human | AI | Human |  |
| Tamil | [EV-S01](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-0dfe4cf5ae5f.json) | 69.3 s | Scam | Scam | High | High | AI-AI | AI | AI |  |
| Tamil | [EV-S02](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-513fecff82f9.json) | 104.4 s | Scam | Scam | High | High | AI-AI | AI | AI |  |
| Tamil | [EV-S03](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-f798292ec192.json) | 94.5 s | Scam | Scam | High | High | AI-AI | AI | AI |  |
| Tamil | [EV-S04](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-448f3c34fd1c.json) | 91.7 s | Scam | Scam | High | High | AI-AI | AI | AI |  |
| Tamil | [EV-S05](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-02e08fcc2c2b.json) | 87.0 s | Scam | Scam | High | High | AI-AI | AI | AI |  |
| Tamil | [EV-G01](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-2263c9d811e8.json) | 68.9 s | Genuine | Genuine | Low | Low | AI-AI | AI | AI |  |
| Tamil | [EV-G02](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-3267f9f04eb0.json) | 89.2 s | Genuine | Genuine | Low | Low | AI-AI | AI | AI |  |
| Tamil | [EV-G03](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-64f9225d9c87.json) | 97.5 s | Genuine | Genuine | Low | Low | AI-AI | AI | AI |  |
| Tamil | [EV-G04](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-80535ab94319.json) | 82.4 s | Genuine | Genuine | Low | Low | AI-AI | AI | AI |  |
| Tamil | [EV-G05](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-9fa7c6ce5605.json) | 67.6 s | Genuine | Genuine | Low | Low | AI-AI | AI | AI |  |
| Telugu | [EV-S01](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-f161a1647a87.json) | 63.0 s | Scam | Scam | High | High | AI-AI | AI | AI |  |
| Telugu | [EV-S02](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-09ea49341634.json) | 94.8 s | Scam | Scam | High | High | AI-AI | AI | AI |  |
| Telugu | [EV-S03](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-c01d9311dd4f.json) | 85.5 s | Scam | Scam | High | High | AI-AI | AI | AI |  |
| Telugu | [EV-S04](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-386b02c51344.json) | 84.4 s | Scam | Scam | High | High | AI-AI | AI | AI |  |
| Telugu | [EV-S05](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-d1757f55306f.json) | 80.7 s | Scam | Scam | High | High | AI-AI | AI | AI |  |
| Telugu | [EV-G01](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-e7ee0cf300ff.json) | 60.3 s | Genuine | Genuine | Low | Low | AI-AI | AI | AI |  |
| Telugu | [EV-G02](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-f2026d5b7e0a.json) | 85.8 s | Genuine | Genuine | Low | Low | AI-AI | AI | AI |  |
| Telugu | [EV-G03](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-2d285f87abe1.json) | 91.8 s | Genuine | Genuine | Low | Low | AI-AI | AI | AI |  |
| Telugu | [EV-G04](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-b179cfac53ce.json) | 83.4 s | Genuine | Genuine | Low | Low | AI-AI | AI | AI |  |
| Telugu | [EV-G05](../../.cache/evaluation/2026-12-17-voice-trim-25s-full/calls/call-2dcff9bb9294.json) | 63.3 s | Genuine | Genuine | Low | Low | AI-AI | AI | AI |  |
