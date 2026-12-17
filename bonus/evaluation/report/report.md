# Recorded-call evaluation

**Baseline started:** 2026-12-17T08:54:03.550308+00:00

**Baseline app revision:** `ea9f7c433f0c8a727218010ffbb9072d3acee31d`

**Models:** `saaras:v4` and `sarvam-105b`. The [baseline metadata](../../.cache/evaluation/2026-12-17-baseline/run.json) and [rerun metadata](../../.cache/evaluation/2026-12-17-timing-fix-rerun/run.json) record the model settings and input hashes.

The baseline supplied 38 results. The app initially rejected the transcripts for English EV-G04 and Tamil EV-G03 because a speaker turn extended past the audio. This report uses the rerun results for those two calls after the app began clipping timestamp overruns of up to 500 ms.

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

![Risk counts](risk-counts.svg)

![Risk outcomes for each matching case](risk-by-case.svg)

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

- Analyzer roles agreed with independent script matching on **40/40** calls.
- The CSV's caller and recipient predictions follow the app analyzer's speaker labels. For voice scoring, mixed-source calls require a separate script-to-speaker match; that match is automated, not a manual audio annotation.
- A call with two voices of the same source can be scored regardless of role order. Uncertain, unavailable, and unscored roles stay separate.
- The [voice-only pilot](../../.cache/evaluation/2026-12-17-voice-trim-pilot/run.json) reused saved diarization for English EV-G03 and Hindi EV-S02. The app sent the first 55 seconds of each caller's non-overlapping speech and kept the original recipient verdicts. The first pass returned HTTP 503 for the English caller and a request failure for the Hindi caller. Both [retries](../../.cache/evaluation/2026-12-17-voice-trim-pilot-retry/run.json) returned HTTP 503, so neither caller received a verdict.
- AI: **30/50 (60.0%)** of planned instances correctly matched; **30/31 (96.8%)** among scored verdicts (including Uncertain).
- Human: **22/30 (73.3%)** of planned instances correctly matched; **22/27 (81.5%)** among scored verdicts (including Uncertain).
- **58/80 speaker instances (72.5%)** returned a verdict: 52 correct, 5 humans labeled Likely AI-Generated, and 1 AI caller labeled Uncertain. The other **22** had no verdict: **16** ended with HTTP 503, and **6** were rejected for exceeding 60 seconds and have yet to be retried.

| Language | Known source | Likely AI-Generated | Likely Real | Uncertain | No verdict | Unscored role |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| English | AI | 2 | 0 | 1 | 2 | 0 |
| English | Human | 4 | 10 | 0 | 1 | 0 |
| Hindi | AI | 2 | 0 | 0 | 3 | 0 |
| Hindi | Human | 1 | 12 | 0 | 2 | 0 |
| Tamil | AI | 13 | 0 | 0 | 7 | 0 |
| Tamil | Human | 0 | 0 | 0 | 0 | 0 |
| Telugu | AI | 13 | 0 | 0 | 7 | 0 |
| Telugu | Human | 0 | 0 | 0 | 0 | 0 |

![Voice verdicts by recorded source](voice-confusion.svg)

Tamil and Telugu were recorded AI–AI. Their results cannot estimate human-voice false positives. Differences by language may also reflect the recording setup. The 40 recordings reuse ten scenarios and do not estimate accuracy on real-world calls.

## Per-call results

See [results.csv](results.csv) for all predictions and errors.

| Language | Case | Clip Duration | Expected Intent | Predicted Intent | Expected Risk | Predicted Risk | Actual Voice Setup | Predicted Caller Voice | Predicted Recipient Voice | Errors |
| --- | --- | ---: | --- | --- | --- | --- | --- | --- | --- | --- |
| English | [EV-S01](../../.cache/evaluation/2026-12-17-baseline/calls/call-21543a38e891.json) | 61.3 s | Scam | Scam | High | High | AI-Human | AI | Human |  |
| English | [EV-S02](../../.cache/evaluation/2026-12-17-baseline/calls/call-f2d3d0ccc30f.json) | 93.2 s | Scam | Scam | High | High | AI-Human |  | Human | Caller voice: HTTP 503 |
| English | [EV-S03](../../.cache/evaluation/2026-12-17-baseline/calls/call-6912b3114a5c.json) | 91.3 s | Scam | Scam | High | High | AI-Human |  | Human | Caller voice: HTTP 503 |
| English | [EV-S04](../../.cache/evaluation/2026-12-17-baseline/calls/call-f35f45d534c7.json) | 79.1 s | Scam | Scam | High | High | Human-Human | AI | Human |  |
| English | [EV-S05](../../.cache/evaluation/2026-12-17-baseline/calls/call-2cdb41513e68.json) | 70.2 s | Scam | Scam | High | High | Human-Human | AI | Human |  |
| English | [EV-G01](../../.cache/evaluation/2026-12-17-baseline/calls/call-cdf430bf7b87.json) | 60.9 s | Genuine | Genuine | Low | Low | AI-Human |  | Human | Caller voice: Uncertain |
| English | [EV-G02](../../.cache/evaluation/2026-12-17-baseline/calls/call-f140f56dc158.json) | 69.6 s | Genuine | Genuine | Low | Low | AI-Human | AI | Human |  |
| English | [EV-G03](../../.cache/evaluation/2026-12-17-voice-trim-pilot-retry/calls/call-955879eaf663.json) | 96.3 s | Genuine | Genuine | Low | Low | Human-Human |  | Human | Caller voice: HTTP 503 |
| English | [EV-G04](../../.cache/evaluation/2026-12-17-timing-fix-rerun/calls/call-d5ee1bd0f9eb.json) | 68.8 s | Genuine | Genuine | Low | Low | Human-Human | AI | Human |  |
| English | [EV-G05](../../.cache/evaluation/2026-12-17-baseline/calls/call-8cd7e6bc6d0c.json) | 64.3 s | Genuine | Genuine | Low | Low | Human-Human | AI | Human |  |
| Hindi | [EV-S01](../../.cache/evaluation/2026-12-17-baseline/calls/call-a72c5476eb6f.json) | 72.5 s | Scam | Scam | High | High | AI-Human | AI | Human |  |
| Hindi | [EV-S02](../../.cache/evaluation/2026-12-17-voice-trim-pilot-retry/calls/call-e128a6bb343e.json) | 108.0 s | Scam | Scam | High | High | AI-Human |  | Human | Caller voice: HTTP 503 |
| Hindi | [EV-S03](../../.cache/evaluation/2026-12-17-baseline/calls/call-306a541abe1c.json) | 93.2 s | Scam | Scam | High | High | AI-Human |  | Human | Caller voice: HTTP 503 |
| Hindi | [EV-S04](../../.cache/evaluation/2026-12-17-baseline/calls/call-a16cda5b5a7b.json) | 78.3 s | Scam | Scam | High | High | Human-Human | Human | Human |  |
| Hindi | [EV-S05](../../.cache/evaluation/2026-12-17-baseline/calls/call-5f977cdb84e5.json) | 84.2 s | Scam | Scam | High | High | Human-Human | Human | Human |  |
| Hindi | [EV-G01](../../.cache/evaluation/2026-12-17-baseline/calls/call-fd26f6a39e0a.json) | 72.0 s | Genuine | Genuine | Low | Low | AI-Human | AI | Human |  |
| Hindi | [EV-G02](../../.cache/evaluation/2026-12-17-baseline/calls/call-16422da16438.json) | 90.0 s | Genuine | Genuine | Low | Low | AI-Human |  | Human | Caller voice: HTTP 503 |
| Hindi | [EV-G03](../../.cache/evaluation/2026-12-17-baseline/calls/call-cc787a7ce4a1.json) | 94.2 s | Genuine | Genuine | Low | Low | Human-Human |  | Human | Caller voice: HTTP 503 |
| Hindi | [EV-G04](../../.cache/evaluation/2026-12-17-baseline/calls/call-4182dbd76471.json) | 92.0 s | Genuine | Genuine | Low | Low | Human-Human |  | Human | Caller voice: HTTP 503 |
| Hindi | [EV-G05](../../.cache/evaluation/2026-12-17-baseline/calls/call-e4e0caaa28da.json) | 71.2 s | Genuine | Genuine | Low | Low | Human-Human | AI | Human |  |
| Tamil | [EV-S01](../../.cache/evaluation/2026-12-17-baseline/calls/call-0dfe4cf5ae5f.json) | 69.3 s | Scam | Scam | High | High | AI-AI | AI | AI |  |
| Tamil | [EV-S02](../../.cache/evaluation/2026-12-17-baseline/calls/call-513fecff82f9.json) | 104.4 s | Scam | Scam | High | High | AI-AI |  | AI | Caller voice: clip 74.7 s exceeds 60 s |
| Tamil | [EV-S03](../../.cache/evaluation/2026-12-17-baseline/calls/call-f798292ec192.json) | 94.5 s | Scam | Scam | High | High | AI-AI |  | AI | Caller voice: clip 65.8 s exceeds 60 s |
| Tamil | [EV-S04](../../.cache/evaluation/2026-12-17-baseline/calls/call-448f3c34fd1c.json) | 91.7 s | Scam | Scam | High | High | AI-AI |  | AI | Caller voice: clip 61.2 s exceeds 60 s |
| Tamil | [EV-S05](../../.cache/evaluation/2026-12-17-baseline/calls/call-02e08fcc2c2b.json) | 87.0 s | Scam | Scam | High | High | AI-AI |  | AI | Caller voice: HTTP 503 |
| Tamil | [EV-G01](../../.cache/evaluation/2026-12-17-baseline/calls/call-2263c9d811e8.json) | 68.9 s | Genuine | Genuine | Low | Low | AI-AI | AI | AI |  |
| Tamil | [EV-G02](../../.cache/evaluation/2026-12-17-baseline/calls/call-3267f9f04eb0.json) | 89.2 s | Genuine | Genuine | Low | Low | AI-AI |  | AI | Caller voice: HTTP 503 |
| Tamil | [EV-G03](../../.cache/evaluation/2026-12-17-timing-fix-rerun/calls/call-64f9225d9c87.json) | 97.5 s | Genuine | Genuine | Low | Low | AI-AI |  | AI | Caller voice: clip 74.4 s exceeds 60 s |
| Tamil | [EV-G04](../../.cache/evaluation/2026-12-17-baseline/calls/call-80535ab94319.json) | 82.4 s | Genuine | Genuine | Low | Low | AI-AI |  | AI | Caller voice: HTTP 503 |
| Tamil | [EV-G05](../../.cache/evaluation/2026-12-17-baseline/calls/call-9fa7c6ce5605.json) | 67.6 s | Genuine | Genuine | Low | Low | AI-AI | AI | AI |  |
| Telugu | [EV-S01](../../.cache/evaluation/2026-12-17-baseline/calls/call-f161a1647a87.json) | 63.0 s | Scam | Scam | High | High | AI-AI | AI | AI |  |
| Telugu | [EV-S02](../../.cache/evaluation/2026-12-17-baseline/calls/call-09ea49341634.json) | 94.8 s | Scam | Scam | High | High | AI-AI |  | AI | Caller voice: clip 68.1 s exceeds 60 s |
| Telugu | [EV-S03](../../.cache/evaluation/2026-12-17-baseline/calls/call-c01d9311dd4f.json) | 85.5 s | Scam | Scam | High | High | AI-AI |  | AI | Caller voice: HTTP 503 |
| Telugu | [EV-S04](../../.cache/evaluation/2026-12-17-baseline/calls/call-386b02c51344.json) | 84.4 s | Scam | Scam | High | High | AI-AI |  | AI | Caller voice: HTTP 503 |
| Telugu | [EV-S05](../../.cache/evaluation/2026-12-17-baseline/calls/call-d1757f55306f.json) | 80.7 s | Scam | Scam | High | High | AI-AI |  | AI | Caller voice: HTTP 503 |
| Telugu | [EV-G01](../../.cache/evaluation/2026-12-17-baseline/calls/call-e7ee0cf300ff.json) | 60.3 s | Genuine | Genuine | Low | Low | AI-AI | AI | AI |  |
| Telugu | [EV-G02](../../.cache/evaluation/2026-12-17-baseline/calls/call-f2026d5b7e0a.json) | 85.8 s | Genuine | Genuine | Low | Low | AI-AI |  | AI | Caller voice: HTTP 503 |
| Telugu | [EV-G03](../../.cache/evaluation/2026-12-17-baseline/calls/call-2d285f87abe1.json) | 91.8 s | Genuine | Genuine | Low | Low | AI-AI |  | AI | Caller voice: clip 69.5 s exceeds 60 s |
| Telugu | [EV-G04](../../.cache/evaluation/2026-12-17-baseline/calls/call-b179cfac53ce.json) | 83.4 s | Genuine | Genuine | Low | Low | AI-AI |  | AI | Caller voice: HTTP 503 |
| Telugu | [EV-G05](../../.cache/evaluation/2026-12-17-baseline/calls/call-2dcff9bb9294.json) | 63.3 s | Genuine | Genuine | Low | Low | AI-AI | AI | AI |  |
