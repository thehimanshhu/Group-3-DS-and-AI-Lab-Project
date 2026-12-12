# V1 implementation plan: multilingual scam call review

**Status:** Implemented and checked with mocked providers. Live provider validation requires separate approval.

## Release scope

| Call type | Supported recordings |
| --- | --- |
| One language | English, Hindi, Tamil, or Telugu |
| Two languages | English–Hindi, English–Tamil, or English–Telugu |

Keep the current two-person WAV/MP3 upload flow and five-minute limit. Users upload a recording without selecting a language. A speaker can switch languages mid-sentence and keep the same speaker label. Show transcripts and evidence in the languages spoken, with the English interface and risk explanation. Switches between two Indic languages without English are outside v1.

Use **Saaras V4 Batch** (`saaras:v4`) for transcription and **Sarvam-105B** (`sarvam-105b`) for scam analysis. Keep the eight scam indicators and drop keyword checks and their risk floor for every call. Keep exact evidence validation and the existing inconclusive outcome when the model flags a call but none of its evidence can be verified. The optional per-speaker AI voice check stays separate from the scam rating.

## Implementation order

1. **Scam analysis first.** In [`analysis.py`](../src/scam_call_analysis/analysis.py), connect to Sarvam-105B using strict JSON output. Ask it to assess the transcript directly and quote the original text. Retain role validation and verify each evidence item against the exact speaker, contiguous quote, and full turn boundaries. Remove the English keyword scan and rule-based escalation. In [`schemas.py`](../src/scam_call_analysis/schemas.py), keep saved analyses with a legacy `rules` block readable, and omit that block from new CLI output. Validate this stage on labelled transcripts independently of transcription.
2. **Replace transcription.** In [`transcription.py`](../src/scam_call_analysis/transcription.py), use Saaras V4 Batch with automatic language detection, `codemix` output, and diarization for two speakers. Convert the returned speaker segments into the existing turn format in milliseconds. Use the recording's duration, including trailing silence. Mark segments whose timestamps overlap another speaker's segments so the voice check can skip them. Treat Sarvam's reported language as predominant, so it cannot imply that a recording was monolingual. Extend the transcript schema while keeping existing English transcript JSON usable. Bound job polling and report missing speaker labels or invalid timestamps as transcription errors.
3. **Wire the shared pipeline into the app and CLI.** Update [`app.py`](../src/scam_call_analysis/app.py), [`config.py`](../src/scam_call_analysis/config.py), and the [`scripts/`](../scripts/) entry points to use the new providers and one `SARVAM_API_KEY`. Keep upload, playback, reset, and voice-check behavior. Keep transcription and analysis caches separate from entries made by the previous providers. Update the upload copy, privacy note, [README](../README.md), and [deployment configuration](../../render.yaml) to reflect the new service and key. Configure the live deployment only after the local checks pass and deployment is approved.

## Verification before release

- **Offline:** Run `uv run --locked pytest -q` from `bonus/` with mocked providers. Cover old English JSON, mixed-language text and quotes, speaker labels, timestamp conversion, provider failures, and cache hits. Check that an English keyword match no longer raises the model's rating and that invalid quotes or timestamps still fail evidence validation.
- **Scam analysis first:** With approval for hosted calls, run Sarvam-105B on a labelled scam transcript and a genuine transcript for each of the seven call types. Include genuine warnings such as “we will never ask for your OTP.” Record missed scams, genuine calls flagged, caller/recipient attribution, and evidence that matches the labelled speaker turn. Treat this small set as a smoke test.
- **Audio end to end:** Use one synthetic two-person scam recording per call type. Include 8 kHz phone audio, a sample with overlapping speech, and a mid-sentence switch in each mixed-language case. Check that the two speaker labels stay consistent, the transcript preserves the switch, an evidence click seeks to the correct turn, and the optional voice check combines only that speaker's non-overlapping turns.

## Before coding and live validation

1. **Before coding:** Review this plan and approve it. Flag any external tool that reads the CLI's current `rules` field so we can account for it before changing the output. Offline implementation and mocked tests need no API key or recordings from you.
2. **Before live validation:** Create a key in the [Sarvam dashboard](https://indus.sarvam.ai/key-management?ref=docs) if needed and put it in the Git-ignored `bonus/.env` as `SARVAM_API_KEY`. Confirm that we may send synthetic transcripts and recordings to the hosted providers and approve a spend limit for the checks. We can prepare synthetic fixtures; you only need to supply examples if you want specific calls included.

Provider references: [Saaras V4](https://docs.sarvam.ai/api/api-guides-tutorials/models/saaras), [Batch transcription and diarization](https://docs.sarvam.ai/api/api-guides-tutorials/speech-to-text/batch-api), [Sarvam-105B](https://docs.sarvam.ai/api/token-factory/models/sarvam-105b), and [structured output](https://docs.sarvam.ai/api/token-factory/chat-completions#structured-outputs-json).
