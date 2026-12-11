# Detector user guide

Open the [Deepfake Voice Detector](https://deepfake-voice-detector-360982786159.asia-south1.run.app) in a browser. You do not need an account. The first visit after the service has been idle can take about a minute.

## Watch the demo

A 2 minute 20 second screencast of the live app: scoring a sample clip, checking an uploaded recording, and showing its saliency plot.

[Watch the demo (MP4, 2 min 20 s)](../assets/screencasts/gradio_app.mp4): the Examples tab, the Check a clip tab and the saliency plot.

## Try a sample clip

1. Open **Examples**.
2. Select **Fake, IndicF5 voice clone, Hindi**. The app loads the clip and checks it in the same tab.
3. Look for **Likely AI-generated** and a `p_fake` score around `0.982`. You can also play the clip in the audio player.

![Examples tab showing the Hindi IndicF5 sample and its Likely AI-generated verdict](images/detector-example.png)

The [sample list](../app/examples/README.md) gives each clip's source, true label, and expected verdict.

## Check a recording

1. Open **Check a clip**. Under **Recording**, upload a WAV, MP3, M4A, or OGG file, or use the microphone option to record. Allow microphone access if your browser asks for it.
2. Use a clip between **2 and 60 seconds** long. The detector handles speech in English, Hindi, Tamil, and Telugu.
3. Select **Check**. Read the verdict and `p_fake` below the buttons. The **Details** panel lists the model, threshold, and processing time.
4. Select **Show saliency** to display the waveform and saliency plot. This takes longer than **Check**.

To reproduce this result, upload the [Hindi IndicF5 sample](../app/examples/fake_indicf5_hi.wav).

![Check a clip tab showing the uploaded recording, its verdict, and a waveform with orange saliency peaks](images/detector-saliency.png)

The grey line is the waveform after the app trims and prepares the audio. The orange peaks show where the model's score is most sensitive to changes in the audio. A peak does not show that part of the recording is fake.

## Read the verdict

`p_fake` is the model's score for AI-generated speech, on a scale from 0 to 1. A larger score means the model found more evidence of AI generation. The app uses these bands:

| Verdict | `p_fake` |
| --- | --- |
| Likely real | Below `0.00094` |
| Uncertain | At least `0.00094` and below `0.00346` |
| Likely AI-generated | At least `0.00346` |

The app also shows `0.00106`, the binary threshold used to report evaluation results. It sits inside the uncertain band, so a clip can cross that threshold and still display **Uncertain**.

Treat the verdict as one clue. **Fake, IndicF5 voice clone, Tamil** is a known synthetic clip that the detector labels **Likely real**. The detector can also flag real recordings. It does not identify the speaker or determine whether a call is a scam. See the app's **About** tab for results on the test sets.

## Test in Telegram

Open [@DSAIGroup3VoiceBot](https://t.me/DSAIGroup3VoiceBot) or scan the QR code below.

![Telegram test flow showing how to submit a 2 to 60 second clip, read the verdict, and view the saliency chart](images/telegram-test-flow.png)

## If a clip is rejected

- **Clip too short or too long:** record again or select an excerpt between 2 and 60 seconds.
- **Not enough speech:** use a clip with at least one second of speech after silence is removed.
- **Daily limit reached or service unavailable:** see the [local run instructions](../README.md#deployment-and-quick-start).

For programmatic access, see the [live API docs](https://deepfake-voice-detector-360982786159.asia-south1.run.app/api/docs) and the [repository API reference](api_doc.md). The [Telegram webhook](api_doc.md#telegram-webhook-post-telegramwebhook) only handles clips after the team configures a bot for the deployment.
