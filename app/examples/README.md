# Example clips

Six short clips for trying the app. They are test clips of the project (`test_unseen_gen`), already preprocessed
(16 kHz mono 16-bit WAV, trimmed, -20 dBFS). They were drawn with a fixed seed (6) from clips of 4 to 8 s in
each group, not picked by score. None was used for training or validation. Three of them
(`real_kathbath_hi`, `fake_mms_hi`, `fake_parler_te`) lie in the development half that the Milestone-6 deployment
threshold was chosen on; the other three are in the held-out half.

| File | Label | Source | Language | Length | Clip id | Licence |
| --- | --- | --- | --- | ---: | --- | --- |
| `real_kathbath_hi.wav` | real | Kathbath (AI4Bharat), read speech | Hindi | 5.7 s | `kathbath_hi_844424930325473-497-f` | CC BY 4.0 |
| `real_kathbath_te.wav` | real | Kathbath (AI4Bharat), read speech | Telugu | 6.9 s | `kathbath_te_844424931241467-860-f` | CC BY 4.0 |
| `fake_mms_hi.wav` | fake | Our generated set, MMS-TTS | Hindi | 5.8 s | `hi_0716_mms-tts` | CC BY-NC 4.0 (MMS-TTS terms) |
| `fake_parler_te.wav` | fake | Our generated set, Indic Parler-TTS (voice "Prakash") | Telugu | 5.9 s | `te_0537_indic-parler-tts` | CC BY-NC 4.0 (our set); generator Apache 2.0 |
| `fake_indicf5_hi.wav` | fake | Our generated set, IndicF5 cloning an IndicVoices-R speaker | Hindi | 4.5 s | `hi_0280_indicf5` | CC BY-NC 4.0 (our set); generator MIT, reference voice from IndicVoices-R (CC BY 4.0) |
| `fake_indicf5_ta.wav` | fake | Our generated set, IndicF5 cloning an IndicVoices-R speaker | Tamil | 5.3 s | `ta_0631_indicf5` | CC BY-NC 4.0 (our set); generator MIT, reference voice from IndicVoices-R (CC BY 4.0) |

Academic, non-commercial use only. No Kathbath voice was cloned; the IndicF5 reference voices come from
IndicVoices-R, which is released for training speech synthesis.

## Expected output (F-01, `configs/deploy.yaml`)

| File | `p_fake` in the app | Verdict | `p_fake` in `results/F-01/predictions_full.csv.gz` |
| --- | ---: | --- | ---: |
| `real_kathbath_hi.wav` | 0.00006 | likely real | 0.00006 |
| `real_kathbath_te.wav` | 0.00005 | likely real | 0.00005 |
| `fake_mms_hi.wav` | 0.99997 | likely AI-generated | 0.99997 |
| `fake_parler_te.wav` | 0.22017 | likely AI-generated | 0.46946 |
| `fake_indicf5_hi.wav` | 0.98195 | likely AI-generated | 0.55348 |
| `fake_indicf5_ta.wav` | 0.00006 | likely real (a missed fake) | 0.00006 |

The app preprocesses every upload, so these already-processed clips are trimmed and cut by another 30 ms. For
clips scored near 0 or 1 this changes nothing; the two borderline fakes move by 0.25 and 0.43 but keep their
verdict. Scored without the second preprocessing, all six match the stored test predictions within 0.0007 (those
were computed in fp16 on a GPU, the app runs in fp32 on a CPU).
