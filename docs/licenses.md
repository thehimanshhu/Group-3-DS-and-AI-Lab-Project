# Licences and References

This project is for academic use only. Several of the datasets and models it uses are licensed for non-commercial use (IndicSynth, MMS-TTS and therefore our generated set and our model release), and In-the-Wild contains deepfakes of real public figures. Anyone reusing the code, the weights or the data must follow the terms of each source below.

The licence facts come from the Milestone-1 and Milestone-2 reports, the Hugging Face model and dataset cards (read on 10 December 2026), the GitHub repositories of upstream code and the licence files in this repository. Where a source does not name a licence, the table says "not stated by the source".

## 1. Our Code and Release

| Item | Licence | Where |
| --- | --- | --- |
| Code in this repository (`src/`, `tests/`, `configs/`, notebooks, scripts) | MIT | [`LICENSE`](../LICENSE) |
| Upstream AASIST code used by the AASIST-L baseline (`src/baselines/_aasist_upstream.py`) | MIT, Copyright (c) 2021-present NAVER Corp. | [`src/baselines/LICENSE.aasist`](../src/baselines/LICENSE.aasist); upstream <https://github.com/clovaai/aasist> |
| Model weights (F-01 to F-03, D-01, A-01, A-02) and the data manifest | CC-BY-NC-4.0 | Hugging Face Hub: [`TarikaHedaoo/indic-deepfake-voice-detection`](https://huggingface.co/TarikaHedaoo/indic-deepfake-voice-detection) |
| Our generated set (6,480 fake clips from Indic Parler-TTS, IndicF5 and MMS-TTS) | CC BY-NC 4.0, inheriting MMS-TTS's non-commercial terms (Milestone-2 report) | Private Hugging Face dataset; not redistributed. It can be regenerated with `notebooks/Milestone-2/generate_fakes_kaggle.ipynb` |

The MIT licence covers our code only. The weights are fine-tuned from XLS-R and trained on IndicSynth (non-commercial), so they are released under CC-BY-NC-4.0.

## 2. Datasets

| Dataset | Owner | Licence | Constraints | How we use it |
| --- | --- | --- | --- | --- |
| Kathbath | AI4Bharat, IIT Madras (Javed et al., 2023) | The Hugging Face card (`ai4bharat/Kathbath`) states CC-BY-4.0. The Milestone-2 report recorded CC0 for the IndicSUPERB packaging, with the text taken from IndicCorp | Gated: accept the terms on Hugging Face. Credit AI4Bharat; the sentence text is not owned by AI4Bharat | Real Hindi, Tamil and Telugu speech |
| IndicSynth | Sharma, Ekbote and Gupta (2025) | CC-BY-NC-4.0 (Hugging Face card, `vdivyasharma/IndicSynth`) | Non-commercial use only | Indian-language fakes (XTTS-v2, FreeVC24) for training and the in-domain test |
| ASVspoof 2019 LA | ASVspoof consortium, University of Edinburgh (Wang et al., 2020) | Official release on Edinburgh DataShare: Open Data Commons Attribution License (ODC-By), stated in its `LICENSE_text.txt`. It covers the database rights; the text does not say which terms apply to the individual audio files. The Hugging Face copies we used do not name a licence (`SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA` states "other", `Bisher/ASVspoof_2019_LA` states none) | Attribution to the database; cite the corpus | English training data (train, dev) and test set (eval) |
| In-the-Wild | Fraunhofer AISEC (Müller et al., 2022) | The Hugging Face card (`mueller91/In-The-Wild`) states CC-BY-SA-4.0. The Milestone-2 report notes that the authors' site states Apache 2.0 | Contains real and fake speech of public figures: used for testing only and not redistributed | Real-world English test set |
| IndicVoices-R | AI4Bharat (Sankar et al., 2024) | CC-BY-4.0 (Hugging Face card, `ai4bharat/indicvoices_r`) | Released for training text-to-speech | Reference voices for IndicF5 when we built our generated set |
| Our generated set | This project | CC BY-NC 4.0 (Section 1) | Academic use only | Unseen-generator test |

No Kathbath speaker was cloned. IndicF5 cloned only IndicVoices-R voices, which were released for text-to-speech.

## 3. Models and Tools

| Model or tool | Role | Licence | Source of the licence |
| --- | --- | --- | --- |
| XLS-R 300M (`facebook/wav2vec2-xls-r-300m`; Babu et al., 2021) | Pretrained encoder of our detector | Apache-2.0 | Hugging Face model card |
| Indic Parler-TTS (`ai4bharat/indic-parler-tts`; Sankar et al., 2024) | Generator in our generated set | Apache-2.0 (gated) | Hugging Face model card; Milestone-1 and Milestone-2 reports |
| IndicF5 (`ai4bharat/IndicF5`; Praveen et al., 2025) | Generator in our generated set | MIT (gated); voices may be cloned only with permission | Hugging Face model card; Milestone-2 report |
| MMS-TTS (`facebook/mms-tts-hin`, `-tam`, `-tel`; Pratap et al., 2023) | Generator in our generated set | CC-BY-NC-4.0 | Hugging Face model cards; Milestone-1 report |
| XTTS-v2 (Casanova et al., 2024) | Generator inside IndicSynth (not run by us) | Coqui Public Model License (`coqui/XTTS-v2` card: <https://coqui.ai/cpml>) | Hugging Face model card. Which model version IndicSynth used, and under which terms, is not stated by the source we read |
| FreeVC (FreeVC24 variant) | Generator inside IndicSynth (not run by us) | Upstream code repository `OlaWod/FreeVC`: MIT | GitHub repository licence. The licence of the pretrained FreeVC24 weights used by IndicSynth is not stated by the source we read |
| AASIST (Jung et al., 2022) | Basis of the AASIST-L baseline | MIT | `src/baselines/LICENSE.aasist`; GitHub `clovaai/aasist` |
| LFCC-LCNN (Lavrentyeva et al., 2019) | Spectrogram baseline | Our own implementation (`src/baselines/lfcc_lcnn.py`), MIT with the rest of our code | [`LICENSE`](../LICENSE) |

## 4. Python Dependencies

Licences as listed in the package metadata of the versions installed in our test environment. The packages are not redistributed with this repository.

| Package | Licence |
| --- | --- |
| PyTorch, torchaudio | BSD-style (the PyTorch metadata lists several licences for bundled components) |
| Transformers, huggingface_hub, PyArrow | Apache-2.0 |
| NumPy, SciPy, pandas, scikit-learn, soundfile | BSD |
| librosa | ISC |
| PyYAML | MIT |
| imageio-ffmpeg | BSD-2-Clause |
| Matplotlib | Matplotlib licence (PSF-based) |
| tqdm | MPL-2.0 and MIT |
| Datasets | Not checked: not installed in the environment we read the metadata from |

## 5. Licences We Could Not Verify

- The licence of the individual ASVspoof 2019 audio files: the ODC-By text covers database rights only.
- The terms under which IndicSynth used XTTS-v2 and the FreeVC24 weights.
- Kathbath: the Hugging Face card (CC-BY-4.0) and the Milestone-2 record (CC0 for the IndicSUPERB packaging) differ. We follow the stricter reading and credit AI4Bharat.
- In-the-Wild: the Hugging Face card (CC-BY-SA-4.0) and the authors' site (Apache 2.0, per the Milestone-2 report) differ. We use it for testing only and do not redistribute it.

## 6. References

1. Babu, A., Wang, C., Tjandra, A., et al. (2021). _XLS-R: Self-supervised Cross-lingual Speech Representation Learning at Scale_. arXiv. <https://arxiv.org/abs/2111.09296>
2. Casanova, E., Davis, K., Gölge, E., et al. (2024). _XTTS: A Massively Multilingual Zero-Shot Text-to-Speech Model_. Interspeech 2024. <https://arxiv.org/abs/2406.04904>
3. Javed, T., Bhogale, K. S., Raman, A., et al. (2023). _IndicSUPERB: A Speech Processing Universal Performance Benchmark for Indian Languages_. AAAI 2023. <https://arxiv.org/abs/2208.11761>
4. Jung, J., Heo, H. S., Tak, H., et al. (2022). _AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks_. ICASSP 2022. <https://arxiv.org/abs/2110.01200>
5. Lavrentyeva, G., Novoselov, S., Tseren, A., et al. (2019). _STC Antispoofing Systems for the ASVspoof2019 Challenge_. Interspeech 2019. <https://arxiv.org/abs/1904.05576>
6. Müller, N. M., Czempin, P., Dieckmann, F., et al. (2022). _Does Audio Deepfake Detection Generalize?_. Interspeech 2022. <https://arxiv.org/abs/2203.16263>
7. Pratap, V., Tjandra, A., Shi, B., et al. (2023). _Scaling Speech Technology to 1,000+ Languages_. arXiv. <https://arxiv.org/abs/2305.13516>
8. Praveen, S. V., Anand, S., Siddhartha, S., et al. (2025). _IndicF5: High-Quality Text-to-Speech for Indian Languages_. Hugging Face. <https://huggingface.co/ai4bharat/IndicF5>
9. Sankar, A., Anand, S., Varadhan, P. K., et al. (2024). _IndicVoices-R: Unlocking a Massive Multilingual Multi-speaker Speech Corpus for Scaling Indian TTS_. NeurIPS 2024 Datasets and Benchmarks. <https://arxiv.org/abs/2409.05356>
10. Sankar, A., Lacombe, Y., Thomas, S., et al. (2024). _Indic Parler-TTS: Multilingual Text-to-Speech for Indian Languages_. Hugging Face. <https://huggingface.co/ai4bharat/indic-parler-tts>
11. Sharma, D. V., Ekbote, V., & Gupta, A. (2025). _IndicSynth: A Large-Scale Multilingual Synthetic Speech Dataset for Low-Resource Indian Languages_. ACL 2025. <https://aclanthology.org/2025.acl-long.1070>
12. Wang, X., Yamagishi, J., Todisco, M., et al. (2020). _ASVspoof 2019: A large-scale public database of synthesized, converted and replayed speech_. Computer Speech & Language, 64. <https://arxiv.org/abs/1911.01601>
