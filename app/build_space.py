"""Assemble the Hugging Face Space from this repository and optionally upload it (Milestone 6).

    python app/build_space.py --out <empty folder>                     # assemble only
    python app/build_space.py --out <folder> --push <user>/<space>     # assemble and upload (needs a write token:
                                                                       # `hf auth login` or HF_TOKEN)

The Space holds app.py, the src/ modules the app imports, configs/deploy.yaml, the example clips,
requirements.txt (= requirements-app.txt), packages.txt (ffmpeg for m4a) and a README with the Spaces header.
The model weights are not copied: the app downloads them from the model repository at start-up.
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ["__init__.py", "evaluate.py", "explain.py", "inference.py", "metrics.py", "model.py", "preprocess.py"]
GITHUB = "https://github.com/thehimanshhu/Group-3-DS-and-AI-Lab-Project"

README = f"""---
title: Indic Deepfake Voice Detector
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.11"
app_file: app.py
license: cc-by-nc-4.0
short_description: Real or AI-generated speech? English and Indian languages
models:
  - TarikaHedaoo/indic-deepfake-voice-detection
---

# Deepfake voice detection for Indian languages

Upload or record a speech clip (English, Hindi, Tamil or Telugu; 1 to 60 s). The app returns a verdict in three
bands (likely real, uncertain, likely AI-generated), the fake probability `p_fake`, the threshold used and, on
request, a saliency plot over the waveform.

The model is XLS-R 300M fine-tuned for real vs synthetic speech (release F-01 of
[TarikaHedaoo/indic-deepfake-voice-detection](https://huggingface.co/TarikaHedaoo/indic-deepfake-voice-detection),
CC-BY-NC-4.0). The threshold, its held-out error rates and the limitations are in the About tab.
A score is not proof that a recording is fake.

Code, documentation and evaluation: <{GITHUB}>. API: see `docs/api_doc.md` in that repository.
"""


def build(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "app" / "app.py", out / "app.py")
    (out / "src").mkdir(exist_ok=True)
    for name in SRC:
        shutil.copy(ROOT / "src" / name, out / "src" / name)
    (out / "configs").mkdir(exist_ok=True)
    shutil.copy(ROOT / "configs" / "deploy.yaml", out / "configs" / "deploy.yaml")
    shutil.copytree(ROOT / "app" / "examples", out / "examples", dirs_exist_ok=True)
    shutil.copy(ROOT / "requirements-app.txt", out / "requirements.txt")
    (out / "packages.txt").write_text("ffmpeg\n")
    (out / "README.md").write_text(README)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--push", help="Space id, e.g. TarikaHedaoo/indic-deepfake-voice-detector")
    args = parser.parse_args()
    out = build(args.out)
    print(f"Space files in {out}")
    if args.push:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.push, repo_type="space", space_sdk="gradio", exist_ok=True)
        api.upload_folder(repo_id=args.push, repo_type="space", folder_path=str(out),
                          commit_message="Update the app")
        print(f"Uploaded to https://huggingface.co/spaces/{args.push}")


if __name__ == "__main__":
    main()
