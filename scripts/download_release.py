"""Download the data manifest or the released model weights from the Hugging Face Hub.

    python scripts/download_release.py --what manifest --out data/m4/manifests
    python scripts/download_release.py --what weights --out checkpoints [--runs F-01 D-01]

The release is TarikaHedaoo/indic-deepfake-voice-detection (CC-BY-NC-4.0). It is public, so no token is needed;
a token in HF_TOKEN or from `hf auth login` is used if present. Relative --out paths are taken from the
current directory.
"""
import argparse
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "TarikaHedaoo/indic-deepfake-voice-detection"
MANIFEST = "manifest/manifest_m4.csv"
RUNS = ["F-01", "F-02", "F-03", "D-01", "A-01", "A-02"]


def fetch_manifest(out):
    """The manifest is small: download it to the cache and copy it to out/manifest_m4.csv."""
    target = out / "manifest_m4.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(hf_hub_download(REPO_ID, MANIFEST), target)
    print(f"{MANIFEST} -> {target} ({target.stat().st_size / 1e6:.1f} MB)", flush=True)


def fetch_weights(out, run):
    """An XLS-R checkpoint is about 1.26 GB: download it straight to out/<run>/best.pt, without a second copy.
    A file that is already complete is not downloaded again."""
    path = Path(hf_hub_download(REPO_ID, f"{run}/best.pt", local_dir=out))
    print(f"{run}/best.pt -> {path} ({path.stat().st_size / 1e6:.1f} MB)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--what", choices=["manifest", "weights"], required=True)
    parser.add_argument("--out", required=True,
                        help="folder for manifest_m4.csv, or the folder that gets one <run>/best.pt per run")
    parser.add_argument("--runs", nargs="+", default=RUNS, choices=RUNS, help="runs to download (weights only)")
    args = parser.parse_args()

    out = Path(args.out)
    if args.what == "manifest":
        fetch_manifest(out)
    else:
        for run in args.runs:
            fetch_weights(out, run)


if __name__ == "__main__":
    main()
