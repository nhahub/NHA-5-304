"""Downloads the three breast models with a progress bar.

Files that are already complete are never downloaded again. A file that is cut short
(for example because the disk got full) is detected by its size and downloaded again.
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(HERE, "models")
HF_REPO = os.environ.get("HF_REPO", "JanaBialy/busi-models")   # same as in main.py
FILES = ["best_resnet50_sqrt.keras", "best_densenet121.keras", "best_efficientnetb0.keras"]

os.makedirs(MODELS_DIR, exist_ok=True)


def have(name):
    return os.path.exists(os.path.join(MODELS_DIR, name))


try:
    from huggingface_hub import HfApi, hf_hub_download
except ImportError:
    print("huggingface_hub is not installed, skipping the download step.")
    sys.exit(0)

# Sizes on Hugging Face are used to spot incomplete files and to check the free disk space.
sizes = {}
try:
    info = HfApi().model_info(HF_REPO, files_metadata=True)
    sizes = {s.rfilename: (s.size or 0) for s in info.siblings}
except Exception:
    pass   # no internet: files that exist are accepted as they are

missing = []
for f in FILES:
    path = os.path.join(MODELS_DIR, f)
    if not have(f):
        missing.append(f)
    elif sizes.get(f) and os.path.getsize(path) != sizes[f]:
        print(f"{f} is incomplete ({os.path.getsize(path) / 1e6:.0f} of {sizes[f] / 1e6:.0f} MB), downloading it again.")
        os.remove(path)
        missing.append(f)

if not missing:
    print("Breast models are already on this computer, nothing to download.")
    sys.exit(0)

total = sum(sizes.get(f, 0) for f in missing)
if total:
    free = shutil.disk_usage(MODELS_DIR).free
    if free < total * 1.1:
        print(f"\nNot enough free disk space: the models need about {total / 1e6:.0f} MB, "
              f"but only {free / 1e6:.0f} MB are free.")
        print("Free some space (also delete the folder backend/models/.cache if it exists) and run this again.")
        print("The website will still start, but the breast screening will not work until the models are downloaded.")
        sys.exit(0)

print(f"Downloading {len(missing)} breast model file(s)" + (f", about {total / 1e6:.0f} MB in total" if total else "") + ".")
for i, name in enumerate(missing, 1):
    size = sizes.get(name, 0)
    print(f"\n[{i}/{len(missing)}] {name}" + (f" ({size / 1e6:.0f} MB)" if size else ""))
    try:
        hf_hub_download(HF_REPO, name, local_dir=MODELS_DIR)   # a stopped download continues where it stopped
    except Exception as e:
        print("\nDownload failed:", repr(e))
        print("Run this again, it continues where it stopped. If the disk is full, free some space first.")
        print("The website will still start, but the breast screening will not work until the models are downloaded.")
        sys.exit(0)
print("\nBreast models are ready.")
