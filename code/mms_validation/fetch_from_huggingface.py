#!/usr/bin/env python3
"""
Fetch the 12.36 MB subsetted NASA MMS1-4 solar-wind CDF benchmark archive
from Hugging Face (`n2xx3n/geometric-q-mhd-mms-solarwind`) into `data/mms/`.
"""

import os
from huggingface_hub import snapshot_download

REPO_ID = "n2xx3n/geometric-q-mhd-mms-solarwind"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", "data"))


def main() -> None:
    os.makedirs(DATA_ROOT, exist_ok=True)
    path = snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        allow_patterns=["mms/*"],
        local_dir=DATA_ROOT,
    )
    print(f"Downloaded MMS1-4 benchmark archive to: {os.path.join(path, 'mms')}")


if __name__ == "__main__":
    main()
