from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from src.common.storage_paths import STORE_FILENAMES, store_path
from src.common.utils import load_json, project_root


def main() -> None:
    storage = project_root() / "storage"
    print(f"Storage root: {storage}")
    for key, filename in STORE_FILENAMES.items():
        path = store_path(key, storage)
        if not path.exists():
            print(f"- {filename}: missing")
            continue
        if path.suffix == ".npy":
            matrix = np.load(path, mmap_mode="r")
            print(f"- {filename}: shape={tuple(matrix.shape)}")
            continue
        payload = load_json(path, default=None)
        if isinstance(payload, list):
            print(f"- {filename}: records={len(payload)}")
        elif isinstance(payload, dict):
            details = ", ".join(
                f"{name}={len(value)}"
                for name, value in payload.items()
                if isinstance(value, (list, dict))
            )
            print(f"- {filename}: {details or 'object'}")
        else:
            print(f"- {filename}: unreadable")


if __name__ == "__main__":
    main()
