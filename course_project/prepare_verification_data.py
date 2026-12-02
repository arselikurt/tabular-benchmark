"""Cache checksummed public OpenML ARFF files for the independent H3 rerun."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen


DATASETS = {
    "MagicTelescope": (44125, "5c42cddeaee233a285dc8cb6334db6a0"),
    "pol": (44122, "f4c79b9d56e5eaea043a35cab068d2f5"),
    "house_16H": (44123, "f93bc9053ba80a086ff842a903a7d14f"),
    "bank-marketing": (44126, "80d50f9918a49aba6f7ab4dceb817857"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=["pol"])
    parser.add_argument("--data-dir", type=Path, default=Path("openml_cache/course_project"))
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        dataset_id, expected = DATASETS[name]
        target = args.data_dir / f"{dataset_id}.arff"
        if target.exists():
            if hashlib.md5(target.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Existing file failed the project checksum: {target}")
            print(f"Verified cached {name}: {target}")
            continue
        url = f"https://openml.org/datasets/{dataset_id // 10000:04d}/{dataset_id}/dataset_{dataset_id}.arff"
        print(f"Downloading {name} from {url}", flush=True)
        with urlopen(url, timeout=60) as response:
            content = response.read()
        checksum = hashlib.md5(content).hexdigest()
        if checksum != expected:
            raise ValueError(f"Public download failed the project checksum: {name}, {checksum}")
        with target.open("xb") as destination:
            destination.write(content)
        print(f"Verified {name}: {len(content)} bytes, MD5 {checksum}")


if __name__ == "__main__":
    main()
