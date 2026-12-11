import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "experiment.json"
HOUR = 3600
DAY = 24 * HOUR


def load_config():
    return read_json(CONFIG)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def start_time(config):
    return int(datetime.fromisoformat(config["start_utc"]).timestamp())


def utc(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_version():
    paths = sorted(
        [*ROOT.glob("eta/*.py"), *ROOT.glob("tests/*.py"), CONFIG, ROOT / "requirements.txt",
         ROOT / ".python-version"],
        key=lambda path: path.relative_to(ROOT).as_posix(),
    )
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def percentile(values, proportion):
    """Эмпирический квантиль методом ближайшего верхнего ранга."""
    from math import ceil

    ordered = sorted(values)
    return ordered[max(0, ceil(len(ordered) * proportion) - 1)]
