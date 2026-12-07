"""Freeze manifest + preregistration hashes for the confirmatory M9 v2 run.

Run once, before the M9 run, then commit the produced file and tag the commit.
Re-run with --verify to confirm nothing changed since the freeze.
"""
import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = [
    "work/reports/M9_PREREGISTRATION_v2.md",
    "work/configs/M9.json",
    "work/manifests/manifest_standard.csv",
    "work/manifests/manifest_standard.json",
    "work/src/pipeline.py",
    "work/src/m0_perturbations.py",
    "work/src/m1_conv.py",
]
SEAL = ROOT / "M9_FREEZE.sha256"


def digest(path):
    data = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(data).hexdigest()


def compute():
    lines = []
    for rel in FILES:
        target = ROOT / rel
        if not target.is_file():
            raise SystemExit(f"нет файла для заморозки: {rel}")
        lines.append(f"{digest(target)}  {rel}")
    return "\n".join(lines) + "\n"


def verify():
    if not SEAL.is_file():
        raise SystemExit(f"нет {SEAL.name}; сначала выполните без --verify")
    expected = {}
    for line in SEAL.read_text(encoding="utf-8").splitlines():
        if line.strip():
            value, rel = line.split("  ", 1)
            expected[rel] = value
    problems = []
    for rel, value in expected.items():
        target = ROOT / rel
        if not target.is_file():
            problems.append(f"нет файла {rel}")
        elif digest(target) != value:
            problems.append(f"изменился {rel}")
    if problems:
        print("FROZEN FILES CHANGED:")
        print("\n".join(problems))
        return 1
    print(f"OK: {len(expected)} файлов совпадают с заморозкой")
    return 0


def main():
    parser = argparse.ArgumentParser(description="SHA-256 seal for M9 v2 freeze")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        return verify()
    SEAL.write_text(compute(), encoding="utf-8")
    print(f"записано {SEAL.name}:")
    print(SEAL.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
