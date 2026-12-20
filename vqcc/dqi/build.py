"""Build the frozen 32.85306 DQI member, or its compact PA001 parent.

Adapted from Tony Li's Apache-2.0 release. See NOTICE.
"""
import argparse
import hashlib
import json
import lzma
import os
from pathlib import Path
import shutil
import sys
import tempfile

# Permit use from a read-only deployed dataset.
sys.dont_write_bytecode = True
from arithmetic import emit_product
from selector import Classical, emit_lambda_phase, emit_selector, gauges

ROOT = Path(__file__).resolve().parent
PARENT_SHA256 = "3e07963167749b42bcffe51a6e6a441bdcc0cf1009e1a7439ef189e9a981e730"
RELEASE_SHA256 = "4b5721411adc239f61fc11c773a2358b75dfe7cb15586efae4f0459c77d77e52"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as src:
        for block in iter(lambda: src.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def append_native(stream, name):
    with lzma.open(ROOT / name, "rb") as source:
        shutil.copyfileobj(source, stream, length=2**20)


def write_assembly(stream, pa001):
    """Assemble in decoder order. Each D16 section replaces one PA001 interval."""
    for stage in json.loads((ROOT / "stages.json").read_text()):
        if "field" in stage:
            if pa001:
                append_native(stream, stage["pa001"])
            else:
                for part in stage["d16"]:
                    if "product" in part:
                        emit_product(stream, ROOT / part["product"])
                    else:
                        append_native(stream, part["kmx"])
        elif "kmx" in stage:
            append_native(stream, stage["kmx"])
        elif stage["generate"] == "lambda_selector":
            emit_selector(stream)
        elif stage["generate"] == "lambda_phase":
            emit_lambda_phase(stream)
        elif stage["generate"] == "restore_gauges":
            gauges(Classical(stream), restore=True)
        else:
            raise ValueError(f"Unknown stage {stage}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_file", type=Path)
    parser.add_argument("--pa001", action="store_true", help="build the parent before the four substitutions")
    args = parser.parse_args()
    try:
        import kickmix
    except ImportError as exc:
        parser.exit(1, f"Set PYTHONPATH to the directory containing the competition kickmix.so. {exc}\n")
    dest = args.output_file.absolute()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".dqi-build-", dir=dest.parent) as work:
        source = Path(work) / "circuit.kmx"
        with source.open("wb") as stream:
            write_assembly(stream, args.pa001)
        circuit = kickmix.Circuit.from_file(source, format="kmx")
        candidate = Path(work) / "circuit.kmb"
        circuit.to_file(candidate, format="kmb")
        digest = sha256(candidate)
        expected = PARENT_SHA256 if args.pa001 else RELEASE_SHA256
        if digest != expected:
            raise ValueError(f"Rebuilt SHA-256 {digest}, expected {expected}")
        os.replace(candidate, dest)
        print(f"{dest}  {len(circuit):,} instructions  SHA-256 {digest}")


if __name__ == "__main__":
    main()
