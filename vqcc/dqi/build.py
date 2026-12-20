"""Build the 32.85306 DQI release, its PA001 parent, or a decoder optimization.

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
from rewrites import apply_rewrites
from selector import Classical, emit_gauge_search, emit_lambda_phase, emit_selector, gauges

ROOT = Path(__file__).resolve().parent
PARENT_SHA256 = "3e07963167749b42bcffe51a6e6a441bdcc0cf1009e1a7439ef189e9a981e730"
RELEASE_SHA256 = "4b5721411adc239f61fc11c773a2358b75dfe7cb15586efae4f0459c77d77e52"
APEX_DERIVED_SHA256 = "f3685541e9f6046dbd642a2c561901bbd8f5ac4b3773335f3c1d50e50ef4b494"
GAUGE_SEARCH_SHA256 = "2c1633d12b494c6dcb144e8f3c203d42c009869cca6f617c6776d7161de10801"
APEX_REWRITES = {
    f"decoder/{stage}.kmx.xz": ROOT / "rewrites" / f"{stage}.patch"
    for stage in ("field_2_to_root_1330_phase", "field_3_to_field_4", "decoder_return")
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as src:
        for block in iter(lambda: src.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def append_native(stream, name, patch=None):
    with lzma.open(ROOT / name, "rb") as source:
        if patch is None:
            shutil.copyfileobj(source, stream, length=2**20)
        else:
            with patch.open("rb") as rewrites:
                apply_rewrites(source, rewrites, stream)


def write_assembly(stream, pa001, apex_derived=False, gauge_search=False):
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
            name = stage["kmx"]
            append_native(stream, name, APEX_REWRITES.get(name) if apex_derived or gauge_search else None)
        elif stage["generate"] == "lambda_selector":
            (emit_gauge_search if gauge_search else emit_selector)(stream)
        elif stage["generate"] == "lambda_phase":
            emit_lambda_phase(stream)
        elif stage["generate"] == "restore_gauges":
            gauges(Classical(stream), restore=True)
        else:
            raise ValueError(f"Unknown stage {stage}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_file", type=Path)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--pa001", action="store_true", help="build the parent before the four substitutions")
    variants.add_argument("--apex-derived", action="store_true", help="apply the aligned public-apex decoder rewrites")
    variants.add_argument("--gauge-search", action="store_true", help="apply the decoder rewrites and search both gauges")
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
            write_assembly(stream, args.pa001, args.apex_derived, args.gauge_search)
        circuit = kickmix.Circuit.from_file(source, format="kmx")
        candidate = Path(work) / "circuit.kmb"
        circuit.to_file(candidate, format="kmb")
        digest = sha256(candidate)
        if args.gauge_search:
            expected = GAUGE_SEARCH_SHA256
        else:
            expected = APEX_DERIVED_SHA256 if args.apex_derived else PARENT_SHA256 if args.pa001 else RELEASE_SHA256
        if digest != expected:
            raise ValueError(f"Rebuilt SHA-256 {digest}, expected {expected}")
        os.replace(candidate, dest)
        print(f"{dest}  {len(circuit):,} instructions  SHA-256 {digest}")


if __name__ == "__main__":
    main()
