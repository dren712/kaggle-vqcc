"""Apply the DQI decoder's local KMX rewrites."""
import hashlib
from itertools import islice
import shutil


def apply_rewrites(source, patch, output):
    cursor = 1
    for header in patch:
        start, count, replacement_count, digest = header.split()
        start, count, replacement_count = map(int, (start, count, replacement_count))
        remaining = start - cursor
        if remaining < 0:
            raise ValueError(f"Overlapping or out-of-order rewrite at line {start}")
        while remaining:
            chunk = min(remaining, 16384)
            copied = list(islice(source, chunk))
            if len(copied) != chunk:
                raise ValueError(f"Rewrite starts past end of source at line {start}")
            output.write(b"".join(copied))
            remaining -= chunk
        old = b"".join(islice(source, count))
        if old.count(b"\n") != count or hashlib.sha256(old).hexdigest().encode() != digest:
            raise ValueError(f"Rewrite source mismatch at line {start}")
        replacement = list(islice(patch, replacement_count))
        if len(replacement) != replacement_count:
            raise ValueError(f"Truncated rewrite at line {start}")
        output.writelines(replacement)
        cursor = start + count
    shutil.copyfileobj(source, output, length=2**20)
