from hashlib import sha256
from io import BytesIO
import unittest

from rewrites import apply_rewrites


def stanza(start, old, new):
    source_count = old.count(b"\n")
    replacement_count = new.count(b"\n")
    header = f"{start} {source_count} {replacement_count} {sha256(old).hexdigest()}\n"
    return header.encode() + new


class RewriteTests(unittest.TestCase):
    def test_replaces_inserts_and_deletes_in_original_coordinates(self):
        source = BytesIO(b"A\nB\nC\nD\nE\n")
        patch = BytesIO(stanza(2, b"B\n", b"X\nY\n") + stanza(4, b"", b"Z\n")
                        + stanza(4, b"D\n", b""))
        output = BytesIO()
        apply_rewrites(source, patch, output)
        self.assertEqual(output.getvalue(), b"A\nX\nY\nC\nZ\nE\n")

    def test_rejects_mismatched_source(self):
        with self.assertRaisesRegex(ValueError, "source mismatch at line 1"):
            apply_rewrites(BytesIO(b"A\n"), BytesIO(stanza(1, b"B\n", b"X\n")), BytesIO())

    def test_rejects_truncated_replacement(self):
        with self.assertRaisesRegex(ValueError, "Truncated rewrite at line 1"):
            apply_rewrites(BytesIO(b"A\n"), BytesIO(stanza(1, b"A\n", b"X\n")[:-2]), BytesIO())
