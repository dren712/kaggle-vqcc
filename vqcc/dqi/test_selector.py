from io import BytesIO
import unittest
from unittest.mock import patch

import selector


class GaugeSearchTests(unittest.TestCase):
    def test_anchor_search_improves_the_lambda_only_choice(self):
        width = selector.WIDTH

        # Multiplication by 1, x and x+1 in GF(2^12).
        identity = [1 << i for i in range(width)]
        doubled = [(1 << (i - 1) if i else 0) ^ (0x800 if 0x53 >> i & 1 else 0)
                   for i in range(width)]
        responses = [identity, doubled, [a ^ b for a, b in zip(identity, doubled)]]
        residuals = (5, 6, 7)

        def load_residuals(emit):
            for i, word in enumerate(residuals):
                for j in range(width):
                    if word >> j & 1:
                        emit.one(selector.NORMAL + i * width + j)

        stream = BytesIO()
        with patch.multiple(selector, ROOTS=3, PADDED=8, SELECTED=selector.WORDS + 8 * width,
                            prepare_residuals=load_residuals, residual_responses=lambda: responses):
            selector.emit_gauge_search(stream)

        values = set()
        scopes = [True]
        for line in stream.getvalue().splitlines():
            op, *args = line.split()
            active = scopes[-1] and (b"if" not in args or int(args[-1][1:]) in values)
            if op == b"PUSH_CONDITION":
                scopes.append(active)
            elif op == b"POP_CONDITION":
                scopes.pop()
            elif active:
                bit = int(args[0][1:])
                if op == b"BIT_STORE0":
                    values.discard(bit)
                elif op == b"BIT_STORE1":
                    values.add(bit)
                elif op == b"BIT_INVERT":
                    values.symmetric_difference_update({bit})
                else:
                    self.fail(f"Unexpected classical instruction: {line!r}")

        def word(base):
            return sum((base + i in values) << i for i in range(width))

        self.assertEqual((word(selector.LAMBDA), word(selector.MU)), (4, 1))
        self.assertEqual((word(1330 * width), word(0)), (4, 1))
        self.assertEqual(word(selector.SCORE), 0)
