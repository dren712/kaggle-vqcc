from importlib.util import find_spec
import unittest

import numpy as np

from vqcc.dfthcsos_factorize import (
    GramFit,
    _StageOneFit,
    _lbfgs_float32,
    angle_archive,
    balanced_tree,
    cluster_modes,
    dictionary,
    encode_vectors,
    fit_block,
    gram_loss,
    initialize_block,
    optimize_offsets,
    orbital_tree,
    polish_offsets,
    rank_one_pivots,
    ridge_offsets,
    spectral_target,
    vector_angles,
)


class FactorizationTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("torch"), "requires PyTorch")
    def test_quantized_fit_preserves_adjacent_high_precision_words(self):
        from vqcc.dfthcsos_torch import fit_angle_words

        for brot in (30, 53):
            with self.subTest(brot=brot):
                words = (1 << (brot - 3)) + np.arange(2, dtype=np.int64)
                theta = words * (np.pi / (1 << (brot - 1)))
                u = np.stack((np.cos(theta), np.sin(theta)), axis=-1)[None]
                w = np.ones((1, 2, 1))
                reference = dictionary(u)[0].sum(axis=0)[:, None]
                fitted, _ = fit_angle_words(
                    u, w, reference, balanced_tree(2), brot, 0, 0, device="cpu",
                )
                np.testing.assert_array_equal(fitted[:, 0], words)

    @unittest.skipUnless(find_spec("torch"), "requires PyTorch")
    def test_joint_torch_fit_moves_identity_offset_toward_gap_target(self):
        from vqcc.dfthcsos_torch import fit_gram

        u = np.array([[[1.0, 0.0]]])
        w = np.ones((1, 1, 1))
        reference = dictionary(u)[0].T
        h = np.array([0.0, 0.0, 1.0])
        initial = np.array([[0.1]])
        rows, weights, offsets = fit_gram(
            u, w, reference, 0, 100, device="cpu", seed=0,
            joint=(h, 0, 1.0, initial),
        )
        x = (weights.swapaxes(-1, -2) @ dictionary(rows)).reshape(-1, 3)
        gap = 2 * max(0, float(offsets[0, 0] * x[0, 0])) + 0.5 * np.sum(offsets**2)
        self.assertAlmostEqual(gap, 1, places=4)
        np.testing.assert_allclose(x.T @ x, reference @ reference.T, atol=1e-5)

    @unittest.skipUnless(find_spec("torch"), "requires PyTorch")
    def test_tree_decoder_and_quantized_fit_match_verifier(self):
        import torch
        from data.verifiers.dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
        from vqcc.dfthcsos_torch import angle_paths, decode_angles, fit_angle_words

        u = np.array([[[0.2, -0.1, 0.9, 0.3], [0.2, 0.2, 0.7, -0.5]]])
        u /= np.linalg.norm(u, axis=-1, keepdims=True)
        w = np.ones((1, 2, 1))
        edges = orbital_tree(u, w)
        rows = u[0]
        angles = vector_angles(rows, edges)
        paths = torch.as_tensor(angle_paths(edges))
        np.testing.assert_allclose(decode_angles(torch.as_tensor(angles), paths), rows)

        reference = dictionary(rows).sum(axis=0)[:, None]
        kwargs = dict(device="cpu")
        words, weights = fit_angle_words(u, w, reference, edges, 7, 0, 6, **kwargs)
        again, again_weights = fit_angle_words(u, w, reference, edges, 7, 0, 6, **kwargs)
        np.testing.assert_array_equal(words, again)
        np.testing.assert_array_equal(weights, again_weights)
        decoded = decode_angles(torch.as_tensor(words * (np.pi / 64)), paths)
        np.testing.assert_allclose(decoded, reconstruct_u_vectors(words / 64, edges), atol=1e-14)
        self.assertTrue(np.all((words >= 0) & (words < 128)))

    def test_lcu_gauge_reduces_norm_without_changing_hamiltonian(self):
        from vqcc.dfthcsos_gauge import minimize_lcu_gauge

        rng = np.random.default_rng(17)
        u = rng.normal(size=(2, 5, 3))
        u /= np.linalg.norm(u, axis=-1, keepdims=True)
        w = rng.normal(size=(2, 5, 3))
        end = rng.normal(size=(2, 3))
        rotated_w, rotated_end = minimize_lcu_gauge(w, end, 4)

        def invariants(weights, end_weights):
            x = (weights.swapaxes(-1, -2) @ dictionary(u)).reshape(-1, 6)
            offsets = (end_weights - weights.sum(axis=1)).ravel()
            return x.T @ x, offsets @ x, offsets @ offsets

        def lcu(weights, end_weights):
            return np.sum((np.abs(weights).sum(axis=1) + np.abs(end_weights))**2)

        for actual, expected in zip(invariants(rotated_w, rotated_end), invariants(w, end)):
            np.testing.assert_allclose(actual, expected, atol=1e-12)
        self.assertLess(lcu(rotated_w, rotated_end), lcu(w, end))

    @unittest.skipUnless(find_spec("torch"), "requires PyTorch")
    def test_torch_gram_fit_is_reproducible_and_reduces_error(self):
        from vqcc.dfthcsos_torch import fit_gram

        rng = np.random.default_rng(17)
        target_u = np.array([[[0.6, 0.8], [0.8, -0.6]]])
        reference = dictionary(target_u)[0].T
        target = reference @ reference.T
        u = target_u + 0.1 * rng.normal(size=target_u.shape)
        w = np.full((1, 2, 2), 0.1, dtype=np.float32, order="F")
        w[0, 0, 0] = w[0, 1, 1] = 0.8

        def error(rows, weights):
            x = (weights.swapaxes(-1, -2) @ dictionary(rows)).reshape(-1, 3)
            return np.linalg.norm(x.T @ x - target)

        for adam_iterations in (0, 3):
            with self.subTest(adam_iterations=adam_iterations):
                kwargs = dict(device="cpu", seed=17, adam_iterations=adam_iterations)
                fit_u, fit_w = fit_gram(u, w, reference, 0, 30, **kwargs)
                again_u, again_w = fit_gram(u, w, reference, 0, 30, **kwargs)
                np.testing.assert_array_equal(fit_u, again_u)
                np.testing.assert_array_equal(fit_w, again_w)
                self.assertEqual((fit_u.dtype, fit_w.dtype), (np.float64, np.float64))
                np.testing.assert_allclose(np.linalg.norm(fit_u, axis=-1), 1, atol=1e-14)
                self.assertLess(error(fit_u, fit_w), 1e-5)

    def test_float32_stage_one_matches_full_precision_reference_loss(self):
        rng = np.random.default_rng(17)
        u = rng.normal(size=(2, 3, 3))
        u /= np.linalg.norm(u, axis=-1, keepdims=True)
        w = rng.normal(size=(2, 3, 2))
        basis, _ = np.linalg.qr(rng.normal(size=(6, 3)))
        ref = basis * [1.2, 0.5, 0.3]
        sparsity = 0.002
        dense = GramFit(ref @ ref.T, u, w, sparsity)
        fp32 = _StageOneFit(u, w, ref, sparsity)
        params = dense.pack(u, w, None)
        expected, expected_grad = dense(params)
        actual, grad = fp32(params.astype(np.float32))
        self.assertEqual((actual.dtype, grad.dtype), (np.float32, np.float32))
        np.testing.assert_allclose(actual, expected, rtol=1e-6)
        np.testing.assert_allclose(grad, expected_grad, rtol=2e-5, atol=3e-5)
        self.assertLess(np.linalg.norm(grad - expected_grad), 1e-6 * np.linalg.norm(expected_grad))

        fit_u, fit_w = fp32.optimize(15)
        self.assertEqual((fit_u.dtype, fit_w.dtype), (np.float64, np.float64))
        np.testing.assert_allclose(np.linalg.norm(fit_u, axis=-1), 1.0, atol=1e-14)
        fitted, _ = dense(dense.pack(fit_u, fit_w, None))
        self.assertLess(fitted, expected / 2)

    def test_float32_lbfgs_stationary_and_nonfinite_inputs(self):
        zero = np.zeros(2, dtype=np.float32)
        np.testing.assert_array_equal(
            _lbfgs_float32(lambda x: (np.vdot(x, x), 2 * x), zero, 4), zero
        )
        with self.assertRaisesRegex(ValueError, "non-finite"):
            _lbfgs_float32(lambda x: (np.float32(np.nan), x), zero, 4)

    def test_rank_one_spectral_fit(self):
        u = np.array([0.6, 0.8])
        x = np.outer(u, u)
        tei = np.einsum("ij,kl->ijkl", x, x)
        target, modes = spectral_target(tei, np.zeros((2, 2)), 1)
        np.testing.assert_allclose(modes.T @ modes, target, atol=1e-13)
        rows, weights = fit_block(modes, 2, 1, 5, 1e-7, 0, np.random.default_rng(0))
        np.testing.assert_allclose(weights.T @ dictionary(rows), modes, atol=1e-6)

    def test_spectral_target_requires_positive_modes(self):
        tei = np.zeros((2, 2, 2, 2))
        shift = np.zeros((2, 2))
        with self.assertRaisesRegex(ValueError, "mode count"):
            spectral_target(tei, shift, 0)
        with self.assertRaisesRegex(ValueError, "positive eigenmodes"):
            spectral_target(tei, shift, 1)

    def test_angle_words_wrap_negative_angles(self):
        vectors = np.array([[1, -1], [0, 1], [-1, 0]])
        np.testing.assert_array_equal(
            encode_vectors(vectors, balanced_tree(2), 7), [[112], [32], [64]]
        )
        self.assertEqual(encode_vectors(vectors[:, :1], balanced_tree(1), 7).shape, (3, 0))

    def test_angle_archive_flags_exact_zeros(self):
        edges = balanced_tree(3)
        words = np.array([[0, 0], [32, 1], [64, 32], [1, 1]])
        archive = angle_archive(words, edges, 7)
        np.testing.assert_array_equal(archive["angle_words"], words)
        np.testing.assert_array_equal(archive["tree_edges"], edges)
        np.testing.assert_array_equal(archive["zero_angle_mask"], words == 0)
        np.testing.assert_array_equal(archive["zero_vector_mask"], [
            [False, True, True], [True, False, True], [True, True, False], [False, False, False],
        ])
        np.testing.assert_array_equal(
            angle_archive(np.array([[1, 1]]), edges, 1)["zero_vector_mask"],
            [[False, True, True]],
        )

    def test_offsets_enforce_gap_when_unconstrained_minimum_fails(self):
        h = np.eye(2)
        x = np.zeros((1, 1, 2, 2))
        w = np.zeros((1, 1, 1))
        offsets, eigenvectors = optimize_offsets(h, x, w, gap_base=0, gap_minimum=2)
        self.assertGreaterEqual(0.5 * (offsets**2).sum(), 2)
        np.testing.assert_allclose(eigenvectors @ eigenvectors.T, h)

    def test_gram_loss_matches_explicit_residual_and_is_gauge_invariant(self):
        x = np.array([[1.0, 0.2, 0.0], [0.2, 0.0, 1.5]])
        target = np.diag([1.5, 2.0, 0.75])
        q = np.array([[0.6, -0.8], [0.8, 0.6]])
        error_sq, grad = gram_loss(target, np.vdot(target, target), x)
        rotated_sq, rotated_grad = gram_loss(target, np.vdot(target, target), q @ x)
        self.assertAlmostEqual(error_sq, np.linalg.norm(x.T @ x - target) ** 2)
        self.assertAlmostEqual(error_sq, rotated_sq)
        np.testing.assert_allclose(q @ grad, rotated_grad, atol=1e-14)

    def test_gram_fit_gradients_include_norm_projection_and_offsets(self):
        rng = np.random.default_rng(5)
        u = rng.normal(size=(2, 3, 3))
        u /= np.linalg.norm(u, axis=-1, keepdims=True)
        w = rng.normal(size=(2, 3, 2))
        offsets = rng.normal(size=(2, 2))
        target = np.diag(np.arange(1.0, 7.0))
        energy = (rng.normal(size=6), 0.2, 3.915, 1.5)
        for fixed, config in [(False, None), (False, energy), (True, energy)]:
            with self.subTest(fixed=fixed, energy=config is not None):
                fit = GramFit(target, u, w, 1e-4, fixed_u=fixed, energy=config)
                start_u = u if fixed else 1.3 * u
                p = fit.pack(start_u, w, None if config is None else offsets)
                _, grad = fit(p)
                for index in range(len(p)):
                    step = np.zeros_like(p)
                    step[index] = 1e-5
                    difference = (fit(p + step)[0] - fit(p - step)[0]) / 2e-5
                    self.assertAlmostEqual(grad[index], difference, places=6)

    def test_ridge_offsets_cancel_one_body_in_factor_span(self):
        x = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        h = np.array([1.0, 2.0, 1.0])
        offsets = ridge_offsets(x, h, 1e-7)
        np.testing.assert_allclose(offsets @ x, h, atol=1e-6)

    def test_polish_offsets_keeps_feasible_solution_and_lowers_cost(self):
        x = np.array([[1.0]])
        w = np.array([[[1.0]]])
        start = np.array([[6.0]])
        h = np.array([[4.0]])
        offsets = polish_offsets(x, w, start, h, h.ravel(), 0.0, 1.0, 1e-7, 20)

        def cost(z):
            gap = 2 * max(z - 4.0, 0.0) + 0.5 * z**2
            norm = abs(4.0 - z) + 0.25 * (1.0 + abs(1.0 + z))**2
            self.assertGreater(gap, 1.0)
            self.assertLess(gap, 2 * norm)
            return gap * (2 * norm - gap)

        self.assertLess(cost(offsets.item()), cost(start.item()))

    def test_balanced_mode_clustering_respects_shared_orbital_support(self):
        modes = np.array([[2.0, 0, 0], [0, 0, 1.5], [0, 0, 1], [0.5, 0, 0]])
        groups = cluster_modes(modes, 2, 2)
        np.testing.assert_array_equal(groups, modes[[0, 3, 1, 2]].reshape(2, 2, 3))
        with self.assertRaisesRegex(ValueError, "equal nonempty"):
            cluster_modes(modes, 2, 3)
        with self.assertRaisesRegex(ValueError, "equal nonempty"):
            cluster_modes(modes[:0], 2, 1)

    def test_weighted_projector_pivots_skip_duplicate_directions(self):
        vectors = np.array([[1.0, 0], [-1.0, 0], [0, 1.0]])
        np.testing.assert_array_equal(rank_one_pivots(vectors, np.array([4., 3., 1.]), 3), [0, 2])
        self.assertEqual(rank_one_pivots(vectors[:0], np.empty(0), 3).size, 0)

    def test_pivoted_initialization_fits_group_weights_by_ridge(self):
        modes = np.array([[2.0, 0, 0], [0, 0, 1.0]])
        u, w = initialize_block(modes, 2, 3, 1e-7, np.random.default_rng(0))
        np.testing.assert_allclose(np.linalg.norm(u, axis=1), 1, atol=1e-14)
        np.testing.assert_allclose(w.T @ dictionary(u), modes, atol=1e-6)

    def test_compressed_gram_matches_dense_surrogate_for_trainable_and_fixed_bases(self):
        rng = np.random.default_rng(42)
        u = rng.normal(size=(2, 3, 3))
        u /= np.linalg.norm(u, axis=-1, keepdims=True)
        w = rng.normal(size=(2, 3, 2))
        l = rng.normal(size=(6, 3))
        target = l @ l.T
        original = target + 1e-4 * np.eye(6)
        for fixed in [False, True]:
            dense = GramFit(target, u, w, 0, fixed_u=fixed)
            fast = GramFit(original, u, w, 0, fixed_u=fixed, reference_factor=l)
            params = dense.pack(u, w, None)
            dense_loss, dense_grad = dense(params)
            fast_loss, fast_grad = fast(params)
            self.assertAlmostEqual(fast_loss, dense_loss, places=11)
            np.testing.assert_allclose(fast_grad, dense_grad, atol=1e-11)


if __name__ == "__main__":
    unittest.main()
