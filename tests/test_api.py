# SPDX-License-Identifier: Apache-2.0
"""Explicit-state probe forward: rows, chunking, decode, checkpoints, and CUDA graphs."""

from __future__ import annotations

import random
import tempfile
import unittest
from itertools import product
from pathlib import Path

import torch
from _helpers import (
    DEVICE,
    covariance_reference,
    pack_sequences,
    pattern_ids,
    sequence_rows,
)

import goodfire_inference
from goodfire_inference import (
    Probe,
    ProbeSet,
    probe_fold_continual_prefill,
    probe_fold_decode,
    probe_fold_prefill,
    probe_fwd_continual_prefill,
    probe_fwd_decode,
    probe_fwd_prefill,
    score_linear_probe,
)
from goodfire_inference.api import _MeanMax
from goodfire_inference.covariance import _Covariance

HIDDEN = 8
OUTPUTS = 3
VOCAB = 50
AGGREGATIONS = (
    _MeanMax(1),
    _MeanMax(4),
    _MeanMax(16),
)
TOLERANCE = dict(atol=1e-4, rtol=1e-4)


def _reference_rows(scores: torch.Tensor, aggregation: _MeanMax) -> torch.Tensor:
    """Row t is the aggregate the sequence would have if it ended at t."""
    scores = scores.double().cpu()
    rows = torch.empty_like(scores)
    window = aggregation.window
    for t in range(scores.shape[0]):
        prefix = scores[: t + 1]
        if prefix.shape[0] < window:
            rows[t] = prefix.mean(0)
        else:
            rows[t] = prefix.unfold(0, window, 1).mean(-1).max(0).values
    return rows


def _probe(aggregation, device=DEVICE) -> Probe:
    generator = torch.Generator().manual_seed(0)
    weight = torch.randn(OUTPUTS, HIDDEN, generator=generator)
    bias = torch.randn(OUTPUTS, generator=generator)
    return Probe(weight.to(device), bias.to(device), aggregation)


def _pack(hidden_chunks: list[torch.Tensor], id_chunks: list[torch.Tensor], device=DEVICE):
    return pack_sequences(hidden_chunks, id_chunks, device, empty_width=HIDDEN)


class TestScoreLinearProbe(unittest.TestCase):
    def test_matches_gemm(self):
        hidden = torch.randn(5, 8, dtype=torch.bfloat16)
        weight = torch.randn(3, 8, dtype=torch.float32)
        bias = torch.randn(3, dtype=torch.float32)
        got = score_linear_probe(hidden, weight, bias)
        expected = hidden.float() @ weight.t() + bias
        self.assertEqual(got.dtype, torch.float32)
        torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)

    def test_empty_rows(self):
        hidden = torch.empty(0, 4, dtype=torch.float32)
        weight = torch.randn(2, 4)
        bias = torch.randn(2)
        got = score_linear_probe(hidden, weight, bias)
        self.assertEqual(tuple(got.shape), (0, 2))


class ProbeForwardTest(unittest.TestCase):
    device = DEVICE

    def _sequences(self, lengths, seed=0):
        generator = torch.Generator().manual_seed(seed)
        hidden = [torch.randn(length, HIDDEN, generator=generator) for length in lengths]
        ids = [torch.randint(VOCAB, (length,), generator=generator) for length in lengths]
        return hidden, ids

    def _expected(self, probe, hidden, ids):
        weight, bias = probe.weight.double().cpu(), probe.bias.double().cpu()
        return _reference_rows(hidden.double() @ weight.T + bias, probe._aggregation)

    def test_prefill_matches_reference(self):
        # 600 rows crosses a mean-max tile.
        for lengths in ((0, 1, 3, 4, 17, 600), (5, 16, 100)):
            for aggregation in AGGREGATIONS:
                with self.subTest(lengths=lengths, aggregation=aggregation):
                    probe = _probe(aggregation, self.device)
                    hidden_seqs, id_seqs = self._sequences(lengths)
                    hidden, ids, cu = _pack(hidden_seqs, id_seqs, self.device)
                    rows, state, checkpoints = probe_fwd_prefill(probe, hidden, ids, cu)
                    self.assertEqual(tuple(state.shape), (len(lengths), probe.state_width))
                    self.assertEqual(tuple(checkpoints.shape), (0, probe.state_width))
                    for got, sequence, sequence_ids in zip(
                        sequence_rows(rows, cu), hidden_seqs, id_seqs, strict=False
                    ):
                        torch.testing.assert_close(
                            got.double().cpu(),
                            self._expected(probe, sequence, sequence_ids),
                            **TOLERANCE,
                        )

    def test_rows_fold_the_whole_request(self):
        # no token restarts the fold, whatever its id.
        scores = torch.tensor([1.0, 3.0, 5.0, 10.0, 20.0])
        token_ids = torch.tensor([7, 7, 3, 7, 7])
        expected = {
            _MeanMax(1): [1.0, 3.0, 5.0, 10.0, 20.0],
            _MeanMax(2): [1.0, 2.0, 4.0, 7.5, 15.0],
        }
        hidden = torch.zeros(5, HIDDEN)
        hidden[:, 0] = scores
        weight = torch.zeros(1, HIDDEN)
        weight[0, 0] = 1.0
        for aggregation, values in expected.items():
            with self.subTest(aggregation=aggregation):
                probe = Probe(
                    weight.to(self.device),
                    torch.zeros(1, device=self.device),
                    aggregation,
                )
                want = torch.tensor(values, device=self.device).unsqueeze(1)
                packed, ids, cu = _pack([hidden], [token_ids], self.device)
                rows, _, _ = probe_fwd_prefill(probe, packed, ids, cu)
                torch.testing.assert_close(rows, want, atol=0, rtol=0)
                for split in range(6):
                    head, head_ids, head_cu = _pack(
                        [hidden[:split]], [token_ids[:split]], self.device
                    )
                    head_rows, state, _ = probe_fwd_prefill(probe, head, head_ids, head_cu)
                    tail, tail_ids, tail_cu = _pack(
                        [hidden[split:]], [token_ids[split:]], self.device
                    )
                    tail_rows, _, _ = probe_fwd_continual_prefill(
                        probe, tail, tail_ids, tail_cu, state
                    )
                    torch.testing.assert_close(
                        torch.cat((head_rows, tail_rows)), want, atol=0, rtol=0
                    )
                    decoded = [head_rows]
                    for t in range(split, 5):
                        step_rows, state = probe_fwd_decode(
                            probe, packed[t : t + 1], ids[t : t + 1], state
                        )
                        decoded.append(step_rows)
                    torch.testing.assert_close(torch.cat(decoded), want, atol=0, rtol=0)

    def test_chunked_and_decoded_match_one_shot(self):
        lengths = (0, 5, 20, 700)
        decode_steps = 20
        for aggregation in AGGREGATIONS:
            with self.subTest(aggregation=aggregation):
                probe = _probe(aggregation, self.device)
                hidden_seqs, id_seqs = self._sequences([n + decode_steps for n in lengths], seed=1)
                rng = random.Random(aggregation.__repr__())
                cuts = [sorted(rng.randint(0, n) for _ in range(3)) for n in lengths]
                pieces = [
                    [b - a for a, b in zip([0] + c, c + [n], strict=False)]
                    for c, n in zip(cuts, lengths, strict=False)
                ]
                got = [[] for _ in lengths]
                starts = [0] * len(lengths)
                state = None
                for round_index in range(4):
                    hidden_chunks, id_chunks = [], []
                    for i, (sequence, sequence_ids) in enumerate(
                        zip(hidden_seqs, id_seqs, strict=False)
                    ):
                        size = pieces[i][round_index]
                        hidden_chunks.append(sequence[starts[i] : starts[i] + size])
                        id_chunks.append(sequence_ids[starts[i] : starts[i] + size])
                        starts[i] += size
                    hidden, ids, cu = _pack(hidden_chunks, id_chunks, self.device)
                    if state is None:
                        rows, state, _ = probe_fwd_prefill(probe, hidden, ids, cu)
                    else:
                        rows, state, _ = probe_fwd_continual_prefill(probe, hidden, ids, cu, state)
                    for i, chunk_rows in enumerate(sequence_rows(rows, cu)):
                        got[i].append(chunk_rows)
                for step in range(decode_steps):
                    hidden = torch.stack(
                        [sequence[lengths[i] + step] for i, sequence in enumerate(hidden_seqs)]
                    ).to(self.device)
                    ids = torch.stack(
                        [sequence[lengths[i] + step] for i, sequence in enumerate(id_seqs)]
                    ).to(self.device)
                    rows, state = probe_fwd_decode(probe, hidden, ids, state)
                    for i in range(len(lengths)):
                        got[i].append(rows[i : i + 1])

                full_hidden, full_ids, full_cu = _pack(hidden_seqs, id_seqs, self.device)
                _, full_state, _ = probe_fwd_prefill(probe, full_hidden, full_ids, full_cu)
                torch.testing.assert_close(state, full_state, **TOLERANCE)
                for pieces_rows, sequence, sequence_ids in zip(
                    got, hidden_seqs, id_seqs, strict=False
                ):
                    torch.testing.assert_close(
                        torch.cat(pieces_rows).double().cpu(),
                        self._expected(probe, sequence, sequence_ids),
                        **TOLERANCE,
                    )

    def test_checkpoints_resume_exactly(self):
        lengths = (3, 40, 300)
        for aggregation in AGGREGATIONS:
            with self.subTest(aggregation=aggregation):
                probe = _probe(aggregation, self.device)
                hidden_seqs, id_seqs = self._sequences(lengths, seed=2)
                hidden, ids, cu = _pack(
                    [sequence[: n // 2] for sequence, n in zip(hidden_seqs, lengths, strict=False)],
                    [sequence[: n // 2] for sequence, n in zip(id_seqs, lengths, strict=False)],
                    self.device,
                )
                bounds = cu.tolist()
                checkpoint_rows = torch.arange(bounds[-1], device=self.device)
                _, head_state, checkpoints = probe_fwd_prefill(
                    probe, hidden, ids, cu, checkpoint_rows=checkpoint_rows
                )
                for i in range(len(lengths)):
                    if bounds[i + 1] > bounds[i]:
                        torch.testing.assert_close(
                            checkpoints[bounds[i + 1] - 1], head_state[i], **TOLERANCE
                        )
                for i, (sequence, sequence_ids) in enumerate(
                    zip(hidden_seqs, id_seqs, strict=False)
                ):
                    expected = self._expected(probe, sequence, sequence_ids)
                    for end in range(bounds[i], bounds[i + 1]):
                        prefix = end - bounds[i] + 1
                        rest_hidden, rest_ids, rest_cu = _pack(
                            [sequence[prefix:]], [sequence_ids[prefix:]], self.device
                        )
                        rows, _, _ = probe_fwd_continual_prefill(
                            probe,
                            rest_hidden,
                            rest_ids,
                            rest_cu,
                            checkpoints[end : end + 1].contiguous(),
                        )
                        torch.testing.assert_close(
                            rows.double().cpu(), expected[prefix:], **TOLERANCE
                        )

    def test_initial_state_continual_equals_prefill(self):
        for aggregation in AGGREGATIONS:
            with self.subTest(aggregation=aggregation):
                probe = _probe(aggregation, self.device)
                hidden, ids, cu = _pack(*self._sequences((7, 0, 33)), self.device)
                rows, state, _ = probe_fwd_prefill(probe, hidden, ids, cu)
                initial_rows, initial_state, _ = probe_fwd_continual_prefill(
                    probe, hidden, ids, cu, probe.initial_state(3)
                )
                torch.testing.assert_close(initial_rows, rows, **TOLERANCE)
                torch.testing.assert_close(initial_state, state, **TOLERANCE)

    def test_inputs_are_not_modified(self):
        for aggregation in AGGREGATIONS:
            with self.subTest(aggregation=aggregation):
                probe = _probe(aggregation, self.device)
                hidden, ids, cu = _pack(*self._sequences((9, 30)), self.device)
                _, state, _ = probe_fwd_prefill(probe, hidden, ids, cu)
                before, hidden_before, ids_before = state.clone(), hidden.clone(), ids.clone()
                probe_fwd_continual_prefill(probe, hidden, ids, cu, state)
                probe_fwd_decode(probe, hidden[:2].contiguous(), ids[:2], state)
                torch.testing.assert_close(state, before, atol=0, rtol=0)
                torch.testing.assert_close(hidden, hidden_before, atol=0, rtol=0)
                torch.testing.assert_close(ids, ids_before, atol=0, rtol=0)

    def test_prefill_does_not_synchronize(self):
        for aggregation in AGGREGATIONS:
            with self.subTest(aggregation=aggregation):
                probe = _probe(aggregation, self.device)
                hidden, ids, cu = _pack(*self._sequences((5, 0, 300)), self.device)
                checkpoint_rows = torch.tensor([0, 4, 304], device=self.device)

                def run(
                    probe=probe, hidden=hidden, ids=ids, cu=cu, checkpoint_rows=checkpoint_rows
                ):
                    _, state, _ = probe_fwd_prefill(
                        probe, hidden, ids, cu, checkpoint_rows=checkpoint_rows
                    )
                    probe_fwd_continual_prefill(
                        probe, hidden, ids, cu, state, checkpoint_rows=checkpoint_rows
                    )

                run()
                torch.cuda.synchronize()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    run()
                finally:
                    torch.cuda.set_sync_debug_mode("default")

    def test_fold_takes_scores_from_the_caller(self):
        for aggregation in AGGREGATIONS:
            with self.subTest(aggregation=aggregation):
                probe = _probe(aggregation, self.device)
                hidden, ids, cu = _pack(*self._sequences((0, 6, 40)), self.device)
                scores = score_linear_probe(hidden, probe.weight, probe.bias)
                checkpoint_rows = torch.tensor([0, 5, 45], device=self.device)
                want = probe_fwd_prefill(probe, hidden, ids, cu, checkpoint_rows=checkpoint_rows)
                got = probe_fold_prefill(probe, scores, ids, cu, checkpoint_rows=checkpoint_rows)
                for got_part, want_part in zip(got, want, strict=False):
                    torch.testing.assert_close(got_part, want_part, atol=0, rtol=0)
                state = want[1]
                want = probe_fwd_continual_prefill(probe, hidden, ids, cu, state)
                got = probe_fold_continual_prefill(probe, scores, ids, cu, state)
                for got_part, want_part in zip(got, want, strict=False):
                    torch.testing.assert_close(got_part, want_part, atol=0, rtol=0)
                step = hidden[:3]
                step_scores = score_linear_probe(step, probe.weight, probe.bias)
                want = probe_fwd_decode(probe, step, ids[:3], state)
                got = probe_fold_decode(probe, step_scores, ids[:3], state)
                for got_part, want_part in zip(got, want, strict=False):
                    torch.testing.assert_close(got_part, want_part, atol=0, rtol=0)
        probe = _probe(_MeanMax(4), self.device)
        for bad in (
            scores.to(torch.bfloat16),
            scores[:, :2],
            scores.t().contiguous().t(),
            scores.cpu(),
        ):
            with (
                self.subTest(bad=(bad.dtype, tuple(bad.shape), bad.stride())),
                self.assertRaises(ValueError),
            ):
                probe_fold_prefill(probe, bad, ids, cu)

    def test_fold_lengths_keep_only_leading_rows(self):
        heads = (10, 20, 5, 40)
        chunk = (4, 7, 7, 30)
        folds = (0, 3, 7, 12)
        for aggregation in AGGREGATIONS:
            with self.subTest(aggregation=aggregation):
                probe = _probe(aggregation, self.device)
                head_hidden, head_ids = self._sequences(heads, seed=4)
                _, state, _ = probe_fwd_prefill(probe, *_pack(head_hidden, head_ids, self.device))
                chunk_hidden, chunk_ids = self._sequences(chunk, seed=5)
                hidden, ids, cu = _pack(chunk_hidden, chunk_ids, self.device)
                scores = score_linear_probe(hidden, probe.weight, probe.bias)
                fold_lengths = torch.tensor(folds, device=self.device)
                rows, partial_state, _ = probe_fold_continual_prefill(
                    probe, scores, ids, cu, state, fold_lengths=fold_lengths
                )
                kept_hidden, kept_ids, kept_cu = _pack(
                    [h[:n] for h, n in zip(chunk_hidden, folds, strict=False)],
                    [i[:n] for i, n in zip(chunk_ids, folds, strict=False)],
                    self.device,
                )
                kept_rows, kept_state, _ = probe_fwd_continual_prefill(
                    probe, kept_hidden, kept_ids, kept_cu, state
                )
                torch.testing.assert_close(partial_state, kept_state, **TOLERANCE)
                for got, want, n in zip(
                    sequence_rows(rows, cu), sequence_rows(kept_rows, kept_cu), folds, strict=False
                ):
                    torch.testing.assert_close(got[:n], want, **TOLERANCE)

                torch.cuda.synchronize()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    probe_fold_continual_prefill(
                        probe, scores, ids, cu, state, fold_lengths=fold_lengths
                    )
                finally:
                    torch.cuda.set_sync_debug_mode("default")
        with self.assertRaises(ValueError):
            probe_fold_continual_prefill(
                probe, scores, ids, cu, state, fold_lengths=fold_lengths[:3]
            )

    def test_decode_kernel_matches_the_packed_fold(self):
        from goodfire_inference.api import _fold

        lengths = (0, 1, 3, 4, 15, 16, 17, 40)
        generator = torch.Generator().manual_seed(9)
        for aggregation in AGGREGATIONS:
            with self.subTest(aggregation=aggregation):
                probe = _probe(aggregation, self.device)
                hidden_seqs, id_seqs = self._sequences(lengths, seed=8)
                hidden, ids, cu = _pack(hidden_seqs, id_seqs, self.device)
                _, state, _ = probe_fwd_prefill(probe, hidden, ids, cu)
                batch = len(lengths)
                for _ in range(20):
                    step = torch.randn(batch, HIDDEN, generator=generator)
                    step_ids = torch.randint(VOCAB, (batch,), generator=generator).to(self.device)
                    scores = score_linear_probe(step.to(self.device), probe.weight, probe.bias)
                    want_rows, want_state, _ = _fold(
                        probe,
                        scores,
                        step_ids,
                        torch.arange(batch + 1, dtype=torch.int32, device=self.device),
                        state,
                        None,
                        None,
                    )
                    rows, new_state = probe_fold_decode(probe, scores, step_ids, state)
                    torch.testing.assert_close(rows, want_rows, **TOLERANCE)
                    torch.testing.assert_close(new_state, want_state, **TOLERANCE)
                    state = new_state

    def test_decode_reads_input_ids_by_stride(self):
        probes = [_probe(aggregation, self.device) for aggregation in AGGREGATIONS]
        probes.append(_span_probe(self.device))
        ids = torch.tensor([1, 2, SPAN_OPEN, 4], device=self.device)
        filler = torch.full_like(ids, SPAN_CLOSE)
        strided = torch.stack((ids, filler), 1)[:, 0]
        self.assertEqual(strided.stride(), (2,))
        for probe in probes:
            with self.subTest(aggregation=probe._aggregation):
                scores = score_linear_probe(
                    torch.randn(len(ids), HIDDEN, device=self.device),
                    probe.weight,
                    probe.bias,
                )
                state = probe.initial_state(len(ids))
                rows, new_state = probe_fold_decode(probe, scores, strided, state)
                want_rows, want_state = probe_fold_decode(probe, scores, ids, state)
                torch.testing.assert_close(rows, want_rows, atol=0, rtol=0, equal_nan=True)
                torch.testing.assert_close(
                    _specified_state(probe, new_state),
                    _specified_state(probe, want_state),
                    atol=0,
                    rtol=0,
                )

    def test_half_precision_hidden_is_scored_in_fp32(self):
        probe = _probe(_MeanMax(4), self.device)
        hidden, ids, cu = _pack(*self._sequences((10, 3)), self.device)
        hidden = hidden.to(torch.bfloat16)
        rows, _, _ = probe_fwd_prefill(probe, hidden, ids, cu)
        expected, _, _ = probe_fwd_prefill(probe, hidden.float(), ids, cu)
        torch.testing.assert_close(rows, expected, atol=0, rtol=0)

    def test_invalid_inputs_fail_loudly(self):
        probe = _probe(_MeanMax(4), self.device)
        hidden, ids, cu = _pack(*self._sequences((4,)), self.device)
        with self.assertRaises(ValueError):
            _MeanMax(1025)
        with self.assertRaises(ValueError):
            _MeanMax(0)
        with self.assertRaises(ValueError):
            probe_fwd_continual_prefill(
                probe, hidden, ids, cu, torch.zeros(1, 3, device=self.device)
            )
        with self.assertRaises(ValueError):
            probe_fwd_prefill(probe, hidden, ids, cu.cpu())
        with self.assertRaises(ValueError):
            probe_fwd_prefill(
                probe,
                hidden,
                ids,
                cu,
                checkpoint_rows=torch.tensor([0], dtype=torch.int32, device=self.device),
            )
        for bad_ids in (ids[:3], ids.float(), ids.cpu(), ids.unsqueeze(0)):
            with self.subTest(bad_ids=bad_ids), self.assertRaises(ValueError):
                probe_fwd_prefill(probe, hidden, bad_ids, cu)
        with self.assertRaises(ValueError):
            probe_fwd_decode(probe, hidden[:2], ids[:1], probe.initial_state(2))

    def test_state_metadata(self):
        for agg in (_MeanMax(1), _MeanMax(16)):
            probe = _probe(agg, self.device)
            self.assertGreater(probe.state_width, 0)
            state = probe.initial_state(3)
            self.assertEqual(tuple(state.shape), (3, probe.state_width))
            self.assertEqual(state.dtype, torch.float32)
            self.assertEqual(state.device.type, self.device.type)

    def test_checkpoint_sets_aggregation(self):
        configs = (
            ({"type": "meanmax", "window": 1, "reset": "never"}, _MeanMax(1)),
            ({"type": "meanmax", "window": 4, "reset": "never"}, _MeanMax(4)),
            ({"type": "meanmax", "window": 16, "reset": "never"}, _MeanMax(16)),
        )
        hidden, ids, cu = _pack(*self._sequences((7, 40)), self.device)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "probe.pt"
            for config, aggregation in configs:
                with self.subTest(config=config):
                    probe = _probe(aggregation, self.device)
                    checkpoint = {"weight": probe.weight.cpu(), "bias": probe.bias.cpu()}
                    torch.save({**checkpoint, "aggregation": config}, path)
                    loaded = Probe.load(path, self.device)
                    in_memory = Probe.from_checkpoint(
                        {**checkpoint, "aggregation": config}, self.device
                    )
                    expected, _, _ = probe_fwd_prefill(probe, hidden, ids, cu)
                    for candidate in (loaded, in_memory):
                        rows, _, _ = probe_fwd_prefill(candidate, hidden, ids, cu)
                        torch.testing.assert_close(rows, expected, atol=0, rtol=0)

    def test_aggregation_is_private(self):
        probe = _probe(_MeanMax(16), self.device)
        self.assertFalse(hasattr(probe, "aggregation"))
        self.assertNotIn("MeanMax", repr(probe))
        self.assertFalse({"MeanMax", "Covariance"} & set(dir(goodfire_inference)))
        with self.assertRaises(TypeError):
            Probe(probe.weight, probe.bias)

    def test_checkpoint_without_valid_aggregation_fails_loudly(self):
        tensors = {"weight": torch.randn(OUTPUTS, HIDDEN), "bias": torch.randn(OUTPUTS)}
        bad = [
            (tensors, ValueError),
            ({**tensors, "aggregation": "meanmax"}, ValueError),
            ({**tensors, "aggregation": {"type": "sum"}}, ValueError),
            ({**tensors, "aggregation": {"type": "unknown", "window": 4}}, ValueError),
            ({**tensors, "aggregation": {"type": "meanmax", "window": 0, "reset": "never"}}, ValueError),
            ({**tensors, "aggregation": {"type": "meanmax", "window": 1025, "reset": "never"}}, ValueError),
            ({**tensors, "aggregation": {"type": "meanmax", "window": 16.0, "reset": "never"}}, ValueError),
            ({**tensors, "aggregation": {"type": "meanmax", "window": 4, "reset": "turns"}}, ValueError),
            (
                {**tensors, "weight": [[0.0] * HIDDEN], "aggregation": {"type": "meanmax", "window": 4, "reset": "never"}},
                TypeError,
            ),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "probe.pt"
            for checkpoint, error in bad:
                with self.subTest(checkpoint=checkpoint):
                    torch.save(checkpoint, path)
                    with self.assertRaises(error):
                        Probe.load(path, self.device)
                    with self.assertRaises(error):
                        Probe.from_checkpoint(checkpoint, self.device)


def _member(aggregation, outputs: int, seed: int, device=DEVICE) -> Probe:
    generator = torch.Generator().manual_seed(seed)
    return Probe(
        torch.randn(outputs, HIDDEN, generator=generator).to(device),
        torch.randn(outputs, generator=generator).to(device),
        aggregation,
    )


# members 0 and 2 share an aggregation, as do 1 and 5: 4 distinct aggregations total.
SET_MEMBERS = (
    (_MeanMax(4), 3),
    (_MeanMax(1), 1),
    (_MeanMax(4), 2),
    (_MeanMax(8), 1),
    (_MeanMax(16), 1),
    (_MeanMax(1), 2),
)


class ProbeSetTest(unittest.TestCase):
    device = DEVICE

    def _members(self) -> list[Probe]:
        return [
            _member(aggregation, outputs, seed, self.device)
            for seed, (aggregation, outputs) in enumerate(SET_MEMBERS)
        ]

    def test_set_folds_like_its_members(self):
        members = self._members()
        probe_set = ProbeSet(members)
        bounds = [0]
        for member in members:
            bounds.append(bounds[-1] + member.output_width)
        self.assertEqual(probe_set.output_width, bounds[-1])

        generator = torch.Generator().manual_seed(6)

        def chunk(lengths):
            hidden = [torch.randn(n, HIDDEN, generator=generator) for n in lengths]
            ids = [torch.randint(VOCAB, (n,), generator=generator) for n in lengths]
            packed, packed_ids, cu = _pack(hidden, ids, self.device)
            scores = score_linear_probe(packed, probe_set.weight, probe_set.bias)
            return scores, packed_ids, cu

        def columns(scores, i):
            return scores[:, bounds[i] : bounds[i + 1]].contiguous()

        def assert_members_match(set_rows, member_rows, keep=None):
            for i, rows in enumerate(member_rows):
                got = columns(set_rows, i)
                if keep is not None:
                    got, rows = got[keep], rows[keep]
                torch.testing.assert_close(got, rows, **TOLERANCE)

        scores, ids, cu = chunk((5, 0, 40))
        checkpoint_rows = torch.tensor([2, 30], device=self.device)
        set_rows, set_state, set_checkpoints = probe_fold_prefill(
            probe_set, scores, ids, cu, checkpoint_rows=checkpoint_rows
        )
        self.assertEqual(tuple(set_state.shape), (3, probe_set.state_width))
        self.assertEqual(tuple(set_checkpoints.shape), (2, probe_set.state_width))
        member_out = [
            probe_fold_prefill(m, columns(scores, i), ids, cu, checkpoint_rows=checkpoint_rows)
            for i, m in enumerate(members)
        ]
        assert_members_match(set_rows, [out[0] for out in member_out])
        member_states = [out[1] for out in member_out]

        scores, ids, cu = chunk((6, 3, 8))
        fold_lengths = torch.tensor([6, 0, 4], device=self.device)
        set_rows, set_state, _ = probe_fold_continual_prefill(
            probe_set, scores, ids, cu, set_state, fold_lengths=fold_lengths
        )
        member_out = [
            probe_fold_continual_prefill(
                m, columns(scores, i), ids, cu, member_states[i], fold_lengths=fold_lengths
            )
            for i, m in enumerate(members)
        ]
        kept = torch.tensor([True] * 6 + [False] * 3 + [True] * 4 + [False] * 4, device=self.device)
        assert_members_match(set_rows, [out[0] for out in member_out], kept)
        member_states = [out[1] for out in member_out]

        for _ in range(3):
            scores, ids, _ = chunk((1, 1, 1))
            set_rows, set_state = probe_fold_decode(probe_set, scores, ids, set_state)
            member_out = [
                probe_fold_decode(m, columns(scores, i), ids, member_states[i])
                for i, m in enumerate(members)
            ]
            assert_members_match(set_rows, [out[0] for out in member_out])
            member_states = [out[1] for out in member_out]

    def test_set_resumes_from_its_checkpoints(self):
        members = self._members()
        probe_set = ProbeSet(members)
        generator = torch.Generator().manual_seed(7)
        hidden = [torch.randn(n, HIDDEN, generator=generator) for n in (12, 30)]
        ids = [torch.randint(VOCAB, (n,), generator=generator) for n in (12, 30)]
        packed, packed_ids, cu = _pack(hidden, ids, self.device)
        expected, _, _ = probe_fwd_prefill(probe_set, packed, packed_ids, cu)
        head, head_ids, head_cu = _pack([h[:5] for h in hidden], [i[:5] for i in ids], self.device)
        _, _, checkpoints = probe_fwd_prefill(
            probe_set,
            head,
            head_ids,
            head_cu,
            checkpoint_rows=torch.tensor([4, 9], device=self.device),
        )
        rest, rest_ids, rest_cu = _pack([h[5:] for h in hidden], [i[5:] for i in ids], self.device)
        rows, _, _ = probe_fwd_continual_prefill(probe_set, rest, rest_ids, rest_cu, checkpoints)
        for got, want in zip(
            sequence_rows(rows, rest_cu), sequence_rows(expected, cu), strict=False
        ):
            torch.testing.assert_close(got, want[5:], **TOLERANCE)
        for i, member in enumerate(members):
            start = sum(m.output_width for m in members[:i])
            member_rows, _, _ = probe_fwd_prefill(member, packed, packed_ids, cu)
            torch.testing.assert_close(
                expected[:, start : start + member.output_width], member_rows, **TOLERANCE
            )

    def test_decode_launches_one_kernel_per_aggregation(self):
        probe_set = ProbeSet(self._members())
        batch = 4
        scores = torch.randn(batch, probe_set.output_width, device=self.device)
        ids = torch.randint(VOCAB, (batch,), device=self.device)
        state = probe_set.initial_state(batch)
        probe_fold_decode(probe_set, scores, ids, state)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profile:
            probe_fold_decode(probe_set, scores, ids, state)
            torch.cuda.synchronize()
        kernels = [
            event.name
            for event in profile.events()
            if event.device_type == torch.autograd.DeviceType.CUDA
        ]
        self.assertEqual(len(kernels), 4, kernels)
        self.assertTrue(all("decode_kernel" in name for name in kernels), kernels)

    def test_set_members_must_agree(self):
        members = self._members()
        with self.assertRaises(TypeError):
            ProbeSet([])
        wider = Probe(
            torch.randn(1, HIDDEN + 1, device=self.device),
            torch.randn(1, device=self.device),
            _MeanMax(4),
        )
        with self.assertRaises(ValueError):
            ProbeSet([members[0], wider])
        text = repr(ProbeSet(members))
        self.assertNotIn("MeanMax", text)
        self.assertNotIn("_groups", text)


HALF = 16
READOUTS = 4
POSITIVE = (1, 3)
SPAN_OPEN, SPAN_CLOSE = 7, 8


def _span_aggregation(seed: int = 0, span_patterns=None) -> _Covariance:
    generator = torch.Generator().manual_seed(seed)
    return _Covariance(
        torch.randn(READOUTS, HALF, HALF, generator=generator),
        torch.randn(READOUTS, generator=generator),
        POSITIVE,
        span_patterns,
    )


def _span_probe(device=DEVICE, seed: int = 0, shared: bool = False) -> Probe:
    generator = torch.Generator().manual_seed(seed + 1)
    rows = HALF if shared else 2 * HALF
    return Probe(
        torch.randn(rows, HIDDEN, generator=generator).to(device),
        torch.randn(rows, generator=generator).to(device),
        _span_aggregation(seed),
        ({SPAN_OPEN}, {SPAN_CLOSE}),
    )


def _span_reference(scores, token_ids, aggregation) -> torch.Tensor:
    return covariance_reference(scores, token_ids, aggregation, (SPAN_OPEN,), (SPAN_CLOSE,))


OPENING, CLOSING = (20, 22, 23), (21, 22, 24)
PATTERN_VOCAB = 26
PATTERN_PIECES = (OPENING, CLOSING, OPENING[:2], CLOSING[:2], OPENING[1:], CLOSING[1:])


def _pattern_ids(length: int, generator: torch.Generator) -> torch.Tensor:
    return pattern_ids(length, generator, PATTERN_PIECES, PATTERN_VOCAB, splice_prob=0.3)


def _pattern_reference(intermediates, token_ids, aggregation) -> torch.Tensor:
    return covariance_reference(intermediates, token_ids, aggregation, OPENING, CLOSING)


class CovarianceProbeTest(unittest.TestCase):
    device = DEVICE

    def _sequences(self, lengths, seed=0):
        generator = torch.Generator().manual_seed(seed)
        hidden = [torch.randn(length, HIDDEN, generator=generator) for length in lengths]
        ids = [torch.randint(12, (length,), generator=generator) for length in lengths]
        return hidden, ids

    def test_prefill_matches_reference(self):
        for shared, dtype in product((False, True), (torch.float32, torch.bfloat16, torch.float16)):
            with self.subTest(shared=shared, dtype=dtype):
                probe = _span_probe(self.device, shared=shared)
                self.assertEqual(probe.intermediate_width, HALF if shared else 2 * HALF)
                hidden_seqs, id_seqs = self._sequences((0, 1, 3, 17, 600))
                hidden_seqs = [h.to(dtype) for h in hidden_seqs]
                hidden, ids, cu = _pack(hidden_seqs, id_seqs, self.device)
                rows, state, _ = probe_fwd_prefill(probe, hidden, ids, cu)
                self.assertEqual(tuple(state.shape), (5, probe.state_width))
                weight, bias = probe.weight.double().cpu(), probe.bias.double().cpu()
                for got, h, i in zip(sequence_rows(rows, cu), hidden_seqs, id_seqs, strict=False):
                    want = _span_reference(h.float().double() @ weight.T + bias, i, probe._aggregation).float()
                    torch.testing.assert_close(got.cpu(), want, equal_nan=True, atol=1e-3, rtol=1e-3)

    def test_scores_only_close_tokens_and_the_count_ends_with_the_span(self):
        probe = _span_probe(self.device)
        ids = torch.tensor([1, 2, SPAN_OPEN, 3, SPAN_CLOSE, 4, SPAN_OPEN, 6, 9])
        hidden = torch.randn(len(ids), HIDDEN)
        rows, state, _ = probe_fwd_prefill(probe, *_pack([hidden], [ids], self.device))
        rows = rows.cpu()
        self.assertFalse(torch.isnan(rows[4]).any())
        self.assertTrue(torch.isnan(rows[[0, 1, 2, 3, 5, 6, 7, 8]]).all())
        self.assertEqual(state[0, -1].item(), 3.0)
        step = torch.randn(1, HIDDEN, device=self.device)
        rows, state = probe_fwd_decode(
            probe, step, torch.tensor([SPAN_CLOSE], device=self.device), state
        )
        self.assertFalse(torch.isnan(rows).any())
        self.assertEqual(state[0, -1].item(), 0.0)
        rows, state = probe_fwd_decode(probe, step, torch.tensor([5], device=self.device), state)
        self.assertTrue(torch.isnan(rows).all())
        self.assertEqual(state[0, -1].item(), 0.0)
        # dead sums may hold anything; a new span starts from zero regardless
        state[:, :-1] = float("nan")
        rows, state = probe_fwd_decode(
            probe, step, torch.tensor([SPAN_OPEN], device=self.device), state
        )
        self.assertEqual(state[0, -1].item(), 1.0)
        self.assertTrue(torch.isfinite(state[0, :-1]).all())

    def test_a_request_that_ends_after_a_close_carries_no_span(self):
        probe = _span_probe(self.device)
        ids = torch.tensor([SPAN_OPEN, 3, SPAN_CLOSE, 4])
        hidden = torch.randn(len(ids), HIDDEN)
        _, state, checkpoints = probe_fwd_prefill(
            probe,
            *_pack([hidden], [ids], self.device),
            checkpoint_rows=torch.tensor([3], device=self.device),
        )
        self.assertEqual(state[0, -1].item(), 0.0)
        self.assertEqual(checkpoints[0, -1].item(), 0.0)
        more = torch.tensor([5, SPAN_CLOSE])
        rows, _, _ = probe_fwd_continual_prefill(
            probe, *_pack([torch.randn(2, HIDDEN)], [more], self.device), state
        )
        self.assertTrue(torch.isnan(rows).all())
        rows, _ = probe_fwd_decode(
            probe,
            torch.randn(1, HIDDEN, device=self.device),
            torch.tensor([SPAN_CLOSE], device=self.device),
            state,
        )
        self.assertTrue(torch.isnan(rows).all())

    def test_negative_ids_open_nothing_and_a_bad_readout_is_refused(self):
        probe = _span_probe(self.device)
        ids = torch.tensor([-1, 3, -1])
        rows, state, _ = probe_fwd_prefill(
            probe, *_pack([torch.randn(3, HIDDEN)], [ids], self.device)
        )
        self.assertTrue(torch.isnan(rows).all())
        self.assertEqual(state[0, -1].item(), 0.0)
        with self.assertRaises(ValueError):
            _Covariance(torch.randn(READOUTS, 24, 24), torch.randn(READOUTS), POSITIVE)

    def test_chunked_and_decoded_match_one_shot(self):
        for shared in (False, True):
            with self.subTest(shared=shared):
                probe = _span_probe(self.device, shared=shared)
                lengths = (5, 30, 64)
                hidden_seqs, id_seqs = self._sequences(lengths, seed=2)
                hidden, ids, cu = _pack(hidden_seqs, id_seqs, self.device)
                want, want_state, _ = probe_fwd_prefill(probe, hidden, ids, cu)
                split = (2, 11, 40)
                first = _pack(
                    [h[:n] for h, n in zip(hidden_seqs, split, strict=False)],
                    [i[:n] for i, n in zip(id_seqs, split, strict=False)],
                    self.device,
                )
                rows_a, state, _ = probe_fwd_prefill(probe, *first)
                rest = [(h[n:], i[n:]) for h, i, n in zip(hidden_seqs, id_seqs, split, strict=False)]
                decoded = [[] for _ in lengths]
                for t in range(max(len(h) for h, _ in rest)):
                    alive = [b for b, (h, _) in enumerate(rest) if t < len(h)]
                    step_hidden = torch.stack([rest[b][0][t] for b in alive]).to(self.device)
                    step_ids = torch.stack([rest[b][1][t] for b in alive]).to(self.device)
                    rows, new_state = probe_fwd_decode(probe, step_hidden, step_ids, state[alive])
                    state = state.clone()
                    state[alive] = new_state
                    for k, b in enumerate(alive):
                        decoded[b].append(rows[k])
                torch.testing.assert_close(
                    _specified_state(probe, state),
                    _specified_state(probe, want_state),
                    atol=1e-3,
                    rtol=1e-4,
                )
                for b, (got_a, full) in enumerate(
                    zip(sequence_rows(rows_a, first[2]), sequence_rows(want, cu), strict=False)
                ):
                    got = torch.cat([got_a] + [r.unsqueeze(0) for r in decoded[b]])
                    torch.testing.assert_close(got, full, equal_nan=True, atol=1e-3, rtol=1e-4)

    def test_set_with_legacy_span_probe_and_refusal_to_mix_with_patterns(self):
        linear = _probe(_MeanMax(4), self.device)
        span = _span_probe(self.device, shared=True)
        probe_set = ProbeSet([linear, span])
        self.assertEqual(
            (probe_set.intermediate_width, probe_set.output_width), (OUTPUTS + HALF, OUTPUTS + 1)
        )
        hidden, ids, cu = _pack(*self._sequences((7, 25), seed=6), self.device)
        rows, state, _ = probe_fwd_prefill(probe_set, hidden, ids, cu)
        linear_rows, _, _ = probe_fwd_prefill(linear, hidden, ids, cu)
        span_rows, _, _ = probe_fwd_prefill(span, hidden, ids, cu)
        torch.testing.assert_close(
            rows, torch.cat((linear_rows, span_rows), 1), atol=0, rtol=0, equal_nan=True
        )
        step = torch.randn(2, HIDDEN, device=self.device)
        step_ids = torch.tensor([SPAN_CLOSE, 3], device=self.device)
        got, _ = probe_fwd_decode(probe_set, step, step_ids, state)
        want_span, _ = probe_fwd_decode(
            span, step, step_ids, state[:, linear.state_width :].contiguous()
        )
        torch.testing.assert_close(got[:, -1:], want_span, atol=0, rtol=0, equal_nan=True)
        patterned = Probe(span.weight, span.bias, _span_aggregation(span_patterns=(OPENING, CLOSING)))
        with self.assertRaises(ValueError):
            ProbeSet([patterned, span])

    def test_checkpoint_loads_and_refuses_all_positive(self):
        probe = _span_probe(self.device)
        aggregation = _span_aggregation()
        checkpoint = {
            "weight": probe.weight.cpu(),
            "bias": probe.bias.cpu(),
            "aggregation": {
                "type": "covariance",
                "readout": aggregation.readout,
                "bias": aggregation.bias,
                "positive": list(POSITIVE),
            },
        }
        loaded = Probe.from_checkpoint(checkpoint, self.device, span_token_ids=({SPAN_OPEN}, {SPAN_CLOSE}))
        self.assertEqual(loaded.state_width, HALF**2 + 1)
        with self.assertRaises(ValueError):
            Probe.from_checkpoint(
                {**checkpoint, "aggregation": {**checkpoint["aggregation"], "positive": [0, 1, 2, 3]}},
                self.device,
                span_token_ids=({SPAN_OPEN}, {SPAN_CLOSE}),
            )


class SpanPatternTest(unittest.TestCase):
    device = DEVICE

    def _probe(self, shared: bool = False, span_patterns=(OPENING, CLOSING)) -> Probe:
        tokens = _span_probe(self.device, shared=shared)
        return Probe(tokens.weight, tokens.bias, _span_aggregation(span_patterns=span_patterns))

    def _sequences(self, lengths, seed):
        generator = torch.Generator().manual_seed(seed)
        hidden = [torch.randn(n, HIDDEN, generator=generator) for n in lengths]
        return hidden, [_pattern_ids(n, generator) for n in lengths]

    def _assert_states_match(self, got, want, probe):
        width = HALF * HALF
        got = got.reshape(-1, probe.state_width)
        want = want.reshape(-1, probe.state_width)
        exact = slice(width, width + 3)
        torch.testing.assert_close(got[:, exact], want[:, exact], atol=0, rtol=0)
        torch.testing.assert_close(got[:, width + 3 :], want[:, width + 3 :], atol=1e-5, rtol=1e-5)
        live = want[:, width : width + 1] > 0
        torch.testing.assert_close(
            torch.where(live, got[:, :width], 0.0),
            torch.where(live, want[:, :width], 0.0),
            atol=1e-3,
            rtol=1e-4,
        )

    def test_prefill_matches_reference(self):
        for shared in (False, True):
            probe = self._probe(shared)
            hidden_seqs, id_seqs = self._sequences((0, 1, 3, 17, 600), seed=0)
            hidden, ids, cu = _pack(hidden_seqs, id_seqs, self.device)
            rows, _, _ = probe_fwd_prefill(probe, hidden, ids, cu)
            self.assertGreaterEqual(int(torch.isfinite(rows).sum()), 10)
            weight, bias = probe.weight.double().cpu(), probe.bias.double().cpu()
            for got, h, i in zip(sequence_rows(rows, cu), hidden_seqs, id_seqs, strict=False):
                want = _pattern_reference(h.double() @ weight.T + bias, i, probe._aggregation)
                with self.subTest(shared=shared):
                    torch.testing.assert_close(
                        got.cpu(), want.float(), equal_nan=True, atol=1e-3, rtol=1e-3
                    )

    def _assert_calls_match_reference(self, probe, calls):
        batch = len(calls[0][0])
        state = probe.initial_state(batch)
        pieces = [[] for _ in range(batch)]
        for lengths, ids, x, folded in calls:
            cu = torch.cat((torch.zeros(1, dtype=torch.int64), lengths.cumsum(0))).to(self.device)
            rows, state, _ = probe_fold_continual_prefill(
                probe, x, ids, cu, state, fold_lengths=folded
            )
            kept = lengths if folded is None else folded.cpu()
            for b, (start, n) in enumerate(zip(cu[:-1].tolist(), kept.tolist(), strict=False)):
                pieces[b].append(
                    (x[start : start + n], ids[start : start + n], rows[start : start + n])
                )
        x, ids, rows = ([torch.cat([piece[k] for piece in p]) for p in pieces] for k in range(3))
        for b in range(batch):
            want = _pattern_reference(x[b], ids[b], probe._aggregation)
            with self.subTest(request=b):
                torch.testing.assert_close(
                    rows[b].cpu(), want.float(), equal_nan=True, atol=1e-3, rtol=1e-3
                )
        cu = torch.tensor([0] + [len(i) for i in ids], device=self.device).cumsum(0)
        _, whole, _ = probe_fold_prefill(probe, torch.cat(x), torch.cat(ids), cu)
        self._assert_states_match(state, whole, probe)
        return sum(int(torch.isfinite(r).sum()) for r in rows)

    def _call(self, probe, lengths, ids, generator, partial):
        x = torch.randn(len(ids), probe.intermediate_width, generator=generator).to(self.device)
        folded = None
        if partial:
            folded = (
                (torch.rand(len(lengths), generator=generator) * (lengths + 1))
                .long()
                .to(self.device)
            )
        return lengths, ids.to(self.device), x, folded

    def test_short_calls_match_reference(self):
        for shared in (False, True):
            probe, generator, calls = self._probe(shared), torch.Generator().manual_seed(1), []
            for call in range(60):
                lengths = torch.randint(0, 9, (6,), generator=generator)
                ids = torch.cat([_pattern_ids(int(n), generator) for n in lengths])
                calls.append(self._call(probe, lengths, ids, generator, call % 2))
            with self.subTest(shared=shared):
                self.assertGreater(self._assert_calls_match_reference(probe, calls), 0)

    def test_long_calls_match_reference(self):
        for shared in (False, True):
            probe, generator, calls = self._probe(shared), torch.Generator().manual_seed(4), []
            for call in range(6):
                lengths = torch.randint(0, 400, (4,), generator=generator)
                ids = torch.randint(20, (int(lengths.sum()),), generator=generator)
                for at in torch.randint(len(ids) + 1, (6,), generator=generator).tolist():
                    piece = (OPENING, CLOSING)[int(torch.randint(2, (), generator=generator))]
                    ids[at : at + 3] = torch.tensor(piece)[: len(ids[at : at + 3])]
                calls.append(self._call(probe, lengths, ids, generator, call % 2))
            with self.subTest(shared=shared):
                self.assertGreater(self._assert_calls_match_reference(probe, calls), 0)

    def test_one_token_patterns_fold_as_span_token_ids(self):
        tokens = _span_probe(self.device)
        patterns = self._probe(span_patterns=((SPAN_OPEN,), (SPAN_CLOSE,)))
        self.assertEqual(patterns.state_width, tokens.state_width)
        generator = torch.Generator().manual_seed(3)
        hidden_seqs = [torch.randn(n, HIDDEN, generator=generator) for n in (5, 40)]
        id_seqs = [torch.randint(12, (n,), generator=generator) for n in (5, 40)]
        hidden, ids, cu = _pack(hidden_seqs, id_seqs, self.device)
        want_rows, want_state, _ = probe_fwd_prefill(tokens, hidden, ids, cu)
        rows, state, _ = probe_fwd_prefill(patterns, hidden, ids, cu)
        torch.testing.assert_close(rows, want_rows, atol=0, rtol=0, equal_nan=True)
        torch.testing.assert_close(
            _specified_state(patterns, state), _specified_state(tokens, want_state), atol=0, rtol=0
        )
        step = torch.randn(2, HIDDEN, device=self.device)
        step_ids = torch.tensor([SPAN_OPEN, SPAN_CLOSE], device=self.device)
        want_rows, _ = probe_fwd_decode(tokens, step, step_ids, state)
        rows, _ = probe_fwd_decode(patterns, step, step_ids, state)
        torch.testing.assert_close(rows, want_rows, atol=0, rtol=0, equal_nan=True)

    def test_decode_and_every_checkpoint_resume_as_one_prefill(self):
        for shared in (False, True):
            with self.subTest(shared=shared):
                probe = self._probe(shared)
                lengths = (9, 40, 120)
                hidden_seqs, id_seqs = self._sequences(lengths, seed=2)
                hidden, ids, cu = _pack(hidden_seqs, id_seqs, self.device)
                bounds = cu.tolist()
                every_row = torch.arange(bounds[-1], device=self.device)
                want, want_state, checkpoints = probe_fwd_prefill(
                    probe, hidden, ids, cu, checkpoint_rows=every_row
                )
                state = probe.initial_state(len(lengths))
                for t in range(max(lengths)):
                    alive = [b for b, n in enumerate(lengths) if t < n]
                    step_hidden = torch.stack([hidden_seqs[b][t] for b in alive]).to(self.device)
                    step_ids = torch.stack([id_seqs[b][t] for b in alive]).to(self.device)
                    rows, new_state = probe_fwd_decode(probe, step_hidden, step_ids, state[alive])
                    state = state.clone()
                    state[alive] = new_state
                    at = torch.tensor([bounds[b] + t for b in alive], device=self.device)
                    torch.testing.assert_close(rows, want[at], equal_nan=True, atol=1e-3, rtol=1e-4)
                    self._assert_states_match(new_state, checkpoints[at], probe)
                self._assert_states_match(state, want_state, probe)
                for b, n in enumerate(lengths):
                    resumed = _pack(
                        [hidden_seqs[b][r + 1 :] for r in range(n - 1)],
                        [id_seqs[b][r + 1 :] for r in range(n - 1)],
                        self.device,
                    )
                    rows, states, _ = probe_fwd_continual_prefill(
                        probe, *resumed, checkpoints[bounds[b] : bounds[b + 1] - 1].contiguous()
                    )
                    for r, got in enumerate(sequence_rows(rows, resumed[2])):
                        torch.testing.assert_close(
                            got,
                            want[bounds[b] + r + 1 : bounds[b + 1]],
                            equal_nan=True,
                            atol=1e-3,
                            rtol=1e-4,
                        )
                    self._assert_states_match(states, want_state[b].expand(n - 1, -1), probe)

    def test_fold_lengths_stop_inside_an_opener(self):
        probe = self._probe()
        hidden_seqs, id_seqs = self._sequences((60, 30), seed=4)
        ids_list = id_seqs[0].tolist()
        cut = next(t + 2 for t in range(len(ids_list) - 2) if tuple(ids_list[t : t + 3]) == OPENING)
        hidden, ids, cu = _pack(hidden_seqs, id_seqs, self.device)
        state = probe.initial_state(2)
        fold = torch.tensor([cut, 0], device=self.device)
        rows, new_state, _ = probe_fwd_continual_prefill(
            probe, hidden, ids, cu, state, fold_lengths=fold
        )
        want_rows, want_state, _ = probe_fwd_prefill(
            probe, *_pack([hidden_seqs[0][:cut]], [id_seqs[0][:cut]], self.device)
        )
        torch.testing.assert_close(rows[:cut], want_rows, equal_nan=True, atol=1e-3, rtol=1e-4)
        self._assert_states_match(new_state[0], want_state, probe)
        torch.testing.assert_close(
            _specified_state(probe, new_state[1:]),
            _specified_state(probe, state[1:2]),
            atol=0,
            rtol=0,
        )
        rest = _pack([hidden_seqs[0][cut:]], [id_seqs[0][cut:]], self.device)
        rows, _, _ = probe_fwd_continual_prefill(probe, *rest, new_state[:1].contiguous())
        full, _, _ = probe_fwd_prefill(probe, *_pack(hidden_seqs[:1], id_seqs[:1], self.device))
        torch.testing.assert_close(rows, full[cut:], equal_nan=True, atol=1e-3, rtol=1e-4)

    def test_a_checkpoint_names_its_boundaries(self):
        tokens = _span_probe(self.device)
        aggregation = _span_aggregation()
        checkpoint = {
            "weight": tokens.weight.cpu(),
            "bias": tokens.bias.cpu(),
            "aggregation": {
                "type": "covariance",
                "readout": aggregation.readout,
                "bias": aggregation.bias,
                "positive": list(POSITIVE),
                "span_patterns": {"opening": list(OPENING), "closing": list(CLOSING)},
            },
        }
        loaded = Probe.from_checkpoint(checkpoint, self.device)
        hidden, ids, cu = _pack(*self._sequences((50,), seed=8), self.device)
        want, _, _ = probe_fwd_prefill(self._probe(), hidden, ids, cu)
        rows, _, _ = probe_fwd_prefill(loaded, hidden, ids, cu)
        torch.testing.assert_close(rows, want, atol=1e-5, rtol=1e-5, equal_nan=True)
        with self.assertRaises(ValueError):
            Probe.from_checkpoint(
                checkpoint, self.device, span_token_ids=({SPAN_OPEN}, {SPAN_CLOSE})
            )
        malformed = (
            {"opening": list(OPENING)},
            {"opening": list(OPENING), "closing": list(CLOSING), "extra": [1]},
            {"opening": [], "closing": list(CLOSING)},
            {"opening": [-1], "closing": list(CLOSING)},
            {"opening": [2**24], "closing": list(CLOSING)},
            {"opening": [1.0], "closing": list(CLOSING)},
        )
        for patterns in malformed:
            with self.subTest(patterns=patterns), self.assertRaises(ValueError):
                Probe.from_checkpoint(
                    {
                        **checkpoint,
                        "aggregation": {**checkpoint["aggregation"], "span_patterns": patterns},
                    },
                    self.device,
                )

    def test_spans_as_dense_as_the_boundaries_allow_all_score(self):
        one_token = ((SPAN_OPEN, 5), (SPAN_CLOSE,), (SPAN_OPEN, SPAN_CLOSE), (2, 1, 3))
        patterns = (OPENING + (5,) + CLOSING[:2], CLOSING[2:], OPENING + CLOSING, (2, 3, 1))
        cases = (
            (_span_probe(self.device), _span_reference, one_token),
            (self._probe(), _pattern_reference, patterns),
        )
        for probe, reference, (before, first, repeat, repeats) in cases:
            with self.subTest(reference=reference.__name__):
                generator = torch.Generator().manual_seed(3)
                ids = [torch.tensor(before + first + repeat * m) for m in repeats]
                hidden = [torch.randn(len(i), HIDDEN, generator=generator) for i in ids]
                head = len(before)
                _, state, _ = probe_fwd_prefill(
                    probe, *_pack([h[:head] for h in hidden], [i[:head] for i in ids], self.device)
                )
                rows, _, _ = probe_fwd_continual_prefill(
                    probe,
                    *_pack([h[head:] for h in hidden], [i[head:] for i in ids], self.device),
                    state,
                )
                want = torch.cat(
                    [
                        reference(
                            score_linear_probe(h.to(self.device), probe.weight, probe.bias),
                            i,
                            probe._aggregation,
                        )[head:]
                        for h, i in zip(hidden, ids, strict=False)
                    ]
                )
                self.assertEqual(int(want.isfinite().sum()), len(repeats) + sum(repeats))
                torch.testing.assert_close(rows.double().cpu(), want, equal_nan=True, **TOLERANCE)

    def test_boundaries_that_can_overlap_are_refused(self):
        overlapping = (
            ((1, 1), (2,)),
            ((1, 2, 3), (2,)),
            ((1, 2), (2, 3)),
            ((5,), (5,)),
        )
        for opening, closing in overlapping:
            with self.subTest(opening=opening, closing=closing), self.assertRaises(ValueError):
                self._probe(span_patterns=(opening, closing))
        self._probe(span_patterns=((1, 2), (1, 3)))


class CheckpointTest(unittest.TestCase):
    """A checkpoint is the state its request reaches folding its rows through the
    checkpointed one, for spans and openers that straddle calls, fold lengths stopping
    anywhere, and repeated checkpoints."""

    device = DEVICE

    def _cases(self):
        token_ids = lambda n, g: torch.randint(12, (n,), generator=g)  # noqa: E731
        patterned = [
            Probe(span.weight, span.bias, _span_aggregation(span_patterns=(OPENING, CLOSING)))
            for span in (_span_probe(self.device), _span_probe(self.device, shared=True))
        ]
        return (
            ("covariance", _span_probe(self.device), token_ids),
            ("covariance shared", _span_probe(self.device, shared=True), token_ids),
            ("covariance patterns", patterned[0], _pattern_ids),
            ("covariance patterns shared", patterned[1], _pattern_ids),
            ("set with covariance", ProbeSet([_probe(_MeanMax(4), self.device), patterned[1]]), _pattern_ids),
        )

    def test_checkpoints_are_the_fold_through_their_rows(self):
        for name, probe, ids_of in self._cases():
            for seed in range(2):
                with self.subTest(probe=name, seed=seed):
                    generator = torch.Generator().manual_seed(seed)
                    batch = 5
                    earlier = [int(n) for n in torch.randint(0, 40, (batch,), generator=generator)]
                    hidden = [torch.randn(n, HIDDEN, generator=generator) for n in earlier]
                    ids = [ids_of(n, generator) for n in earlier]
                    _, state, _ = probe_fwd_prefill(probe, *_pack(hidden, ids, self.device))
                    lengths = [int(n) for n in torch.randint(1, 9, (batch,), generator=generator)]
                    hidden = [torch.randn(n, HIDDEN, generator=generator) for n in lengths]
                    ids = [ids_of(n, generator) for n in lengths]
                    rows, input_ids, cu = _pack(hidden, ids, self.device)
                    fold_lengths = torch.tensor(
                        [int(torch.randint(0, n + 1, (), generator=generator)) for n in lengths],
                        device=self.device,
                    )
                    checkpoint_rows = torch.randint(0, rows.shape[0], (4,), generator=generator)
                    checkpoint_rows = torch.cat((checkpoint_rows, checkpoint_rows[:1])).to(self.device)
                    _, _, checkpoints = probe_fwd_continual_prefill(
                        probe,
                        rows,
                        input_ids,
                        cu,
                        state,
                        checkpoint_rows=checkpoint_rows,
                        fold_lengths=fold_lengths,
                    )
                    for row, got in zip(checkpoint_rows.tolist(), checkpoints, strict=False):
                        request = int(torch.searchsorted(cu[1:], row, right=True))
                        through = torch.zeros(batch, dtype=torch.int64, device=self.device)
                        through[request] = row - int(cu[request]) + 1
                        _, want, _ = probe_fwd_continual_prefill(
                            probe, rows, input_ids, cu, state, fold_lengths=through
                        )
                        torch.testing.assert_close(
                            _specified_state(probe, got[None]),
                            _specified_state(probe, want[request : request + 1]),
                            **TOLERANCE,
                        )


GRAPH_ROWS, GRAPH_BATCH = 48, 3
GRAPH_REPLAYS = (
    dict(lengths=(5, 0, 43), fold_lengths=(3, 0, 40), checkpoint_rows=(1, 5, 30)),
    dict(lengths=(20, 20, 8), fold_lengths=(20, 1, 0), checkpoint_rows=(0, 19, 20)),
)


def _specified_state(probe, state: torch.Tensor) -> torch.Tensor:
    """``state`` with each covariance member's sums zeroed where no span is open, the
    values the API leaves unspecified."""
    if isinstance(probe, ProbeSet):
        cov_slices = []
        for group in probe._groups:
            if group.cov_batch is not None:
                batch = group.cov_batch
                for g in range(batch.num_probes):
                    cov_slices.append(
                        (group.state_columns.start + g * batch.single_state_width, batch.width**2)
                    )
            elif isinstance(group.probe._aggregation, _Covariance):
                cov_slices.append((group.state_columns.start, group.probe._aggregation.width**2))
    elif isinstance(probe._aggregation, _Covariance):
        cov_slices = [(0, probe._aggregation.width**2)]
    else:
        cov_slices = []
    state = state.clone()
    for start, width in cov_slices:
        live = state[:, start + width : start + width + 1] > 0
        sums = state[:, start : start + width]
        state[:, start : start + width] = torch.where(live, sums, 0.0)
    return state


class CudaGraphTest(unittest.TestCase):
    """Every forward and fold captures in a CUDA graph and replays as the eager call does,
    for new inputs of the captured shapes."""

    device = DEVICE

    def _patterned(self, shared: bool) -> Probe:
        tokens = _span_probe(self.device, shared=shared)
        return Probe(tokens.weight, tokens.bias, _span_aggregation(span_patterns=(OPENING, CLOSING)))

    def _probes(self):
        patterned = self._patterned(shared=True)
        split_patterned = self._patterned(shared=False)
        token_ids = lambda n, g: torch.randint(12, (n,), generator=g)  # noqa: E731
        cases = [
            (repr(aggregation), _probe(aggregation, self.device), token_ids)
            for aggregation in AGGREGATIONS
        ]
        cases += [
            ("covariance", _span_probe(self.device), token_ids),
            ("covariance shared", _span_probe(self.device, shared=True), token_ids),
            ("covariance patterns", split_patterned, _pattern_ids),
            ("covariance patterns shared", patterned, _pattern_ids),
            (
                "set",
                ProbeSet(
                    [
                        _member(aggregation, outputs, seed, self.device)
                        for seed, (aggregation, outputs) in enumerate(SET_MEMBERS)
                    ]
                ),
                token_ids,
            ),
            (
                "set with covariance",
                ProbeSet([_probe(_MeanMax(1), self.device), patterned, _probe(_MeanMax(4), self.device)]),
                _pattern_ids,
            ),
        ]
        return cases

    def _inputs(self, probe, ids_of, replay: dict, seed: int) -> dict[str, torch.Tensor]:
        generator = torch.Generator().manual_seed(seed)
        earlier = [
            (torch.randn(n, HIDDEN, generator=generator), ids_of(n, generator)) for n in (9, 4, 30)
        ]
        hidden, ids, cu = _pack([h for h, _ in earlier], [i for _, i in earlier], self.device)
        _, state, _ = probe_fwd_prefill(probe, hidden, ids, cu)
        bounds = torch.tensor((0, *replay["lengths"])).cumsum(0)
        assert int(bounds[-1]) == GRAPH_ROWS
        rows = torch.randn(GRAPH_ROWS, HIDDEN, generator=generator).to(self.device)
        step = torch.randn(GRAPH_BATCH, HIDDEN, generator=generator).to(self.device)
        return dict(
            hidden=rows,
            intermediates=score_linear_probe(rows, probe.weight, probe.bias),
            input_ids=ids_of(GRAPH_ROWS, generator).to(self.device),
            cu_seqlens=bounds.to(torch.int32).to(self.device),
            state=state,
            fold_lengths=torch.tensor(replay["fold_lengths"], device=self.device),
            checkpoint_rows=torch.tensor(replay["checkpoint_rows"], device=self.device),
            step=step,
            step_intermediates=score_linear_probe(step, probe.weight, probe.bias),
            step_ids=ids_of(GRAPH_BATCH, generator).to(self.device),
        )

    def _paths(self, probe):
        def prefill(x, fwd):
            rows = x["hidden"] if fwd else x["intermediates"]
            call = probe_fwd_prefill if fwd else probe_fold_prefill
            return call(
                probe, rows, x["input_ids"], x["cu_seqlens"], checkpoint_rows=x["checkpoint_rows"]
            )

        def continual(x, fwd, partial):
            rows = x["hidden"] if fwd else x["intermediates"]
            call = probe_fwd_continual_prefill if fwd else probe_fold_continual_prefill
            return call(
                probe,
                rows,
                x["input_ids"],
                x["cu_seqlens"],
                x["state"],
                checkpoint_rows=x["checkpoint_rows"],
                fold_lengths=x["fold_lengths"] if partial else None,
            )

        def decode(x, fwd):
            if fwd:
                return probe_fwd_decode(probe, x["step"], x["step_ids"], x["state"])
            return probe_fold_decode(probe, x["step_intermediates"], x["step_ids"], x["state"])

        paths = {}
        for fwd, kind in ((True, "fwd"), (False, "fold")):
            paths[f"{kind}_prefill"] = lambda x, fwd=fwd: prefill(x, fwd)
            paths[f"{kind}_continual_prefill"] = lambda x, fwd=fwd: continual(x, fwd, False)
            paths[f"{kind}_continual_prefill_partial"] = lambda x, fwd=fwd: continual(x, fwd, True)
            paths[f"{kind}_decode"] = lambda x, fwd=fwd: decode(x, fwd)
        return paths

    def _assert_same(self, probe, path: str, got, want, x) -> None:
        got_scores, got_state, *got_checkpoints = got
        want_scores, want_state, *want_checkpoints = want
        if path.endswith("partial"):
            folded = torch.zeros(GRAPH_ROWS, dtype=torch.bool, device=self.device)
            for start, length in zip(
                x["cu_seqlens"][:-1].tolist(), x["fold_lengths"].tolist(), strict=False
            ):
                folded[start : start + length] = True
            got_scores, want_scores = got_scores[folded], want_scores[folded]
        torch.testing.assert_close(got_scores, want_scores, equal_nan=True, **TOLERANCE)
        torch.testing.assert_close(
            _specified_state(probe, got_state), _specified_state(probe, want_state), **TOLERANCE
        )
        for got_rows, want_rows in zip(got_checkpoints, want_checkpoints, strict=False):
            torch.testing.assert_close(
                _specified_state(probe, got_rows), _specified_state(probe, want_rows), **TOLERANCE
            )

    def test_every_path_replays_in_cuda_graph(self):
        for name, probe, ids_of in self._probes():
            replays = [
                self._inputs(probe, ids_of, replay, seed)
                for seed, replay in enumerate(GRAPH_REPLAYS)
            ]
            for path, run in self._paths(probe).items():
                with self.subTest(probe=name, path=path):
                    static = {key: value.clone() for key, value in replays[0].items()}
                    run(static)
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        outputs = run(static)
                    for x in replays:
                        for key, value in x.items():
                            static[key].copy_(value)
                        graph.replay()
                        self._assert_same(probe, path, outputs, run(x), x)


if __name__ == "__main__":
    unittest.main()
