# SPDX-License-Identifier: Apache-2.0
"""Mean-max pooled over the whole request or over spans, against an FP64 PyTorch reference.

Spans follow the covariance probe's boundaries: a span runs from its opener's first token
through the token that completes its closer, an opener inside a span starts a new one,
and only the closing token scores.
"""

from __future__ import annotations

import unittest

import torch
from _helpers import (
    DEVICE,
    assert_checkpoint_inside_opener_resumes,
    assert_decode_and_checkpoints_resume,
    assert_decode_cuda_graph,
    assert_folds_do_not_synchronize,
    assert_split_calls_match_reference,
    iter_spans,
    pack_sequences,
    pattern_ids,
)

from goodfire_inference import Probe, probe_fold_prefill
from goodfire_inference.api import _MeanMax

HIDDEN, WIDTH = 8, 3
# a list position admits either id; the closer shares the opener's middle token
OPENING, CLOSING = (20, 22, 23), (21, (22, 25), 24)
ONE_TOKEN = ((30,), (31,))
PIECES = ((20, 22, 23), (21, 22, 24), (21, 25, 24), (20, 22), (22, 23), (21, 25), (30,), (31,))
VOCAB = 32
TOLERANCE = dict(atol=1e-5, rtol=1e-5, equal_nan=True)


def _ids(length: int, generator: torch.Generator) -> torch.Tensor:
    return pattern_ids(length, generator, PIECES, VOCAB, splice_prob=0.25)


def _pool_score(pool: torch.Tensor, window: int) -> torch.Tensor:
    if len(pool) < window:
        return pool.mean(0)
    return pool.unfold(0, window, 1).mean(-1).max(0).values


def reference(x: torch.Tensor, ids: torch.Tensor, aggregation: _MeanMax) -> torch.Tensor:
    """``[n, S]`` FP64 scores of one request's rows."""
    x, ids_list = x.double().cpu(), ids.tolist()
    window = aggregation.window
    rows = torch.full(x.shape, float("nan"), dtype=torch.float64)
    patterns = aggregation.span_patterns
    if patterns is None:
        for t in range(len(ids_list)):
            rows[t] = _pool_score(x[: t + 1], window)
        return rows
    opening, closing = patterns
    for t, span in iter_spans(ids_list, opening, closing):
        rows[t] = _pool_score(x[span], window)
    return rows


def _probe(aggregation, seed: int = 0) -> Probe:
    generator = torch.Generator().manual_seed(seed)
    return Probe(
        torch.randn(WIDTH, HIDDEN, generator=generator).to(DEVICE),
        torch.randn(WIDTH, generator=generator).to(DEVICE),
        aggregation,
    )


def _requests(lengths, seed: int):
    generator = torch.Generator().manual_seed(seed)
    xs = [torch.randn(n, WIDTH, generator=generator) for n in lengths]
    return xs, [_ids(n, generator) for n in lengths]


SPAN_AGGREGATIONS = [
    *(_MeanMax(w, span_patterns=(OPENING, CLOSING)) for w in (1, 3, 4, 16, 100)),
    _MeanMax(5, span_patterns=ONE_TOKEN),
]
WHOLE_AGGREGATIONS = [_MeanMax(3), _MeanMax(100), _MeanMax(5)]


class PooledTest(unittest.TestCase):
    def _assert_requests(self, scores, cu, xs, ids, aggregation):
        bounds = cu.tolist()
        for b, (x, i) in enumerate(zip(xs, ids, strict=True)):
            got = scores[bounds[b] : bounds[b + 1]].double().cpu()
            torch.testing.assert_close(got, reference(x, i, aggregation), **TOLERANCE)

    def test_prefill_matches_reference(self):
        xs, ids = _requests((0, 1, 3, 17, 600), seed=0)
        x, i, cu = pack_sequences(xs, ids)
        for aggregation in SPAN_AGGREGATIONS + WHOLE_AGGREGATIONS:
            with self.subTest(aggregation=aggregation):
                scores, _, _ = probe_fold_prefill(_probe(aggregation), x, i, cu)
                self._assert_requests(scores, cu, xs, ids, aggregation)
        closed = probe_fold_prefill(_probe(SPAN_AGGREGATIONS[0]), x, i, cu)[0].isfinite().all(1).sum()
        self.assertGreater(int(closed), 5)

    def test_calls_split_anywhere_match_reference(self):
        """Calls of a few rows each, part of some folded: boundaries straddle calls, an
        opener's first rows sit in an earlier call, and requests get empty calls."""
        for aggregation in SPAN_AGGREGATIONS + WHOLE_AGGREGATIONS[:2]:
            with self.subTest(aggregation=aggregation):
                assert_split_calls_match_reference(
                    _probe(aggregation),
                    _ids,
                    _requests,
                    lambda x, ids, agg=aggregation: reference(x, ids, agg),
                    TOLERANCE,
                )

    def test_decode_and_every_checkpoint_resume(self):
        """Token by token, every boundary straddles a call; a request resumed from the
        checkpoint after any of its rows scores the rest as one prefill does."""
        xs, ids = _requests((9, 40, 70), seed=2)
        for aggregation in (SPAN_AGGREGATIONS[0], SPAN_AGGREGATIONS[2], WHOLE_AGGREGATIONS[0]):
            with self.subTest(aggregation=aggregation):
                assert_decode_and_checkpoints_resume(
                    _probe(aggregation),
                    xs,
                    ids,
                    _requests,
                    lambda x, seq_ids, agg=aggregation: reference(x, seq_ids, agg),
                    TOLERANCE,
                )

    def test_a_checkpoint_inside_an_opener_resumes_it(self):
        """A checkpoint between an opener's tokens keeps the opener's first rows out of the
        pool until a later call completes it; the opener's rows then join the span."""
        ids = torch.tensor([5, 20, 9, 21, 25, 24, 20, 22, 23, 7, 21, 22, 24, 6])
        x = torch.randn(len(ids), WIDTH, generator=torch.Generator().manual_seed(5))
        assert_checkpoint_inside_opener_resumes(_probe(SPAN_AGGREGATIONS[2]), ids, x, (6, 7), TOLERANCE)

    def test_folds_do_not_synchronize(self):
        xs, ids = _requests((5, 0, 300), seed=11)
        x, i, cu = pack_sequences(xs, ids)
        rows = torch.tensor([0, 4, 304], device=DEVICE)
        folded = torch.tensor([3, 0, 200], device=DEVICE)
        for aggregation in (SPAN_AGGREGATIONS[0], SPAN_AGGREGATIONS[2], WHOLE_AGGREGATIONS[1]):
            with self.subTest(aggregation=aggregation):
                assert_folds_do_not_synchronize(_probe(aggregation), x, i, cu, rows, folded)

    def test_decode_replays_in_cuda_graph(self):
        xs, ids = _requests((6, 9), seed=7)
        assert_decode_cuda_graph(_probe(SPAN_AGGREGATIONS[2]), xs, ids, (OPENING[-1], CLOSING[-1]))

    def test_the_widest_window(self):
        aggregation = _MeanMax(1024, span_patterns=ONE_TOKEN)
        generator = torch.Generator().manual_seed(10)
        ids = torch.randint(0, 30, (2600,), generator=generator)
        ids[[5, 1500]], ids[[1400, 2590]] = ONE_TOKEN[0][0], ONE_TOKEN[1][0]
        x = torch.randn(len(ids), WIDTH, generator=generator)
        scores, _, _ = probe_fold_prefill(_probe(aggregation), *pack_sequences([x], [ids]))
        torch.testing.assert_close(
            scores.double().cpu(), reference(x, ids, aggregation), **TOLERANCE
        )
        self.assertEqual(int(scores.isfinite().all(1).sum()), 2)


class PooledCheckpointTest(unittest.TestCase):
    def _load(self, aggregation: dict, **kwargs) -> Probe:
        checkpoint = {"weight": torch.randn(WIDTH, HIDDEN), "bias": torch.zeros(WIDTH)}
        return Probe.from_checkpoint({**checkpoint, "aggregation": aggregation}, DEVICE, **kwargs)

    def test_checkpoints_name_pooled_aggregations(self):
        patterns = {"opening": [20, 22, 23], "closing": [21, [22, 25], 24]}
        xs, ids = _requests((12, 40), seed=13)
        x, i, cu = pack_sequences(xs, ids)
        cases = [
            ({"type": "meanmax", "window": 5, "reset": "never"}, _MeanMax(5)),
            ({"type": "meanmax", "window": 1024, "reset": "never"}, _MeanMax(1024)),
            ({"type": "meanmax", "window": 3, "span_patterns": patterns}, SPAN_AGGREGATIONS[1]),
            ({"type": "meanmax", "window": 16, "span_patterns": patterns}, SPAN_AGGREGATIONS[3]),
        ]
        for config, agg in cases:
            with self.subTest(config=config):
                probe = self._load(config)
                scores, _, _ = probe_fold_prefill(probe, x, i, cu)
                bounds = cu.tolist()
                for b, (seq_x, seq_i) in enumerate(zip(xs, ids, strict=True)):
                    got = scores[bounds[b] : bounds[b + 1]].double().cpu()
                    torch.testing.assert_close(got, reference(seq_x, seq_i, agg), **TOLERANCE)

    def test_bad_pooled_aggregations_are_refused(self):
        patterns = {"opening": [20, 22, 23], "closing": [21, 24]}
        bad = [
            {"type": "meanmax", "window": 0, "reset": "never"},
            {"type": "meanmax", "window": 1025, "reset": "never"},
            {"type": "meanmax", "window": 4, "span_patterns": patterns, "reset": "never"},
            {"type": "meanmax", "window": 4, "span_patterns": {"opening": [20]}},
            {"type": "meanmax", "window": 4, "span_patterns": {"opening": [], "closing": [21]}},
            {"type": "unknown", "reset": "never"},
            {"type": "unknown", "span_patterns": patterns},
            # the closer could begin inside the opener
            {
                "type": "meanmax",
                "window": 2,
                "span_patterns": {"opening": [20, 21], "closing": [21, 9]},
            },
        ]
        for config in bad:
            with self.subTest(config=config), self.assertRaises(ValueError):
                self._load(config)
        with self.assertRaises(ValueError):
            self._load(
                {"type": "meanmax", "window": 4, "span_patterns": patterns},
                span_token_ids=([20], [21]),
            )


if __name__ == "__main__":
    unittest.main()
