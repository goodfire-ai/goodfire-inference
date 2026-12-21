# SPDX-License-Identifier: Apache-2.0
"""``probe_score_open_spans`` against FP64 references of the span each request has open."""

from __future__ import annotations

import unittest

import torch
from _helpers import (
    DEVICE,
    cov_checkpoint,
    matches_pattern,
    meanmax_checkpoint,
    pack_sequences,
    pattern_ids,
)

from goodfire_inference import (
    Probe,
    ProbeSet,
    probe_fold_continual_prefill,
    probe_fold_decode,
    probe_fold_prefill,
    probe_score_open_spans,
    score_linear_probe,
)
from goodfire_inference.covariance import EPSILON, EXPONENT, _Covariance

HIDDEN = 16
OPENING, CLOSING = (20, (22, 25), 23), (21, 22)
PIECES = (OPENING[:1] + (22, 23), (20, 25, 23), CLOSING, (20, 22), (22, 23), (21,))
VOCAB = 26
TOLERANCE = dict(atol=1e-4, rtol=1e-4, equal_nan=True)


def _open_span(ids: list[int], opening, closing) -> list[int] | None:
    """The rows of the span open after the last token, or None."""
    span = None
    for t in range(len(ids)):
        if matches_pattern(opening, ids, t):
            span = list(range(t + 1 - len(opening), t + 1))
        elif span is not None:
            span.append(t)
        if span is not None and matches_pattern(closing, ids, t):
            span = None
    return span


def _cov_score(part: torch.Tensor, probe: Probe) -> float:
    aggregation = probe._aggregation
    half = aggregation.width
    if part.shape[1] == half:
        part = torch.cat((part, part), 1)
    readout, bias = aggregation.readout.double().cpu(), aggregation.bias.double().cpu()
    positive = aggregation._mask.bool().cpu()
    mean = (part[:, :half].T @ part[:, half:]) / len(part)
    energies = torch.outer((mean * mean).sum(1) + EPSILON, (mean * mean).sum(0) + EPSILON)
    logits = (readout * mean / energies**EXPONENT).sum((1, 2)) + bias
    return float(torch.logsumexp(logits[positive], 0) - torch.logsumexp(logits[~positive], 0))


def _meanmax_score(part: torch.Tensor, window: int) -> torch.Tensor:
    if len(part) < window:
        return part.mean(0)
    return part.unfold(0, window, 1).mean(-1).max(0).values


def _reference(probe: Probe, x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """``[output_width]`` FP64 score of the span open after the request's last row."""
    rows = score_linear_probe(x.to(DEVICE), probe.weight, probe.bias).double().cpu()
    span = _open_span(ids.tolist(), OPENING, CLOSING)
    out = torch.full((probe.output_width,), float("nan"), dtype=torch.float64)
    if span is None or not probe.scores_open_spans:
        return out
    if isinstance(probe._aggregation, _Covariance):
        out[0] = _cov_score(rows[span], probe)
        return out
    return _meanmax_score(rows[span], probe._aggregation.window)


def _requests(lengths, seed: int):
    generator = torch.Generator().manual_seed(seed)
    xs = [torch.randn(n, HIDDEN, generator=generator) for n in lengths]
    ids = [pattern_ids(n, generator, PIECES, VOCAB, splice_prob=0.35) for n in lengths]
    return xs, ids


def _cov(seed: int, d: int = 8, shared: bool = False) -> Probe:
    checkpoint = cov_checkpoint(
        d=d, hidden=HIDDEN, shared=shared, opening=OPENING, closing=CLOSING, seed=seed
    )
    return Probe.from_checkpoint(checkpoint, DEVICE)


def _meanmax(window: int, outputs: int = 2, seed: int = 0, spans: bool = True) -> Probe:
    patterns = dict(opening=OPENING, closing=CLOSING) if spans else dict(bare=True)
    checkpoint = meanmax_checkpoint(outputs, hidden=HIDDEN, window=window, seed=seed, **patterns)
    return Probe.from_checkpoint(checkpoint, DEVICE)


def _hidden_projection(probe: Probe | ProbeSet, xs):
    """Each request's hidden rows projected by every member, for the fold calls."""
    return [score_linear_probe(x.to(DEVICE), probe.weight, probe.bias) for x in xs]


class OpenSpanTest(unittest.TestCase):
    def _check(self, probe: Probe | ProbeSet, members: list[Probe], seed: int) -> torch.Tensor:
        lengths = [1, 2, 5, 9, 17, 33, 40, 64]
        xs, ids = _requests(lengths, seed)
        rows = _hidden_projection(probe, xs)
        x, i, cu = pack_sequences(rows, ids)
        _, state, _ = probe_fold_prefill(probe, x, i, cu)
        got = probe_score_open_spans(probe, state).double().cpu()
        want = torch.stack(
            [torch.cat([_reference(m, xb, ib) for m in members]) for xb, ib in zip(xs, ids, strict=True)]
        )
        torch.testing.assert_close(got, want, **TOLERANCE)
        return got

    def test_covariance_matches_reference(self):
        for seed in range(4):
            for probe in (_cov(seed), _cov(seed, shared=True)):
                got = self._check(probe, [probe], seed)
                self.assertTrue(got.isfinite().any() and got.isnan().any())

    def test_meanmax_matches_reference(self):
        # window 130 folds on the pooled fallback, the others on the fused span kernel
        for window in (1, 3, 4, 16, 130):
            for seed in range(3):
                probe = _meanmax(window, seed=seed)
                got = self._check(probe, [probe], seed)
                self.assertTrue(got.isfinite().any() and got.isnan().any())

    def test_probe_set_places_member_columns(self):
        members = [
            _meanmax(4, outputs=1, spans=False),
            _cov(1),
            _meanmax(16, outputs=2, seed=2),
            _cov(3),
            _meanmax(4, outputs=1, seed=4, spans=False),
            _cov(5, d=16),
        ]
        probe_set = ProbeSet(members)
        self.assertTrue(probe_set.scores_open_spans)
        self.assertFalse(members[0].scores_open_spans)
        for seed in range(3):
            got = self._check(probe_set, members, seed)
            self.assertTrue(got[:, 0].isnan().all() and got[:, -2].isnan().all())

    def test_split_calls_and_decode(self):
        """Open spans read the same after any split of the rows over calls."""
        members = [_cov(7), _meanmax(3, outputs=2, seed=8), _meanmax(4, 1, spans=False)]
        probe = ProbeSet(members)
        xs, ids = _requests([30, 30, 30], seed=11)
        rows = _hidden_projection(probe, xs)
        state = probe.initial_state(3)
        for start, end in ((0, 7), (7, 8), (8, 21)):
            x, i, cu = pack_sequences([r[start:end] for r in rows], [t[start:end] for t in ids])
            _, state, _ = probe_fold_continual_prefill(probe, x, i, cu, state)
        for t in range(21, 30):
            x = torch.stack([r[t] for r in rows])
            i = torch.stack([ids_b[t] for ids_b in ids]).to(DEVICE)
            _, state = probe_fold_decode(probe, x, i, state)
            want = torch.stack(
                [
                    torch.cat([_reference(m, xb[: t + 1], ib[: t + 1]) for m in members])
                    for xb, ib in zip(xs, ids, strict=True)
                ]
            )
            got = probe_score_open_spans(probe, state).double().cpu()
            torch.testing.assert_close(got, want, **TOLERANCE)

    def test_closed_span_reads_nan_and_open_one_reads_finite(self):
        probe = ProbeSet([_cov(2), _meanmax(4, outputs=1, seed=3)])
        ids = [
            torch.tensor([5, 20, 22, 23, 6, 7]),  # open
            torch.tensor([5, 20, 22, 23, 6, 21, 22]),  # closed on the last row
            torch.tensor([5, 6, 7, 21, 22, 20, 25]),  # no opener completed
            torch.tensor([20, 22, 23]),  # ends on its opener
        ]
        generator = torch.Generator().manual_seed(0)
        xs = [torch.randn(len(t), HIDDEN, generator=generator) for t in ids]
        x, i, cu = pack_sequences(_hidden_projection(probe, xs), ids)
        _, state, _ = probe_fold_prefill(probe, x, i, cu)
        got = probe_score_open_spans(probe, state).cpu()
        self.assertTrue(got[[0, 3]].isfinite().all())
        self.assertTrue(got[[1, 2]].isnan().all())

    def test_cuda_graph_replays_new_states(self):
        probe = ProbeSet([_cov(4), _meanmax(16, outputs=2, seed=5)])
        xs, ids = _requests([20, 25, 31, 12], seed=21)
        x, i, cu = pack_sequences(_hidden_projection(probe, xs), ids)
        _, state, _ = probe_fold_prefill(probe, x, i, cu)
        static = probe.initial_state(4)
        probe_score_open_spans(probe, static)  # compile outside capture
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = probe_score_open_spans(probe, static)
        static.copy_(state)
        graph.replay()
        torch.testing.assert_close(out, probe_score_open_spans(probe, state), equal_nan=True)


if __name__ == "__main__":
    unittest.main()
