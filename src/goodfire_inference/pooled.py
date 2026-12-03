# SPDX-License-Identifier: Apache-2.0
"""Pooled mean-max aggregation (outside the compiled whole-request windows, or over spans)
folded over the whole request or over spans.

A pool is a set of a request's rows; the aggregation scores a row from the pool through
it. Without spans, the pool is every row of the request and every row scores. Over
spans, a pool is one span: from the first row of the opener through the row that
completes the closer, an opener inside a span starting a new one. Only the closing row
scores; every other row is NaN.

State is ``[aggregation | segment]``. The segment is empty without spans, and
``[open | kept ids | kept rows]`` over spans: whether a span is open, the last input ids,
for a boundary that straddles calls, and the last intermediate rows, for an opener whose
first rows came before the call that completes it.
"""

from __future__ import annotations

import dataclasses

import torch

from . import meanmax_window
from ._common import _Boundaries


@dataclasses.dataclass(frozen=True)
class _Inner:
    """Mean-max aggregation over a pool of ``width``-wide rows."""

    window: int

    def state_width(self, width: int) -> int:
        return meanmax_window.state_width(self.window, width)

    def initial_state(self, batch: int, width: int, device: torch.device) -> torch.Tensor:
        return meanmax_window.initial_state(batch, self.window, width, device)

    def fold(
        self,
        *arguments: torch.Tensor,
        checkpoint_rows: torch.Tensor | None = None,
        checkpoints: torch.Tensor | None = None,
        full_ends: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return meanmax_window.fold(
            self.window,
            *arguments,
            checkpoint_rows=checkpoint_rows,
            checkpoints=checkpoints,
            full_ends=full_ends,
        )


def segment_width(boundaries: _Boundaries | None, width: int) -> int:
    if boundaries is None:
        return 0
    return 1 + boundaries.kept_ids + boundaries.kept_rows * width


def initial_segment(
    boundaries: _Boundaries | None, batch: int, width: int, device: torch.device
) -> torch.Tensor:
    state = torch.zeros(
        (batch, segment_width(boundaries, width)), dtype=torch.float32, device=device
    )
    if boundaries is not None:
        state[:, 1 : 1 + boundaries.kept_ids] = -1.0  # no ids kept
    return state


def fold(
    inner: _Inner,
    boundaries: _Boundaries | None,
    intermediates: torch.Tensor,
    input_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state: torch.Tensor,
    checkpoint_rows: torch.Tensor | None,
    fold_lengths: torch.Tensor | None,
    *,
    ckpt_index: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scores ``[T, S]``, the new state and the state after each checkpoint row."""
    if boundaries is not None and inner.window <= meanmax_window.MAX_SPAN_WINDOW:
        return meanmax_window.fold_spans(
            inner.window,
            boundaries,
            intermediates,
            input_ids,
            cu_seqlens,
            state,
            checkpoint_rows,
            fold_lengths,
            ckpt_index=ckpt_index,
        )
    width = int(intermediates.shape[1])
    inner_width = inner.state_width(width)
    inner_state = state[:, :inner_width].contiguous()
    segment = state[:, inner_width:]
    if boundaries is None:
        return _fold_request(
            inner, intermediates, cu_seqlens, inner_state, checkpoint_rows, fold_lengths
        )
    return _fold_spans(
        inner,
        boundaries,
        intermediates,
        input_ids,
        cu_seqlens,
        inner_state,
        segment,
        checkpoint_rows,
        fold_lengths,
    )


def _packing(cu_seqlens: torch.Tensor, tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row's request, and each request's row count."""
    lengths = cu_seqlens[1:].long() - cu_seqlens[:-1].long()
    sequence = torch.repeat_interleave(
        torch.arange(lengths.numel(), device=cu_seqlens.device), lengths, output_size=tokens
    )
    return sequence, lengths


def _fold_request(
    inner: _Inner,
    intermediates: torch.Tensor,
    cu_seqlens: torch.Tensor,
    inner_state: torch.Tensor,
    checkpoint_rows: torch.Tensor | None,
    fold_lengths: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Every row joins the request's one pool and scores."""
    tokens = int(intermediates.shape[0])
    _, lengths = _packing(cu_seqlens, tokens)
    starts = cu_seqlens[:-1].long()
    full_ends = starts + lengths
    every = torch.ones(tokens, dtype=torch.bool, device=intermediates.device)
    none = torch.zeros_like(every)
    folded = lengths if fold_lengths is None else fold_lengths.long()
    has_ckpts = checkpoint_rows is not None and checkpoint_rows.numel() > 0
    checkpoints = (
        inner_state.new_empty((int(checkpoint_rows.numel()), inner_state.shape[1]))
        if has_ckpts
        else inner_state[:0]
    )
    scores, new_state = inner.fold(
        intermediates,
        starts,
        starts + folded,
        inner_state,
        none,
        every,
        every,
        checkpoint_rows=checkpoint_rows if has_ckpts else None,
        checkpoints=checkpoints if has_ckpts else None,
        full_ends=full_ends,
    )
    return scores, new_state, checkpoints


def _fold_spans(
    inner: _Inner,
    boundaries: _Boundaries,
    intermediates: torch.Tensor,
    input_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
    inner_state: torch.Tensor,
    segment: torch.Tensor,
    checkpoint_rows: torch.Tensor | None,
    fold_lengths: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Each request's kept rows go before its rows in an extended packing, so an opener
    that began in an earlier call folds from its first row."""
    tokens, width = (int(n) for n in intermediates.shape)
    batch = int(segment.shape[0])
    device = intermediates.device
    kept_ids, kept_rows = boundaries.kept_ids, boundaries.kept_rows
    opening = boundaries.opening_length
    sequence, lengths = _packing(cu_seqlens, tokens)
    starts = cu_seqlens[:-1].long() + torch.arange(batch, device=device) * kept_ids
    folded = lengths if fold_lengths is None else fold_lengths.long()

    # the extended packing: request b's kept_ids kept slots, then its rows
    extended = tokens + batch * kept_ids
    position = torch.arange(tokens, device=device) + (sequence + 1) * kept_ids
    slots = (starts[:, None] + torch.arange(kept_ids, device=device)).flatten()
    x = intermediates.new_zeros((extended, width))
    x[position] = intermediates
    ids = torch.full((extended,), -1, dtype=torch.int64, device=device)
    ids[position] = input_ids.long()
    if kept_ids:
        ids[slots] = segment[:, 1 : 1 + kept_ids].long().flatten()
    if kept_rows:
        rows_start = 1 + kept_ids
        x[slots.view(batch, kept_ids)[:, kept_ids - kept_rows :].flatten()] = segment[
            :, rows_start:
        ].reshape(-1, width)
    owner = torch.repeat_interleave(
        torch.arange(batch, device=device), lengths + kept_ids, output_size=extended
    )
    index = torch.arange(extended, device=device)
    offset = index - starts[owner]

    def completes(table: torch.Tensor) -> torch.Tensor:
        length, size = int(table.shape[0]), int(table.shape[1])
        hit = torch.ones(extended, dtype=torch.bool, device=device)
        for p in range(length):
            lag = length - 1 - p
            token = torch.where(offset >= lag, ids[(index - lag).clamp(min=0)], -1)
            known = (token >= 0) & (token < size)
            hit &= known & table[p, token.clamp(0, size - 1)]
        return hit

    # a boundary completes only on a row this call folds; kept rows were matched before
    live = (offset >= kept_ids) & (offset < kept_ids + folded[owner])
    opens = completes(boundaries.table[:opening]) & live
    closes = completes(boundaries.table[opening:]) & live
    # boundaries never complete on one row, so the last one at or before a row says
    # whether a span is open after it
    last = torch.cummax(torch.where(opens | closes, index, -1), dim=0).values
    carried = segment[:, 0] != 0
    open_after = torch.where(last >= starts[owner], opens[last.clamp(min=0)], carried[owner])
    open_before = torch.where(
        offset == 0, carried[owner], torch.nn.functional.pad(open_after[:-1], (1, 0))
    )
    in_span = open_before & (offset >= kept_ids)

    def ahead(flags: torch.Tensor, lag: int) -> torch.Tensor:
        """``flags`` of the row ``lag`` rows later; an opener's rows share its request."""
        return torch.nn.functional.pad(flags[lag:], (0, lag))

    in_opener = opens.clone()
    for lag in range(1, opening):
        in_opener |= ahead(opens, lag)
    reset = ahead(opens, opening - 1)
    include = in_span | in_opener
    emit = closes & open_before

    ends = starts + kept_ids + folded
    full_ends = starts + kept_ids + lengths
    has_ckpts = checkpoint_rows is not None and checkpoint_rows.numel() > 0
    tail = opening - 1
    if has_ckpts:
        assert checkpoint_rows is not None
        ck64 = checkpoint_rows.long()
        valid_ckpt = ck64 >= 0
        at_pos = position[ck64.clamp(min=0)]
        inner_ckpts = inner_state.new_empty((int(at_pos.numel()), inner_state.shape[1]))
        scores, inner_new = inner.fold(
            x,
            starts,
            ends,
            inner_state,
            reset,
            include,
            emit,
            checkpoint_rows=torch.where(valid_ckpt, at_pos - tail, -1),
            checkpoints=inner_ckpts,
            full_ends=full_ends,
        )
    else:
        scores, inner_new = inner.fold(x, starts, ends, inner_state, reset, include, emit)
    after = (ends - 1).clamp(min=0)
    new_state = torch.cat(
        (inner_new, _segment_after(x, ids, open_after, carried, after, folded > 0, boundaries)),
        dim=1,
    )
    scores = scores[position]
    if not has_ckpts:
        return scores, new_state, new_state[:0]

    # the inline checkpoint captured the state through at - tail (before any opener row
    # that a row after at could still complete); finish the last tail rows with only openers
    # completed by at. Negative checkpoint_rows are skip sentinels.
    request = owner[at_pos]
    checkpoints = inner_ckpts
    if tail:
        rows = (at_pos[:, None] + torch.arange(1 - tail, 1, device=device)).clamp(min=0)
        through = torch.zeros_like(rows, dtype=torch.bool)
        for lag in range(tail):
            later = (rows + lag).clamp(max=extended - 1)
            through |= opens[later] & (rows + lag <= at_pos[:, None])
        tail_include = ((in_span[rows] | through) & valid_ckpt[:, None]).flatten()
        tail_starts = torch.arange(int(at_pos.numel()), device=device) * tail
        none = torch.zeros_like(tail_include)
        _, checkpoints = inner.fold(
            x[rows.flatten()],
            tail_starts,
            tail_starts + tail,
            checkpoints,
            none,
            tail_include,
            none,
        )
    every = torch.ones_like(at_pos, dtype=torch.bool)
    segment_at = _segment_after(x, ids, open_after, carried[request], at_pos, every, boundaries)
    return scores, new_state, torch.cat((checkpoints, segment_at), dim=1)


def _segment_after(
    x: torch.Tensor,
    ids: torch.Tensor,
    open_after: torch.Tensor,
    carried: torch.Tensor,
    at: torch.Tensor,
    folded_any: torch.Tensor,
    boundaries: _Boundaries,
) -> torch.Tensor:
    """The segment state after extended row ``at``: kept slots before a request's rows
    make every kept id and row a valid extended row."""
    kept_ids, kept_rows = boundaries.kept_ids, boundaries.kept_rows
    is_open = torch.where(folded_any, open_after[at], carried)
    parts = [is_open.to(torch.float32).unsqueeze(1)]
    if kept_ids:
        back = at[:, None] + torch.arange(1 - kept_ids, 1, device=at.device)
        parts.append(ids[back].to(torch.float32))
    if kept_rows:
        back = at[:, None] + torch.arange(1 - kept_rows, 1, device=at.device)
        parts.append(x[back].flatten(1))
    return torch.cat(parts, dim=1)
