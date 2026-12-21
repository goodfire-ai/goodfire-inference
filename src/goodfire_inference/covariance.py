# SPDX-License-Identifier: Apache-2.0
"""Span probe aggregation over packed probe intermediates."""

from __future__ import annotations

import dataclasses

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ._common import (
    _Boundaries,
    _checkpoint_index,
    _completes,
    _parse_patterns,
    _Patterns,
    _token_at,
)

EPSILON = 1e-4
EXPONENT = 3 / 16


@dataclasses.dataclass(frozen=True, eq=False)
class _Covariance:
    """``readout [K, d, d]``, ``bias [K]`` and the ``positive`` classes.

    ``span_patterns`` are ``(opening, closing)``, the input token sequences that open
    and close a span, when the checkpoint names them; None when the caller passes
    one-token boundaries instead.
    """

    readout: torch.Tensor
    bias: torch.Tensor
    positive: tuple[int, ...]
    span_patterns: _Patterns | None = None

    def __post_init__(self) -> None:
        k, d, positive = self.classes, self.width, tuple(self.positive)
        if self.readout.shape != (k, d, d) or k & (k - 1) or d & (d - 1) or self.bias.shape != (k,):
            raise ValueError(
                "readout [K, d, d] and bias [K], K and d powers of two; "
                f"got {tuple(self.readout.shape)}, {tuple(self.bias.shape)}"
            )
        if not 0 < len(set(positive)) == len(positive) < k:
            raise ValueError(
                f"positive must name some but not all of the {k} classes, got {positive!r}"
            )
        object.__setattr__(self, "positive", positive)
        if self.span_patterns is not None:
            object.__setattr__(self, "span_patterns", _parse_patterns(self.span_patterns))
        mask = torch.zeros(self.classes, dtype=torch.bool, device=self.bias.device)
        mask[list(positive)] = True
        object.__setattr__(self, "_mask", mask.to(torch.int8))  # for the kernel

    @property
    def classes(self) -> int:
        return int(self.readout.shape[0])

    @property
    def width(self) -> int:
        """``d``: the projections' width, the covariance's side."""
        return int(self.readout.shape[2])

    def on(self, device: torch.device) -> _Covariance:
        """The aggregation with a contiguous FP32 readout on ``device``."""
        return dataclasses.replace(
            self,
            readout=self.readout.detach().to(device, torch.float32).contiguous(),
            bias=self.bias.detach().to(device, torch.float32).contiguous(),
        )


# The helpers see one request. Its row ``at`` is in the call when ``at >= 0``,
# and before it when ``at < 0``, so one of the state's kept ids or rows, oldest first.
# ``ids`` are its input ids, kept ids, folded row count and input id stride; ``history``
# its rows, kept rows, the probe's columns among the intermediates and the row stride.


@triton.jit
def _store_state(
    dst,
    sums,
    count,
    cells,
    ids,
    history,
    folded_count,
    D: tl.constexpr,
    S: tl.constexpr,
    KEPT_IDS: tl.constexpr,
    KEPT_ROWS: tl.constexpr,
):
    tl.store(dst + cells, sums, mask=count != 0.0)
    tl.store(dst + D * D, count)
    for slot in tl.static_range(KEPT_IDS):
        token = _token_at(*ids, folded_count - KEPT_IDS + slot, KEPT_IDS)
        tl.store(dst + D * D + 1 + slot, token.to(tl.float32))
    positions = tl.arange(0, S)
    for slot in tl.static_range(KEPT_ROWS):
        kept = _row_at(*history, folded_count - KEPT_ROWS + slot, positions, S, KEPT_ROWS)
        tl.store(dst + D * D + 1 + KEPT_IDS + slot * S + positions, kept)


@triton.jit
def _row_at(
    rows,
    kept_rows,
    columns_ptr,
    intermediate_stride,
    at,
    positions,
    S: tl.constexpr,
    KEPT_ROWS: tl.constexpr,
):
    """Row ``at >= -KEPT_ROWS`` at ``positions`` among the probe's ``S`` columns."""
    columns = tl.load(columns_ptr + positions)
    row = tl.load(rows + at * intermediate_stride + columns, mask=at >= 0, other=0.0)
    kept = tl.load(kept_rows + (KEPT_ROWS + at) * S + positions, mask=at < 0, other=0.0)
    return tl.where(at < 0, kept, row)


@triton.jit
def _extend(
    sums,
    count,
    block,
    left_columns,
    right_columns,
    at,
    first,
    last,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """The open span, if any, extended by the block's rows ``first`` to ``last``, at once."""
    if (count != 0.0) & (first < last):
        run = ((at >= first) & (at < last))[:, None]
        left = tl.load(block + left_columns[None, :], mask=run, other=0.0)
        right = tl.load(block + right_columns[None, :], mask=run, other=0.0)
        if D >= 16 and BLOCK >= 16:  # three TF32 passes: FP32 accuracy, a third of IEEE's time
            sums += tl.dot(tl.trans(left), right, input_precision="tf32x3")
        else:  # below tl.dot's smallest tile
            sums += tl.sum(left[:, :, None] * right[:, None, :], axis=0)
        count += (last - first).to(tl.float32)
    return sums, count


@triton.jit
def _logsumexp(logits, mask):
    values = tl.where(mask, logits, -float("inf"))
    top = tl.max(values, axis=0)
    return top + tl.log(tl.sum(tl.exp(values - top), axis=0))


@triton.jit
def _fold_kernel(
    intermediates_ptr,
    columns_ptr,
    output_columns_ptr,
    input_ids_ptr,
    starts_ptr,
    ends_ptr,
    fold_lengths_ptr,
    table_ptr,
    table_size,
    readout_ptr,
    bias_ptr,
    positive_ptr,
    state_in_ptr,
    state_out_ptr,
    scores_ptr,
    ckpt_rows_ptr,
    ckpt_order_ptr,
    ckpt_starts_ptr,
    ckpt_ends_ptr,
    checkpoints_ptr,
    intermediate_stride,
    input_id_stride,
    score_stride,
    state_stride,
    checkpoints_stride,
    state_offset,
    BLOCK: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    S: tl.constexpr,
    OPEN_LENGTH: tl.constexpr,
    CLOSE_LENGTH: tl.constexpr,
    EPS: tl.constexpr,
    HAS_CHECKPOINTS: tl.constexpr,
):
    """One (request, probe) pair per program folds its rows in order, ``BLOCK`` at a time.

    A row completing the opener starts a span from the opener's rows, a row inside a
    span adds its outer product, and a row completing the closer scores the span and
    ends it. The rows up to a boundary row extend the open span at once.

    When ``HAS_CHECKPOINTS`` is set, checkpoint rows for the request are written inline
    during the same pass. ``columns`` is ``[G, S]`` and ``output_columns`` is ``[G]``.
    """
    KEPT_IDS: tl.constexpr = max(OPEN_LENGTH, CLOSE_LENGTH) - 1
    KEPT_ROWS: tl.constexpr = OPEN_LENGTH - 1
    SINGLE_STATE_WIDTH: tl.constexpr = D * D + 1 + KEPT_IDS + KEPT_ROWS * S
    request = tl.program_id(0).to(tl.int64)
    probe = tl.program_id(1).to(tl.int64)
    if starts_ptr is None:
        start = request
        length = tl.cast(1, tl.int64)
    else:
        start = tl.load(starts_ptr + request).to(tl.int64)
        length = tl.load(ends_ptr + request).to(tl.int64) - start
    folded = length
    if fold_lengths_ptr is not None:
        folded = tl.minimum(length, tl.load(fold_lengths_ptr + request).to(tl.int64))

    probe_cols = columns_ptr + probe * S
    probe_output_col = tl.load(output_columns_ptr + probe).to(tl.int64)
    probe_readout = readout_ptr + probe * (K * D * D)
    probe_bias = bias_ptr + probe * K
    probe_positive = positive_ptr + probe * K
    probe_state_offset = state_offset + probe * SINGLE_STATE_WIDTH

    rows = intermediates_ptr + start * intermediate_stride
    scores = scores_ptr + start * score_stride + probe_output_col
    state_in = state_in_ptr + request * state_stride + probe_state_offset
    state_out = state_out_ptr + request * state_stride + probe_state_offset
    kept_ids = state_in + D * D + 1
    kept_rows = kept_ids + KEPT_IDS
    history = (rows, kept_rows, probe_cols, intermediate_stride)
    opening = (table_ptr, table_size)
    closing = (table_ptr + OPEN_LENGTH * table_size, table_size)

    d = tl.arange(0, D)
    cells = d[:, None] * D + d[None, :]
    right = d + S - D  # the right half's positions among the S columns
    left_columns = tl.load(probe_cols + d)
    right_columns = tl.load(probe_cols + right)
    classes = tl.arange(0, K)
    bias = tl.load(probe_bias + classes)
    positive = tl.load(probe_positive + classes) != 0
    count = tl.load(state_in + D * D)
    sums = tl.load(state_in + cells, mask=count != 0.0, other=0.0)

    if HAS_CHECKPOINTS:
        ckpt_idx = tl.load(ckpt_starts_ptr + request).to(tl.int64)
        ckpt_limit = tl.load(ckpt_ends_ptr + request).to(tl.int64)
        has_ckpt = ckpt_idx < ckpt_limit
        last_ckpt_row = tl.load(
            ckpt_rows_ptr + tl.where(has_ckpt, ckpt_limit - 1, 0), mask=has_ckpt, other=0
        ).to(tl.int64)
        last_ckpt_end = tl.where(has_ckpt, last_ckpt_row - start + 1, tl.cast(0, tl.int64))
        max_fold = tl.maximum(folded, last_ckpt_end)
        sentinel = length + 1
        first_ckpt_row = tl.load(
            ckpt_rows_ptr + tl.where(has_ckpt, ckpt_idx, 0), mask=has_ckpt, other=0
        ).to(tl.int64)
        next_ckpt = tl.where(has_ckpt, first_ckpt_row - start, sentinel)
        save_state_early = folded < max_fold
        ids = (input_ids_ptr + start * input_id_stride, kept_ids, max_fold, input_id_stride)
        if save_state_early & (folded == 0):
            _store_state(
                state_out, sums, count, cells, ids, history, tl.cast(0, tl.int64), D, S, KEPT_IDS, KEPT_ROWS
            )
        state_target = tl.where(save_state_early & (folded > 0), folded - 1, sentinel)
    else:
        max_fold = folded
        ids = (input_ids_ptr + start * input_id_stride, kept_ids, max_fold, input_id_stride)

    for begin in range(0, length, BLOCK):
        at = begin + tl.arange(0, BLOCK)
        opens = _completes(*opening, *ids, at, OPEN_LENGTH, KEPT_IDS)
        closes = _completes(*closing, *ids, at, CLOSE_LENGTH, KEPT_IDS)
        # a closing row stores its own score below
        tl.store(scores + at * score_stride, float("nan"), mask=(at < length) & ~closes)
        block = (rows + at[:, None] * intermediate_stride, left_columns, right_columns, at)
        end = tl.minimum(begin + BLOCK, max_fold)
        first = begin  # the block's first row not folded yet
        if HAS_CHECKPOINTS:
            boundary = tl.min(tl.where(opens | closes, at, end), axis=0)
            stop = tl.minimum(boundary, tl.minimum(next_ckpt, state_target))
            while stop < end:
                if stop == boundary:
                    if _completes(*opening, *ids, stop, OPEN_LENGTH, KEPT_IDS):
                        sums = tl.zeros([D, D], tl.float32)
                        for lag in tl.static_range(OPEN_LENGTH):
                            left_row = _row_at(*history, stop - lag, d, S, KEPT_ROWS)
                            right_row = _row_at(*history, stop - lag, right, S, KEPT_ROWS)
                            sums += left_row[:, None] * right_row[None, :]
                        count = tl.cast(OPEN_LENGTH, tl.float32)
                    else:
                        sums, count = _extend(sums, count, *block, first, stop + 1, D, BLOCK)
                        mean = sums / count
                        row_scale = libdevice.fast_powf(tl.sum(mean * mean, axis=1) + EPS, -3 / 16)
                        column_scale = libdevice.fast_powf(tl.sum(mean * mean, axis=0) + EPS, -3 / 16)
                        normalized = row_scale[:, None] * mean * column_scale[None, :]
                        logits = bias
                        for k in tl.static_range(K):
                            weight = tl.load(probe_readout + k * D * D + cells)
                            logit = tl.sum(tl.sum(weight * normalized, axis=1), axis=0)
                            logits += tl.where(classes == k, logit, 0.0)
                        score = _logsumexp(logits, positive) - _logsumexp(logits, ~positive)
                        tl.store(scores + stop * score_stride, score)
                        sums = tl.zeros([D, D], tl.float32)
                        count = 0.0
                    first = stop + 1
                    boundary = tl.min(tl.where((opens | closes) & (at >= first), at, end), axis=0)
                else:
                    sums, count = _extend(sums, count, *block, first, stop + 1, D, BLOCK)
                    first = stop + 1
                if stop == state_target:
                    _store_state(
                        state_out, sums, count, cells, ids, history, folded, D, S, KEPT_IDS, KEPT_ROWS
                    )
                    state_target = sentinel
                while (ckpt_idx < ckpt_limit) & (next_ckpt == stop):
                    orig = tl.load(ckpt_order_ptr + ckpt_idx).to(tl.int64)
                    ckpt_dst = checkpoints_ptr + orig * checkpoints_stride + probe_state_offset
                    _store_state(
                        ckpt_dst, sums, count, cells, ids, history, stop + 1, D, S, KEPT_IDS, KEPT_ROWS
                    )
                    ckpt_idx += 1
                    more = ckpt_idx < ckpt_limit
                    next_row = tl.load(
                        ckpt_rows_ptr + tl.where(more, ckpt_idx, 0), mask=more, other=0
                    ).to(tl.int64)
                    next_ckpt = tl.where(more, next_row - start, sentinel)
                stop = tl.minimum(boundary, tl.minimum(next_ckpt, state_target))
        else:
            row = tl.min(tl.where(opens | closes, at, end), axis=0)  # its first boundary
            while row < end:
                # boundaries cannot overlap: the row completes the opener or the closer
                if _completes(*opening, *ids, row, OPEN_LENGTH, KEPT_IDS):
                    # a new span of the opener's rows; the run before it lies outside any span
                    # or in one this opener discards, so it is never added
                    sums = tl.zeros([D, D], tl.float32)
                    for lag in tl.static_range(OPEN_LENGTH):
                        left_row = _row_at(*history, row - lag, d, S, KEPT_ROWS)
                        right_row = _row_at(*history, row - lag, right, S, KEPT_ROWS)
                        sums += left_row[:, None] * right_row[None, :]
                    count = tl.cast(OPEN_LENGTH, tl.float32)
                else:
                    sums, count = _extend(sums, count, *block, first, row + 1, D, BLOCK)  # through it
                    # the mean with its rows and columns scaled by their energies, read out; with
                    # no span open, sums and count are 0 and the score is NaN
                    mean = sums / count
                    row_scale = libdevice.fast_powf(tl.sum(mean * mean, axis=1) + EPS, -3 / 16)
                    column_scale = libdevice.fast_powf(tl.sum(mean * mean, axis=0) + EPS, -3 / 16)
                    normalized = row_scale[:, None] * mean * column_scale[None, :]
                    logits = bias
                    for k in tl.static_range(K):
                        weight = tl.load(probe_readout + k * D * D + cells)
                        logit = tl.sum(tl.sum(weight * normalized, axis=1), axis=0)
                        logits += tl.where(classes == k, logit, 0.0)
                    score = _logsumexp(logits, positive) - _logsumexp(logits, ~positive)
                    tl.store(scores + row * score_stride, score)
                    sums = tl.zeros([D, D], tl.float32)
                    count = 0.0
                first = row + 1
                row = tl.min(tl.where((opens | closes) & (at >= first), at, end), axis=0)
        sums, count = _extend(sums, count, *block, first, end, D, BLOCK)

    if HAS_CHECKPOINTS:
        if folded == max_fold:
            _store_state(
                state_out, sums, count, cells, ids, history, folded, D, S, KEPT_IDS, KEPT_ROWS
            )
    else:
        _store_state(
            state_out, sums, count, cells, ids, history, folded, D, S, KEPT_IDS, KEPT_ROWS
        )


def _launch_fold(
    *,
    num_probes: int,
    width: int,
    classes: int,
    intermediate_width: int,
    boundaries: _Boundaries,
    readout: torch.Tensor,
    bias: torch.Tensor,
    positive: torch.Tensor,
    columns: torch.Tensor,
    output_columns: torch.Tensor,
    intermediates: torch.Tensor,
    input_ids: torch.Tensor,
    starts: torch.Tensor | None,
    ends: torch.Tensor | None,
    fold_lengths: torch.Tensor | None,
    state: torch.Tensor,
    state_offset: int,
    new_state: torch.Tensor,
    scores: torch.Tensor,
    checkpoint_rows: torch.Tensor | None = None,
    checkpoints: torch.Tensor | None = None,
    ckpt_index: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> None:
    one_row = starts is None
    block = 1 if one_row else 16 if intermediates.shape[0] <= 16 * state.shape[0] else 64
    has_checkpoints = checkpoint_rows is not None and checkpoint_rows.numel() > 0
    if has_checkpoints:
        assert starts is not None and ends is not None and checkpoints is not None
        ckpt_rows, ckpt_order, ckpt_starts, ckpt_ends = (
            ckpt_index
            if ckpt_index is not None
            else _checkpoint_index(checkpoint_rows, starts, ends)
        )
        checkpoints_stride = checkpoints.stride(0)
    else:
        ckpt_rows = ckpt_order = ckpt_starts = ckpt_ends = checkpoints = None
        checkpoints_stride = 0
    _fold_kernel[(int(state.shape[0]), num_probes)](
        intermediates,
        columns,
        output_columns,
        input_ids,
        starts,
        ends,
        fold_lengths,
        boundaries.table,
        boundaries.table.shape[1],
        readout,
        bias,
        positive,
        state,
        new_state,
        scores,
        ckpt_rows,
        ckpt_order,
        ckpt_starts,
        ckpt_ends,
        checkpoints,
        intermediates.stride(0),
        input_ids.stride(0),
        scores.stride(0),
        state.stride(0),
        checkpoints_stride,
        state_offset,
        BLOCK=block,
        D=width,
        K=classes,
        S=intermediate_width,
        OPEN_LENGTH=boundaries.opening_length,
        CLOSE_LENGTH=boundaries.closing_length,
        EPS=EPSILON,
        HAS_CHECKPOINTS=has_checkpoints,
    )


def fold(
    aggregation: _Covariance,
    boundaries: _Boundaries,
    columns: torch.Tensor,
    output_columns: torch.Tensor,
    intermediates: torch.Tensor,
    input_ids: torch.Tensor,
    starts: torch.Tensor | None,
    ends: torch.Tensor | None,
    fold_lengths: torch.Tensor | None,
    state: torch.Tensor,
    state_offset: int,
    new_state: torch.Tensor,
    scores: torch.Tensor,
    checkpoint_rows: torch.Tensor | None = None,
    checkpoints: torch.Tensor | None = None,
) -> None:
    """Request ``b``'s packed rows ``starts[b]`` to ``ends[b]``, the first ``fold_lengths[b]``
    of them, folded into its state, ``state_offset`` into row ``b`` of ``state``; row ``b``
    alone when ``starts`` is None. One launch, never synchronizing with the host. Blocks
    fit the requests: 16 rows for calls of a few rows each, such as speculative verify, 64
    for prefill chunks."""
    _launch_fold(
        num_probes=1,
        width=aggregation.width,
        classes=aggregation.classes,
        intermediate_width=int(columns.numel()),
        boundaries=boundaries,
        readout=aggregation.readout,
        bias=aggregation.bias,
        positive=aggregation._mask,
        columns=columns,
        output_columns=output_columns,
        intermediates=intermediates,
        input_ids=input_ids,
        starts=starts,
        ends=ends,
        fold_lengths=fold_lengths,
        state=state,
        state_offset=state_offset,
        new_state=new_state,
        scores=scores,
        checkpoint_rows=checkpoint_rows,
        checkpoints=checkpoints,
    )


@dataclasses.dataclass(frozen=True, eq=False)
class _CovarianceBatch:
    """Matching covariance probes stacked for one ``(batch, G)`` kernel launch."""

    width: int
    classes: int
    intermediate_width: int
    boundaries: _Boundaries
    readout: torch.Tensor  # [G, K, D, D]
    bias: torch.Tensor  # [G, K]
    positive: torch.Tensor  # [G, K] int8
    columns: torch.Tensor  # [G, S] int64
    output_columns: torch.Tensor  # [G] int64

    @property
    def num_probes(self) -> int:
        return int(self.output_columns.numel())

    @property
    def single_state_width(self) -> int:
        return (
            self.width**2
            + 1
            + self.boundaries.kept_ids
            + self.boundaries.kept_rows * self.intermediate_width
        )

    @property
    def state_width(self) -> int:
        return self.num_probes * self.single_state_width

    def initial_state(self, batch: int, device: torch.device) -> torch.Tensor:
        state = torch.zeros(
            (batch, self.num_probes, self.single_state_width), dtype=torch.float32, device=device
        )
        ids = self.width**2 + 1
        state[:, :, ids : ids + self.boundaries.kept_ids] = -1.0
        return state.reshape(batch, self.state_width)

    def fold(
        self,
        intermediates: torch.Tensor,
        input_ids: torch.Tensor,
        starts: torch.Tensor | None,
        ends: torch.Tensor | None,
        fold_lengths: torch.Tensor | None,
        state: torch.Tensor,
        state_offset: int,
        new_state: torch.Tensor,
        scores: torch.Tensor,
        checkpoint_rows: torch.Tensor | None = None,
        checkpoints: torch.Tensor | None = None,
        ckpt_index: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        _launch_fold(
            num_probes=self.num_probes,
            width=self.width,
            classes=self.classes,
            intermediate_width=self.intermediate_width,
            boundaries=self.boundaries,
            readout=self.readout,
            bias=self.bias,
            positive=self.positive,
            columns=self.columns,
            output_columns=self.output_columns,
            intermediates=intermediates,
            input_ids=input_ids,
            starts=starts,
            ends=ends,
            fold_lengths=fold_lengths,
            state=state,
            state_offset=state_offset,
            new_state=new_state,
            scores=scores,
            checkpoint_rows=checkpoint_rows,
            checkpoints=checkpoints,
            ckpt_index=ckpt_index,
        )


@triton.jit
def _open_span_kernel(
    state_ptr,
    readout_ptr,
    bias_ptr,
    positive_ptr,
    out_ptr,
    state_stride,
    out_stride,
    D: tl.constexpr,
    K: tl.constexpr,
    SINGLE_STATE_WIDTH: tl.constexpr,
    EPS: tl.constexpr,
):
    """One (request, probe) per program: the readout of its open span, NaN for none."""
    request = tl.program_id(0).to(tl.int64)
    probe = tl.program_id(1).to(tl.int64)
    state = state_ptr + request * state_stride + probe * SINGLE_STATE_WIDTH
    d = tl.arange(0, D)
    cells = d[:, None] * D + d[None, :]
    classes = tl.arange(0, K)
    count = tl.load(state + D * D)
    # the fold leaves stale sums in the state once a span closes
    sums = tl.load(state + cells, mask=count != 0.0, other=0.0)
    mean = sums / tl.maximum(count, 1.0)
    row_scale = libdevice.fast_powf(tl.sum(mean * mean, axis=1) + EPS, -3 / 16)
    column_scale = libdevice.fast_powf(tl.sum(mean * mean, axis=0) + EPS, -3 / 16)
    normalized = row_scale[:, None] * mean * column_scale[None, :]
    logits = tl.load(bias_ptr + probe * K + classes)
    positive = tl.load(positive_ptr + probe * K + classes) != 0
    for k in tl.static_range(K):
        weight = tl.load(readout_ptr + probe * (K * D * D) + k * D * D + cells)
        logit = tl.sum(tl.sum(weight * normalized, axis=1), axis=0)
        logits += tl.where(classes == k, logit, 0.0)
    score = _logsumexp(logits, positive) - _logsumexp(logits, ~positive)
    tl.store(out_ptr + request * out_stride + probe, tl.where(count > 0.0, score, float("nan")))


def open_span_scores(
    readout: torch.Tensor,
    bias: torch.Tensor,
    positive: torch.Tensor,
    single_state_width: int,
    state: torch.Tensor,
) -> torch.Tensor:
    """``[B, G]`` scores of the span each request has open, from the state ``[B, G *
    single_state_width]`` of ``G`` stacked probes; NaN where none is open. No host sync."""
    batch, probes = int(state.shape[0]), int(readout.shape[0])
    if batch == 0:
        return state.new_empty((0, probes))
    scores = state.new_empty((batch, probes))
    assert state.shape[1] == probes * single_state_width and state.stride(1) == 1
    _open_span_kernel[(batch, probes)](
        state,
        readout,
        bias,
        positive,
        scores,
        state.stride(0),
        scores.stride(0),
        D=int(readout.shape[-1]),
        K=int(readout.shape[1]),
        SINGLE_STATE_WIDTH=single_state_width,
        EPS=EPSILON,
    )
    return scores
