# SPDX-License-Identifier: Apache-2.0
"""Mean-max over a pool's rows, for any window from 1 to ``MAX_WINDOW``.

A row's score is, per column, the largest mean over ``window`` consecutive rows of the
pool through that row; while the pool holds fewer than ``window`` rows, its plain mean;
NaN while it holds none or when the row is not emitted.

The state keeps the last ``window`` rows the request folded, oldest first, then the
running max and the pool's row count, capped at ``window``:
``[rows window * S | max S | count 1]``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from . import _common

MAX_WINDOW = 1024
MAX_SPAN_WINDOW = 128


def state_width(window: int, width: int) -> int:
    return (window + 1) * width + 1


def initial_state(batch: int, window: int, width: int, device: torch.device) -> torch.Tensor:
    """An empty pool: no rows, the max at -inf."""
    state = torch.zeros((batch, state_width(window, width)), dtype=torch.float32, device=device)
    state[:, window * width : (window + 1) * width] = -float("inf")
    return state


def fold(
    window: int,
    intermediates: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    state: torch.Tensor,
    reset: torch.Tensor,
    include: torch.Tensor,
    emit: torch.Tensor,
    *,
    checkpoint_rows: torch.Tensor | None = None,
    checkpoints: torch.Tensor | None = None,
    full_ends: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scores ``[T, S]`` and each request's state after its rows ``starts`` to ``ends``.

    At a ``reset`` row the pool empties before the row; an ``include`` row joins the pool;
    an ``emit`` row is scored. When ``checkpoint_rows`` and ``checkpoints`` are supplied,
    checkpoint states are written inline in the same pass. Three launches, no host sync.
    """
    tokens, width = intermediates.shape
    state = state.contiguous()
    requests = int(state.shape[0])
    device = intermediates.device
    scores = torch.full((tokens, width), float("nan"), dtype=torch.float32, device=device)
    new_state = torch.empty_like(state)
    if requests == 0:
        return scores, new_state
    reset, include, emit = (m.view(torch.uint8) for m in (reset, include, emit))
    has_checkpoints = checkpoint_rows is not None and checkpoint_rows.numel() > 0
    if has_checkpoints:
        assert checkpoint_rows is not None and checkpoints is not None
        ckpt_bounds = ends if full_ends is None else full_ends
        ckpt_rows, ckpt_order, ckpt_starts, ckpt_ends = _common._checkpoint_index(
            checkpoint_rows, starts, ckpt_bounds
        )
        has_ckpt = ckpt_ends > ckpt_starts
        last_ckpt = ckpt_rows[(ckpt_ends - 1).clamp(min=0)]
        pack_ends = torch.where(has_ckpt, torch.maximum(ends.to(torch.int64), last_ckpt + 1), ends.to(torch.int64))
        checkpoints_stride = checkpoints.stride(0)
    else:
        ckpt_rows = ckpt_order = ckpt_starts = ckpt_ends = checkpoints = None
        pack_ends = ends
        checkpoints_stride = 0
    # each request's included rows, packed from its first row on
    packed = torch.empty((tokens, width), dtype=torch.float32, device=device)
    # per row: its request (-1 outside every request), the position of its latest included
    # row in the request's stream (the kept rows, then the packed ones), and the pool's
    # rows through it, capped at the window
    owner = torch.full((tokens,), -1, dtype=torch.int32, device=device)
    newest = torch.empty(tokens, dtype=torch.int32, device=device)
    rows = torch.empty(tokens, dtype=torch.int32, device=device)
    means = torch.empty((tokens, width), dtype=torch.float32, device=device)
    block_s = min(triton.next_power_of_2(width), 32)
    # 16 rows a step for calls of a few rows a request; for prefill, blocks of 4096 values
    block = 16 if tokens <= 16 * requests else max(16, min(1024, 4096 // block_s))
    column_blocks = triton.cdiv(width, block_s)
    _pack_kernel[(requests, column_blocks)](
        intermediates,
        starts,
        pack_ends,
        reset,
        include,
        state,
        packed,
        owner,
        newest,
        rows,
        width,
        window,
        intermediates.stride(0),
        state.stride(0),
        BLOCK=block,
        BLOCK_S=block_s,
    )
    window_s = min(triton.next_power_of_2(width), 8)
    # a [rows, lags, columns] tile of at most 4096 values
    lags = min(triton.next_power_of_2(window), 4096 // (16 * window_s))
    _window_kernel[(max(1, triton.cdiv(tokens, 16)), triton.cdiv(width, window_s))](
        packed,
        owner,
        newest,
        rows,
        starts,
        state,
        means,
        tokens,
        width,
        window,
        state.stride(0),
        BLOCK_R=16,
        BLOCK_L=lags,
        BLOCK_S=window_s,
    )
    _max_kernel[(requests, column_blocks)](
        packed,
        means,
        starts,
        ends,
        pack_ends,
        reset,
        include,
        emit,
        rows,
        state,
        new_state,
        scores,
        ckpt_rows,
        ckpt_order,
        ckpt_starts,
        ckpt_ends,
        checkpoints,
        width,
        window,
        state.stride(0),
        scores.stride(0),
        checkpoints_stride,
        BLOCK=block,
        BLOCK_S=block_s,
        BLOCK_L=min(triton.next_power_of_2(window), 4096 // block_s),
        HAS_CHECKPOINTS=has_checkpoints,
    )
    return scores, new_state


@triton.jit
def _segmented_sum(a, a_restarts, b, b_restarts):
    return tl.where(b_restarts != 0, b, a + b), a_restarts | b_restarts


@triton.jit
def _segmented_max(a, a_restarts, b, b_restarts):
    return tl.where(b_restarts != 0, b, tl.maximum(a, b)), a_restarts | b_restarts


@triton.jit
def _pack_kernel(
    x_ptr,
    starts_ptr,
    ends_ptr,
    reset_ptr,
    include_ptr,
    state_ptr,
    packed_ptr,
    owner_ptr,
    newest_ptr,
    rows_ptr,
    S,
    W,
    x_stride,
    state_stride,
    BLOCK: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """One program per (request, block of columns): packs the request's included rows
    from its first row on, and (the first column block) writes each row's owner, newest
    stream position and capped pool count."""
    request = tl.program_id(0).to(tl.int64)
    columns = tl.program_id(1) * BLOCK_S + tl.arange(0, BLOCK_S)
    in_width = columns < S
    first_columns = tl.program_id(1) == 0
    start = tl.load(starts_ptr + request).to(tl.int64)
    end = tl.load(ends_ptr + request).to(tl.int64)
    count = tl.load(state_ptr + request * state_stride + (W + 1) * S).to(tl.int32)
    taken = 0  # included rows packed so far
    lane = tl.arange(0, BLOCK)
    for begin in range(start, end, BLOCK):
        at = begin + lane
        valid = at < end
        restarts = tl.load(reset_ptr + at, mask=valid, other=0).to(tl.int32)
        included = tl.load(include_ptr + at, mask=valid, other=0).to(tl.int32)
        through = taken + tl.cumsum(included, 0)  # included rows through each row
        x = tl.load(
            x_ptr + at[:, None] * x_stride + columns[None, :],
            mask=(valid & (included != 0))[:, None] & in_width[None, :],
            other=0.0,
        )
        tl.store(
            packed_ptr + (start + through - 1)[:, None] * S + columns[None, :],
            x,
            mask=(valid & (included != 0))[:, None] & in_width[None, :],
        )
        pooled, _ = tl.associative_scan((included, restarts), 0, _segmented_sum)
        restarted = tl.cumsum(restarts, 0) > 0
        n = tl.minimum(tl.where(restarted, pooled, count + pooled), W)
        if first_columns:
            tl.store(owner_ptr + at, request.to(tl.int32), mask=valid)
            tl.store(newest_ptr + at, W - 1 + through, mask=valid)
            tl.store(rows_ptr + at, n, mask=valid)
        count = tl.sum(tl.where(lane == BLOCK - 1, n, 0), axis=0)
        taken += tl.sum(included, axis=0)


@triton.jit
def _stream_at(state_row, packed_ptr, start, position, columns, S, W, mask):
    """Stream ``position`` of a request at ``columns``: its kept rows (``position < W``),
    then its packed rows."""
    kept = position < W
    from_state = tl.load(state_row + position * S + columns, mask=mask & kept, other=0.0)
    from_call = tl.load(
        packed_ptr + (start + position - W) * S + columns, mask=mask & (~kept), other=0.0
    )
    return tl.where(kept, from_state, from_call)


@triton.jit
def _window_kernel(
    packed_ptr,
    owner_ptr,
    newest_ptr,
    rows_ptr,
    starts_ptr,
    state_ptr,
    means_ptr,
    T,
    S,
    W,
    state_stride,
    BLOCK_R: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """Each row's mean over its pool's last ``min(count, W)`` rows, summed directly, so
    a window's mean carries only the rounding of its own sum."""
    t = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    columns = tl.program_id(1) * BLOCK_S + tl.arange(0, BLOCK_S)
    in_width = columns < S
    request = tl.load(owner_ptr + t, mask=t < T, other=-1)
    live = request >= 0
    n = tl.load(rows_ptr + t, mask=live, other=0)
    newest = tl.load(newest_ptr + t, mask=live, other=0)
    start = tl.load(starts_ptr + request, mask=live, other=0).to(tl.int64)
    state_row = state_ptr + tl.where(live, request, 0).to(tl.int64) * state_stride
    total = tl.zeros([BLOCK_R, BLOCK_S], tl.float32)
    for lag0 in range(0, tl.max(n, axis=0), BLOCK_L):
        lag = lag0 + tl.arange(0, BLOCK_L)
        position = (newest[:, None] - lag[None, :]).to(tl.int64)  # [R, L]
        inside = lag[None, :] < n[:, None]
        values = _stream_at(
            state_row[:, None, None],
            packed_ptr,
            start[:, None, None],
            position[:, :, None],
            columns[None, None, :],
            S,
            W,
            inside[:, :, None] & in_width[None, None, :],
        )
        total += tl.sum(values, axis=1)
    mean = total / n[:, None].to(tl.float32)
    tl.store(
        means_ptr + t.to(tl.int64)[:, None] * S + columns[None, :],
        mean,
        mask=live[:, None] & in_width[None, :],
    )


@triton.jit
def _store_mm_state(
    dst,
    state_in,
    packed_ptr,
    start,
    taken,
    best,
    count,
    columns,
    in_width,
    S,
    W,
    BLOCK_L: tl.constexpr,
):
    for slot0 in range(0, W, BLOCK_L):
        slot = slot0 + tl.arange(0, BLOCK_L)
        inside = (slot < W)[:, None] & in_width[None, :]
        position = (taken + slot).to(tl.int64)[:, None]
        kept = _stream_at(state_in, packed_ptr, start, position, columns[None, :], S, W, inside)
        tl.store(dst + slot[:, None] * S + columns[None, :], kept, mask=inside)
    tl.store(dst + W * S + columns, best, mask=in_width)
    if tl.program_id(1) == 0:
        tl.store(dst + (W + 1) * S, count.to(tl.float32))


@triton.jit
def _max_kernel(
    packed_ptr,
    means_ptr,
    starts_ptr,
    ends_ptr,
    pack_ends_ptr,
    reset_ptr,
    include_ptr,
    emit_ptr,
    rows_ptr,
    state_in_ptr,
    state_out_ptr,
    scores_ptr,
    ckpt_rows_ptr,
    ckpt_order_ptr,
    ckpt_starts_ptr,
    ckpt_ends_ptr,
    checkpoints_ptr,
    S,
    W,
    state_stride,
    score_stride,
    checkpoints_stride,
    BLOCK: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_L: tl.constexpr,
    HAS_CHECKPOINTS: tl.constexpr,
):
    """One program per (request, block of columns): the running max over complete window
    means, restarting at resets, each emitted row's score, and the new state."""
    request = tl.program_id(0).to(tl.int64)
    columns = tl.program_id(1) * BLOCK_S + tl.arange(0, BLOCK_S)
    in_width = columns < S
    start = tl.load(starts_ptr + request).to(tl.int64)
    fold_end = tl.load(ends_ptr + request).to(tl.int64)
    max_end = tl.load(pack_ends_ptr + request).to(tl.int64)
    state_in = state_in_ptr + request * state_stride
    state_out = state_out_ptr + request * state_stride
    best = tl.load(state_in + W * S + columns, mask=in_width, other=-float("inf"))
    count = tl.load(state_in + (W + 1) * S).to(tl.int32)
    taken = 0
    lane = tl.arange(0, BLOCK)

    if HAS_CHECKPOINTS:
        ckpt_idx = tl.load(ckpt_starts_ptr + request).to(tl.int64)
        ckpt_limit = tl.load(ckpt_ends_ptr + request).to(tl.int64)
        has_ckpt = ckpt_idx < ckpt_limit
        first_ckpt = tl.load(
            ckpt_rows_ptr + tl.where(has_ckpt, ckpt_idx, 0), mask=has_ckpt, other=0
        ).to(tl.int64)
        next_ckpt = tl.where(has_ckpt, first_ckpt, max_end + 1)
        save_state_early = fold_end < max_end
        if save_state_early & (fold_end == start):
            _store_mm_state(
                state_out, state_in, packed_ptr, start, 0, best, count, columns, in_width, S, W, BLOCK_L
            )

    for begin in range(start, max_end, BLOCK):
        at = begin + lane
        valid = at < max_end
        restarts = tl.load(reset_ptr + at, mask=valid, other=0).to(tl.int32)
        included = tl.load(include_ptr + at, mask=valid, other=0).to(tl.int32)
        emitted = tl.load(emit_ptr + at, mask=valid, other=0) != 0
        n = tl.load(rows_ptr + at, mask=valid, other=0)
        cell = valid[:, None] & in_width[None, :]
        mean = tl.load(means_ptr + at[:, None] * S + columns[None, :], mask=cell, other=0.0)
        complete = (included != 0) & (n == W)
        candidate = tl.where(complete[:, None], mean, -float("inf"))
        restarts_2d = tl.broadcast_to(restarts[:, None], (BLOCK, BLOCK_S))
        local, _ = tl.associative_scan((candidate, restarts_2d), 0, _segmented_max)
        restarted = tl.cumsum(restarts, 0) > 0
        running = tl.where(restarted[:, None], local, tl.maximum(best[None, :], local))
        score = tl.where((n < W)[:, None], mean, running)
        score = tl.where((emitted & (n > 0))[:, None], score, float("nan"))
        tl.store(scores_ptr + at[:, None] * score_stride + columns[None, :], score, mask=cell)
        if HAS_CHECKPOINTS:
            through_block = taken + tl.cumsum(included, 0)
            if save_state_early & (fold_end > start) & (fold_end - 1 >= begin) & (fold_end - 1 < begin + BLOCK):
                st_mask = lane == (fold_end - 1 - begin)
                st_best = tl.max(tl.where(st_mask[:, None], running, -float("inf")), axis=0)
                st_count = tl.sum(tl.where(st_mask, n, 0), axis=0)
                st_taken = tl.sum(tl.where(st_mask, through_block, 0), axis=0)
                _store_mm_state(
                    state_out,
                    state_in,
                    packed_ptr,
                    start,
                    st_taken,
                    st_best,
                    st_count,
                    columns,
                    in_width,
                    S,
                    W,
                    BLOCK_L,
                )
            while (ckpt_idx < ckpt_limit) & (next_ckpt < begin + BLOCK):
                c_mask = lane == (next_ckpt - begin)
                c_best = tl.max(tl.where(c_mask[:, None], running, -float("inf")), axis=0)
                c_count = tl.sum(tl.where(c_mask, n, 0), axis=0)
                c_taken = tl.sum(tl.where(c_mask, through_block, 0), axis=0)
                orig = tl.load(ckpt_order_ptr + ckpt_idx).to(tl.int64)
                _store_mm_state(
                    checkpoints_ptr + orig * checkpoints_stride,
                    state_in,
                    packed_ptr,
                    start,
                    c_taken,
                    c_best,
                    c_count,
                    columns,
                    in_width,
                    S,
                    W,
                    BLOCK_L,
                )
                ckpt_idx += 1
                more = ckpt_idx < ckpt_limit
                next_row = tl.load(
                    ckpt_rows_ptr + tl.where(more, ckpt_idx, 0), mask=more, other=0
                ).to(tl.int64)
                next_ckpt = tl.where(more, next_row, max_end + 1)
        # invalid rows carry the last valid row's running max and count
        last = lane == BLOCK - 1
        best = tl.max(tl.where(last[:, None], running, -float("inf")), axis=0)
        last_valid = tl.max(tl.where(valid, lane, -1), axis=0)
        count = tl.sum(tl.where(lane == last_valid, n, 0), axis=0)
        taken += tl.sum(included, axis=0)

    if HAS_CHECKPOINTS:
        if fold_end == max_end:
            _store_mm_state(
                state_out, state_in, packed_ptr, start, taken, best, count, columns, in_width, S, W, BLOCK_L
            )
    else:
        _store_mm_state(
            state_out, state_in, packed_ptr, start, taken, best, count, columns, in_width, S, W, BLOCK_L
        )


def fold_spans(
    window: int,
    boundaries: _common._Boundaries,
    intermediates: torch.Tensor,
    input_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state: torch.Tensor,
    checkpoint_rows: torch.Tensor | None,
    fold_lengths: torch.Tensor | None,
    *,
    ckpt_index: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused single-kernel span fold for mean-max with ``window <= MAX_SPAN_WINDOW``.

    Maintains the exact ``[ring W*S | best S | count 1 | open 1 | kept_ids | kept_rows*S]``
    state layout of ``pooled._fold_spans`` in one Triton launch with no host sync.
    """
    tokens, width = int(intermediates.shape[0]), int(intermediates.shape[1])
    state = state.contiguous()
    requests = int(state.shape[0])
    device = intermediates.device
    scores = torch.empty((tokens, width), dtype=torch.float32, device=device)
    new_state = torch.empty_like(state)
    has_checkpoints = checkpoint_rows is not None and checkpoint_rows.numel() > 0
    if has_checkpoints:
        assert checkpoint_rows is not None
        checkpoints = state.new_empty((int(checkpoint_rows.numel()), state.shape[1]))
    else:
        checkpoints = state[:0]
    if requests == 0:
        if tokens:
            scores.fill_(float("nan"))
        return scores, new_state, checkpoints

    starts, ends = cu_seqlens[:-1], cu_seqlens[1:]
    if has_checkpoints:
        assert checkpoint_rows is not None
        ckpt_rows, ckpt_order, ckpt_starts, ckpt_ends = (
            ckpt_index
            if ckpt_index is not None
            else _common._checkpoint_index(checkpoint_rows, starts, ends)
        )
        checkpoints_stride = checkpoints.stride(0)
    else:
        ckpt_rows = ckpt_order = ckpt_starts = ckpt_ends = None
        checkpoints_stride = 0

    w_pad = triton.next_power_of_2(window)
    block_s = max(1, min(triton.next_power_of_2(width), 512 // w_pad))
    block = 16 if tokens <= 16 * requests else 64
    _span_fold_kernel[(requests, triton.cdiv(width, block_s))](
        intermediates,
        input_ids,
        starts,
        ends,
        fold_lengths,
        boundaries.table,
        boundaries.table.shape[1],
        state,
        new_state,
        scores,
        ckpt_rows,
        ckpt_order,
        ckpt_starts,
        ckpt_ends,
        checkpoints if has_checkpoints else None,
        width,
        intermediates.stride(0),
        input_ids.stride(0),
        state.stride(0),
        scores.stride(0),
        checkpoints_stride,
        W=window,
        W_PAD=w_pad,
        BLOCK=block,
        BLOCK_S=block_s,
        OPEN_LENGTH=boundaries.opening_length,
        CLOSE_LENGTH=boundaries.closing_length,
        HAS_CHECKPOINTS=has_checkpoints,
    )
    return scores, new_state, checkpoints


@triton.jit
def _pooled_row_at(
    rows_ptr,
    kept_rows_ptr,
    row_stride,
    at,
    columns,
    in_width,
    S,
    KEPT_ROWS: tl.constexpr,
):
    """Row ``at >= -KEPT_ROWS`` at ``columns`` from this call or the state's kept rows."""
    row = tl.load(rows_ptr + at * row_stride + columns, mask=(at >= 0) & in_width, other=0.0)
    kept = tl.load(
        kept_rows_ptr + (KEPT_ROWS + at) * S + columns,
        mask=(at < 0) & in_width,
        other=0.0,
    )
    return tl.where(at < 0, kept, row)


@triton.jit
def _push_mm_row(ring, best, count, head, row, slots, W: tl.constexpr):
    """Append one row to the circular window buffer and update the running max."""
    ring = tl.where((slots == head)[:, None], row[None, :], ring)
    head = tl.where(head + 1 == W, 0, head + 1)
    count = tl.minimum(count + 1, W)
    mean = tl.sum(ring, axis=0) / W
    best = tl.where(count == W, tl.maximum(best, mean), best)
    return ring, best, count, head


@triton.jit
def _store_mm_span_state(
    dst,
    ring,
    best,
    count,
    head,
    is_open,
    slots,
    columns,
    in_width,
    ids,
    rows_ptr,
    kept_rows_ptr,
    x_stride,
    folded_count,
    S,
    W: tl.constexpr,
    KEPT_IDS: tl.constexpr,
    KEPT_ROWS: tl.constexpr,
):
    """Write ``[ring W*S | best S | count 1 | open 1 | kept_ids | kept_rows*S]``."""
    out_slot = tl.where(slots >= head, slots - head, slots - head + W)
    tl.store(
        dst + out_slot[:, None] * S + columns[None, :],
        ring,
        mask=(slots < W)[:, None] & in_width[None, :],
    )
    tl.store(dst + W * S + columns, best, mask=in_width)
    seg_offset = (W + 1) * S + 1
    if tl.program_id(1) == 0:
        tl.store(dst + (W + 1) * S, count.to(tl.float32))
        tl.store(dst + seg_offset, tl.where(is_open != 0, 1.0, 0.0))
        for slot in range(KEPT_IDS):
            token = _common._token_at(*ids, folded_count - KEPT_IDS + slot, KEPT_IDS)
            tl.store(dst + seg_offset + 1 + slot, token.to(tl.float32))
    for slot in range(KEPT_ROWS):
        kept = _pooled_row_at(
            rows_ptr,
            kept_rows_ptr,
            x_stride,
            folded_count - KEPT_ROWS + slot,
            columns,
            in_width,
            S,
            KEPT_ROWS,
        )
        tl.store(
            dst + seg_offset + 1 + KEPT_IDS + slot * S + columns,
            kept,
            mask=in_width,
        )


@triton.jit
def _span_fold_kernel(
    x_ptr,
    input_ids_ptr,
    starts_ptr,
    ends_ptr,
    fold_lengths_ptr,
    table_ptr,
    table_size,
    state_in_ptr,
    state_out_ptr,
    scores_ptr,
    ckpt_rows_ptr,
    ckpt_order_ptr,
    ckpt_starts_ptr,
    ckpt_ends_ptr,
    checkpoints_ptr,
    S,
    x_stride,
    input_id_stride,
    state_stride,
    score_stride,
    checkpoints_stride,
    W: tl.constexpr,
    W_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_S: tl.constexpr,
    OPEN_LENGTH: tl.constexpr,
    CLOSE_LENGTH: tl.constexpr,
    HAS_CHECKPOINTS: tl.constexpr,
):
    """One program per (request, column block): fused boundary matching, window ring
    buffer, running max, inline checkpoints, and segment history."""
    KEPT_IDS: tl.constexpr = max(OPEN_LENGTH, CLOSE_LENGTH) - 1
    KEPT_ROWS: tl.constexpr = OPEN_LENGTH - 1
    request = tl.program_id(0).to(tl.int64)
    columns = tl.program_id(1) * BLOCK_S + tl.arange(0, BLOCK_S)
    in_width = columns < S
    slots = tl.arange(0, W_PAD)

    start = tl.load(starts_ptr + request).to(tl.int64)
    end_row = tl.load(ends_ptr + request).to(tl.int64)
    length = end_row - start
    folded = length
    if fold_lengths_ptr is not None:
        folded = tl.minimum(length, tl.load(fold_lengths_ptr + request).to(tl.int64))

    rows = x_ptr + start * x_stride
    scores = scores_ptr + start * score_stride
    state_in = state_in_ptr + request * state_stride
    state_out = state_out_ptr + request * state_stride
    seg_offset = (W + 1) * S + 1
    kept_ids = state_in + seg_offset + 1
    kept_rows = kept_ids + KEPT_IDS
    opening = (table_ptr, table_size)
    closing = (table_ptr + OPEN_LENGTH * table_size, table_size)

    count = tl.load(state_in + (W + 1) * S).to(tl.int32)
    best = tl.load(state_in + W * S + columns, mask=in_width, other=-float("inf"))
    ring_mask = (slots >= W - count) & (slots < W)
    ring = tl.load(
        state_in + slots[:, None] * S + columns[None, :],
        mask=ring_mask[:, None] & in_width[None, :],
        other=0.0,
    )
    head = 0
    is_open = tl.where(tl.load(state_in + seg_offset) != 0.0, 1, 0)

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
            _store_mm_span_state(
                state_out,
                ring,
                best,
                count,
                head,
                is_open,
                slots,
                columns,
                in_width,
                ids,
                rows,
                kept_rows,
                x_stride,
                tl.cast(0, tl.int64),
                S,
                W,
                KEPT_IDS,
                KEPT_ROWS,
            )
        state_target = tl.where(save_state_early & (folded > 0), folded - 1, sentinel)
    else:
        max_fold = folded
        ids = (input_ids_ptr + start * input_id_stride, kept_ids, max_fold, input_id_stride)

    for begin in range(0, length, BLOCK):
        at = begin + tl.arange(0, BLOCK)
        tl.store(
            scores + at[:, None] * score_stride + columns[None, :],
            float("nan"),
            mask=(at < length)[:, None] & in_width[None, :],
        )
        end = tl.minimum(begin + BLOCK, max_fold)
        if begin < end:
            opens = _common._completes(*opening, *ids, at, OPEN_LENGTH, KEPT_IDS)
            closes = _common._completes(*closing, *ids, at, CLOSE_LENGTH, KEPT_IDS)
            first = begin
            boundary = tl.min(tl.where(opens | closes, at, end), axis=0)
            if HAS_CHECKPOINTS:
                stop = tl.minimum(boundary, tl.minimum(next_ckpt, state_target))
                while stop < end:
                    if is_open != 0:
                        for pos in range(first, stop):
                            row = tl.load(rows + pos * x_stride + columns, mask=in_width, other=0.0)
                            ring, best, count, head = _push_mm_row(
                                ring, best, count, head, row, slots, W
                            )
                    if stop == boundary:
                        if _common._completes(*opening, *ids, stop, OPEN_LENGTH, KEPT_IDS):
                            ring = tl.zeros([W_PAD, BLOCK_S], tl.float32)
                            best = tl.full([BLOCK_S], -float("inf"), tl.float32)
                            count = 0
                            head = 0
                            for k in range(OPEN_LENGTH):
                                lag = OPEN_LENGTH - 1 - k
                                row = _pooled_row_at(
                                    rows,
                                    kept_rows,
                                    x_stride,
                                    stop - lag,
                                    columns,
                                    in_width,
                                    S,
                                    KEPT_ROWS,
                                )
                                ring, best, count, head = _push_mm_row(
                                    ring, best, count, head, row, slots, W
                                )
                            is_open = 1
                        else:
                            if is_open != 0:
                                row = tl.load(
                                    rows + stop * x_stride + columns, mask=in_width, other=0.0
                                )
                                ring, best, count, head = _push_mm_row(
                                    ring, best, count, head, row, slots, W
                                )
                                if stop < folded:
                                    plain = tl.sum(ring, axis=0) / count.to(tl.float32)
                                    score = tl.where(count < W, plain, best)
                                    score = tl.where(count > 0, score, float("nan"))
                                    tl.store(
                                        scores + stop * score_stride + columns,
                                        score,
                                        mask=in_width,
                                    )
                                is_open = 0
                        first = stop + 1
                        boundary = tl.min(
                            tl.where((opens | closes) & (at >= first), at, end), axis=0
                        )
                    else:
                        if is_open != 0:
                            row = tl.load(
                                rows + stop * x_stride + columns, mask=in_width, other=0.0
                            )
                            ring, best, count, head = _push_mm_row(
                                ring, best, count, head, row, slots, W
                            )
                        first = stop + 1
                    if stop == state_target:
                        _store_mm_span_state(
                            state_out,
                            ring,
                            best,
                            count,
                            head,
                            is_open,
                            slots,
                            columns,
                            in_width,
                            ids,
                            rows,
                            kept_rows,
                            x_stride,
                            folded,
                            S,
                            W,
                            KEPT_IDS,
                            KEPT_ROWS,
                        )
                        state_target = sentinel
                    while (ckpt_idx < ckpt_limit) & (next_ckpt == stop):
                        orig = tl.load(ckpt_order_ptr + ckpt_idx).to(tl.int64)
                        ckpt_dst = checkpoints_ptr + orig * checkpoints_stride
                        _store_mm_span_state(
                            ckpt_dst,
                            ring,
                            best,
                            count,
                            head,
                            is_open,
                            slots,
                            columns,
                            in_width,
                            ids,
                            rows,
                            kept_rows,
                            x_stride,
                            stop + 1,
                            S,
                            W,
                            KEPT_IDS,
                            KEPT_ROWS,
                        )
                        ckpt_idx += 1
                        more = ckpt_idx < ckpt_limit
                        next_row = tl.load(
                            ckpt_rows_ptr + tl.where(more, ckpt_idx, 0), mask=more, other=0
                        ).to(tl.int64)
                        next_ckpt = tl.where(more, next_row - start, sentinel)
                    stop = tl.minimum(boundary, tl.minimum(next_ckpt, state_target))
            else:
                while boundary < end:
                    if is_open != 0:
                        for pos in range(first, boundary):
                            row = tl.load(rows + pos * x_stride + columns, mask=in_width, other=0.0)
                            ring, best, count, head = _push_mm_row(
                                ring, best, count, head, row, slots, W
                            )
                    if _common._completes(*opening, *ids, boundary, OPEN_LENGTH, KEPT_IDS):
                        ring = tl.zeros([W_PAD, BLOCK_S], tl.float32)
                        best = tl.full([BLOCK_S], -float("inf"), tl.float32)
                        count = 0
                        head = 0
                        for k in range(OPEN_LENGTH):
                            lag = OPEN_LENGTH - 1 - k
                            row = _pooled_row_at(
                                rows,
                                kept_rows,
                                x_stride,
                                boundary - lag,
                                columns,
                                in_width,
                                S,
                                KEPT_ROWS,
                            )
                            ring, best, count, head = _push_mm_row(
                                ring, best, count, head, row, slots, W
                            )
                        is_open = 1
                    else:
                        if is_open != 0:
                            row = tl.load(
                                rows + boundary * x_stride + columns, mask=in_width, other=0.0
                            )
                            ring, best, count, head = _push_mm_row(
                                ring, best, count, head, row, slots, W
                            )
                            plain = tl.sum(ring, axis=0) / count.to(tl.float32)
                            score = tl.where(count < W, plain, best)
                            score = tl.where(count > 0, score, float("nan"))
                            tl.store(
                                scores + boundary * score_stride + columns,
                                score,
                                mask=in_width,
                            )
                            is_open = 0
                    first = boundary + 1
                    boundary = tl.min(
                        tl.where((opens | closes) & (at >= first), at, end), axis=0
                    )
            if is_open != 0:
                for pos in range(first, end):
                    row = tl.load(rows + pos * x_stride + columns, mask=in_width, other=0.0)
                    ring, best, count, head = _push_mm_row(ring, best, count, head, row, slots, W)

    if HAS_CHECKPOINTS:
        if folded == max_fold:
            _store_mm_span_state(
                state_out,
                ring,
                best,
                count,
                head,
                is_open,
                slots,
                columns,
                in_width,
                ids,
                rows,
                kept_rows,
                x_stride,
                folded,
                S,
                W,
                KEPT_IDS,
                KEPT_ROWS,
            )
    else:
        _store_mm_span_state(
            state_out,
            ring,
            best,
            count,
            head,
            is_open,
            slots,
            columns,
            in_width,
            ids,
            rows,
            kept_rows,
            x_stride,
            folded,
            S,
            W,
            KEPT_IDS,
            KEPT_ROWS,
        )


def open_span_scores(window: int, width: int, state: torch.Tensor) -> torch.Tensor:
    """``[B, S]`` scores of the span each request has open, from a span state ``[B, ...]``
    that starts ``[rows window * S | max S | count 1 | open 1]``; NaN where none is open.
    The closing row's formula without a closing row. No host sync."""
    batch = int(state.shape[0])
    rows = state[:, : window * width].reshape(batch, window, width)
    best = state[:, window * width : (window + 1) * width]
    count = state[:, (window + 1) * width, None]
    is_open = state[:, (window + 1) * width + 1, None] != 0
    # the pool is the last ``count`` rows, oldest first
    pool = torch.arange(window, device=state.device)[None, :] >= window - count
    plain = torch.where(pool[:, :, None], rows, 0.0).sum(1) / count.clamp(min=1)
    score = torch.where(count < window, plain, best)
    return torch.where(is_open & (count > 0), score, float("nan"))
