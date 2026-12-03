# SPDX-License-Identifier: Apache-2.0
"""Gluon and Triton max-over-rolling-mean kernels for one packed window size."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

SUPPORTED_MEANMAX_WINDOWS = frozenset((1, 2, 4, 8, 16, 32, 64))
_MEANMAX_BLOCK_SIZE = 512


@gluon.jit
def _rolling_mean_max_incremental_kernel(
    x,
    cu_seqlens,
    reset,
    tail,
    tail_lens,
    out,
    C: gl.constexpr,
    W: gl.constexpr,
    B: gl.constexpr,
    STAGES: gl.constexpr,
):
    """Write each row's trailing-window mean, clipped at its segment start."""
    gl.static_assert(B >= 4 * W, "B must be at least four rolling windows")
    gl.static_assert((B & (B - 1)) == 0, "B must be a power of two")
    tile = gl.program_id(0).to(gl.int64)
    batch = gl.program_id(1).to(gl.int64)
    channel = gl.program_id(2).to(gl.int64)
    sequence_start = gl.load(cu_seqlens + batch).to(gl.int64)
    sequence_end = gl.load(cu_seqlens + batch + 1).to(gl.int64)
    chunk_length = sequence_end - sequence_start
    old_tail_length = gl.load(tail_lens + batch).to(gl.int64)
    document_base = tile * (B - W)
    if document_base >= chunk_length:
        return

    layout: gl.constexpr = gl.BlockedLayout([1], [32], [1], [0])
    r = gl.arange(0, B, layout=layout)
    source_index = document_base + r - W
    tail_index = old_tail_length + source_index
    from_tail = source_index < 0
    tail_valid = from_tail & (tail_index >= 0)
    chunk_valid = (~from_tail) & (source_index < chunk_length)
    tail_offset = (batch * C + channel) * W + tail_index
    chunk_offset = (sequence_start + source_index) * C + channel
    value = gl.where(
        from_tail,
        gl.load(tail + tail_offset, mask=tail_valid, other=0.0),
        gl.load(x + chunk_offset, mask=chunk_valid, other=0.0),
    ).to(gl.float32)

    is_reset = gl.load(reset + sequence_start + source_index, mask=chunk_valid, other=0) != 0
    no_reset = -(1 << 40)
    last_reset = gl.where(is_reset, source_index, no_reset)
    for stage in gl.static_range(STAGES):
        left = gl.gather(last_reset, (r + B - 2**stage) % B, axis=0)
        last_reset = gl.maximum(last_reset, gl.where(r >= 2**stage, left, no_reset))
    segment_pos = gl.where(
        last_reset > no_reset,
        source_index - last_reset,
        old_tail_length + source_index,
    )

    for stage in gl.static_range(STAGES):
        left = gl.gather(value, (r + B - 2**stage) % B, axis=0)
        value = value + gl.where(segment_pos >= 2**stage, left, 0.0)

    count = gl.minimum(segment_pos + 1, W).to(gl.float32)
    emit = (r >= W) & (source_index < chunk_length)
    gl.store(
        out + (sequence_start + source_index) * C + channel,
        value / count,
        mask=emit,
    )


@gluon.jit
def _rolling_mean_tail_update_kernel(
    x,
    cu_seqlens,
    reset,
    tail_in,
    tail_lens_in,
    tail_out,
    tail_lens_out,
    C: gl.constexpr,
    W: gl.constexpr,
):
    """Write the final segment's last W values without mutating the input tail."""
    batch = gl.program_id(0).to(gl.int64)
    channel = gl.program_id(1).to(gl.int64)
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [1], [0])
    j = gl.arange(0, W, layout=layout)
    sequence_start = gl.load(cu_seqlens + batch).to(gl.int64)
    sequence_end = gl.load(cu_seqlens + batch + 1).to(gl.int64)
    chunk_length = sequence_end - sequence_start
    old_tail_length = gl.load(tail_lens_in + batch).to(gl.int64)

    position = chunk_length - W + j
    is_reset = gl.load(reset + sequence_start + position, mask=position >= 0, other=0) != 0
    last_reset = gl.max(gl.where(is_reset, position, -1), axis=0)
    segment_from = gl.maximum(last_reset, 0)
    kept_old = old_tail_length * (last_reset < 0).to(gl.int64)
    combined_length = kept_old + chunk_length - segment_from
    new_tail_length = gl.minimum(combined_length, W)
    combined_index = combined_length - new_tail_length + j
    from_old = combined_index < kept_old
    old_offset = (batch * C + channel) * W + combined_index
    chunk_index = segment_from + combined_index - kept_old
    chunk_offset = (sequence_start + chunk_index) * C + channel
    value = gl.where(
        from_old,
        gl.load(
            tail_in + old_offset,
            mask=(j < new_tail_length) & from_old,
            other=0.0,
        ),
        gl.load(
            x + chunk_offset,
            mask=(j < new_tail_length) & (~from_old),
            other=0.0,
        ),
    )
    gl.store(
        tail_out + (batch * C + channel) * W + j,
        gl.where(j < new_tail_length, value, 0.0),
    )
    gl.store(
        tail_lens_out + batch + j * 0,
        (new_tail_length + j * 0).to(gl.int32),
        mask=(j == 0) & (channel == 0),
    )


@triton.jit
def _meanmax_decode_kernel(
    intermediates,
    columns,
    output_columns,
    state_in,
    state_out,
    scores,
    intermediate_stride,
    score_stride,
    state_stride,
    state_offset,
    width,
    W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Group state ``[width * W tail | width maxima | length]``.

    The tail holds the request's last ``length`` intermediates per output, oldest
    first, zero past ``length``; ``length`` saturates at ``W``. Maxima are the
    running max of the request's complete-window means, -inf before the first.
    The score is the request's plain mean until a window completes, then the max.
    """
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    c = block * BLOCK + tl.arange(0, BLOCK)
    mask = c < width
    j = tl.arange(0, W)
    column = tl.load(columns + c, mask=mask, other=0).to(tl.int64)
    output = tl.load(output_columns + c, mask=mask, other=0).to(tl.int64)
    x = tl.load(intermediates + row * intermediate_stride + column, mask=mask, other=0.0)
    source = state_in + row * state_stride + state_offset
    tail_end = width * W
    length = tl.load(source + tail_end + width).to(tl.int32)
    # a full tail drops its oldest intermediate to make room
    full = length >= W
    kept = tl.where(full, W - 1, length)
    shift = full.to(tl.int32)
    old = tl.load(
        source + c[:, None] * W + (j[None, :] + shift),
        mask=mask[:, None] & (j[None, :] < kept),
        other=0.0,
    )
    tail = tl.where(j[None, :] == kept, x[:, None], old)
    new_length = kept + 1
    mean = tl.sum(tail, axis=1) / new_length.to(tl.float32)
    complete = new_length >= W
    previous_max = tl.load(source + tail_end + c, mask=mask, other=-float("inf"))
    new_max = tl.where(complete, tl.maximum(previous_max, mean), -float("inf"))
    tl.store(scores + row * score_stride + output, tl.where(complete, new_max, mean), mask=mask)
    target = state_out + row * state_stride + state_offset
    tl.store(target + c[:, None] * W + j[None, :], tail, mask=mask[:, None])
    tl.store(target + tail_end + c, new_max, mask=mask)
    if block == 0:
        tl.store(target + tail_end + width, new_length.to(tl.float32))


@triton.jit
def _compose_segmented_maximum(left_reset, left_value, right_reset, right_value):
    """Running max that restarts at a reset row, in causal order."""
    return (
        left_reset | right_reset,
        tl.where(right_reset != 0, right_value, tl.maximum(left_value, right_value)),
    )


@triton.jit
def _running_max_varlen_kernel(
    x_ptr,
    cu_seqlens_ptr,
    reset_ptr,
    seed_ptr,
    out_ptr,
    state_out_ptr,
    channel_count,
    BLOCK_CHANNELS: tl.constexpr,
    BLOCK_TIME: tl.constexpr,
):
    """Segmented inclusive max-scan of packed rows, seeded from carried maxima."""
    channel_block = tl.program_id(0)
    sequence = tl.program_id(1)
    sequence_start = tl.load(cu_seqlens_ptr + sequence).to(tl.int64)
    sequence_end = tl.load(cu_seqlens_ptr + sequence + 1).to(tl.int64)
    sequence_length = sequence_end - sequence_start
    channels = channel_block * BLOCK_CHANNELS + tl.arange(0, BLOCK_CHANNELS)
    channel_mask = channels < channel_count
    carried = tl.load(
        seed_ptr + sequence * channel_count + channels,
        mask=channel_mask,
        other=float("-inf"),
    ).to(tl.float32)
    if sequence_length == 0:
        tl.store(
            state_out_ptr + sequence * channel_count + channels,
            carried,
            mask=channel_mask,
        )
        return

    time_lanes = tl.arange(0, BLOCK_TIME)
    for block_start in tl.range(0, sequence_length, BLOCK_TIME):
        local_times = block_start + time_lanes
        time_mask = local_times < sequence_length
        mask = channel_mask[:, None] & time_mask[None, :]
        offsets = (sequence_start + local_times)[None, :] * channel_count + channels[:, None]
        values = tl.load(x_ptr + offsets, mask=mask, other=float("-inf")).to(tl.float32)
        resets = tl.load(reset_ptr + sequence_start + local_times, mask=time_mask, other=0).to(
            tl.int32
        )
        resets = tl.broadcast_to(resets[None, :], (BLOCK_CHANNELS, BLOCK_TIME))
        seen_reset, block_max = tl.associative_scan((resets, values), 1, _compose_segmented_maximum)
        output = tl.where(seen_reset != 0, block_max, tl.maximum(carried[:, None], block_max))
        tl.store(out_ptr + offsets, output, mask=mask)
        last_index = tl.minimum(block_start + BLOCK_TIME, sequence_length) - 1 - block_start
        carried = tl.sum(
            tl.where(time_lanes[None, :] == last_index, output, 0.0),
            axis=1,
        )

    tl.store(
        state_out_ptr + sequence * channel_count + channels,
        carried,
        mask=channel_mask,
    )


def _packed(x: torch.Tensor, cu_seqlens: torch.Tensor) -> tuple[int, int, int]:
    if x.ndim != 2 or not x.is_cuda or not x.is_contiguous():
        raise ValueError("x must be a contiguous CUDA tensor shaped [tokens, channels]")
    if x.shape[1] == 0:
        raise ValueError("x must contain at least one channel")
    if not x.is_floating_point():
        raise TypeError("x must have a floating-point dtype")
    if cu_seqlens.ndim != 1 or not cu_seqlens.is_cuda or not cu_seqlens.is_contiguous():
        raise ValueError("cu_seqlens must be a contiguous CUDA vector")
    if cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise TypeError("cu_seqlens must have int32 or int64 dtype")
    if cu_seqlens.device != x.device:
        raise ValueError("x and cu_seqlens must be on the same device")
    return cu_seqlens.numel() - 1, x.shape[0], x.shape[1]


def _validate_state(
    name: str,
    state: torch.Tensor,
    batch: int,
    channels: int,
    x: torch.Tensor,
) -> None:
    if (
        tuple(state.shape) != (batch, channels)
        or state.dtype != torch.float32
        or state.device != x.device
        or not state.is_contiguous()
    ):
        raise ValueError(f"{name} must be contiguous FP32 CUDA [{batch}, {channels}]")


def _validate_reset(reset: torch.Tensor, x: torch.Tensor) -> None:
    if (
        reset.ndim != 1
        or reset.dtype != torch.bool
        or reset.device != x.device
        or not reset.is_contiguous()
        or reset.numel() != x.shape[0]
    ):
        raise ValueError(f"reset must be a contiguous CUDA bool vector with {x.shape[0]} rows")


def running_max_varlen_incremental(
    x: torch.Tensor,
    cu_seqlens: torch.Tensor,
    reset: torch.Tensor,
    seed: torch.Tensor,
    *,
    max_chunk_length: int,
    out: torch.Tensor,
    state_out: torch.Tensor | None,
    block_channels: int,
    block_time: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Segmented running max of packed rows, seeded from per-sequence maxima."""
    batch, total_tokens, channels = _packed(x, cu_seqlens)
    _validate_reset(reset, x)
    if max_chunk_length < 0:
        raise ValueError("max_chunk_length must be nonnegative")
    _validate_state("seed", seed, batch, channels, x)
    if (
        tuple(out.shape) != tuple(x.shape)
        or out.dtype != x.dtype
        or out.device != x.device
        or not out.is_contiguous()
    ):
        raise ValueError("out must be contiguous CUDA with the same shape as x")
    if state_out is None:
        state_out = torch.empty_like(seed)
    else:
        _validate_state("state_out", state_out, batch, channels, x)
    if batch == 0 or total_tokens == 0 or max_chunk_length == 0:
        state_out.copy_(seed)
        return out, state_out
    _running_max_varlen_kernel[(triton.cdiv(channels, block_channels), batch)](
        x,
        cu_seqlens,
        reset.view(torch.int8),
        seed,
        out,
        state_out,
        channels,
        BLOCK_CHANNELS=block_channels,
        BLOCK_TIME=block_time,
        num_warps=4,
    )
    return out, state_out
