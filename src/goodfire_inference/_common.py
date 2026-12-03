# SPDX-License-Identifier: Apache-2.0
"""Shared span-pattern parsing, boundary tables, and checkpoint indexing helpers."""

from __future__ import annotations

import dataclasses

import torch
import triton
import triton.language as tl

# the state keeps recent input ids as FP32, which holds every integer below 2**24
_MAX_PATTERN_ID = 2**24

# one position of a boundary: its token id, or the ids that may stand there
_Position = int | tuple[int, ...]
_Patterns = tuple[tuple[_Position, ...], tuple[_Position, ...]]


def _parse_patterns(span_patterns: object) -> _Patterns:
    """``(opening, closing)``, each a nonempty sequence of positions, a position a token id
    or a nonempty sequence of the ids that may stand there, all in ``[0, 2**24)``."""

    def position(p: object) -> _Position | None:
        if type(p) is int:
            return p if 0 <= p < _MAX_PATTERN_ID else None
        if (
            isinstance(p, (list, tuple))
            and p
            and all(type(t) is int and 0 <= t < _MAX_PATTERN_ID for t in p)
        ):
            return tuple(sorted(set(p)))
        return None

    if isinstance(span_patterns, (list, tuple)) and len(span_patterns) == 2:
        patterns = tuple(
            tuple(position(p) for p in pattern) if isinstance(pattern, (list, tuple)) else ()
            for pattern in span_patterns
        )
        if all(pattern and None not in pattern for pattern in patterns):
            return patterns
    raise ValueError(
        "span_patterns must be (opening, closing), each a nonempty sequence of positions, "
        f"a position a token id or a nonempty list of them, ids in [0, {_MAX_PATTERN_ID}); "
        f"got {span_patterns!r}"
    )


def _positions(pattern: tuple[_Position, ...]) -> tuple[frozenset[int], ...]:
    """The ids each position of a pattern admits."""
    return tuple(frozenset((p,)) if type(p) is int else frozenset(p) for p in pattern)


@dataclasses.dataclass(frozen=True, eq=False)
class _Boundaries:
    """The input tokens that open and close a span, position by position.

    ``table [L_o + L_c, V]`` is bool, the opener's ``L_o`` positions then the closer's
    ``L_c``: a row completes the opener when, for every ``k``, the input token
    ``L_o - 1 - k`` rows before it is in ``table[k]``, and the closer alike. A span holds
    its whole opener and its whole closer. Past the sums and the count, the state keeps
    the last ``kept_ids`` input ids, for a boundary that straddles calls, and the last
    ``kept_rows`` intermediate rows, for the rows of an opener that came before the call
    completing it.
    """

    table: torch.Tensor
    opening_length: int
    closing_length: int

    @classmethod
    def of(
        cls,
        opening: tuple[frozenset[int], ...],
        closing: tuple[frozenset[int], ...],
        device: torch.device,
    ) -> _Boundaries:
        positions = opening + closing
        size = max(max(tokens, default=0) for tokens in positions) + 1
        table = torch.zeros((len(positions), size), dtype=torch.bool, device=device)
        for k, tokens in enumerate(positions):
            table[k, sorted(tokens)] = True
        return cls(table, len(opening), len(closing))

    @property
    def kept_ids(self) -> int:
        return max(self.opening_length, self.closing_length) - 1

    @property
    def kept_rows(self) -> int:
        return self.opening_length - 1


def _checkpoint_index(
    checkpoint_rows: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sort packed ``checkpoint_rows`` and locate each request's slice ``[ckpt_starts, ckpt_ends)``.

    Zero host sync; handles arbitrary order, multiple checkpoints per request, duplicates,
    and negative skip sentinels (which sort before ``starts >= 0`` and are skipped).
    """
    ckpt_rows, ckpt_order = torch.sort(checkpoint_rows.to(torch.int64))
    ckpt_starts = torch.searchsorted(ckpt_rows, starts.to(torch.int64), right=False)
    ckpt_ends = torch.searchsorted(ckpt_rows, ends.to(torch.int64), right=False)
    return ckpt_rows, ckpt_order, ckpt_starts, ckpt_ends


@triton.jit
def _token_at(input_ids, kept_ids, folded, input_id_stride, at, KEPT_IDS: tl.constexpr):
    """The input id of row ``at >= -KEPT_IDS``; -1, which no table holds, past ``folded``."""
    in_call = (at >= 0) & (at < folded)
    token = tl.load(input_ids + at * input_id_stride, mask=in_call, other=-1)
    kept = tl.load(kept_ids + KEPT_IDS + at, mask=at < 0, other=-1.0)
    return tl.where(at < 0, kept.to(tl.int64), token.to(tl.int64))


@triton.jit
def _completes(
    table_ptr,
    table_size,
    input_ids,
    kept_ids,
    folded,
    input_id_stride,
    at,
    LENGTH: tl.constexpr,
    KEPT_IDS: tl.constexpr,
):
    """Whether row ``at`` completes the pattern of ``table [LENGTH, table_size]``: for
    each position ``p``, the token ``LENGTH - 1 - p`` rows earlier is in ``table[p]``."""
    hit = True
    for position in tl.static_range(LENGTH):
        earlier = at - (LENGTH - 1 - position)
        token = _token_at(input_ids, kept_ids, folded, input_id_stride, earlier, KEPT_IDS)
        known = (token >= 0) & (token < table_size)
        # unmasked: an unknown token reads entry 0, which ``known`` discards; faster than a mask
        hit &= known & (tl.load(table_ptr + position * table_size + tl.where(known, token, 0)) != 0)
    return hit
