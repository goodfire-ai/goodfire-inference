# SPDX-License-Identifier: Apache-2.0
"""Probe forward with explicit per-request state.

A ``Probe`` is immutable: a linear map and one aggregation, loaded together
from one checkpoint (and, for a span aggregation, the tokens or token sequences
that open and close a span). The aggregation is private to the probe: callers
cannot see or choose it.
Aggregation state is a plain FP32 tensor ``[B, probe.state_width]`` that the
caller owns. A probe maps each token to intermediates,
``hidden @ weight.T + bias``, and folds them into its state and scores. Every
function returns new scores and new state and never writes to its inputs.

``scores[t]`` is the aggregate after token ``t``, the score the sequence would
get if it ended there. It depends only on the tokens up to ``t``, not on how
they were split across calls, so a state saved at any row resumes exactly.

A mean-max aggregation without span patterns folds every row of a request from
its first token and never restarts. A span aggregation (covariance, or mean-max
with span patterns) folds only the tokens of spans, such as tool calls, restarts
at each span, and scores each span on the token that closes it; every other row
is NaN.
"""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Iterable, Sequence

import torch
import triton

from . import _common, covariance, meanmax_window, pooled, probe_file
from .covariance import _Covariance, _CovarianceBatch
from .meanmax_window import MAX_SPAN_WINDOW, MAX_WINDOW
from .rolling_mean import (
    _MEANMAX_BLOCK_SIZE,
    SUPPORTED_MEANMAX_WINDOWS,
    _meanmax_decode_kernel,
    _rolling_mean_max_incremental_kernel,
    _rolling_mean_tail_update_kernel,
    running_max_varlen_incremental,
)

_CHECKPOINT_KEYS = frozenset(("weight", "bias", "aggregation"))


def _check_span_patterns(aggregation: object) -> None:
    """Parse a pooled aggregation's ``span_patterns``."""
    if aggregation.span_patterns is not None:
        object.__setattr__(
            aggregation, "span_patterns", _common._parse_patterns(aggregation.span_patterns)
        )


@dataclasses.dataclass(frozen=True)
class _MeanMax:
    """Max over a pool's complete ``window``-token means.

    While the pool is shorter than ``window``, its plain mean. The pool is the whole
    request, or one span when ``span_patterns`` are ``(opening, closing)``.
    """

    window: int
    span_patterns: _common._Patterns | None = None

    def __post_init__(self) -> None:
        if type(self.window) is not int or not 1 <= self.window <= MAX_WINDOW:
            raise ValueError(f"window must be an int in [1, {MAX_WINDOW}], got {self.window!r}")
        _check_span_patterns(self)

    @property
    def compiled(self) -> bool:
        """Whether the fixed-window kernels fold it."""
        return self.window in SUPPORTED_MEANMAX_WINDOWS and self.span_patterns is None


def _pooled(aggregation: object) -> pooled._Inner | None:
    """The pooled fold of a mean-max outside the compiled whole-request windows."""
    if isinstance(aggregation, _MeanMax) and not aggregation.compiled:
        return pooled._Inner(aggregation.window)
    return None


@dataclasses.dataclass(frozen=True, eq=False)
class Probe:
    """``intermediates = hidden @ weight.T + bias``, aggregated into scores.

    Build one with ``Probe.load``, which takes the aggregation from the
    checkpoint. ``weight`` is ``[S, H]`` and ``bias`` is ``[S]``, on one CUDA
    device. Both are stored as contiguous FP32 copies. ``span_token_ids`` are
    the input tokens that open and close a span, for a span aggregation whose
    checkpoint does not name its own ``span_patterns``.

    A mean-max aggregation has one score per intermediate column (``output_width ==
    intermediate_width``), with or without span patterns. A covariance aggregation
    has one.
    """

    weight: torch.Tensor
    bias: torch.Tensor
    _aggregation: _MeanMax | _Covariance = dataclasses.field(repr=False)
    # (open, close): the input tokens that open and close a span
    span_token_ids: tuple[frozenset[int], frozenset[int]] = (frozenset(), frozenset())
    # the probe fires on a score above it, in its scores' units; None when its file
    # names none
    threshold: float | None = None
    _span_boundaries: _common._Boundaries = dataclasses.field(init=False, repr=False)
    # [S] int64: the probe's own intermediate columns, for the decode kernels
    _columns: torch.Tensor = dataclasses.field(init=False, repr=False)
    # [output_width] int64: the probe's own output columns, for the decode kernels
    _output_columns: torch.Tensor = dataclasses.field(init=False, repr=False)

    def __post_init__(self) -> None:
        weight, bias = self.weight, self.bias
        if weight.ndim != 2 or weight.shape[0] < 1:
            raise ValueError(f"weight must be [P, H], got {tuple(weight.shape)}")
        if tuple(bias.shape) != (weight.shape[0],):
            raise ValueError(f"bias must be [{weight.shape[0]}], got {tuple(bias.shape)}")
        if not (weight.is_floating_point() and bias.is_floating_point()):
            raise TypeError("weight and bias must be floating point")
        if not weight.is_cuda or bias.device != weight.device:
            raise ValueError("weight and bias must be on the same CUDA device")
        if not isinstance(self._aggregation, (_MeanMax, _Covariance)):
            raise TypeError(
                f"aggregation must be _MeanMax or _Covariance, got {self._aggregation!r}"
            )
        spans = isinstance(self._aggregation, _Covariance)
        if spans and weight.shape[0] not in (
            self._aggregation.width,
            2 * self._aggregation.width,
        ):
            d = self._aggregation.width
            raise ValueError(
                f"a span probe's weight must be [{2 * d}, H] or, for one shared projection, "
                f"[{d}, H], for its [K, {d}, {d}] readout, got {tuple(weight.shape)}"
            )
        span_open, span_close = (frozenset(ids) for ids in self.span_token_ids)
        for ids in (span_open, span_close):
            if not all(type(token) is int and token >= 0 for token in ids):
                raise ValueError(
                    f"span_token_ids must be nonnegative ints, got {sorted(ids, key=repr)}"
                )
        patterns = getattr(self._aggregation, "span_patterns", None)
        if patterns is None:
            if spans and not (span_open and span_close):
                raise ValueError(
                    "a span probe whose checkpoint names no span_patterns needs "
                    "span_token_ids (open, close), each naming at least one token"
                )
            opening, closing = (span_open,), (span_close,)
        else:
            if span_open or span_close:
                raise ValueError(
                    "this probe's checkpoint names its span_patterns, so it takes no span_token_ids"
                )
            opening, closing = (_common._positions(pattern) for pattern in patterns)
        if _can_overlap(opening, closing):
            raise ValueError(
                "span boundaries must not overlap: no token both opens and closes, and "
                "no opener or closer can begin inside another one"
            )
        object.__setattr__(self, "weight", weight.detach().to(torch.float32).contiguous())
        object.__setattr__(self, "bias", bias.detach().to(torch.float32).contiguous())
        object.__setattr__(self, "span_token_ids", (span_open, span_close))
        object.__setattr__(
            self,
            "_span_boundaries",
            _common._Boundaries.of(opening, closing, weight.device),
        )
        if spans:
            object.__setattr__(self, "_aggregation", self._aggregation.on(weight.device))
        object.__setattr__(
            self, "_columns", torch.arange(self.intermediate_width, device=weight.device)
        )
        object.__setattr__(
            self,
            "_output_columns",
            torch.arange(self.output_width, device=weight.device),
        )

    @property
    def input_width(self) -> int:
        return int(self.weight.shape[1])

    @property
    def intermediate_width(self) -> int:
        """Intermediate columns: the rows of ``weight``."""
        return int(self.weight.shape[0])

    @property
    def output_width(self) -> int:
        """Score columns: one per intermediate column for mean-max, one for covariance."""
        if isinstance(self._aggregation, _Covariance):
            return 1
        return int(self.weight.shape[0])

    @property
    def device(self) -> torch.device:
        return self.weight.device

    @property
    def scores_open_spans(self) -> bool:
        """Whether it is a span probe, whose open span ``probe_score_open_spans`` reads."""
        aggregation = self._aggregation
        return isinstance(aggregation, _Covariance) or aggregation.span_patterns is not None

    # compiled mean-max keeps the request's last W intermediates per output, the running
    # max of its complete-window means, and its length capped at W: [P * W | P | 1].
    # a covariance span probe keeps the open span's sum of l r^T and its token count
    # (0 when no span is open), then the last input ids and intermediate rows its
    # boundaries need: [d * d | 1 | kept ids | kept rows * S], nothing kept for
    # one-token boundaries. a pooled fold (pooled.py) keeps its aggregation's state,
    # then its segment's.
    @property
    def state_width(self) -> int:
        """FP32 values per request the caller must store."""
        aggregation = self._aggregation
        inner = _pooled(aggregation)
        if inner is not None:
            rows = int(self.weight.shape[0])
            return inner.state_width(rows) + pooled.segment_width(self._pooled_boundaries, rows)
        if isinstance(aggregation, _MeanMax):
            outputs = self.output_width
            return outputs * aggregation.window + outputs + 1
        return (
            self._kept_ids_offset
            + self._span_boundaries.kept_ids
            + (self._span_boundaries.kept_rows * self.intermediate_width)
        )

    @property
    def _pooled_boundaries(self) -> _common._Boundaries | None:
        """A pooled probe's span boundaries; None when it pools the whole request."""
        if getattr(self._aggregation, "span_patterns", None) is None:
            return None
        return self._span_boundaries

    @property
    def _kept_ids_offset(self) -> int:
        """Where a span probe's kept ids start in its state."""
        assert isinstance(self._aggregation, _Covariance)
        return self._aggregation.width**2 + 1

    def initial_state(self, batch: int) -> torch.Tensor:
        """State for ``batch`` requests that have seen no tokens."""
        inner = _pooled(self._aggregation)
        if inner is not None:
            width, device = int(self.weight.shape[0]), self.device
            return torch.cat(
                (
                    inner.initial_state(batch, width, device),
                    pooled.initial_segment(self._pooled_boundaries, batch, width, device),
                ),
                dim=1,
            )
        state = torch.zeros((batch, self.state_width), dtype=torch.float32, device=self.device)
        if isinstance(self._aggregation, _Covariance):
            # no span open (a zero count) and no ids kept: -1 is no token
            ids = self._kept_ids_offset
            state[:, ids : ids + self._span_boundaries.kept_ids] = -1.0
            return state
        tail = self.output_width * self._aggregation.window
        state[:, tail : tail + self.output_width] = -float("inf")
        return state

    @classmethod
    def load(
        cls,
        path: str | os.PathLike[str],
        device: torch.device | str | int,
        *,
        span_token_ids: tuple[Iterable[int], Iterable[int]] = ((), ()),
    ) -> Probe:
        """Load a ``.safetensors`` or ``.pt`` probe file,
        ``{"format_version": 2, "serving": checkpoint, "core": ...}``,
        or a bare checkpoint ``{"weight": [S, H], "bias": [S], "aggregation": {...}}``.

        A probe file whose ``serving`` is None raises. A checkpoint's ``aggregation`` is
        ``{"type": "meanmax", "window": int}`` or a covariance probe's aggregation.
        Without span patterns, mean-max folds the whole request. Mean-max and covariance
        may name the input token sequences that open and close a span,
        ``"span_patterns": {"opening": [...], "closing": [...]}``, and then pool each
        span alone. A pattern position is a token id or a list of the ids that may stand
        there.

        A format_version 2 file's aggregation takes no ``"reset"``. In a bare checkpoint
        or a format_version 1 file, a mean-max without span patterns must say
        ``"reset": "never"``, since there a missing reset meant per turn; ``"turn"`` or
        no ``"reset"`` raises. A span aggregation takes none. ``span_token_ids`` are
        ``(open, close)``, the input tokens that open and close a span; a span probe
        whose checkpoint names no ``span_patterns`` needs at least one of each, and one
        that does takes none.
        """
        return cls.from_checkpoint(
            probe_file.load_probe_file(path, map_location="cpu"),
            device,
            span_token_ids=span_token_ids,
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: object,
        device: torch.device | str | int,
        *,
        span_token_ids: tuple[Iterable[int], Iterable[int]] = ((), ()),
    ) -> Probe:
        """``load`` for a checkpoint dict already in memory."""
        threshold, version = None, probe_file.RESET_VERSION
        if probe_file.is_probe_file(checkpoint):
            threshold = probe_file.threshold(checkpoint)
            version = checkpoint["format_version"]
            checkpoint = probe_file.serving(checkpoint)
        if not isinstance(checkpoint, dict) or set(checkpoint) != _CHECKPOINT_KEYS:
            found = (
                sorted(map(str, checkpoint))
                if isinstance(checkpoint, dict)
                else type(checkpoint).__name__
            )
            raise ValueError(
                "probe checkpoint must hold exactly 'weight', 'bias' and "
                f"'aggregation', got {found}"
            )
        weight, bias = checkpoint["weight"], checkpoint["bias"]
        if not (isinstance(weight, torch.Tensor) and isinstance(bias, torch.Tensor)):
            raise TypeError("checkpoint weight and bias must be tensors")
        if weight.ndim != 2:
            raise ValueError(f"weight must be [P, H], got {tuple(weight.shape)}")
        aggregation = _aggregation_from_config(
            checkpoint["aggregation"],
            takes_reset=version <= probe_file.RESET_VERSION,
        )
        return cls(
            weight.to(device),
            bias.to(device),
            aggregation,
            span_token_ids,
            threshold,
        )


def _aggregation_from_config(config: object, *, takes_reset: bool) -> _MeanMax | _Covariance:
    """Parse a checkpoint's aggregation config.

    ``takes_reset`` is True for a bare checkpoint or a format_version 1 file, whose
    whole-request mean-max aggregations say ``"reset": "never"``.
    """
    if isinstance(config, dict):
        kind = config.get("type")
        if "reset" in config and not takes_reset:
            raise ValueError(
                f"a format_version {probe_file.FORMAT_VERSION} probe file's aggregation "
                "takes no 'reset': its span_patterns alone set where its state restarts"
            )
        keys = set(config) - {"reset"}
        spans = "span_patterns" in config
        if kind == "meanmax" and spans:
            if "reset" in config:
                raise ValueError("a span-pooled aggregation takes no 'reset'")
            keys -= {"span_patterns"}
        if kind == "meanmax" and keys == {"type", "window"}:
            if takes_reset and not spans:
                _check_never(kind, config)
            return _MeanMax(config["window"], _span_patterns(config))
        if kind == "covariance" and set(config) - {"span_patterns"} == {
            "type",
            "readout",
            "bias",
            "positive",
        }:
            return _Covariance(
                config["readout"], config["bias"], config["positive"], _span_patterns(config)
            )
    raise ValueError(
        "checkpoint aggregation must be {'type': 'meanmax', 'window': int} or "
        "{'type': 'covariance', 'readout', 'bias', 'positive'}, optionally with "
        "'span_patterns'. In a bare checkpoint or a format_version 1 file, a mean-max "
        f"without 'span_patterns' also says 'reset': 'never'; got {config!r}"
    )


def _check_never(kind: str, config: dict) -> None:
    """In a bare checkpoint or a format_version 1 file, a stateful aggregation without
    span patterns must say ``"reset": "never"``: there a missing reset meant per turn."""
    if config.get("reset") == "never":
        return
    found = repr(config["reset"]) if "reset" in config else "no 'reset'"
    raise ValueError(
        f"aggregation {kind!r} without span_patterns in a bare checkpoint or a "
        f"format_version 1 file must say 'reset': 'never', got {found}. Turn resets "
        f"were removed: re-export the probe as a format_version {probe_file.FORMAT_VERSION} "
        "file, which folds the whole request without span_patterns and restarts at each "
        "span with them"
    )


def _span_patterns(config: dict) -> tuple[Sequence[object], Sequence[object]] | None:
    """A checkpoint's ``{"opening": [...], "closing": [...]}``, if it has one."""
    if "span_patterns" not in config:
        return None
    patterns = config["span_patterns"]
    if not isinstance(patterns, dict) or set(patterns) != {"opening", "closing"}:
        raise ValueError(
            "checkpoint span_patterns must be {'opening': [...], 'closing': [...]}, "
            f"got {patterns!r}"
        )
    return patterns["opening"], patterns["closing"]


def _can_overlap(opening: tuple[frozenset[int], ...], closing: tuple[frozenset[int], ...]) -> bool:
    """Whether one boundary can begin inside another, or two different ones on the
    same token: a pattern's tokens from some position on can match another's first."""
    pairs = (
        (opening, opening, 1),
        (closing, closing, 1),
        (opening, closing, 0),
        (closing, opening, 0),
    )
    return any(
        all(a & b for a, b in zip(first[shift:], second, strict=False))
        for first, second, lowest in pairs
        for shift in range(lowest, len(first))
    )


@dataclasses.dataclass(frozen=True)
class _Group:
    """Members of a ``ProbeSet`` folded in one kernel launch."""

    probe: Probe
    # [S_g] int64: the group's columns among the set's intermediates
    columns: torch.Tensor
    # [P_g] int64: the group's columns among the set's outputs
    output_columns: torch.Tensor
    # the group's columns in the set's state
    state_columns: slice
    cov_batch: _CovarianceBatch | None = None


@dataclasses.dataclass(frozen=True, eq=False)
class ProbeSet:
    """Probes folded together, each with its own aggregation.

    Intermediates and scores hold the members' columns side by side, in member
    order: ``[T, intermediate_width]`` and ``[T, output_width]``. State is one
    ``[state_width]`` row per request, laid
    out privately. Members that share an aggregation fold in one pass, so a
    set of many single-output probes costs one pass per distinct aggregation,
    not one per probe. Which members share one stays private, as each probe's
    aggregation does.

    Every member must be on one device and take the same hidden width; its span
    probes open and close spans on the same tokens or token sequences. ``weight``
    and ``bias`` are the members' stacked in order, ``[intermediate_width, H]`` and
    ``[intermediate_width]``.
    """

    members: tuple[Probe, ...]
    weight: torch.Tensor = dataclasses.field(init=False, repr=False)
    bias: torch.Tensor = dataclasses.field(init=False, repr=False)
    _groups: tuple[_Group, ...] = dataclasses.field(init=False, repr=False)

    def __init__(self, members: Sequence[Probe]) -> None:
        members = tuple(members)
        if not members or not all(isinstance(m, Probe) for m in members):
            raise TypeError("a ProbeSet needs at least one Probe, and only Probes")
        first = members[0]
        for member in members[1:]:
            if member.device != first.device or member.input_width != first.input_width:
                raise ValueError(
                    "every member of a ProbeSet must share a device and an input width"
                )
        # Legacy caller-supplied span_token_ids cannot mix with span_patterns or
        # differ across members; checkpoint-owned span_patterns group independently.
        legacy_spans = {
            m.span_token_ids
            for m in members
            if isinstance(m._aggregation, _Covariance) and m._aggregation.span_patterns is None
        }
        has_patterns = any(
            isinstance(m._aggregation, _Covariance) and m._aggregation.span_patterns is not None
            for m in members
        )
        if len(legacy_spans) > 1 or (legacy_spans and has_patterns):
            raise ValueError("the span probes of a ProbeSet must share their span boundaries")
        object.__setattr__(self, "members", members)
        object.__setattr__(self, "weight", torch.cat([m.weight for m in members]))
        object.__setattr__(self, "bias", torch.cat([m.bias for m in members]))
        object.__setattr__(self, "_groups", _group_by_aggregation(members))

    @property
    def input_width(self) -> int:
        return self.members[0].input_width

    @property
    def intermediate_width(self) -> int:
        """The members' weight rows."""
        return int(self.weight.shape[0])

    @property
    def output_width(self) -> int:
        return sum(member.output_width for member in self.members)

    @property
    def device(self) -> torch.device:
        return self.members[0].device

    @property
    def scores_open_spans(self) -> bool:
        return any(member.scores_open_spans for member in self.members)

    @property
    def span_token_ids(self) -> tuple[frozenset[int], frozenset[int]]:
        """The span probes' (open, close) tokens; empty without a span probe."""
        for member in self.members:
            if isinstance(member._aggregation, _Covariance):
                return member.span_token_ids
        return (frozenset(), frozenset())

    @property
    def state_width(self) -> int:
        """FP32 values per request the caller must store."""
        return self._groups[-1].state_columns.stop

    def initial_state(self, batch: int) -> torch.Tensor:
        """State for ``batch`` requests that have seen no tokens."""
        parts = []
        for g in self._groups:
            if g.cov_batch is not None:
                parts.append(g.cov_batch.initial_state(batch, self.device))
            else:
                parts.append(g.probe.initial_state(batch))
        return torch.cat(parts, dim=1)


def _group_by_aggregation(members: tuple[Probe, ...]) -> tuple[_Group, ...]:
    intermediates, outputs = [0], [0]
    for member in members:
        intermediates.append(intermediates[-1] + int(member.weight.shape[0]))
        outputs.append(outputs[-1] + member.output_width)
    # matching aggregations batch into one kernel launch: linear mean-max probes stack
    # by aggregation, covariance probes by (D, K, S, spans).
    by_aggregation: dict[object, list[int]] = {}
    for index, member in enumerate(members):
        aggregation = member._aggregation
        if isinstance(aggregation, _Covariance):
            key: object = (
                "cov",
                aggregation.width,
                aggregation.classes,
                member.intermediate_width,
                aggregation.span_patterns,
                member.span_token_ids,
            )
        else:
            key = aggregation
        by_aggregation.setdefault(key, []).append(index)
    groups = []
    state_start = 0
    device = members[0].device
    for indices in by_aggregation.values():
        first = members[indices[0]]
        if isinstance(first._aggregation, _Covariance):
            ms = [members[i] for i in indices]
            cols_2d = (
                torch.stack([torch.arange(intermediates[i], intermediates[i + 1]) for i in indices])
                .to(device)
                .contiguous()
            )
            out_cols = torch.tensor([outputs[i] for i in indices], dtype=torch.int64, device=device)
            cov_batch = _CovarianceBatch(
                width=first._aggregation.width,
                classes=first._aggregation.classes,
                intermediate_width=first.intermediate_width,
                boundaries=first._span_boundaries,
                readout=torch.stack([m._aggregation.readout for m in ms]).contiguous(),
                bias=torch.stack([m._aggregation.bias for m in ms]).contiguous(),
                positive=torch.stack([m._aggregation._mask for m in ms]).contiguous(),
                columns=cols_2d,
                output_columns=out_cols,
            )
            state_end = state_start + cov_batch.state_width
            groups.append(
                _Group(
                    first,
                    cols_2d.reshape(-1),
                    out_cols,
                    slice(state_start, state_end),
                    cov_batch=cov_batch,
                )
            )
            state_start = state_end
            continue
        if len(indices) == 1:
            stacked = first
        else:
            stacked = Probe(
                torch.cat([members[i].weight for i in indices]),
                torch.cat([members[i].bias for i in indices]),
                first._aggregation,
                first.span_token_ids,
            )
        columns = torch.cat([torch.arange(intermediates[i], intermediates[i + 1]) for i in indices])
        output_columns = torch.cat([torch.arange(outputs[i], outputs[i + 1]) for i in indices])
        state_end = state_start + stacked.state_width
        groups.append(
            _Group(
                stacked,
                columns.to(device),
                output_columns.to(device),
                slice(state_start, state_end),
            )
        )
        state_start = state_end
    return tuple(groups)


def probe_fwd_prefill(
    probe: Probe | ProbeSet,
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    checkpoint_rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Score new packed sequences from the initial state.

    ``input_ids [T]`` are the rows' input tokens; they place the spans. Returns
    ``scores [T, output_width]``, ``state [B, state_width]``, and the state after
    each packed row in ``checkpoint_rows`` (``[K, state_width]``, ``K = 0`` when
    omitted).
    """
    _check_hidden(probe, hidden_states)
    return probe_fold_prefill(
        probe,
        _project(probe, hidden_states),
        input_ids,
        cu_seqlens,
        checkpoint_rows=checkpoint_rows,
    )


def probe_fwd_continual_prefill(
    probe: Probe | ProbeSet,
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state: torch.Tensor,
    *,
    checkpoint_rows: torch.Tensor | None = None,
    fold_lengths: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fold newly arrived packed tokens into ``state``.

    ``input_ids`` and ``cu_seqlens`` describe only the new tokens; a request
    with none may repeat its boundary. Row ``b`` of ``state`` is request
    ``b``'s state before these tokens: a previous result, a checkpoint, or an
    initial row. ``fold_lengths [B]`` folds only the first ``fold_lengths[b]``
    rows of request ``b`` (see ``probe_fold_continual_prefill``). Returns the
    same triple as ``probe_fwd_prefill``.
    """
    _check_hidden(probe, hidden_states)
    return probe_fold_continual_prefill(
        probe,
        _project(probe, hidden_states),
        input_ids,
        cu_seqlens,
        state,
        checkpoint_rows=checkpoint_rows,
        fold_lengths=fold_lengths,
    )


def probe_fwd_decode(
    probe: Probe | ProbeSet,
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold one new token per request: ``hidden_states [B, H]``, ``input_ids [B]``.

    Returns ``scores [B, output_width]`` and the new state. Never synchronizes
    with the host, so it can be captured in a CUDA graph.
    """
    _check_hidden(probe, hidden_states)
    return probe_fold_decode(probe, _project(probe, hidden_states), input_ids, state)


def probe_fold_prefill(
    probe: Probe | ProbeSet,
    intermediates: torch.Tensor,
    input_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    checkpoint_rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``probe_fwd_prefill`` for intermediates the caller already computed.

    ``intermediates [T, intermediate_width]`` is contiguous FP32
    ``hidden @ weight.T + bias``, for example from an epilogue fused into the
    engine's own kernels.
    """
    batch = _check_packed(probe, intermediates, cu_seqlens)
    _check_input_ids(probe, input_ids, intermediates)
    _check_checkpoint_rows(checkpoint_rows, intermediates)
    return _fold(
        probe,
        intermediates,
        input_ids,
        cu_seqlens,
        probe.initial_state(batch),
        checkpoint_rows,
        None,
    )


def probe_fold_continual_prefill(
    probe: Probe | ProbeSet,
    intermediates: torch.Tensor,
    input_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state: torch.Tensor,
    *,
    checkpoint_rows: torch.Tensor | None = None,
    fold_lengths: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``probe_fwd_continual_prefill`` for intermediates the caller already computed.

    ``fold_lengths [B]``, int32 or int64, folds only the first
    ``fold_lengths[b]`` rows of request ``b``, for rows that turn out not to
    belong to the request. The returned state is the state after those rows,
    or the incoming one when ``fold_lengths[b]`` is 0; the scores of rows past
    them, and checkpoints taken past them, are unspecified. Each value must lie in
    ``[0, cu_seqlens[b + 1] - cu_seqlens[b]]``.
    """
    batch = _check_packed(probe, intermediates, cu_seqlens)
    _check_input_ids(probe, input_ids, intermediates)
    _check_state(probe, state, batch)
    _check_checkpoint_rows(checkpoint_rows, intermediates)
    _check_fold_lengths(probe, fold_lengths, batch)
    return _fold(
        probe,
        intermediates,
        input_ids,
        cu_seqlens,
        state,
        checkpoint_rows,
        fold_lengths,
    )


def probe_fold_decode(
    probe: Probe | ProbeSet,
    intermediates: torch.Tensor,
    input_ids: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``probe_fwd_decode`` for intermediates the caller already computed:
    ``intermediates [B, intermediate_width]``.
    """
    _check_intermediates(probe, intermediates)
    _check_input_ids(probe, input_ids, intermediates)
    batch = int(intermediates.shape[0])
    _check_state(probe, state, batch)
    scores = intermediates.new_empty((batch, probe.output_width))
    new_state = torch.empty_like(state)
    if batch == 0:
        return scores, new_state
    if isinstance(probe, ProbeSet):
        for g in probe._groups:
            if g.cov_batch is not None:
                g.cov_batch.fold(
                    intermediates,
                    input_ids,
                    None,
                    None,
                    None,
                    state,
                    g.state_columns.start,
                    new_state,
                    scores,
                )
            else:
                _decode_group(
                    g.probe,
                    g.columns,
                    g.output_columns,
                    g.state_columns.start,
                    intermediates,
                    input_ids,
                    state,
                    scores,
                    new_state,
                )
        return scores, new_state
    _decode_group(
        probe,
        probe._columns,
        probe._output_columns,
        0,
        intermediates,
        input_ids,
        state,
        scores,
        new_state,
    )
    return scores, new_state


def probe_score_open_spans(probe: Probe | ProbeSet, state: torch.Tensor) -> torch.Tensor:
    """Score the span each request has open: ``state [B, state_width]`` to ``scores [B,
    output_width]``.

    A span is scored on the row that closes it; a request that ends inside a span gets
    no such row. Call this on a request's last state to score that span as if it closed
    there. Outputs without spans, and requests with no span open, are NaN. No host sync.
    """
    _check_state(probe, state, int(state.shape[0]))
    if isinstance(probe, Probe):
        return _open_span_scores(probe, None, state)
    scores = state.new_full((int(state.shape[0]), probe.output_width), float("nan"))
    for g in probe._groups:
        if g.probe.scores_open_spans:
            part = _open_span_scores(g.probe, g.cov_batch, state[:, g.state_columns])
            scores[:, g.output_columns] = part
    return scores


def _open_span_scores(
    probe: Probe, batch: _CovarianceBatch | None, state: torch.Tensor
) -> torch.Tensor:
    aggregation = probe._aggregation
    if batch is not None:
        return covariance.open_span_scores(
            batch.readout, batch.bias, batch.positive, batch.single_state_width, state
        )
    if isinstance(aggregation, _Covariance):
        return covariance.open_span_scores(
            aggregation.readout[None],
            aggregation.bias[None],
            aggregation._mask[None],
            probe.state_width,
            state,
        )
    if aggregation.span_patterns is not None:
        return meanmax_window.open_span_scores(
            aggregation.window, probe.intermediate_width, state
        )
    return state.new_full((int(state.shape[0]), probe.output_width), float("nan"))


def score_linear_probe(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    """Score packed hidden rows: ``logits = hidden @ W.T + b``."""
    assert hidden_states.ndim == 2, (
        f"hidden_states must be [T, H], got {tuple(hidden_states.shape)}"
    )
    assert weight.ndim == 2, f"weight must be [P, H], got {tuple(weight.shape)}"
    assert bias.ndim == 1, f"bias must be [P], got {tuple(bias.shape)}"
    tokens, hidden = hidden_states.shape
    n_outputs, weight_hidden = weight.shape
    assert n_outputs >= 1, f"n_outputs must be >= 1, got {n_outputs}"
    assert weight_hidden == hidden, (
        f"weight hidden {weight_hidden} != hidden_states hidden {hidden}"
    )
    assert int(bias.shape[0]) == n_outputs, (
        f"bias length {int(bias.shape[0])} != n_outputs {n_outputs}"
    )
    assert hidden_states.is_floating_point(), hidden_states.dtype
    assert weight.is_floating_point(), weight.dtype
    assert bias.is_floating_point(), bias.dtype
    assert weight.device == hidden_states.device, (
        weight.device,
        hidden_states.device,
    )
    assert bias.device == hidden_states.device, (bias.device, hidden_states.device)

    classifier = weight.detach().to(dtype=torch.float32).contiguous()
    intercept = bias.detach().to(dtype=torch.float32).contiguous()
    mix = hidden_states.to(dtype=classifier.dtype)
    logits = torch.empty((tokens, n_outputs), dtype=torch.float32, device=hidden_states.device)
    if tokens == 0:
        return logits
    torch.mm(mix, classifier.t(), out=logits)
    logits.add_(intercept)
    return logits


def _project(probe: Probe | ProbeSet, hidden_states: torch.Tensor) -> torch.Tensor:
    return score_linear_probe(hidden_states, probe.weight, probe.bias)


def _fold(
    probe: Probe | ProbeSet,
    intermediates: torch.Tensor,
    input_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state: torch.Tensor,
    checkpoint_rows: torch.Tensor | None,
    fold_lengths: torch.Tensor | None,
    *,
    ckpt_index: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if isinstance(probe, ProbeSet):
        return _fold_set(
            probe,
            intermediates,
            input_ids,
            cu_seqlens,
            state,
            checkpoint_rows,
            fold_lengths,
        )
    tokens = int(intermediates.shape[0])
    if tokens == 0:
        scores = intermediates.new_empty((0, probe.output_width))
        return scores, state.clone(), _no_checkpoints(probe)
    if checkpoint_rows is not None and checkpoint_rows.numel() == 0:
        checkpoint_rows = None
    inner = _pooled(probe._aggregation)
    if inner is not None:
        return pooled.fold(
            inner,
            probe._pooled_boundaries,
            intermediates,
            input_ids,
            cu_seqlens,
            state,
            checkpoint_rows,
            fold_lengths,
            ckpt_index=ckpt_index,
        )
    span_fold = _span_fold(probe._aggregation)
    if span_fold is not None:
        scores = intermediates.new_empty((tokens, 1))
        new_state = torch.empty_like(state)
        starts, ends = cu_seqlens[:-1], cu_seqlens[1:]
        checkpoints = (
            state.new_empty((int(checkpoint_rows.numel()), probe.state_width))
            if checkpoint_rows is not None
            else _no_checkpoints(probe)
        )
        span_fold(
            probe._aggregation,
            probe._span_boundaries,
            probe._columns,
            probe._output_columns,
            intermediates,
            input_ids,
            starts,
            ends,
            fold_lengths,
            state,
            0,
            new_state,
            scores,
            checkpoint_rows=checkpoint_rows,
            checkpoints=checkpoints if checkpoint_rows is not None else None,
        )
        return scores, new_state, checkpoints
    if fold_lengths is None:
        return _fold_rows(probe, intermediates, cu_seqlens, state, checkpoint_rows)

    # a partial fold is a full fold read back at each request's last folded
    # row: the rows past a request's length change nothing before them.
    last_folded = (cu_seqlens[:-1].long() + fold_lengths.long() - 1).clamp(0, tokens - 1)
    requested = 0
    if checkpoint_rows is not None:
        requested = int(checkpoint_rows.numel())
        last_folded = torch.cat((checkpoint_rows, last_folded))
    scores, _, checkpoints = _fold_rows(probe, intermediates, cu_seqlens, state, last_folded)
    new_state = torch.where((fold_lengths > 0).unsqueeze(1), checkpoints[requested:], state)
    return scores, new_state, checkpoints[:requested]


def _fold_set(
    probe_set: ProbeSet,
    intermediates: torch.Tensor,
    input_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state: torch.Tensor,
    checkpoint_rows: torch.Tensor | None,
    fold_lengths: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fold each group on its own columns and lay the results side by side."""
    tokens = int(intermediates.shape[0])
    if tokens == 0:
        scores = intermediates.new_empty((0, probe_set.output_width))
        return scores, state.clone(), _no_checkpoints(probe_set)
    if checkpoint_rows is not None and checkpoint_rows.numel() == 0:
        checkpoint_rows = None
    if len(probe_set._groups) == 1:
        group = probe_set._groups[0]
        if group.cov_batch is not None:
            scores = intermediates.new_empty((tokens, probe_set.output_width))
            new_state = torch.empty_like(state)
            checkpoints = (
                state.new_empty((int(checkpoint_rows.numel()), probe_set.state_width))
                if checkpoint_rows is not None
                else _no_checkpoints(probe_set)
            )
            group.cov_batch.fold(
                intermediates,
                input_ids,
                cu_seqlens[:-1],
                cu_seqlens[1:],
                fold_lengths,
                state,
                0,
                new_state,
                scores,
                checkpoint_rows=checkpoint_rows,
                checkpoints=checkpoints if checkpoint_rows is not None else None,
            )
            return scores, new_state, checkpoints
        # one aggregation: the group's columns are the set's, in order
        return _fold(
            group.probe,
            intermediates,
            input_ids,
            cu_seqlens,
            state,
            checkpoint_rows,
            fold_lengths,
        )
    scores = intermediates.new_empty((tokens, probe_set.output_width))
    new_state = torch.empty_like(state)
    checkpoints = (
        state.new_empty((int(checkpoint_rows.numel()), probe_set.state_width))
        if checkpoint_rows is not None
        else _no_checkpoints(probe_set)
    )
    starts, ends = cu_seqlens[:-1], cu_seqlens[1:]
    ckpt_index = (
        _common._checkpoint_index(checkpoint_rows, starts, ends)
        if checkpoint_rows is not None
        else None
    )
    for group in probe_set._groups:
        if group.cov_batch is not None:
            group.cov_batch.fold(
                intermediates,
                input_ids,
                starts,
                ends,
                fold_lengths,
                state,
                group.state_columns.start,
                new_state,
                scores,
                checkpoint_rows=checkpoint_rows,
                checkpoints=checkpoints if checkpoint_rows is not None else None,
                ckpt_index=ckpt_index,
            )
        else:
            group_scores, group_state, group_checkpoints = _fold(
                group.probe,
                intermediates.index_select(1, group.columns),
                input_ids,
                cu_seqlens,
                state[:, group.state_columns].contiguous(),
                checkpoint_rows,
                fold_lengths,
                ckpt_index=ckpt_index,
            )
            scores.index_copy_(1, group.output_columns, group_scores)
            new_state[:, group.state_columns] = group_state
            if checkpoint_rows is not None:
                checkpoints[:, group.state_columns] = group_checkpoints
    return scores, new_state, checkpoints


def _fold_rows(
    probe: Probe,
    intermediates: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state: torch.Tensor,
    checkpoint_rows: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # T bounds every request's rows, so launch grids depend only on tensor
    # shapes; the kernels skip blocks past each sequence's end.
    max_length = int(intermediates.shape[0])
    sequence, offset = _packing(cu_seqlens, max_length)
    return _meanmax_fold(
        probe, intermediates, cu_seqlens, state, sequence, offset, max_length, checkpoint_rows
    )


# a decode row is one token per request. its fold folds the token into the
# group's state slice in one program per (request, column block).
_DECODE_BLOCK_COLUMNS = 64


def _decode_group(
    probe: Probe,
    columns: torch.Tensor,
    output_columns: torch.Tensor,
    state_offset: int,
    intermediates: torch.Tensor,
    input_ids: torch.Tensor,
    state: torch.Tensor,
    scores: torch.Tensor,
    new_state: torch.Tensor,
) -> None:
    """Fold one token per request for one aggregation, in one launch.

    ``columns`` are the group's columns in ``intermediates``, ``output_columns``
    its columns in ``scores``; its state occupies ``[state_offset, state_offset +
    probe.state_width)`` of each row.
    """
    aggregation = probe._aggregation
    if _pooled(aggregation) is not None:
        # one row per request, through the packed fold
        batch = int(intermediates.shape[0])
        cu_seqlens = torch.arange(batch + 1, device=intermediates.device)
        group_scores, group_state, _ = _fold(
            probe,
            intermediates.index_select(1, columns),
            input_ids,
            cu_seqlens,
            state[:, state_offset : state_offset + probe.state_width].contiguous(),
            None,
            None,
        )
        scores.index_copy_(1, output_columns, group_scores)
        new_state[:, state_offset : state_offset + probe.state_width] = group_state
        return
    span_fold = _span_fold(aggregation)
    if span_fold is not None:
        span_fold(
            aggregation,
            probe._span_boundaries,
            columns,
            output_columns,
            intermediates,
            input_ids,
            None,
            None,
            None,
            state,
            state_offset,
            new_state,
            scores,
        )
        return
    assert isinstance(aggregation, _MeanMax)
    width = int(columns.numel())
    block = min(triton.next_power_of_2(width), _DECODE_BLOCK_COLUMNS)
    grid = (int(intermediates.shape[0]), triton.cdiv(width, block))
    arguments = (
        intermediates,
        columns,
        output_columns,
        state,
        new_state,
        scores,
        intermediates.stride(0),
        scores.stride(0),
        state.stride(0),
        state_offset,
        width,
    )
    _meanmax_decode_kernel[grid](*arguments, W=aggregation.window, BLOCK=block)


def _span_fold(aggregation: object):
    """The fold of a span aggregation; None for a linear one."""
    if isinstance(aggregation, _Covariance):
        return covariance.fold
    return None


def _packing(cu_seqlens: torch.Tensor, tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row's request and offset within it."""
    starts = cu_seqlens[:-1].long()
    lengths = cu_seqlens[1:].long() - starts
    sequence = torch.repeat_interleave(
        torch.arange(lengths.numel(), device=cu_seqlens.device),
        lengths,
        output_size=tokens,
    )
    offset = torch.arange(tokens, device=cu_seqlens.device) - starts[sequence]
    return sequence, offset


def _meanmax_fold(
    probe: Probe,
    intermediates: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state: torch.Tensor,
    sequence: torch.Tensor,
    offset: torch.Tensor,
    max_length: int,
    checkpoint_rows: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    outputs = probe.output_width
    window = probe._aggregation.window
    batch, tokens = int(state.shape[0]), int(intermediates.shape[0])
    device = intermediates.device

    tail_end = outputs * window
    tail = state[:, :tail_end].reshape(batch, outputs, window).contiguous()
    maxima = state[:, tail_end : tail_end + outputs].contiguous()
    lengths = state[:, -1].to(torch.int32)
    # the request's rows continue its carried tail: no row restarts it
    reset_bytes = torch.zeros(tokens, dtype=torch.int8, device=device)

    # per-row trailing mean over min(position + 1, window) tokens.
    means = torch.empty_like(intermediates)
    _rolling_mean_max_incremental_kernel[
        (triton.cdiv(max_length, _MEANMAX_BLOCK_SIZE - window), batch, outputs)
    ](
        intermediates,
        cu_seqlens,
        reset_bytes,
        tail,
        lengths,
        means,
        outputs,
        W=window,
        B=_MEANMAX_BLOCK_SIZE,
        STAGES=window.bit_length() - 1,
        num_warps=1,
    )

    # position in the request, exact below the window (lengths saturate at it).
    position = lengths.long()[sequence] + offset
    complete = (position >= window - 1).unsqueeze(1)

    # the running max covers complete windows only, so it restarts at the
    # request's first.
    running = torch.empty_like(intermediates)
    _, new_maxima = running_max_varlen_incremental(
        means,
        cu_seqlens,
        position == window - 1,
        maxima,
        max_chunk_length=max_length,
        out=running,
        state_out=None,
        block_channels=32,
        block_time=128,
    )
    scores = torch.where(complete, running, means)

    new_tail = torch.empty_like(tail)
    new_lengths = torch.empty_like(lengths)
    _rolling_mean_tail_update_kernel[(batch, outputs)](
        intermediates,
        cu_seqlens,
        reset_bytes,
        tail,
        lengths,
        new_tail,
        new_lengths,
        outputs,
        W=window,
        num_warps=1,
    )
    # a request still shorter than the window has no complete-window max yet.
    new_maxima = torch.where((new_lengths >= window).unsqueeze(1), new_maxima, -float("inf"))
    new_state = torch.cat(
        (
            new_tail.reshape(batch, tail_end),
            new_maxima,
            new_lengths.to(torch.float32).unsqueeze(1),
        ),
        dim=1,
    )
    if checkpoint_rows is None:
        return scores, new_state, _no_checkpoints(probe)

    # rebuild the state after each checkpoint row from the old tail and intermediates.
    # negative entries are skip sentinels; clamp keeps GPU indexing in bounds.
    safe_rows = checkpoint_rows.clamp(min=0)
    checkpoint_sequence = sequence[safe_rows]
    old_length = lengths.long()[checkpoint_sequence]
    end = offset[safe_rows]
    length = torch.clamp(position[safe_rows] + 1, max=window)
    slot = torch.arange(window, device=device)
    relative = (end - length + 1).unsqueeze(1) + slot  # [K, W], chunk offsets
    from_chunk = (relative >= 0).unsqueeze(1)
    # slots past the checkpoint are zeroed below; clamp only keeps them in bounds.
    chunk_index = (
        cu_seqlens[:-1].long()[checkpoint_sequence].unsqueeze(1) + relative.clamp(min=0)
    ).clamp(max=tokens - 1)
    chunk_values = intermediates[chunk_index].transpose(1, 2)  # [K, P, W]
    tail_index = (old_length.unsqueeze(1) + relative).clamp(0, window - 1)
    tail_values = tail[checkpoint_sequence].gather(
        2, tail_index.unsqueeze(1).expand(-1, outputs, -1)
    )
    checkpoint_tail = torch.where(from_chunk, chunk_values, tail_values)
    checkpoint_tail = torch.where((slot < length.unsqueeze(1)).unsqueeze(1), checkpoint_tail, 0.0)
    checkpoint_maxima = torch.where(
        (length >= window).unsqueeze(1), scores[safe_rows], -float("inf")
    )
    checkpoints = torch.cat(
        (
            checkpoint_tail.reshape(-1, tail_end),
            checkpoint_maxima,
            length.to(torch.float32).unsqueeze(1),
        ),
        dim=1,
    )
    return scores, new_state, checkpoints


def _no_checkpoints(probe: Probe | ProbeSet) -> torch.Tensor:
    return torch.empty((0, probe.state_width), dtype=torch.float32, device=probe.device)


def _warmup_row_counts(max_rows: int) -> list[int]:
    """Power-of-two row buckets and Triton's integer specializations (1, %16, other)."""
    counts: set[int] = set()
    bucket = 1
    while bucket <= max_rows:
        counts.update(c for c in (bucket, bucket + 1, bucket + 16) if c <= max_rows)
        bucket *= 2
    return sorted(counts)


def _uses_bucketed_kernels(probe: Probe | ProbeSet) -> bool:
    members = probe.members if isinstance(probe, ProbeSet) else (probe,)
    return any(
        isinstance(m._aggregation, _MeanMax) and m._aggregation.compiled for m in members
    )


def _uses_pooled_kernels(probe: Probe | ProbeSet) -> bool:
    members = probe.members if isinstance(probe, ProbeSet) else (probe,)
    for m in members:
        inner = _pooled(m._aggregation)
        if inner is None:
            continue
        # Fused span mean-max (window <= MAX_SPAN_WINDOW) specializes only on
        # BLOCK (16 / 64), HAS_CHECKPOINTS, and pointer dtypes, like covariance.
        if m._pooled_boundaries is not None and inner.window <= MAX_SPAN_WINDOW:
            continue
        return True
    return False


def warm_up(
    probe: Probe | ProbeSet,
    *,
    max_prefill_tokens: int,
    max_decode_batch: int = 1,
    verify: bool = False,
    checkpoints: bool = True,
    input_id_dtypes: Sequence[torch.dtype] = (torch.int32, torch.int64),
    cu_seqlens_dtypes: Sequence[torch.dtype] = (torch.int32,),
    fold_length_dtypes: Sequence[torch.dtype] = (torch.int64,),
    min_prefill_tokens: int = 32768,
) -> None:
    """Compile every Triton fold specialization this probe needs before serving.

    Folds zero intermediates into fresh states across the prefill, checkpoint,
    speculative-verify (`fold_lengths`), and decode paths so the first live request
    hits no runtime Triton compilation stall.
    """
    dev = probe.device
    width = probe.intermediate_width
    bucketed = _uses_bucketed_kernels(probe)
    if bucketed:
        max_rows = max(1, int(max_prefill_tokens), int(min_prefill_tokens))
        row_counts = _warmup_row_counts(max_rows)
        batches_for = lambda rows: [b for b in (1, 2, 16) if b <= rows]  # noqa: E731
        decode_batches = sorted({1, 2, 16, 17, max(1, int(max_decode_batch))})
    elif _uses_pooled_kernels(probe):
        row_counts = [1, 16, 17, 128, 129]
        batches_for = lambda rows: [b for b in (1, 2) if b <= rows]  # noqa: E731
        decode_batches = sorted({1, 2, 16, max(1, int(max_decode_batch))})
    else:
        # Covariance and fused span mean-max specialize only on BLOCK (16 / 64),
        # HAS_CHECKPOINTS, and pointer dtypes, not on T buckets.
        row_counts = [16, 128]
        batches_for = lambda rows: [2] if rows == 16 else [1]  # noqa: E731
        decode_batches = [1]
    buf_rows = max(row_counts[-1], max(decode_batches))
    scores_buf = torch.zeros((buf_rows, width), dtype=torch.float32, device=dev)
    all_batches = sorted(
        set(decode_batches) | {b for r in row_counts for b in batches_for(r)}
    )
    state_cache = {b: probe.initial_state(b) for b in all_batches}

    for id_idx, id_dtype in enumerate(input_id_dtypes):
        ids_buf = torch.zeros(buf_rows, dtype=id_dtype, device=dev)
        counts_for_dtype = (
            row_counts
            if (id_idx == 0 or not bucketed)
            else [r for r in row_counts if r <= 129] or row_counts[:1]
        )
        for cu_dtype in cu_seqlens_dtypes:
            for rows in counts_for_dtype:
                scores = scores_buf[:rows]
                ids = ids_buf[:rows]
                ckpt = torch.tensor(
                    [0, rows - 1] if rows > 1 else [0], dtype=torch.int64, device=dev
                )
                for batch in batches_for(rows):
                    lengths = [rows // batch] * batch
                    lengths[-1] += rows - sum(lengths)
                    cu = torch.nn.functional.pad(
                        torch.cumsum(
                            torch.tensor(lengths, device=dev, dtype=cu_dtype), 0, dtype=cu_dtype
                        ),
                        (1, 0),
                    )
                    state = state_cache[batch]
                    probe_fold_continual_prefill(probe, scores, ids, cu, state)
                    if checkpoints:
                        probe_fold_continual_prefill(
                            probe, scores, ids, cu, state, checkpoint_rows=ckpt
                        )
                    if verify:
                        for fl_dtype in fold_length_dtypes:
                            fl = torch.tensor(lengths, dtype=fl_dtype, device=dev)
                            probe_fold_continual_prefill(
                                probe, scores, ids, cu, state, fold_lengths=fl
                            )
                            if checkpoints:
                                probe_fold_continual_prefill(
                                    probe,
                                    scores,
                                    ids,
                                    cu,
                                    state,
                                    checkpoint_rows=ckpt,
                                    fold_lengths=fl,
                                )
        for batch in decode_batches:
            probe_fold_decode(probe, scores_buf[:batch], ids_buf[:batch], state_cache[batch])
    if probe.scores_open_spans:
        probe_score_open_spans(probe, state_cache[decode_batches[0]])
    torch.cuda.synchronize(dev)


def _probe_set_widths(checkpoints: Sequence[dict]) -> tuple[int, int]:
    """Compute ``(output_width, state_width)`` of a ``ProbeSet`` on CPU from checkpoints.

    Accepts serving checkpoints or versioned probe-file dicts without touching CUDA,
    matching ``ProbeSet.output_width`` and ``ProbeSet.state_width`` across every
    aggregation family and grouping rule.
    """
    if not checkpoints:
        raise ValueError("_probe_set_widths requires at least one checkpoint")
    output_width = 0
    linear_groups: dict[tuple, int] = {}
    own_state_width = 0
    for raw in checkpoints:
        c = probe_file.serving(raw) if probe_file.is_probe_file(raw) else raw
        agg = c["aggregation"]
        kind = agg["type"]
        raw_rows = int(c["weight"].shape[0])
        if kind == "covariance":
            output_width += 1
            d = int(agg["readout"].shape[2])
            raw_pats = _span_patterns(agg)
            if raw_pats is not None:
                opening, closing = _common._parse_patterns(raw_pats)
                open_len, close_len = len(opening), len(closing)
            else:
                open_len, close_len = 1, 1
            kept_ids = max(open_len, close_len) - 1
            kept_rows = open_len - 1
            own_state_width += d * d + 1 + kept_ids + kept_rows * raw_rows
        elif kind == "meanmax":
            output_width += raw_rows
            win = int(agg["window"])
            raw_pats = _span_patterns(agg)
            parsed = _common._parse_patterns(raw_pats) if raw_pats is not None else None
            key = (win, parsed)
            linear_groups[key] = linear_groups.get(key, 0) + raw_rows
        else:
            raise ValueError(f"Unsupported probe aggregation type {kind!r}")

    state_width = own_state_width
    for (win, parsed), width in linear_groups.items():
        if win in SUPPORTED_MEANMAX_WINDOWS and parsed is None:
            state_width += width * win + width + 1
        else:
            state_width += (win + 1) * width + 1
            if parsed is not None:
                open_len, close_len = len(parsed[0]), len(parsed[1])
                state_width += 1 + (max(open_len, close_len) - 1) + (open_len - 1) * width
    return output_width, state_width


def _check_hidden(probe: Probe | ProbeSet, hidden_states: torch.Tensor) -> None:
    if hidden_states.ndim != 2 or hidden_states.shape[1] != probe.input_width:
        raise ValueError(
            f"hidden_states must be [T, {probe.input_width}], got {tuple(hidden_states.shape)}"
        )
    if not hidden_states.is_floating_point():
        raise TypeError(f"hidden_states must be floating point, got {hidden_states.dtype}")
    if hidden_states.device != probe.device:
        raise ValueError(f"hidden_states is on {hidden_states.device}, probe on {probe.device}")


def _check_input_ids(
    probe: Probe | ProbeSet, input_ids: torch.Tensor, rows_tensor: torch.Tensor
) -> None:
    rows = int(rows_tensor.shape[0])
    if (
        input_ids.ndim != 1
        or input_ids.numel() != rows
        or input_ids.dtype not in (torch.int32, torch.int64)
        or input_ids.device != probe.device
    ):
        raise ValueError(
            f"input_ids must be an int32/int64 [{rows}] vector on {probe.device}, "
            f"got {input_ids.dtype} {tuple(input_ids.shape)} on {input_ids.device}"
        )


def _check_intermediates(probe: Probe | ProbeSet, intermediates: torch.Tensor) -> None:
    if (
        intermediates.ndim != 2
        or intermediates.shape[1] != probe.intermediate_width
        or intermediates.dtype != torch.float32
        or intermediates.device != probe.device
        or not intermediates.is_contiguous()
    ):
        raise ValueError(
            f"intermediates must be contiguous float32 [T, {probe.intermediate_width}] "
            f"on {probe.device}, got {intermediates.dtype} {tuple(intermediates.shape)} "
            f"on {intermediates.device}"
        )


def _check_packed(
    probe: Probe | ProbeSet, intermediates: torch.Tensor, cu_seqlens: torch.Tensor
) -> int:
    """Check packed metadata without reading the boundaries; returns ``B``."""
    _check_intermediates(probe, intermediates)
    if (
        cu_seqlens.ndim != 1
        or cu_seqlens.numel() < 2
        or cu_seqlens.dtype not in (torch.int32, torch.int64)
        or cu_seqlens.device != probe.device
        or not cu_seqlens.is_contiguous()
    ):
        raise ValueError(
            "cu_seqlens must be a contiguous int32/int64 [B + 1] tensor on "
            f"{probe.device}, got {cu_seqlens.dtype} {tuple(cu_seqlens.shape)} "
            f"on {cu_seqlens.device}"
        )
    return cu_seqlens.numel() - 1


def _check_fold_lengths(
    probe: Probe | ProbeSet, fold_lengths: torch.Tensor | None, batch: int
) -> None:
    if fold_lengths is None:
        return
    if (
        tuple(fold_lengths.shape) != (batch,)
        or fold_lengths.dtype not in (torch.int32, torch.int64)
        or fold_lengths.device != probe.device
    ):
        raise ValueError(
            f"fold_lengths must be an int32/int64 [{batch}] vector on {probe.device}, "
            f"got {fold_lengths.dtype} {tuple(fold_lengths.shape)} on "
            f"{fold_lengths.device}"
        )


def _check_state(probe: Probe | ProbeSet, state: torch.Tensor, batch: int) -> None:
    if (
        tuple(state.shape) != (batch, probe.state_width)
        or state.dtype != torch.float32
        or state.device != probe.device
        or not state.is_contiguous()
    ):
        raise ValueError(
            f"state must be contiguous float32 [{batch}, {probe.state_width}] on "
            f"{probe.device}, got {state.dtype} {tuple(state.shape)} on {state.device}"
        )


def _check_checkpoint_rows(checkpoint_rows: torch.Tensor | None, rows_tensor: torch.Tensor) -> None:
    if checkpoint_rows is None:
        return
    if (
        checkpoint_rows.ndim != 1
        or checkpoint_rows.dtype != torch.int64
        or checkpoint_rows.device != rows_tensor.device
    ):
        raise ValueError(
            f"checkpoint_rows must be an int64 vector of packed row indices on {rows_tensor.device}"
        )
