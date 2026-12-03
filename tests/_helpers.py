# SPDX-License-Identifier: Apache-2.0
"""Shared builders, references, and CUDA test helpers for ``goodfire_inference`` tests."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

DEVICE = torch.device("cuda")


def pack_sequences(
    xs: list[torch.Tensor],
    ids: list[torch.Tensor],
    device: torch.device = DEVICE,
    *,
    empty_width: int | None = None,
    cu_dtype: torch.dtype = torch.int32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bounds = [0]
    for x in xs:
        bounds.append(bounds[-1] + int(x.shape[0]))
    if xs:
        packed_x = torch.cat(xs, 0)
        packed_ids = torch.cat(ids, 0)
    else:
        assert empty_width is not None
        packed_x = torch.empty(0, empty_width)
        packed_ids = torch.empty(0, dtype=torch.int64)
    return (
        packed_x.to(device).contiguous(),
        packed_ids.to(device),
        torch.tensor(bounds, dtype=cu_dtype, device=device),
    )


def sequence_rows(rows: torch.Tensor, cu: torch.Tensor) -> list[torch.Tensor]:
    bounds = cu.tolist()
    return [rows[bounds[i] : bounds[i + 1]] for i in range(len(bounds) - 1)]


def pattern_ids(
    length: int,
    generator: torch.Generator,
    pieces: Sequence[Sequence[int]],
    vocab: int,
    *,
    splice_prob: float = 0.25,
) -> torch.Tensor:
    """Random token ids with whole and partial boundaries spliced in."""
    ids: list[int] = []
    while len(ids) < length:
        if float(torch.rand((), generator=generator)) < splice_prob:
            ids.extend(pieces[int(torch.randint(len(pieces), (), generator=generator))])
        else:
            ids.append(int(torch.randint(vocab, (), generator=generator)))
    return torch.tensor(ids[:length], dtype=torch.int64)


def matches_pattern(pattern: Sequence[int | Sequence[int]], ids: list[int], t: int) -> bool:
    if t + 1 < len(pattern):
        return False
    tokens = ids[t + 1 - len(pattern) : t + 1]
    return all(
        token in ((p,) if isinstance(p, int) else p)
        for token, p in zip(tokens, pattern, strict=True)
    )


def iter_spans(
    ids: list[int],
    opening: Sequence[int | Sequence[int]],
    closing: Sequence[int | Sequence[int]],
):
    """Yield ``(close_index, span_indices)`` for each closed span in ``ids``."""
    span: list[int] | None = None
    for t in range(len(ids)):
        if matches_pattern(opening, ids, t):
            span = list(range(t + 1 - len(opening), t + 1))
        elif span is not None:
            span.append(t)
        if span is not None and matches_pattern(closing, ids, t):
            yield t, span
            span = None


def wrap_probe_file(
    serving: dict | None,
    version: int = 2,
    core: dict | None = None,
) -> dict:
    out: dict = {"format_version": version, "serving": serving}
    if core is not None:
        out["core"] = core
    return out


def meanmax_checkpoint(
    outputs: int = 1,
    *,
    hidden: int = 16,
    window: int = 4,
    opening: Sequence[int | Sequence[int]] | None = None,
    closing: Sequence[int | Sequence[int]] | None = None,
    seed: int = 0,
    bare: bool = False,
    scale: float = 0.2,
) -> dict:
    g = torch.Generator().manual_seed(seed)
    agg: dict = {"type": "meanmax", "window": window}
    if opening is not None and closing is not None:
        agg["span_patterns"] = {"opening": list(opening), "closing": list(closing)}
    elif bare:
        agg["reset"] = "never"
    return {
        "weight": torch.randn(outputs, hidden, generator=g) * scale,
        "bias": torch.randn(outputs, generator=g) * (scale * 0.5),
        "aggregation": agg,
    }


def cov_checkpoint(
    *,
    d: int = 16,
    hidden: int = 16,
    readouts: int = 2,
    positive: Sequence[int] = (1,),
    shared: bool = False,
    opening: Sequence[int | Sequence[int]] | None = None,
    closing: Sequence[int | Sequence[int]] | None = None,
    seed: int = 10,
    scale: float = 0.2,
) -> dict:
    g = torch.Generator().manual_seed(seed)
    s = d if shared else 2 * d
    agg: dict = {
        "type": "covariance",
        "readout": torch.randn(readouts, d, d, generator=g) * scale,
        "bias": torch.randn(readouts, generator=g) * (scale * 0.5),
        "positive": list(positive),
    }
    if opening is not None and closing is not None:
        agg["span_patterns"] = {"opening": list(opening), "closing": list(closing)}
    return {
        "weight": torch.randn(s, hidden, generator=g) * scale,
        "bias": torch.randn(s, generator=g) * (scale * 0.5),
        "aggregation": agg,
    }


def covariance_reference(
    intermediates: torch.Tensor,
    token_ids: torch.Tensor,
    aggregation,
    opening: Sequence[int | Sequence[int]],
    closing: Sequence[int | Sequence[int]],
) -> torch.Tensor:
    """FP64 reference ``[T, 1]`` for covariance span probes (1-token or multi-token)."""
    from goodfire_inference import covariance

    x = intermediates.double().cpu()
    half = aggregation.width
    if x.shape[1] == half:
        x = torch.cat((x, x), 1)
    readout = aggregation.readout.double().cpu()
    bias = aggregation.bias.double().cpu()
    positive = aggregation._mask.bool().cpu()
    eps = covariance.EPSILON
    exponent = covariance.EXPONENT
    ids = token_ids.tolist()
    rows = torch.full((len(ids), 1), float("nan"), dtype=torch.float64)
    for t, span in iter_spans(ids, opening, closing):
        part = x[span]
        mean = (part[:, :half].T @ part[:, half:]) / len(part)
        energies = torch.outer((mean * mean).sum(1) + eps, (mean * mean).sum(0) + eps)
        logits = (readout * mean / energies**exponent).sum((1, 2)) + bias
        rows[t, 0] = float(
            torch.logsumexp(logits[positive], 0) - torch.logsumexp(logits[~positive], 0)
        )
    return rows


def assert_same_continuation(
    probe,
    state: torch.Tensor,
    want_state: torch.Tensor,
    make_requests: Callable[[Sequence[int], int], tuple[list[torch.Tensor], list[torch.Tensor]]],
    tol: dict,
    *,
    seed: int,
    device: torch.device = DEVICE,
) -> None:
    from goodfire_inference import probe_fold_continual_prefill

    batch = int(state.shape[0])
    xs, ids = make_requests([40] * batch, seed + 100)
    x, i, cu = pack_sequences(xs, ids, device)
    got, _, _ = probe_fold_continual_prefill(probe, x, i, cu, state)
    want, _, _ = probe_fold_continual_prefill(probe, x, i, cu, want_state)
    torch.testing.assert_close(got, want, **tol)


def assert_split_calls_match_reference(
    probe,
    make_ids: Callable[[int, torch.Generator], torch.Tensor],
    make_requests: Callable[[Sequence[int], int], tuple[list[torch.Tensor], list[torch.Tensor]]],
    ref_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    tol: dict,
    *,
    seed: int = 1,
    batch: int = 5,
    calls: int = 40,
    device: torch.device = DEVICE,
) -> None:
    """Fold random short chunks (some empty, some partial) and check scores + final state."""
    from goodfire_inference import probe_fold_continual_prefill, probe_fold_prefill

    width = probe.intermediate_width
    g = torch.Generator().manual_seed(seed)
    state = probe.initial_state(batch)
    pieces: list[list[tuple[torch.Tensor, ...]]] = [[] for _ in range(batch)]
    for call in range(calls):
        lengths = torch.randint(0, 9, (batch,), generator=g)
        ids = torch.cat([make_ids(int(n), g) for n in lengths]).to(device)
        x = torch.randn(len(ids), width, generator=g).to(device)
        cu = torch.cat((torch.zeros(1, dtype=torch.int64), lengths.cumsum(0))).to(device)
        folded = None
        if call % 2:
            folded = (torch.rand(batch, generator=g) * (lengths + 1)).long()
        scores, state, _ = probe_fold_continual_prefill(
            probe, x, ids, cu, state, fold_lengths=None if folded is None else folded.to(device)
        )
        kept = lengths if folded is None else folded
        for b, (start, n) in enumerate(zip(cu[:-1].tolist(), kept.tolist(), strict=True)):
            rows = slice(start, start + n)
            pieces[b].append((x[rows], ids[rows], scores[rows]))
    whole = [[torch.cat([p[k] for p in piece]) for k in range(3)] for piece in pieces]
    for x, ids, scores in whole:
        want = ref_fn(x.double().cpu(), ids)
        torch.testing.assert_close(scores.double().cpu(), want, **tol)
    xs, ids = [w[0] for w in whole], [w[1] for w in whole]
    _, one_shot, _ = probe_fold_prefill(probe, *pack_sequences(xs, ids, device))
    assert_same_continuation(probe, state, one_shot, make_requests, tol, seed=seed, device=device)


def assert_decode_and_checkpoints_resume(
    probe,
    xs: list[torch.Tensor],
    ids: list[torch.Tensor],
    make_requests: Callable[[Sequence[int], int], tuple[list[torch.Tensor], list[torch.Tensor]]],
    ref_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    tol: dict,
    *,
    seed: int = 2,
    device: torch.device = DEVICE,
) -> None:
    """Check one-shot prefill vs reference, token-by-token decode, and every checkpoint resume."""
    from goodfire_inference import (
        probe_fold_continual_prefill,
        probe_fold_decode,
        probe_fold_prefill,
    )

    x, i, cu = pack_sequences(xs, ids, device)
    bounds = cu.tolist()
    lengths = [len(seq) for seq in ids]
    want, want_state, checkpoints = probe_fold_prefill(
        probe, x, i, cu, checkpoint_rows=torch.arange(bounds[-1], device=device)
    )
    for b, (seq_x, seq_i) in enumerate(zip(xs, ids, strict=True)):
        got = want[bounds[b] : bounds[b + 1]].double().cpu()
        torch.testing.assert_close(got, ref_fn(seq_x.double(), seq_i), **tol)
    state = probe.initial_state(len(lengths))
    for t in range(max(lengths)):
        alive = [b for b, n in enumerate(lengths) if t < n]
        at = torch.tensor([bounds[b] + t for b in alive], device=device)
        rows, new_state = probe_fold_decode(probe, x[at], i[at], state[alive])
        torch.testing.assert_close(rows, want[at], **tol)
        state = state.clone()
        state[alive] = new_state
    assert_same_continuation(probe, state, want_state, make_requests, tol, seed=seed, device=device)
    for b, n in enumerate(lengths):
        rest = pack_sequences(
            [xs[b][r + 1 :] for r in range(n - 1)],
            [ids[b][r + 1 :] for r in range(n - 1)],
            device,
        )
        resumed = checkpoints[bounds[b] : bounds[b + 1] - 1].contiguous()
        rows, _, _ = probe_fold_continual_prefill(probe, *rest, resumed)
        rest_bounds = rest[2].tolist()
        for r in range(n - 1):
            got = rows[rest_bounds[r] : rest_bounds[r + 1]]
            torch.testing.assert_close(got, want[bounds[b] + r + 1 : bounds[b + 1]], **tol)


def assert_checkpoint_inside_opener_resumes(
    probe,
    ids: torch.Tensor,
    x: torch.Tensor,
    opener_ckpts: Sequence[int],
    tol: dict,
    *,
    ref_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    device: torch.device = DEVICE,
) -> None:
    """Checkpoints inside an opener resume both when completed and when abandoned."""
    from goodfire_inference import probe_fold_continual_prefill, probe_fold_prefill

    packed = pack_sequences([x], [ids], device)
    want, _, checkpoints = probe_fold_prefill(
        probe, *packed, checkpoint_rows=torch.tensor(list(opener_ckpts), device=device)
    )
    assert int(want.isfinite().all(1).sum()) == 1
    if ref_fn is not None:
        torch.testing.assert_close(want.double().cpu(), ref_fn(x.double(), ids), **tol)
    for row, state in zip(opener_ckpts, checkpoints, strict=True):
        rest = pack_sequences([x[row + 1 :]], [ids[row + 1 :]], device)
        rows, _, _ = probe_fold_continual_prefill(probe, *rest, state[None].contiguous())
        torch.testing.assert_close(rows, want[row + 1 :], **tol)
    tail_start = opener_ckpts[-1] + 1
    other = pack_sequences([x[tail_start:]], [torch.full((len(ids) - tail_start,), 9)], device)
    rows, _, _ = probe_fold_continual_prefill(probe, *other, checkpoints[:1].contiguous())
    assert bool(rows.isnan().all())


def assert_folds_do_not_synchronize(
    probe,
    x: torch.Tensor,
    ids: torch.Tensor,
    cu: torch.Tensor,
    ckpt_rows: torch.Tensor,
    fold_lengths: torch.Tensor,
) -> None:
    from goodfire_inference import (
        probe_fold_continual_prefill,
        probe_fold_decode,
        probe_fold_prefill,
    )

    batch = int(cu.numel()) - 1

    def run():
        _, state, _ = probe_fold_prefill(probe, x, ids, cu, checkpoint_rows=ckpt_rows)
        probe_fold_continual_prefill(
            probe, x, ids, cu, state, checkpoint_rows=ckpt_rows, fold_lengths=fold_lengths
        )
        probe_fold_decode(probe, x[:batch], ids[:batch], state)

    run()  # compile outside the check
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        run()
    finally:
        torch.cuda.set_sync_debug_mode("default")


def assert_decode_cuda_graph(
    probe,
    xs: list[torch.Tensor],
    ids: list[torch.Tensor],
    step_ids: Sequence[int],
    device: torch.device = DEVICE,
) -> None:
    from goodfire_inference import probe_fold_decode, probe_fold_prefill

    _, state, _ = probe_fold_prefill(probe, *pack_sequences(xs, ids, device))
    step = torch.randn(len(step_ids), probe.intermediate_width, device=device)
    s_ids = torch.tensor(list(step_ids), device=device)
    want_rows, want_state = probe_fold_decode(probe, step, s_ids, state)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        rows, new_state = probe_fold_decode(probe, step, s_ids, state)
    graph.replay()
    torch.testing.assert_close(rows, want_rows, atol=0, rtol=0, equal_nan=True)
    torch.testing.assert_close(new_state, want_state, atol=0, rtol=0, equal_nan=True)
