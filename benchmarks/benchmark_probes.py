#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Eager and CUDA-graph timings of the forward and fold paths at hidden size H = 7168.

Each path runs back to back, so a timing is the per-call cost an engine pays: launch
overhead and host syncs in eager mode, GPU time alone on graph replay. The shapes are
an engine's: decode steps, speculative verify blocks (``continual_prefill`` with
``fold_lengths``) and prefill chunks. Hidden rows are BF16, as a model emits them.

    uv run python benchmarks/benchmark_probes.py [--checkpoint covariance_probe.pt] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable

import torch

import goodfire_inference
from goodfire_inference import Probe
from goodfire_inference.covariance import _Covariance

HIDDEN = 7168
# token ids of the synthetic probe's span boundaries: an opener and a closer that share
# their middle token, like tag-shaped delimiters.
OPENING, CLOSING = (100, 101, 102), (103, 101, 104)
VOCAB = (1000, 50000)
SPAN_LENGTH, SPAN_GAP = 200, 300
CONTEXT = 512  # tokens each request has seen before the timed call
VERIFY_STRIDE = 8
DECODE_BATCHES = (1, 8, 28, 64)
VERIFY_BATCHES = (1, 8, 28)
PREFILL_TOKENS = (1024, 4096, 16384)


def covariance_probe(device: torch.device, checkpoint: str | None) -> Probe:
    """The checkpoint, or a synthetic one of the same shapes: weight [2d, H], 4 classes."""
    if checkpoint is not None:
        return Probe.load(checkpoint, device)
    generator = torch.Generator().manual_seed(0)
    d, classes = 64, 4
    return Probe.from_checkpoint(
        {
            "weight": torch.randn(2 * d, HIDDEN, generator=generator) / HIDDEN**0.5,
            "bias": torch.randn(2 * d, generator=generator),
            "aggregation": {
                "type": "covariance",
                "readout": torch.randn(classes, d, d, generator=generator),
                "bias": torch.randn(classes, generator=generator),
                "positive": [1, 3],
                "span_patterns": {"opening": list(OPENING), "closing": list(CLOSING)},
            },
        },
        device,
    )


def linear_probe(device: torch.device, aggregation: dict, outputs: int) -> Probe:
    generator = torch.Generator().manual_seed(1)
    return Probe.from_checkpoint(
        {
            "weight": torch.randn(outputs, HIDDEN, generator=generator) / HIDDEN**0.5,
            "bias": torch.randn(outputs, generator=generator),
            "aggregation": aggregation,
        },
        device,
    )


def boundaries(probe: Probe) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The input ids that open and close the probe's spans: a checkpoint's patterns, or
    one token of each of its ``span_token_ids``. Other probes get the synthetic ones."""
    if not isinstance(probe._aggregation, _Covariance):
        return OPENING, CLOSING
    if probe._aggregation.span_patterns is not None:
        return probe._aggregation.span_patterns
    span_open, span_close = probe.span_token_ids
    return (min(span_open),), (min(span_close),)


def token_ids(probe: Probe, length: int, start: int, generator: torch.Generator) -> torch.Tensor:
    """Random tokens with a span of SPAN_LENGTH tokens, delimited by the probe's
    boundaries, every SPAN_LENGTH + SPAN_GAP, from absolute position ``start``."""
    opening, closing = boundaries(probe)
    ids = torch.randint(*VOCAB, (length,), generator=generator)
    for offset in range(length):
        position = start + offset
        in_cycle = position % (SPAN_LENGTH + SPAN_GAP)
        if in_cycle < len(opening):
            ids[offset] = opening[in_cycle]
        elif SPAN_LENGTH - len(closing) <= in_cycle < SPAN_LENGTH:
            ids[offset] = closing[in_cycle - SPAN_LENGTH + len(closing)]
    return ids


def context_state(probe: Probe, batch: int, generator: torch.Generator) -> torch.Tensor:
    """Each request's state after CONTEXT tokens, staggered so some end inside a span."""
    device = probe.device
    starts = [request * 97 for request in range(batch)]
    ids = torch.cat([token_ids(probe, CONTEXT, start, generator) for start in starts]).to(device)
    hidden = torch.randn(batch * CONTEXT, HIDDEN, generator=generator).to(device, torch.bfloat16)
    cu = torch.arange(0, batch * CONTEXT + 1, CONTEXT, dtype=torch.int32, device=device)
    return goodfire_inference.probe_fwd_prefill(probe, hidden, ids, cu)[1]


def cases(probe: Probe, generator: torch.Generator):
    """(path, shape, fn) for every timed call; fn takes no arguments and keeps its inputs."""
    device = probe.device
    project = lambda hidden: goodfire_inference.score_linear_probe(hidden, probe.weight, probe.bias)  # noqa: E731

    for batch in DECODE_BATCHES:
        state = context_state(probe, batch, generator)
        hidden = torch.randn(batch, HIDDEN, generator=generator).to(device, torch.bfloat16)
        ids = torch.cat(
            [token_ids(probe, 1, CONTEXT + r * 97, generator) for r in range(batch)]
        ).to(device)
        intermediates = project(hidden)
        shape = f"B={batch}"
        yield (
            "fwd_decode",
            shape,
            lambda h=hidden, i=ids, s=state: goodfire_inference.probe_fwd_decode(probe, h, i, s),
        )
        yield (
            "fold_decode",
            shape,
            lambda x=intermediates, i=ids, s=state: goodfire_inference.probe_fold_decode(
                probe, x, i, s
            ),
        )

    for batch in VERIFY_BATCHES:
        rows = batch * VERIFY_STRIDE
        state = context_state(probe, batch, generator)
        hidden = torch.randn(rows, HIDDEN, generator=generator).to(device, torch.bfloat16)
        ids = torch.cat(
            [token_ids(probe, VERIFY_STRIDE, CONTEXT + r * 97, generator) for r in range(batch)]
        ).to(device)
        cu = torch.arange(0, rows + 1, VERIFY_STRIDE, dtype=torch.int32, device=device)
        accepted = torch.randint(1, VERIFY_STRIDE + 1, (batch,), generator=generator).to(device)
        intermediates = project(hidden)
        shape = f"B={batch} T={rows}"
        yield (
            "fwd_verify",
            shape,
            lambda h=hidden, i=ids, c=cu, s=state, a=accepted: (
                goodfire_inference.probe_fwd_continual_prefill(probe, h, i, c, s, fold_lengths=a)
            ),
        )
        yield (
            "fold_verify",
            shape,
            lambda x=intermediates, i=ids, c=cu, s=state, a=accepted: (
                goodfire_inference.probe_fold_continual_prefill(probe, x, i, c, s, fold_lengths=a)
            ),
        )

    for rows in PREFILL_TOKENS:
        state = context_state(probe, 1, generator)
        hidden = torch.randn(rows, HIDDEN, generator=generator).to(device, torch.bfloat16)
        ids = token_ids(probe, rows, CONTEXT, generator).to(device)
        cu = torch.tensor([0, rows], dtype=torch.int32, device=device)
        intermediates = project(hidden)
        shape = f"T={rows}"
        yield "project", shape, lambda h=hidden: project(h)
        yield (
            "fwd_prefill_chunk",
            shape,
            lambda h=hidden, i=ids, c=cu, s=state: (
                goodfire_inference.probe_fwd_continual_prefill(probe, h, i, c, s)
            ),
        )
        yield (
            "fold_prefill_chunk",
            shape,
            lambda x=intermediates, i=ids, c=cu, s=state: (
                goodfire_inference.probe_fold_continual_prefill(probe, x, i, c, s)
            ),
        )


def per_call_ms(fn: Callable[[], object], iterations: int) -> float:
    fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iterations):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1e3 / iterations


def graph_ms(fn: Callable[[], object], iterations: int) -> float | None:
    """Replay time, or None when the call cannot be captured."""
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            fn()
    except RuntimeError:
        torch.cuda.synchronize()
        return None
    return per_call_ms(graph.replay, iterations)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", help="a covariance probe checkpoint; synthetic by default")
    parser.add_argument("--json", help="write the rows here as JSON")
    args = parser.parse_args()

    device = torch.device("cuda")
    probes = {
        "covariance": covariance_probe(device, args.checkpoint),
        "meanmax16 x8": linear_probe(
            device, {"type": "meanmax", "window": 16, "reset": "never"}, 8
        ),
        "meanmax16 span x8": linear_probe(
            device,
            {
                "type": "meanmax",
                "window": 16,
                "span_patterns": {"opening": list(OPENING), "closing": list(CLOSING)},
            },
            8,
        ),
    }
    results = []
    print(f"goodfire_inference from {goodfire_inference.__file__}, {torch.cuda.get_device_name()}")
    print("| probe | path | shape | eager ms | graph ms | eager / graph |")
    print("|---|---|---|---:|---:|---:|")
    for name, probe in probes.items():
        generator = torch.Generator().manual_seed(2)
        for path, shape, fn in cases(probe, generator):
            iterations = 20 if "prefill" in path or path == "project" else 200
            eager = per_call_ms(fn, iterations)
            graph = graph_ms(fn, iterations)
            ratio = f"{eager / graph:.1f}" if graph else "-"
            graph_text = f"{graph:.3f}" if graph else "capture fails"
            print(
                f"| {name} | {path} | {shape} | {eager:.3f} | {graph_text} | {ratio} |", flush=True
            )
            results.append(dict(probe=name, path=path, shape=shape, eager_ms=eager, graph_ms=graph))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(dict(module=goodfire_inference.__file__, rows=results), f, indent=1)


if __name__ == "__main__":
    main()
