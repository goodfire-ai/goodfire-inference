# Internals

Maintainer and architecture notes. The built wheel ships only
`src/goodfire_inference` (plus `README.md` as metadata and `LICENSE`); `README.md`
documents the public interface, while implementation details of the math, kernels,
and benchmarks live here.

## Development

### Tests

The test suite imports `goodfire_inference` and requires a CUDA GPU, except for
`tests/test_mmp.py` (pure Python, zero `torch`/`triton` imports) and the CPU
metadata tests in `tests/test_manifest.py`.

```sh
uv run pytest
```

To run the pure-Python MMP tests without GPU dependencies:

```sh
pytest tests/test_mmp.py
```

### Benchmarks

`benchmarks/benchmark_probes.py` times the forward and fold paths, eager and on
CUDA-graph replay, at engine shapes (decode steps, speculative verify blocks, and
prefill chunks):

```sh
uv run python benchmarks/benchmark_probes.py --json out.json
```

### Packaging

Build and validate the wheel with:

```sh
uv build --wheel
python3 scripts/check_wheel.py dist/goodfire_inference-*.whl
```

`scripts/check_wheel.py` verifies that the wheel contains only the package modules
and `dist-info` metadata (never `tests/`, `benchmarks/`, `docs/`, or `scripts/`).

## Architecture notes

- **Public surface and lazy imports:** `goodfire_inference.__init__.py` lazily
  imports `.api`, `.manifest`, `.mmp`, and `.probe_file` via `__getattr__`. This
  keeps `goodfire_inference.mmp` importable in pure-Python processes with zero
  `torch` or `triton` imports. The top-level public surface is `Probe`,
  `ProbeSet`, `ProbeIdentity`, `ProbeSiteSpec`, `ProbeManifest`,
  `ProbeManifestMetadata`, `load_probe_manifest`, `probe_manifest_metadata`,
  `probe_{fwd,fold}_{prefill,continual_prefill,decode}`, `score_linear_probe`,
  and `warm_up`.
- **Probe files and reset rules:** Probe file `format_version: 2` carries no
  `"reset"` key: without `span_patterns` a probe folds the whole request, and
  with `span_patterns` it restarts at each span. Bare checkpoints and
  `format_version: 1` files must explicitly set `"reset": "never"` on
  whole-request mean-max aggregations (without `span_patterns`) so old per-turn
  files fail loudly instead of silently changing meaning.
- **Triton compilation:** Compiling the aggregation kernels takes several seconds
  on an empty Triton cache and under 1 s with a reused cache, which is why the
  README recommends a `warm_up` call before CUDA graph capture and a persisted
  `TRITON_CACHE_DIR`.

## Kernels by path

| Family | Prefill & continual prefill | Decode |
|---|---|---|
| Mean-max, compiled windows `1..64` powers of two (`rolling_mean.py`) | Incremental window means, running max, tail update (`_rolling_mean_max_incremental_kernel`, `_running_max_varlen_kernel`, `_rolling_mean_tail_update_kernel`) | `_meanmax_decode_kernel`, one program per `(request, column block)` |
| Any-window mean-max (`meanmax_window.py`) | Whole-request (or spans with `window > 128`): 3-launch `_pack_kernel` / `_window_kernel` / `_max_kernel` with inline checkpoints. Spans with `window <= 128`: fused single-kernel `fold_spans` (`_span_fold_kernel`) | Same kernel with one row per request |
| Covariance span (`covariance.py`) | One kernel (`_fold_kernel`), one program per `(request, probe)` walking rows in blocks of 64 (16 for short calls): TF32x3 outer-product updates, opener restarts, closer readouts, and inline checkpoints in one pass | Same kernel with one row per request |

Launch grids are sized from `T`, not the longest sequence, so prefill depends
only on tensor shapes.

`probe_score_open_spans` reads the open span out of the state: one Triton launch
per covariance group (`covariance._open_span_kernel`, the closing readout on the
state's sums and count) and a few torch ops per span mean-max group (the closing
row's mean-max over the ring, gated by the segment's open flag).

## Pooled folds

`pooled.py` dispatches mean-max outside the compiled whole-request windows
(`meanmax_window.py`), either over whole requests or over spans:

- **Fused span path (`meanmax_window.fold_spans`):** For span mean-max with
  `window <= MAX_SPAN_WINDOW` (128), `pooled.fold` calls a single fused Triton
  kernel (`_span_fold_kernel`) that matches boundaries, tracks kept opener
  ids/rows, handles `fold_lengths`, and writes inline checkpoints (including
  `-1` skip sentinels) with no host sync and no extended-packing torch overhead.
- **Flagged fallback (`pooled._fold_spans`):** Used for span mean-max with
  `window > 128`. Each request's last `max(L_o, L_c) - 1` input ids and last
  `L_o - 1` intermediate rows prepend the call's rows in an extended packing so
  straddling openers fold from their first row. Checkpoints fold through
  `row - (L_o - 1)` inline and finish the trailing `L_o - 1` rows in a second
  small launch with only openers completed by the checkpoint row.
- **Whole-request path (`pooled._fold_request`):** Any-window mean-max
  (`meanmax_window.py`) packs included rows, sums each row's window, and takes a
  running max.

## Probe file

`probe_file.py` reads the unified probe checkpoint schema:
`{"format_version": 2, "serving": <checkpoint or None>, "core": {...}}`.
Version 2 dropped `"reset"` from the aggregation; version 1 reads with the bare
checkpoint's reset rule.

- `serving` is the checkpoint dict validated by `Probe.from_checkpoint`, and a
  bare serving dict still loads for backwards compatibility.
- `core` holds optional training/audit metadata that the serving loader ignores,
  so its fields can evolve independently without bumping `format_version`.
- `serving` may be `None` for probe families without a serving representation,
  in which case `Probe.load` raises `ValueError`.

## Covariance span probes

### Math

`weight` projects each token's activation to `[l | r]`, two `d`-wide halves
(`weight [2d, H]`), or to one projection used as both halves, `r = l`
(`weight [d, H]`). For a span of `n` tokens:

```
C       = mean over the span of l r^T                   # d x d
F_ij    = C_ij / ((a_i + eps) (b_j + eps))^p            # a_i = sum_j C_ij^2, b_j = sum_i C_ij^2
logit_k = <readout_k, F> + bias_k                       # k = 1..K
score   = logsumexp(logit[positive]) - logsumexp(logit[rest])
```

with `eps = 1e-4` and `p = 3/16`. `F` is `C` with its rows and columns scaled
by their energies, the diagonal form of the singular power
`(C C^T)^-p C (C^T C)^-p` that needs no decomposition at serving time. With
`p = 3/16`, `F(kC) = k^(1/4) F(C)`, the quarter power. The kernel computes
`x^(-3/16)` directly with `fast_powf`.

### Checkpoint

```python
{
    "weight": weight,  # [2d, H], or [d, H] for one shared projection
    "bias": bias,      # [2d] or [d]
    "aggregation": {
        "type": "covariance",
        "readout": readout,   # [K, d, d]
        "bias": readout_bias, # [K]
        "positive": [k, ...], # some but not all of the K classes
    },
}
```

`d` and `K` are powers of two. Training normalization is folded into `weight`,
so callers pass raw activations.

### Streaming

A span opens at an input token in the open set and closes at one in the close
set; both fold into the span, and an open inside a span starts a new one. The
state per request is `d*d + 1` FP32 values: the running sum of `l r^T` over the
open span and its token count, 0 when no span is open. Outside a span the sums
are neither read nor written, and the state leaves them unspecified. The fold's
scores are the span's score on its close token and NaN on every other row.

Boundaries of several tokens (a checkpoint's `span_patterns`) generalize this:
a row opens a span when the `L_o` tokens ending at it match the opener, and
closes one when the `L_c` tokens ending at it match the closer. Each position
is a table of tokens, so `span_token_ids` are patterns of length one. The
opener's earlier `L_o - 1` rows fold into the span with the row that completes
it. The state appends the last `max(L_o, L_c) - 1` input ids (FP32, -1 for
none) and the last `L_o - 1` intermediate rows, `S` values each, so a boundary
that straddles a call matches and the opener's rows before the call are still
there. The kernel matches a block's rows at once, a comparison of shifted ids,
and adds the opener's earlier rows, in the call or kept, on the row completing
it. That is exact only when occurrences of the patterns cannot overlap, which
`Probe` checks: no pattern's tokens from some position on may match the start
of itself or the other.

Running the entire span fold in a single CUDA-graph-capturable Triton kernel
avoids host synchronization and multi-kernel launch overhead during serving.
