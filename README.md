# goodfire-inference

`goodfire-inference` runs linear mean-max, covariance span, and monitoring
probes over packed token sequences. Inference engines own each request's probe
state. You provide probe checkpoints containing trained weights and aggregation
settings. This package ships no weights.

## Install

Install from GitHub with `pip`:

```bash
pip install "goodfire-inference @ git+https://github.com/goodfire-ai/goodfire-inference.git"
# Include huggingface-hub to load probe packs directly from Hugging Face:
pip install "goodfire-inference[hf] @ git+https://github.com/goodfire-ai/goodfire-inference.git"
```

## Requirements

Probe scoring and folding require a CUDA GPU, PyTorch, and Triton. Triton
compiles kernels on first use, which requires a C compiler and Python headers at
runtime. Call `warm_up` at startup before CUDA graph capture, and keep
`TRITON_CACHE_DIR` in your container image to reuse compiled kernels across
restarts.

The `goodfire_inference.mmp` submodule is pure Python. It has no GPU, PyTorch,
or Triton dependency.

## Quickstart

```python
import goodfire_inference

# Load weights and aggregation from a probe file
probe = goodfire_inference.Probe.load("harm.safetensors", device="cuda")

# Prefill new requests: hidden [T, H], input_ids [T], cu_seqlens [B + 1]
scores, state, _ = goodfire_inference.probe_fwd_prefill(
    probe, hidden, input_ids, cu_seqlens
)

# Continue existing requests (next prefill chunk or prefix-cache hit)
scores, state, _ = goodfire_inference.probe_fwd_continual_prefill(
    probe, hidden, input_ids, cu_seqlens, state
)

# Decode one token per request
scores, state = goodfire_inference.probe_fwd_decode(probe, hidden, input_ids, state)
```

`scores[t]` is the aggregate score after token `t`, as FP32 `[T, P]` in the
probe's logit units. It is the score the sequence gets if it ends at token `t`,
and it depends only on the tokens up to `t`, not on how calls split them.

Each probe projects activations to intermediates (`hidden @ weight.T + bias`) and
folds those intermediates into state and scores. The probe file alone determines
which tokens fold:

- Without `span_patterns`, the aggregation folds every token from the start of
  the request and never restarts.
- With `span_patterns`, the aggregation restarts at each span opener and folds
  only tokens inside spans.

All functions are stateless. They retain nothing between calls and never mutate
their inputs. Each `Probe` holds one immutable `weight`, `bias`, and private
aggregation. A probe that reads two activation sites is two `Probe` objects.

## Probe files and aggregations

`Probe.load` and `probe_file.load_probe_file` read both single-file
`.safetensors` probe checkpoints (recommended) and legacy `torch.save` (`.pt`)
dictionaries (`weights_only=True`). The aggregation stays private to the loaded
`Probe`; there is no public aggregation class or attribute.

In `.safetensors` probe files, tensors are stored flat by dot-path (`weight`,
`bias`, and any nested tensors under `aggregation.<...>`), while `__metadata__`
holds stringified `format_version`, JSON-encoded non-tensor `aggregation`
fields, optional `threshold`, and optional informational keys such as
`base_model`. Save any serving checkpoint or probe-file dict with
`goodfire_inference.probe_file.save_safetensors(checkpoint, "harm.safetensors")`:

```python
from goodfire_inference import probe_file

probe_file.save_safetensors(
    {
        "format_version": 2,
        "serving": {
            "weight": weight,  # FP32 [P, H]
            "bias": bias,      # FP32 [P]
            "aggregation": {
                "type": "meanmax",
                "window": 16,
                "span_patterns": {"opening": opening_ids, "closing": closing_ids},
            },
            "threshold": -5.4,  # optional finite float; fire above threshold
        },
    },
    "harm.safetensors",
)
```

- `serving` may be `None` when a probe has no serving form; loading such a file
  raises `ValueError`.
- `threshold` is optional and must be a finite number. `probe.threshold` holds
  it as a float, or `None` when absent.
- `core` is optional and ignored.
- Files with an unsupported `format_version` raise `ValueError`.
- In `format_version: 2`, aggregations do not accept a `"reset"` key.
  `span_patterns` alone control where state restarts.
- `Probe.load(path, device)` and `Probe.from_checkpoint(checkpoint, device)`
  apply the same validation and reject bare `{"weight", "bias"}` dicts.

**Legacy checkpoints:** `Probe.load` also reads bare serving dicts and
`format_version: 1` files. In those older formats, whole-request mean-max
aggregations (without `span_patterns`) must set `"reset": "never"`. Missing
`"reset"` or `"reset": "turn"` raises `ValueError`.

### Mean-max probes

- **Whole-request mean-max:** `{"type": "meanmax", "window": 16}` with integer
  `window` in `[1, 1024]`. Returns the plain mean while fewer than `window`
  tokens have folded, then the maximum over complete-window means.
- **Span mean-max:** add `"span_patterns": {"opening": [...], "closing": [...]}`.
  Each span pools alone from its opener's first token through the token that
  completes its closer. An opener completed inside an open span starts a new
  span. Scores have one column per intermediate column: the span's score on the
  closing row and `NaN` on every other row. Tokens outside spans do not fold.
  State retains trailing input ids and opener rows so a boundary can straddle
  any two calls or a checkpoint.

### Covariance span probes

A covariance span probe outputs one FP32 score column per complete span, such as
a tool call:

```python
"aggregation": {
    "type": "covariance",
    "readout": readout,  # [K, d, d]
    "bias": bias,        # [K]
    "positive": [1, 3],
    "span_patterns": {"opening": [...], "closing": [...]},
}
```

A span opens on the token that completes `opening`, closes on the token that
completes `closing`, and includes every token of both. An opener completed
inside a span starts a new span. The output is the span's logit score on the
closing row and `NaN` on every other row.

Pattern entries are model input token ids (an integer or a list of accepted
integers per position). Opener and closer patterns must not overlap; `Probe`
rejects patterns that can begin inside each other. State retains trailing input
ids and opener rows so boundaries can straddle calls or checkpoints.

A legacy covariance checkpoint without `span_patterns` takes one-token
boundaries from the caller via `span_token_ids=([open_id], [close_id])`. A
checkpoint with `span_patterns` rejects `span_token_ids`.

## Probe sets and manifests

### Probe sets

`ProbeSet(probes)` folds multiple probes together. Intermediates and scores
place member columns side by side in member order (`[T, intermediate_width]` and
`[T, output_width]`), and state is one private `[state_width]` row per request.
Every `probe_fwd_*` and `probe_fold_*` function accepts a `ProbeSet`.
`set.weight` and `set.bias` stack the members' tensors in order. Members with
compatible aggregations batch into shared kernel launches.

Members must share a device and an input width. Span probes with checkpoint
`span_patterns` may use different patterns in the same `ProbeSet`. Only legacy
covariance probes with caller-supplied `span_token_ids` must share boundaries,
and they cannot mix with `span_patterns`.

### Probe manifests (`probes.toml`)

`load_probe_manifest(path, *, device, canonicalize_hook=None)` loads a TOML
manifest onto `device`, groups and stacks weights per activation tap site, and
builds a `ProbeSet`:

```toml
[[probes]]
name = "harm"
path = "probes/harm.safetensors"  # relative to this TOML file (.safetensors or .pt)
hook_path = "model.layers.39.self_attn@input"
```

`path` (for `load_probe_manifest`, `probe_manifest_metadata`, and
`load_mmp_config`) accepts:

- A local TOML file (`/path/to/probes.toml` or `/path/to/mmp.toml`)
- A local pack directory (`/path/to/pack`, resolving `probes.toml` or `mmp.toml`)
- A Hugging Face repository spec when the path does not exist locally (requires
  `goodfire-inference[hf]` / `huggingface-hub`, imported lazily and honoring
  `HF_TOKEN` and `HF_HUB_OFFLINE`):
  - `Goodfire/Kimi-K3.1-monitors` (e.g. `--probe-manifest Goodfire/Kimi-K3.1-monitors`)
  - `Goodfire/Kimi-K3.1-monitors@revision`
  - `Goodfire/Kimi-K3.1-monitors:subpath/probes.toml` or
    `Goodfire/Kimi-K3.1-monitors@revision:subpath/probes.toml`

When loading a manifest from Hugging Face, only `probes.toml` and the probe
files it references are downloaded.

- `name` defaults to the probe filename stem when omitted. Multi-output probes
  expand to `{name}_0`, `{name}_1`, and so on. Duplicate output names raise
  `ValueError`.
- `hook_path` must be a non-empty string. Engines may pass `canonicalize_hook`
  to normalize site spellings before grouping and hashing.
- Entries group by canonicalized `hook_path` in first-appearance order. Each
  `ProbeSiteSpec` holds contiguous FP32 `weight` (`[P_site, H]`), `bias`
  (`[P_site]`), `names`, and `probes`.
- `manifest.probe_set` orders probes identically to `manifest.sites`.
  Concatenating per-site projections in `manifest.sites` order matches
  `manifest.probe_set` intermediates column-for-column, and output columns match
  `manifest.identity.names` 1-to-1.
- `ProbeIdentity(checkpoint_hash, names)` hashes canonicalized hook paths,
  output names, and probe file bytes (never filesystem paths), so identical
  packs at different mount paths share cache keys.
- `probe_manifest_metadata(path, *, canonicalize_hook=None)` parses the manifest
  on CPU without GPU allocation and returns
  `ProbeManifestMetadata(identity, output_width, state_width, hook_paths)`
  matching `load_probe_manifest`.

## State, checkpoints, intermediates, and warm-up

### State

State is a plain FP32 tensor `[B, probe.state_width]` (one row per request).
The caller stores it and passes it back on later calls.

| API | Description |
|---|---|
| `probe.state_width` | FP32 values per request |
| `probe.initial_state(n)` | Initial state rows for `n` new requests |
| `probe.scores_open_spans` | Whether the probe (or a set member) is a span probe |
| `probe_score_open_spans(probe, state)` | `[B, output_width]` scores of the span each request has open (`NaN` for outputs without spans or with no span open) |

The layout inside each row is private. A batch can mix new requests, continuing
requests, and requests resuming from stored checkpoints.

A span is scored only on the row that closes it. When a request ends inside a
span (a reply cut at its token budget or by a stop string), call
`probe_score_open_spans` on its last state to score that span as if it closed
there.

### Checkpoints for prefix caching

`probe_fwd_prefill`, `probe_fwd_continual_prefill`, `probe_fold_prefill`, and
`probe_fold_continual_prefill` accept `checkpoint_rows`, an int64 vector `[K]`
of packed row indices, and return `[K, state_width]` states after those rows.
Negative entries in `checkpoint_rows` (such as `-1`) are skipped without host
synchronization so fixed-size buffers can pad unused slots. Store checkpoints at
prefix-cache boundaries (such as KV page ends) and pass them to continual
prefill on cache hits. Decode returns the state after that token directly.

### Intermediates from the engine

Engines that project activations in their own kernels use `probe_fold_prefill`,
`probe_fold_continual_prefill`, and `probe_fold_decode`. These take contiguous
FP32 `intermediates [T, probe.intermediate_width]` instead of `hidden_states`.
`score_linear_probe(hidden_states, weight, bias)` computes packed FP32
intermediates `hidden_states @ weight.T + bias` (`[T, P]`) without folding
state. Intermediates are fold inputs, not final scores; compare only returned
scores against thresholds.

On continual prefill, `fold_lengths [B]` folds only the first `fold_lengths[b]`
rows of request `b` (for example, accepted tokens in a speculative verify
block). The returned state is the state after those rows, or the incoming state
when `fold_lengths[b]` is 0. Scores past `fold_lengths[b]` are unspecified.

### Warm-up

`warm_up(probe, *, max_prefill_tokens, max_decode_batch=1, verify=False, checkpoints=True, ...)`
compiles every Triton fold kernel that a `Probe` or `ProbeSet` needs before
serving (prefill, checkpoints, `fold_lengths` when `verify=True`, and decode).
Optional parameters `input_id_dtypes`, `cu_seqlens_dtypes`,
`fold_length_dtypes`, and `min_prefill_tokens` let engines match their exact
runtime tensor dtypes.

### Requirements on inputs and CUDA graphs

- `hidden` is CUDA FP16, BF16, or FP32 on the probe's device. Intermediates and
  aggregations compute in FP32.
- `input_ids` is a 1D int32 or int64 tensor `[T]` on that device.
- `cu_seqlens` is a contiguous 1D int32 or int64 tensor `[B + 1]` on that
  device, starting at 0, ending at `T`, and non-decreasing. Empty requests
  repeat their boundary.
- Non-negative `checkpoint_rows` lie in `[0, T)`.
- `fold_lengths[b]` lies in `[0, cu_seqlens[b + 1] - cu_seqlens[b]]`.

Forward and fold functions never synchronize with the host, so they validate
shapes, dtypes, and devices only. Out-of-range index values cause out-of-bounds
kernel accesses.

Every forward and fold function supports CUDA graph capture. Kernel launches
depend only on tensor shapes, so a captured graph replays correctly for new
values of the same shapes (decode steps, verify blocks with `fold_lengths`, or
fixed-size prefill chunks).

## Model Monitoring Protocol (`goodfire_inference.mmp`)

`goodfire_inference.mmp` is a pure-Python submodule implementing Model
Monitoring Protocol (`MMP_VERSION = 1`). It evaluates raw per-token probe logits
(or a weighted sum of probe logits) directly against `event_threshold`, raises
events when a value is at or above `event_threshold`, and builds the `monitoring`
payload for streaming and non-streaming responses.

### Configuration (`mmp.toml`)

```toml
[mmp]
version = 1

[mmp.probes.harm]
monitor_id = "mon_harm"
version = 1

[mmp.monitors.harm]
return_when = "on_request"  # or "always"
event_threshold = -1e9      # pass-through floor when router rules.toml owns thresholds

[mmp.monitors.harm.config]
probe = "harm"
```

Every probe a monitor reads must appear under `[mmp.probes.<name>]` with a
non-empty `monitor_id` and integer `version >= 1`. Probes not read by any
monitor may also be listed under `[mmp.probes]` so their scores are reported.
`event_threshold` is any finite float in raw logit units. Set `-1e9` when a
downstream router's `rules.toml` owns operating thresholds so every scored span
reaches the router without restarting GPU workers. Each
`[mmp.monitors.<name>.config]` table accepts these keys:

| Key | Default | Description |
|---|---|---|
| `probe` | required* | Single probe name to read. |
| `probes` | required* | Table of `{probe_name = weight}` for a weighted sum of logits. Set exactly one of `probe` or `probes`. |
| `on` | `"output"` | Tokens to evaluate: `"prompt"`, `"output"`, or `"both"`. |
| `repeat` | `"always"` | `"always"` emits every threshold crossing; `"once"` emits only the first. |
| `read` | `"every_token"` | `"every_token"` checks every scored token; `"end"` checks only the last scored output token of a finished response (requires `on = "output"`). |

### Capabilities and wire format

`capabilities_payload(config)` builds the `GET /monitors` JSON payload:

```json
{"version": 1, "monitors": ["harm"]}
```

Monitored responses carry a `monitoring` object with these fields (omitted when
empty, except `probes` and `prompt_token_count` on the first complete segment):

| Field | Description |
|---|---|
| `probes` | List of `{name, monitor_id, version}` objects for reported probes. Sent once, on the first complete segment. |
| `prompt_token_count` | Number of prompt tokens. Sent once alongside `probes`. |
| `events` | Map of `{monitor_name: max_value}` for monitors whose value reached or exceeded `event_threshold` in this segment. |
| `scores` | Map of `{probe_name: {"first_position": int, "values": [float \| null, ...]}}`. Positions `0 .. prompt_token_count - 1` are prompt tokens; positions from `prompt_token_count` onward are output tokens. |

### Python API

- **Configuration and validation:** `load_mmp_config(path)` reads a local TOML
  file, a local pack directory (`mmp.toml`), or a Hugging Face repo spec (or
  `parse_mmp_config(data)` parses a decoded dict) into
  `MmpConfig(monitors, probes)` of `MonitorConfig` and `PlatformProbe`.
  `validate_reported_probes(config, probe_names)` checks that every probe in
  `[mmp.probes]` is installed. `capabilities_payload(config)` returns the
  `GET /monitors` dict.
- **Request setup:** `select_monitors(deployed, requested)` resolves the
  monitors that run for a request (`"always"` monitors plus requested names, or
  `None` when unmonitored). `needs_prompt_scores(monitors, return_probe_scores=...)`
  returns `True` when prompt probe rows are required, and
  `can_reduce_prompt_max(monitors, return_probe_scores=...)` returns `True` when
  prompt rows can be reduced on-device to a `[1, P]` per-probe masked maximum.
- **Evaluation:** `ChoiceMonitor(monitors, probes, *, prompt_rows, prompt_scores)`
  tracks one streaming choice via delta-only
  `.step(new_tokens=..., probe_scores=..., prompt_probe_scores=..., prompt_tokens=..., finished=..., aborted=...)`,
  returning `(role_monitoring, segment_monitoring)`.
  `non_stream_monitoring(...)` evaluates a complete non-streaming response as
  one segment.
- **Tail splitting:** `unscored_tail(text, token_ids, decode)` returns the
  character length of the trailing unscored token in a multi-token chunk, or `0`
  when an exact UTF-8 split is not possible.
