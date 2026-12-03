# SPDX-License-Identifier: Apache-2.0
"""Model Monitoring Protocol (MMP): configuration, monitor selection, streaming and
non-streaming segment evaluation, and unscored tail splitting.

A monitor's value at a token is the raw logit of one probe, or a weighted sum of
several probes' logits. An event is a value at or above the monitor's
``event_threshold`` (in raw logit units).

    config = load_mmp_config("mmp.toml")
    monitors = select_monitors(config.monitors, ["harm"])
    choice = ChoiceMonitor(monitors, config.probes, prompt_rows=False, prompt_scores=False)
    role_monitoring, segment_monitoring = choice.step(
        new_tokens=1,
        probe_scores={"harm": []},
        prompt_probe_scores=None,
        prompt_tokens=12,
        finished=False,
        aborted=False,
    )

This module is pure Python with no ``torch`` or ``triton`` imports.
"""

from __future__ import annotations

import dataclasses
import math
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from ._hf import resolve_toml_source

__all__ = [
    "MMP_VERSION",
    "ChoiceMonitor",
    "MmpConfig",
    "MonitorConfig",
    "PlatformProbe",
    "can_reduce_prompt_max",
    "capabilities_payload",
    "load_mmp_config",
    "needs_prompt_scores",
    "non_stream_monitoring",
    "parse_mmp_config",
    "select_monitors",
    "unscored_tail",
    "validate_reported_probes",
]

# The MMP configuration and protocol version this module implements.
MMP_VERSION = 1

_CONFIG_KEYS = frozenset({"probe", "probes", "on", "repeat", "read"})
_REMOVED_CONFIG_KEYS = frozenset({"temperature", "bias", "calibration"})

Rows = Mapping[str, Sequence[float | None]]
ScoreInput = Rows | Any  # Mapping[str, Sequence[float | None]] or 2D numpy float ndarray [N, P]


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return value


@dataclasses.dataclass(frozen=True)
class MonitorConfig:
    """One monitor: its value is the raw logit of one probe or a weighted sum of
    probes, compared directly against ``event_threshold``.

    - ``return_when``: ``"always"`` runs for every monitored response, ``"on_request"``
      only when the request names it.
    - ``on``: the tokens it reads, ``"prompt"``, ``"output"`` or ``"both"``.
    - ``repeat``: ``"always"`` raises an event at every value over the threshold,
      ``"once"`` at the first only.
    - ``read``: ``"every_token"``, or ``"end"`` to check only the last scored output row of
      a finished response (requires ``on = "output"``).

    Invalid values raise ``ValueError``.
    """

    name: str
    return_when: str
    event_threshold: float
    probe: str | None = None
    probes: tuple[tuple[str, float], ...] | None = None
    on: str = "output"
    repeat: str = "always"
    read: str = "every_token"

    def __post_init__(self) -> None:
        if self.return_when not in ("always", "on_request"):
            raise ValueError(
                f"monitor {self.name!r}: return_when must be 'always' or 'on_request', "
                f"got {self.return_when!r}"
            )
        _finite(self.event_threshold, "event_threshold")
        if (self.probe is None) == (self.probes is None) or self.probes == ():
            raise ValueError(
                f"monitor {self.name!r}: set exactly one of probe, probes (non-empty)"
            )
        for name, weight in self.probes or ():
            _finite(weight, f"probes.{name}")
        if self.on not in ("prompt", "output", "both"):
            raise ValueError(f"monitor {self.name!r}: unknown scope {self.on!r}")
        if self.read not in ("every_token", "end"):
            raise ValueError(f"monitor {self.name!r}: unknown read mode {self.read!r}")
        if self.read == "end" and self.on != "output":
            raise ValueError(
                f"monitor {self.name!r}: read = 'end' requires on = 'output', got on = {self.on!r}"
            )
        if self.repeat not in ("always", "once"):
            raise ValueError(f"monitor {self.name!r}: unknown repeat policy {self.repeat!r}")

    @property
    def columns(self) -> tuple[tuple[str, float], ...]:
        """``(probe name, weight)`` pairs whose weighted sum is the monitor's logit."""
        if self.probes is not None:
            return self.probes
        assert self.probe is not None  # __post_init__ requires one of the two
        return ((self.probe, 1.0),)


@dataclasses.dataclass(frozen=True)
class PlatformProbe:
    """A probe whose scores monitored responses report: its name among the installed
    probes, and the platform monitor id and version it was downloaded as."""

    name: str
    monitor_id: str
    version: int


@dataclasses.dataclass(frozen=True, kw_only=True)
class MmpConfig:
    """A parsed MMP configuration. ``monitors`` is None when the configuration has no
    ``[mmp.monitors]`` table; ``probes`` holds every probe a monitor reads and any other
    probe to report."""

    monitors: tuple[MonitorConfig, ...] | None
    probes: tuple[PlatformProbe, ...] = ()


def load_mmp_config(path: str | os.PathLike[str]) -> MmpConfig:
    """Read and parse the MMP TOML at ``path`` (see ``parse_mmp_config``).

    ``path`` may be a local TOML file, a local directory containing ``mmp.toml``, or a
    Hugging Face repo spec (``org/repo``, ``org/repo@rev``, ``org/repo:subpath/mmp.toml``,
    ``org/repo@rev:subpath/mmp.toml``). Needs Python 3.11 or later for ``tomllib``; on
    3.10, parse the TOML yourself and call ``parse_mmp_config``.
    """
    try:
        import tomllib
    except ImportError as error:  # Python 3.10
        raise RuntimeError(
            "load_mmp_config needs Python 3.11 or later (tomllib); "
            "parse the TOML yourself and call parse_mmp_config"
        ) from error
    local_path, source, _ = resolve_toml_source(path, default_filename="mmp.toml")
    with open(local_path, "rb") as handle:
        data = tomllib.load(handle)
    return parse_mmp_config(data, source=source)


def parse_mmp_config(data: Mapping[str, Any], source: str = "mmp config") -> MmpConfig:
    """Parse a decoded MMP configuration: exactly an ``[mmp]`` table with ``version``,
    optional ``[mmp.monitors.<name>]`` tables (``return_when``, ``event_threshold`` and an
    optional ``config`` table of ``MonitorConfig`` fields) and ``[mmp.probes.<name>]``
    tables (``monitor_id``, ``version``). Every probe a monitor reads must be named in
    ``[mmp.probes]``. Unknown keys and missing fields raise ``ValueError``, prefixed with
    ``source``."""
    if set(data) != {"mmp"} or not isinstance(data["mmp"], dict):
        raise ValueError(f"{source}: mmp config must contain exactly an [mmp] table")
    mmp = data["mmp"]
    if "version" not in mmp or set(mmp) - {"version", "monitors", "probes"}:
        raise ValueError(
            f"{source}: [mmp] requires 'version' and accepts only the [mmp.monitors] "
            f"and [mmp.probes] tables, got {sorted(mmp)}"
        )
    if mmp["version"] != MMP_VERSION:
        raise ValueError(
            f"{source}: unsupported mmp version {mmp['version']!r} "
            f"(this engine implements version {MMP_VERSION})"
        )
    monitors = _parse_monitors(source, mmp["monitors"]) if "monitors" in mmp else None
    probes = _parse_probes(source, mmp.get("probes", {}))
    unnamed = sorted(
        {name for config in monitors or () for name, _ in config.columns}
        - {probe.name for probe in probes}
    )
    if unnamed:
        raise ValueError(
            f"{source}: monitors read probes {unnamed}, which [mmp.probes] does not "
            "name: give each its platform monitor_id and version"
        )
    return MmpConfig(monitors=monitors, probes=probes)


def _parse_probes(source: str, probes: Any) -> tuple[PlatformProbe, ...]:
    if not isinstance(probes, dict):
        raise ValueError(f"{source}: [mmp.probes] must be a table of probe tables")
    parsed = []
    for name, entry in probes.items():
        if not isinstance(entry, dict) or set(entry) != {"monitor_id", "version"}:
            raise ValueError(
                f"{source}: [mmp.probes.{name}] requires exactly monitor_id and version"
            )
        monitor_id, version = entry["monitor_id"], entry["version"]
        if not isinstance(monitor_id, str) or not monitor_id:
            raise ValueError(f"{source}: [mmp.probes.{name}] monitor_id must be a name")
        if type(version) is not int or version < 1:
            raise ValueError(f"{source}: [mmp.probes.{name}] version must be an integer >= 1")
        parsed.append(PlatformProbe(name, monitor_id, version))
    if len({(p.monitor_id, p.version) for p in parsed}) != len(parsed):
        raise ValueError(f"{source}: two [mmp.probes] name the same monitor version")
    return tuple(parsed)


def _parse_monitors(source: str, monitors: Any) -> tuple[MonitorConfig, ...]:
    if not isinstance(monitors, dict) or not monitors:
        raise ValueError(f"{source}: [mmp.monitors] requires at least one monitor")
    configs = []
    for name, entry in monitors.items():
        if not isinstance(entry, dict):
            raise ValueError(f"{source}: [mmp.monitors.{name}] must be a table")
        unknown = set(entry) - {"return_when", "event_threshold", "config"}
        if unknown:
            raise ValueError(
                f"{source}: [mmp.monitors.{name}] has unknown keys {sorted(unknown)}"
            )
        if not {"return_when", "event_threshold"} <= entry.keys():
            raise ValueError(
                f"{source}: [mmp.monitors.{name}] requires return_when and event_threshold"
            )
        engine = entry.get("config", {})
        removed = _REMOVED_CONFIG_KEYS & set(engine) if isinstance(engine, dict) else ()
        if removed:
            raise ValueError(
                f"{source}: [mmp.monitors.{name}.config] sets unsupported calibration keys "
                f"{sorted(removed)}: monitor values and event_threshold are raw probe logits"
            )
        if not isinstance(engine, dict) or set(engine) - _CONFIG_KEYS:
            raise ValueError(
                f"{source}: [mmp.monitors.{name}.config] accepts only "
                f"{sorted(_CONFIG_KEYS)}, got {engine!r}"
            )
        if "probes" in engine:
            if not isinstance(engine["probes"], dict):
                raise ValueError(
                    f"{source}: [mmp.monitors.{name}.config] probes must be a table of "
                    "probe name = weight"
                )
            engine = engine | {"probes": tuple(engine["probes"].items())}
        configs.append(
            MonitorConfig(
                name=name,
                return_when=entry["return_when"],
                event_threshold=entry["event_threshold"],
                **engine,
            )
        )
    return tuple(configs)


def validate_reported_probes(config: MmpConfig, probe_names: Iterable[str]) -> None:
    """Raise ``ValueError`` when an ``[mmp.probes]`` entry (which includes every probe a
    monitor reads) names none of the installed ``probe_names``."""
    installed = set(probe_names)
    missing = sorted({probe.name for probe in config.probes} - installed)
    if missing:
        raise ValueError(
            f"mmp monitors and [mmp.probes] reference unknown probes {missing}; "
            f"installed probes are {sorted(installed)}"
        )


def capabilities_payload(config: MmpConfig | None) -> dict[str, Any]:
    """The ``GET /monitors`` response payload: MMP version and deployed monitor names."""
    monitors = config.monitors if config is not None and config.monitors is not None else ()
    return {
        "version": MMP_VERSION,
        "monitors": [monitor.name for monitor in monitors],
    }


def select_monitors(
    deployed: Sequence[MonitorConfig] | None,
    requested: Iterable[str] | None,
) -> tuple[MonitorConfig, ...] | None:
    """The monitors that run for a response, in deployment order, or None when it is
    not monitored. ``requested`` is None when the request names no monitors: then
    only the ``"always"`` monitors run, and None means there are none. A list, even an
    empty one, makes the response monitored: the ``"always"`` monitors and the named
    ones run. A name that is not deployed, or any list without deployed monitors,
    raises ``ValueError``."""
    if requested is None:
        if deployed is None:
            return None
        always = tuple(m for m in deployed if m.return_when == "always")
        return always or None
    requested = list(requested)
    if deployed is None:
        raise ValueError("monitors were requested, but none are deployed ([mmp.monitors])")
    names = {m.name for m in deployed}
    unknown = [name for name in requested if name not in names]
    if unknown:
        raise ValueError(f"unknown monitors {unknown}; deployed monitors are {sorted(names)}")
    wanted = set(requested)
    return tuple(m for m in deployed if m.return_when == "always" or m.name in wanted)


def needs_prompt_scores(
    monitors: Iterable[MonitorConfig],
    *,
    return_probe_scores: bool,
) -> bool:
    """Whether a monitored request needs the prompt's probe rows: a monitor reads
    the prompt, or the client requested the prompt's scores."""
    return bool(return_probe_scores) or _reads_prompt(monitors)


def can_reduce_prompt_max(
    monitors: Iterable[MonitorConfig],
    *,
    return_probe_scores: bool,
) -> bool:
    """Whether prompt probe rows can be reduced on-device to a single ``[1, P]``
    per-probe masked maximum before D2H and IPC transfer.

    True when raw prompt scores are not requested, at least one monitor reads the
    prompt, and every prompt-reading monitor is single-probe with ``repeat = "always"``.
    """
    if return_probe_scores:
        return False
    prompt_monitors = [m for m in monitors if m.on != "output"]
    return bool(prompt_monitors) and all(
        m.probes is None and m.repeat == "always" for m in prompt_monitors
    )


def _reads_prompt(monitors: Iterable[MonitorConfig]) -> bool:
    """Whether a monitor reads the prompt's rows (``on`` is ``"prompt"`` or ``"both"``)."""
    return any(m.on != "output" for m in monitors)


def _score_names(
    monitors: Iterable[MonitorConfig], probes: Iterable[PlatformProbe] = ()
) -> tuple[str, ...]:
    """The probes a monitored response reads or reports, sorted."""
    names = {name for config in monitors for name, _ in config.columns}
    return tuple(sorted(names | {probe.name for probe in probes}))


def _row_count(rows: Rows) -> int:
    """The number of rows: every probe has one per scored token."""
    if not rows:
        return 0
    lengths = {len(values) for values in rows.values()}
    if len(lengths) != 1:
        raise ValueError(f"probe score streams have unequal lengths: {sorted(lengths)}")
    return next(iter(lengths))


def _monitor_values(config: MonitorConfig, rows: Rows) -> list[float | None]:
    """The monitor's raw logit value at each row, None where a probe it reads has no score."""
    columns = [(rows[name], weight) for name, weight in config.columns]
    values: list[float | None] = []
    for row in range(len(columns[0][0])):
        components = [(column[row], weight) for column, weight in columns]
        scored = [(value, weight) for value, weight in components if value is not None]
        values.append(
            float(sum(weight * value for value, weight in scored))
            if len(scored) == len(components)
            else None
        )
    return values


class _MonitorState:
    """The events of one response. Remembers which monitors fired (for
    ``repeat = "once"``) and how many output rows it has read."""

    def __init__(self, monitors: Sequence[MonitorConfig]) -> None:
        self.monitors = tuple(monitors)
        self.fired: set[str] = set()
        # output rows read so far
        self.scored = 0

    def evaluate(self, scores: Rows, scope: str) -> dict[str, float]:
        """The largest value per monitor of ``scope`` (``"prompt"`` or ``"output"``) that
        reaches its threshold, over every row of ``scores``. Does not move ``scored``."""
        events: dict[str, float] = {}
        for config in self.monitors:
            # ``read = "end"`` monitors are read once, by ``output(final=True)``
            if config.on not in (scope, "both") or config.read == "end":
                continue
            if config.repeat == "once" and config.name in self.fired:
                continue
            for value in _monitor_values(config, scores):
                if value is not None and value >= config.event_threshold:
                    events[config.name] = max(events.get(config.name, value), value)
                    self.fired.add(config.name)
                    if config.repeat == "once":
                        break
        return events

    def output(self, scores: Rows, end: int, *, final: bool = False) -> dict[str, float]:
        """Events for output rows ``[scored, end)``, then ``scored = end``. ``scores`` holds
        the response's rows from its first output token. ``final`` marks the response's
        last step, the only one where ``read = "end"`` monitors are checked."""
        events = self.evaluate(
            {name: values[self.scored : end] for name, values in scores.items()}, "output"
        )
        self.scored = end
        if final:
            events.update(self._read_end(scores, end))
        return events

    def _read_end(self, scores: Rows, end: int) -> dict[str, float]:
        events: dict[str, float] = {}
        for config in self.monitors:
            if config.read != "end":
                continue
            values = _monitor_values(
                config, {name: column[:end] for name, column in scores.items()}
            )
            scored = [value for value in values if value is not None]
            if scored and scored[-1] >= config.event_threshold:
                events[config.name] = scored[-1]
                self.fired.add(config.name)
        return events


def _monitoring_object(
    events: Mapping[str, float],
    scores: Rows,
    first_position: int,
    probes: Sequence[PlatformProbe],
) -> dict[str, Any]:
    """One segment's monitoring object: ``events``, and each reported probe's ``scores``
    with the position of its first value (prompt tokens, then output tokens), each
    omitted when empty:

    ``{"events": {monitor: value}, "scores": {probe: {"first_position": p, "values": [...]}}}``
    """
    monitoring: dict[str, Any] = {}
    if events:
        monitoring["events"] = dict(events)
    if any(scores[probe.name] for probe in probes):
        monitoring["scores"] = {
            probe.name: {
                "first_position": first_position,
                "values": list(scores[probe.name]),
            }
            for probe in probes
        }
    return monitoring


def _prompt_monitoring(
    events: Mapping[str, float],
    scores: Rows,
    prompt_token_count: int,
    probes: Sequence[PlatformProbe],
    first_position: int = 0,
) -> dict[str, Any]:
    """The monitoring object of a response's first segment: the probes it reports
    (``name``, ``monitor_id``, ``version``), the prompt length, then ``_monitoring_object``
    of the prompt's events and ``scores`` from ``first_position``."""
    return {
        "probes": [dataclasses.asdict(probe) for probe in probes],
        "prompt_token_count": prompt_token_count,
        **_monitoring_object(events, scores, first_position, probes),
    }


def _merge_events(
    prompt_events: Mapping[str, float], output_events: Mapping[str, float]
) -> dict[str, float]:
    merged = dict(prompt_events)
    for name, value in output_events.items():
        merged[name] = max(merged.get(name, value), value)
    return merged


def _is_array(obj: Any) -> bool:
    """True for 2D NumPy-like score arrays without importing numpy at module load."""
    return hasattr(obj, "ndim") and hasattr(obj, "dtype") and hasattr(obj, "shape")


def _validate_array(arr: Any, num_cols: int) -> Any:
    if arr.ndim != 2 or arr.shape[1] != num_cols:
        raise ValueError(
            f"expected 2D score array with {num_cols} columns, got shape {arr.shape}"
        )
    return arr


def _array_col_to_list(col: Any) -> list[float | None]:
    return [None if v != v else v for v in col.tolist()]


def _array_to_rows(arr: Any, col_index: Mapping[str, int], names: Sequence[str]) -> dict[str, list[float | None]]:
    if arr.shape[0] == 0:
        return {name: [] for name in names}
    return {name: _array_col_to_list(arr[:, col_index[name]]) for name in names}


def _monitor_array_values(config: MonitorConfig, arr: Any, col_index: Mapping[str, int], np: Any) -> Any:
    if config.probes is None:
        assert config.probe is not None
        return arr[:, col_index[config.probe]]
    acc = None
    for name, weight in config.probes:
        term = arr[:, col_index[name]].astype(np.float64, copy=False) * float(weight)
        acc = term if acc is None else acc + term
    return acc


def _eval_array_events(
    state: _MonitorState,
    arr: Any,
    col_index: Mapping[str, int],
    scope: str,
    read_end_last: dict[str, float] | None = None,
) -> dict[str, float]:
    if arr.shape[0] == 0:
        return {}
    import numpy as np

    events: dict[str, float] = {}
    for config in state.monitors:
        if config.read == "end":
            if scope == "output" and read_end_last is not None:
                vals = _monitor_array_values(config, arr, col_index, np)
                finite = np.flatnonzero(np.isfinite(vals))
                if finite.size:
                    read_end_last[config.name] = float(vals[finite[-1]])
            continue
        if config.on not in (scope, "both"):
            continue
        if config.repeat == "once" and config.name in state.fired:
            continue
        vals = _monitor_array_values(config, arr, col_index, np)
        if config.repeat == "once":
            hits = np.flatnonzero(vals >= config.event_threshold)
            if hits.size:
                events[config.name] = float(vals[hits[0]])
                state.fired.add(config.name)
        else:
            finite = np.isfinite(vals)
            if finite.any():
                mx = float(vals[finite].max())
                if mx >= config.event_threshold:
                    events[config.name] = mx
                    state.fired.add(config.name)
    return events


def _finalize_read_end(state: _MonitorState, read_end_last: Mapping[str, float]) -> dict[str, float]:
    events: dict[str, float] = {}
    for config in state.monitors:
        if config.read != "end":
            continue
        val = read_end_last.get(config.name)
        if val is not None and val >= config.event_threshold:
            events[config.name] = val
            state.fired.add(config.name)
    return events


def _take_array_slice(chunks: list[Any], consumed: int, count: int) -> tuple[Any, int]:
    """Pop ``count`` rows from the front of ``chunks`` starting at offset ``consumed``."""
    import numpy as np

    parts: list[Any] = []
    remaining = count
    while remaining > 0:
        head = chunks[0]
        avail = head.shape[0] - consumed
        if avail <= remaining:
            parts.append(head if consumed == 0 else head[consumed:])
            chunks.pop(0)
            consumed = 0
            remaining -= avail
        else:
            parts.append(head[consumed : consumed + remaining])
            consumed += remaining
            remaining = 0
    return (parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)), consumed


class ChoiceMonitor:
    """Delta-only streaming monitor state for one completion choice.

    Each call to ``step(...)`` passes only the new completion tokens and new probe
    score rows produced since the previous step. ``probe_scores`` and
    ``prompt_probe_scores`` may be ``dict[str, Sequence[float | None]]`` or 2D
    ``np.ndarray`` of shape ``[N, P]`` (requires ``probe_names``). When
    ``prompt_reduced=True``, ``prompt_probe_scores`` carries a single ``[1, P]``
    masked-max row summarizing the whole prompt.
    """

    def __init__(
        self,
        monitors: Sequence[MonitorConfig],
        probes: Sequence[PlatformProbe],
        *,
        prompt_rows: bool,
        prompt_scores: bool,
        probe_names: Sequence[str] | None = None,
        prompt_reduced: bool = False,
    ) -> None:
        if prompt_scores and not prompt_rows:
            raise ValueError("prompt_scores=True requires prompt_rows=True")
        if prompt_reduced and not prompt_rows:
            raise ValueError("prompt_reduced=True requires prompt_rows=True")
        if prompt_reduced and prompt_scores:
            raise ValueError("prompt_reduced=True cannot be combined with prompt_scores=True")
        self._probes = tuple(probes)
        self._report_names = tuple(probe.name for probe in self._probes)
        self._names = _score_names(monitors, self._probes)
        self._col_index = (
            {name: idx for idx, name in enumerate(probe_names)}
            if probe_names is not None
            else None
        )
        self._num_cols = len(probe_names) if probe_names is not None else 0
        if self._col_index is not None:
            missing = [n for n in self._names if n not in self._col_index]
            if missing:
                raise ValueError(f"probe_names missing required probes {missing}")
        self._prompt_rows = prompt_rows
        self._prompt_scores = prompt_scores
        self._prompt_reduced = prompt_reduced
        self._state = _MonitorState(monitors)
        self._scores: dict[str, list[float | None]] = {name: [] for name in self._names}
        self._prompt: dict[str, list[float | None]] = {name: [] for name in self._names}
        self._out_chunks: list[Any] = []
        self._out_offset = 0
        self._out_total = 0
        self._prompt_chunks: list[Any] = []
        self._prompt_arr_total = 0
        self._read_end_last: dict[str, float] = {}
        self._use_array_out = False
        self._use_array_prompt = False
        self._count = 0
        self._first = True
        # (prompt_tokens, prompt_rows_for_scores_or_empty) once the prompt is scored
        self._prompt_done: tuple[int, dict[str, list[float | None]]] | None = None

    def _require_col_index(self) -> Mapping[str, int]:
        if self._col_index is None:
            raise ValueError("probe_names must be provided when passing array scores")
        return self._col_index

    def step(
        self,
        *,
        new_tokens: int,
        probe_scores: ScoreInput | None,
        prompt_probe_scores: ScoreInput | None,
        prompt_tokens: int,
        finished: bool,
        aborted: bool = False,
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        """Advance this choice by one streaming segment.

        Returns ``(role_monitoring, segment_monitoring)``. ``role_monitoring`` is a
        dict on the first step (holding prompt monitoring when ready, else ``{}``)
        and ``None`` on all subsequent steps.
        """
        if new_tokens < 0:
            raise ValueError(f"new_tokens must be non-negative, got {new_tokens}")
        self._count += new_tokens
        if probe_scores is not None:
            if _is_array(probe_scores):
                self._require_col_index()
                _validate_array(probe_scores, self._num_cols)
                self._use_array_out = True
                if probe_scores.shape[0] > 0:
                    self._out_chunks.append(probe_scores)
                    self._out_total += int(probe_scores.shape[0])
            else:
                for name in self._names:
                    self._scores[name].extend(probe_scores.get(name, ()))
        if self._prompt_rows and self._prompt_done is None and prompt_probe_scores is not None:
            if _is_array(prompt_probe_scores):
                self._require_col_index()
                _validate_array(prompt_probe_scores, self._num_cols)
                self._use_array_prompt = True
                if prompt_probe_scores.shape[0] > 0:
                    self._prompt_chunks.append(prompt_probe_scores)
                    self._prompt_arr_total += int(prompt_probe_scores.shape[0])
            else:
                for name in self._names:
                    self._prompt[name].extend(prompt_probe_scores.get(name, ()))

        if not self._names:
            score_count = 0
        elif self._use_array_out:
            score_count = min(self._out_total, self._count)
        else:
            score_count = min(_row_count(self._scores), self._count)
        if not aborted and self._names and score_count < self._count - 1:
            raise ValueError(
                f"probe score coverage mismatch: {score_count} rows for "
                f"{self._count} completion tokens"
            )

        first, self._first = self._first, False
        role_monitoring: dict[str, Any] | None = {} if first else None
        empty: dict[str, list[float | None]] = {name: [] for name in self._names}

        prompt_part: tuple[dict[str, float], dict[str, list[float | None]]] | None = None
        if self._prompt_done is None:
            expected_prompt = 1 if self._prompt_reduced else prompt_tokens
            if self._prompt_rows and self._names:
                if self._use_array_prompt:
                    prompt_count = self._prompt_arr_total
                    ready = aborted or prompt_count == expected_prompt
                    if not ready:
                        if finished or prompt_count > expected_prompt:
                            raise ValueError(
                                "monitored requests require probe scores for the whole "
                                "prompt, including cached tokens"
                            )
                    else:
                        col_index = self._require_col_index()
                        if self._prompt_chunks:
                            import numpy as np

                            p_arr = (
                                self._prompt_chunks[0]
                                if len(self._prompt_chunks) == 1
                                else np.concatenate(self._prompt_chunks, axis=0)
                            )
                            self._prompt_chunks.clear()
                            p_events = _eval_array_events(self._state, p_arr, col_index, "prompt")
                            p_rows = (
                                _array_to_rows(p_arr, col_index, self._report_names)
                                if self._prompt_scores
                                else empty
                            )
                        else:
                            p_events = {}
                            p_rows = empty
                        self._prompt_done = (prompt_tokens, p_rows)
                        prompt_part = (p_events, p_rows)
                else:
                    rows = self._prompt
                    prompt_count = _row_count(rows)
                    if not aborted and prompt_count != expected_prompt:
                        if finished or prompt_count > expected_prompt:
                            raise ValueError(
                                "monitored requests require probe scores for the whole "
                                "prompt, including cached tokens"
                            )
                    else:
                        self._prompt_done = (prompt_tokens, rows)
                        prompt_part = (self._state.evaluate(rows, "prompt"), rows)
            else:
                self._prompt_done = (prompt_tokens, empty)
                prompt_part = (self._state.evaluate(empty, "prompt"), empty)

        monitoring: dict[str, Any] = {}
        if self._prompt_done is not None:
            n_prompt, rows = self._prompt_done
            start = self._state.scored
            if self._use_array_out:
                col_index = self._require_col_index()
                take = score_count - start
                if take > 0:
                    seg_arr, self._out_offset = _take_array_slice(
                        self._out_chunks, self._out_offset, take
                    )
                    events = _eval_array_events(
                        self._state, seg_arr, col_index, "output", self._read_end_last
                    )
                    self._state.scored = score_count
                    new_scores = _array_to_rows(seg_arr, col_index, self._report_names)
                else:
                    events = {}
                    new_scores = empty
                if finished and not aborted:
                    events.update(_finalize_read_end(self._state, self._read_end_last))
            else:
                events = self._state.output(
                    self._scores, score_count, final=finished and not aborted
                )
                new_scores = {
                    name: values[start : self._state.scored]
                    for name, values in self._scores.items()
                }
            if prompt_part is None:
                monitoring = _monitoring_object(
                    events, new_scores, n_prompt + start, self._probes
                )
            elif first:
                role_monitoring = _prompt_monitoring(
                    prompt_part[0],
                    rows if self._prompt_scores else empty,
                    n_prompt,
                    self._probes,
                )
                monitoring = _monitoring_object(
                    events, new_scores, n_prompt + start, self._probes
                )
            else:
                # No output row went out before the prompt's: they join it,
                # after the prompt's scores when those are sent.
                merged_events = _merge_events(prompt_part[0], events)
                combined_scores = (
                    {name: rows[name] + new_scores[name] for name in self._report_names}
                    if self._prompt_scores
                    else new_scores
                )
                monitoring = _prompt_monitoring(
                    merged_events,
                    combined_scores,
                    n_prompt,
                    self._probes,
                    0 if self._prompt_scores else n_prompt + start,
                )

        return role_monitoring, monitoring


def non_stream_monitoring(
    monitors: Sequence[MonitorConfig],
    probes: Sequence[PlatformProbe],
    *,
    prompt_rows: bool,
    prompt_scores: bool,
    probe_scores: ScoreInput | None,
    prompt_probe_scores: ScoreInput | None,
    prompt_tokens: int,
    aborted: bool = False,
    probe_names: Sequence[str] | None = None,
    prompt_reduced: bool = False,
) -> dict[str, Any]:
    """Single-segment monitoring object for a non-streaming completion: the largest
    event per monitor, and every output token's scores (after the prompt's when
    ``prompt_scores`` is True)."""
    if prompt_scores and not prompt_rows:
        raise ValueError("prompt_scores=True requires prompt_rows=True")
    if prompt_reduced and not prompt_rows:
        raise ValueError("prompt_reduced=True requires prompt_rows=True")
    if prompt_reduced and prompt_scores:
        raise ValueError("prompt_reduced=True cannot be combined with prompt_scores=True")
    probes_tuple = tuple(probes)
    report_names = tuple(probe.name for probe in probes_tuple)
    names = _score_names(monitors, probes_tuple)
    col_index = (
        {name: idx for idx, name in enumerate(probe_names)} if probe_names is not None else None
    )
    num_cols = len(probe_names) if probe_names is not None else 0
    if col_index is not None:
        missing = [n for n in names if n not in col_index]
        if missing:
            raise ValueError(f"probe_names missing required probes {missing}")

    state = _MonitorState(monitors)
    empty: dict[str, list[float | None]] = {name: [] for name in names}
    expected_prompt = 1 if prompt_reduced else prompt_tokens

    if prompt_rows and names:
        if prompt_probe_scores is not None and _is_array(prompt_probe_scores):
            if col_index is None:
                raise ValueError("probe_names must be provided when passing array scores")
            _validate_array(prompt_probe_scores, num_cols)
            if not aborted and prompt_probe_scores.shape[0] != expected_prompt:
                raise ValueError(
                    "monitored requests require probe scores for the whole prompt, "
                    "including cached tokens"
                )
            prompt_events = _eval_array_events(state, prompt_probe_scores, col_index, "prompt")
            rows = (
                _array_to_rows(prompt_probe_scores, col_index, report_names)
                if prompt_scores
                else empty
            )
        else:
            rows = {name: list((prompt_probe_scores or {}).get(name, ())) for name in names}
            if not aborted and _row_count(rows) != expected_prompt:
                raise ValueError(
                    "monitored requests require probe scores for the whole prompt, "
                    "including cached tokens"
                )
            prompt_events = state.evaluate(rows, "prompt")
    else:
        rows = empty
        prompt_events = state.evaluate(empty, "prompt")

    if probe_scores is not None and _is_array(probe_scores):
        if col_index is None:
            raise ValueError("probe_names must be provided when passing array scores")
        _validate_array(probe_scores, num_cols)
        read_end_last: dict[str, float] = {}
        output_events = _eval_array_events(state, probe_scores, col_index, "output", read_end_last)
        if not aborted:
            output_events.update(_finalize_read_end(state, read_end_last))
        scores = _array_to_rows(probe_scores, col_index, report_names)
    else:
        scores = {name: list((probe_scores or {}).get(name, ())) for name in names}
        output_events = state.output(scores, _row_count(scores), final=not aborted)

    events = _merge_events(prompt_events, output_events)
    if not prompt_scores:
        return _prompt_monitoring(events, scores, prompt_tokens, probes_tuple, prompt_tokens)
    return _prompt_monitoring(
        events,
        {name: rows[name] + scores[name] for name in report_names},
        prompt_tokens,
        probes_tuple,
    )


def unscored_tail(
    text: str,
    token_ids: Sequence[int],
    decode: Callable[[Sequence[int]], str],
) -> int:
    """The length of the suffix of ``text`` (one output's new text) that the last
    token of ``token_ids`` decodes to; that token has no probe row yet. Returns 0
    when the split is not exact (single token, partial UTF-8 character, or text not
    ending with the last token's decoded suffix)."""
    if len(token_ids) < 2:
        return 0
    head = decode(token_ids[:-1])
    whole = decode(token_ids)
    if not whole.startswith(head):
        return 0
    tail = whole[len(head) :]
    if not tail or "\ufffd" in tail or len(tail) >= len(text):
        return 0
    return len(tail) if text.endswith(tail) else 0
