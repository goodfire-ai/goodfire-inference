# SPDX-License-Identifier: Apache-2.0
"""TOML probe manifests: per-site weight stacking, pack identity, and CPU metadata.

A probe manifest is a TOML file listing ``[[probes]]`` entries:

    [[probes]]
    name = "harm"
    path = "probes/harm.safetensors"  # relative to this TOML file
    hook_path = "model.layers.39.self_attn@input"

Entries are grouped by canonicalized ``hook_path`` in first-appearance order.
``load_probe_manifest`` stacks each site's linear projections into a
``ProbeSiteSpec`` and constructs ``ProbeSet`` in the exact same site-grouped
order, so concatenating per-site projections in ``manifest.sites`` order matches
``manifest.probe_set`` intermediates column-for-column.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

import torch

from . import probe_file
from ._common import _positions
from ._hf import hf_download, resolve_toml_source
from .api import (
    _CHECKPOINT_KEYS,
    Probe,
    ProbeSet,
    _aggregation_from_config,
    _can_overlap,
    _probe_set_widths,
)
from .covariance import _Covariance

__all__ = [
    "ProbeIdentity",
    "ProbeManifest",
    "ProbeManifestMetadata",
    "ProbeSiteSpec",
    "load_probe_manifest",
    "probe_manifest_metadata",
]

_ENTRY_KEYS = frozenset({"path", "hook_path", "name"})


@dataclasses.dataclass(frozen=True)
class ProbeIdentity:
    """Deterministic identity of a loaded probe pack.

    ``checkpoint_hash`` is a SHA-256 digest over canonicalized hook paths,
    output names, and probe file bytes (never filesystem paths), so nodes with
    different mount layouts produce the same cache key. ``names`` lists every
    folded output column in ``ProbeSet`` output order.
    """

    checkpoint_hash: str
    names: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(set(self.names)) != len(self.names):
            raise ValueError(f"probe names must be unique, got {self.names}")


@dataclasses.dataclass(frozen=True)
class ProbeSiteSpec:
    """Stacked linear projections for one activation tap site.

    ``weight`` is contiguous FP32 ``[P_site, H]`` and ``bias`` is contiguous
    FP32 ``[P_site]`` on the target device.
    """

    hook_path: str
    weight: torch.Tensor
    bias: torch.Tensor
    names: tuple[str, ...]
    probes: tuple[Probe, ...]


@dataclasses.dataclass(frozen=True)
class ProbeManifest:
    """A loaded probe pack ready to bind onto activation tap sites.

    ``probe_set`` holds the probes in site-grouped order (matching
    ``[probe for site in sites for probe in site.probes]``), so concatenating
    per-site projections in ``sites`` order produces intermediates aligned
    column-for-column with ``probe_set``, and ``probe_set`` output columns align
    1-to-1 with ``identity.names``.
    """

    sites: tuple[ProbeSiteSpec, ...]
    identity: ProbeIdentity
    probe_set: ProbeSet


@dataclasses.dataclass(frozen=True)
class ProbeManifestMetadata:
    """CPU-only sizing and identity metadata for a probe manifest."""

    identity: ProbeIdentity
    output_width: int
    state_width: int
    hook_paths: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class _ParsedEntry:
    probe_path: Path
    hook_path: str
    names: tuple[str, ...]
    file_hash: str
    raw_checkpoint: Any
    input_width: int


def _load_toml(path: str | os.PathLike[str]) -> dict[str, Any]:
    try:
        import tomllib
    except ImportError as error:  # Python 3.10
        raise RuntimeError(
            "loading a probe manifest needs Python 3.11 or later (tomllib)"
        ) from error
    with open(path, "rb") as handle:
        return tomllib.load(handle)


def _validate_cpu_checkpoint(raw_checkpoint: object, source: str | Path) -> tuple[int, int]:
    """Validate a probe file or bare checkpoint on CPU without touching CUDA.

    Returns ``(input_width, output_width)``.
    """
    version = probe_file.RESET_VERSION
    if probe_file.is_probe_file(raw_checkpoint):
        version = raw_checkpoint["format_version"]
        checkpoint = probe_file.serving(raw_checkpoint)
    else:
        checkpoint = raw_checkpoint

    if not isinstance(checkpoint, dict) or set(checkpoint) != _CHECKPOINT_KEYS:
        found = (
            sorted(map(str, checkpoint))
            if isinstance(checkpoint, dict)
            else type(checkpoint).__name__
        )
        raise ValueError(
            f"{source}: probe checkpoint must hold exactly 'weight', 'bias' and "
            f"'aggregation', got {found}"
        )
    weight, bias = checkpoint["weight"], checkpoint["bias"]
    if not (isinstance(weight, torch.Tensor) and isinstance(bias, torch.Tensor)):
        raise TypeError(f"{source}: checkpoint weight and bias must be tensors")
    if not (weight.is_floating_point() and bias.is_floating_point()):
        raise TypeError(f"{source}: weight and bias must be floating point")
    if weight.ndim != 2 or weight.shape[0] < 1:
        raise ValueError(f"{source}: weight must be [P, H], got {tuple(weight.shape)}")
    if tuple(bias.shape) != (weight.shape[0],):
        raise ValueError(f"{source}: bias must be [{weight.shape[0]}], got {tuple(bias.shape)}")

    try:
        aggregation = _aggregation_from_config(
            checkpoint["aggregation"],
            takes_reset=version <= probe_file.RESET_VERSION,
        )
    except ValueError as exc:
        raise ValueError(f"{source}: {exc}") from exc

    if isinstance(aggregation, _Covariance):
        d = aggregation.width
        if weight.shape[0] not in (d, 2 * d):
            raise ValueError(
                f"{source}: a span probe's weight must be [{2 * d}, H] or, for one shared "
                f"projection, [{d}, H], for its [K, {d}, {d}] readout, got {tuple(weight.shape)}"
            )
        if aggregation.span_patterns is None:
            raise ValueError(
                f"{source}: a span probe in a manifest must name span_patterns in its checkpoint"
            )

    patterns = getattr(aggregation, "span_patterns", None)
    if patterns is not None:
        opening, closing = (_positions(pattern) for pattern in patterns)
        if _can_overlap(opening, closing):
            raise ValueError(
                f"{source}: span boundaries must not overlap: no token both opens and closes, "
                "and no opener or closer can begin inside another one"
            )

    output_width = 1 if isinstance(aggregation, _Covariance) else int(weight.shape[0])
    return int(weight.shape[1]), output_width


def _parse_manifest(
    path: str | os.PathLike[str],
    *,
    canonicalize_hook: Callable[[str], str] | None = None,
    metadata_only: bool = False,
) -> tuple[dict[str, list[_ParsedEntry]], ProbeIdentity]:
    """Parse a TOML manifest on CPU, validate all entries and site invariants, and
    group entries by canonicalized ``hook_path`` in first-appearance order.

    ``path`` may be a local TOML file, a local directory containing ``probes.toml``,
    or a Hugging Face repo spec (``org/repo``, ``org/repo@rev``,
    ``org/repo:subpath/probes.toml``, ``org/repo@rev:subpath/probes.toml``).
    """
    manifest_path, source, hf_spec = resolve_toml_source(path, default_filename="probes.toml")
    data = _load_toml(manifest_path)
    if set(data) != {"probes"}:
        raise ValueError(
            f"{source}: probe manifest must contain only [[probes]] entries, got {sorted(data)}"
        )
    entries = data["probes"]
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{source}: probe manifest requires at least one [[probes]] entry")

    manifest_dir = manifest_path.resolve().parent
    parsed: list[_ParsedEntry] = []
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"{source}: probes[{idx}] must be a table")
        unknown = set(entry) - _ENTRY_KEYS
        if unknown:
            raise ValueError(f"{source}: probes[{idx}] has unknown keys {sorted(unknown)}")
        raw_path = entry.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError(f"{source}: probes[{idx}] requires a non-empty 'path'")
        raw_hook = entry.get("hook_path")
        if not isinstance(raw_hook, str) or not raw_hook.strip():
            raise ValueError(f"{source}: probes[{idx}] requires a non-empty 'hook_path'")
        hook_path = canonicalize_hook(raw_hook) if canonicalize_hook is not None else raw_hook.strip()
        if not isinstance(hook_path, str) or not hook_path.strip():
            raise ValueError(
                f"{source}: probes[{idx}] canonicalized hook_path must be a non-empty string, "
                f"got {hook_path!r}"
            )

        if hf_spec is not None:
            repo_file = hf_spec.resolve_relative(raw_path, source)
            probe_path = hf_download(hf_spec.repo_id, repo_file, revision=hf_spec.revision)
            default_stem = PurePosixPath(repo_file).stem
            entry_source: str | Path = f"{hf_spec.repo_id}:{repo_file}"
        else:
            probe_path = manifest_dir / raw_path
            default_stem = probe_path.stem
            entry_source = probe_path

        if "name" in entry:
            raw_name = entry["name"]
            if not isinstance(raw_name, str) or not raw_name.strip():
                raise ValueError(f"{source}: probes[{idx}] 'name' must be a non-empty string")
            base_name = raw_name
        else:
            base_name = default_stem

        raw_checkpoint, file_hash = probe_file._load_probe_for_manifest(
            probe_path, metadata_only=metadata_only
        )
        input_width, output_width = _validate_cpu_checkpoint(raw_checkpoint, entry_source)
        names = (
            (base_name,)
            if output_width == 1
            else tuple(f"{base_name}_{i}" for i in range(output_width))
        )
        parsed.append(
            _ParsedEntry(
                probe_path=probe_path,
                hook_path=hook_path,
                names=names,
                file_hash=file_hash,
                raw_checkpoint=raw_checkpoint,
                input_width=input_width,
            )
        )

    sites_map: dict[str, list[_ParsedEntry]] = {}
    for entry in parsed:
        sites_map.setdefault(entry.hook_path, []).append(entry)

    # Validate hidden dimensions match within each site, and across sites for ProbeSet.
    global_hidden: int | None = None
    for hook_path, site_entries in sites_map.items():
        site_hidden = site_entries[0].input_width
        for entry in site_entries[1:]:
            if entry.input_width != site_hidden:
                raise ValueError(
                    f"{source}: hidden width mismatch at site {hook_path!r}: "
                    f"{entry.probe_path} has width {entry.input_width}, expected {site_hidden}"
                )
        if global_hidden is None:
            global_hidden = site_hidden
        elif site_hidden != global_hidden:
            raise ValueError(
                f"{source}: every probe in a manifest must share an input width: "
                f"site {hook_path!r} has width {site_hidden}, expected {global_hidden}"
            )

    all_names = tuple(
        name for site_entries in sites_map.values() for entry in site_entries for name in entry.names
    )
    seen: set[str] = set()
    duplicates: list[str] = []
    for name in all_names:
        if name in seen and name not in duplicates:
            duplicates.append(name)
        seen.add(name)
    if duplicates:
        raise ValueError(f"{source}: duplicate probe output names: {duplicates}")

    payload = {
        "sites": [
            {
                "hook_path": hook_path,
                "names": [name for entry in site_entries for name in entry.names],
                "files": [entry.file_hash for entry in site_entries],
            }
            for hook_path, site_entries in sites_map.items()
        ],
    }
    checkpoint_hash = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    identity = ProbeIdentity(checkpoint_hash=checkpoint_hash, names=all_names)
    return sites_map, identity


def probe_manifest_metadata(
    path: str | os.PathLike[str],
    *,
    canonicalize_hook: Callable[[str], str] | None = None,
) -> ProbeManifestMetadata:
    """Read a probe manifest on CPU and return its identity, output width, and state width.

    Loads probe checkpoints on CPU (reading ``.safetensors`` weight shapes from the header)
    and allocates no GPU memory. Produces the exact same ``ProbeIdentity``,
    ``output_width``, and ``state_width`` as ``load_probe_manifest``.
    """
    sites_map, identity = _parse_manifest(
        path, canonicalize_hook=canonicalize_hook, metadata_only=True
    )
    ordered_checkpoints = [
        entry.raw_checkpoint for site_entries in sites_map.values() for entry in site_entries
    ]
    output_width, state_width = _probe_set_widths(ordered_checkpoints)
    return ProbeManifestMetadata(
        identity=identity,
        output_width=output_width,
        state_width=state_width,
        hook_paths=tuple(sites_map),
    )


def load_probe_manifest(
    path: str | os.PathLike[str],
    *,
    device: torch.device | str | int,
    canonicalize_hook: Callable[[str], str] | None = None,
) -> ProbeManifest:
    """Load a TOML probe manifest onto ``device``, stacking weights per tap site.

    ``canonicalize_hook``, if given, normalizes each entry's ``hook_path`` before
    grouping sites and hashing ``ProbeIdentity``. ``ProbeSet`` is constructed in
    site-grouped probe order so concatenating per-site projections in
    ``manifest.sites`` order matches ``manifest.probe_set`` column-for-column.
    """
    sites_map, identity = _parse_manifest(path, canonicalize_hook=canonicalize_hook)
    target = torch.device(device)
    sites: list[ProbeSiteSpec] = []
    all_probes: list[Probe] = []
    for hook_path, site_entries in sites_map.items():
        site_probes = tuple(
            Probe.from_checkpoint(entry.raw_checkpoint, target) for entry in site_entries
        )
        weight = torch.cat([probe.weight for probe in site_probes], dim=0).contiguous()
        bias = torch.cat([probe.bias for probe in site_probes], dim=0).contiguous()
        site_names = tuple(name for entry in site_entries for name in entry.names)
        sites.append(
            ProbeSiteSpec(
                hook_path=hook_path,
                weight=weight,
                bias=bias,
                names=site_names,
                probes=site_probes,
            )
        )
        all_probes.extend(site_probes)

    probe_set = ProbeSet(all_probes)
    return ProbeManifest(
        sites=tuple(sites),
        identity=identity,
        probe_set=probe_set,
    )
