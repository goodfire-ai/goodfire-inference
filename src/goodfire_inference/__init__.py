# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from . import mmp as mmp
    from . import probe_file as probe_file
    from .api import (
        Probe,
        ProbeSet,
        probe_fold_continual_prefill,
        probe_fold_decode,
        probe_fold_prefill,
        probe_fwd_continual_prefill,
        probe_fwd_decode,
        probe_fwd_prefill,
        probe_score_open_spans,
        score_linear_probe,
        warm_up,
    )
    from .manifest import (
        ProbeIdentity,
        ProbeManifest,
        ProbeManifestMetadata,
        ProbeSiteSpec,
        load_probe_manifest,
        probe_manifest_metadata,
    )

_API_EXPORTS = frozenset(
    {
        "Probe",
        "ProbeSet",
        "probe_fold_continual_prefill",
        "probe_fold_decode",
        "probe_fold_prefill",
        "probe_fwd_continual_prefill",
        "probe_fwd_decode",
        "probe_fwd_prefill",
        "probe_score_open_spans",
        "score_linear_probe",
        "warm_up",
    }
)
_MANIFEST_EXPORTS = frozenset(
    {
        "ProbeIdentity",
        "ProbeManifest",
        "ProbeManifestMetadata",
        "ProbeSiteSpec",
        "load_probe_manifest",
        "probe_manifest_metadata",
    }
)
_SUBMODULES = frozenset({"mmp", "probe_file"})

__all__ = [
    "Probe",
    "ProbeIdentity",
    "ProbeManifest",
    "ProbeManifestMetadata",
    "ProbeSet",
    "ProbeSiteSpec",
    "load_probe_manifest",
    "probe_fold_continual_prefill",
    "probe_fold_decode",
    "probe_fold_prefill",
    "probe_fwd_continual_prefill",
    "probe_fwd_decode",
    "probe_fwd_prefill",
    "probe_manifest_metadata",
    "probe_score_open_spans",
    "score_linear_probe",
    "warm_up",
]


def __getattr__(name: str) -> Any:
    if name in _API_EXPORTS:
        module = importlib.import_module(".api", __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    if name in _MANIFEST_EXPORTS:
        module = importlib.import_module(".manifest", __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    if name in _SUBMODULES:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
