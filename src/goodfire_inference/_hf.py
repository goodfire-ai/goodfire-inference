# SPDX-License-Identifier: Apache-2.0
"""Pure-Python path, local-directory, and Hugging Face repo spec resolution.

Zero ``torch``, ``triton``, or ``safetensors`` imports so ``goodfire_inference.mmp``
remains pure Python. ``huggingface_hub`` is imported lazily only when resolving a
Hugging Face repo spec that does not exist on the local filesystem.
"""

from __future__ import annotations

import dataclasses
import os
import posixpath
import re
from pathlib import Path

_HF_SEGMENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_LOCAL_PREFIXES = ("/", "./", "../", "~", "\\")


@dataclasses.dataclass(frozen=True)
class HfRepoSpec:
    """Parsed ``org/repo[@revision][:subpath]`` specification."""

    repo_id: str
    revision: str | None
    filename: str

    @property
    def display(self) -> str:
        ref = f"{self.repo_id}@{self.revision}" if self.revision is not None else self.repo_id
        return f"{ref}:{self.filename}"

    def resolve_relative(self, rel_path: str, source: str) -> str:
        """Resolve a manifest entry ``path`` relative to ``self.filename`` inside the repo."""
        if not rel_path or rel_path.startswith("/") or "\\" in rel_path:
            raise ValueError(
                f"{source}: relative path {rel_path!r} is not valid inside a Hugging Face repo"
            )
        parent = posixpath.dirname(self.filename)
        joined = posixpath.normpath(posixpath.join(parent, rel_path))
        if joined in ("", ".") or joined == ".." or joined.startswith("../") or joined.startswith("/"):
            raise ValueError(f"{source}: path {rel_path!r} escapes repository root")
        return joined


def parse_hf_spec(raw: str, *, default_filename: str) -> HfRepoSpec | None:
    """Parse ``org/repo[@revision][:subpath]`` or return ``None`` if ``raw`` is not an HF spec."""
    if not raw or any(ch.isspace() for ch in raw) or "\\" in raw:
        return None
    if raw.startswith(_LOCAL_PREFIXES):
        return None
    # Reject Windows drive letters like C:/...
    if len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha():
        return None

    if ":" in raw:
        repo_and_rev, subpath = raw.split(":", 1)
        if not subpath or subpath.startswith("/"):
            return None
        if subpath.endswith("/"):
            subpath = subpath + default_filename
        parts = subpath.split("/")
        if any(part in ("", ".", "..") for part in parts):
            return None
        filename = "/".join(parts)
        has_explicit_subpath = True
    else:
        repo_and_rev = raw
        filename = default_filename
        has_explicit_subpath = False

    if "@" in repo_and_rev:
        if repo_and_rev.count("@") > 1:
            return None
        repo_id, revision = repo_and_rev.split("@", 1)
        if not revision:
            return None
    else:
        repo_id, revision = repo_and_rev, None

    if repo_id.count("/") != 1:
        return None
    org, repo = repo_id.split("/", 1)
    if not (_HF_SEGMENT.match(org) and _HF_SEGMENT.match(repo)):
        return None
    if org in (".", "..") or repo in (".", ".."):
        return None
    # Avoid mistaking a missing relative path like "configs/probes.toml" for an HF repo.
    if not has_explicit_subpath and revision is None and repo.endswith(".toml"):
        return None

    return HfRepoSpec(repo_id=repo_id, revision=revision, filename=filename)


def hf_download(repo_id: str, filename: str, *, revision: str | None = None) -> Path:
    """Download a single file from Hugging Face Hub using a lazy ``huggingface_hub`` import."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as error:
        raise ImportError(
            f"loading {repo_id!r} from Hugging Face requires 'huggingface-hub'; "
            "install it with `pip install 'goodfire-inference[hf]'` or `pip install huggingface-hub`"
        ) from error
    return Path(hf_hub_download(repo_id=repo_id, filename=filename, revision=revision))


def resolve_toml_source(
    path: str | os.PathLike[str],
    *,
    default_filename: str,
) -> tuple[Path, str, HfRepoSpec | None]:
    """Resolve a local file, local directory, or Hugging Face repo spec to a local TOML file.

    Returns ``(local_toml_path, source_label, hf_spec_or_none)``.
    Raises ``FileNotFoundError`` for missing local files or directories lacking
    ``default_filename``.
    """
    raw = os.fspath(path)
    local = Path(raw)
    if local.exists():
        if local.is_dir():
            candidate = local / default_filename
            if not candidate.is_file():
                raise FileNotFoundError(
                    f"expected {default_filename!r} inside directory {raw!r}, "
                    f"but {os.fspath(candidate)!r} does not exist"
                )
            return candidate, os.fspath(candidate), None
        return local, os.fspath(local), None

    hf_spec = parse_hf_spec(raw, default_filename=default_filename)
    if hf_spec is None:
        raise FileNotFoundError(f"No such file or directory: {raw!r}")

    downloaded = hf_download(hf_spec.repo_id, hf_spec.filename, revision=hf_spec.revision)
    return downloaded, hf_spec.display, hf_spec
