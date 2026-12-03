# SPDX-License-Identifier: Apache-2.0
"""Tests for TOML probe manifests: parsing, ProbeIdentity hashing, CPU metadata,
multi-site stacking, and ProbeSet column alignment."""

from __future__ import annotations

import sys
import types
from collections.abc import Sequence
from pathlib import Path

import pytest
import torch
from _helpers import cov_checkpoint, meanmax_checkpoint, wrap_probe_file

from goodfire_inference import (
    ProbeIdentity,
    ProbeManifestMetadata,
    load_probe_manifest,
    probe_file,
    probe_fold_prefill,
    probe_fwd_prefill,
    probe_manifest_metadata,
    score_linear_probe,
)

HIDDEN = 16
OPENING = [20, 21]
CLOSING = [22, 23]


def _save(path: Path, checkpoint: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)
    return path


def _meanmax_file(
    outputs: int = 1,
    *,
    hidden: int = HIDDEN,
    window: int = 4,
    opening=None,
    closing=None,
    seed: int = 0,
) -> dict:
    return wrap_probe_file(
        meanmax_checkpoint(
            outputs, hidden=hidden, window=window, opening=opening, closing=closing, seed=seed
        )
    )


def _cov_file(*, d: int = 8, seed: int = 10, opening=None, closing=None) -> dict:
    return wrap_probe_file(
        cov_checkpoint(
            d=d,
            hidden=HIDDEN,
            opening=OPENING if opening is None else opening,
            closing=CLOSING if closing is None else closing,
            seed=seed,
        )
    )


def _write_manifest(
    tmp_path: Path,
    entries: str | Sequence[tuple[str, str] | tuple[str, str, str]],
    name: str = "probes.toml",
) -> Path:
    if isinstance(entries, str):
        body = entries
    else:
        blocks = []
        for entry in entries:
            if len(entry) == 2:
                rel_path, hook_path = entry
                blocks.append(f'[[probes]]\npath = "{rel_path}"\nhook_path = "{hook_path}"\n')
            else:
                probe_name, rel_path, hook_path = entry
                blocks.append(
                    f'[[probes]]\nname = "{probe_name}"\n'
                    f'path = "{rel_path}"\nhook_path = "{hook_path}"\n'
                )
        body = "\n".join(blocks)
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    return path


def test_toml_parsing_relative_paths_default_stems_and_multi_output(tmp_path: Path):
    _save(tmp_path / "weights" / "harm.pt", _meanmax_file(1, window=1, seed=1))
    _save(tmp_path / "weights" / "multi.pt", _meanmax_file(3, window=4, seed=2))
    _save(
        tmp_path / "span_mm.pt",
        _meanmax_file(2, window=8, opening=OPENING, closing=CLOSING, seed=3),
    )

    manifest = _write_manifest(
        tmp_path,
        [
            ("weights/harm.pt", "model.layers.10.self_attn@input"),
            ("safety", "weights/multi.pt", "model.layers.20.self_attn@input"),
            ("span_probe", "span_mm.pt", "model.layers.10.self_attn@input"),
        ],
    )
    meta = probe_manifest_metadata(manifest)
    assert isinstance(meta, ProbeManifestMetadata)
    assert isinstance(meta.identity, ProbeIdentity)
    # Site-grouped order: layer 10 entries (harm, span_probe_0, span_probe_1), then layer 20
    assert meta.identity.names == (
        "harm",
        "span_probe_0",
        "span_probe_1",
        "safety_0",
        "safety_1",
        "safety_2",
    )
    assert meta.output_width == len(meta.identity.names)
    assert meta.state_width > 0


def test_identity_is_invariant_to_filesystem_paths(tmp_path: Path):
    ckpt = _meanmax_file(2, seed=7)
    p_a = _save(tmp_path / "mount_a" / "nested" / "x.pt", ckpt)
    p_b = tmp_path / "mount_b" / "completely_different_filename.pt"
    p_b.parent.mkdir(parents=True, exist_ok=True)
    p_b.write_bytes(p_a.read_bytes())

    m_a = _write_manifest(
        tmp_path / "mount_a", [("harm", "nested/x.pt", "model.layers.39.self_attn@input")]
    )
    m_b = _write_manifest(
        tmp_path / "mount_b",
        [("harm", "completely_different_filename.pt", "model.layers.39.self_attn@input")],
    )
    id_a = probe_manifest_metadata(m_a).identity
    assert id_a == probe_manifest_metadata(m_b).identity

    # Changing hook_path, name, or file bytes changes checkpoint_hash
    m_hook = _write_manifest(
        tmp_path / "mount_b",
        [("harm", "completely_different_filename.pt", "model.layers.40.self_attn@input")],
        name="hook.toml",
    )
    m_name = _write_manifest(
        tmp_path / "mount_b",
        [("other", "completely_different_filename.pt", "model.layers.39.self_attn@input")],
        name="name.toml",
    )
    _save(tmp_path / "mount_b" / "different.pt", _meanmax_file(2, seed=8))
    m_bytes = _write_manifest(
        tmp_path / "mount_b",
        [("harm", "different.pt", "model.layers.39.self_attn@input")],
        name="bytes.toml",
    )
    assert probe_manifest_metadata(m_hook).identity.checkpoint_hash != id_a.checkpoint_hash
    assert probe_manifest_metadata(m_name).identity.checkpoint_hash != id_a.checkpoint_hash
    assert probe_manifest_metadata(m_bytes).identity.checkpoint_hash != id_a.checkpoint_hash


def test_canonicalize_hook_merges_equivalent_sites_and_hashes_canonical_form(tmp_path: Path):
    p0 = _save(tmp_path / "a.pt", _meanmax_file(1, seed=1))
    p1 = _save(tmp_path / "b.pt", _meanmax_file(1, seed=2))

    def canon(hook: str) -> str:
        text = hook.strip()
        return text if text.startswith("model.") else f"model.{text}"

    m_raw = _write_manifest(
        tmp_path,
        [
            ("a", p0.name, "layers.12.self_attn@input"),
            ("b", p1.name, "model.layers.12.self_attn@input"),
        ],
        name="raw.toml",
    )
    m_canon = _write_manifest(
        tmp_path,
        [
            ("a", p0.name, "model.layers.12.self_attn@input"),
            ("b", p1.name, "model.layers.12.self_attn@input"),
        ],
        name="canon.toml",
    )
    assert probe_manifest_metadata(m_raw, canonicalize_hook=canon) == probe_manifest_metadata(
        m_canon, canonicalize_hook=canon
    )


def test_validation_errors(tmp_path: Path):
    _save(tmp_path / "a.pt", _meanmax_file(2, hidden=HIDDEN, seed=1))
    _save(tmp_path / "b.pt", _meanmax_file(1, hidden=HIDDEN, seed=2))
    _save(tmp_path / "wide.pt", _meanmax_file(1, hidden=HIDDEN * 2, seed=3))

    cases = [
        ("empty.toml", "probes = []\n", "at least one"),
        (
            "extra_top.toml",
            'other = 1\n[[probes]]\npath = "b.pt"\nhook_path = "model.layers.0"\n',
            r"only \[\[probes\]\]",
        ),
        (
            "extra_key.toml",
            '[[probes]]\npath = "b.pt"\nhook_path = "model.layers.0"\nfoo = "bar"\n',
            "unknown keys",
        ),
        ("blank_hook.toml", '[[probes]]\npath = "b.pt"\nhook_path = "   "\n', "hook_path"),
        (
            "dup.toml",
            [("harm", "a.pt", "model.layers.0"), ("harm_1", "b.pt", "model.layers.0")],
            "duplicate probe output names",
        ),
        (
            "mismatch_same.toml",
            [("b", "b.pt", "model.layers.0"), ("wide", "wide.pt", "model.layers.0")],
            "hidden width mismatch",
        ),
        (
            "mismatch_cross.toml",
            [("b", "b.pt", "model.layers.0"), ("wide", "wide.pt", "model.layers.1")],
            "input width",
        ),
    ]
    for filename, spec, pattern in cases:
        manifest = _write_manifest(tmp_path, spec, name=filename)
        with pytest.raises(ValueError, match=pattern):
            probe_manifest_metadata(manifest)

    with pytest.raises(ValueError, match="unique"):
        ProbeIdentity(checkpoint_hash="abc", names=("x", "x"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_load_probe_manifest_cuda_end_to_end_multi_site(tmp_path: Path):
    """End-to-end CUDA test: metadata parity and multi-site projection concat -> ProbeSet fold."""
    device = torch.device("cuda")
    _save(tmp_path / "a.pt", _meanmax_file(2, window=4, seed=101))
    _save(tmp_path / "b.pt", _cov_file(d=8, seed=102))
    _save(
        tmp_path / "c.pt",
        _meanmax_file(2, window=8, opening=OPENING, closing=CLOSING, seed=103),
    )

    multi_path = _write_manifest(
        tmp_path,
        [
            ("a", "a.pt", "model.layers.10.self_attn@input"),
            ("b", "b.pt", "model.layers.20"),
            ("c", "c.pt", "model.layers.10.self_attn@input"),
        ],
    )
    meta = probe_manifest_metadata(multi_path)
    loaded = load_probe_manifest(multi_path, device=device)
    assert loaded.identity == meta.identity
    assert loaded.probe_set.output_width == meta.output_width
    assert loaded.probe_set.state_width == meta.state_width
    assert [s.hook_path for s in loaded.sites] == [
        "model.layers.10.self_attn@input",
        "model.layers.20",
    ]

    gen = torch.Generator(device=device).manual_seed(999)
    h_site0 = torch.randn(16, HIDDEN, generator=gen, device=device)
    h_site1 = torch.randn(16, HIDDEN, generator=gen, device=device)
    ids = torch.tensor(
        [1, 2, 20, 21, 5, 6, 22, 23, 3, 20, 21, 7, 22, 23, 8, 9],
        dtype=torch.int64,
        device=device,
    )
    cu = torch.tensor([0, 16], dtype=torch.int32, device=device)

    proj0 = score_linear_probe(h_site0, loaded.sites[0].weight, loaded.sites[0].bias)
    proj1 = score_linear_probe(h_site1, loaded.sites[1].weight, loaded.sites[1].bias)
    intermediates = torch.cat([proj0, proj1], dim=1).contiguous()
    got_scores, _, _ = probe_fold_prefill(loaded.probe_set, intermediates, ids, cu)

    col = 0
    for site, h_site in zip(loaded.sites, (h_site0, h_site1), strict=True):
        for probe in site.probes:
            want_scores, _, _ = probe_fwd_prefill(probe, h_site, ids, cu)
            torch.testing.assert_close(
                got_scores[:, col : col + probe.output_width],
                want_scores,
                equal_nan=True,
                atol=1e-4,
                rtol=1e-4,
            )
            col += probe.output_width


def test_multi_pattern_covariance_manifest(tmp_path: Path):
    """A manifest with covariance probes using distinct span_patterns parses on CPU and
    matches load_probe_manifest + per-member folds on CUDA."""
    _save(tmp_path / "cov_a.pt", _cov_file(d=8, seed=211, opening=[20, 21], closing=[22, 23]))
    _save(tmp_path / "cov_b.pt", _cov_file(d=8, seed=212, opening=[30], closing=[31, 32, 33]))

    manifest_path = _write_manifest(
        tmp_path,
        [
            ("cov_a", "cov_a.pt", "model.layers.39.self_attn@input"),
            ("cov_b", "cov_b.pt", "model.layers.39.self_attn@input"),
        ],
    )
    meta = probe_manifest_metadata(manifest_path)
    assert meta.identity.names == ("cov_a", "cov_b")
    assert meta.output_width == 2
    assert meta.state_width > 0
    assert meta.hook_paths == ("model.layers.39.self_attn@input",)

    if not torch.cuda.is_available():
        return
    device = torch.device("cuda")
    loaded = load_probe_manifest(manifest_path, device=device)
    assert loaded.identity == meta.identity
    assert loaded.probe_set.output_width == meta.output_width == 2
    assert loaded.probe_set.state_width == meta.state_width

    gen = torch.Generator(device=device).manual_seed(213)
    hidden = torch.randn(14, HIDDEN, generator=gen, device=device)
    ids = torch.tensor(
        [1, 20, 21, 5, 22, 23, 2, 30, 6, 7, 31, 32, 33, 9],
        dtype=torch.int64,
        device=device,
    )
    cu = torch.tensor([0, 14], dtype=torch.int32, device=device)
    got, _, _ = probe_fwd_prefill(loaded.probe_set, hidden, ids, cu)
    for col, probe in enumerate(loaded.probe_set.members):
        want, _, _ = probe_fwd_prefill(probe, hidden, ids, cu)
        torch.testing.assert_close(
            got[:, col : col + 1], want, equal_nan=True, atol=1e-4, rtol=1e-4
        )


def test_probe_manifest_metadata_exposes_canonical_hook_paths(tmp_path: Path):
    """probe_manifest_metadata reports unique canonicalized hook_paths in site order."""
    _save(tmp_path / "a.pt", _meanmax_file(seed=301))
    _save(tmp_path / "b.pt", _meanmax_file(seed=302))
    _save(tmp_path / "c.pt", _meanmax_file(seed=303))
    manifest_path = _write_manifest(
        tmp_path,
        [
            ("a", "a.pt", "model.layers.39.self_attn@input"),
            ("b", "b.pt", "model.layers.32"),
            ("c", "c.pt", "model.layers.39.self_attn@input"),
        ],
    )
    meta = probe_manifest_metadata(
        manifest_path,
        canonicalize_hook=lambda h: h.replace("model.", "canon.", 1),
    )
    assert meta.hook_paths == (
        "canon.layers.39.self_attn@input",
        "canon.layers.32",
    )


def test_local_directory_shorthand_and_missing_local_paths(tmp_path: Path, monkeypatch):
    probe_file.save_safetensors(_meanmax_file(1, seed=401), tmp_path / "probes" / "harm.safetensors")
    _write_manifest(
        tmp_path,
        [("harm", "probes/harm.safetensors", "model.layers.39.self_attn@input")],
    )
    meta_file = probe_manifest_metadata(tmp_path / "probes.toml")
    meta_dir = probe_manifest_metadata(tmp_path)
    assert meta_dir == meta_file

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="probes.toml"):
        probe_manifest_metadata(empty_dir)

    # Non-existent local paths must raise FileNotFoundError and never invoke HF downloads.
    called = False

    def fail_download(**kwargs):
        nonlocal called
        called = True
        raise AssertionError(f"unexpected hf_hub_download call: {kwargs}")

    fake_hf = types.SimpleNamespace(hf_hub_download=fail_download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    for missing in (
        "/nonexistent/local/probes.toml",
        "./missing.toml",
        "../missing_dir",
        "~/missing/probes.toml",
        "missing.toml",
        "configs/probes.toml",
    ):
        with pytest.raises(FileNotFoundError):
            probe_manifest_metadata(missing)
    assert not called


@pytest.mark.parametrize(
    "spec, expected_repo, expected_rev, expected_manifest, probe_rel",
    [
        ("Goodfire/Kimi-K3.1-monitors", "Goodfire/Kimi-K3.1-monitors", None, "probes.toml", "probes/a.safetensors"),
        ("Goodfire/Kimi-K3.1-monitors@v1.0", "Goodfire/Kimi-K3.1-monitors", "v1.0", "probes.toml", "probes/a.safetensors"),
        (
            "Goodfire/Kimi-K3.1-monitors:packs/v2/custom.toml",
            "Goodfire/Kimi-K3.1-monitors",
            None,
            "packs/v2/custom.toml",
            "probes/a.safetensors",
        ),
        (
            "Goodfire/Kimi-K3.1-monitors@abc123:packs/v2/custom.toml",
            "Goodfire/Kimi-K3.1-monitors",
            "abc123",
            "packs/v2/custom.toml",
            "probes/a.safetensors",
        ),
    ],
)
def test_hf_repo_manifest_fetches_only_referenced_files_and_matches_local_identity(
    tmp_path: Path,
    monkeypatch,
    spec: str,
    expected_repo: str,
    expected_rev: str | None,
    expected_manifest: str,
    probe_rel: str,
):
    repo_root = tmp_path / "hf_mirror"
    manifest_dir = (repo_root / expected_manifest).parent
    probe_local = probe_file.save_safetensors(
        _cov_file(d=8, seed=501),
        manifest_dir / probe_rel,
    )
    # An unreferenced file in the repo must never be downloaded.
    probe_file.save_safetensors(
        _meanmax_file(1, seed=502), manifest_dir / "probes" / "unused.safetensors"
    )
    _write_manifest(
        manifest_dir,
        [(probe_rel, "model.layers.48.self_attn@input")],
        name=Path(expected_manifest).name,
    )

    expected_probe_repo_path = (
        f"{Path(expected_manifest).parent.as_posix()}/{probe_rel}"
        if "/" in expected_manifest
        else probe_rel
    )
    calls: list[tuple[str, str, str | None]] = []

    def fake_download(*, repo_id: str, filename: str, revision: str | None = None) -> str:
        calls.append((repo_id, filename, revision))
        target = repo_root / filename
        assert target.is_file(), f"missing mocked HF file {filename}"
        # Return a cache-like path whose stem does NOT match the repo filename.
        blob = tmp_path / "hf_blobs" / f"blob_{len(calls)}"
        blob.parent.mkdir(parents=True, exist_ok=True)
        blob.write_bytes(target.read_bytes())
        return str(blob)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=fake_download))

    hf_meta = probe_manifest_metadata(spec)
    local_meta = probe_manifest_metadata(repo_root / expected_manifest)

    assert calls == [
        (expected_repo, expected_manifest, expected_rev),
        (expected_repo, expected_probe_repo_path, expected_rev),
    ]
    assert hf_meta == local_meta
    assert hf_meta.identity.names == ("a",)
    assert probe_local.is_file()
