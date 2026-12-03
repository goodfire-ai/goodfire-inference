# SPDX-License-Identifier: Apache-2.0
"""The probe file: its serving checkpoint loads and scores as the bare checkpoint does,
and a file with no serving form, or one this release cannot read, raises. Only a bare
checkpoint or a format_version 1 file says "reset"."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pytest
import torch
from _helpers import DEVICE, cov_checkpoint, wrap_probe_file

from goodfire_inference import Probe, probe_file, probe_fwd_prefill, probe_manifest_metadata

HIDDEN, D = 8, 4
PATTERNS = {"opening": [20, 22], "closing": [21, [23, 24]]}
TOLERANCE = dict(atol=0, rtol=0, equal_nan=True)
CORE = {"config": {"family": "linear", "layer": 12}, "tensors": {"w": torch.zeros(2)}}


def _linear(aggregation: dict, outputs: int = 1) -> dict:
    generator = torch.Generator().manual_seed(1)
    return {
        "weight": torch.randn(outputs, HIDDEN, generator=generator),
        "bias": torch.randn(outputs, generator=generator),
        "aggregation": aggregation,
    }


def _covariance(*, shared: bool = False) -> dict:
    return cov_checkpoint(
        d=D,
        hidden=HIDDEN,
        readouts=4,
        positive=(1,),
        shared=shared,
        opening=PATTERNS["opening"],
        closing=PATTERNS["closing"],
        seed=2,
        scale=1.0,
    )


def _file(serving: dict | None, version: int = 2) -> dict:
    return wrap_probe_file(serving, version=version, core=CORE)


def _with_reset(serving: dict, reset: dict) -> dict:
    return {**serving, "aggregation": {**serving["aggregation"], **reset}}


def _older(serving: dict) -> dict:
    """``serving`` as a bare checkpoint or a format_version 1 file says it."""
    aggregation = serving["aggregation"]
    if aggregation["type"] == "meanmax" and "span_patterns" not in aggregation:
        return _with_reset(serving, {"reset": "never"})
    return serving


def _scores(checkpoint: dict) -> torch.Tensor:
    generator = torch.Generator().manual_seed(3)
    ids = torch.randint(18, 26, (300,), generator=generator).to(DEVICE)
    hidden = torch.randn(300, HIDDEN, generator=generator).to(DEVICE)
    cu = torch.tensor([0, 7, 300], device=DEVICE)
    probe = Probe.from_checkpoint(checkpoint, DEVICE)
    return probe_fwd_prefill(probe, hidden, ids, cu)[0]


SERVING = {
    "meanmax w=1": _linear({"type": "meanmax", "window": 1}, outputs=2),
    "pooled meanmax": _linear({"type": "meanmax", "window": 5, "span_patterns": PATTERNS}),
    "whole-request meanmax": _linear({"type": "meanmax", "window": 16}),
    "whole-request meanmax w=5": _linear({"type": "meanmax", "window": 5}, outputs=2),
    "covariance": _covariance(),
}


class ProbeFileTest(unittest.TestCase):
    def test_a_file_scores_as_its_serving_checkpoint(self):
        for name, serving in SERVING.items():
            with self.subTest(name):
                scores = _scores(_file(serving))
                self.assertTrue(bool(scores.isfinite().any()))
                older = _older(serving)
                torch.testing.assert_close(scores, _scores(older), **TOLERANCE)
                torch.testing.assert_close(scores, _scores(_file(older, 1)), **TOLERANCE)

    def test_load_reads_a_saved_file(self):
        with tempfile.TemporaryDirectory() as directory:
            probe_path = Path(directory) / "probe.pt"
            span_path = Path(directory) / "span.pt"
            torch.save(_file(SERVING["pooled meanmax"]), probe_path)
            torch.save(_file(_covariance()), span_path)
            loaded = Probe.load(probe_path, DEVICE)
            span = Probe.load(span_path, DEVICE)
        self.assertEqual(loaded.output_width, 1)
        self.assertEqual(span.output_width, 1)

    def test_files_this_release_cannot_serve_raise(self):
        mm = _file(SERVING["meanmax w=1"])
        bad = {
            "no serving form": _file(None),
            "newer format": {**mm, "format_version": 3},
            "format version zero": {**mm, "format_version": 0},
            "no serving key": {"format_version": 1, "core": {}},
            "unknown top-level key": {**mm, "notes": "x"},
            "serving not a dict": {**mm, "serving": [1]},
            "unsupported aggregation": _file(_linear({"type": "sum"})),
        }
        for name, file in bad.items():
            with self.subTest(name), self.assertRaises(ValueError):
                Probe.from_checkpoint(file, DEVICE)

    def test_only_older_files_say_reset(self):
        # format_version 2: span_patterns alone set where state restarts
        for name in ("whole-request meanmax", "meanmax w=1"):
            for reset in ("never", "turn"):
                with (
                    self.subTest(name, reset=reset),
                    self.assertRaisesRegex(ValueError, "takes no 'reset'"),
                ):
                    Probe.from_checkpoint(
                        _file(_with_reset(SERVING[name], {"reset": reset})), DEVICE
                    )
        # older files: a missing reset meant per turn, so it must say never
        for serving in (SERVING["whole-request meanmax"], SERVING["meanmax w=1"]):
            never = _with_reset(serving, {"reset": "never"})
            for older in (never, _file(never, 1)):
                Probe.from_checkpoint(older, DEVICE)
            for reset in ({}, {"reset": "turn"}):
                for older in (_with_reset(serving, reset), _file(_with_reset(serving, reset), 1)):
                    with (
                        self.subTest(serving["aggregation"], reset=reset),
                        self.assertRaisesRegex(ValueError, "Turn resets were removed"),
                    ):
                        Probe.from_checkpoint(older, DEVICE)

    def test_threshold_is_optional_and_reaches_the_probe(self):
        linear = SERVING["pooled meanmax"]
        with_threshold = _file({**linear, "threshold": -5.4})
        torch.testing.assert_close(_scores(with_threshold), _scores(linear), **TOLERANCE)
        probe = Probe.from_checkpoint(with_threshold, DEVICE)
        span = Probe.from_checkpoint(_file({**_covariance(), "threshold": 2}), DEVICE)
        self.assertEqual((probe.threshold, span.threshold), (-5.4, 2.0))
        for checkpoint in (_file(linear), linear, _file(_covariance())):
            with self.subTest(file="format_version" in checkpoint):
                loaded = Probe.from_checkpoint(checkpoint, DEVICE)
                self.assertIsNone(loaded.threshold)
        for value in (float("nan"), float("inf"), "1.0", True):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "threshold"):
                Probe.from_checkpoint(_file({**linear, "threshold": value}), DEVICE)
        with self.assertRaises(ValueError):
            Probe.from_checkpoint({**linear, "threshold": 1.0}, DEVICE)

    def test_core_is_optional(self):
        file = wrap_probe_file(SERVING["pooled meanmax"])
        torch.testing.assert_close(_scores(file), _scores(SERVING["pooled meanmax"]), **TOLERANCE)


def _assert_nested_equal(got: object, want: object) -> None:
    if isinstance(want, torch.Tensor):
        assert isinstance(got, torch.Tensor)
        assert got.dtype == want.dtype
        assert got.shape == want.shape
        assert torch.equal(got, want)
    elif isinstance(want, dict):
        assert isinstance(got, dict)
        assert set(got) == set(want)
        for key in want:
            _assert_nested_equal(got[key], want[key])
    elif isinstance(want, (list, tuple)):
        assert isinstance(got, (list, tuple))
        assert len(got) == len(want)
        for g, w in zip(got, want, strict=True):
            _assert_nested_equal(g, w)
    else:
        assert got == want


def _supported_families() -> dict[str, dict]:
    return {
        "meanmax_compiled": _linear({"type": "meanmax", "window": 16}, outputs=2),
        "meanmax_whole": _linear({"type": "meanmax", "window": 5}, outputs=3),
        "meanmax_span": _linear({"type": "meanmax", "window": 5, "span_patterns": PATTERNS}),
        "covariance": _covariance(),
        "covariance_shared": _covariance(shared=True),
    }


@pytest.mark.parametrize("family", list(_supported_families()))
def test_safetensors_round_trip_supported_families_cpu(tmp_path: Path, family: str):
    serving = _supported_families()[family]
    wrapped = wrap_probe_file({**serving, "threshold": -3.25}, core=CORE)
    st_path = tmp_path / f"{family}.safetensors"
    pt_path = tmp_path / f"{family}.pt"

    probe_file.save_safetensors(wrapped, st_path, metadata={"base_model": "test/model"})
    torch.save(wrapped, pt_path)

    loaded_st = probe_file.load_probe_file(st_path, map_location="cpu")
    loaded_pt = probe_file.load_probe_file(pt_path, map_location="cpu")

    assert loaded_st["format_version"] == probe_file.FORMAT_VERSION
    assert probe_file.threshold(loaded_st) == -3.25
    _assert_nested_equal(probe_file.serving(loaded_st), probe_file.serving(loaded_pt))
    _assert_nested_equal(
        probe_file.serving(probe_file.load_probe_bytes(st_path.read_bytes(), source=st_path)),
        probe_file.serving(loaded_pt),
    )

    # probe_manifest_metadata parity between .safetensors and .pt
    st_manifest = tmp_path / f"{family}_st.toml"
    pt_manifest = tmp_path / f"{family}_pt.toml"
    hook = "model.layers.12.self_attn@input"
    st_manifest.write_text(f'[[probes]]\nname = "{family}"\npath = "{st_path.name}"\nhook_path = "{hook}"\n')
    pt_manifest.write_text(f'[[probes]]\nname = "{family}"\npath = "{pt_path.name}"\nhook_path = "{hook}"\n')

    st_meta = probe_manifest_metadata(st_manifest)
    pt_meta = probe_manifest_metadata(pt_manifest)
    assert st_meta.output_width == pt_meta.output_width
    assert st_meta.state_width == pt_meta.state_width
    assert st_meta.identity.names == pt_meta.identity.names
    assert st_meta.hook_paths == pt_meta.hook_paths

    if torch.cuda.is_available():
        probe_st = Probe.load(st_path, DEVICE)
        probe_pt = Probe.load(pt_path, DEVICE)
        assert probe_st.threshold == probe_pt.threshold == -3.25
        assert probe_st.output_width == probe_pt.output_width
        assert probe_st.state_width == probe_pt.state_width
        torch.testing.assert_close(_scores(loaded_st), _scores(loaded_pt), **TOLERANCE)


def test_safetensors_validation_errors(tmp_path: Path):
    good = wrap_probe_file(SERVING["meanmax w=1"])
    with pytest.raises(ValueError, match="reserved"):
        probe_file.save_safetensors(good, tmp_path / "bad.safetensors", metadata={"format_version": "2"})
    with pytest.raises(ValueError, match="no serving form"):
        probe_file.save_safetensors(wrap_probe_file(None), tmp_path / "none.safetensors")

    # Unsupported aggregation types fail cleanly on save and load
    for bad_agg in (
        {"type": "sum"},
        {"type": "unknown"},
    ):
        with pytest.raises(ValueError, match="unsupported probe aggregation type"):
            probe_file.save_safetensors(
                wrap_probe_file(_linear(bad_agg)), tmp_path / f"{bad_agg['type']}.safetensors"
            )

    bad_st = tmp_path / "unsupported_agg.safetensors"
    probe_file._write_safetensors_file(
        {"weight": torch.zeros(1, HIDDEN), "bias": torch.zeros(1)},
        bad_st,
        {"format_version": "2", "aggregation": '{"type":"unknown"}'},
    )
    with pytest.raises(ValueError, match="unsupported probe aggregation type"):
        probe_file.load_probe_file(bad_st)

    # Corrupted metadata / missing required headers
    st_path = tmp_path / "missing_meta.safetensors"
    probe_file._write_safetensors_file(
        {"weight": torch.zeros(1, HIDDEN), "bias": torch.zeros(1)},
        st_path,
        {"aggregation": '{"type":"meanmax","window":4}'},
    )
    with pytest.raises(ValueError, match="format_version"):
        probe_file.load_probe_file(st_path)


if __name__ == "__main__":
    unittest.main()
