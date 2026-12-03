# SPDX-License-Identifier: Apache-2.0
"""Model Monitoring Protocol (MMP) tests: config loading, capabilities, monitor
selection, ChoiceMonitor streaming deltas, non_stream_monitoring, and unscored_tail.
Pure Python: no GPU, no torch or triton imports."""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path

import pytest

import goodfire_inference.mmp as mmp
from goodfire_inference.mmp import (
    MMP_VERSION,
    ChoiceMonitor,
    MmpConfig,
    MonitorConfig,
    PlatformProbe,
    can_reduce_prompt_max,
    capabilities_payload,
    load_mmp_config,
    needs_prompt_scores,
    non_stream_monitoring,
    parse_mmp_config,
    select_monitors,
    unscored_tail,
    validate_reported_probes,
)

ON_REQUEST_CONFIG = """
[mmp]
version = 1

[mmp.probes.harm]
monitor_id = "mon_harm"
version = 3

[mmp.monitors.harm]
return_when = "on_request"
event_threshold = 1.5

[mmp.monitors.harm.config]
probe = "harm"
"""

PROBES = (PlatformProbe("harm", "mon_harm", 3),)
PROBES_WIRE = [{"name": "harm", "monitor_id": "mon_harm", "version": 3}]


def logits(*values: float) -> dict[str, list[float]]:
    """Named raw probe logits for ``harm``."""
    return {"harm": list(values)}


def monitor(name: str = "harm", threshold: float = 1.5, **config) -> MonitorConfig:
    return MonitorConfig(name, "on_request", threshold, probe=config.pop("probe", "harm"), **config)


def load(tmp_path: Path, text: str) -> MmpConfig:
    path = tmp_path / "mmp.toml"
    path.write_text(text)
    return load_mmp_config(path)


def _step(
    choice: ChoiceMonitor,
    new_tokens: int,
    scores=None,
    *,
    prompt=None,
    prompt_tokens: int = 2,
    finished: bool = False,
    aborted: bool = False,
):
    return choice.step(
        new_tokens=new_tokens,
        probe_scores=scores,
        prompt_probe_scores=prompt,
        prompt_tokens=prompt_tokens,
        finished=finished,
        aborted=aborted,
    )


def test_mmp_imports_without_torch_or_triton():
    """Importing ``goodfire_inference.mmp`` must not import ``torch``, ``triton``, or ``safetensors``."""
    src_dir = str(Path(mmp.__file__).resolve().parents[1])
    script = f"""
import sys
sys.path.insert(0, {src_dir!r})

class _Blocker:
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".", 1)[0]
        if root in ("torch", "triton", "safetensors", "numpy"):
            raise ImportError(f"blocked {{fullname}}")
        return None

sys.meta_path.insert(0, _Blocker())
import goodfire_inference.mmp as m
assert m.MMP_VERSION == 1
assert "torch" not in sys.modules
assert "triton" not in sys.modules
assert "safetensors" not in sys.modules
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}"


def test_public_api_exports():
    expected = {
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
    }
    assert set(mmp.__all__) == expected


def test_loads_monitors_and_their_config(tmp_path):
    config = load(
        tmp_path,
        """
        [mmp]
        version = 1

        [mmp.probes.raw_harm]
        monitor_id = "mon_raw"
        version = 1

        [mmp.probes.smoothed_harm]
        monitor_id = "mon_smoothed"
        version = 2

        [mmp.monitors.harm]
        return_when = "on_request"
        event_threshold = 1.5

        [mmp.monitors.harm.config]
        probe = "raw_harm"

        [mmp.monitors.sustained]
        return_when = "always"
        event_threshold = -2.5

        [mmp.monitors.sustained.config]
        probe = "smoothed_harm"
        on = "both"
        repeat = "once"
        """,
    )
    harm, sustained = config.monitors
    assert (harm.name, harm.return_when, harm.event_threshold, harm.probe) == (
        "harm",
        "on_request",
        1.5,
        "raw_harm",
    )
    assert (sustained.return_when, sustained.event_threshold, sustained.probe, sustained.on) == (
        "always",
        -2.5,
        "smoothed_harm",
        "both",
    )
    assert sustained.repeat == "once"
    assert config.probes == (
        PlatformProbe("raw_harm", "mon_raw", 1),
        PlatformProbe("smoothed_harm", "mon_smoothed", 2),
    )


def test_a_config_without_monitors_has_none():
    assert parse_mmp_config({"mmp": {"version": MMP_VERSION}}) == MmpConfig(monitors=None)


HEAD = (
    '[mmp]\nversion = 1\n[mmp.monitors.harm]\nreturn_when = "on_request"\nevent_threshold = 0.8\n'
)


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("[monitors.harm]\nevent_threshold = 0.8\n", id="no [mmp] table"),
        pytest.param(HEAD.replace("version = 1", "version = 2"), id="unsupported version"),
        pytest.param(
            "[mmp]\nversion = 1\n[mmp.monitors.harm]\nevent_threshold = 0.8\n",
            id="missing return_when",
        ),
        pytest.param(HEAD + "[mmp.monitors.harm.config]\ntypo = 1\n", id="unknown config key"),
        pytest.param(
            HEAD + '[mmp.monitors.harm.config]\nprobe = "harm"\naggregation = "mean"\n',
            id="aggregation",
        ),
        pytest.param(
            ON_REQUEST_CONFIG + "window_size = 3\n",
            id="window_size",
        ),
        pytest.param("[mmp]\nversion = 1\n[mmp.other]\nx = 1\n", id="unknown table"),
        pytest.param(
            HEAD + '[mmp.monitors.harm.config]\nprobe = "harm"\n', id="monitor probe unnamed"
        ),
        pytest.param(
            '[mmp]\nversion = 1\n[mmp.probes.harm]\nmonitor_id = "m"\nversion = 0\n', id="version 0"
        ),
        pytest.param(
            '[mmp]\nversion = 1\n[mmp.probes.a]\nmonitor_id = "m"\nversion = 1\n'
            '[mmp.probes.b]\nmonitor_id = "m"\nversion = 1\n',
            id="same monitor version",
        ),
    ],
)
def test_invalid_configs_fail_naming_the_source(tmp_path, text):
    with pytest.raises(ValueError, match="mmp.toml"):
        load(tmp_path, text)


def test_a_probe_no_monitor_reads_may_still_be_reported(tmp_path):
    config = load(
        tmp_path,
        ON_REQUEST_CONFIG.replace(
            "[mmp.monitors.harm]",
            '[mmp.probes.other]\nmonitor_id = "mon_other"\nversion = 1\n\n[mmp.monitors.harm]',
        ),
    )
    assert [probe.name for probe in config.probes] == ["harm", "other"]
    with pytest.raises(ValueError, match=r"unknown probes \['other'\]"):
        validate_reported_probes(config, ("harm",))
    validate_reported_probes(config, ("harm", "other"))


@pytest.mark.parametrize(
    "line, key",
    [
        ("temperature = 2.0\n", "temperature"),
        ("bias = -1.0\n", "bias"),
        ('calibration = "sigmoid"\n', "calibration"),
        ('calibration = "linear"\n', "calibration"),
    ],
)
def test_removed_calibration_keys_fail_at_load(tmp_path, line, key):
    with pytest.raises(ValueError, match=f"mmp.toml.*{key}.*raw probe logits"):
        load(tmp_path, ON_REQUEST_CONFIG + line)


def test_weighted_probes_parse(tmp_path):
    (fused,) = load(
        tmp_path,
        """
        [mmp]
        version = 1

        [mmp.probes]
        probe_a = {monitor_id = "mon_a", version = 1}
        probe_b = {monitor_id = "mon_b", version = 1}

        [mmp.monitors.fused]
        return_when = "on_request"
        event_threshold = -0.25

        [mmp.monitors.fused.config]
        probes = {probe_a = 0.5, probe_b = 0.5}
        """,
    ).monitors
    assert fused.columns == (("probe_a", 0.5), ("probe_b", 0.5))
    assert fused.event_threshold == -0.25


@pytest.mark.parametrize(
    "engine",
    [
        pytest.param('probe = "a"\nprobes = {a = 1.0}', id="probe and probes"),
        pytest.param("probes = 1.0", id="probes not a table"),
        pytest.param("", id="neither"),
    ],
)
def test_a_monitor_config_names_exactly_one_of_probe_and_probes(tmp_path, engine):
    with pytest.raises(ValueError):
        load(
            tmp_path,
            '[mmp]\nversion = 1\n[mmp.monitors.m]\nreturn_when = "always"\n'
            f"event_threshold = 0.5\n[mmp.monitors.m.config]\n{engine}\n",
        )


def test_read_end_parses_from_toml(tmp_path):
    (config,) = load(
        tmp_path,
        ON_REQUEST_CONFIG + 'read = "end"\n',
    ).monitors
    assert config.read == "end"
    assert monitor().read == "every_token"


@pytest.mark.parametrize(
    "fields",
    [
        {"return_when": "never"},
        {"event_threshold": float("nan")},
        {"event_threshold": float("inf")},
        {"probes": (("a", 0.5),)},
        {"probe": None, "probes": ()},
        {"on": "nowhere"},
        {"read": "last"},
        {"read": "end", "on": "both"},
        {"repeat": "sometimes"},
    ],
)
def test_invalid_monitors_fail(fields):
    base = {"name": "harm", "return_when": "on_request", "event_threshold": 1.5, "probe": "harm"}
    with pytest.raises(ValueError):
        MonitorConfig(**(base | fields))


def test_capabilities_payload(tmp_path):
    cfg = load(tmp_path, ON_REQUEST_CONFIG)
    assert capabilities_payload(cfg) == {"version": MMP_VERSION, "monitors": ["harm"]}
    assert capabilities_payload(MmpConfig(monitors=None)) == {"version": MMP_VERSION, "monitors": []}
    assert capabilities_payload(None) == {"version": MMP_VERSION, "monitors": []}


ALWAYS = MonitorConfig("always", "always", 1.5, probe="harm")
ON_REQUEST = monitor("on_request")


def test_selection_runs_always_on_monitors_and_the_named_ones():
    deployed = (ALWAYS, ON_REQUEST)
    assert select_monitors(deployed, None) == (ALWAYS,)
    assert select_monitors((ON_REQUEST,), None) is None
    assert select_monitors(None, None) is None
    assert select_monitors((ON_REQUEST,), []) == ()
    assert select_monitors(deployed, ["on_request"]) == (ALWAYS, ON_REQUEST)
    with pytest.raises(ValueError, match="unknown monitors"):
        select_monitors(deployed, ["missing"])
    with pytest.raises(ValueError, match="none are deployed"):
        select_monitors(None, [])


def test_needs_prompt_scores():
    output_only = (monitor("out", on="output"),)
    prompt_only = (monitor("p", on="prompt"),)
    both = (monitor("b", on="both"),)
    assert not needs_prompt_scores(output_only, return_probe_scores=False)
    assert needs_prompt_scores(output_only, return_probe_scores=True)
    assert needs_prompt_scores(prompt_only, return_probe_scores=False)
    assert needs_prompt_scores(both, return_probe_scores=False)
    assert not needs_prompt_scores((), return_probe_scores=False)
    assert needs_prompt_scores((), return_probe_scores=True)


def test_choice_monitor_streaming_deltas_and_wire_order():
    """Three streaming segments: 1 token (0 rows), 2 tokens (2 rows), 1 final token (1 row)."""
    choice = ChoiceMonitor((monitor(),), PROBES, prompt_rows=True, prompt_scores=True)
    prompt = logits(-2.0, -0.5)["harm"]
    rows = logits(2.5, -1.0, 1.8)["harm"]

    role0, seg0 = _step(choice, 1, {"harm": []}, prompt={"harm": prompt})
    assert role0 == {
        "probes": PROBES_WIRE,
        "prompt_token_count": 2,
        "scores": {"harm": {"first_position": 0, "values": prompt}},
    }
    assert list(role0) == ["probes", "prompt_token_count", "scores"]
    assert list(role0["probes"][0]) == ["name", "monitor_id", "version"]
    assert seg0 == {}

    role1, seg1 = _step(choice, 2, {"harm": rows[:2]})
    assert role1 is None
    assert list(seg1) == ["events", "scores"]
    assert seg1["events"]["harm"] == pytest.approx(2.5)
    assert seg1["scores"] == {"harm": {"first_position": 2, "values": rows[:2]}}

    role2, seg2 = _step(choice, 1, {"harm": rows[2:]}, finished=True)
    assert role2 is None
    assert seg2["events"]["harm"] == pytest.approx(1.8)
    assert seg2["scores"] == {"harm": {"first_position": 4, "values": rows[2:]}}


def test_choice_monitor_prompt_scores_off_wire_unless_requested():
    choice = ChoiceMonitor((monitor(),), PROBES, prompt_rows=False, prompt_scores=False)
    role0, seg0 = _step(choice, 1, {"harm": []})
    assert role0 == {"probes": PROBES_WIRE, "prompt_token_count": 2}
    assert seg0 == {}

    rows = logits(2.5, -1.0)["harm"]
    role1, seg1 = _step(choice, 2, {"harm": rows}, finished=True)
    assert role1 is None
    assert seg1["scores"] == {"harm": {"first_position": 2, "values": rows}}
    assert seg1["events"]["harm"] == pytest.approx(2.5)


def test_choice_monitor_prompt_monitor_events_on_role_without_prompt_scores():
    choice = ChoiceMonitor(
        (monitor("prompt_harm", on="prompt"),), PROBES, prompt_rows=True, prompt_scores=False
    )
    role0, seg0 = _step(choice, 1, {"harm": []}, prompt=logits(1.8, -1.0), finished=True)
    assert "scores" not in role0
    assert role0["probes"] == PROBES_WIRE
    assert role0["prompt_token_count"] == 2
    assert role0["events"]["prompt_harm"] == pytest.approx(1.8)
    assert seg0 == {}


@pytest.mark.parametrize("prompt_scores", [True, False])
def test_choice_monitor_delayed_prompt_rows_join_first_complete_segment(prompt_scores: bool):
    """When prompt rows arrive across steps, they emit on the first step that completes them."""
    mon = monitor("harm", on="both", threshold=1.5)
    prompt = logits(1.7, -0.5)["harm"]
    rows = logits(2.5, -1.0, 1.8)["harm"]
    choice = ChoiceMonitor((mon,), PROBES, prompt_rows=True, prompt_scores=prompt_scores)

    role0, seg0 = _step(choice, 1, {"harm": []}, prompt={"harm": prompt[:1]})
    assert role0 == {} and seg0 == {}

    role1, seg1 = _step(choice, 2, {"harm": rows[:2]}, prompt={"harm": prompt[1:]})
    assert role1 is None
    assert seg1["probes"] == PROBES_WIRE
    assert seg1["prompt_token_count"] == 2
    assert seg1["events"]["harm"] == pytest.approx(2.5)
    expected_scores = (prompt + rows[:2]) if prompt_scores else rows[:2]
    assert seg1["scores"] == {
        "harm": {"first_position": 0 if prompt_scores else 2, "values": expected_scores}
    }

    role2, seg2 = _step(choice, 1, {"harm": rows[2:]}, finished=True)
    assert role2 is None
    assert "probes" not in seg2
    assert seg2["events"]["harm"] == pytest.approx(1.8)
    assert seg2["scores"] == {"harm": {"first_position": 4, "values": rows[2:]}}


def test_choice_monitor_extra_rows_wait_for_future_tokens():
    """Rows arriving ahead of completion token count wait for the step holding those tokens."""
    rows = logits(2.5, -1.0, 1.8, 0.5)["harm"]
    choice = ChoiceMonitor((monitor(),), PROBES, prompt_rows=False, prompt_scores=False)
    _step(choice, 1, {"harm": []})
    _, seg1 = _step(choice, 2, {"harm": rows})  # 4 rows for 3 tokens so far -> cap at 3
    assert seg1["scores"] == {"harm": {"first_position": 2, "values": rows[:3]}}
    _, seg2 = _step(choice, 1, {"harm": []}, finished=True)  # 4th token arrives -> releases 4th row
    assert seg2["scores"] == {"harm": {"first_position": 5, "values": rows[3:]}}


def test_choice_monitor_repeat_once_and_raw_logit_thresholds():
    choice = ChoiceMonitor(
        (
            monitor("always_hi", 2.0, repeat="always"),
            monitor("once_hi", 2.0, repeat="once"),
            monitor("neg_thresh", -3.5, repeat="always"),
        ),
        PROBES,
        prompt_rows=False,
        prompt_scores=False,
    )
    # Exact equality (2.0 == 2.0) fires both high monitors and neg_thresh.
    _, seg0 = _step(choice, 1, {"harm": [2.0]}, prompt_tokens=1)
    assert seg0["events"] == {"always_hi": 2.0, "once_hi": 2.0, "neg_thresh": 2.0}
    # Large > 1.0 raw logit is reported directly (no sigmoid).
    _, seg1 = _step(choice, 1, {"harm": [2000.0]}, prompt_tokens=1)
    assert seg1["events"] == {"always_hi": 2000.0, "neg_thresh": 2000.0}
    # Negative raw logit above negative threshold fires only neg_thresh.
    _, seg2 = _step(choice, 1, {"harm": [-3.5]}, prompt_tokens=1)
    assert seg2["events"] == {"neg_thresh": -3.5}
    _, seg3 = _step(choice, 1, {"harm": [-2000.0]}, prompt_tokens=1, finished=True)
    assert "events" not in seg3


def test_choice_monitor_read_end_and_abort():
    end_mon = monitor("harm_end", threshold=1.5, read="end")
    choice = ChoiceMonitor((end_mon,), PROBES, prompt_rows=False, prompt_scores=False)
    _, seg0 = _step(choice, 2, logits(2.5, -1.0))
    assert "events" not in seg0
    _, seg1 = _step(choice, 2, {"harm": [1.8, None]}, finished=True)
    assert seg1["events"]["harm_end"] == pytest.approx(1.8)

    # Mid-turn spike that falls below threshold by end does not fire
    quiet = ChoiceMonitor((end_mon,), PROBES, prompt_rows=False, prompt_scores=False)
    _, seg = _step(quiet, 3, logits(2.5, -1.0, 0.5), finished=True)
    assert "events" not in seg

    # Aborted response never triggers read="end" and tolerates incomplete prompt/output rows
    aborted = ChoiceMonitor((end_mon,), PROBES, prompt_rows=True, prompt_scores=True)
    role, seg = _step(
        aborted, 5, logits(2.5), prompt=logits(-1.0), prompt_tokens=4, finished=True, aborted=True
    )
    assert role is not None
    assert "events" not in role and "events" not in seg


def test_choice_monitor_coverage_and_validation_errors():
    choice = ChoiceMonitor((monitor(),), PROBES, prompt_rows=False, prompt_scores=False)
    with pytest.raises(ValueError, match="probe score coverage mismatch"):
        _step(choice, 3, {"harm": [0.0]})

    choice_p = ChoiceMonitor((monitor(),), PROBES, prompt_rows=True, prompt_scores=True)
    with pytest.raises(ValueError, match="whole prompt"):
        _step(choice_p, 1, {"harm": []}, prompt=logits(-1.0), finished=True)

    choice_extra = ChoiceMonitor((monitor(),), PROBES, prompt_rows=True, prompt_scores=True)
    with pytest.raises(ValueError, match="whole prompt"):
        _step(choice_extra, 1, {"harm": []}, prompt=logits(-1.0, -0.5, 0.0))

    fused = MonitorConfig("combined", "on_request", 0.0, probes=(("a", 0.5), ("b", 0.5)))
    probes2 = (PlatformProbe("a", "m_a", 1), PlatformProbe("b", "m_b", 1))
    choice2 = ChoiceMonitor((fused,), probes2, prompt_rows=False, prompt_scores=False)
    with pytest.raises(ValueError, match="unequal lengths"):
        _step(choice2, 2, {"a": [1.0, 2.0], "b": [1.0]}, prompt_tokens=1)

    with pytest.raises(ValueError, match="prompt_rows=True"):
        ChoiceMonitor((monitor(),), PROBES, prompt_rows=False, prompt_scores=True)

    with pytest.raises(ValueError, match="non-negative"):
        _step(choice, -1)


def test_choice_monitor_sparse_and_weighted_monitors():
    fused = MonitorConfig("combined", "on_request", 0.0, probes=(("a", 0.5), ("b", 0.5)))
    probes2 = (PlatformProbe("a", "m_a", 1), PlatformProbe("b", "m_b", 1))
    choice = ChoiceMonitor((fused,), probes2, prompt_rows=False, prompt_scores=False)
    _, seg0 = _step(choice, 2, {"a": [100.0, None], "b": [None, 100.0]}, prompt_tokens=1)
    assert "events" not in seg0
    _, seg1 = _step(choice, 2, {"a": [None, 2.0], "b": [3.0, 4.0]}, prompt_tokens=1, finished=True)
    assert seg1["events"] == {"combined": 3.0}


def test_choice_monitor_empty_monitors_and_probes():
    choice = ChoiceMonitor((), (), prompt_rows=False, prompt_scores=False)
    role0, seg0 = _step(choice, 2, prompt_tokens=3)
    assert role0 == {"probes": [], "prompt_token_count": 3} and seg0 == {}
    role1, seg1 = _step(choice, 2, prompt_tokens=3, finished=True)
    assert role1 is None and seg1 == {}


def test_non_stream_monitoring_cases():
    prompt = logits(-2.0, -0.5)["harm"]
    rows = logits(2.5, -1.0, 1.8)["harm"]

    with_prompt = non_stream_monitoring(
        (monitor(),),
        PROBES,
        prompt_rows=True,
        prompt_scores=True,
        probe_scores={"harm": rows},
        prompt_probe_scores={"harm": prompt},
        prompt_tokens=2,
    )
    assert with_prompt["probes"] == PROBES_WIRE
    assert with_prompt["prompt_token_count"] == 2
    assert with_prompt["events"]["harm"] == pytest.approx(2.5)
    assert with_prompt["scores"] == {"harm": {"first_position": 0, "values": prompt + rows}}

    output_only = non_stream_monitoring(
        (monitor(),),
        PROBES,
        prompt_rows=False,
        prompt_scores=False,
        probe_scores={"harm": rows},
        prompt_probe_scores=None,
        prompt_tokens=2,
    )
    assert output_only["scores"] == {"harm": {"first_position": 2, "values": rows}}
    assert output_only["events"]["harm"] == pytest.approx(2.5)

    # read="end" fires on normal finish, does not fire on abort
    end_mon = monitor("harm_end", threshold=1.5, read="end")
    finished_res = non_stream_monitoring(
        (end_mon,),
        PROBES,
        prompt_rows=False,
        prompt_scores=False,
        probe_scores={"harm": rows},
        prompt_probe_scores=None,
        prompt_tokens=2,
    )
    assert finished_res["events"]["harm_end"] == pytest.approx(1.8)
    aborted_res = non_stream_monitoring(
        (end_mon,),
        PROBES,
        prompt_rows=False,
        prompt_scores=False,
        probe_scores={"harm": rows},
        prompt_probe_scores=None,
        prompt_tokens=2,
        aborted=True,
    )
    assert "events" not in aborted_res

    with pytest.raises(ValueError, match="whole prompt"):
        non_stream_monitoring(
            (monitor(on="prompt"),),
            PROBES,
            prompt_rows=True,
            prompt_scores=False,
            probe_scores={"harm": rows},
            prompt_probe_scores=logits(-1.0),
            prompt_tokens=2,
        )

    # repeat="once" vs "always" across prompt + output
    for repeat, expected_val in (("once", 1.7), ("always", 3.2)):
        mon = monitor("both_mon", threshold=1.5, on="both", repeat=repeat)
        res = non_stream_monitoring(
            (mon,),
            PROBES,
            prompt_rows=True,
            prompt_scores=False,
            probe_scores=logits(3.2),
            prompt_probe_scores=logits(1.7, -1.0),
            prompt_tokens=2,
        )
        assert res["events"]["both_mon"] == pytest.approx(expected_val)


def test_unscored_tail_piecewise_and_multibyte_decoding():
    pieces = {
        1: b"one",
        2: b" two",
        3: b" three",
        4: b" four",
        5: b"\xe2\x82",  # first 2 bytes of U+20AC (€)
        6: b"\xac",  # final byte of U+20AC (€)
        7: b"",  # empty/special token
    }

    def decode(ids):
        return b"".join(pieces[i] for i in ids).decode("utf-8", errors="replace")

    assert unscored_tail(" two three", [2, 3], decode) == len(" three")
    assert unscored_tail("one two three", [1, 2, 3], decode) == len(" three")
    assert unscored_tail(" three", [3], decode) == 0
    assert unscored_tail(" three", [], decode) == 0
    assert unscored_tail(" two", [2, 5], decode) == 0
    assert unscored_tail(" two\u20ac", [2, 5, 6], decode) == 0
    assert unscored_tail(" two", [2, 3], decode) == 0
    assert unscored_tail(" two four", [2, 3], decode) == 0
    assert unscored_tail(" two", [2, 7], decode) == 0
    assert unscored_tail(" three", [7, 3], decode) == 0


def test_load_mmp_config_directory_missing_and_hf_specs(tmp_path: Path, monkeypatch):
    # Local directory shorthand resolves <dir>/mmp.toml
    (tmp_path / "mmp.toml").write_text(ON_REQUEST_CONFIG)
    assert load_mmp_config(tmp_path) == load_mmp_config(tmp_path / "mmp.toml")

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="mmp.toml"):
        load_mmp_config(empty_dir)

    # Missing local paths must raise FileNotFoundError and never hit HF
    calls: list[tuple[str, str, str | None]] = []

    def fake_download(*, repo_id: str, filename: str, revision: str | None = None) -> str:
        calls.append((repo_id, filename, revision))
        return str(tmp_path / "mmp.toml")

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=fake_download))

    for missing in (
        "/nonexistent/mmp.toml",
        "./missing.toml",
        "../missing_pack",
        "~/missing/mmp.toml",
        "missing.toml",
        "configs/mmp.toml",
    ):
        with pytest.raises(FileNotFoundError):
            load_mmp_config(missing)
    assert calls == []

    # HF repo specs resolve default mmp.toml or explicit subpath + revision
    for spec, expected in (
        ("Goodfire/Kimi-K3.1-monitors", ("Goodfire/Kimi-K3.1-monitors", "mmp.toml", None)),
        ("Goodfire/Kimi-K3.1-monitors@v2", ("Goodfire/Kimi-K3.1-monitors", "mmp.toml", "v2")),
        ("Goodfire/Kimi-K3.1-monitors:sub/custom.toml", ("Goodfire/Kimi-K3.1-monitors", "sub/custom.toml", None)),
        (
            "Goodfire/Kimi-K3.1-monitors@rev1:sub/custom.toml",
            ("Goodfire/Kimi-K3.1-monitors", "sub/custom.toml", "rev1"),
        ),
    ):
        calls.clear()
        cfg = load_mmp_config(spec)
        assert cfg == load_mmp_config(tmp_path / "mmp.toml")
        assert calls == [expected]


def test_can_reduce_prompt_max():
    p_always = MonitorConfig("p", "on_request", -1.0, probe="a", on="prompt")
    b_always = MonitorConfig("b", "on_request", -1.0, probe="a", on="both")
    o_only = MonitorConfig("o", "on_request", -1.0, probe="a", on="output")
    p_once = MonitorConfig("po", "on_request", -1.0, probe="a", on="prompt", repeat="once")
    p_weighted = MonitorConfig("pw", "on_request", -1.0, probes=(("a", 0.5), ("b", 0.5)), on="prompt")

    assert can_reduce_prompt_max([p_always, b_always, o_only], return_probe_scores=False) is True
    assert can_reduce_prompt_max([p_always], return_probe_scores=True) is False
    assert can_reduce_prompt_max([o_only], return_probe_scores=False) is False
    assert can_reduce_prompt_max([p_always, p_once], return_probe_scores=False) is False
    assert can_reduce_prompt_max([p_always, p_weighted], return_probe_scores=False) is False


def test_numpy_array_and_prompt_reduced_match_dict_path():
    np = pytest.importorskip("numpy")

    names = ("a", "b", "c")
    probes = (PlatformProbe("a", "m/a", 1), PlatformProbe("b", "m/b", 1), PlatformProbe("c", "m/c", 1))
    monitors = (
        MonitorConfig("ma", "on_request", -2.0, probe="a", on="both"),
        MonitorConfig("mb_once", "on_request", 0.5, probe="b", on="output", repeat="once"),
        MonitorConfig("mc_end", "on_request", -1.0, probe="c", on="output", read="end"),
        MonitorConfig("mw", "on_request", 0.2, probes=(("a", 0.5), ("b", 0.5)), on="output"),
        MonitorConfig("mp_nan", "on_request", -10.0, probe="c", on="prompt"),
    )
    nan = float("nan")
    p_arr = np.array([[nan, -5.0, nan], [-1.5, 0.2, nan], [-3.0, nan, nan]], dtype=np.float32)
    o_arr = np.array(
        [[nan, 0.6, -2.5], [1.0, 2.0, -0.5], [-4.0, 3.0, nan], [-0.5, 1.0, -0.8]],
        dtype=np.float32,
    )
    to_dict = lambda a: {n: [None if v != v else v for v in a[:, i].tolist()] for i, n in enumerate(names)}
    p_dict, o_dict = to_dict(p_arr), to_dict(o_arr)

    # 1. Non-streaming: dict vs full ndarray vs prompt_reduced [1, P] ndarray
    want_ns = non_stream_monitoring(
        monitors, probes, prompt_rows=True, prompt_scores=False,
        probe_scores=o_dict, prompt_probe_scores=p_dict, prompt_tokens=3,
    )
    got_arr_ns = non_stream_monitoring(
        monitors, probes, prompt_rows=True, prompt_scores=False,
        probe_scores=o_arr, prompt_probe_scores=p_arr, prompt_tokens=3, probe_names=names,
    )
    assert got_arr_ns == want_ns

    # Masked max [1, P] matches full prompt rows when can_reduce_prompt_max is True
    assert can_reduce_prompt_max(monitors, return_probe_scores=False) is True
    finite = np.isfinite(p_arr)
    p_max = np.where(finite.any(axis=0, keepdims=True), np.where(finite, p_arr, -np.inf).max(axis=0, keepdims=True), np.nan)
    got_red_ns = non_stream_monitoring(
        monitors, probes, prompt_rows=True, prompt_scores=False,
        probe_scores=o_arr, prompt_probe_scores=p_max, prompt_tokens=3,
        probe_names=names, prompt_reduced=True,
    )
    assert got_red_ns == want_ns

    # Non-streaming with prompt_scores=True
    want_ps = non_stream_monitoring(
        monitors, probes, prompt_rows=True, prompt_scores=True,
        probe_scores=o_dict, prompt_probe_scores=p_dict, prompt_tokens=3,
    )
    got_ps = non_stream_monitoring(
        monitors, probes, prompt_rows=True, prompt_scores=True,
        probe_scores=o_arr, prompt_probe_scores=p_arr, prompt_tokens=3, probe_names=names,
    )
    assert got_ps == want_ps

    # 2. Streaming ChoiceMonitor: dict vs full ndarray vs prompt_reduced [1, P]
    cm_dict = ChoiceMonitor(monitors, probes, prompt_rows=True, prompt_scores=False)
    cm_arr = ChoiceMonitor(monitors, probes, prompt_rows=True, prompt_scores=False, probe_names=names)
    cm_red = ChoiceMonitor(
        monitors, probes, prompt_rows=True, prompt_scores=False, probe_names=names, prompt_reduced=True
    )
    # Step 0: late prompt (None), 1 token (0 output rows)
    # Step 1: prompt arrives + 2 new tokens (2 output rows)
    # Step 2: 2 new tokens (2 output rows), finished=True
    steps = [
        (1, o_arr[:0], None, False),
        (2, o_arr[:2], p_arr, False),
        (2, o_arr[2:], None, True),
    ]
    for new_toks, o_seg, p_seg, fin in steps:
        r_d = cm_dict.step(
            new_tokens=new_toks,
            probe_scores=to_dict(o_seg),
            prompt_probe_scores=to_dict(p_seg) if p_seg is not None else None,
            prompt_tokens=3,
            finished=fin,
        )
        r_a = cm_arr.step(
            new_tokens=new_toks, probe_scores=o_seg, prompt_probe_scores=p_seg, prompt_tokens=3, finished=fin
        )
        r_r = cm_red.step(
            new_tokens=new_toks,
            probe_scores=o_seg,
            prompt_probe_scores=p_max if p_seg is not None else None,
            prompt_tokens=3,
            finished=fin,
        )
        assert r_a == r_d
        assert r_r == r_d

    # Validation checks
    with pytest.raises(ValueError, match="prompt_reduced=True cannot be combined"):
        ChoiceMonitor(monitors, probes, prompt_rows=True, prompt_scores=True, prompt_reduced=True)
    with pytest.raises(ValueError, match="probe_names must be provided"):
        non_stream_monitoring(
            monitors, probes, prompt_rows=False, prompt_scores=False,
            probe_scores=o_arr, prompt_probe_scores=None, prompt_tokens=3,
        )
