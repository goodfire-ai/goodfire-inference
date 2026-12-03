# SPDX-License-Identifier: Apache-2.0
"""Tests for O(T) inline checkpoints, batched ProbeSets, fold_lengths + checkpoints,
skip-sentinel checkpoint rows, CPU width parity, and warm_up."""

from __future__ import annotations

import unittest

import torch
from _helpers import (
    DEVICE,
    cov_checkpoint,
    meanmax_checkpoint,
    pack_sequences,
    pattern_ids,
    wrap_probe_file,
)

from goodfire_inference import (
    Probe,
    ProbeSet,
    probe_fold_continual_prefill,
    probe_fold_decode,
    probe_fold_prefill,
    probe_fwd_continual_prefill,
    probe_fwd_decode,
    probe_fwd_prefill,
    score_linear_probe,
    warm_up,
)
from goodfire_inference.api import _MeanMax, _probe_set_widths

HIDDEN = 32
OPENING = (20, 21, 22)
CLOSING = (23, 24)
SPANS_DICT = {"opening": list(OPENING), "closing": list(CLOSING)}
PIECES = (OPENING, CLOSING)
TOL = dict(atol=1e-4, rtol=1e-4)


def _pattern_ids(n: int, gen: torch.Generator) -> torch.Tensor:
    return pattern_ids(n, gen, PIECES, vocab=15, splice_prob=0.24)


def _cov_probe(seed: int, *, d: int = 16, shared: bool = False, opening=OPENING, closing=CLOSING) -> Probe:
    ckpt = cov_checkpoint(
        d=d, hidden=HIDDEN, shared=shared, opening=opening, closing=closing, seed=seed
    )
    return Probe.from_checkpoint(ckpt, DEVICE)


def _linear_probe(agg, out: int, g: torch.Generator) -> Probe:
    return Probe(
        (torch.randn(out, HIDDEN, generator=g) * 0.2).to(DEVICE),
        (torch.randn(out, generator=g) * 0.1).to(DEVICE),
        agg,
    )


def _mixed_all_families_members(seed: int = 77) -> list[Probe]:
    g = torch.Generator().manual_seed(seed)
    return [
        _linear_probe(_MeanMax(1), 1, g),
        _linear_probe(_MeanMax(4), 2, g),
        _linear_probe(_MeanMax(5), 2, g),
        _linear_probe(_MeanMax(4, (OPENING, CLOSING)), 2, g),
        _linear_probe(_MeanMax(16, (OPENING, CLOSING)), 2, g),
        _cov_probe(401, d=16, shared=False),
        _cov_probe(402, d=16, shared=False),
        _cov_probe(403, d=16, shared=True),
    ]


class BatchedCovarianceTest(unittest.TestCase):
    def test_ten_covariance_probes_batch_into_one_launch_and_match_members(self):
        members = [_cov_probe(100 + i, d=16, shared=False) for i in range(10)]
        probe_set = ProbeSet(members)

        g = torch.Generator().manual_seed(7)
        lengths = (17, 0, 53, 29)
        xs = [torch.randn(n, HIDDEN, generator=g) for n in lengths]
        ids = [_pattern_ids(n, g) for n in lengths]
        hidden, pids, cu = pack_sequences(xs, ids)
        inter = score_linear_probe(hidden, probe_set.weight, probe_set.bias)
        ckpt_rows = torch.tensor([45, 0, 16, 45, 70, 98], dtype=torch.int64, device=DEVICE)

        set_scores, set_state, set_ckpts = probe_fold_prefill(
            probe_set, inter, pids, cu, checkpoint_rows=ckpt_rows
        )
        offset = 0
        for i, m in enumerate(members):
            m_inter = inter[:, offset : offset + m.intermediate_width].contiguous()
            offset += m.intermediate_width
            m_scores, _, m_ckpts = probe_fold_prefill(
                m, m_inter, pids, cu, checkpoint_rows=ckpt_rows
            )
            torch.testing.assert_close(set_scores[:, i : i + 1], m_scores, equal_nan=True, **TOL)
            rest_xs = [
                torch.randn(12, HIDDEN, generator=torch.Generator().manual_seed(500 + r))
                for r in range(len(ckpt_rows))
            ]
            rest_ids = [
                _pattern_ids(12, torch.Generator().manual_seed(600 + r))
                for r in range(len(ckpt_rows))
            ]
            rh, rids, rcu = pack_sequences(rest_xs, rest_ids)
            r_inter = score_linear_probe(rh, probe_set.weight, probe_set.bias)
            sr, _, _ = probe_fold_continual_prefill(probe_set, r_inter, rids, rcu, set_ckpts)
            m_r_inter = r_inter[:, (offset - m.intermediate_width) : offset].contiguous()
            mr, _, _ = probe_fold_continual_prefill(m, m_r_inter, rids, rcu, m_ckpts)
            torch.testing.assert_close(sr[:, i : i + 1], mr, equal_nan=True, **TOL)

        # Verify fold_lengths + checkpoints parity
        v_xs = [torch.randn(8, HIDDEN, generator=g) for _ in lengths]
        v_ids = [_pattern_ids(8, g) for _ in lengths]
        vh, vids, vcu = pack_sequences(v_xs, v_ids)
        v_inter = score_linear_probe(vh, probe_set.weight, probe_set.bias)
        fl = torch.tensor([6, 0, 5, 8], dtype=torch.int64, device=DEVICE)
        v_ckpts = torch.tensor([3, 18, 25], dtype=torch.int64, device=DEVICE)
        _, vst, vck = probe_fold_continual_prefill(
            probe_set, v_inter, vids, vcu, set_state, checkpoint_rows=v_ckpts, fold_lengths=fl
        )
        for k_idx, row in enumerate(v_ckpts.tolist()):
            req = int(torch.searchsorted(vcu[1:], row, right=True))
            through = torch.zeros(len(lengths), dtype=torch.int64, device=DEVICE)
            through[req] = row - int(vcu[req]) + 1
            _, want_st, _ = probe_fold_continual_prefill(
                probe_set, v_inter, vids, vcu, set_state, fold_lengths=through
            )
            step = torch.randn(1, HIDDEN, device=DEVICE)
            step_ids = torch.tensor([CLOSING[-1]], device=DEVICE)
            step_inter = score_linear_probe(step, probe_set.weight, probe_set.bias)
            got_d, _ = probe_fold_decode(
                probe_set, step_inter, step_ids, vck[k_idx : k_idx + 1].contiguous()
            )
            want_d, _ = probe_fold_decode(
                probe_set, step_inter, step_ids, want_st[req : req + 1].contiguous()
            )
            torch.testing.assert_close(got_d, want_d, equal_nan=True, **TOL)

        # Profile decode: exactly 1 kernel launch for all 10 covariance probes.
        step_inter = torch.randn(4, probe_set.intermediate_width, device=DEVICE)
        step_ids = torch.randint(0, 25, (4,), device=DEVICE)
        probe_fold_decode(probe_set, step_inter, step_ids, vst)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            probe_fold_decode(probe_set, step_inter, step_ids, vst)
            torch.cuda.synchronize()
        kernels = [
            e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA
        ]
        self.assertEqual(len(kernels), 1, kernels)

        torch.cuda.set_sync_debug_mode("error")
        try:
            probe_fold_prefill(probe_set, inter, pids, cu, checkpoint_rows=ckpt_rows)
            probe_fold_continual_prefill(
                probe_set, v_inter, vids, vcu, set_state, checkpoint_rows=v_ckpts, fold_lengths=fl
            )
            probe_fold_decode(probe_set, step_inter, step_ids, vst)
        finally:
            torch.cuda.set_sync_debug_mode("default")

    def test_covariance_probes_with_different_span_patterns_fold_independently(self):
        p_a1 = _cov_probe(201, d=16, shared=False)
        p_a2 = _cov_probe(202, d=16, shared=False)
        alt_open, alt_close = (11, 12), (13,)
        p_b = _cov_probe(203, d=16, shared=False, opening=alt_open, closing=alt_close)
        ps = ProbeSet([p_a1, p_b, p_a2])
        g = torch.Generator().manual_seed(204)
        xs = [torch.randn(30, HIDDEN, generator=g)]
        ids = [_pattern_ids(30, g)]
        ids[0][2:4] = torch.tensor(alt_open)
        ids[0][9:10] = torch.tensor(alt_close)
        h, pids, cu = pack_sequences(xs, ids)
        got_s, _, _ = probe_fwd_prefill(ps, h, pids, cu)
        for col, m in enumerate((p_a1, p_b, p_a2)):
            want_s, _, _ = probe_fwd_prefill(m, h, pids, cu)
            torch.testing.assert_close(got_s[:, col : col + 1], want_s, equal_nan=True, **TOL)


class CheckpointWithFoldLengthsAllFamiliesTest(unittest.TestCase):
    def _all_probes(self):
        g = torch.Generator().manual_seed(42)
        w = torch.randn(4, HIDDEN, generator=g).to(DEVICE) * 0.2
        b = torch.randn(4, generator=g).to(DEVICE) * 0.1
        return [
            ("meanmax_compiled", Probe(w, b, _MeanMax(8))),
            ("meanmax_any", Probe(w, b, _MeanMax(5))),
            ("meanmax_span", Probe(w, b, _MeanMax(5, (OPENING, CLOSING)))),
            ("meanmax_span_wide", Probe(w, b, _MeanMax(140, (OPENING, CLOSING)))),
            ("covariance", _cov_probe(77)),
        ]

    def test_checkpoints_and_fold_lengths_match_prefix_folds_across_all_families(self):
        for name, probe in self._all_probes():
            with self.subTest(family=name):
                g = torch.Generator().manual_seed(31)
                lengths = (12, 0, 25)
                xs = [torch.randn(n, HIDDEN, generator=g) for n in lengths]
                ids = [_pattern_ids(n, g) for n in lengths]
                hidden, pids, cu = pack_sequences(xs, ids)
                _, state, _ = probe_fwd_prefill(probe, hidden, pids, cu)

                xs2 = [torch.randn(n, HIDDEN, generator=g) for n in (10, 6, 18)]
                ids2 = [_pattern_ids(n, g) for n in (10, 6, 18)]
                h2, pids2, cu2 = pack_sequences(xs2, ids2)
                fl = torch.tensor([7, 0, 13], dtype=torch.int64, device=DEVICE)
                ck_rows = torch.tensor([22, 0, 6, 16, 28, 6], dtype=torch.int64, device=DEVICE)
                _, new_st, cks = probe_fwd_continual_prefill(
                    probe, h2, pids2, cu2, state, checkpoint_rows=ck_rows, fold_lengths=fl
                )
                _, want_st, _ = probe_fwd_continual_prefill(
                    probe, h2, pids2, cu2, state, fold_lengths=fl
                )
                tail_h = torch.randn(10, HIDDEN, generator=g).to(DEVICE)
                tail_ids = _pattern_ids(10, g).to(DEVICE)
                tail_cu = torch.tensor([0, 10], dtype=torch.int32, device=DEVICE)
                for req in range(3):
                    g_s, _, _ = probe_fwd_continual_prefill(
                        probe, tail_h, tail_ids, tail_cu, new_st[req : req + 1].contiguous()
                    )
                    w_s, _, _ = probe_fwd_continual_prefill(
                        probe, tail_h, tail_ids, tail_cu, want_st[req : req + 1].contiguous()
                    )
                    torch.testing.assert_close(g_s, w_s, equal_nan=True, **TOL)

                for idx, row in enumerate(ck_rows.tolist()):
                    req = int(torch.searchsorted(cu2[1:], row, right=True))
                    through = torch.zeros(3, dtype=torch.int64, device=DEVICE)
                    through[req] = row - int(cu2[req]) + 1
                    _, ref_st, _ = probe_fwd_continual_prefill(
                        probe, h2, pids2, cu2, state, fold_lengths=through
                    )
                    g_s, _, _ = probe_fwd_continual_prefill(
                        probe, tail_h, tail_ids, tail_cu, cks[idx : idx + 1].contiguous()
                    )
                    w_s, _, _ = probe_fwd_continual_prefill(
                        probe, tail_h, tail_ids, tail_cu, ref_st[req : req + 1].contiguous()
                    )
                    torch.testing.assert_close(g_s, w_s, equal_nan=True, **TOL)


class WarmUpTest(unittest.TestCase):
    def test_warm_up_and_fold_mixed_all_families_probe_set(self):
        members = _mixed_all_families_members(seed=77)
        probe_set = ProbeSet(members)
        warm_up(
            probe_set,
            max_prefill_tokens=128,
            max_decode_batch=4,
            verify=True,
            checkpoints=True,
            min_prefill_tokens=128,
        )
        g = torch.Generator().manual_seed(78)
        lengths = (19, 0, 31)
        xs = [torch.randn(n, HIDDEN, generator=g) for n in lengths]
        ids = [_pattern_ids(n, g) for n in lengths]
        h, pids, cu = pack_sequences(xs, ids)
        ck = torch.tensor([4, 18, 25, 49], dtype=torch.int64, device=DEVICE)
        fl = torch.tensor([15, 0, 27], dtype=torch.int64, device=DEVICE)
        st0 = probe_set.initial_state(len(lengths))

        # Every path runs cleanly without host synchronization after warm_up.
        inter = score_linear_probe(h, probe_set.weight, probe_set.bias)
        dec_h = torch.randn(len(lengths), HIDDEN, generator=g).to(DEVICE)
        dec_ids = _pattern_ids(len(lengths), g).to(DEVICE)
        dec_inter = score_linear_probe(dec_h, probe_set.weight, probe_set.bias)
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            probe_fold_continual_prefill(probe_set, inter, pids, cu, st0)
            probe_fold_continual_prefill(probe_set, inter, pids, cu, st0, checkpoint_rows=ck)
            got_s, got_st, got_ck = probe_fold_continual_prefill(
                probe_set, inter, pids, cu, st0, checkpoint_rows=ck, fold_lengths=fl
            )
            got_ds, _ = probe_fold_decode(probe_set, dec_inter, dec_ids, got_st)
        finally:
            torch.cuda.set_sync_debug_mode("default")

        # Batched mixed ProbeSet matches running each member probe individually across
        # prefill, resumed checkpoints, and decode.
        tail_h = torch.randn(12, HIDDEN, generator=g).to(DEVICE)
        tail_ids = _pattern_ids(12, g).to(DEVICE)
        tail_cu = torch.tensor([0, 12], dtype=torch.int32, device=DEVICE)
        col = 0
        for m in members:
            w = m.output_width
            want_s, want_st, want_ck = probe_fwd_continual_prefill(
                m, h, pids, cu, m.initial_state(len(lengths)), checkpoint_rows=ck, fold_lengths=fl
            )
            torch.testing.assert_close(got_s[:, col : col + w], want_s, equal_nan=True, **TOL)
            for idx in range(int(ck.numel())):
                g_t, _, _ = probe_fwd_continual_prefill(
                    probe_set, tail_h, tail_ids, tail_cu, got_ck[idx : idx + 1].contiguous()
                )
                w_t, _, _ = probe_fwd_continual_prefill(
                    m, tail_h, tail_ids, tail_cu, want_ck[idx : idx + 1].contiguous()
                )
                torch.testing.assert_close(g_t[:, col : col + w], w_t, equal_nan=True, **TOL)
            want_ds, _ = probe_fwd_decode(m, dec_h, dec_ids, want_st)
            torch.testing.assert_close(got_ds[:, col : col + w], want_ds, equal_nan=True, **TOL)
            col += w


class CpuProbeSetWidthsTest(unittest.TestCase):
    def test_probe_set_widths_matches_every_family_and_mix(self):
        all_ckpts = [
            meanmax_checkpoint(2, hidden=HIDDEN, window=4, bare=True, seed=1),
            meanmax_checkpoint(3, hidden=HIDDEN, window=4, bare=True, seed=2),
            meanmax_checkpoint(1, hidden=HIDDEN, window=1, bare=True, seed=3),
            meanmax_checkpoint(2, hidden=HIDDEN, window=5, bare=True, seed=4),
            meanmax_checkpoint(2, hidden=HIDDEN, window=4, opening=OPENING, closing=CLOSING, seed=5),
            meanmax_checkpoint(2, hidden=HIDDEN, window=140, opening=OPENING, closing=CLOSING, seed=6),
            cov_checkpoint(d=16, hidden=HIDDEN, shared=False, opening=OPENING, closing=CLOSING, seed=7),
            cov_checkpoint(d=16, hidden=HIDDEN, shared=False, opening=OPENING, closing=CLOSING, seed=8),
            cov_checkpoint(d=16, hidden=HIDDEN, shared=True, opening=OPENING, closing=CLOSING, seed=9),
            cov_checkpoint(d=16, hidden=HIDDEN, shared=False, opening=[20], closing=[23], seed=10),
        ]

        for idx, c in enumerate(all_ckpts):
            with self.subTest(single=idx, kind=c["aggregation"]["type"]):
                ps = ProbeSet([Probe.from_checkpoint(c, DEVICE)])
                self.assertEqual(_probe_set_widths([c]), (ps.output_width, ps.state_width))
                self.assertEqual(_probe_set_widths([wrap_probe_file(c)]), (ps.output_width, ps.state_width))

        full_ps = ProbeSet([Probe.from_checkpoint(c, DEVICE) for c in all_ckpts])
        self.assertEqual(_probe_set_widths(all_ckpts), (full_ps.output_width, full_ps.state_width))


class SkipSentinelCheckpointTest(unittest.TestCase):
    def test_negative_checkpoint_rows_are_skipped_without_sync(self):
        probe_set = ProbeSet(_mixed_all_families_members(seed=2026))
        g = torch.Generator().manual_seed(2027)
        xs = [torch.randn(n, HIDDEN, generator=g) for n in (12, 16, 10)]
        ids = [_pattern_ids(n, g) for n in (12, 16, 10)]
        h, pids, cu = pack_sequences(xs, ids)
        fl = torch.tensor([10, 14, 8], dtype=torch.int64, device=DEVICE)
        st0 = probe_set.initial_state(3)

        ref_s, _, _ = probe_fwd_continual_prefill(probe_set, h, pids, cu, st0, fold_lengths=fl)

        all_skip = torch.tensor([-1, -1, -1], dtype=torch.int64, device=DEVICE)
        inter = score_linear_probe(h, probe_set.weight, probe_set.bias)
        # Compile once before checking zero-sync
        probe_fold_continual_prefill(
            probe_set, inter, pids, cu, st0, checkpoint_rows=all_skip, fold_lengths=fl
        )
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            s_skip, _, ck_skip = probe_fold_continual_prefill(
                probe_set, inter, pids, cu, st0, checkpoint_rows=all_skip, fold_lengths=fl
            )
        finally:
            torch.cuda.set_sync_debug_mode("default")
        self.assertEqual(tuple(ck_skip.shape), (3, probe_set.state_width))
        torch.testing.assert_close(s_skip, ref_s, equal_nan=True, **TOL)

        # Mixed -1 and valid rows: valid entries match exact non-sentinel checkpoints
        mixed = torch.tensor([-1, 15, -1, 31], dtype=torch.int64, device=DEVICE)
        valid_only = torch.tensor([15, 31], dtype=torch.int64, device=DEVICE)
        _, _, ck_mixed = probe_fold_continual_prefill(
            probe_set, inter, pids, cu, st0, checkpoint_rows=mixed, fold_lengths=fl
        )
        _, _, ck_ref = probe_fold_continual_prefill(
            probe_set, inter, pids, cu, st0, checkpoint_rows=valid_only, fold_lengths=fl
        )
        tail_h = torch.randn(10, HIDDEN, generator=g).to(DEVICE)
        tail_ids = _pattern_ids(10, g).to(DEVICE)
        tail_cu = torch.tensor([0, 10], dtype=torch.int32, device=DEVICE)
        for mixed_idx, ref_idx in ((1, 0), (3, 1)):
            g_t, _, _ = probe_fwd_continual_prefill(
                probe_set, tail_h, tail_ids, tail_cu, ck_mixed[mixed_idx : mixed_idx + 1].contiguous()
            )
            w_t, _, _ = probe_fwd_continual_prefill(
                probe_set, tail_h, tail_ids, tail_cu, ck_ref[ref_idx : ref_idx + 1].contiguous()
            )
            torch.testing.assert_close(g_t, w_t, equal_nan=True, **TOL)

    def test_fused_span_meanmax_checkpoints_with_sentinels_and_fold_lengths(self):
        """Fused span mean-max (w=16) and w=1 handle opener-inside-span, -1 sentinels,
        fold_lengths, and checkpoints past fold_lengths via the public API."""
        g = torch.Generator().manual_seed(91)
        patterns = {"opening": [10, [11, 12], 13], "closing": [14, 15]}
        mm16_probe = Probe.from_checkpoint(
            {
                "weight": torch.randn(3, HIDDEN, generator=g),
                "bias": torch.randn(3, generator=g),
                "aggregation": {"type": "meanmax", "window": 16, "span_patterns": patterns},
            },
            DEVICE,
        )
        mm1_probe = Probe.from_checkpoint(
            {
                "weight": torch.randn(2, HIDDEN, generator=g),
                "bias": torch.randn(2, generator=g),
                "aggregation": {"type": "meanmax", "window": 1, "span_patterns": patterns},
            },
            DEVICE,
        )
        ps = ProbeSet([mm16_probe, mm1_probe, _cov_probe(92)])
        warm_up(ps, max_prefill_tokens=128, max_decode_batch=4, verify=True, checkpoints=True)

        lengths = (12, 0, 29, 7)
        total = sum(lengths)
        cu = torch.tensor([0, 12, 12, 41, 48], dtype=torch.int32, device=DEVICE)
        ids = torch.full((total,), 5, dtype=torch.int64, device=DEVICE)
        # Opener-inside-open-span in request 2 (rows 14..16 then 20..22 before closer 37..38)
        ids[1:4] = torch.tensor([10, 11, 13], device=DEVICE)
        ids[8:10] = torch.tensor([14, 15], device=DEVICE)
        ids[14:17] = torch.tensor([10, 12, 13], device=DEVICE)
        ids[20:23] = torch.tensor([10, 11, 13], device=DEVICE)
        ids[37:39] = torch.tensor([14, 15], device=DEVICE)
        ids[42:45] = torch.tensor([10, 12, 13], device=DEVICE)
        fl = torch.tensor([10, 0, 26, 5], dtype=torch.int64, device=DEVICE)
        # Includes -1 sentinels, rows inside fold_lengths, and row 38 past fold_lengths[2]
        ck = torch.tensor([-1, 2, 9, 15, 21, 38, 43, -1], dtype=torch.int64, device=DEVICE)

        tail_ids = torch.tensor([11, 13, 5, 5, 14, 15, 5, 5], dtype=torch.int64, device=DEVICE)
        tail_cu = torch.tensor([0, 8], dtype=torch.int32, device=DEVICE)
        for probe in (mm16_probe, mm1_probe):
            width = probe.intermediate_width
            inter = torch.randn(total, width, generator=g).to(DEVICE)
            tail_x = torch.randn(8, width, generator=g).to(DEVICE)
            st0 = probe.initial_state(len(lengths))
            _, _, got_ck = probe_fold_continual_prefill(
                probe, inter, ids, cu, st0, checkpoint_rows=ck, fold_lengths=fl
            )
            for idx in (1, 2, 3, 4, 5, 6):
                row = int(ck[idx])
                req = int(torch.searchsorted(cu[1:], row, right=True))
                through = torch.zeros(len(lengths), dtype=torch.int64, device=DEVICE)
                through[req] = row - int(cu[req]) + 1
                _, ref_st, _ = probe_fold_continual_prefill(
                    probe, inter, ids, cu, st0, fold_lengths=through
                )
                gs, _, _ = probe_fold_continual_prefill(
                    probe, tail_x, tail_ids, tail_cu, got_ck[idx : idx + 1].contiguous()
                )
                ws, _, _ = probe_fold_continual_prefill(
                    probe, tail_x, tail_ids, tail_cu, ref_st[req : req + 1].contiguous()
                )
                torch.testing.assert_close(gs, ws, equal_nan=True, **TOL)


if __name__ == "__main__":
    unittest.main()
