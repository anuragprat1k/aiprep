"""
Tests for Exercise 22: Pipeline Parallelism
"""

import os
import sys

import pytest

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from tests.conftest import _import_exercise

_mod = _import_exercise("22_pipeline_parallelism")
assign_layers_to_stages = _mod.assign_layers_to_stages
gpipe_bubble_fraction = _mod.gpipe_bubble_fraction
gpipe_clock_cycles = _mod.gpipe_clock_cycles
gpipe_schedule = _mod.gpipe_schedule
peak_pipeline_activations = _mod.peak_pipeline_activations


# ============================================================================
# assign_layers_to_stages
# ============================================================================


class TestAssignLayersToStages:
    def test_even_split(self):
        """Layers split evenly: 8 layers across 4 stages → 2 each."""
        result = assign_layers_to_stages(8, 4)
        assert result == [[0, 1], [2, 3], [4, 5], [6, 7]]

    def test_uneven_split_remainder_first(self):
        """Remainder layers go to the first stages."""
        result = assign_layers_to_stages(10, 4)
        assert result == [[0, 1, 2], [3, 4, 5], [6, 7], [8, 9]]

    def test_single_stage(self):
        """All layers in one stage."""
        result = assign_layers_to_stages(6, 1)
        assert result == [[0, 1, 2, 3, 4, 5]]

    def test_one_layer_per_stage(self):
        """Perfect 1:1 mapping."""
        result = assign_layers_to_stages(4, 4)
        assert result == [[0], [1], [2], [3]]

    def test_all_layers_covered(self):
        """Every layer index in [0, num_layers) appears exactly once."""
        result = assign_layers_to_stages(13, 5)
        all_layers = [l for stage in result for l in stage]
        assert sorted(all_layers) == list(range(13))

    def test_output_length_equals_num_stages(self):
        """Returns exactly num_stages sublists."""
        result = assign_layers_to_stages(12, 6)
        assert len(result) == 6

    def test_consecutive_within_stage(self):
        """Layer indices within each stage are consecutive."""
        result = assign_layers_to_stages(11, 4)
        for stage in result:
            assert stage == list(range(stage[0], stage[0] + len(stage)))

    def test_stages_non_empty(self):
        """Every stage has at least one layer when num_layers >= num_stages."""
        result = assign_layers_to_stages(8, 4)
        for stage in result:
            assert len(stage) >= 1


# ============================================================================
# gpipe_bubble_fraction
# ============================================================================


class TestGPipeBubbleFraction:
    def test_known_value(self):
        """4 stages, 4 microbatches → 3/(3+4) ≈ 0.4286."""
        frac = gpipe_bubble_fraction(4, 4)
        assert abs(frac - 3 / 7) < 1e-6

    def test_single_stage_no_bubble(self):
        """1 stage has no bubble regardless of microbatches."""
        assert gpipe_bubble_fraction(1, 10) == 0.0

    def test_large_m_approaches_zero(self):
        """With many microbatches the bubble becomes negligible."""
        frac = gpipe_bubble_fraction(8, 1000)
        assert frac < 0.01

    def test_increases_with_more_stages(self):
        """More stages → larger bubble for the same M."""
        m = 4
        assert gpipe_bubble_fraction(2, m) < gpipe_bubble_fraction(4, m)

    def test_decreases_with_more_microbatches(self):
        """More microbatches → smaller bubble for the same P."""
        p = 4
        assert gpipe_bubble_fraction(p, 8) < gpipe_bubble_fraction(p, 4)

    def test_in_range(self):
        """Bubble fraction is always in [0, 1)."""
        for p in range(1, 6):
            for m in range(1, 10):
                frac = gpipe_bubble_fraction(p, m)
                assert 0.0 <= frac < 1.0

    def test_four_stages_sixteen_microbatches(self):
        """3/(3+16) ≈ 0.158."""
        frac = gpipe_bubble_fraction(4, 16)
        assert abs(frac - 3 / 19) < 1e-6


# ============================================================================
# gpipe_clock_cycles
# ============================================================================


class TestGPipeClockCycles:
    def test_known_value(self):
        """4 stages, 4 microbatches → 2*(4+4-1) = 14."""
        assert gpipe_clock_cycles(4, 4) == 14

    def test_single_stage(self):
        """1 stage, M microbatches → 2*M cycles."""
        assert gpipe_clock_cycles(1, 8) == 16

    def test_single_microbatch(self):
        """P stages, 1 microbatch → 2*P cycles."""
        assert gpipe_clock_cycles(4, 1) == 8

    def test_increases_with_stages(self):
        """More stages → more total cycles."""
        assert gpipe_clock_cycles(8, 4) > gpipe_clock_cycles(4, 4)

    def test_increases_with_microbatches(self):
        """More microbatches → more total cycles."""
        assert gpipe_clock_cycles(4, 8) > gpipe_clock_cycles(4, 4)


# ============================================================================
# gpipe_schedule
# ============================================================================


class TestGPipeSchedule:
    def test_total_length(self):
        """Schedule has exactly 2 * P * M entries."""
        sched = gpipe_schedule(3, 4)
        assert len(sched) == 2 * 3 * 4

    def test_each_work_unit_present(self):
        """Every (stage, microbatch, phase) appears exactly once."""
        P, M = 3, 4
        sched = gpipe_schedule(P, M)
        for phase in ("F", "B"):
            for s in range(P):
                for m in range(M):
                    assert (s, m, phase) in sched, f"Missing ({s}, {m}, {phase!r})"

    def test_forward_before_backward(self):
        """All forward entries precede all backward entries."""
        sched = gpipe_schedule(3, 4)
        phases = [p for (_, _, p) in sched]
        first_b = phases.index("B")
        assert all(p == "F" for p in phases[:first_b])

    def test_backward_stage_order_reversed(self):
        """Within each microbatch's backward pass, stages go from P-1 down to 0."""
        P, M = 4, 2
        sched = gpipe_schedule(P, M)
        back_entries = [(s, m) for (s, m, ph) in sched if ph == "B"]
        # Group by microbatch
        for m in range(M):
            stages = [s for (s, mb) in back_entries if mb == m]
            assert stages == list(range(P - 1, -1, -1)), (
                f"Microbatch {m} backward stages not reversed: {stages}"
            )

    def test_all_tuples_three_elements(self):
        """Every tuple is (stage_id, microbatch_id, phase_str)."""
        for entry in gpipe_schedule(2, 3):
            assert len(entry) == 3
            s, m, ph = entry
            assert isinstance(s, int)
            assert isinstance(m, int)
            assert ph in ("F", "B")

    def test_single_stage_single_microbatch(self):
        """Minimal case: 1 stage, 1 microbatch → [(0,0,'F'), (0,0,'B')]."""
        sched = gpipe_schedule(1, 1)
        assert sched == [(0, 0, "F"), (0, 0, "B")]


# ============================================================================
# peak_pipeline_activations
# ============================================================================


class TestPeakPipelineActivations:
    def test_basic(self):
        """Peak activations = M * bytes_per_microbatch."""
        result = peak_pipeline_activations(4, 8, 1024 * 1024)
        assert result == 8 * 1024 * 1024

    def test_single_microbatch(self):
        """With M=1, peak equals bytes_per_microbatch."""
        assert peak_pipeline_activations(4, 1, 512) == 512

    def test_scales_linearly_with_microbatches(self):
        """Doubling M doubles peak activation memory."""
        base = peak_pipeline_activations(4, 4, 1000)
        doubled = peak_pipeline_activations(4, 8, 1000)
        assert doubled == 2 * base

    def test_independent_of_num_stages(self):
        """GPipe peak activation does not depend on number of stages."""
        a = peak_pipeline_activations(2, 8, 1000)
        b = peak_pipeline_activations(8, 8, 1000)
        assert a == b
