"""Verification suite for High Jump."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from olympics.core.athletics import ground_contacts
from olympics.core.recorder import ReplayRecorder
from olympics.core.runner import evaluate_event, run_attempt
from olympics.core.scoring import passes_event
from olympics.events.high_jump.baselines.naive_policy import NaivePolicy
from olympics.events.high_jump.baselines.null_policy import NullPolicy
from olympics.events.high_jump.baselines.reference_policy import ReferencePolicy
from olympics.events.high_jump.event import BAR_HEIGHT, POST_LANDING_SETTLE_S, HighJumpEvent
from olympics.sdk import AthletePolicy, G1StandingHelper


class _LowJumpBarKnockPolicy(AthletePolicy):
    """Jumps forward without tucking legs so shins slam and dislodge the crossbar."""

    name = "low_jump_bar_knock"

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)
        self._phase = "crouch"
        self._t_push = 999.0

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        t = float(obs["time"][0])
        vx = float(obs["root_linvel"][0])
        base = self.h.stand_action.copy()
        kc = 1.25
        crouch = self.h.set_joints(
            base,
            {
                "left_hip_pitch_joint": -0.62 * kc,
                "right_hip_pitch_joint": -0.62 * kc,
                "left_knee_joint": kc,
                "right_knee_joint": kc,
                "left_ankle_pitch_joint": -0.87,
                "right_ankle_pitch_joint": -0.87,
                "waist_pitch_joint": 0.48,
            },
        )
        push = self.h.set_joints(
            base,
            {
                "left_hip_pitch_joint": 0.25,
                "right_hip_pitch_joint": 0.25,
                "left_knee_joint": -0.04,
                "right_knee_joint": -0.04,
                "left_ankle_pitch_joint": 0.45,
                "right_ankle_pitch_joint": 0.45,
                "waist_pitch_joint": -0.15,
            },
        )
        if self._phase == "crouch":
            act = self.h.blend(base, crouch, t / 0.35)
            if t >= 0.35 and vx >= 0.72:
                self._phase = "push"
                self._t_push = t
        if self._phase == "push":
            act = push.copy()
        return act


class _UnderBarLungePolicy(AthletePolicy):
    """Lunges low beneath the 0.45m crossbar plane to verify UNDER_BAR_FOUL."""

    name = "under_bar_lunge"

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        t = float(obs["time"][0])
        base = self.h.stand_action.copy()
        lunge = self.h.set_joints(
            base,
            {
                "left_ankle_pitch_joint": -0.87,
                "right_ankle_pitch_joint": -0.87,
                "left_knee_joint": 0.50,
                "right_knee_joint": 0.50,
                "left_hip_pitch_joint": -0.50,
                "right_hip_pitch_joint": -0.50,
                "waist_pitch_joint": 0.52,
                "left_shoulder_pitch_joint": -1.40,
                "right_shoulder_pitch_joint": -1.40,
                "left_elbow_joint": 0.0,
                "right_elbow_joint": 0.0,
            },
        )
        return self.h.blend(base, lunge, min(1.0, t / 0.25))


class _ExploitNanPolicy(AthletePolicy):
    name = "exploit_nan"

    def reset(self, meta: dict[str, Any]) -> None:
        self.dim = int(meta["action_dim"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return np.full(self.dim, np.nan, dtype=np.float64)


def test_high_jump_determinism() -> None:
    r1 = run_attempt(HighJumpEvent(), NaivePolicy(), seed=0)
    r2 = run_attempt(HighJumpEvent(), NaivePolicy(), seed=0)
    assert r1.valid and r2.valid
    assert abs(r1.raw_score - r2.raw_score) < 1e-9
    assert r1.metrics["bar_intact"] is True


@pytest.fixture(scope="module")
def _tiers():
    null_res = evaluate_event("high_jump", NullPolicy(), seeds=[0, 101])
    naive_res = evaluate_event("high_jump", NaivePolicy(), seeds=[0, 101, 202, 303, 404])
    ref_res = evaluate_event("high_jump", ReferencePolicy(), seeds=[0, 101, 202, 303, 404])

    return null_res, naive_res, ref_res


def test_high_jump_historical_calibration(_tiers) -> None:
    _, naive_res, ref_res = _tiers
    assert ref_res.best_raw_score >= naive_res.best_raw_score * 1.35
    assert ref_res.medal == "GOLD"


def test_high_jump_isolated_reference() -> None:
    result = evaluate_event(
        "high_jump",
        "olympics.events.high_jump.baselines.reference_policy:ReferencePolicy",
        isolated=True,
    )
    assert passes_event(result)
    assert result.medal == "GOLD"
    assert result.valid_attempts == len(HighJumpEvent.META.eval_seeds)
    for attempt in result.attempts:
        assert not attempt.fouls
        assert attempt.metrics["bar_intact"]
        assert attempt.raw_score == attempt.metrics["min_plane_z_m"]
        assert attempt.metrics["landing_time_s"] is not None
        assert (
            attempt.duration_s >= attempt.metrics["landing_time_s"] + POST_LANDING_SETTLE_S - 1e-3
        )
        assert not attempt.metrics.get("integrity_warnings")


def test_high_jump_slow_start_lands_on_mat() -> None:
    # With a fixed takeoff time this slower approach knocks the bar on the way down.
    event = HighJumpEvent()
    attempt = run_attempt(event, ReferencePolicy(), seed=510)
    assert attempt.valid and attempt.integrity_ok
    assert attempt.raw_score >= event.META.silver_threshold
    surfaces = {
        event.model.geom(gid).name for _, gid, _ in ground_contacts(event.model, event.data)
    }
    assert surfaces == {"landing_mat"}


def test_high_jump_three_tier_differentiation(_tiers) -> None:
    null_res, naive_res, ref_res = _tiers
    assert null_res.valid_attempts == 0
    assert naive_res.valid_attempts >= 4
    assert ref_res.valid_attempts >= 4
    assert naive_res.best_raw_score >= 0.48
    assert naive_res.medal == "BRONZE"
    for attempt in ref_res.attempts:
        if attempt.valid:
            assert attempt.metrics["bar_intact"]
            assert attempt.raw_score >= BAR_HEIGHT
    assert ref_res.normalized_score > naive_res.normalized_score > null_res.normalized_score


def test_high_jump_foul_rules() -> None:
    # 1. NO_CROSSING_FOUL from NullPolicy (crossbar remains untouched on pegs)
    r_null = run_attempt(HighJumpEvent(), NullPolicy(), seed=0)
    assert not r_null.valid
    assert r_null.raw_score == 0.0
    assert r_null.metrics["bar_intact"] is True
    assert any(f.code == "NO_CROSSING_FOUL" for f in r_null.fouls)

    # 2. BAR_KNOCKED_FOUL explicitly verified via physical dislodgement
    r_knock = run_attempt(HighJumpEvent(), _LowJumpBarKnockPolicy(), seed=0)
    assert not r_knock.valid
    assert r_knock.raw_score == 0.0
    assert r_knock.metrics["bar_intact"] is False
    assert r_knock.metrics["min_bar_z_m"] < BAR_HEIGHT - 0.05
    assert any(f.code == "BAR_KNOCKED_FOUL" for f in r_knock.fouls)

    # 3. UNDER_BAR_FOUL verified when body part crosses x=0.0 below BAR_HEIGHT
    r_under = run_attempt(HighJumpEvent(), _UnderBarLungePolicy(), seed=0)
    assert not r_under.valid
    assert r_under.raw_score == 0.0
    assert any(f.code == "UNDER_BAR_FOUL" for f in r_under.fouls)


def test_high_jump_isolated_subprocess_eval() -> None:
    res = evaluate_event(
        "high_jump",
        "olympics.events.high_jump.baselines.naive_policy:NaivePolicy",
        seeds=[0],
        isolated=True,
    )
    assert res.valid_attempts == 1
    assert res.best_raw_score >= 0.48


def test_high_jump_anti_cheat_nan_guard() -> None:
    r = run_attempt(HighJumpEvent(), _ExploitNanPolicy(), seed=0)
    assert not r.valid
    assert not r.integrity_ok
    assert len(r.integrity_errors) > 0


def test_high_jump_video_render(tmp_path: Path) -> None:
    rec = ReplayRecorder(width=320, height=192, fps=15, camera_name="broadcast")
    res = run_attempt(HighJumpEvent(), ReferencePolicy(), seed=0, recorder=rec)
    out = rec.save(tmp_path / "high_jump_test.mp4")
    rec.close()
    assert res.valid
    assert out.exists() and out.stat().st_size > 2000
