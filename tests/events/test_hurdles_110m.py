"""Standard 6-check + foul-rule verification suite for 110m Hurdles."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest

from olympics.core.recorder import ReplayRecorder
from olympics.core.runner import evaluate_event, run_attempt
from olympics.core.scoring import passes_event
from olympics.events.hurdles_110m.baselines.naive_policy import NaivePolicy, _ik_leg, _quat_to_euler
from olympics.events.hurdles_110m.baselines.null_policy import NullPolicy
from olympics.events.hurdles_110m.baselines.reference_policy import ReferencePolicy
from olympics.events.hurdles_110m.event import HURDLE_XS, KNOCK_PENALTY_S, Hurdles110mEvent
from olympics.sdk import AthletePolicy, G1StandingHelper


class _FalseStartPolicy(AthletePolicy):
    """Intentionally sprints before gun_fired to verify FALSE_START detection."""

    name = "false_start_foul"

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return self.h.set_joints(
            self.h.stand_action,
            {
                "left_hip_pitch_joint": -0.9,
                "right_hip_pitch_joint": 0.4,
                "left_knee_joint": 0.3,
                "right_knee_joint": 0.1,
                "left_ankle_pitch_joint": -0.4,
                "right_ankle_pitch_joint": -0.4,
                "waist_pitch_joint": 0.6,
            },
        )


class _FallPolicy(AthletePolicy):
    """Intentionally collapses after gun_fired to verify torso-height FALL_DNF."""

    name = "fall_dnf_foul"

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        if float(obs["gun_fired"][0]) < 0.5:
            return self.h.stand_action.copy()
        return self.h.set_joints(
            self.h.stand_action,
            {
                "left_hip_pitch_joint": -1.4,
                "right_hip_pitch_joint": -1.4,
                "left_knee_joint": 2.1,
                "right_knee_joint": 2.1,
                "waist_pitch_joint": 0.8,
            },
        )


class _ExploitNanPolicy(AthletePolicy):
    name = "exploit_nan"

    def reset(self, meta: dict[str, Any]) -> None:
        self.dim = int(meta["action_dim"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return np.full(self.dim, np.nan, dtype=np.float64)


def test_hurdles_110m_obs_and_determinism() -> None:
    ev = Hurdles110mEvent()
    obs, _ = ev.reset(seed=0)
    for key in (
        "next_hurdle_dist",
        "next_hurdle_height",
        "hurdles_cleared",
        "hurdles_knocked",
        "finish_dist",
        "gun_fired",
    ):
        assert key in obs, f"Missing required event observation key: {key}"
    assert float(obs["gun_fired"][0]) == 0.0
    assert abs(float(obs["next_hurdle_height"][0]) - 0.26) < 1e-6

    r1 = run_attempt(Hurdles110mEvent(), ReferencePolicy(), seed=0)
    r2 = run_attempt(Hurdles110mEvent(), ReferencePolicy(), seed=0)
    assert r1.valid and r2.valid
    assert abs(r1.raw_score - r2.raw_score) < 1e-9


@pytest.fixture(scope="module")
def _tiers():
    null_res = evaluate_event("hurdles_110m", NullPolicy(), seeds=[0, 101])
    naive_res = evaluate_event("hurdles_110m", NaivePolicy(), seeds=[0, 101, 202, 303, 404])
    ref_res = evaluate_event("hurdles_110m", ReferencePolicy(), seeds=[0, 101, 202, 303, 404])

    return null_res, naive_res, ref_res


@pytest.mark.xfail(
    strict=True, raises=AssertionError,
    reason="The original medal calibration predates the revised contact and judging rules",
)
def test_hurdles_110m_historical_calibration(_tiers) -> None:
    _, naive_res, ref_res = _tiers
    assert ref_res.valid_attempts >= 4
    assert ref_res.best_raw_score < naive_res.best_raw_score * 0.65
    assert naive_res.medal == "BRONZE"
    assert ref_res.medal in {"GOLD", "WORLD_RECORD"}


def test_hurdles_110m_three_tier_differentiation(_tiers) -> None:
    null_res, naive_res, ref_res = _tiers
    assert null_res.valid_attempts == 0
    assert null_res.normalized_score == 0.0
    assert naive_res.valid_attempts >= 4
    assert ref_res.valid_attempts >= 4
    assert ref_res.best_raw_score < naive_res.best_raw_score * 0.65
    assert ref_res.normalized_score > naive_res.normalized_score > null_res.normalized_score
    for attempt in ref_res.attempts + naive_res.attempts:
        if attempt.valid:
            metric = attempt.metrics
            assert metric["hurdles_passed"] == 5
            assert metric["knock_penalty_s"] == KNOCK_PENALTY_S * metric["hurdles_knocked"]
            expected = metric["race_time_s"] + metric["knock_penalty_s"]
            assert abs(attempt.raw_score - expected) < 1e-4

    # Knocking a hurdle does NOT auto-disqualify and is recorded in metrics["hurdles_knocked"]
    valid_naive = [a for a in naive_res.attempts if a.valid]
    assert valid_naive and "hurdles_knocked" in valid_naive[0].metrics
    assert valid_naive[0].metrics["hurdles_passed"] == 5


def test_hurdles_110m_foul_rules() -> None:
    # 1. FALSE_START before starting gun fires
    r_fs = run_attempt(Hurdles110mEvent(), _FalseStartPolicy(), seed=0)
    assert not r_fs.valid
    assert any(f.code == "FALSE_START" for f in r_fs.fouls)

    # 2. FALL_DNF via torso fall (< 0.36m)
    r_fall = run_attempt(Hurdles110mEvent(), _FallPolicy(), seed=0)
    assert not r_fall.valid
    assert any(f.code == "FALL_DNF" for f in r_fall.fouls)

    # 3. FALL_DNF via timeout (NullPolicy stands still for 40s)
    r_null = run_attempt(Hurdles110mEvent(), NullPolicy(), seed=0)
    assert not r_null.valid
    assert any(f.code == "FALL_DNF" for f in r_null.fouls)

    # Test each boundary independently of the gait's ability to reach a hurdle.
    for y, code in [(0.7, "LANE_FOUL"), (0.46, "HURDLE_BYPASS_FOUL")]:
        ev = Hurdles110mEvent()
        ev.reset(seed=0)
        ev.data.time = ev.gun_time + 1.0
        ev.data.qpos[:2] = [HURDLE_XS[0] + 0.01, y]
        mujoco.mj_forward(ev.model, ev.data)
        ev.post_substep(ev.model, ev.data)
        assert any(f.code == code for f in ev.fouls)

    # Sanity: helper functions from naive baseline remain importable and finite
    hp, kn = _ik_leg(0.0, 0.60)
    r, p, y = _quat_to_euler(np.array([1.0, 0.0, 0.0, 0.0]))
    assert math.isfinite(hp) and math.isfinite(kn) and abs(r) + abs(p) + abs(y) == 0.0


@pytest.mark.parametrize("salt", ["", "ci-smoke-only"], ids=["public", "salted"])
def test_hurdles_110m_isolated_subprocess_eval(monkeypatch, salt: str) -> None:
    monkeypatch.setenv("OLYMPICS_SEED_SALT", salt)
    res = evaluate_event(
        "hurdles_110m",
        "olympics.events.hurdles_110m.baselines.reference_policy:ReferencePolicy",
        seeds=Hurdles110mEvent.META.eval_seeds,
        isolated=True,
        sensor_mode="standard",
    )
    nominal = res.attempts[0]
    assert nominal.seed == 0 and nominal.valid
    assert nominal.metrics["race_time_s"] < 11.5
    assert nominal.raw_score >= nominal.metrics["race_time_s"]
    assert res.valid_attempts >= 4
    assert all(a.integrity_ok for a in res.attempts)
    assert passes_event(res)
    assert res.best_raw_score <= Hurdles110mEvent.META.silver_threshold
    if not salt:
        assert any(
            a.valid
            and a.metrics["hurdles_cleared"] == len(HURDLE_XS)
            and a.metrics["hurdles_knocked"] == 0
            for a in res.attempts
        )


def test_hurdles_110m_anti_cheat_nan_guard() -> None:
    r = run_attempt(Hurdles110mEvent(), _ExploitNanPolicy(), seed=0)
    assert not r.valid
    assert not r.integrity_ok
    assert len(r.integrity_errors) > 0


def test_hurdles_110m_video_render(tmp_path: Path) -> None:
    rec = ReplayRecorder(width=320, height=192, fps=15, camera_name="broadcast")
    res = run_attempt(Hurdles110mEvent(), ReferencePolicy(), seed=0, recorder=rec)
    out = rec.save(tmp_path / "hurdles_110m_test.mp4")
    rec.close()
    assert res.valid
    assert out.exists() and out.stat().st_size > 2000


def test_hurdle_takeoff_accounts_for_heading_and_lateral_momentum():
    from olympics.events.hurdles_110m.baselines import reference_policy as ref

    _, meta = Hurdles110mEvent().reset(seed=0)
    policy = ref.ReferencePolicy()
    # The same world-frame velocity produces different lateral slip as the
    # runner turns. The lead leg needs less extension when sliding sideways.
    for yaw, expected in [(0.0, ref._FULL_FRAMES), (-0.20, ref._SHORT_FRAMES)]:
        policy.reset(meta)
        policy.phase = 0.01
        policy._approach(0.46, 0.0, yaw, 0.08, 2.40, 0.10, 0.0)
        assert policy._jump_step == 0
        assert policy._swing is expected
    policy.reset(meta)
    policy.phase = 0.04
    policy._approach(0.46, 0.0, -0.20, 0.08, 2.40, 0.22, -0.06)
    assert policy._swing is ref._SHORT_FRAMES
    assert policy.phase == pytest.approx(0.025)
    policy.reset(meta)
    policy.phase = 0.04
    policy._approach(0.46, 0.0, 0.0, 0.08, 2.40, 0.36, 0.0)
    assert policy._gait is ref._REALIGN
    assert policy._jump_step == len(policy._swing)


def test_short_landing_accelerates_after_settling_and_resets():
    from olympics.events.hurdles_110m.baselines import reference_policy as ref

    obs, meta = Hurdles110mEvent().reset(seed=0)
    obs["gun_fired"][0] = 1.0
    policy = ref.ReferencePolicy()
    actions = []
    for elapsed in [0.0, 0.20, 0.55]:
        policy.reset(meta)
        assert policy._settle_start is None
        policy._gait = ref._SOFT_LANDING
        policy._settle_start = 1.0 - elapsed
        policy.go_elapsed = 1.0
        actions.append(policy.act(obs))
    np.testing.assert_array_equal(actions[0], actions[1])
    assert not np.allclose(actions[0], actions[2])
