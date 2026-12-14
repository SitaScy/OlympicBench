"""Standard 6-check verification suite for Golf Long Drive (golf_drive)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest

from olympics.core.recorder import ReplayRecorder
from olympics.core.runner import evaluate_event, run_attempt
from olympics.core.scoring import passes_event
from olympics.events.golf_drive.baselines.naive_policy import NaivePolicy
from olympics.events.golf_drive.baselines.null_policy import NullPolicy
from olympics.events.golf_drive.baselines.reference_policy import ReferencePolicy
from olympics.events.golf_drive.event import BALL_RADIUS, MAX_SMASH_FACTOR, GolfDriveEvent
from olympics.sdk import AthletePolicy, G1StandingHelper


class _TeeBoxFallFoulPolicy(AthletePolicy):
    """Intentionally collapses on the tee box to verify TEE_BOX_FALL_FOUL."""

    name = "golf_fall_foul"

    def reset(self, meta: dict[str, Any]) -> None:
        self.h = G1StandingHelper(meta)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return self.h.set_joints(
            self.h.stand_action,
            {
                "left_knee_joint": 2.2,
                "right_knee_joint": 2.2,
                "left_hip_pitch_joint": -1.4,
                "right_hip_pitch_joint": -1.4,
                "waist_pitch_joint": 0.5,
            },
        )


class _ExploitNanPolicy(AthletePolicy):
    name = "exploit_nan"

    def reset(self, meta: dict[str, Any]) -> None:
        self.dim = int(meta["action_dim"])

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return np.full(self.dim, np.nan, dtype=np.float64)


def test_golf_drive_determinism() -> None:
    r1 = run_attempt(GolfDriveEvent(), ReferencePolicy(), seed=0)
    r2 = run_attempt(GolfDriveEvent(), ReferencePolicy(), seed=0)
    assert r1.valid and r2.valid
    assert r1.integrity_ok and r2.integrity_ok
    assert abs(r1.raw_score - r2.raw_score) < 1e-9


@pytest.fixture(scope="module")
def _tiers():
    seeds = [0, 101, 202, 303, 404]
    null_res = evaluate_event("golf_drive", NullPolicy(), seeds=seeds)
    naive_res = evaluate_event("golf_drive", NaivePolicy(), seeds=seeds)
    ref_res = evaluate_event("golf_drive", ReferencePolicy(), seeds=seeds)

    return null_res, naive_res, ref_res


@pytest.mark.xfail(
    strict=True, raises=AssertionError,
    reason="The original medal calibration predates the revised contact and judging rules",
)
def test_golf_drive_historical_calibration(_tiers) -> None:
    _, _, ref_res = _tiers
    assert ref_res.medal == "GOLD"
    assert 850.0 <= ref_res.normalized_score <= 960.0


def test_golf_drive_three_tier_differentiation(_tiers) -> None:
    null_res, naive_res, ref_res = _tiers
    assert null_res.valid_attempts == 0
    assert null_res.normalized_score == 0.0

    assert naive_res.valid_attempts >= 4
    assert all(a.integrity_ok for a in naive_res.attempts)
    assert naive_res.medal == "BRONZE"
    assert 400.0 <= naive_res.normalized_score <= 600.0

    assert ref_res.valid_attempts >= 4
    assert passes_event(ref_res)
    for attempt in naive_res.attempts + ref_res.attempts:
        if attempt.valid:
            assert 0 < attempt.metrics["smash_factor"] <= 1.48
            assert attempt.metrics["impact_club_speed_mps"] > 0
            assert attempt.metrics["max_club_turf_penetration_mm"] < 10.0
            assert 0.0 < attempt.metrics["max_club_ball_penetration_mm"] < 5.0
            assert attempt.metrics["club_ball_contact_steps"] >= 10
            assert 0 < attempt.metrics["club_ball_contact_ms"] < 1
    assert all(a.integrity_ok for a in ref_res.attempts)

    assert ref_res.best_raw_score > naive_res.best_raw_score * 1.8
    assert ref_res.normalized_score > naive_res.normalized_score > null_res.normalized_score


def test_club_starts_clear_and_collides_with_turf():
    ev = GolfDriveEvent()
    ev.reset(seed=0)
    m, d = ev.model, ev.data
    head = m.geom("clubhead_geom").id
    floor = m.geom("fairway_turf").id
    bottom = d.geom_xpos[head, 2] - abs(d.geom_xmat[head].reshape(3, 3)[2]) @ m.geom_size[head]
    assert bottom > 0.0
    d.joint("club_freejoint").qpos[2] -= bottom + 0.01
    mujoco.mj_forward(m, d)
    assert any({c.geom1, c.geom2} == {head, floor} for c in d.contact)
    ev.post_substep(m, d)
    assert ev.judge(m, d).metrics["max_club_turf_penetration_mm"] == pytest.approx(10.0)


@pytest.mark.parametrize(("ratio", "foul"), [(1.48, False), (1.4801, True)])
def test_speed_limit_and_spin_units_at_separation(ratio, foul):
    ev = GolfDriveEvent()
    ev.reset(seed=0)
    m, d = ev.model, ev.data
    ev.impact_club_speed = 20.0
    ev._club_contact = True
    ball = d.joint("ball_freejoint")
    ball.qpos[:3] = [1, 0, 1]
    ball.qvel[:] = [20 * ratio, 0, 0, 0, -2 * np.pi, 0]
    mujoco.mj_forward(m, d)
    ev.post_substep(m, d)
    assert ev.launch_backspin_rps == pytest.approx(1.0)
    assert ev.launch_speed == pytest.approx(20 * ratio)
    assert MAX_SMASH_FACTOR == 1.48
    assert any(f.code == "EXCESS_LAUNCH_SPEED" for f in ev.fouls) == foul


def test_golf_drive_foul_rules() -> None:
    # 1. NO_STRIKE_FOUL from NullPolicy
    r_null = run_attempt(GolfDriveEvent(), NullPolicy(), seed=0)
    assert not r_null.valid
    assert any(f.code == "NO_STRIKE_FOUL" for f in r_null.fouls)

    # Land just outside the corridor one substep after separation.
    ev = GolfDriveEvent()
    ev.reset(seed=0)
    m, d = ev.model, ev.data
    d.joint("ball_freejoint").qpos[:3] = [2.0, 12.01, 0.020]
    ev.struck = True
    ev.strike_time = 0.0
    d.time = 0.002
    mujoco.mj_forward(m, d)
    ev.post_substep(m, d)
    assert ev.impact_time == 0.002
    assert any(f.code == "OUT_OF_BOUNDS_FOUL" for f in ev.fouls)

    # 3. TEE_BOX_FALL_FOUL from collapsing on the tee box
    r_fall = run_attempt(GolfDriveEvent(), _TeeBoxFallFoulPolicy(), seed=0)
    assert not r_fall.valid
    assert any(f.code == "TEE_BOX_FALL_FOUL" for f in r_fall.fouls)


def test_golf_drive_isolated_subprocess_eval() -> None:
    res = evaluate_event(
        "golf_drive",
        "olympics.events.golf_drive.baselines.reference_policy:ReferencePolicy",
        seeds=GolfDriveEvent.META.eval_seeds,
        isolated=True,
    )
    assert res.attempts[0].valid
    assert res.attempts[0].raw_score > 20.0
    assert passes_event(res)
    assert sum(a.valid and a.seed != 0 and a.raw_score >= 80 for a in res.attempts) >= 2
    assert 0 < res.attempts[0].metrics["smash_factor"] <= 1.48
    assert all(a.integrity_ok for a in res.attempts)


def test_follow_through_samples_pitch_once_and_resets_between_drives():
    event = GolfDriveEvent()
    obs, meta = event.reset(seed=0)
    policy = ReferencePolicy()

    def act(time_s, pitch_rate):
        obs["time"][0] = time_s
        obs["root_angvel"][1] = pitch_rate
        return policy.act(obs)

    policy.reset(meta)
    swing = act(1.24, -2.1)
    braced = act(1.26, -2.1)
    follow = act(1.28, -1.0)
    policy.reset(meta)
    np.testing.assert_array_equal(act(1.24, -1.0), swing)
    balanced = act(1.26, -1.0)
    ankle = policy.helper.idx("left_ankle_pitch_joint")
    assert braced[ankle] > balanced[ankle]
    policy.reset(meta)
    act(1.26, -2.1)
    np.testing.assert_array_equal(act(1.28, -2.1), follow)


def test_recovery_stays_upright_at_finer_impact_resolution(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from check_golf_resolution import probe

    # The low launch on this stance used to end in a fall at every finer step.
    standard = probe(202, 1)
    assert standard["valid"]
    for refinement in (2, 4, 8):
        row = probe(202, refinement)
        assert row["valid"] and row["integrity_ok"]
        assert abs(row["carry_m"] - standard["carry_m"]) < 2


def test_refined_contact_preserves_control_clock_and_checks_each_step():
    ev = GolfDriveEvent()
    obs, meta = ev.reset(seed=0)
    policy = ReferencePolicy()
    policy.reset(meta)
    for _ in range(75):
        obs, done, _ = ev.step(policy.act(obs))
        assert not done
        assert ev.model.opt.timestep == ev.META.physics_dt
        assert ev.data.time == pytest.approx(ev.step_count * ev.META.control_dt, abs=1e-10)
    assert ev.struck and ev._contact_substeps >= 10
    assert ev._contact_time_s == pytest.approx(ev._contact_substeps * ev.impact_dt)


def test_refined_landing_resolves_first_touch_and_preserves_rebound():
    class LandingProbe(GolfDriveEvent):
        deepest = 0.0
        peak_speed = 0.0

        def post_substep(self, model, data):
            super().post_substep(model, data)
            if self.impact_time is not None:
                ball = data.joint("ball_freejoint")
                self.deepest = max(self.deepest, BALL_RADIUS - ball.qpos[2])
                self.peak_speed = max(self.peak_speed, np.linalg.norm(ball.qvel[:3]))

    def landing(refinement):
        event = LandingProbe()
        event.reset(seed=0)
        model, data = event.model, event.data
        event.landing_dt /= refinement
        ball = data.joint("ball_freejoint")
        ball.qpos[:3] = [20, 0, BALL_RADIUS + 0.009]
        ball.qvel[:] = [22, 0, -14, 0, 0, 0]
        event.struck = True
        mujoco.mj_forward(model, data)
        initial_speed = np.linalg.norm(ball.qvel[:3])
        event.step(data.ctrl.copy())
        assert event.impact_pos is not None
        first_touch = event.impact_pos.copy()
        assert 0 <= BALL_RADIUS - first_touch[2] < 0.001
        # Keep the fine clock through compression, then resume normal steps.
        assert event.physics_subdivisions(model, data) > 1
        event.step(data.ctrl.copy())
        assert event.physics_subdivisions(model, data) == 1
        assert ball.qpos[2] > BALL_RADIUS
        assert event.peak_speed < initial_speed
        np.testing.assert_array_equal(event.impact_pos, first_touch)
        return first_touch[0], event.deepest

    carry, depth = landing(1)
    finer_carry, finer_depth = landing(2)
    assert abs(carry - finer_carry) < 0.001
    assert abs(depth - finer_depth) < 0.001


def test_refinement_restores_timestep_on_error(monkeypatch):
    ev = GolfDriveEvent()
    _, meta = ev.reset(seed=0)
    monkeypatch.setattr(ev, "physics_subdivisions", lambda *_: 4)

    def interrupt(*_):
        assert ev.model.opt.timestep == pytest.approx(0.0005)
        raise RuntimeError("interrupted")

    monkeypatch.setattr(ev, "post_substep", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        ev.step(np.zeros(meta["action_dim"]))
    assert ev.model.opt.timestep == ev.META.physics_dt


def test_impact_window_and_contact_resolution_converge(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from check_golf_resolution import probe

    standard = probe(0, 1)
    assert standard["valid"] and standard["carry_m"] >= GolfDriveEvent.META.silver_threshold
    for row in (probe(0, 2), probe(0, 1, 2)):
        assert row["valid"] and row["integrity_ok"]
        assert abs(row["carry_m"] - standard["carry_m"]) < 2
        assert 0 < row["club_ball_mm"] < 5


def test_golf_drive_anti_cheat_nan_guard() -> None:
    r = run_attempt(GolfDriveEvent(), _ExploitNanPolicy(), seed=0)
    assert not r.valid
    assert not r.integrity_ok
    assert len(r.integrity_errors) > 0


def test_golf_drive_video_render(tmp_path: Path) -> None:
    rec = ReplayRecorder(width=320, height=192, fps=15, camera_name="broadcast")
    res = run_attempt(GolfDriveEvent(), ReferencePolicy(), seed=0, recorder=rec)
    out = rec.save(tmp_path / "golf_drive_test.mp4")
    rec.close()
    assert res.valid
    assert res.integrity_ok
    assert out.exists() and out.stat().st_size > 2000
