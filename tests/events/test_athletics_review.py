"""Regression tests for contact-based event rules and release measurements."""

import mujoco
import numpy as np
import pytest

from olympics.events.golf_drive.event import GolfDriveEvent
from olympics.events.hammer_throw.event import HammerThrowEvent
from olympics.events.hurdles_110m.event import KNOCK_PENALTY_S, Hurdles110mEvent
from olympics.events.javelin_throw.event import _distance_from_arc
from olympics.events.long_jump.event import LongJumpEvent
from olympics.events.pole_vault.event import PoleVaultEvent
from olympics.events.race_walk.event import RaceWalkEvent
from olympics.events.shot_put.event import SHOT_MASS, ShotPutEvent


def test_shot_weld_and_collision_filter():
    ev = ShotPutEvent()
    ev.reset(seed=101)
    m, d = ev.model, ev.data
    shot = m.geom("shot_geom").id
    assert m.body("shot_ball").mass[0] == SHOT_MASS
    np.testing.assert_allclose(d.efc_pos[:6], 0, atol=1e-10)
    for g in range(m.ngeom):
        pair = (m.geom_contype[shot] & m.geom_conaffinity[g]) or (
            m.geom_conaffinity[shot] & m.geom_contype[g]
        )
        if m.body_rootid[m.geom_bodyid[g]] == m.body("pelvis").id:
            assert not pair
        if m.geom(g).name in {"stadium_floor", "stopboard"}:
            assert pair


def test_hammer_velocity_matches_body_origin_and_late_exit_is_a_foul():
    ev = HammerThrowEvent()
    ev.reset(seed=0)
    m, d = ev.model, ev.data
    d.joint("wire_jnt_0").qvel[:] = [0, 3, 5]
    mujoco.mj_forward(m, d)
    obs = ev.get_obs(m, d)
    for key in ("hammer_head", "hammer_handle"):
        v = np.empty(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, m.body(key).id, v, 0)
        np.testing.assert_allclose(obs[key + "_vel"], v[3:])
    ev.grip.update(m, d, 1.0)
    # Ankle still inside the circle, toes outside, 0.70 s into flight.
    d.time = 0.70
    d.qpos[0] = 0.80
    d.qpos[2] -= 0.01
    mujoco.mj_forward(m, d)
    ev.post_substep(m, d)
    assert any(f.code == "CIRCLE_FOUL" for f in ev.fouls)


def test_arc_distance_depends_on_lateral_position():
    assert _distance_from_arc(np.array([1, 0])) == 1
    assert _distance_from_arc(np.array([-0.01, 0.85])) > 0.02


@pytest.mark.parametrize("x", [0.30, 7.5])
def test_long_jump_cannot_start_from_the_pit(x):
    ev = LongJumpEvent()
    ev.reset(seed=0)
    ev.data.qpos[0] = x
    ev.data.qpos[2] -= 0.01
    mujoco.mj_forward(ev.model, ev.data)
    ev.post_substep(ev.model, ev.data)
    assert not ev._airborne
    assert any(f.code == "TAKEOFF_FOUL" for f in ev.fouls)


def test_pole_vault_rejects_an_unloaded_plant_and_late_crossing():
    ev = PoleVaultEvent()
    ev.reset(seed=0)
    m, d = ev.model, ev.data
    ev.pole_planted = True
    ev.grip_right.update(m, d, 1.0)
    ev.grip_left.update(m, d, 1.0)
    ev._all_crossed_time = 3.1
    ev._min_cross_z = 1.0
    ev.landed_on_mat = True
    d.qpos[0] = 1.0
    d.time = 3.2
    mujoco.mj_forward(m, d)
    result = ev.judge(m, d)
    assert not result.valid
    assert {"INSUFFICIENT_BEND", "NO_CROSSING_FOUL"} <= {f.code for f in result.fouls}


def test_golf_ball_displacement_alone_is_not_a_strike():
    ev = GolfDriveEvent()
    ev.reset(seed=0)
    ev.data.joint("ball_freejoint").qpos[:3] = [10, 0, 0.02]
    mujoco.mj_forward(ev.model, ev.data)
    ev.post_substep(ev.model, ev.data)
    assert not ev.struck
    assert any(f.code == "NO_STRIKE_FOUL" for f in ev.fouls)


def test_knockdown_time_increases_per_hurdle():
    ev = Hurdles110mEvent()
    ev.reset(seed=0)
    ev.finished = True
    ev.race_time = 9.73
    ev.hurdle_passed = [True] * 5
    for count in range(6):
        ev.hurdle_knocked = [i < count for i in range(5)]
        r = ev.judge(ev.model, ev.data)
        assert r.raw_score == pytest.approx(9.73 + count * KNOCK_PENALTY_S)
    assert r.raw_score > ev.META.silver_threshold


def test_race_walk_cards_start_at_gun_and_require_new_violations():
    ev = RaceWalkEvent()
    ev.reset(seed=0)
    m, d = ev.model, ev.data
    d.qpos[2] += 0.25
    mujoco.mj_forward(m, d)
    for _ in range(60):
        ev.post_substep(m, d)
    assert ev.red_cards == 0
    d.time = ev.gun_time
    for _ in range(200):
        ev.post_substep(m, d)
    assert ev.loss_of_contact_cards == ev.red_cards == 1


def test_golf_body_contact_is_illegal():
    ev = GolfDriveEvent()
    ev.reset(seed=0)
    m, d = ev.model, ev.data
    foot = m.body("right_ankle_roll_link").id
    toes = np.flatnonzero((m.geom_bodyid == foot) & (m.geom_contype != 0))
    d.joint("ball_freejoint").qpos[:3] = d.geom_xpos[toes[-1]] + [0, 0, 0.023]
    mujoco.mj_forward(m, d)
    ev.post_substep(m, d)
    assert any(f.code == "ILLEGAL_STRIKE_FOUL" for f in ev.fouls)


def test_golf_contiguous_contact_counts_once_and_recontact_is_a_foul():
    ev = GolfDriveEvent()
    ev.reset(seed=0)
    m, d = ev.model, ev.data
    head = m.geom("clubhead_geom").id
    joint = d.joint("ball_freejoint")
    contact_pos = d.geom_xpos[head] + d.geom_xmat[head].reshape(3, 3)[:, 0] * 0.075
    for pos in (contact_pos, contact_pos, [2, 0, 1], contact_pos):
        joint.qpos[:3] = pos
        mujoco.mj_forward(m, d)
        ev.post_substep(m, d)
    assert ev.struck
    assert [f.code for f in ev.fouls] == ["DOUBLE_HIT_FOUL"]
