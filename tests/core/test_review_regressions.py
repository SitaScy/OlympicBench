"""Counterexamples from the v1.3 review and cross-event calibration invariants."""

import mujoco
import numpy as np
import pytest

from olympics.core.base_event import AttemptResult
from olympics.core.human_records import HUMAN_RECORDS, compare_agent_to_human
from olympics.core.integrity import PhysicsIntegrityGuard
from olympics.core.physics_hooks import ProjectileAeroHook, body_velocity
from olympics.core.registry import discover_events, make_event
from olympics.core.robot_loader import get_g1_base_obs, get_g1_stand_ctrl
from olympics.core.scoring import DNF_MAX_POINTS, aggregate_event_attempts, compute_normalized_score
from olympics.replay.recorder import result_block
from olympics.sdk import G1StandingHelper


@pytest.mark.parametrize("event_id,cls", sorted(discover_events().items()))
def test_all_anchor_curves(event_id, cls):
    meta = cls.META
    assert meta.n_attempts == len(meta.eval_seeds) == 5
    if meta.unit != "pts":
        assert meta.world_record_anchor == HUMAN_RECORDS[event_id].course_equiv_human_wr
    marks = [
        meta.bronze_threshold,
        meta.silver_threshold,
        meta.gold_threshold,
        meta.world_record_anchor,
    ]
    assert [compute_normalized_score(x, meta, True) for x in marks] == pytest.approx(
        [400, 650, 850, 1000]
    )
    start = 0 if meta.higher_is_better else max(meta.max_episode_seconds, 1.6 * marks[0])
    curve = [compute_normalized_score(x, meta, True) for x in np.linspace(start, marks[-1], 501)]
    assert min(np.diff(curve)) > 0
    if not meta.higher_is_better:
        assert curve[0] > DNF_MAX_POINTS


def test_finish_beats_all_dnfs_and_replay_matches():
    event = make_event("sprint_100m")
    dnf = AttemptResult("sprint_100m", 0, False, float("inf"), "s", False, partial_progress=0.99)
    assert result_block(event, dnf)["normalized_score"] == 346.5
    finish = AttemptResult("sprint_100m", 404, True, 32.0, "s", False)
    result = aggregate_event_attempts(event.META, "late", [dnf] * 4 + [finish])
    assert 350 < result.normalized_score < 400
    dnf.integrity_ok = False
    assert result_block(event, dnf)["normalized_score"] == 0


@pytest.mark.parametrize("name", ["curling", "freestyle_skiing", "shooting_pistol", "ski_jumping"])
def test_no_double_scaling(name):
    rec = HUMAN_RECORDS[name]
    comparison = compare_agent_to_human(name, rec.course_equiv_human_wr)
    assert comparison["stature_scaled_pct"] == comparison["pct_of_human_wr"] == 100
    if rec.unit == "pts":
        assert not comparison["comparable"] and not comparison["beats_human_course_wr"]


def test_sdk_matches_standing_key_and_observations_follow_actuators():
    ev = make_event("sprint_100m")
    _, meta = ev.reset(0)
    m, d = ev.model, ev.data
    np.testing.assert_allclose(G1StandingHelper(meta).stand_action, get_g1_stand_ctrl(m))
    assert m.key("stand").ctrl[37] == pytest.approx(-1.04)
    for i, name in enumerate(meta["actuator_names"]):
        d.joint(name).qpos[:] = i / 100
        d.joint(name).qvel[:] = -i / 100
    obs = get_g1_base_obs(m, d)
    np.testing.assert_allclose(obs["joint_pos"], np.arange(43) / 100)
    np.testing.assert_allclose(obs["joint_vel"], -np.arange(43) / 100)


@pytest.mark.parametrize("floor", ["fairway_turf_mat", "snow_landing_pad", None])
def test_rigid_contact_includes_equipment_and_mobile_pairs(floor):
    obj = '<body><freejoint/><geom name="pole" type="sphere" size=".2"/></body>'
    other = (
        f'<geom name="{floor}" type="plane" size="1 1 .1"/>'
        if floor
        else ('<body pos=".3 0 0"><freejoint/><geom type="sphere" size=".2"/></body>')
    )
    m = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{obj}{other}</worldbody></mujoco>")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    guard = PhysicsIntegrityGuard()
    assert not guard.check_state(m, d)
    assert guard.report.max_rigid_penetration_mm_seen > 65


def test_velocity_at_actual_mass_center_and_spin_saturation():
    m = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
        <body name="ball"><freejoint/><geom type="sphere" size=".02" pos=".5 0 0"/>
        <body pos="1 0 0"><joint/><geom type="sphere" size=".03"/></body>
        </body></worldbody></mujoco>""")
    d = mujoco.MjData(m)
    d.qvel[:6] = [10, 0, 0, 0, 0, 100]
    mujoco.mj_forward(m, d)
    np.testing.assert_allclose(body_velocity(m, d, 1)[3:], [10, 50, 0], atol=1e-10)
    np.testing.assert_allclose(body_velocity(m, d, 1, origin=True)[3:], [10, 0, 0], atol=1e-10)
    guard = PhysicsIntegrityGuard(max_body_speed=200)
    guard.check_state(m, d)
    assert guard.report.max_body_speed_seen == pytest.approx(np.hypot(10, 100))
    hook = ProjectileAeroHook(
        "ball", cd0=0, cd_alpha2=0, cl_alpha=0, spin_lift_coeff=1, spin_radius=0.02
    )
    for spin, cl in [(10, 0.02), (1000, 0.35)]:
        d.qvel[:6] = [10, 0, 0, 0, -spin, 0]
        d.qvel[2] = -0.5 * spin
        mujoco.mj_forward(m, d)
        d.xfrc_applied[:] = 0
        hook.apply(m, d)
        assert d.xfrc_applied[1, 2] == pytest.approx(
            0.5 * hook.air_density * hook.ref_area * 100 * cl
        )


def test_off_board_feedback_is_masked():
    ev = make_event("shooting_pistol")
    ev.reset(seed=0)
    ev._last_shot_offset_yz[:] = [0.321, 0.05]
    assert not ev.get_obs(ev.model, ev.data)["last_shot_offset_yz"].any()


def test_rounding_does_not_grant_a_pass():
    from olympics.core.scoring import passes_event

    meta = make_event("sprint_100m").META
    late = AttemptResult("sprint_100m", 0, True, 15.0001, "s", False)
    rounded = aggregate_event_attempts(meta, "late", [late] * 5)
    assert rounded.normalized_score == 650 and not passes_event(rounded)
    late.raw_score = 15
    assert passes_event(aggregate_event_attempts(meta, "silver", [late] * 5))
