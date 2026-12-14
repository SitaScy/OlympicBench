"""Regression tests for timing, geometry and sensor boundaries in the reviewed events."""

import mujoco
import numpy as np
import pytest

from olympics.core.registry import make_event
from olympics.core.robot_loader import g1_joint_indices
from olympics.core.swim import SwimHydrodynamics
from olympics.events.alpine_skiing.event import COURSE_LENGTH, FINISH_HALF_WIDTH, slope_to_world
from olympics.events.curling.event import BUTTON_X, HOG_LINE_X
from olympics.events.freestyle_skiing.event import LAND_START_X, Z_LIP
from olympics.events.ski_jumping.event import LANDING_STABILITY_WINDOW_S


def test_real_sensor_triathlon_refreshes_stage_and_never_exports_yaw_or_speed():
    event = make_event("triathlon", sensor_config="real_sensor")
    obs, _ = event.reset(seed=101)
    model, data = event.model, event.data
    assert "bike_state" not in obs
    for i, transition in enumerate((event._transition_to_bike, event._transition_to_run), 1):
        data.time = float(i)
        transition(model, data, data.time)
        raw = event.get_obs(model, data)
        obs = event.sensor_wrapper.process(model, data, raw, i)
        assert not {"bike_state", "bike_rpy", "bike_linvel", "bike_pos"} & obs.keys()
        assert {"front_wheel_vel", "rear_wheel_vel", "steer_angle"} <= obs.keys()
        assert obs["stage"].argmax() == i
        np.testing.assert_allclose(obs["joint_pos"], raw["joint_pos"], atol=0.03)
        assert obs["time"][0] == data.time


def test_triathlon_run_reset_uses_effective_seed():
    event = make_event("triathlon")
    event.reset(seed=101)
    model, data = event.model, event.data
    event._transition_to_bike(model, data, 1.0)
    event._transition_to_run(model, data, 2.0)
    first = data.qpos[g1_joint_indices(model)[0]]
    event._effective_seed += 1
    event._transition_to_run(model, data, 2.0)
    assert not np.array_equal(first, data.qpos[g1_joint_indices(model)[0]])


@pytest.mark.parametrize(("name", "distance"), [("triathlon", 12.0), ("swimming", 25.0)])
def test_swim_distance_and_shared_local_loads(name, distance):
    event = make_event(name)
    obs, _ = event.reset(seed=101)
    assert isinstance(event.hydro, SwimHydrodynamics)
    key = "dist_to_next_transition" if name == "triathlon" else "distance_to_finish"
    assert obs[key][0] == pytest.approx(distance)
    assert event.hydro.water_density == 1000
    # A translating swimmer experiences opposing wrist drag in both directions.
    model, data = event.model, event.data
    data.qpos[2] = 0.8
    wrist = model.body("left_wrist_yaw_link").id
    loads = []
    for speed in (-1.5, 1.5):
        data.qvel[:3] = event.current_vec + np.array([speed, 0, 0])
        data.xfrc_applied[:] = 0
        mujoco.mj_forward(model, data)
        event.hydro.apply(model, data)
        loads.append(float(data.xfrc_applied[wrist, 0]))
    assert loads[0] > 0
    assert loads[0] == pytest.approx(-loads[1])


def test_cycling_bounds_disqualifies_even_near_finish():
    event = make_event("cycling")
    event.reset()
    event.record_foul("TRACK_BOUNDS_FOUL", "outside velodrome")
    event.data.xpos[event._frame_bid, 0] = 59.99
    assert event.judge(event.model, event.data).partial_progress == 0


def test_curling_timeout_does_not_score_passing_button():
    event = make_event("curling")
    event.reset()
    model, data = event.model, event.data
    event.grip.update(model, data, 1)
    data.time = event.META.max_episode_seconds
    data.xpos[event._stone_bid, :2] = (BUTTON_X, 0)
    result = event.judge(model, data)
    assert not result.valid and result.raw_score == 0
    assert "UNSETTLED_STONE_FOUL" in {f.code for f in result.fouls}


def test_curling_post_release_contact_and_foot_line():
    event = make_event("curling")
    event.reset()
    model, data = event.model, event.data
    event.grip.update(model, data, 1)
    assert event._sole_geoms
    data.qpos[0] = HOG_LINE_X - 0.05
    data.joint("stone_freejoint").qpos[:3] = [HOG_LINE_X + 0.16, 0.1, 0.058]
    mujoco.mj_forward(model, data)
    event.post_substep(model, data)
    assert {"BURNED_STONE_FOUL", "HOG_LINE_FOUL"} <= {f.code for f in event.fouls}
    data.xpos[event._torso_bid, 2] = 0.25
    event.post_substep(model, data)
    assert "FALL_FOUL" in {f.code for f in event.fouls}


def test_approach_crash_cannot_earn_launch_credit():
    event = make_event("freestyle_skiing")
    event.reset()
    event.crashed = True
    event.crash_time = 0
    event.record_foul("NO_TAKEOFF_FOUL", "Approach crash")
    event.data.qpos[:3] = (1.0, 0.0, Z_LIP + 2.0)
    mujoco.mj_forward(event.model, event.data)
    event.post_substep(event.model, event.data)
    assert not event.taken_off
    assert event.judge(event.model, event.data).partial_progress == 0


def test_freestyle_no_credit_for_waist_oscillation_or_flash_grab():
    event = make_event("freestyle_skiing")
    event.reset()
    model, data = event.model, event.data
    data.qpos[:3] = (1.0, 0.0, Z_LIP + 2.0)
    mujoco.mj_forward(model, data)
    for step in range(100):
        data.time += model.opt.timestep
        data.cvel[event._torso_bid, 1] = (-1) ** step * 60.0
        data.cvel[event._pelvis_bid, 1] = (-1) ** step * 2.0
        data.site_xpos[event._lpalm_sid] = data.site_xpos[event._lfoot_sid] + (0 if step == 50 else 1)
        data.site_xpos[event._rpalm_sid] = data.site_xpos[event._rfoot_sid] + 1
        event.post_substep(model, data)
    assert event.taken_off
    assert abs(event.air_pitch_rad) < 1e-10
    assert event.min_grab_dist_m > 0.8
    data.qpos[:3] = (LAND_START_X - 1, 0, 0.79)
    data.qpos[3:7] = (1, 0, 0, 0)
    mujoco.mj_forward(model, data)
    event.post_substep(model, data)
    assert "GAP_FOUL" in {f.code for f in event.fouls}
    assert not event.judge(model, data).valid


def test_ski_jump_requires_full_stability_window():
    event = make_event("ski_jumping")
    event.reset()
    event.achieved_flight = event.landed = True
    event.jump_distance_m = 24
    event.data.time = event.META.max_episode_seconds
    event.first_landing_time = event.data.time - LANDING_STABILITY_WINDOW_S + 0.01
    assert not event.judge(event.model, event.data).valid


def test_alpine_requires_finish_arch():
    event = make_event("alpine_skiing")
    event.reset()
    model, data = event.model, event.data
    event.gate_passed = [True] * len(event.gate_passed)
    event._prev_torso_s = COURSE_LENGTH - 0.01
    event._prev_torso_y = FINISH_HALF_WIDTH + 0.1
    data.xpos[event._torso_id] = slope_to_world(COURSE_LENGTH + 0.01, event._prev_torso_y, 1)
    event.post_substep(model, data)
    assert "COURSE_OUT_FOUL" in {f.code for f in event.fouls}
    assert not event.finished


def test_swim_example_uses_only_controller_clock():
    from olympics.events.swimming.baselines.real_sensor_policy import RealSensorPolicy

    event = make_event("swimming", sensor_config="real_sensor")
    obs, meta = event.reset()
    policy = RealSensorPolicy()
    policy.reset(meta)
    for _ in range(20):
        action = policy.act({"time": obs["time"]})
        assert action.shape == (43,)
        assert np.all(np.isfinite(action))
        obs, _, _ = event.step(action)
    assert obs["time"][0] == pytest.approx(0.40)


def test_alpine_ski_contact_does_no_positive_work():
    from olympics.core.physics_hooks import body_velocity

    event = make_event("alpine_skiing")
    event.reset()
    model, data = event.model, event.data
    rng = np.random.default_rng(7)
    for _ in range(32):
        data.qvel[:6] = rng.uniform(-3.0, 3.0, size=6)
        data.xfrc_applied[:] = 0
        mujoco.mj_forward(model, data)
        event.pre_substep(model, data, data.ctrl)
        for bid in (event._lski_bid, event._rski_bid):
            force, torque = data.xfrc_applied[bid].reshape(2, 3)
            omega, velocity = body_velocity(model, data, bid).reshape(2, 3)
            assert force @ velocity + torque @ omega <= 1e-8


def test_ski_lift_follows_bank_angle_through_inversion():
    event = make_event("ski_jumping")
    event.reset()
    model, data = event.model, event.data
    event._airborne = True
    data.qpos[0] = 5
    data.qvel[:3] = (12, 0, 0)
    mujoco.mj_forward(model, data)
    c, s = np.cos(0.45), np.sin(0.45)
    for sign in (1, -1):
        data.xfrc_applied[:] = 0
        # Keep the ski chord fixed and roll the ski 180 degrees around it.
        for bid in (event._lski_bid, event._rski_bid):
            data.xmat[bid] = [c, 0, -sign * s, 0, sign, 0, s, 0, sign * c]
        event.pre_substep(model, data, data.ctrl)
        assert sign * data.xfrc_applied[event._lski_bid, 2] > 0


@pytest.mark.parametrize(
    ("run_leg", "x", "distance"),
    [(False, 13, 12), (False, 31, 30), (False, 44.5, 42), (True, 44, 42), (True, 49, 47)],
)
def test_triathlon_dnf_freezes_at_first_fall_and_caps_each_leg(run_leg, x, distance):
    event = make_event("triathlon")
    event.reset()
    model, data = event.model, event.data
    event._transition_to_bike(model, data, 10.0)
    if run_leg:
        event._transition_to_run(model, data, 16.0)
    moving_body = event._torso_id if run_leg else event._frame_bid
    data.time = 20.0
    data.xpos[moving_body, 0] = x
    data.xpos[event._torso_id, 2] = 0.20
    event.post_substep(model, data)
    assert event.first_foul_time == 20.0
    assert event.fouls[0].code == ("RUN_FALL_DNF" if run_leg else "BIKE_CRASH_FOUL")
    assert event.get_obs(model, data)["total_progress"][0] == pytest.approx(distance / 54)
    before = event.judge(model, data)
    assert before.partial_progress == round(distance / 54, 4)
    assert not event.is_terminated(model, data)

    # A forward slide during the replay tail cannot finish the race or earn more points.
    data.xpos[moving_body, 0] = 57.0
    data.time += 0.25
    event.post_substep(model, data)
    after = event.judge(model, data)
    assert event.is_terminated(model, data)
    assert not after.valid and event.finish_time is None
    assert after.partial_progress == before.partial_progress
    assert after.metrics["max_x_m"] == before.metrics["max_x_m"]
    assert after.metrics["stage_reached"] == before.metrics["stage_reached"]
