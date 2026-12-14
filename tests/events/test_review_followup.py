"""Contact, timing and scoring boundaries identified by the follow-up audit."""

import mujoco
import numpy as np
import pytest

from olympics.core.athletics import ground_contacts
from olympics.core.registry import make_event
from olympics.core.runner import run_attempt
from olympics.events.curling.event import STONE_RADIUS
from olympics.events.freestyle_skiing.event import LAND_START_X
from olympics.events.pole_vault.baselines.reference_policy import ReferencePolicy


@pytest.mark.parametrize("name", ["sprint_100m", "hurdles_110m"])
@pytest.mark.parametrize("grounded", [True, False])
def test_lane_checks_sole_contact_instead_of_ankle_site(name, grounded):
    event = make_event(name)
    event.reset()
    model, data = event.model, event.data
    data.time = 1.0
    # A planted foot can extend beyond the line even with the ankle in bounds.
    # Conversely a swinging foot can be beyond the line without stepping out.
    data.qpos[1] += (0.64 if grounded else 0.67) - data.site("left_foot").xpos[1]
    data.qpos[2] += -0.018 if grounded else 0.03
    mujoco.mj_forward(model, data)
    assert any(p[1] > 0.65 for _, _, p in ground_contacts(model, data)) is grounded
    event.post_substep(model, data)
    assert any(f.code == "LANE_FOUL" for f in event.fouls) is grounded


@pytest.mark.parametrize(
    ("name", "code", "message"),
    [("high_jump", "TAKEOFF_FOUL", "runway"), ("golf_drive", "TEE_BOX_FALL_FOUL", "Non-foot")],
)
def test_non_foot_support_before_landing_or_finish(name, code, message):
    event = make_event(name)
    event.reset()
    model, data = event.model, event.data
    data.qpos[2] = 0.22
    mujoco.mj_forward(model, data)
    event.post_substep(model, data)
    assert any(f.code == code and message in f.message for f in event.fouls)


@pytest.mark.parametrize("crash_time", [0.98, 1.0, 1.1])
def test_landing_credit_requires_ski_touchdown_before_crash(crash_time):
    event = make_event("freestyle_skiing")
    event.reset()
    event.taken_off, event.takeoff_time = True, 0.2
    event.landed, event.landing_time = True, 1.0
    event.landing_x_m = LAND_START_X + 1
    event.crashed, event.crash_time = True, crash_time
    event.data.time = 1.2
    result = event.judge(event.model, event.data)
    assert not result.valid
    if crash_time <= event.landing_time:
        assert result.partial_progress == 0.5
    else:
        assert 0.75 < result.partial_progress < 1


def test_lift_metric_uses_capped_forces():
    event = make_event("ski_jumping")
    event.reset()
    model, data = event.model, event.data
    event._airborne = True
    data.qpos[0] = 5
    data.qvel[:] = 0
    data.qvel[0] = 100
    mujoco.mj_forward(model, data)
    c, s = np.cos(0.45), np.sin(0.45)
    data.xmat[event._torso_bid] = [s, 0, c, 0, 1, 0, -c, 0, s]
    for bid in (event._lski_bid, event._rski_bid):
        data.xmat[bid] = [c, 0, -s, 0, 1, 0, s, 0, c]
    event.pre_substep(model, data, data.ctrl)
    # Purely horizontal motion means drag contributes no vertical force.
    assert np.linalg.norm(data.xfrc_applied[event._lski_bid, :3]) == pytest.approx(140)
    assert event.avg_flight_lift_n == pytest.approx(data.xfrc_applied[:, 2].sum())


def test_vault_time_limit_cannot_truncate_landing_check():
    event = make_event("pole_vault")
    assert run_attempt(event, ReferencePolicy(), seed=0).valid
    event.land_time = event.data.time - 0.10
    result = event.judge(event.model, event.data)
    assert not result.valid
    assert any(f.code == "NO_CROSSING_FOUL" for f in result.fouls)


def test_curling_schedule_contains_both_central_and_side_guards():
    event = make_event("curling")
    offsets = [abs(event._sample_ice_conditions(s)[3][1]) for s in event.META.eval_seeds]
    assert min(offsets) < 2 * STONE_RADIUS < max(offsets)


def test_vault_holding_pole_at_first_mat_contact_before_full_crossing():
    event = make_event("pole_vault")
    event.reset()
    model, data = event.model, event.data
    data.qpos[0], data.qpos[2] = 0.38, 0.98
    mujoco.mj_forward(model, data)
    assert any(gid == event._mat for _, gid, _ in ground_contacts(model, data))
    event.post_substep(model, data)
    assert event._all_crossed_time is None
    assert not event.landed_on_mat
    assert any(f.code == "NO_RELEASE" for f in event.fouls)


@pytest.mark.parametrize("slip", ["off_mat", "back_over_bar"])
def test_high_jump_requires_final_clearance_and_mat_position(slip):
    from olympics.events.high_jump.baselines.reference_policy import ReferencePolicy as JumpPolicy
    from olympics.events.high_jump.event import BAR_X, MAT_X_MAX

    event = make_event("high_jump")
    assert run_attempt(event, JumpPolicy(), seed=0).valid
    if slip == "off_mat":
        event.data.xpos[event._pelvis_bid, 0] = MAT_X_MAX + 0.01
    else:
        event._clearance.low[0, 0] = BAR_X - 0.01
    result = event.judge(event.model, event.data)
    assert not result.valid
    assert any(f.code == "NO_CROSSING_FOUL" for f in result.fouls)


def test_real_sensor_has_no_course_derived_launch_or_landing_flags():
    standard, _ = make_event("freestyle_skiing").reset()
    sensors, _ = make_event("freestyle_skiing", sensor_config="real_sensor").reset()
    for key in ("airborne", "landed"):
        assert key in standard and key not in sensors
    assert "foot_contacts" in sensors
