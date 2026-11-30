"""TrackingController: when it moves, which way, and every reason it must stop.

Uses continuous tracking, which is what main.py runs. A 640x480 frame with a 0.25
centering ratio puts the deadband at x 240..400, y 100..220 (centered on the eye line
at one third of the height), so (320, 160) is dead center.
"""

import time

import pytest

from controller import TrackingController, TrackingState
from fakes import FakeOperator, person

W, H = 640, 480
CENTER = (320, 160)
RIGHT = (600, 160)
LEFT = (40, 160)
BELOW = (320, 420)


def make(operator=None, **kwargs):
    operator = operator or FakeOperator()
    controller = TrackingController(operator, acceptable_ratio=0.25, continuous_tracking=True, **kwargs)
    return controller, operator


def enabled(**kwargs):
    controller, operator = make(**kwargs)
    assert controller.set_enabled(True)
    operator.calls.clear()
    return controller, operator


def see(controller, *detections, age=0.0):
    return controller.update(W, H, list(detections), observation_time=time.monotonic() - age)


def moving(**kwargs):
    """A controller that is already following a person on the right."""
    controller, operator = enabled(**kwargs)
    see(controller, person(*RIGHT))
    assert controller.is_currently_moving
    operator.calls.clear()
    return controller, operator


# Enabling


def test_enable_sends_control_enable_then_speed():
    controller, operator = make(speed_percent=35)
    assert controller.set_enabled(True)
    assert operator.calls == [("enable_control",), ("speed", 35)]
    assert controller.state == TrackingState.SEARCHING


@pytest.mark.parametrize("operator, state", [
    (FakeOperator(fault="IMPACT"), TrackingState.FAULT),
    (FakeOperator(connected=False), TrackingState.WAITING_FEEDBACK),
    (FakeOperator(accept=False), TrackingState.FAULT),
])
def test_enable_is_refused_when_operator_is_not_usable(operator, state):
    controller, _ = make(operator)
    assert not controller.set_enabled(True)
    assert not controller.enabled
    assert controller.state == state


def test_enable_with_a_latched_fault_sends_nothing():
    controller, operator = make(FakeOperator(fault="IMPACT"))
    controller.set_enabled(True)
    assert operator.calls == []


# Direction


def test_disabled_controller_never_moves():
    controller, operator = make()
    status = see(controller, person(*RIGHT))
    assert operator.motion() == []
    assert status.state == TrackingState.DISABLED


@pytest.mark.parametrize("where, azimuth, altitude", [
    (RIGHT, 1, 0),
    (LEFT, -1, 0),
    (BELOW, 0, -1),
    ((320, 20), 0, 1),
])
def test_off_center_target_moves_toward_it(where, azimuth, altitude):
    controller, operator = enabled()
    status = see(controller, person(*where))
    assert status.state == TrackingState.TRACKING
    (name, sent_azimuth, sent_altitude, interval), = operator.motion()
    assert (name, sent_azimuth, sent_altitude) == ("tracking", azimuth, altitude)
    assert 10 <= interval <= 200


def test_centered_target_does_not_move():
    controller, operator = enabled()
    status = see(controller, person(*CENTER))
    assert status.state == TrackingState.CENTERED
    assert operator.calls == []


def test_reaching_center_stops_motion():
    controller, operator = moving()
    status = see(controller, person(*CENTER))
    assert status.state == TrackingState.CENTERED
    assert operator.names() == ["polar_stop"]
    assert not controller.is_currently_moving


def test_follows_the_same_person_rather_than_the_first_detection():
    controller, operator = moving()
    see(controller, person(*LEFT), person(RIGHT[0] + 10, RIGHT[1]))
    assert operator.motion()[-1][:3] == ("tracking", 1, 0)


def test_vertical_off_holds_instead_of_moving():
    controller, operator = enabled()
    controller.set_vertical_axes(elbow=False, shoulder=False, polar_vertical=False)
    see(controller, person(*BELOW))
    assert operator.motion() == []


# Stopping


def test_losing_the_target_stops_motion():
    controller, operator = moving()
    see(controller)
    assert operator.names() == ["polar_stop"]


def test_disabling_stops_motion():
    controller, operator = moving()
    controller.set_enabled(False)
    assert operator.names() == ["polar_stop"]
    assert controller.state == TrackingState.DISABLED


def test_fail_closed_stops_and_disables():
    controller, operator = moving()
    controller.fail_closed("detector crashed")
    assert operator.names() == ["polar_stop"]
    assert not controller.enabled
    assert controller.state == TrackingState.FAULT


def test_stale_frame_stops_and_does_not_move():
    controller, operator = moving()
    status = see(controller, person(*RIGHT), age=2.0)
    assert operator.names() == ["polar_stop"]
    assert status.state == TrackingState.WAITING_FEEDBACK


def test_stale_frame_never_starts_motion():
    controller, operator = enabled()
    see(controller, person(*RIGHT), age=2.0)
    assert operator.calls == []


def test_controller_fault_stops_motion():
    controller, operator = moving()
    operator.fault = "IMPACT"
    status = see(controller, person(*RIGHT))
    assert operator.names() == ["polar_stop"]
    assert status.state == TrackingState.FAULT


def test_lost_operator_connection_stops_motion_on_next_frame():
    controller, operator = moving()
    operator.is_connected = False
    see(controller, person(*RIGHT))
    assert operator.motion() == []
    assert not controller.is_currently_moving


def test_old_or_repeated_observations_are_ignored():
    controller, operator = enabled()
    controller.update(W, H, [person(*RIGHT)], observation_time=time.monotonic(), observation_seq=5)
    operator.calls.clear()
    controller.update(W, H, [person(*LEFT)], observation_time=time.monotonic(), observation_seq=5)
    controller.update(W, H, [person(*LEFT)], observation_time=time.monotonic(), observation_seq=4)
    assert operator.calls == []


# The 60 Hz motion service, which runs independently of inference


def test_service_refreshes_motion_while_frames_are_current():
    controller, operator = moving()
    controller.service_motion(now=controller.last_motion_refresh + 0.2)
    assert operator.motion()[0][:3] == ("tracking", 1, 0)
    assert controller.is_currently_moving


def test_service_stops_when_camera_updates_stop():
    controller, operator = moving()
    controller.service_motion(now=time.monotonic() + 2.0)
    assert operator.names() == ["polar_stop"]


def test_service_stops_on_fault_without_waiting_for_a_frame():
    controller, operator = moving()
    operator.fault = "IMPACT"
    controller.service_motion()
    assert operator.names() == ["polar_stop"]


def test_service_stops_when_operator_disconnects():
    controller, _ = moving()
    controller.operator.is_connected = False
    controller.service_motion()
    assert not controller.is_currently_moving


def test_service_stops_when_operator_rejects_the_refresh():
    controller, operator = moving()
    operator.accept = False
    controller.service_motion(now=controller.last_motion_refresh + 0.2)
    assert not controller.is_currently_moving
    assert operator.names()[-1] == "polar_stop"


# Joint limits


def test_fresh_base_count_at_limit_blocks_motion_toward_it():
    controller, operator = enabled()
    operator.set_counts(base=5000)
    status = see(controller, person(*RIGHT))
    assert status.state == TrackingState.LIMIT_REACHED
    assert operator.motion() == []


def test_base_limit_still_allows_moving_away():
    controller, operator = enabled()
    operator.set_counts(base=5000)
    see(controller, person(*LEFT))
    assert operator.motion()[0][:3] == ("tracking", -1, 0)


def test_stale_counts_do_not_block_motion():
    controller, operator = enabled()
    operator.set_counts(base=5000, age=10.0)
    see(controller, person(*RIGHT))
    assert operator.motion()[0][:3] == ("tracking", 1, 0)


# Configuration


@pytest.mark.parametrize("ratio", [0.04, 0.81, True, "0.3", float("nan")])
def test_bad_centering_ratio_is_rejected(ratio):
    controller, _ = make()
    with pytest.raises(ValueError):
        controller.set_acceptable_ratio(ratio)
    assert controller.acceptable_ratio == 0.25


@pytest.mark.parametrize("ratio", [0.05, 0.3, 0.8])
def test_centering_ratio_bounds_are_inclusive(ratio):
    controller, _ = make()
    controller.set_acceptable_ratio(ratio)
    assert controller.acceptable_ratio == ratio


@pytest.mark.parametrize("kwargs", [
    {"acceptable_ratio": 0.0},
    {"acceptable_ratio": 1.0},
    {"min_pulse": 0},
    {"min_pulse": 0.2, "max_base_pulse": 0.1},
])
def test_inconsistent_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        TrackingController(FakeOperator(), **kwargs)


def test_deadband_is_centered_on_the_eye_line():
    controller, _ = make()
    assert controller.calculate_acceptable_box(W, H) == (240, 100, 400, 220)


@pytest.mark.parametrize("axis", ["base", "pitch"])
@pytest.mark.parametrize("error", [-1.0, 0.0, 0.5, 1.0, 50.0])
def test_jog_interval_fits_the_wire_format(axis, error):
    # Sent as an unsigned byte; Operator expects 10..200 ms.
    assert 10 <= TrackingController.jog_interval(axis, error) <= 200


def test_larger_error_jogs_faster():
    assert TrackingController.jog_interval("base", 1.0) < TrackingController.jog_interval("base", 0.1)
