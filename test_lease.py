"""ControlLease: Commander's expiring permission for the Pi to move the arm on its own."""

import pytest
from fastapi import HTTPException

from control_api import ControlLease
from controller import TrackingController, TrackingState
from fakes import FakeClock, FakeOperator, person

OWNER = "commander-a"
OTHER = "commander-b"


def make(operator=None):
    operator = operator or FakeOperator()
    clock = FakeClock()
    controller = TrackingController(operator, acceptable_ratio=0.25, continuous_tracking=True)
    return ControlLease(controller, operator, clock=clock), controller, operator, clock


def armed():
    lease, controller, operator, clock = make()
    lease.update(OWNER, True)
    operator.calls.clear()
    return lease, controller, operator, clock


def status_code(call, *args):
    with pytest.raises(HTTPException) as error:
        call(*args)
    return error.value.status_code


# Arming and releasing


def test_arming_enables_tracking_for_one_ttl():
    lease, controller, _, _ = make()
    status = lease.update(OWNER, True)
    assert controller.enabled
    assert status["owner"] == OWNER
    assert status["lease_remaining_s"] == pytest.approx(1.5)


@pytest.mark.parametrize("owner, enabled", [
    ("short", True),
    ("x" * 129, True),
    (None, True),
    (12345678, True),
    (OWNER, "yes"),
    (OWNER, 1),
])
def test_malformed_requests_are_rejected(owner, enabled):
    lease, controller, _, _ = make()
    assert status_code(lease.update, owner, enabled) == 422
    assert not controller.enabled


def test_arming_fails_when_the_controller_refuses():
    lease, controller, _, _ = make(FakeOperator(fault="IMPACT"))
    assert status_code(lease.update, OWNER, True) == 409
    assert lease.owner is None
    assert not controller.enabled


def test_release_disables_tracking():
    lease, controller, _, _ = armed()
    lease.update(OWNER, False)
    assert lease.owner is None
    assert not controller.enabled


# Expiry


def test_lease_expires_after_ttl():
    lease, controller, _, clock = armed()
    clock.advance(1.49)
    lease.service()
    assert controller.enabled
    clock.advance(0.02)
    lease.service()
    assert not controller.enabled
    assert lease.owner is None
    assert "expired" in controller.last_thought


def test_expiry_stops_motion():
    lease, controller, operator, clock = armed()
    controller.update(640, 480, [person(600, 160)])
    assert controller.is_currently_moving
    clock.advance(2)
    lease.service()
    assert not controller.is_currently_moving
    assert operator.names()[-1] == "polar_stop"


def test_renewal_extends_the_lease():
    lease, controller, _, clock = armed()
    clock.advance(1.0)
    lease.update(OWNER, True, renew=True)
    clock.advance(1.0)
    lease.service()
    assert controller.enabled


def test_renewal_cannot_revive_an_expired_lease():
    lease, controller, _, clock = armed()
    clock.advance(2)
    assert status_code(lease.update, OWNER, True, True) == 409
    assert not controller.enabled


def test_renewal_cannot_revive_tracking_that_stopped_for_another_reason():
    lease, controller, _, _ = armed()
    controller.fail_closed("detector crashed")
    assert status_code(lease.update, OWNER, True, True) == 409


def test_lease_cleanup_keeps_the_reason_tracking_failed():
    # main.py runs lease.service() at 60 Hz. When the detector fails closed, Commander
    # should see why, not "Tracking disabled by operator".
    lease, controller, _, _ = armed()
    controller.fail_closed("detector crashed")
    lease.service()
    status = lease.status()
    assert status["state"] == TrackingState.FAULT.value
    assert status["last_thought"] == "detector crashed"


def test_explicit_rearm_after_expiry_works():
    lease, controller, _, clock = armed()
    clock.advance(2)
    lease.service()
    lease.update(OWNER, True)
    assert controller.enabled


# A second Commander


@pytest.mark.parametrize("enabled", [True, False])
def test_another_commander_cannot_take_or_drop_the_lease(enabled):
    lease, controller, _, _ = armed()
    assert status_code(lease.update, OTHER, enabled) == 409
    assert lease.owner == OWNER
    assert controller.enabled


def test_another_commander_can_arm_once_the_lease_expires():
    lease, _, _, clock = armed()
    clock.advance(2)
    lease.update(OTHER, True)
    assert lease.owner == OTHER


def test_another_commander_cannot_retune():
    lease, controller, _, _ = armed()
    assert status_code(lease.tune, OTHER, 0.5) == 409
    assert controller.acceptable_ratio == 0.25


def test_bad_tuning_is_rejected():
    lease, controller, _, _ = armed()
    assert status_code(lease.tune, OWNER, 0.9) == 422
    assert controller.acceptable_ratio == 0.25


def test_owner_can_retune_without_rearming():
    lease, controller, _, _ = armed()
    lease.tune(OWNER, 0.5)
    assert controller.acceptable_ratio == 0.5
    assert lease.owner == OWNER and controller.enabled


# Manual commands


HARDWARE = b"\0\0\0\0"  # reserved uint32 after the hardware subcommand
ALLOWED = [
    (0, b""),                               # handshake
    (1, bytes(16)),                         # polar pan discrete
    (2, bytes(4)),                          # home
    (3, b"\x01\x00"),                       # polar pan continuous start
    (4, b""),                               # polar pan continuous stop
    (8, b"\x01" + HARDWARE + b"\x03\x01"),  # joint jog
    (8, b"\x02" + HARDWARE),                # stop joint
    (8, b"\x03" + HARDWARE + bytes(12)),    # joint move
    (8, b"\x05" + HARDWARE + b"\x14"),      # speed
]


@pytest.mark.parametrize("command, payload", ALLOWED)
def test_allowlisted_commands_are_forwarded(command, payload):
    lease, _, operator, _ = make()
    assert lease.manual_command(command, payload) == {"dispatched": True}
    assert operator.calls == [("send", command, payload)]


@pytest.mark.parametrize("command, payload", [
    (3, b"\x01"),                            # wrong length
    (5, bytes(8)),                           # not allowlisted
    (10, b"\x14"),                           # not allowlisted
    (8, b"\x01"),                            # truncated envelope
    (8, b"\x01\x00\x00\x00\x01\x03\x01"),    # reserved bytes not zero
    (8, b"\x06" + HARDWARE + b"\x01\x00\x0a"),  # tracking jog is Pi-internal
    (8, b"\x01" + HARDWARE + b"\x03"),       # joint jog missing direction
])
def test_unsupported_commands_never_reach_operator(command, payload):
    lease, _, operator, _ = make()
    assert status_code(lease.manual_command, command, payload) == 422
    assert operator.calls == []


def test_manual_motion_is_refused_while_automation_owns_control():
    lease, _, operator, _ = armed()
    assert status_code(lease.manual_command, 3, b"\x01\x00") == 409
    assert operator.calls == []


def test_handshake_is_allowed_while_automation_owns_control():
    lease, _, operator, _ = armed()
    lease.manual_command(0, b"")
    assert operator.calls == [("send", 0, b"")]


@pytest.mark.parametrize("command, payload", [(4, b""), (2, bytes(4)), (8, b"\x02" + HARDWARE)])
def test_stop_and_home_take_control_back(command, payload):
    lease, controller, operator, _ = armed()
    lease.manual_command(command, payload)
    assert lease.owner is None
    assert not controller.enabled
    assert operator.calls[-1] == ("send", command, payload)


def test_enable_control_clears_the_latched_fault():
    lease, _, operator, _ = make()
    lease.manual_command(8, b"\x04" + HARDWARE)
    assert operator.calls == [("clear_fault",)]


def test_unsent_command_is_reported():
    lease, _, _, _ = make(FakeOperator(accept=False))
    assert status_code(lease.manual_command, 4, b"") == 503
