"""Test doubles shared by the test suite. Nothing here talks to hardware or the network."""

import time

from detector import Detection
from operator_client import RobotTelemetry


class FakeOperator:
    """Stands in for OperatorClient and records every command the tracker sends."""

    host, port = "fake-operator", 0

    def __init__(self, *, connected=True, fault=None, accept=True):
        self.is_connected = connected
        self.fault = fault
        self.accept = accept  # what every command returns, like a dispatched/failed send
        self.telemetry = RobotTelemetry()
        self.calls = []

    # State the controller reads
    def get_fault(self):
        return self.fault

    def get_telemetry(self):
        return self.telemetry

    def set_counts(self, *, base=0, shoulder=0, elbow=0, wrist_pitch=0, wrist_roll=0, age=0.0):
        self.telemetry = RobotTelemetry(base, shoulder, elbow, wrist_pitch, wrist_roll,
                                        last_updated_monotonic=time.monotonic() - age, has_received=True)

    def command_receipt(self):
        return None

    def get_controller_profile(self):
        return "native"

    # Commands
    def _record(self, *call):
        self.calls.append(call)
        return self.accept

    def erv_enable_control(self):
        return self._record("enable_control")

    def erv_set_speed_percent(self, percent):
        return self._record("speed", percent)

    def tracking_jog_start(self, azimuth, altitude, interval_ms):
        return self._record("tracking", azimuth, altitude, interval_ms)

    def polar_pan_continuous_start(self, azimuth, altitude):
        return self._record("polar", azimuth, altitude)

    def polar_pan_continuous_stop(self):
        return self._record("polar_stop")

    def joint_jog_start(self, axis, direction):
        return self._record("joint", axis, direction)

    def joint_jog_stop(self):
        return self._record("joint_stop")

    def request_telemetry(self):
        return self._record("request_telemetry")

    def send_command(self, command, payload=b""):
        return self._record("send", command, payload)

    def clear_fault(self):
        return self._record("clear_fault")

    def home(self, delay_ms=0):
        return self._record("home")

    def names(self):
        return [call[0] for call in self.calls]

    def motion(self):
        """Calls that start or refresh motion (as opposed to stops and setup)."""
        return [call for call in self.calls if call[0] in ("tracking", "polar", "joint")]


def person(x, y, box=None, confidence=0.9):
    """A detection whose aim point is (x, y)."""
    box = box or (x - 40, y - 30, x + 40, y + 200)
    return Detection(box, confidence, 0, "person", aim_point=(x, y))


class FakeClock:
    def __init__(self, now=100.0):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds
