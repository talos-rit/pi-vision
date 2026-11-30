"""HTTP API, as Commander and the dashboard see it."""

import pytest
from fastapi.testclient import TestClient

from control_api import ControlLease
from controller import ControllerStatus, TrackingController
from fakes import FakeOperator
from perception import PerceptionStore
from web_server import create_app

OWNER = "commander-a"
OTHER = "commander-b"


def client(*, edge=True, standalone=False, perception=True, operator=None):
    operator = operator or FakeOperator()
    controller = TrackingController(operator, acceptable_ratio=0.25, continuous_tracking=True)
    lease = ControlLease(controller, operator) if edge else None
    app = create_app(
        controller=controller,
        detector=object(),
        operator=operator,
        get_latest_frame=lambda: None,
        get_latest_status=ControllerStatus,
        perception=PerceptionStore() if perception else None,
        standalone_control=standalone,
        control_lease=lease,
    )
    http = TestClient(app)
    http.controller, http.lease, http.operator = controller, lease, operator
    return http


def arm(http, owner=OWNER, **extra):
    return http.put("/api/v1/control/lease", json={"owner": owner, "enabled": True, **extra})


# Smoke


def test_dashboard_and_status_render():
    http = client()
    assert http.get("/").status_code == 200
    body = http.get("/api/status").json()
    assert body["control_owner"] == "pivision-edge"
    assert body["edge_control"]["enabled"] is False


def test_observations_have_a_versioned_schema():
    body = client().get("/api/v1/observations").json()
    assert body["schema_version"] == 1
    assert body["sample"] is None


# Modes


@pytest.mark.parametrize("method, path", [
    ("get", "/api/v1/control/status"),
    ("put", "/api/v1/control/lease"),
    ("put", "/api/v1/control/tuning"),
    ("post", "/api/v1/control/commands"),
])
def test_edge_endpoints_need_edge_control(method, path):
    http = client(edge=False)
    kwargs = {} if method == "get" else {"json": {}}
    assert getattr(http, method)(path, **kwargs).status_code == 409


@pytest.mark.parametrize("path", [
    "/api/tracking/enable",
    "/api/tracking/toggle",
    "/api/command/home",
    "/api/command/enable_control",
    "/api/command/set_speed",
])
def test_legacy_robot_commands_need_standalone_control(path):
    http = client()
    assert http.post(path).status_code == 409
    assert http.operator.calls == []


@pytest.mark.parametrize("path", ["/api/command/stop", "/api/tracking/disable"])
def test_stop_always_works(path):
    http = client()
    arm(http)
    assert http.post(path).status_code == 200
    assert not http.controller.enabled


# Lease endpoint


def test_arm_renew_release():
    http = client()
    assert arm(http).json()["owner"] == OWNER
    renewed = http.put("/api/v1/control/lease", json={"owner": OWNER, "enabled": True, "renew": True})
    assert renewed.status_code == 200
    released = http.put("/api/v1/control/lease", json={"owner": OWNER, "enabled": False})
    assert released.json()["owner"] is None
    assert not http.controller.enabled


def test_arm_applies_speed_and_observation_age():
    http = client()
    arm(http, speed_percent=45, max_observation_age_s=0.5)
    assert http.controller.speed_percent == 45
    assert http.controller.max_observation_age == 0.5
    assert ("speed", 45) in http.operator.calls


@pytest.mark.parametrize("extra", [
    {"speed_percent": 0},
    {"speed_percent": 101},
    {"speed_percent": 50.0},
    {"max_observation_age_s": 0.01},
    {"max_observation_age_s": 2},
])
def test_arm_rejects_out_of_range_settings(extra):
    http = client()
    assert arm(http, **extra).status_code == 422
    assert not http.controller.enabled


def test_arm_rejects_bad_limits():
    http = client()
    assert arm(http, elbow_limits=[5, -5]).status_code == 422


def test_second_commander_is_refused():
    http = client()
    arm(http)
    assert arm(http, OTHER).status_code == 409
    assert http.lease.owner == OWNER


def test_second_commander_cannot_change_axes_or_limits():
    # The lease body's vertical-axis switches and joint limits are applied before the
    # ownership check, so a refused request still reconfigures the owner's tracking.
    http = client()
    arm(http, vertical_axes={"elbow": True, "shoulder": False, "polar_vertical": False},
        elbow_limits=[-100, 100])
    response = arm(http, OTHER, vertical_axes={"elbow": False, "shoulder": True, "polar_vertical": True},
                   elbow_limits=None)
    assert response.status_code == 409
    assert (http.controller.track_elbow, http.controller.track_shoulder, http.controller.track_polar_vertical) == (
        True, False, False)
    assert http.controller.elbow_limits == (-100, 100)


def test_pausing_perception_revokes_the_lease():
    http = client()
    arm(http)
    assert http.put("/api/v1/perception", json={"enabled": False}).status_code == 200
    assert http.lease.owner is None
    assert not http.controller.enabled


@pytest.mark.parametrize("body", [{}, {"enabled": "no"}, {"enabled": False, "extra": 1}])
def test_perception_toggle_validates_its_body(body):
    assert client().put("/api/v1/perception", json=body).status_code == 422


# Manual commands


def test_manual_command_is_forwarded():
    http = client()
    response = http.post("/api/v1/control/commands", json={"command": 4, "payload_hex": ""})
    assert response.json() == {"dispatched": True}
    assert http.operator.calls == [("send", 4, b"")]


@pytest.mark.parametrize("body", [
    {"command": "4", "payload_hex": ""},
    {"command": 4, "payload_hex": "zz"},
    {"command": 4},
    {"payload_hex": ""},
])
def test_malformed_manual_command_is_rejected(body):
    http = client()
    assert http.post("/api/v1/control/commands", json=body).status_code == 422
    assert http.operator.calls == []
