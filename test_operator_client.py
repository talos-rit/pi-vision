"""OperatorClient: the ICD bytes on the wire and the telemetry coming back."""

import socket
import struct
import threading
import time

import pytest

from operator_client import OperatorClient
from operator_faults import OperatorFaultLog


class Wire:
    def __init__(self):
        self.packets = []

    def sendall(self, data):
        self.packets.append(bytes(data))


def connected():
    client = OperatorClient(auto_connect=False)
    client.socket, client.is_connected = Wire(), True
    return client


def parse(packet):
    command_id, reserved, command, length = struct.unpack(">IH2H", packet[:10])
    payload, checksum = packet[10:-1], packet[-1]
    return command_id, reserved, command, length, payload, checksum


# Packet framing


def test_packet_layout_and_checksum():
    client = connected()
    assert client.send_command(3, b"\x01\xff")
    packet, = client.socket.packets
    command_id, reserved, command, length, payload, _ = parse(packet)
    assert (command_id, reserved, command, length, payload) == (2, 0, 3, 2, b"\x01\xff")
    xor = 0
    for byte in packet:
        xor ^= byte
    assert xor == 0  # the trailing byte is the XOR of everything before it


def test_command_ids_advance_by_two_and_wrap():
    client = connected()
    client.command_counter = 0xFFFFFFFE
    client.send_command(4)
    client.send_command(4)
    assert [parse(p)[0] for p in client.socket.packets] == [0, 2]


def test_send_without_connection_fails_and_is_reported():
    client = OperatorClient(auto_connect=False)
    assert not client.send_command(4)
    assert client.command_receipt()["last_failed"] is True


@pytest.mark.parametrize("call, command, payload", [
    (lambda c: c.polar_pan_continuous_start(-1, 1), 3, b"\xff\x01"),
    (lambda c: c.polar_pan_continuous_stop(), 4, b""),
    (lambda c: c.home(), 2, bytes(4)),
    (lambda c: c.tracking_jog_start(1, -1, 50), 8, b"\x06" + bytes(4) + b"\x01\xff\x32"),
    (lambda c: c.joint_jog_start(3, -1), 8, b"\x01" + bytes(4) + b"\x03\xff"),
    (lambda c: c.joint_jog_stop(), 8, b"\x02" + bytes(4)),
    (lambda c: c.erv_enable_control(), 8, b"\x04" + bytes(4)),
    (lambda c: c.erv_set_speed_percent(20), 8, b"\x05" + bytes(4) + b"\x14"),
])
def test_command_payloads(call, command, payload):
    client = connected()
    call(client)
    _, _, sent_command, length, sent_payload, _ = parse(client.socket.packets[0])
    assert (sent_command, sent_payload, length) == (command, payload, len(payload))


@pytest.mark.parametrize("requested, sent", [(0, 1), (-5, 1), (150, 100)])
def test_speed_is_clamped(requested, sent):
    client = connected()
    client.erv_set_speed_percent(requested)
    assert parse(client.socket.packets[0])[4][-1] == sent


@pytest.mark.parametrize("axis, direction", [(1, 1), (4, 1), (3, 0), (2, 2)])
def test_invalid_joint_jog_is_never_sent(axis, direction):
    client = connected()
    assert not client.joint_jog_start(axis, direction)
    assert client.socket.packets == []


# Lines from Operator


@pytest.mark.parametrize("line", ["TELP 10 -20 30 -40 50", "TEL 10 -20 30 -40 50 extra", "TELP 10 -20 30 -40 50\x00"])
def test_telemetry_lines_update_counts(line):
    client = OperatorClient(auto_connect=False)
    client._handle_telemetry_line(line)
    telemetry = client.get_telemetry()
    assert (telemetry.base, telemetry.shoulder, telemetry.elbow, telemetry.wrist_pitch, telemetry.wrist_roll) == (
        10, -20, 30, -40, 50)
    assert telemetry.is_fresh(1.0)


@pytest.mark.parametrize("line", ["TELP 1 2 3", "TELP a b c d e", "TELPX 1 2 3 4 5", ""])
def test_malformed_telemetry_is_ignored(line):
    client = OperatorClient(auto_connect=False)
    client._handle_telemetry_line(line)
    assert not client.get_telemetry().has_received
    assert client.get_fault() is None


def test_telemetry_goes_stale():
    client = OperatorClient(auto_connect=False)
    client._handle_telemetry_line("TELP 1 2 3 4 5")
    assert not client.get_telemetry().is_fresh(1.0, now=time.monotonic() + 2)


@pytest.mark.parametrize("line", ["IMPACT ON AXIS 2", "Control Disabled", "error 23", "AXIS NOT FOUND"])
def test_faults_latch_until_cleared(line):
    client = connected()
    client._handle_telemetry_line(line)
    client._handle_telemetry_line("TELP 1 2 3 4 5")
    assert client.get_fault() == line
    assert client.clear_fault()
    assert client.get_fault() is None


def test_fault_stays_latched_if_the_clear_is_not_sent():
    client = OperatorClient(auto_connect=False)
    client._handle_telemetry_line("IMPACT")
    assert not client.clear_fault()
    assert client.get_fault() == "IMPACT"


@pytest.mark.parametrize("line, profile", [
    ("PROFILE native", "native"),
    ("PROFILE esp-one-axis", "esp-one-axis"),
    ("PROFILE something-else", None),
])
def test_controller_profile(line, profile):
    client = connected()
    client._handle_telemetry_line(line)
    assert client.get_controller_profile() == profile


def test_profile_is_forgotten_when_operator_stops_reporting_it(monkeypatch):
    client = connected()
    client._handle_telemetry_line("PROFILE native")
    later = time.monotonic() + 5
    monkeypatch.setattr("operator_client.time.monotonic", lambda: later)
    assert client.get_controller_profile() is None


# Over a real socket


@pytest.fixture
def operator_server():
    server = socket.create_server(("127.0.0.1", 0))
    accepted = []
    thread = threading.Thread(target=lambda: accepted.append(server.accept()[0]), daemon=True)
    thread.start()
    yield server.getsockname()[1], accepted, thread
    for conn in accepted:
        conn.close()
    server.close()


def wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_acks_and_telemetry_share_the_stream(operator_server, tmp_path):
    port, accepted, thread = operator_server
    client = OperatorClient(port=port, auto_connect=False)
    client._fault_log = OperatorFaultLog(tmp_path / "missing.log")
    client.start()
    try:
        thread.join(timeout=5)
        assert wait_for(lambda: client.is_connected)
        assert client.send_command(4)
        conn = accepted[0]
        received = conn.recv(64)
        assert parse(received)[2] == 4
        # ACK tokens arrive both NUL-terminated and as lines, sometimes split across reads.
        conn.sendall(b"ACK\x00TELP 1 2 3 4 5\nAC")
        conn.sendall(b"K\nPROFILE native\n")
        assert wait_for(lambda: client.command_receipt()["acked"] == 2)
        assert wait_for(lambda: client.get_telemetry().has_received)
        assert client.get_telemetry().base == 1
        assert wait_for(lambda: client.get_controller_profile() == "native")
        conn.close()
        assert wait_for(lambda: not client.is_connected)
    finally:
        client.stop()


# Operator's log file, for Operator builds that only log ACL faults


def test_fault_log_reports_new_acl_faults_only(tmp_path):
    log = tmp_path / "operator.log"
    log.write_text("ACL RX: IMPACT old\n")
    faults = OperatorFaultLog(log)
    assert faults.poll() == ["IMPACT old"]  # the tail at startup is read once
    with log.open("a") as out:
        out.write("ACL RX: OK\nsomething ERROR unrelated\nACL RX: Control Disabled\nACL RX: IMP")
    assert faults.poll() == ["Control Disabled"]
    with log.open("a") as out:
        out.write("ACT 2\n")
    assert faults.poll() == ["IMPACT 2"]
    assert faults.poll() == []


def test_fault_log_follows_rotation(tmp_path):
    log = tmp_path / "operator.log"
    log.write_text("x" * 100 + "\n")
    faults = OperatorFaultLog(log)
    faults.poll()
    log.write_text("ACL RX: ERROR 5\n")  # truncated and rewritten
    assert faults.poll() == ["ERROR 5"]


def test_missing_fault_log_is_quiet(tmp_path):
    assert OperatorFaultLog(tmp_path / "nope.log").poll() == []
