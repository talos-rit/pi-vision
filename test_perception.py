"""Everything between a camera frame and a detection: pacing, pose, motion compensation, publishing."""

import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fakes import FakeClock, person
from inference_rate import InferenceRate
from main import PoseTuning, _update_pose_tuning
from motion_compensation import compensate
from perception import PerceptionOnlyOperator, PerceptionStore

MODEL = Path(__file__).parent / "yolo11n-pose-320.onnx"


# Inference pacing


def test_unlimited_rate_never_waits():
    rate = InferenceRate(0)
    rate.started()
    assert rate.delay() == 0


def test_rate_spaces_starts_without_catching_up():
    clock = FakeClock()
    rate = InferenceRate(4, clock=clock)
    rate.started()
    assert rate.delay() == pytest.approx(0.25)
    clock.advance(10)  # a long stall must not queue extra inferences
    assert rate.delay() == 0
    rate.started()
    assert rate.delay() == pytest.approx(0.25)


@pytest.mark.parametrize("fps", [-1, float("inf"), float("nan")])
def test_bad_rate_is_rejected(fps):
    with pytest.raises(ValueError):
        InferenceRate(fps)


# Pose model


@pytest.fixture(scope="module")
def pose():
    from pose import PoseDetector

    return PoseDetector(str(MODEL))


def test_pose_model_loads_and_runs(pose):
    assert pose.infer_size == (320, 320)
    assert pose.detect(np.zeros((480, 640, 3), np.uint8)) == []
    assert pose.healthy


def test_missing_pose_model_fails_startup(tmp_path):
    from pose import PoseDetector

    with pytest.raises(RuntimeError):
        PoseDetector(str(tmp_path / "missing.onnx"))


def keypoints(*visible):
    points = np.zeros((17, 3), np.float32)
    for index in visible:
        points[index] = (100 + index, 50 + index, 0.9)
    return points


def test_head_aim_prefers_the_eyes(pose):
    assert pose._head_aim(keypoints(1, 2, 5, 6), (0, 0, 200, 400)) == pytest.approx((101.5, 51.5))


def test_head_aim_falls_back_to_the_box_without_a_face(pose):
    assert pose._head_aim(keypoints(5, 6), (0, 0, 200, 400)) == pytest.approx((100, 32))


def test_head_aim_needs_a_shoulder_or_hip_pair(pose):
    # The pair check was loosened to "either point" while debugging (see the comment in
    # pose.py). A single visible shoulder then makes things like doors count as people.
    assert pose._head_aim(keypoints(0, 5), (0, 0, 200, 400)) is None


# Motion compensation


def textured(width=640, height=480, seed=0):
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (height // 8, width // 8), np.uint8)
    gray = np.kron(small, np.ones((8, 8), np.uint8))
    return np.dstack([gray] * 3)


def test_compensation_follows_image_motion():
    before = textured()
    after = np.roll(before, (8, 16), axis=(0, 1))
    moved, = compensate(before, after, [person(320, 200, box=(200, 100, 440, 400))])
    assert moved.center == pytest.approx((336, 208), abs=2)
    assert moved.box == pytest.approx((216, 108, 456, 408), abs=2)


@pytest.mark.parametrize("after", [np.zeros((480, 640, 3), np.uint8), np.zeros((240, 320, 3), np.uint8)])
def test_compensation_gives_up_without_texture_or_matching_frames(after):
    assert compensate(textured(), after, [person(320, 200, box=(200, 100, 440, 400))]) is None


def test_compensation_without_detections():
    assert compensate(textured(), textured(), []) is None


# Publishing


def sample(sequence=1):
    return SimpleNamespace(frame=np.zeros((480, 640, 3), np.uint8), sequence=sequence,
                           captured_monotonic=time.monotonic())


def test_snapshot_reports_the_latest_sample():
    store = PerceptionStore()
    store.publish(sample(1), [person(10, 20)], 0.1)
    store.publish(sample(2), [person(30, 40)], 0.1)
    snapshot = store.snapshot()["sample"]
    assert snapshot["sequence"] == 2
    assert snapshot["detections"][0]["aim_point"] == (30, 40)
    assert (snapshot["width"], snapshot["height"]) == (640, 480)
    assert snapshot["age_s"] >= 0


def test_paused_perception_publishes_nothing():
    store = PerceptionStore()
    store.publish(sample(), [person(10, 20)], 0.1)
    store.set_enabled(False)
    store.publish(sample(2), [person(10, 20)], 0.1)
    assert store.snapshot()["sample"] is None


def test_perception_only_operator_cannot_be_used_for_motion():
    operator = PerceptionOnlyOperator()
    assert not operator.is_connected
    assert operator.get_fault()


# Pose tuning from the dashboard


def test_pose_tuning_updates_and_validates():
    import threading

    tuning = PoseTuning()
    lock = threading.Lock()
    assert _update_pose_tuning(tuning, lock, {"roi_x": 0.25, "roi_w": 0.5})["roi_x"] == 0.25
    for bad in ({"roi_x": 0.75}, {"person_confidence": 2}, {"roi_w": 0}):
        with pytest.raises(ValueError):
            _update_pose_tuning(tuning, lock, bad)
    with pytest.raises(TypeError):
        _update_pose_tuning(tuning, lock, {"unknown": 1})
    assert tuning.roi_x == 0.25 and tuning.roi_w == 0.5
