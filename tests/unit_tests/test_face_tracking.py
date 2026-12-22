"""Tests for face-tracking selection, target publication, and thread lifecycle."""

import threading
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from reachy_mini.media.camera_constants import ReachyMiniLiteCamSpecs
from reachy_mini.vision import face_tracking
from reachy_mini.vision.face_tracking import (
    FaceObservation,
    FaceTracker,
    Tracker,
    TrackingTarget,
    _DetectionWorker,
    _PoseHistory,
)

if TYPE_CHECKING:
    from reachy_mini.media.camera_constants import CameraSpecs


def _face(
    bbox: tuple[float, float, float, float],
    right_eye: tuple[float, float],
    left_eye: tuple[float, float],
    nose: tuple[float, float],
    score: float = 0.9,
) -> SimpleNamespace:
    return SimpleNamespace(
        bbox=bbox, right_eye=right_eye, left_eye=left_eye, nose=nose, score=score
    )


def _make_worker() -> tuple[_DetectionWorker, FaceTracker]:
    tracker = FaceTracker()
    worker = _DetectionWorker(
        ReachyMiniLiteCamSpecs(),
        tracker,
        threading.Event(),
        threading.Event(),
    )
    return worker, tracker


def _read_target(tracker: FaceTracker) -> TrackingTarget:
    target = tracker.latest()
    assert target is not None
    return target


# Principal point at (50, 50): a face whose aim point (the middle of its box's
# bottom third) sits there looks straight along the camera axis.
_K = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]])
_D = np.zeros(5)
_CENTERED_FACE = _face(
    (45.0, 40.0, 10.0, 12.0), (48.0, 48.0), (52.0, 48.0), (50.0, 50.0)
)


def test_worker_publishes_the_absolute_look_at_orientation() -> None:
    """A centered face with an identity head pose yields the identity target.

    The camera axis coincides with the head's forward axis for an identity
    pose, so looking at a face on that axis means keeping the identity
    orientation. The gaze trim is the daemon's business, not the detector's.
    """
    worker, tracker = _make_worker()
    tracker.publish_head_pose(np.eye(3))

    worker._process_detections([_CENTERED_FACE], 101, 101, _K, _D)

    target = _read_target(tracker)
    assert target.seq == 1
    assert target.detected is True
    np.testing.assert_allclose(target.rotation, np.eye(3), atol=1e-6)
    assert target.x == pytest.approx(0.0, abs=1e-9)
    assert target.y == pytest.approx(0.0, abs=1e-9)


def test_worker_aims_at_the_box_bottom_third_not_the_nose() -> None:
    """The look-at target follows the bottom third of the box, not the nose.

    The box's bottom-third middle sits on the camera axis while the nose is
    10 px higher, so the target must stay the identity orientation.
    """
    worker, tracker = _make_worker()
    tracker.publish_head_pose(np.eye(3))
    face = _face((45.0, 40.0, 10.0, 12.0), (48.0, 38.0), (52.0, 38.0), (50.0, 40.0))

    worker._process_detections([face], 101, 101, _K, _D)

    target = _read_target(tracker)
    np.testing.assert_allclose(target.rotation, np.eye(3), atol=1e-6)
    assert target.y == pytest.approx(0.0, abs=1e-9)


def test_worker_target_is_absolute_in_the_world_frame() -> None:
    """The same centered face seen from a yawed head yields that yawed orientation."""
    worker, tracker = _make_worker()
    yawed = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    tracker.publish_head_pose(yawed)

    worker._process_detections([_CENTERED_FACE], 101, 101, _K, _D)

    np.testing.assert_allclose(_read_target(tracker).rotation, yawed, atol=1e-6)


def test_worker_without_head_pose_reports_a_miss() -> None:
    """Before the daemon publishes its head pose, a face cannot become a target."""
    worker, tracker = _make_worker()

    worker._process_detections([_CENTERED_FACE], 101, 101, _K, _D)

    target = _read_target(tracker)
    assert target.seq == 1  # the publication still happened
    assert target.detected is False  # but as a miss


def test_worker_publishes_miss_and_increments_seq_without_faces() -> None:
    """Every processed frame publishes, so the daemon can distinguish fresh misses."""
    worker, tracker = _make_worker()
    tracker.publish_head_pose(np.eye(3))

    worker._process_detections([_CENTERED_FACE], 101, 101, _K, _D)
    worker._process_detections([], 101, 101, _K, _D)

    target = _read_target(tracker)
    assert target.seq == 2
    assert target.detected is False
    assert target.x is None


def _seen(face: SimpleNamespace, yaw_deg: float) -> FaceObservation:
    """Return a face observed ``yaw_deg`` to the left in the room."""
    yaw = np.radians(yaw_deg)
    direction = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    return FaceObservation(cast("face_tracking.Face", face), direction)


_BIG = _face((0.0, 0.0, 100.0, 100.0), (10.0, 10.0), (90.0, 10.0), (50.0, 40.0))
_SMALL = _face((0.0, 0.0, 10.0, 10.0), (1.0, 1.0), (9.0, 1.0), (5.0, 4.0))


def test_tracker_acquires_largest_above_min_size() -> None:
    """A fresh track picks the largest face once it clears the size gate."""
    tracker = Tracker(min_area_frac=0.0)
    big, small = _seen(_BIG, 0.0), _seen(_SMALL, 30.0)
    assert tracker.select([big, small], 200, 200) is big


def test_tracker_rejects_specks_on_acquisition() -> None:
    """A too-small detection is ignored so the head won't lock onto distant noise."""
    tracker = Tracker(min_area_frac=0.5)
    assert tracker.select([_seen(_SMALL, 0.0)], 200, 200) is None


def test_tracker_sticks_to_track_and_rejects_far_jump() -> None:
    """Once tracking, the nearest direction wins and a far one is dropped."""
    tracker = Tracker(min_area_frac=0.0, max_jump_deg=20.0)
    here, far = _seen(_SMALL, 0.0), _seen(_BIG, 40.0)
    assert tracker.select([here], 200, 200) is here
    assert tracker.select([here, far], 200, 200) is here
    assert tracker.select([far], 200, 200) is None


def test_tracker_drops_track_after_misses_then_reacquires() -> None:
    """A sustained run of misses drops the track so a new face can be acquired."""
    tracker = Tracker(min_area_frac=0.0, max_jump_deg=10.0, max_misses=1)
    here, far = _seen(_SMALL, 0.0), _seen(_BIG, 40.0)
    assert tracker.select([here], 200, 200) is here
    assert tracker.select([far], 200, 200) is None  # miss 1, track held
    assert tracker.select([far], 200, 200) is None  # miss 2, track dropped
    assert tracker.select([far], 200, 200) is far  # re-acquired


def _yaw_pose(yaw_deg: float) -> np.ndarray:
    yaw = np.radians(yaw_deg)
    pose = np.eye(4)
    pose[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
    return pose


def _face_at_pixel(u: float, size: float = 10.0) -> SimpleNamespace:
    """Return a face whose aim point (bottom third of the box) is at ``(u, 50)``."""
    top = 50.0 - size * face_tracking._AIM_HEIGHT
    return _face(
        (u - size / 2, top, size, size),
        (u - 2.0, top + 2.0),
        (u + 2.0, top + 2.0),
        (u, top + 5.0),
    )


def _pixel_for(yaw_deg: float) -> float:
    """Pixel column of a face ``yaw_deg`` left of a straight head, with ``_K``."""
    return 50.0 - 100.0 * float(np.tan(np.radians(yaw_deg)))


def test_same_person_is_kept_when_the_head_turns() -> None:
    """A still person seen after a 30 degree head turn is the same face.

    In the picture the face jumps across the frame; in the room it has not
    moved. Matching by picture position used to drop it (issue #1624).
    """
    worker, tracker = _make_worker()
    worker._process_detections(
        [_face_at_pixel(_pixel_for(30.0))], 101, 101, _K, _D, np.eye(4)
    )
    assert _read_target(tracker).detected
    # Head turned 30 degrees left: the same person is now at the centre.
    worker._process_detections(
        [_face_at_pixel(50.0)], 101, 101, _K, _D, _yaw_pose(30.0)
    )
    target = _read_target(tracker)
    assert target.detected
    ray = np.array([np.cos(np.radians(30.0)), np.sin(np.radians(30.0)), 0.0])
    np.testing.assert_allclose(target.rotation[:, 0], ray, atol=1e-6)


def test_another_person_far_away_in_the_room_is_not_taken() -> None:
    """With the head still, a face 40 degrees away is not the followed person."""
    worker, tracker = _make_worker()
    worker._process_detections([_face_at_pixel(50.0)], 101, 101, _K, _D, np.eye(4))
    worker._process_detections(
        [_face_at_pixel(_pixel_for(40.0))], 101, 101, _K, _D, np.eye(4)
    )
    assert not _read_target(tracker).detected


def test_while_tracking_the_same_person_wins_over_a_larger_face() -> None:
    """Two people in view: when the head turns, keep the same one.

    In the picture both faces move; matching by picture position could take
    the larger face, here a second person nearer to the robot.
    """
    worker, tracker = _make_worker()
    me, other = 0.0, 35.0
    worker._process_detections(
        [_face_at_pixel(_pixel_for(me)), _face_at_pixel(_pixel_for(other), size=4.0)],
        101,
        101,
        _K,
        _D,
        np.eye(4),
    )
    # The head turns 25 degrees towards the other person, who is now nearer
    # the centre and appears larger (closer to the robot).
    head = _yaw_pose(25.0)
    worker._process_detections(
        [
            _face_at_pixel(_pixel_for(me - 25.0)),
            _face_at_pixel(_pixel_for(other - 25.0), size=20.0),
        ],
        101,
        101,
        _K,
        _D,
        head,
    )
    target = _read_target(tracker)
    assert target.detected
    assert np.degrees(
        np.arctan2(target.rotation[1, 0], target.rotation[0, 0])
    ) == pytest.approx(me, abs=1e-6)


def test_tracker_needs_a_confident_face_to_acquire_but_keeps_a_weaker_one() -> None:
    """A low score is not acquired; once followed, a dip in score keeps the track."""
    tracker = Tracker(min_area_frac=0.0, acquire_score=0.75)
    weak = _seen(SimpleNamespace(**{**vars(_BIG), "score": 0.65}), 0.0)
    strong = _seen(_BIG, 0.0)
    assert tracker.select([weak], 200, 200) is None
    assert tracker.select([strong], 200, 200) is strong
    assert tracker.select([weak], 200, 200) is weak


def test_tracker_acquires_a_weaker_face_backed_by_a_voice() -> None:
    """A face under the score gate is acquired when a voice comes from it."""
    tracker = Tracker(min_area_frac=0.0, acquire_score=0.75)
    weak = _seen(SimpleNamespace(**{**vars(_BIG), "score": 0.61}), 55.0)
    assert tracker.select([weak], 200, 200) is None
    assert tracker.select([weak], 200, 200, voice_yaw=np.radians(60.0)) is weak


def test_tracker_acquires_the_face_nearest_a_voice() -> None:
    """With a recent voice, the face near it wins over a larger one, a far one never."""
    tracker = Tracker(min_area_frac=0.0)
    big_far, small_near = _seen(_BIG, 0.0), _seen(_SMALL, 55.0)
    assert tracker.select([big_far], 200, 200, voice_yaw=np.radians(60.0)) is None
    assert (
        tracker.select([big_far, small_near], 200, 200, voice_yaw=np.radians(60.0))
        is small_near
    )


def test_speech_run_needs_sustained_speech_from_aside() -> None:
    """Speech counts after 0.4 s, as a world yaw, flagged when in view."""
    run = face_tracking._SpeechRun()
    front = np.pi / 2
    aside = np.radians(30.0)  # 60 degrees to the left of the head
    assert run.update(front, True, 0.0, np.eye(3)) is None
    assert run.update(aside, True, 0.0, np.eye(3)) is None
    assert run.update(aside, True, 0.2, np.eye(3)) is None
    heard = run.update(aside, True, 0.5, np.eye(3))
    assert heard is not None
    assert heard[:2] == pytest.approx((np.radians(60.0), 0.0))
    assert not heard[2]
    # A dropout (no speech, a stray angle) up to 0.3 s keeps the run going...
    assert run.update(aside, False, 0.6, np.eye(3)) is None
    assert run.update(front, True, 0.7, np.eye(3)) is None
    assert run.update(aside, True, 0.75, np.eye(3)) is not None
    # ...a longer pause ends it.
    assert run.update(aside, False, 1.0, np.eye(3)) is None
    assert run.update(aside, True, 1.2, np.eye(3)) is None


def test_speech_run_is_placed_from_the_head_and_never_behind() -> None:
    """The head's yaw adds to the voice's; the front/back ambiguity clamps to the side."""
    run = face_tracking._SpeechRun()
    head = _yaw_pose(60.0)[:3, :3]
    aside = np.radians(30.0)
    run.update(aside, True, 0.0, head)
    run.update(aside, True, 0.25, head)
    heard = run.update(aside, True, 0.5, head)
    assert heard is not None
    assert heard[0] == pytest.approx(np.pi / 2)  # 120 degrees, clamped


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def _voice_worker(
    monkeypatch: pytest.MonkeyPatch,
    changes: frozenset[str] = frozenset(),
) -> tuple[_DetectionWorker, FaceTracker, _Clock, list[object]]:
    """Worker with a fake clock and a settable DoA reading."""
    clock = _Clock()
    monkeypatch.setattr(face_tracking.time, "monotonic", clock)
    reading: list[object] = [None]
    tracker = FaceTracker()
    worker = _DetectionWorker(
        ReachyMiniLiteCamSpecs(),
        tracker,
        threading.Event(),
        threading.Event(),
        tracker._pose_history,
        None,
        lambda: reading[0],  # type: ignore[arg-type, return-value]
        changes,
    )
    return worker, tracker, clock, reading


def _frame(
    worker: _DetectionWorker,
    tracker: FaceTracker,
    clock: _Clock,
    reading: list[object],
    t: float,
    faces: list[SimpleNamespace],
    doa_angle: float | None,
    head_yaw_deg: float = 0.0,
) -> TrackingTarget:
    """Process one frame at ``t`` with speech from ``doa_angle`` (None: silence)."""
    clock.now = 100.0 + t
    head = _yaw_pose(head_yaw_deg)
    tracker.publish_head_pose(head[:3, :3], timestamp=clock.now)
    reading[0] = (
        (0.0, False, clock.now) if doa_angle is None else (doa_angle, True, clock.now)
    )
    worker._process_detections(faces, 101, 101, _K, _D, head)
    return _read_target(tracker)


_VOICE_60_LEFT = float(np.radians(30.0))  # head-frame DoA of a voice 60 deg left


def test_a_voice_leads_the_head_when_no_face_is_seen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sustained speech from aside, with no face, becomes a level look toward it."""
    worker, tracker, clock, reading = _voice_worker(monkeypatch)
    targets = [
        _frame(worker, tracker, clock, reading, k / 10, [], _VOICE_60_LEFT)
        for k in range(6)
    ]
    assert not any(t.heard for t in targets[:4])  # under 0.4 s: not yet
    assert targets[-1].heard and not targets[-1].detected
    yaw = np.radians(60.0)
    np.testing.assert_allclose(
        targets[-1].rotation[:, 0], [np.cos(yaw), np.sin(yaw), 0.0], atol=1e-6
    )


def test_speech_in_view_with_no_face_tilts_the_head_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Someone talking above the camera: the head tilts up slowly, then gives up."""
    worker, tracker, clock, reading = _voice_worker(monkeypatch)
    targets = [
        _frame(worker, tracker, clock, reading, k / 10, [], np.pi / 2)
        for k in range(50)
    ]
    heard = [t for t in targets if t.heard]
    assert heard and not any(t.detected for t in targets)
    ups = [float(np.degrees(np.arcsin(t.rotation[2, 0]))) for t in heard]
    assert ups == sorted(ups) and ups[0] < 5.0
    assert ups[-1] == pytest.approx(25.0, abs=1e-6)
    assert not targets[-1].heard  # no face found within 3 s: back to standard


def test_a_short_burst_ahead_does_not_tilt_the_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under a second of speech ahead (the array makes such bursts up) is ignored."""
    worker, tracker, clock, reading = _voice_worker(monkeypatch)
    targets = [
        _frame(
            worker, tracker, clock, reading, k / 10, [], np.pi / 2 if k < 9 else None
        )
        for k in range(20)
    ]
    assert not any(t.heard for t in targets)


def test_a_voice_aside_looks_level_then_up(monkeypatch: pytest.MonkeyPatch) -> None:
    """A side voice with no face: the head turns level first, then tilts up."""
    worker, tracker, clock, reading = _voice_worker(monkeypatch)
    targets = [
        _frame(worker, tracker, clock, reading, k / 10, [], _VOICE_60_LEFT)
        for k in range(40)
    ]
    ups = [float(np.degrees(np.arcsin(t.rotation[2, 0]))) for t in targets if t.heard]
    assert ups[:10] == pytest.approx([0.0] * 10, abs=1e-6)  # first 1 s: level
    assert ups[-1] == pytest.approx(25.0, abs=1e-6)


def test_the_robots_own_noise_never_tilts_the_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Steady "speech" 0.3 rad off the axis (the robot's own noise) is ignored."""
    worker, tracker, clock, reading = _voice_worker(monkeypatch)
    targets = [
        _frame(worker, tracker, clock, reading, k / 10, [], 1.25) for k in range(30)
    ]
    assert not any(t.heard for t in targets)


def test_speech_in_view_never_takes_the_head_from_a_face(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In-view speech (maybe the robot's own speaker) never counts as a conflict."""
    worker, tracker, clock, reading = _voice_worker(monkeypatch)
    edge = _face_at_pixel(_pixel_for(-25.0))
    targets = [
        _frame(worker, tracker, clock, reading, k / 10, [edge], np.radians(60.0))
        for k in range(40)
    ]
    assert all(t.detected for t in targets)


def test_a_face_seen_recently_keeps_the_head_from_a_voice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A face lost less than a second ago keeps the head: the voice waits."""
    worker, tracker, clock, reading = _voice_worker(monkeypatch)
    _frame(worker, tracker, clock, reading, 0.0, [_face_at_pixel(50.0)], None)
    targets = [
        _frame(worker, tracker, clock, reading, k / 10, [], _VOICE_60_LEFT)
        for k in range(1, 13)
    ]
    assert not any(t.heard for t in targets[:9])
    assert targets[-1].heard


def test_a_voice_talking_aside_takes_the_head_from_a_silent_face(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """2 s of speech away from the tracked face turns the head to the talker.

    The silent face is then left alone, and the face found near the voice is
    the one tracked.
    """
    worker, tracker, clock, reading = _voice_worker(monkeypatch)
    silent = _face_at_pixel(50.0)
    targets = [
        _frame(worker, tracker, clock, reading, k / 10, [silent], _VOICE_60_LEFT)
        for k in range(23)
    ]
    first_heard = next(k for k, t in enumerate(targets) if t.heard)
    assert all(t.detected for t in targets[:first_heard])
    assert 20 <= first_heard <= 21  # 2 s after the speech started
    # Still in view, the silent face is not taken back while the voice is fresh.
    assert not targets[-1].detected
    # The head has turned to the talker: now in view (and so no longer
    # "aside"), it is acquired over the silent face.
    talker = _face_at_pixel(50.0)
    silent_now = _face_at_pixel(_pixel_for(-60.0))
    target = _frame(
        worker, tracker, clock, reading, 2.4, [silent_now, talker], None, 60.0
    )
    assert target.detected
    assert np.degrees(
        np.arctan2(target.rotation[1, 0], target.rotation[0, 0])
    ) == pytest.approx(60.0, abs=1e-6)


def test_a_switch_is_followed_by_a_cooldown(monkeypatch: pytest.MonkeyPatch) -> None:
    """After a switch, speech is only counted again once a 3 s cooldown is over.

    Times are multiples of 1/8 s so the sums are exact.
    """
    worker, *_ = _voice_worker(monkeypatch)
    face = _seen(_BIG, 0.0)
    voice = float(np.radians(60.0))
    takes = [worker._voice_takes_over(face, (voice, 0.0, k / 8)) for k in range(60)]
    first = takes.index(True)
    assert first == 16  # 2 s
    assert takes.index(True, first + 1) == 56  # 3 s cooldown, then 2 s again


def test_speech_near_the_face_never_conflicts(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tracked person talking (voice within 30 degrees) never takes the head."""
    worker, *_ = _voice_worker(monkeypatch)
    face = _seen(_BIG, 40.0)
    voice = float(np.radians(60.0))
    assert not any(
        worker._voice_takes_over(face, (voice, 0.0, k / 8)) for k in range(60)
    )


def test_a_voice_with_no_face_stops_pulling_the_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A TV talking aside takes the head once, then is ignored and the face kept."""
    worker, tracker, clock, reading = _voice_worker(monkeypatch)
    silent = _face_at_pixel(50.0)
    targets = [
        _frame(worker, tracker, clock, reading, k / 10, [silent], _VOICE_60_LEFT)
        for k in range(100)
    ]
    assert any(t.heard for t in targets[:30])  # the one takeover
    assert all(t.detected and not t.heard for t in targets[70:])


def test_flickering_speech_from_aside_still_leads_the_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-sentence the array drops readings or flicks to the front: the voice still counts."""
    worker, tracker, clock, reading = _voice_worker(monkeypatch)
    flicker = {1: None, 3: np.pi / 2}
    targets = [
        _frame(
            worker,
            tracker,
            clock,
            reading,
            k / 10,
            [],
            flicker.get(k % 4, _VOICE_60_LEFT),
        )
        for k in range(10)
    ]
    heard = [t for t in targets if t.heard]
    assert heard
    yaw = np.radians(60.0)
    np.testing.assert_allclose(
        heard[-1].rotation[:, 0], [np.cos(yaw), np.sin(yaw), 0.0], atol=1e-6
    )


def test_a_voice_that_paused_is_not_muted(monkeypatch: pytest.MonkeyPatch) -> None:
    """A short sentence and no face found: the same voice is followed when it speaks again."""
    worker, tracker, clock, reading = _voice_worker(monkeypatch)
    for k in range(80):  # 0.7 s of speech, then silence past the search's end
        _frame(
            worker,
            tracker,
            clock,
            reading,
            k / 10,
            [],
            _VOICE_60_LEFT if k < 7 else None,
        )
    targets = [
        _frame(worker, tracker, clock, reading, k / 10, [], _VOICE_60_LEFT)
        for k in range(80, 90)
    ]
    assert any(t.heard for t in targets)


def test_sound_off_ignores_voices(monkeypatch: pytest.MonkeyPatch) -> None:
    """With sound off, speech never leads the head."""
    worker, tracker, clock, reading = _voice_worker(monkeypatch)
    tracker.sound = False
    targets = [
        _frame(worker, tracker, clock, reading, k / 10, [], _VOICE_60_LEFT)
        for k in range(10)
    ]
    assert not any(t.heard for t in targets)


def test_a_doa_reading_is_used_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """The same cached reading seen on two frames counts once."""
    worker, tracker, _, reading = _voice_worker(monkeypatch)
    for t in (100.0, 100.25, 100.5):
        tracker.publish_head_pose(np.eye(3), timestamp=t)
        reading[0] = (_VOICE_60_LEFT, True, t)
        heard = worker._hear()
    assert heard is not None
    assert worker._hear() is None


def _run_worker_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    fake_find: "object | None" = None,
) -> dict[str, object]:
    """Build the worker pipeline with a fake detector; return created elements."""
    pipeline_ready = threading.Event()
    created: dict[str, object] = {}
    element_factory = face_tracking.Gst.ElementFactory
    original_make = element_factory.make

    def fake_make(factory_name: str, name: str | None = None) -> object:
        if factory_name == "v4l2convert" and fake_find is not None:
            raise RuntimeError("No such element: v4l2convert")
        element = original_make(factory_name, name)
        created.setdefault(factory_name, element)
        return element

    class FakeFaceDetector:
        """Signal that the worker pipeline was built successfully."""

        def __init__(self) -> None:
            pipeline_ready.set()

    if fake_find is not None:
        monkeypatch.setattr(element_factory, "find", staticmethod(fake_find))
    monkeypatch.setattr(element_factory, "make", staticmethod(fake_make))
    monkeypatch.setattr(face_tracking, "FaceDetector", FakeFaceDetector)

    worker, _ = _make_worker()
    stop = threading.Event()
    worker._stop = stop
    thread = threading.Thread(target=worker.run, daemon=True)
    thread.start()
    try:
        assert pipeline_ready.wait(5.0)
    finally:
        stop.set()
        thread.join(5.0)
    assert not thread.is_alive()
    return created


def test_worker_falls_back_when_v4l2convert_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing Linux converter falls back to the portable software chain."""
    element_factory = face_tracking.Gst.ElementFactory
    original_find = element_factory.find

    def fake_find(factory_name: str) -> object | None:
        if factory_name == "v4l2convert":
            return None
        return original_find(factory_name)

    created = _run_worker_pipeline(monkeypatch, fake_find=fake_find)
    assert "v4l2convert" not in created
    assert "videoscale" in created
    assert "videoconvert" in created


def test_rate_gate_caps_a_fast_feed_and_passes_a_slow_one() -> None:
    """The gate settles a 30 Hz feed at the cap and passes a slower feed through."""
    gate = face_tracking._RateGate(10.0)
    accepted = [t for t in np.arange(0.0, 2.0, 1 / 30) if gate.ready(float(t))]
    rate = (len(accepted) - 1) / (accepted[-1] - accepted[0])
    assert rate == pytest.approx(10.0, rel=0.05)

    gate = face_tracking._RateGate(10.0)
    slow = [t for t in np.arange(0.0, 2.0, 1 / 5) if gate.ready(float(t))]
    assert len(slow) == 10  # every 5 Hz frame passes


def test_rate_gate_tolerates_jitter_at_the_cap_rate() -> None:
    """Feed jitter at exactly the cap rate must not drop every other frame."""
    gate = face_tracking._RateGate(10.0)
    rng = np.random.default_rng(0)
    times = np.cumsum(0.1 + rng.uniform(-0.005, 0.005, 100))
    accepted = [t for t in times if gate.ready(float(t))]
    assert len(accepted) >= 97


def _sleepy_worker(
    camera_specs: "CameraSpecs",
    tracker: FaceTracker,
    active: threading.Event,
    stop: threading.Event,
    *_extra: object,
) -> None:
    """Stub detector worker: hold until asked to stop."""
    stop.wait(30.0)


def _target(seq: int = 1) -> TrackingTarget:
    return TrackingTarget(
        seq=seq,
        detected=True,
        rotation=np.arange(1.0, 10.0).reshape(3, 3),
        x=0.25,
        y=-0.5,
        face_roll=0.05,
    )


def _emit_one_worker(
    camera_specs: "CameraSpecs",
    tracker: FaceTracker,
    active: threading.Event,
    stop: threading.Event,
    *_extra: object,
) -> None:
    """Stub detector worker: publish one target, then hold."""
    tracker._target = _target()
    stop.wait(30.0)


def test_start_is_idempotent_and_stop_reaps_the_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """start() on a live tracker is a no-op and stop() reliably joins the thread."""
    monkeypatch.setattr(face_tracking, "_worker_entry", _sleepy_worker)
    specs = cast("CameraSpecs", None)
    tracker = FaceTracker()
    tracker.start(specs)
    first = tracker._thread
    assert first is not None and first.is_alive()
    tracker.start(specs)
    assert tracker._thread is first  # no second detector

    tracker.stop()
    assert tracker._thread is None
    assert not first.is_alive()

    tracker.start(specs)  # a stopped tracker can be restarted
    assert tracker._thread is not None and tracker._thread.is_alive()
    tracker.stop()


def test_latest_returns_target_from_detector_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A target published by the worker thread reaches latest() intact."""
    monkeypatch.setattr(face_tracking, "_worker_entry", _emit_one_worker)
    tracker = FaceTracker()
    tracker.start(cast("CameraSpecs", None))
    try:
        deadline = time.monotonic() + 15.0
        target: TrackingTarget | None = None
        while target is None and time.monotonic() < deadline:
            target = tracker.latest()
            time.sleep(0.05)
        assert target is not None
        assert target.detected is True
        np.testing.assert_array_equal(
            target.rotation, np.arange(1.0, 10.0).reshape(3, 3)
        )
        assert (target.x, target.y, target.face_roll) == (0.25, -0.5, 0.05)
    finally:
        tracker.stop()


def test_publish_head_pose_hands_the_worker_a_copy() -> None:
    """The worker sees the published rotation, unaffected by later caller edits."""
    worker, tracker = _make_worker()
    rotation = np.arange(1.0, 10.0).reshape(3, 3)
    tracker.publish_head_pose(rotation)
    rotation[:] = 0.0

    pose = worker._current_head_pose()
    assert pose is not None
    np.testing.assert_array_equal(pose[:3, :3], np.arange(1.0, 10.0).reshape(3, 3))


def test_start_hides_stale_target_from_a_previous_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """start() drops a previous run's target so it is not replayed."""
    monkeypatch.setattr(face_tracking, "_worker_entry", _sleepy_worker)
    tracker = FaceTracker()
    tracker._target = _target(seq=7)
    assert tracker.latest() is not None

    tracker.start(cast("CameraSpecs", None))
    try:
        assert tracker.latest() is None
    finally:
        tracker.stop()


def test_resume_hides_target_published_before_or_during_pause() -> None:
    """A pause then resume must not replay the pre-pause target.

    The clear happens on resume: a detection still running when the pause
    arrives publishes after it, and must be dropped too.
    """
    tracker = FaceTracker()
    tracker.set_active(True)
    tracker._target = _target(seq=3)
    tracker.set_active(False)
    tracker._target = _target(seq=4)  # in-flight detection lands after the pause
    tracker.set_active(True)
    assert tracker.latest() is None


def test_stuck_stop_never_double_spawns(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stop() that times out keeps the thread handle so restarts stay single."""
    release = threading.Event()
    runs: list[threading.Thread] = []

    def fake_worker(
        camera_specs: "CameraSpecs",
        tracker: FaceTracker,
        active: threading.Event,
        stop: threading.Event,
        *_extra: object,
    ) -> None:
        runs.append(threading.current_thread())
        release.wait(10.0)

    monkeypatch.setattr(face_tracking, "_worker_entry", fake_worker)
    # The stub never stops, so stop() always waits out the whole timeout.
    monkeypatch.setattr(FaceTracker, "STOP_JOIN_TIMEOUT_S", 0.1)
    specs = cast("CameraSpecs", None)
    tracker = FaceTracker()
    tracker.start(specs)
    tracker.start(specs)
    assert len(runs) == 1  # start on a running tracker is a no-op

    tracker.stop()  # the stub ignores the stop event, so the join times out
    tracker.start(specs)
    assert len(runs) == 1  # the live thread is kept; no second detector

    release.set()
    runs[0].join(timeout=5.0)
    assert not runs[0].is_alive()
    tracker.start(specs)
    assert len(runs) == 2  # once the thread has exited, restart works
    tracker.stop()


# --- Head pose at the frame's capture time -----------------------------------


def _yaw(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array(
        [[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]]
    )


def _yaw_of(rotation: np.ndarray) -> float:
    return float(np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0])))


def _timed_worker(
    timestamps: dict[int, float],
) -> tuple[_DetectionWorker, FaceTracker, _PoseHistory]:
    tracker = FaceTracker()
    history = _PoseHistory()
    worker = _DetectionWorker(
        ReachyMiniLiteCamSpecs(),
        tracker,
        threading.Event(),
        threading.Event(),
        history,
        lambda offset: timestamps.pop(offset, None),
    )
    return worker, tracker, history


def test_pose_history_interpolates_between_control_ticks() -> None:
    """Between two ticks the orientation is blended and stays a rotation."""
    history = _PoseHistory()
    history.append(10.00, _yaw(0.0))
    history.append(10.02, _yaw(10.0))

    rotation = history.at(10.01)

    assert rotation is not None
    assert _yaw_of(rotation) == pytest.approx(5.0, abs=0.01)
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-9)
    assert np.linalg.det(rotation) == pytest.approx(1.0)


def test_pose_history_edges_and_gaps() -> None:
    """Just past either end uses the nearest tick; further out there is no pose."""
    history = _PoseHistory(edge_s=0.05)
    assert history.at(10.0) is None  # empty

    history.append(10.00, _yaw(0.0))
    history.append(10.02, _yaw(10.0))

    early = history.at(9.97)
    late = history.at(10.06)
    assert early is not None and _yaw_of(early) == pytest.approx(0.0)
    assert late is not None and _yaw_of(late) == pytest.approx(10.0)
    assert history.at(9.90) is None
    assert history.at(10.10) is None


def test_pose_history_keeps_only_its_horizon() -> None:
    """Old ticks are dropped, so memory stays bounded at 50 Hz."""
    history = _PoseHistory(horizon_s=1.0)
    for i in range(500):  # 10 s at 50 Hz
        history.append(100.0 + 0.02 * i, _yaw(0.0))

    assert len(history._entries) <= 52
    assert history.at(100.0) is None
    assert history.at(109.5) is not None


def test_pose_history_never_blends_across_a_gap() -> None:
    """After a tracking pause, a pose 30 s old is not blended with a new one."""
    history = _PoseHistory(edge_s=0.05, max_gap_s=0.1)
    history.append(10.00, _yaw(0.0))
    history.append(40.00, _yaw(30.0))
    history.append(40.02, _yaw(30.0))

    near_new = history.at(39.97)
    assert near_new is not None and _yaw_of(near_new) == pytest.approx(30.0)
    near_old = history.at(10.03)
    assert near_old is not None and _yaw_of(near_old) == pytest.approx(0.0)
    assert history.at(25.0) is None


def test_worker_projects_from_the_capture_time_head_pose() -> None:
    """A frame captured before a head swing is projected from the pre-swing pose.

    The face is straight ahead of the head when the frame is captured (head at
    yaw 0, face centered). By the time the frame arrives the head has swung to
    yaw 20. Projecting from the pose at arrival puts the target at yaw 20,
    past the face; this is the overshoot. The capture-time pose gives yaw 0.
    """
    now = time.monotonic()
    captured = now - 0.12
    worker, tracker, history = _timed_worker({7: captured})
    history.append(captured - 0.01, _yaw(0.0))
    history.append(captured + 0.01, _yaw(0.0))
    history.append(now - 0.01, _yaw(20.0))
    arrival = np.eye(4)
    arrival[:3, :3] = _yaw(20.0)

    frame_time = worker._frame_capture_time(SimpleNamespace(offset=7))
    assert frame_time == pytest.approx(captured - face_tracking._CAPTURE_TIME_LAG_S)
    use, head_pose = worker._frame_head_pose(frame_time, arrival)
    assert use and head_pose is not None
    worker._process_detections([_CENTERED_FACE], 101, 101, _K, _D, head_pose)

    target = _read_target(tracker).rotation
    assert _yaw_of(target) == pytest.approx(0.0, abs=1e-6)

    # Paired with the pose at arrival instead, the same frame lands at yaw 20.
    worker._process_detections([_CENTERED_FACE], 101, 101, _K, _D, arrival)
    target = _read_target(tracker).rotation
    assert _yaw_of(target) == pytest.approx(20.0, abs=1e-6)


def test_frame_capture_time_rejects_unusable_stamps() -> None:
    """No offset, no recorded time, or a time in the future: no capture time."""
    now = time.monotonic()
    worker, _, _ = _timed_worker({1: now + 5.0, 2: now - 0.1})

    none_offset = int(face_tracking.Gst.BUFFER_OFFSET_NONE)
    assert worker._frame_capture_time(SimpleNamespace(offset=none_offset)) is None
    assert worker._frame_capture_time(SimpleNamespace(offset=1)) is None
    assert worker._frame_capture_time(SimpleNamespace(offset=3)) is None
    assert worker._frame_capture_time(SimpleNamespace(offset=2)) == pytest.approx(
        now - 0.1 - face_tracking._CAPTURE_TIME_LAG_S
    )


def test_capture_time_is_moved_back_by_the_measured_camera_lag() -> None:
    """The picture shows the scene about 12 ms before the camera's stamp."""
    now = time.monotonic()
    worker, _, _ = _timed_worker({4: now - 0.2})
    assert face_tracking._CAPTURE_TIME_LAG_S == pytest.approx(0.012)
    assert worker._frame_capture_time(SimpleNamespace(offset=4)) == pytest.approx(
        now - 0.212
    )


def test_untimed_frames_use_the_arrival_pose_until_capture_times_work(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Without capture times ever received, frames use the arrival pose.

    This is a platform whose IPC drops them: tracking keeps working as
    without capture times, with one warning.
    """
    worker, _, _ = _timed_worker({})
    arrival = np.eye(4)

    with caplog.at_level("WARNING", logger=face_tracking.__name__):
        for _ in range(2 * face_tracking._UNTIMED_FRAMES_WARNING):
            use, pose = worker._frame_head_pose(None, arrival)
            assert use and pose is arrival
    assert len([r for r in caplog.records if "no capture time" in r.message]) == 1


def test_untimed_frames_are_skipped_once_capture_times_worked(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Once capture times worked, a frame without a capture-time pose is skipped.

    Pairing it with a later pose is what overshoots. One warning is logged.
    """
    now = time.monotonic()
    worker, _, history = _timed_worker({})
    history.append(now - 0.02, np.eye(3))
    arrival = np.eye(4)

    use, pose = worker._frame_head_pose(now - 0.01, arrival)
    assert use and pose is not None and pose is not arrival

    assert worker._frame_head_pose(None, arrival) == (False, None)
    assert worker._frame_head_pose(now - 30.0, arrival) == (False, None)
    with caplog.at_level("WARNING", logger=face_tracking.__name__):
        for _ in range(2 * face_tracking._UNTIMED_FRAMES_WARNING):
            worker._frame_head_pose(None, arrival)
    assert len([r for r in caplog.records if "are skipped" in r.message]) == 1

    # A timed frame resets the streak.
    use, _ = worker._frame_head_pose(time.monotonic() - 0.005, arrival)
    assert use and worker._untimed_frames == 0


def test_worker_without_capture_times_uses_the_arrival_pose() -> None:
    """Without a timestamp lookup the detector keeps today's behaviour."""
    worker, _ = _make_worker()
    arrival = np.eye(4)

    assert worker._frame_head_pose(None, arrival) == (True, arrival)
    assert worker._frame_capture_time(SimpleNamespace(offset=3)) is None


def test_tracker_records_published_poses_and_forwards_the_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Published poses feed the history, which start() clears and hands on.

    The pose is recorded at its measurement time when given. start() also
    forwards the timestamp lookup to the detector thread.
    """
    received: list[tuple[object, ...]] = []

    def fake_worker(*args: object) -> None:
        received.append(args)

    def lookup(offset: int) -> float | None:
        return None

    monkeypatch.setattr(face_tracking, "_worker_entry", fake_worker)
    tracker = FaceTracker(lookup)
    tracker.publish_head_pose(_yaw(5.0))
    recorded = tracker._pose_history.at(time.monotonic())
    assert recorded is not None and _yaw_of(recorded) == pytest.approx(5.0)
    tracker.publish_head_pose(_yaw(9.0), time.monotonic() + 0.001)
    assert tracker._pose_history._entries[-1][0] > time.monotonic() - 0.01

    tracker.start(cast("CameraSpecs", None))
    tracker.stop()

    assert len(received) == 1
    assert received[0][4] is tracker._pose_history
    assert received[0][5] is lookup
    assert tracker._pose_history.at(time.monotonic()) is None


def test_pose_history_ignores_repeated_or_older_samples() -> None:
    """A repeated reading or an older stamp leaves the history untouched."""
    history = _PoseHistory()
    history.append(10.00, _yaw(0.0))
    history.append(10.02, _yaw(10.0))
    history.append(10.02, _yaw(50.0))  # same reading time
    history.append(10.01, _yaw(50.0))  # older than the newest

    assert [t for t, _ in history._entries] == [10.00, 10.02]
    rotation = history.at(10.01)
    assert rotation is not None and _yaw_of(rotation) == pytest.approx(5.0, abs=0.01)


# Proposed voice changes (REACHY_VOICE_CHANGES), each on its own.


def _pitch_deg(target: TrackingTarget) -> float:
    return float(np.degrees(np.arcsin(target.rotation[2, 0])))


def test_voice_changes_are_read_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Names, "all", and unknown names (ignored) in REACHY_VOICE_CHANGES."""
    monkeypatch.delenv(face_tracking.VOICE_CHANGES_ENV, raising=False)
    assert face_tracking.voice_changes_from_env() == frozenset()
    monkeypatch.setenv(face_tracking.VOICE_CHANGES_ENV, "window, search_high,nope")
    assert face_tracking.voice_changes_from_env() == {"window", "search_high"}
    monkeypatch.setenv(face_tracking.VOICE_CHANGES_ENV, "all")
    assert face_tracking.voice_changes_from_env() == set(face_tracking.VOICE_CHANGES)


def _broken_speech_takeover(
    monkeypatch: pytest.MonkeyPatch, changes: frozenset[str]
) -> int | None:
    """Frame (0.1 s each) at which broken side speech takes the head from a silent face."""
    worker, tracker, clock, reading = _voice_worker(monkeypatch, changes)
    silent = _face_at_pixel(50.0)
    for k in range(100):
        talking = k % 23 < 6  # 0.6 s of speech, 1.7 s of pause, as on the robot
        target = _frame(
            worker,
            tracker,
            clock,
            reading,
            k / 10,
            [silent],
            _VOICE_60_LEFT if talking else None,
        )
        if target.heard:
            return k
    return None


def test_window_broken_speech_takes_the_head(monkeypatch: pytest.MonkeyPatch) -> None:
    """Speech in bits from aside: the window turns in its 2nd burst, the PR's rule never."""
    assert _broken_speech_takeover(monkeypatch, frozenset()) is None
    k = _broken_speech_takeover(monkeypatch, frozenset({"window"}))
    assert k is not None and 23 <= k <= 29


def _steady_speech_takeover(
    monkeypatch: pytest.MonkeyPatch, changes: frozenset[str], known_deg: float | None
) -> int:
    """Frame at which steady side speech takes the head, a face known at ``known_deg``."""
    worker, tracker, clock, reading = _voice_worker(monkeypatch, changes)
    if known_deg is not None:
        worker._known_faces = [(float(np.radians(known_deg)), 100.0, None)]
    silent = _face_at_pixel(50.0)
    for k in range(40):
        target = _frame(
            worker, tracker, clock, reading, k / 10, [silent], _VOICE_60_LEFT
        )
        if target.heard:
            return k
    raise AssertionError("never took the head")


def test_known_face_makes_a_voice_take_the_head_sooner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A voice where a face was seen needs 0.5 s instead of 1 s; elsewhere, no change."""
    both = frozenset({"window", "known_faces"})
    plain = _steady_speech_takeover(monkeypatch, frozenset({"window"}), 60.0)
    known = _steady_speech_takeover(monkeypatch, both, 60.0)
    far = _steady_speech_takeover(monkeypatch, both, -60.0)
    assert known <= 5 < plain
    assert far == plain


def test_known_faces_are_merged_and_forgotten(monkeypatch: pytest.MonkeyPatch) -> None:
    """One place per 20 degrees; a place unseen for 5 min is forgotten."""
    worker, *_ = _voice_worker(monkeypatch, frozenset({"known_faces"}))
    away = _yaw_pose(-90.0)  # the places stay out of view
    worker._note_known_faces([_seen(_BIG, 60.0)], 0.0, away)
    worker._note_known_faces([_seen(_BIG, 70.0)], 10.0, away)
    assert len(worker._known_faces) == 1
    assert worker._face_known_near(float(np.radians(80.0)), 10.0)
    assert worker._face_known_near(float(np.radians(70.0)), 310.0)
    assert not worker._face_known_near(float(np.radians(70.0)), 311.0)
    assert not worker._face_known_near(float(np.radians(-30.0)), 10.0)


def _short_call(
    monkeypatch: pytest.MonkeyPatch, changes: frozenset[str]
) -> list[TrackingTarget]:
    """0.7 s of speech from aside, no face, then silence for 6 s."""
    worker, tracker, clock, reading = _voice_worker(monkeypatch, changes)
    return [
        _frame(
            worker,
            tracker,
            clock,
            reading,
            k / 10,
            [],
            _VOICE_60_LEFT if k < 7 else None,
        )
        for k in range(70)
    ]


def test_a_short_call_gets_a_full_search(monkeypatch: pytest.MonkeyPatch) -> None:
    """After a short call the search still tilts up and holds; the PR's drops at once."""
    plain = _short_call(monkeypatch, frozenset())
    assert not any(t.heard for t in plain[7:])
    finished = _short_call(monkeypatch, frozenset({"finish_search"}))
    heard = [k for k, t in enumerate(finished) if t.heard]
    assert heard[0] == 4  # speech counts after 0.4 s, as before
    # Level 1.5 s, tilt 1.25 s, hold 2 s: it ends about 4.75 s after it began.
    assert heard == list(range(4, heard[-1] + 1)) and 50 <= heard[-1] <= 53
    assert max(_pitch_deg(finished[k]) for k in heard) == pytest.approx(25.0)
    yaw = np.radians(60.0)
    last = finished[heard[-1]]
    assert np.degrees(np.arctan2(last.rotation[1, 0], last.rotation[0, 0])) == (
        pytest.approx(np.degrees(yaw), abs=1e-6)
    )


def test_a_high_search_turns_looking_up(monkeypatch: pytest.MonkeyPatch) -> None:
    """The search turns 12 deg up rather than level, then tilts up to 25 deg."""
    worker, tracker, clock, reading = _voice_worker(
        monkeypatch, frozenset({"search_high"})
    )
    targets = [
        _frame(worker, tracker, clock, reading, k / 10, [], _VOICE_60_LEFT)
        for k in range(40)
    ]
    ups = [_pitch_deg(t) for t in targets if t.heard]
    assert ups[:10] == pytest.approx([12.0] * 10, abs=1e-6)
    assert ups == sorted(ups) and ups[-1] == pytest.approx(25.0, abs=1e-6)


def test_all_changes_together_follow_a_short_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With everything on, a short call from aside still gets a full, high search."""
    finished = _short_call(monkeypatch, frozenset(face_tracking.VOICE_CHANGES))
    heard = [t for t in finished if t.heard]
    assert _pitch_deg(heard[0]) == pytest.approx(12.0, abs=1e-6)
    assert max(_pitch_deg(t) for t in heard) == pytest.approx(25.0)
    assert len(heard) >= 40


def test_faces_in_view_but_not_followed_are_known(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second face in the picture is remembered while the head stays on the first."""
    worker, tracker, clock, reading = _voice_worker(
        monkeypatch, frozenset({"known_faces"})
    )
    followed = _face_at_pixel(50.0)
    other = _face_at_pixel(_pixel_for(-25.0))
    target = _frame(worker, tracker, clock, reading, 0.0, [followed, other], None)
    assert target.detected
    assert np.degrees(
        np.arctan2(target.rotation[1, 0], target.rotation[0, 0])
    ) == pytest.approx(0.0, abs=1e-6)  # the head stays on the followed face
    assert worker._face_known_near(float(np.radians(-25.0)), clock.now)
    # The head turns away: that place stays known for 5 min.
    _frame(worker, tracker, clock, reading, 60.0, [], None, 90.0)
    assert worker._face_known_near(float(np.radians(-25.0)), clock.now)


def test_a_known_place_seen_empty_is_forgotten(monkeypatch: pytest.MonkeyPatch) -> None:
    """In view with no face for 2 s, a place is forgotten; out of view, it is kept."""
    worker, *_ = _voice_worker(monkeypatch, frozenset({"known_faces"}))
    place = float(np.radians(60.0))
    worker._note_known_faces([_seen(_BIG, 60.0)], 0.0, _yaw_pose(0.0))
    # Out of view (head straight, place 60 deg away): kept however long.
    for k in range(1, 50):
        worker._note_known_faces([], k / 10, _yaw_pose(0.0))
    assert worker._face_known_near(place, 4.9)
    # In view (head 50 deg left) and empty: kept for under 2 s, then forgotten.
    for k in range(50, 69):
        worker._note_known_faces([], k / 10, _yaw_pose(50.0))
    assert worker._face_known_near(place, 6.8)
    worker._note_known_faces([], 7.0, _yaw_pose(50.0))
    assert not worker._face_known_near(place, 7.0)


def test_a_known_place_glimpsed_empty_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    """Passing over a place (under 2 s in view) or finding the face again keeps it."""
    worker, *_ = _voice_worker(monkeypatch, frozenset({"known_faces"}))
    place = float(np.radians(60.0))
    worker._note_known_faces([_seen(_BIG, 60.0)], 0.0, _yaw_pose(0.0))
    for k in range(1, 15):  # 1.4 s in view, empty
        worker._note_known_faces([], k / 10, _yaw_pose(60.0))
    worker._note_known_faces([], 1.5, _yaw_pose(0.0))  # out of view: count reset
    for k in range(16, 30):
        worker._note_known_faces([], k / 10, _yaw_pose(60.0))
    worker._note_known_faces([_seen(_BIG, 60.0)], 3.0, _yaw_pose(60.0))  # found again
    for k in range(31, 45):
        worker._note_known_faces([], k / 10, _yaw_pose(60.0))
    assert worker._face_known_near(place, 4.4)


def _choppy_call(
    monkeypatch: pytest.MonkeyPatch, changes: frozenset[str]
) -> list[TrackingTarget]:
    """Return targets for a side call flagged in bits: never 0.4 s in a row."""
    worker, tracker, clock, reading = _voice_worker(monkeypatch, changes)
    return [
        _frame(
            worker,
            tracker,
            clock,
            reading,
            k / 10,
            [],
            _VOICE_60_LEFT if k % 7 < 4 and k < 21 else None,
        )
        for k in range(30)
    ]


def test_window_hears_a_choppy_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """0.6 s of speech in bits counts as a voice with window_hears; never without."""
    assert not any(t.heard for t in _choppy_call(monkeypatch, frozenset({"window"})))
    targets = _choppy_call(monkeypatch, frozenset({"window", "window_hears"}))
    first = next(k for k, t in enumerate(targets) if t.heard)
    assert first == 8  # in the second bit: 0.4 + 0.15 + 0.1 s
    yaw = np.radians(60.0)
    np.testing.assert_allclose(
        targets[first].rotation[:, 0], [np.cos(yaw), np.sin(yaw), 0.0], atol=1e-6
    )


def test_window_hears_sooner_at_a_known_face(monkeypatch: pytest.MonkeyPatch) -> None:
    """Where a face was seen, half a second of speech in bits is enough."""
    changes = frozenset({"window", "window_hears", "known_faces"})
    worker, tracker, clock, reading = _voice_worker(monkeypatch, changes)
    worker._known_faces = [(float(np.radians(60.0)), 100.0, None)]
    targets = [
        _frame(
            worker,
            tracker,
            clock,
            reading,
            k / 10,
            [],
            _VOICE_60_LEFT if k % 7 < 4 else None,
        )
        for k in range(20)
    ]
    first = next(k for k, t in enumerate(targets) if t.heard)
    assert first == 7  # in the second bit: 0.4 + 0.15 s (0.5 s needed)


def test_a_short_call_does_not_take_the_head_from_a_face(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Heard at 0.6 s, a call still needs 1 s in the window to leave a followed face."""
    changes = frozenset({"window", "window_hears"})
    worker, tracker, clock, reading = _voice_worker(monkeypatch, changes)
    silent = _face_at_pixel(50.0)
    targets = [
        _frame(
            worker,
            tracker,
            clock,
            reading,
            k / 10,
            [silent],
            _VOICE_60_LEFT if k % 7 < 4 and k < 9 else None,
        )
        for k in range(40)
    ]
    assert all(t.detected and not t.heard for t in targets)


def _search_yaw_deg(target: TrackingTarget) -> float:
    return float(np.degrees(np.arctan2(target.rotation[1, 0], target.rotation[0, 0])))


def _call_toward(
    monkeypatch: pytest.MonkeyPatch,
    changes: frozenset[str],
    known_deg: list[float],
    voice_deg: float,
) -> float:
    """Yaw the head searches toward for a voice read at ``voice_deg``, places known at ``known_deg``."""
    worker, tracker, clock, reading = _voice_worker(monkeypatch, changes)
    worker._known_faces = [(float(np.radians(k)), 100.0, None) for k in known_deg]
    angle = float(np.radians(90.0 - voice_deg))
    for k in range(8):
        target = _frame(worker, tracker, clock, reading, k / 10, [], angle)
    assert target.heard
    return _search_yaw_deg(target)


def test_known_aim_turns_to_the_known_place(monkeypatch: pytest.MonkeyPatch) -> None:
    """A voice read 30 deg short of a known person sends the head to that person."""
    on = frozenset({"known_aim"})
    assert _call_toward(monkeypatch, frozenset(), [75.0], 45.0) == pytest.approx(45.0)
    assert _call_toward(monkeypatch, on, [75.0], 45.0) == pytest.approx(75.0)
    # The nearest place wins; the place the head is on (0 deg) is left out.
    assert _call_toward(monkeypatch, on, [75.0, 110.0], 40.0) == pytest.approx(75.0)
    # 10 deg is nearer the voice but is where the head is now (the person being left).
    assert _call_toward(monkeypatch, on, [10.0, 75.0], 40.0) == pytest.approx(75.0)
    # Too far from any known place: the reading, as before.
    assert _call_toward(monkeypatch, on, [100.0], 45.0) == pytest.approx(45.0)


def _face_during_search(
    monkeypatch: pytest.MonkeyPatch, changes: frozenset[str], face_deg: float
) -> bool:
    """Whether a face at ``face_deg`` is taken by a search toward a voice read at 60 deg."""
    worker, tracker, clock, reading = _voice_worker(monkeypatch, changes)
    for k in range(8):
        target = _frame(worker, tracker, clock, reading, k / 10, [], _VOICE_60_LEFT)
    assert target.heard
    face = _face_at_pixel(50.0)  # straight ahead of the head
    target = _frame(worker, tracker, clock, reading, 0.8, [face], None, face_deg)
    return target.detected


def test_wide_match_takes_a_face_beyond_the_voice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """40 deg beyond the voice (side the array under-reads) is taken; 40 deg inside is not."""
    plain = frozenset({"finish_search"})
    wide = frozenset({"finish_search", "wide_match"})
    assert not _face_during_search(monkeypatch, plain, 100.0)
    assert _face_during_search(monkeypatch, wide, 100.0)
    assert not _face_during_search(monkeypatch, wide, 20.0)
    assert not _face_during_search(monkeypatch, wide, 115.0)  # 55 deg: too far
    assert _face_during_search(monkeypatch, plain, 85.0)  # within 30 deg, as before


def _search_frames(
    monkeypatch: pytest.MonkeyPatch, changes: frozenset[str]
) -> list[TrackingTarget]:
    """0.7 s of speech from 60 deg left, no face, then silence for 10 s."""
    worker, tracker, clock, reading = _voice_worker(monkeypatch, changes)
    return [
        _frame(
            worker,
            tracker,
            clock,
            reading,
            k / 10,
            [],
            _VOICE_60_LEFT if k < 7 else None,
        )
        for k in range(110)
    ]


def test_long_search_tilts_at_once_and_lasts_7_s(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No hold at 12 deg: the head rises while it turns, and looks for 7 s in all."""
    base = frozenset({"finish_search", "search_high"})
    short = [k for k, t in enumerate(_search_frames(monkeypatch, base)) if t.heard]
    targets = _search_frames(monkeypatch, base | {"long_search"})
    heard = [k for k, t in enumerate(targets) if t.heard]
    assert heard == list(range(heard[0], heard[-1] + 1))
    assert 40 <= short[-1] - short[0] <= 43  # 1.5 + 0.65 + 2 s, as before
    assert 69 <= heard[-1] - heard[0] <= 72  # 7 s
    assert _pitch_deg(targets[heard[0] + 3]) > 15.0  # already rising
    assert _pitch_deg(targets[heard[0] + 10]) == pytest.approx(25.0)
