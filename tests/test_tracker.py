import numpy as np

from tdt.data import load_split
from tdt.detect import OracleDetector, detect_sequence
from tdt.metrics import breakdown, state_accuracy
from tdt.synth import make_dataset
from tdt.tracker import SingleDroneTracker, TrackerConfig, track_cached


def test_tracker_follows_and_coasts_then_declares_absent():
    trk = SingleDroneTracker(TrackerConfig(coast=2, present=0.2, camera_motion=False))
    trk.init([10, 10, 4, 4])
    for k in range(1, 6):  # drone moves 2 px right per frame
        box, p = trk.update([[10 + 2 * k, 10, 14 + 2 * k, 14]], [0.9])
        assert box and abs(box[0] - (10 + 2 * k)) < 1e-6
    outs = [trk.update(np.zeros((0, 4)), np.zeros(0))[0] for _ in range(8)]
    assert outs[0] and outs[1]          # short dropout: coast on the predicted box
    assert outs[-1] == []               # long dropout: report absent


def test_tracker_prefers_the_drone_over_a_far_distractor():
    trk = SingleDroneTracker(TrackerConfig(camera_motion=False))
    trk.init([100, 100, 5, 5])
    box, _ = trk.update([[101, 100, 106, 105], [300, 50, 305, 55]], [0.5, 0.7])
    assert box[0] == 101


def test_reacquires_far_away_after_a_long_gap():
    cfg = TrackerConfig(reacquire_after=3, camera_motion=False)
    trk = SingleDroneTracker(cfg)
    trk.init([100, 100, 5, 5])
    for _ in range(5):
        trk.update(np.zeros((0, 4)), np.zeros(0))
    for _ in range(4):
        box, _ = trk.update([[400, 300, 405, 305]], [0.95])
    assert box and box[0] == 400


def test_end_to_end_on_synthetic_sequence(tmp_path):
    root = make_dataset(tmp_path / "AntiUAV410", per_split={"val": 1})
    seq = load_split(root / "val")[0]
    cache = detect_sequence(OracleDetector(miss=0.1, clutter=0.5, seed=1), seq)
    boxes, presence = track_cached(seq.init_box, cache, TrackerConfig())
    b = breakdown(boxes, seq)
    assert len(boxes) == len(seq)
    assert state_accuracy(boxes, seq) > 0.6
    assert b["absent_accuracy"] > 0.5          # most of the out-of-view stretch is flagged absent
    assert boxes[-1] != []                       # and the drone is re-acquired afterwards
