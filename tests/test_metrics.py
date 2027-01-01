from pathlib import Path

import numpy as np
import pytest

from tdt.data import Sequence
from tdt.metrics import breakdown, iou_xywh, mean_state_accuracy, read_results, state_accuracy, write_results


def seq(boxes, exist, name="s", atts=None):
    return Sequence(name, [Path(f"{i}.jpg") for i in range(len(boxes))], boxes, exist, atts or {})


def test_iou_matches_toolkit_arithmetic():
    assert iou_xywh([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou_xywh([0, 0, 10, 10], [5, 0, 10, 10]) == pytest.approx(50 / 150)
    assert iou_xywh([0, 0, 10, 10], [10, 0, 10, 10]) == 0.0  # touching edges: no overlap


def test_perfect_tracker_scores_one():
    s = seq([[1, 1, 4, 4], [2, 2, 4, 4], []], [1, 1, 0])
    assert state_accuracy([[1, 1, 4, 4], [2, 2, 4, 4], []], s) == 1.0


def test_absent_frames_reward_no_box_and_punish_a_box():
    s = seq([[1, 1, 4, 4], [], []], [1, 0, 0])
    assert state_accuracy([[1, 1, 4, 4], [], [5, 5, 4, 4]], s) == pytest.approx(2 / 3)


def test_missing_box_on_visible_frame_scores_zero():
    s = seq([[1, 1, 4, 4], [1, 1, 4, 4]], [1, 1])
    assert state_accuracy([[1, 1, 4, 4], []], s) == pytest.approx(0.5)


def test_one_element_prediction_counts_as_absent_only_in_antiuav410():
    s = seq([[1, 1, 4, 4], []], [1, 0])
    assert state_accuracy([[1, 1, 4, 4], [0]], s, "antiuav410") == 1.0
    assert state_accuracy([[1, 1, 4, 4], [0]], s, "cst") == 0.5


def test_visible_frame_without_truth_box_is_skipped():
    s = seq([[1, 1, 4, 4], [0, 0, 0, 0]], [1, 1])
    assert state_accuracy([[1, 1, 4, 4], []], s) == 1.0


def test_msa_is_mean_over_sequences_not_frames():
    long = seq([[1, 1, 4, 4]] * 9, [1] * 9, "long", {"TS": 1})
    short = seq([[1, 1, 4, 4]], [1], "short", {"TS": 0})
    res = {"long": [[1, 1, 4, 4]] * 9, "short": [[]]}
    rep = mean_state_accuracy(res, [long, short])
    assert rep["mSA"] == pytest.approx(0.5)            # (1.0 + 0.0) / 2, not 9/10
    assert rep["per_attribute"]["TS"] == {"mSA": 1.0, "sequences": 1}


def test_breakdown_counts_error_types():
    s = seq([[0, 0, 4, 4], [0, 0, 4, 4], [0, 0, 4, 4], []], [1, 1, 1, 0])
    b = breakdown([[0, 0, 4, 4], [], [50, 50, 4, 4], [1, 1, 2, 2]], s)
    assert (b["missed_frames"], b["wrong_object_frames"], b["false_alarm_frames"]) == (1, 1, 1)


def test_results_round_trip(tmp_path):
    p = tmp_path / "r" / "seq.txt"
    write_results(p, [[1.23456, 2, 3, 4], [], np.array([1.0, 2, 3, 4])])
    assert read_results(p) == [[1.235, 2.0, 3.0, 4.0], [], [1.0, 2.0, 3.0, 4.0]]


def test_cst_flags_use_the_toolkit_order_and_drop_the_count():
    import sys
    from pathlib import Path

    import pytest

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from seed_analyses import cst_flags

    flags = cst_flags("0,0,1,1,0,0,0,1,1,1,0,2")  # building_66: 2 = how many of the first six are set
    assert [k for k, v in flags.items() if v] == ["SV", "TC", "TS", "SS", "MS"]
    assert len(flags) == 11
    with pytest.raises(ValueError):
        cst_flags("0,0,1,1,0,0,0,1,1,1,0")
