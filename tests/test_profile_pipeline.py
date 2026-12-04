"""utils/profile_pipeline.py aşama özetleme ve tablo biçimlendirme birim testleri."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.profile_pipeline import format_profile_table, summarize_stage_timings


def test_profile_pipeline_summary_and_table():
    timings = {
        "video_read": 1.0,
        "detector_yolo": 6.0,
        "player_tracker": 12.0,
        "pitch_calibration": 4.0,
        "team_classifier": 1.5,
        "ball_tracker": 0.2,
        "perspective_transform": 0.2,
        "exporter_log": 0.1,
    }
    res = summarize_stage_timings(
        stage_seconds=timings,
        frames_processed=250,
        video_fps=50.0,
        wall_total_sec=25.0,
        meta={"device": "cuda (Test GPU)", "tracker": "deepsort", "embedding_stride": 1, "batch_size": 8},
    )
    assert res["throughput_fps"] == pytest.approx(10.0)
    assert res["ms_per_frame_total"] == pytest.approx(100.0)
    assert res["bottleneck_stage"] == "player_tracker"
    assert res["stages"][0]["share_pct"] == pytest.approx(48.0)
    assert res["estimated_10min_minutes"] == pytest.approx(50.0)
    assert res["estimated_90min_at_25fps_minutes"] == pytest.approx(225.0)

    table = format_profile_table(res)
    assert "Oyuncu Takibi" in table
    assert "Nesne Tespiti" in table
    assert "10.0 kare/sn" in table
