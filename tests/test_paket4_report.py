"""
Paket 4 (P4-3) birim testleri:
- Kendi kendine yeten HTML rapor uretimi (match_report.html)
- Gomulu JSON gecerliligi ve beklenen anahtarlar
- Harici URL (http://, https://) bulunmamasi ve dosya boyutu siniri (< 2 MB)
- API artefakt beyaz listesi dogrulamasi
"""

import json
import os
import re
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.app import _is_allowed_artifact_name
from modules.match_analytics import MatchAnalyzer
from modules.report.builder import build_match_report
from modules.report.manual_events import (
    read_manual_events_csv,
    summarize_manual_events,
    write_manual_events_csv,
)
from utils import build_report


def _extract_embedded_json(html_text: str) -> dict:
    m = re.search(
        r'<script\s+id="match-report-data"\s+type="application/json">(.*?)</script>',
        html_text,
        re.DOTALL,
    )
    assert m is not None, "Gomulu JSON script etiketi bulunamadi"
    raw = m.group(1).replace("<\\/", "</")
    return json.loads(raw)


def test_p4_3_build_match_report_self_contained_and_no_external_urls(tmp_path):
    run_dir = tmp_path / "run_out"
    run_dir.mkdir(parents=True, exist_ok=True)
    ml_dir = run_dir / "ml_reports"
    ml_dir.mkdir()

    # Sentetik ama gercekci match_analytics_summary.json + ml_analysis_summary.json (URL iceren kaynak alani dahil)
    summary = {
        "fps": 25.0,
        "is_calibrated": True,
        "has_pitch_players": True,
        "has_pitch_ball": True,
        "possession": {
            "mode": "pitch_meters",
            "total_frames": 2500,
            "controlled_frames": 1800,
            "team_a_frames": 990,
            "team_b_frames": 810,
            "team_a_pct": 55.0,
            "team_b_pct": 45.0,
        },
        "passes": {
            "mode": "pitch_meters",
            "total_completed_passes": 2,
            "total_turnovers": 1,
            "team_stats": {
                "Team A": {"completed_passes": 2, "turnovers": 0, "attempted_passes": 2, "pass_accuracy_pct": 100.0},
                "Team B": {"completed_passes": 0, "turnovers": 1, "attempted_passes": 1, "pass_accuracy_pct": 0.0},
            },
            "events": [
                {
                    "event_type": "completed_pass",
                    "from_track_id": "10",
                    "to_track_id": "8",
                    "from_team": "Team A",
                    "to_team": "Team A",
                    "start_frame": 25,
                    "end_frame": 50,
                    "start_time_sec": 1.0,
                    "end_time_sec": 2.0,
                    "duration_sec": 1.0,
                    "distance": 15.2,
                    "start_x": 30.0,
                    "start_y": 22.0,
                    "end_x": 44.0,
                    "end_y": 28.0,
                    "attack_dir": 1,
                }
            ],
        },
        "pressing": {
            "status": "ok",
            "ppda_note": "Test PPDA notu",
            "events": [
                {
                    "track_id": "4",
                    "player_name": None,
                    "team": "Team B",
                    "frame_idx": 60,
                    "time_sec": 2.4,
                    "x": 45.0,
                    "y": 30.0,
                    "duration_sec": 0.4,
                    "outcome": "won",
                    "attack_dir": -1,
                    "is_counterpress": False,
                }
            ],
            "team_stats": {
                "Team A": {"pressures": 0, "pressures_won": 0, "press_success_pct": 0.0, "counterpress_count": 0, "counterpress_successful": 0, "counterpress_success_pct": 0.0, "ppda_proxy": None},
                "Team B": {"pressures": 1, "pressures_won": 1, "press_success_pct": 100.0, "counterpress_count": 0, "counterpress_successful": 0, "counterpress_success_pct": 0.0, "ppda_proxy": 2.0},
            },
            "player_pressures": [{"track_id": "4", "player_name": None, "team": "Team B", "pressures": 1, "pressures_won": 1}],
        },
        "team_shape": {
            "status": "ok",
            "mode": "pitch_meters",
            "teams": {
                "Team A": {"out_of_possession_defensive_line_m": 42.1, "compactness_area_m2": 3200.0},
                "Team B": {"out_of_possession_defensive_line_m": 38.4, "compactness_area_m2": 2950.0},
            },
        },
    }
    (run_dir / "match_analytics_summary.json").write_text(json.dumps(summary), encoding="utf-8")

    # Harici URL iceren ML ozetindeki URL ve grid kesinlikle rapora sizmamali
    ml_summary = {
        "xt_analysis": {
            "status": "ok",
            "xt_source_url": "https://karun.in/blog/expected-threat.html",
            "evaluated_events_count": 2,
            "xt_grid": [[0.01] * 12 for _ in range(8)],
            "team_xt_summary": {
                "Team A": {"events": 2, "total_delta_xT": 0.123, "mean_delta_xT": 0.061, "total_expected_xT": 0.11},
                "Team B": {"events": 0, "total_delta_xT": 0.0, "mean_delta_xT": 0.0, "total_expected_xT": 0.0},
            },
        }
    }
    (ml_dir / "ml_analysis_summary.json").write_text(json.dumps(ml_summary), encoding="utf-8")

    out_html = build_match_report(str(run_dir))
    assert os.path.isfile(out_html)
    assert out_html.endswith("match_report.html")

    html = open(out_html, "r", encoding="utf-8").read()
    assert "http://" not in html.lower()
    assert "https://" not in html.lower()
    assert len(html.encode("utf-8")) < 2 * 1024 * 1024

    data = _extract_embedded_json(html)
    for key in ("meta", "team_labels", "player_names", "possession", "passes", "pressing", "team_shape", "xt_summary", "manual_events"):
        assert key in data
    assert data["team_labels"]["Team A"] == "Takım A"
    assert data["passes"]["events"][0]["start_x"] == 30.0
    assert data["pressing"]["events"][0]["outcome"] == "won"
    assert data["xt_summary"]["team_xt_summary"]["Team A"]["total_delta_xT"] == 0.123


def test_p4_3_cli_and_api_whitelist(tmp_path):
    run_dir = tmp_path / "cli_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    # Bos DataFrame uzerinden minimal gecerli MatchAnalyzer ozeti uret
    MatchAnalyzer(None, fps=25.0).export_all(output_dir=str(run_dir), generate_heatmaps=False)

    out_path = build_report.main(["--run-dir", str(run_dir)])
    assert os.path.isfile(out_path)
    html = open(out_path, "r", encoding="utf-8").read()
    assert "http://" not in html.lower()
    assert "https://" not in html.lower()
    assert _is_allowed_artifact_name("match_report.html") is True
    assert _is_allowed_artifact_name("manual_events.csv") is True


def test_p4_4_manual_events_csv_roundtrip_and_invalid_row_warnings(tmp_path):
    csv_path = tmp_path / "manual_events.csv"
    events_in = [
        {
            "time_sec": 120.5,
            "event_type": "goal",
            "team": "Team A",
            "track_id": "10",
            "player_name": "Ali",
            "note": "Kafa golu",
        },
        {
            "time_sec": 85.0,
            "event_type": "yellow_card",
            "team": "Team B",
            "track_id": "4",
            "player_name": "",
            "note": "Taktik faul",
        },
    ]
    write_manual_events_csv(str(csv_path), events_in)
    read_back, warns = read_manual_events_csv(str(csv_path))
    assert warns == []
    assert len(read_back) == 2
    assert read_back[0]["event_type"] == "yellow_card"  # kronolojik sirali
    assert read_back[1]["player_name"] == "Ali"

    # Hatali satirlar uyari vererek atlanmali
    bad_csv = tmp_path / "bad_manual_events.csv"
    bad_csv.write_text(
        "time_sec,event_type,team,track_id,player_name,note\n"
        "abc,goal,Team A,10,Ali,kotu zaman\n"
        "45,bogus_event,Team A,10,Ali,gecersiz tur\n"
        "60,corner,Team C,5,,gecersiz takim\n"
        "90,shot_on_target,Team B,9,Veli,gecerli\n",
        encoding="utf-8",
    )
    with pytest.warns(UserWarning):
        valid_ev, warn_msgs = read_manual_events_csv(str(bad_csv))
    assert len(warn_msgs) == 3
    assert len(valid_ev) == 1
    assert valid_ev[0]["event_type"] == "shot_on_target"
    assert summarize_manual_events(valid_ev) == {"shot_on_target": {"Team A": 0, "Team B": 1}}


def test_p4_4_report_embeds_manual_events_and_form(tmp_path):
    run_dir = tmp_path / "run_with_manual"
    run_dir.mkdir(parents=True, exist_ok=True)
    MatchAnalyzer(None, fps=25.0).export_all(output_dir=str(run_dir), generate_heatmaps=False)

    write_manual_events_csv(
        str(run_dir / "manual_events.csv"),
        [
            {"time_sec": 55.0, "event_type": "foul", "team": "Team A", "track_id": "6", "player_name": "", "note": "Orta saha"},
            {"time_sec": 70.0, "event_type": "goal", "team": "Team B", "track_id": "9", "player_name": "", "note": "Kontra"},
        ],
    )
    out_html = build_report.main(["--run-dir", str(run_dir)])
    html = open(out_html, "r", encoding="utf-8").read()
    assert "http://" not in html.lower()
    assert "https://" not in html.lower()
    assert 'id="manual-event-form"' in html

    data = _extract_embedded_json(html)
    assert len(data["manual_events"]["events"]) == 2
    assert data["manual_events"]["summary"]["goal"]["Team B"] == 1
    assert data["manual_events"]["summary"]["foul"]["Team A"] == 1
