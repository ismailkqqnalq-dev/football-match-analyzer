import json

from modules.match_analytics import MatchAnalyzer
from modules.report.builder import build_report_payload
from tests.test_paket4_report import _extract_embedded_json
from utils import build_report


def _run_dir(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    MatchAnalyzer(None, fps=25.0).export_all(output_dir=str(run_dir), generate_heatmaps=False)
    return run_dir


def _write_tv(folder, times, fps=60.0, frames=7200, coverage=0.74):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(
        json.dumps({"fps": fps, "frames": frames, "ball_coverage": coverage, "pass_moments": len(times)}),
        encoding="utf-8",
    )
    rows = ["frame,time_sec,ball_x,ball_y"] + [f"{int(t * fps)},{t:.2f},100.0,200.0" for t in times]
    (folder / "pass_moments.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_tv_passes_not_available_without_folder(tmp_path):
    payload = build_report_payload(str(_run_dir(tmp_path)))
    assert payload["tv_passes"]["status"] == "not_available"
    assert "pass_moments" not in payload["tv_passes"]  # sayı uydurulmaz


def test_tv_passes_read_from_default_subfolder(tmp_path):
    run_dir = _run_dir(tmp_path)
    _write_tv(run_dir / "tv_passes", [6.63, 11.87, 65.0])
    tv = build_report_payload(str(run_dir))["tv_passes"]
    assert tv["status"] == "ok"
    assert tv["approximate"] is True
    assert tv["pass_moments"] == 3
    assert tv["duration_sec"] == 120.0
    assert tv["per_minute"] == 1.5
    assert tv["times_sec"] == [6.63, 11.87, 65.0]


def test_tv_passes_embedded_in_html_via_cli_tv_dir(tmp_path):
    run_dir = _run_dir(tmp_path)
    tv_dir = tmp_path / "elsewhere"
    _write_tv(tv_dir, [1.0, 2.5])
    out_html = build_report.main(["--run-dir", str(run_dir), "--tv-dir", str(tv_dir)])
    html = open(out_html, "r", encoding="utf-8").read()
    assert 'id="summary-tvpass-block"' in html
    assert "Analiz: Görüntü Üzerinden" in html  # TV modunda metre tablolari gizlenir, rozet degisir
    data = _extract_embedded_json(html)
    assert data["tv_passes"]["pass_moments"] == 2


def test_tv_passes_broken_summary_is_not_available(tmp_path):
    run_dir = _run_dir(tmp_path)
    folder = run_dir / "tv_passes"
    folder.mkdir()
    (folder / "summary.json").write_text("{bozuk", encoding="utf-8")
    (folder / "pass_moments.csv").write_text("frame,time_sec\n", encoding="utf-8")
    assert build_report_payload(str(run_dir))["tv_passes"]["status"] == "not_available"


def test_tv_team_passes_block(tmp_path):
    run_dir = _run_dir(tmp_path)
    folder = run_dir / "tv_passes"
    _write_tv(folder, [1.0, 2.0, 3.0])
    summ = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    summ["team_passes"] = {
        "normal_passes": 2, "scramble_moments": 1, "unknown_team": 0,
        "teams": [{"passes": 2, "accurate": 1, "inaccurate": 0, "color_hex": "#2040c0"},
                  {"passes": 0, "accurate": 0, "inaccurate": 0, "color_hex": "#e0c020"}],
    }
    (folder / "summary.json").write_text(json.dumps(summ), encoding="utf-8")
    tv = build_report_payload(str(run_dir))["tv_passes"]
    tb = tv["team_passes"]
    assert tb["scramble_moments"] == 1
    assert tb["teams"][0] == {"name": "Takım A", "color_hex": "#2040c0", "passes": 2, "accurate": 1, "inaccurate": 0}
    assert "takım ve isabet ayrımı yok" not in tv["note"]


def test_tv_passes_without_teams_has_no_team_block(tmp_path):
    run_dir = _run_dir(tmp_path)
    _write_tv(run_dir / "tv_passes", [1.0])
    tv = build_report_payload(str(run_dir))["tv_passes"]
    assert tv["team_passes"] is None
    assert "takım ve isabet ayrımı yok" in tv["note"]
