"""
Rapor guvenligi ve klip kesici duzeltmeleri:
- XSS: sablonda esc() yardimcisi ve innerHTML yolunda kullanimi
- JSON gomme: '<' karakteri \\u003c ile kacisli (<!--<script> raporu bozmaz)
- Klip: video disi olay atlanir, bozuk sayisal alan satiri dusurmez
- Elle olay: ondalik virgul, m:ss, bosluklu tur; CSV formul enjeksiyonu; uyari kutusu
"""

import json
import os
import re
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.match_analytics import MatchAnalyzer
from modules.report.builder import build_match_report
from modules.report.manual_events import read_manual_events_csv, write_manual_events_csv
from tests.test_paket5_clips_and_manifest import _make_dummy_video

_TEMPLATE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "modules", "report", "template.html")
_PAYLOAD = '<img src=x onerror=alert(1)>'


def _extract_json(html_text: str) -> dict:
    m = re.search(
        r'<script\s+id="match-report-data"\s+type="application/json">(.*?)</script>',
        html_text,
        re.DOTALL,
    )
    assert m is not None
    return json.loads(m.group(1))


def _build_run(tmp_path, events):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    MatchAnalyzer(None, fps=25.0).export_all(output_dir=str(run_dir), generate_heatmaps=False)
    write_manual_events_csv(str(run_dir / "manual_events.csv"), events)
    out = build_match_report(str(run_dir))
    return open(out, "r", encoding="utf-8").read()


def test_xss_payload_gomulu_json_icinde_kacisli_ve_sablon_esc_kullaniyor(tmp_path):
    html = _build_run(tmp_path, [{
        "time_sec": 10, "event_type": "goal", "team": "Team A",
        "track_id": "7", "player_name": _PAYLOAD, "note": "<!--<script>" + _PAYLOAD,
    }])
    # Ham '<img' / '<!--<script' ham HTML'de hicbir yerde gecmemeli (JSON'daki '<' = \u003c)
    assert "<img src=x" not in html
    assert "<!--<script>" not in html
    data = _extract_json(html)  # json.loads \u003c'yi geri cozer
    assert data["manual_events"]["events"][0]["player_name"] == _PAYLOAD

    tpl = open(_TEMPLATE, "r", encoding="utf-8").read()
    assert "function esc(" in tpl
    # innerHTML'e giren veri kaynakli alanlar esc'ten gecmeli
    assert 'esc(who)' in tpl
    assert 'esc(ev.note || "-")' in tpl
    assert 'esc(playerLabel(pl.track_id))' in tpl
    assert 'esc(r[1])' in tpl
    assert 'esc(t.name)' in tpl
    assert 'esc(item.label)' in tpl
    assert 'esc(TEAM_NAMES[ev.team] || ev.team)' in tpl
    assert '.replace(/[<>&"]/g, "")' not in tpl


def test_esc_olmadan_innerhtml_veri_birlestirmesi_kalmadi():
    tpl = open(_TEMPLATE, "r", encoding="utf-8").read()
    for bad in ('"<td>" + who', '"<td>" + (ev.note', '"<td>" + item.label', '"<td>" + tm +', "+ playerLabel(pl.track_id) +", "' + r[1] + '"):
        assert bad not in tpl, bad


def test_json_gomme_kucuktur_isareti_u003c_ile_kacisli(tmp_path):
    html = _build_run(tmp_path, [{
        "time_sec": 5, "event_type": "foul", "team": "Team B", "track_id": "", "player_name": "", "note": "</script><!--<script>",
    }])
    m = re.search(r'<script id="match-report-data" type="application/json">(.*?)</script>', html, re.DOTALL)
    assert m is not None
    assert "<" not in m.group(1)
    assert "\\u003c" in m.group(1)
    assert _extract_json(html)["manual_events"]["events"][0]["note"] == "</script><!--<script>"


def test_elle_olay_uyari_kutusu_sablonda_textcontent_ile():
    tpl = open(_TEMPLATE, "r", encoding="utf-8").read()
    assert 'id="manual-events-warnings"' in tpl
    assert "li.textContent = String(w)" in tpl
    assert "renderManualWarnings();" in tpl


def test_elle_olay_zaman_ve_tur_normalizasyonu(tmp_path):
    p = tmp_path / "m.csv"
    p.write_text(
        "time_sec,event_type,team,track_id,player_name,note\n"
        '"12,5",goal,Team A,1,,virgul\n'
        "1:05,yellow card,Team B,2,,mss\n"
        "01:30,Red-Card,Team A,3,,mmss\n"
        "xx:yy,goal,Team A,4,,bozuk\n",
        encoding="utf-8",
    )
    with pytest.warns(UserWarning):
        evs, warns = read_manual_events_csv(str(p))
    by_note = {e["note"]: e for e in evs}
    assert by_note["virgul"]["time_sec"] == 12.5
    assert by_note["mss"]["time_sec"] == 65.0 and by_note["mss"]["event_type"] == "yellow_card"
    assert by_note["mmss"]["time_sec"] == 90.0 and by_note["mmss"]["event_type"] == "red_card"
    assert len(warns) == 1


def test_csv_formul_enjeksiyonu_python_ve_sablon(tmp_path):
    p = tmp_path / "m.csv"
    write_manual_events_csv(str(p), [{
        "time_sec": 3, "event_type": "goal", "team": "Team A",
        "track_id": "=1+1", "player_name": "@SUM(A1)", "note": "-cmd|calc",
    }])
    raw = p.read_text(encoding="utf-8")
    assert "'=1+1" in raw and "'@SUM(A1)" in raw and "'-cmd|calc" in raw
    tpl = open(_TEMPLATE, "r", encoding="utf-8").read()
    assert "CSV formül enjeksiyonu" in tpl


def test_klip_video_disi_olay_atlanir_ve_bozuk_alan_satiri_dusurmez(tmp_path):
    from modules.report.clip_exporter import export_playlist_video, extract_event_clip

    vid = str(tmp_path / "v.mp4")
    _make_dummy_video(vid, fps=25.0, n_frames=125)  # 5 sn

    outside = {"event_type": "turnover", "from_team": "Team A", "start_time_sec": 500.0}
    single = str(tmp_path / "out.mp4")
    info = extract_event_clip(vid, outside, single, pre_sec=0.5, post_sec=0.5)
    assert info["skipped"] is True and info["frames_written"] == 0
    assert not os.path.exists(single)

    good = {"event_type": "completed_pass", "from_team": "Team A", "start_time_sec": 1.0, "end_time_sec": 1.5}
    bad_num = {"event_type": "completed_pass", "from_team": "Team A", "start_frame": "abc", "duration_sec": "x"}
    bad_dur = {"event_type": "completed_pass", "from_team": "Team B", "frame_idx": 50, "duration_sec": "zzz"}
    pl = str(tmp_path / "pl.mp4")
    res = export_playlist_video(vid, [good, outside, bad_num, bad_dur], pl, pre_sec=0.5, post_sec=0.5)
    assert res["clip_count"] == 2  # good + bad_dur (sure=0 varsayilir); outside ve bad_num sayilmaz
    assert len(res["warnings"]) == 2
    assert all(c["frames_written"] > 0 for c in res["clips"])

    with pytest.raises(ValueError):
        export_playlist_video(vid, [outside], str(tmp_path / "none.mp4"), pre_sec=0.5, post_sec=0.5)
    assert not os.path.exists(str(tmp_path / "none.mp4"))


def test_manual_events_csv_round_trip_keeps_original_text(tmp_path):
    from modules.report.manual_events import read_manual_events_csv, write_manual_events_csv

    csv_path = str(tmp_path / "manual_events.csv")
    events = [{"time_sec": 10.0, "event_type": "foul", "team": "Team A",
               "track_id": "", "player_name": "@ali", "note": "-pres yok"}]
    write_manual_events_csv(csv_path, events)
    raw = open(csv_path, encoding="utf-8").read()
    assert "'-pres yok" in raw and "'@ali" in raw
    read_back, _ = read_manual_events_csv(csv_path)
    assert read_back[0]["note"] == "-pres yok"
    assert read_back[0]["player_name"] == "@ali"
