"""Maç planı: kural eşikleri, yetersiz veri, zayıf işaret, rapora gömme."""

import json
import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.app import _is_allowed_artifact_name
from modules.match_plan import MIN_PASSES, compute_match_plan, write_match_plan
from modules.report.builder import build_match_report
from modules.zone_stats import LANES, THIRDS
from tests.test_report_tactics import _browser, _data, make_run

LANE_Y = [7.0, 20.0, 34.0, 48.0, 61.0]


def _events(team, lane, n, third=0, turnover=False, direction=1):
    """Takımın kendi hücum yönüne göre verilen hücrede n pas."""
    x, y = 17.0 + 35 * third, LANE_Y[lane]
    if direction < 0:
        x, y = 105 - x, 68 - y
    return [{"event_type": "turnover" if turnover else "completed_pass", "from_team": team,
             "start_frame": 10 + i, "start_time_sec": 1.0 + i, "start_x": x, "start_y": y} for i in range(n)]


def _write(run, events, sec, line=38.0, conf=0.3, minutes=90, level="high", formation="4-4-2"):
    """sec: {takım: {(koridor, bölüm): saniye}}"""
    path = run / "match_analytics_summary.json"
    summary = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    shape = {"out_of_possession_defensive_line_m": line, "coverage": {"level": level}}
    summary.update({
        "fps": 25.0, "possession": {"total_frames": int(minutes * 60 * 25)}, "passes": {"events": events},
        "team_shape": {"status": "ok", "teams": {"Team A": shape, "Team B": shape}, "by_half": [
            {"start_frame": 0, "detection_reason": "initial",
             "attack_directions": {"Team A": "+x", "Team B": "-x"}}]}})
    path.write_text(json.dumps(summary), encoding="utf-8")
    zones = {t: {"status": "ok", "insights": [], "zones": [
        {"lane": l, "third": th, "possession_sec": cells.get((i, k), 0.0)}
        for i, (l, _) in enumerate(LANES) for k, (th, _) in enumerate(THIRDS)]} for t, cells in sec.items()}
    (run / "zone_summary.json").write_text(json.dumps({"status": "ok", "teams": zones}), encoding="utf-8")
    block = {"status": "ok", "formation": formation, "confidence": conf, "seconds": 300}
    (run / "formation_phases.json").write_text(
        json.dumps({"status": "ok", "teams": {"Team A": {"overall": block}}}), encoding="utf-8")


EVEN = {(i, k): 10.0 for i in range(5) for k in range(3)}


def _seen(plan, team):
    return " ".join(i["seen"] for i in plan["teams"][team]["items"])


@pytest.mark.parametrize("team,direction", [("Team A", 1), ("Team B", -1)])
def test_sol_taraf_hucum_yonune_gore_bulunur_ve_onlem_sag_tarafta(tmp_path, team, direction):
    ev = _events(team, 0, 30, 1, direction=direction) + _events(team, 4, 8, 1, direction=direction)
    _write(tmp_path, ev, {"Team A": EVEN, "Team B": EVEN, team: {(0, 1): 80.0, (4, 1): 20.0}})
    item = compute_match_plan(str(tmp_path))["teams"][team]["items"][0]
    assert "sol tarafından" in item["seen"] and "Sizin sağ tarafınıza" in item["try_if_opponent"]
    assert "%80" in item["evidence"] and "38 pasın 30 tanesi" in item["evidence"]
    assert item["times_sec"] and item["weak"] is False


def test_az_ornekte_madde_yok_yeterli_veri_yok_yazar(tmp_path):
    _write(tmp_path, _events("Team A", 0, MIN_PASSES - 1), {"Team A": {(0, 0): 500.0}, "Team B": {(0, 0): 5.0}}, line=60.0)
    plan = compute_match_plan(str(tmp_path))
    a = plan["teams"]["Team A"]
    assert plan["status"] == "ok"  # yalnız Takım B'nin hattı ölçülebildi (top 500 sn A'da)
    assert a["items"] == [] and len(a["insufficient"]) == 5
    assert all(n["text"] == "Bunu söylemek için yeterli veri yok" for n in a["insufficient"])
    assert "Savunmayı önde" in _seen(plan, "Team B")


def test_dengeli_oyunda_iddia_yok(tmp_path):
    ev = [e for lane in range(5) for th in range(3) for e in _events("Team A", lane, 4, th)]
    _write(tmp_path, ev, {"Team A": EVEN, "Team B": EVEN})
    a = compute_match_plan(str(tmp_path))["teams"]["Team A"]
    assert a["items"] == [] and len(a["no_pattern"]) == 3


def test_dizilis_guveni_yariyi_gecmeden_madde_olmaz(tmp_path):
    for conf, expected in ((0.49, False), (0.5, True)):
        _write(tmp_path, [], {"Team A": EVEN, "Team B": EVEN}, conf=conf)
        assert ("4-4-2" in _seen(compute_match_plan(str(tmp_path)), "Team A")) is expected


def test_top_kaybi_yalniz_zayif_isaret_olarak_ve_pas_payini_asarsa(tmp_path):
    base = [e for lane in range(5) for e in _events("Team A", lane, 20, 1)]
    _write(tmp_path, base + _events("Team A", 2, 12, 1, turnover=True), {"Team A": EVEN, "Team B": EVEN})
    items = compute_match_plan(str(tmp_path))["teams"]["Team A"]["items"]
    assert [i["weak"] for i in items] == [True] and "olabilir" in items[0]["seen"]
    # kayıplar pas dağılımını izliyorsa bulgu değildir
    spread = [e for lane in range(5) for e in _events("Team A", lane, 5, 1, turnover=True)]
    _write(tmp_path, base + spread, {"Team A": EVEN, "Team B": EVEN})
    assert compute_match_plan(str(tmp_path))["teams"]["Team A"]["items"] == []


def test_kadraj_eksikse_savunma_hatti_soylenmez_kisa_goruntu_uyarir(tmp_path):
    _write(tmp_path, [], {"Team A": EVEN, "Team B": EVEN}, line=60.0, level="low", minutes=10)
    plan = compute_match_plan(str(tmp_path))
    assert plan["status"] == "insufficient" and "10 dakika" in plan["notes"][0]


def test_eski_veya_bozuk_kosu_raporu_dusurmez(tmp_path):
    assert write_match_plan(str(tmp_path)) is None
    run = make_run(tmp_path)
    plan = _data(open(build_match_report(str(run)), encoding="utf-8").read())["match_plan"]
    assert plan["status"] == "insufficient" and plan["teams"] == {}
    (run / "zone_summary.json").write_text("{bozuk", encoding="utf-8")
    plan = _data(open(build_match_report(str(run)), encoding="utf-8").read())["match_plan"]
    assert plan["reason"] == "Analiz dosyaları okunamadı."
    assert _is_allowed_artifact_name("match_plan.json") is True


@pytest.mark.skipif(_browser() is None, reason="Chrome/Edge yok")
def test_tarayicida_plan_cizilir_ve_metin_kacislanir(tmp_path):
    evil = '4-<img src=x onerror="alert(1)">'
    full, old = make_run(tmp_path, name="full"), make_run(tmp_path, name="old")
    _write(full, _events("Team A", 0, 40), {"Team A": {(0, 0): 100.0}, "Team B": EVEN}, conf=0.9, formation=evil)
    # A'nın 3 maddesi (taraf, bölge, diziliş)
    for i, (run, n_items, text) in enumerate(((full, 3, "Rakip: "), (old, 0, "Maç planı çıkarılamadı"))):
        out = build_match_report(str(run))
        dom = subprocess.run([_browser(), "--headless=new", "--disable-gpu", "--no-sandbox",
                              f"--user-data-dir={tmp_path / ('prof%d' % i)}", "--dump-dom", "file:///" + out.replace("\\", "/")],
                             capture_output=True, text=True, timeout=90, encoding="utf-8").stdout
        assert dom.count('class="plan-item"') == n_items
        assert text in dom and "<img src=x" not in dom


def test_anlar_goruntunun_tamamina_yayilir():
    from modules.match_plan import MAX_TIMES, _spread

    out = _spread([float(i) for i in range(100)])
    assert len(out) == MAX_TIMES and out[0] == 0.0 and out[-1] == 99.0
    assert _spread([1.0, 2.0]) == [1.0, 2.0]
