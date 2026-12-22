"""Rapor taktik ekranları (Diziliş + Bölgeler): veri gömme, güvenlik, boş durum ve JS mantığı."""

import copy
import json
import os
import re
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.app import _is_allowed_artifact_name
from modules.match_analytics import MatchAnalyzer
from modules.report.builder import build_match_report

LANES = [("left_wing", "Sol kanat", 0.0, 13.84), ("left_half", "Sol yarım alan", 13.84, 24.84),
         ("center", "Merkez", 24.84, 43.16), ("right_half", "Sağ yarım alan", 43.16, 54.16),
         ("right_wing", "Sağ kanat", 54.16, 68.0)]
THIRDS = [("def", "Savunma", 0, 35), ("mid", "Orta", 35, 70), ("att", "Hücum", 70, 105)]


def _slots(layout):
    out = []
    for line, (x, ys) in enumerate(layout, start=1):
        out += [{"line": line, "x": x, "y": y, "spread_m": 4.0} for y in ys]
    return out


def _block(formation="4-4-2", conf=0.72, layout=None, alts=None):
    layout = layout or [(30, [8, 24, 44, 60]), (50, [8, 24, 44, 60]), (72, [26, 42])]
    return {"status": "ok", "reason": None, "formation": formation, "confidence": conf,
            "seconds": 600.0, "alternatives": alts or [], "slots": _slots(layout),
            "goalkeeper": {"x": 8.0, "y": 34.0}}


def make_formation(low=False, evil=False):
    a = _block("4-4-2", 0.3 if low else 0.72, alts=[{"formation": "4-3-3", "share": 0.25}])
    b = _block("3-5-2", 0.8, layout=[(28, [14, 34, 54]), (52, [6, 20, 34, 48, 62]), (74, [26, 42])])
    if evil:
        a["formation"] = '<img src=x onerror="alert(1)">' + "9" * 80
        a["alternatives"] = [{"formation": "</script><b>", "share": 0.0}]
    teams = {k: {"overall": v, "in_possession": copy.deepcopy(v),
                 "out_of_possession": {"status": "insufficient", "reason": "Top rakipteyken yeterli süre yok.",
                                       "formation": None, "confidence": 0.0, "seconds": 0, "alternatives": [],
                                       "slots": [], "goalkeeper": None}}
             for k, v in (("Team A", a), ("Team B", b))}
    return {"version": 1, "status": "ok", "reason": None, "teams": teams,
            "timeline": [{"start_sec": 0, "end_sec": 300, "team": "Team A", "phase": "in_possession",
                          "formation": "4-4-2", "confidence": 0.7},
                         {"start_sec": 300, "end_sec": 900, "team": "Team A", "phase": "in_possession",
                          "formation": "3-5-2", "confidence": 0.3}],
            "notes": ["Diziliş oyuncu konumlarının ortalamasından bulunur."]}


def make_zones(evil=False, zeros=False):
    def zones(seed):
        return [{"lane": l[0], "third": t[0], "possession_sec": 0 if zeros else 1.0 + i,
                 "possession_pct": 0 if zeros else round(3.0 + (i * seed) % 11, 1),
                 "presence_pct": 0 if zeros else 5.0, "passes": 0 if zeros else 4 + i % 3,
                 "passes_completed": 0 if zeros else 3, "turnovers": 0 if zeros else i % 4,
                 "regains": 0 if zeros else 1}
                for i, (l, t) in enumerate((l, t) for t in THIRDS for l in LANES)]
    text = "<script>alert(1)</script>" + "uzun " * 80 if evil else "Topu en çok sağ kanadın orta bölümünde kaybetti (6/14)."
    team = {"status": "ok", "reason": None, "zones": zones(3),
            "insights": [{"text": text, "evidence_count": 6, "times_sec": [12.3, 80.0]}]}
    return {"version": 1, "status": "ok", "reason": None,
            "lanes": [{"id": l[0], "label": l[1], "y0": l[2], "y1": l[3]} for l in LANES],
            "thirds": [{"id": t[0], "label": t[1], "x0": t[2], "x1": t[3]} for t in THIRDS],
            "teams": {"Team A": team, "Team B": {"status": "insufficient", "reason": "Takım B için yeterli veri yok.",
                                                  "zones": [], "insights": []}},
            "notes": ["Bölgeler 5 koridor x 3 bölümdür."]}


def make_run(tmp_path, formation=None, zones=None, name="run"):
    run = tmp_path / name
    run.mkdir()
    MatchAnalyzer(None, fps=25.0).export_all(output_dir=str(run), generate_heatmaps=False)
    if formation is not None:
        (run / "formation_phases.json").write_text(json.dumps(formation, ensure_ascii=False), encoding="utf-8")
    if zones is not None:
        (run / "zone_summary.json").write_text(json.dumps(zones, ensure_ascii=False), encoding="utf-8")
    return run


def _data(html):
    m = re.search(r'<script id="match-report-data" type="application/json">(.*?)</script>', html, re.DOTALL)
    return json.loads(m.group(1))


def test_verisi_rapora_gomulur_ve_kacis_korunur(tmp_path):
    run = make_run(tmp_path, make_formation(evil=True), make_zones(evil=True))
    html = open(build_match_report(str(run)), encoding="utf-8").read()
    data = _data(html)
    assert data["tactics"]["formation"]["status"] == "ok"
    assert data["tactics"]["zones"]["teams"]["Team A"]["zones"][0]["lane"] == "left_wing"
    # veri kaynaklı '<' hiçbir yerde ham kalmaz: gömülü JSON bloğunda </script> oluşamaz
    assert "<img src=x" not in html and "<script>alert(1)" not in html
    assert "\\u003cscript>alert(1)" in html
    assert "http://" not in html.lower() and "https://" not in html.lower()


def test_dosya_yoksa_veya_bozuksa_rapor_bozulmaz(tmp_path):
    run = make_run(tmp_path)
    data = _data(open(build_match_report(str(run)), encoding="utf-8").read())
    assert data["tactics"] == {"formation": None, "zones": None}
    (run / "formation_phases.json").write_text("{bozuk", encoding="utf-8")
    (run / "zone_summary.json").write_text(json.dumps({"status": "garip"}), encoding="utf-8")
    data = _data(open(build_match_report(str(run)), encoding="utf-8").read())
    assert data["tactics"] == {"formation": None, "zones": None}


def test_insufficient_durumu_aynen_gecer(tmp_path):
    ins = {"version": 1, "status": "insufficient", "reason": "Veri yetersiz.", "teams": {}, "timeline": [], "notes": []}
    run = make_run(tmp_path, ins, {**ins, "lanes": [], "thirds": []})
    data = _data(open(build_match_report(str(run)), encoding="utf-8").read())
    assert data["tactics"]["formation"]["reason"] == "Veri yetersiz."


def test_api_beyaz_liste():
    assert _is_allowed_artifact_name("formation_phases.json") is True
    assert _is_allowed_artifact_name("zone_summary.json") is True


def test_sablonda_iki_sekme_ve_yazdirma_blogu_var():
    from modules.report import builder
    html = open(builder._TEMPLATE_PATH, encoding="utf-8").read()
    for token in ('data-tab="formation"', 'data-tab="zones"', 'id="print-tactics"', "prefers-reduced-motion"):
        assert token in html


def test_build_report_cli_modul_hatasi_raporu_dusurmez(tmp_path, capsys):
    from utils import build_report
    run = make_run(tmp_path)
    build_report.main(["--run-dir", str(run)])  # modüller henüz yoksa da çalışmalı
    assert os.path.isfile(run / "match_report.html")


def _browser():
    for p in (r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"):
        if os.path.isfile(p):
            return p
    return shutil.which("chrome") or shutil.which("msedge")


@pytest.mark.skipif(_browser() is None, reason="Chrome/Edge yok")
def test_tarayicida_ekranlar_hatasiz_cizilir(tmp_path):
    """Gerçek tarayıcı motorunda (headless, --dump-dom) betik uç fixture'larda da sonuna kadar çalışır."""
    cases = [(make_formation(), make_zones(), 2, "Takım B için yeterli veri yok"),
             (make_formation(low=True, evil=True), make_zones(evil=True, zeros=True), 2, ">Net değil<"),
             (None, None, 0, "Bu koşu için diziliş verisi yok")]
    for i, (f, z, n_team, text) in enumerate(cases):
        run = make_run(tmp_path, f, z, name=f"r{i}")
        out = build_match_report(str(run))
        res = subprocess.run([_browser(), "--headless=new", "--disable-gpu", "--no-sandbox", f"--user-data-dir={tmp_path / ('prof%d' % i)}",
                              "--dump-dom", "file:///" + out.replace("\\", "/")],
                             capture_output=True, text=True, timeout=90, encoding="utf-8")
        dom = res.stdout
        assert dom.count('class="tac-team"') == n_team, dom[-500:]
        assert text in dom
        assert "<img src=x" not in dom and "<script>alert(1)" not in dom.split("<body", 1)[1].split("match-report-data", 1)[0]
