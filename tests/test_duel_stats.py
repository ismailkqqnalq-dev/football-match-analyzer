"""
Yerden ikili mücadele (ground duel — yaklaşık) birim testleri:
- Kazanılan, kaybedilen ve belirsiz mücadeleler (payda 0 -> win_pct None)
- Takım etiketi titremesi (kendi kendisiyle ve takım arkadaşıyla sahte mücadele engeli)
- Kısa kopmalı yakınlığın tek mücadele olarak birleştirilmesi
- Pas sırasında topun yanından geçen rakibin mücadele sayılmaması
- Kalibrasyonsuz durumda sayı üretilmemesi (status="not_calibrated")
- Türkçe notlar ve HTML rapor geriye dönük uyumluluğu
"""

import json
import os
import re
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.duel_stats import collect_ground_duel_candidates
from modules.match_analytics import MatchAnalyzer
from modules.report.builder import build_match_report


def _row(
    frame_idx: int,
    track_id: str,
    class_name: str,
    team,
    x: float,
    y: float,
    fps: float = 25.0,
    calibrated: bool = True,
) -> dict:
    return {
        "frame_idx": frame_idx,
        "timestamp_sec": round(frame_idx / fps, 3),
        "track_id": track_id,
        "class_name": class_name,
        "team": team if class_name != "ball" else None,
        "is_predicted": False,
        "pixel_x": x * 10.0,
        "pixel_y": y * 10.0,
        "pitch_x": x if calibrated else float("nan"),
        "pitch_y": y if calibrated else float("nan"),
        "on_pitch": True,
        "calib_reset": False,
    }


def _extract_report_json(html_text: str) -> dict:
    m = re.search(
        r'<script\s+id="match-report-data"\s+type="application/json">(.*?)</script>',
        html_text,
        re.DOTALL,
    )
    assert m is not None
    return json.loads(m.group(1).replace("<\\/", "</"))


def _collect_candidates(analyzer: MatchAnalyzer, tl, ps, fps: float) -> list:
    """Resmi + sınırda adayların karar ve elenme nedenleriyle birlikte listesini döndürür."""
    resolved_codes, resolved_list, _ = analyzer._get_resolved_teams_and_halves(use_calibrated=True)
    collected = collect_ground_duel_candidates(
        df=analyzer.df,
        timeline_df=tl,
        fps=fps,
        is_calibrated=analyzer.is_calibrated,
        spells=analyzer._extract_spells(tl),
        pass_stats=ps,
        resolved_team_codes=resolved_codes,
        resolved_team_list=resolved_list,
    )
    return collected["candidates"]


def test_ground_duels_won_lost_and_uncertain_with_team_and_player_accounting():
    """
    Aynı zaman çizelgesinde 3 farklı mücadele sonucu doğrulanır:
    1) f=5..19 (0,60 sn): A1 topa sahipken B1 1,2 m yaklaşıyor; sonra A1 topu koruyor -> carrier_won (Team A)
    2) f=62..76 (0,60 sn): A1 topa sahipken B1 1,0 m yaklaşıyor; sonra top B1'e geçiyor -> challenger_won (Team B)
    3) f=140..154 (0,60 sn): B2 topa sahipken A2 1,1 m yaklaşıyor; ardından top kayboluyor -> uncertain
    """
    fps = 25.0
    rows = []

    # --- Mücadele 1: f=0..45 (A1 kazanır) ---
    for f in range(46):
        rows.append(_row(f, "A_gk", "goalkeeper", "Team A", 5.0, 34.0, fps))
        rows.append(_row(f, "B_gk", "goalkeeper", "Team B", 100.0, 34.0, fps))
        rows.append(_row(f, "A1", "player", "Team A", 35.0, 34.0, fps))
        b1_x = 36.2 if 5 <= f <= 19 else 45.0
        rows.append(_row(f, "B1", "player", "Team B", b1_x, 34.0, fps))
        rows.append(_row(f, "A2", "player", "Team A", 50.0, 15.0, fps))
        rows.append(_row(f, "B2", "player", "Team B", 70.0, 50.0, fps))
        rows.append(_row(f, "ball", "ball", None, 35.0, 34.0, fps))

    # --- Ara boşluk: f=46..59 (top uzakta / sahipsiz) ---
    for f in range(46, 60):
        rows.append(_row(f, "A1", "player", "Team A", 35.0, 34.0, fps))
        rows.append(_row(f, "B1", "player", "Team B", 45.0, 34.0, fps))
        rows.append(_row(f, "A2", "player", "Team A", 50.0, 15.0, fps))
        rows.append(_row(f, "B2", "player", "Team B", 70.0, 50.0, fps))
        rows.append(_row(f, "ball", "ball", None, 52.0, 60.0, fps))

    # --- Mücadele 2: f=60..115 (B1 topu kapar -> challenger_won) ---
    for f in range(60, 116):
        a1_x = 40.0 if f <= 76 else 32.0
        b1_x = 41.0 if 62 <= f <= 78 else (48.0 if f < 62 else 46.0)
        rows.append(_row(f, "A1", "player", "Team A", a1_x, 34.0, fps))
        rows.append(_row(f, "B1", "player", "Team B", b1_x, 34.0, fps))
        rows.append(_row(f, "A2", "player", "Team A", 50.0, 15.0, fps))
        rows.append(_row(f, "B2", "player", "Team B", 70.0, 50.0, fps))
        if f <= 74:
            bx = 40.0
        elif f <= 78:
            bx = 40.0 + ((f - 74) / 4.0) * 6.0
        else:
            bx = 46.0
        rows.append(_row(f, "ball", "ball", None, bx, 34.0, fps))

    # --- Ara boşluk: f=116..134 (top uzakta) ---
    for f in range(116, 135):
        rows.append(_row(f, "A1", "player", "Team A", 32.0, 34.0, fps))
        rows.append(_row(f, "B1", "player", "Team B", 46.0, 34.0, fps))
        rows.append(_row(f, "A2", "player", "Team A", 60.0, 50.0, fps))
        rows.append(_row(f, "B2", "player", "Team B", 70.0, 50.0, fps))
        rows.append(_row(f, "ball", "ball", None, 52.0, 5.0, fps))

    # --- Mücadele 3: f=135..220 (B2 vs A2 f=140..154, sonra top kaybolur -> uncertain) ---
    for f in range(135, 221):
        a2_x = 68.9 if 140 <= f <= 154 else 60.0
        rows.append(_row(f, "A1", "player", "Team A", 32.0, 34.0, fps))
        rows.append(_row(f, "B1", "player", "Team B", 46.0, 34.0, fps))
        rows.append(_row(f, "A2", "player", "Team A", a2_x, 50.0, fps))
        rows.append(_row(f, "B2", "player", "Team B", 70.0, 50.0, fps))
        if f <= 154:
            rows.append(_row(f, "ball", "ball", None, 70.0, 50.0, fps))
        # f >= 155: top görünmüyor -> belirsiz sonuç

    analyzer = MatchAnalyzer(pd.DataFrame(rows), fps=fps)
    tl, _ = analyzer.compute_possession()
    ps = analyzer.detect_passes(tl)
    res = analyzer.compute_ground_duels(tl, pass_stats=ps)

    assert res["status"] == "ok"
    assert res["total_duels"] == 3
    assert res["resolved_duels"] == 2
    assert res["uncertain_duels"] == 1

    # Türkçe metodoloji ve track_id notları zorunlu
    note_l = res["note"].lower()
    assert "pres" in note_l
    assert "2d" in note_l
    assert "faul" in note_l
    assert "track_id" in note_l
    assert "track_id" in res["track_id_note"].lower()

    outcomes = [ev["outcome"] for ev in res["events"]]
    assert outcomes == ["carrier_won", "challenger_won", "uncertain"]

    # Takım düzeyinde her mücadele bir kez sayılır; belirsiz yüzde paydasına katılmaz
    ta = res["team_stats"]["Team A"]
    tb = res["team_stats"]["Team B"]
    assert ta["duels"] == 3
    assert tb["duels"] == 3
    assert ta["duels_won"] == 1
    assert ta["duels_lost"] == 1
    assert ta["duels_uncertain"] == 1
    assert ta["win_pct"] == pytest.approx(50.0)
    assert tb["duels_won"] == 1
    assert tb["duels_lost"] == 1
    assert tb["duels_uncertain"] == 1
    assert tb["win_pct"] == pytest.approx(50.0)

    # Oyuncu kırılımı: her mücadele iki oyuncuya da yazılır; sadece belirsizde payda 0 -> win_pct None
    by_player = {(p["track_id"], p["team"]): p for p in res["player_duels"]}
    assert by_player[("A1", "Team A")]["duels"] == 2
    assert by_player[("A1", "Team A")]["duels_won"] == 1
    assert by_player[("A1", "Team A")]["duels_lost"] == 1
    assert by_player[("A1", "Team A")]["win_pct"] == pytest.approx(50.0)

    assert by_player[("B1", "Team B")]["duels"] == 2
    assert by_player[("B1", "Team B")]["duels_won"] == 1
    assert by_player[("B1", "Team B")]["duels_lost"] == 1
    assert by_player[("B1", "Team B")]["win_pct"] == pytest.approx(50.0)

    assert by_player[("A2", "Team A")]["duels"] == 1
    assert by_player[("A2", "Team A")]["duels_uncertain"] == 1
    assert by_player[("A2", "Team A")]["win_pct"] is None
    assert by_player[("B2", "Team B")]["duels"] == 1
    assert by_player[("B2", "Team B")]["duels_uncertain"] == 1
    assert by_player[("B2", "Team B")]["win_pct"] is None


def test_ground_duels_ignores_team_label_flicker_self_and_teammate():
    """
    Kare bazlı takım etiketi titremesi:
    - Top sahibi A1 bazı karelerde yanlışlıkla 'Team B' etiketi alsa bile kendi kendisiyle mücadele etmez.
    - Takım arkadaşı A2 (çoğunluk Team A) top sahibinin 1 m yanında iken 8 kare 'Team B' diye
      titrese bile mücadele sayılmaz.
    """
    fps = 25.0
    rows = []
    for f in range(40):
        rows.append(_row(f, "A_gk", "goalkeeper", "Team A", 5.0, 34.0, fps))
        rows.append(_row(f, "B_gk", "goalkeeper", "Team B", 100.0, 34.0, fps))
        # A1: 32 kare Team A, 8 kare Team B titremesi
        a1_team = "Team B" if 10 <= f <= 17 else "Team A"
        rows.append(_row(f, "A1", "player", a1_team, 40.0, 34.0, fps))
        # A2: takım arkadaşı, 1 m yanında, 8 kare Team B titremesi (çoğunluk 32 kare Team A)
        a2_team = "Team B" if 18 <= f <= 25 else "Team A"
        rows.append(_row(f, "A2", "player", a2_team, 41.0, 34.0, fps))
        # Gerçek rakip B1 uzakta (15 m)
        rows.append(_row(f, "B1", "player", "Team B", 55.0, 34.0, fps))
        rows.append(_row(f, "ball", "ball", None, 40.0, 34.0, fps))

    analyzer = MatchAnalyzer(pd.DataFrame(rows), fps=fps)
    tl, _ = analyzer.compute_possession()
    res = analyzer.compute_ground_duels(tl)

    assert res["status"] == "ok"
    assert res["total_duels"] == 0
    assert res["team_stats"]["Team A"]["win_pct"] is None
    assert res["team_stats"]["Team B"]["win_pct"] is None


def test_ground_duels_merges_brief_gap_into_single_duel():
    """
    Aynı oyuncu çifti arasındaki kısa kopma (<= GROUND_DUEL_MERGE_GAP_SEC = 0,50 sn):
    f=5..12 yakın (0,32 sn), f=13..18 kısa açılma (0,24 sn), f=19..26 tekrar yakın (0,32 sn)
    -> 2 ayrı mücadele değil, TEK bir mücadele sayılmalıdır.
    """
    fps = 25.0
    rows = []
    for f in range(55):
        rows.append(_row(f, "A_gk", "goalkeeper", "Team A", 5.0, 34.0, fps))
        rows.append(_row(f, "B_gk", "goalkeeper", "Team B", 100.0, 34.0, fps))
        rows.append(_row(f, "A1", "player", "Team A", 40.0, 34.0, fps))
        if (5 <= f <= 12) or (19 <= f <= 26):
            b1_x = 41.2  # 1,2 m -> yakın
        elif 13 <= f <= 18:
            b1_x = 43.2  # 3,2 m -> kısa kopma (6 kare = 0,24 sn <= 0,50 sn)
        else:
            b1_x = 50.0
        rows.append(_row(f, "B1", "player", "Team B", b1_x, 34.0, fps))
        rows.append(_row(f, "ball", "ball", None, 40.0, 34.0, fps))

    analyzer = MatchAnalyzer(pd.DataFrame(rows), fps=fps)
    tl, _ = analyzer.compute_possession()
    res = analyzer.compute_ground_duels(tl)

    assert res["status"] == "ok"
    assert res["total_duels"] == 1
    ev = res["events"][0]
    assert ev["start_frame"] == 5
    assert ev["end_frame"] == 26
    assert ev["carrier_track_id"] == "A1"
    assert ev["challenger_track_id"] == "B1"
    assert ev["outcome"] == "carrier_won"


def test_ground_duels_does_not_count_opponent_passing_near_ball_during_pass():
    """
    Negatif örnek: A1 -> A2 pası sırasında top havada/yolda ilerlerken (kontrolsüz)
    rakip B1 topun 0,5 m yakınında 0,5 sn boyunca dursa bile bu bir ikili mücadele değildir.
    """
    fps = 25.0
    rows = []
    for f in range(70):
        rows.append(_row(f, "A_gk", "goalkeeper", "Team A", 5.0, 34.0, fps))
        rows.append(_row(f, "B_gk", "goalkeeper", "Team B", 100.0, 34.0, fps))
        rows.append(_row(f, "A1", "player", "Team A", 20.0, 34.0, fps))
        rows.append(_row(f, "A2", "player", "Team A", 50.0, 34.0, fps))

        if f <= 10:
            bx = 20.0
        elif f < 55:
            # Top 1,8 sn boyunca 20 -> 50 m arasında gider (~16,7 m/sn)
            frac = (f - 10) / 45.0
            bx = 20.0 + frac * 30.0
        else:
            bx = 50.0

        # Rakip B1, pasın orta noktasında topun 0,4 m yanında 20 kare (0,8 sn) boyunca durur
        # (pas hızı > POSSESSION_MAX_BALL_CONTROL_SPEED_MPS olduğu için kontrol B1'e geçmez)
        b1_x = bx if 22 <= f <= 42 else 35.0
        b1_y = 34.4 if 22 <= f <= 42 else 45.0
        rows.append(_row(f, "B1", "player", "Team B", b1_x, b1_y, fps))
        rows.append(_row(f, "ball", "ball", None, bx, 34.0, fps))

    analyzer = MatchAnalyzer(pd.DataFrame(rows), fps=fps)
    tl, _ = analyzer.compute_possession()
    ps = analyzer.detect_passes(tl)
    res = analyzer.compute_ground_duels(tl, pass_stats=ps)

    assert ps["total_completed_passes"] == 1
    assert res["status"] == "ok"
    assert res["total_duels"] == 0


def test_ground_duels_not_calibrated_returns_status_only():
    """Kalibrasyon yoksa sayı üretilmez ve status='not_calibrated' döner."""
    fps = 25.0
    rows = []
    for f in range(30):
        rows.append(_row(f, "A1", "player", "Team A", 40.0, 34.0, fps, calibrated=False))
        rows.append(_row(f, "B1", "player", "Team B", 41.0, 34.0, fps, calibrated=False))
        rows.append(_row(f, "ball", "ball", None, 40.0, 34.0, fps, calibrated=False))

    analyzer = MatchAnalyzer(pd.DataFrame(rows), fps=fps)
    assert analyzer.is_calibrated is False
    tl, _ = analyzer.compute_possession()
    res = analyzer.compute_ground_duels(tl)

    assert res["status"] == "not_calibrated"
    assert "events" not in res
    assert "team_stats" not in res
    assert "player_duels" not in res


def test_html_report_renders_ground_duels_and_stays_compatible_with_legacy_summary(tmp_path):
    """
    - Yeni export_all özetinde ground_duels anahtarı rapora gömülür ve Türkçe başlıklar bulunur.
    - Eski (ground_duels anahtarı olmayan) match_analytics_summary.json dosyaları raporu kırmaz.
    """
    fps = 25.0
    rows = []
    for f in range(45):
        rows.append(_row(f, "A_gk", "goalkeeper", "Team A", 5.0, 34.0, fps))
        rows.append(_row(f, "B_gk", "goalkeeper", "Team B", 100.0, 34.0, fps))
        rows.append(_row(f, "A1", "player", "Team A", 40.0, 34.0, fps))
        b1_x = 41.2 if 5 <= f <= 19 else 52.0
        rows.append(_row(f, "B1", "player", "Team B", b1_x, 34.0, fps))
        rows.append(_row(f, "ball", "ball", None, 40.0, 34.0, fps))

    new_dir = tmp_path / "with_duels"
    summary = MatchAnalyzer(pd.DataFrame(rows), fps=fps).export_all(
        output_dir=str(new_dir),
        generate_heatmaps=False,
    )
    assert "ground_duels" in summary
    assert summary["ground_duels"]["status"] == "ok"
    assert summary["ground_duels"]["total_duels"] == 1

    out_html = build_match_report(str(new_dir))
    html_text = open(out_html, "r", encoding="utf-8").read()
    assert "İkili Mücadele" in html_text
    assert "Kazanılan" in html_text
    assert "Kazanma %" in html_text
    assert "http://" not in html_text.lower()
    assert "https://" not in html_text.lower()
    embedded = _extract_report_json(html_text)
    assert embedded["ground_duels"]["status"] == "ok"
    assert embedded["ground_duels"]["team_stats"]["Team A"]["duels"] == 1
    assert embedded["ground_duels"]["team_stats"]["Team A"]["duels_won"] == 1

    # Eski özet (ground_duels anahtarı silinmiş) -> rapor sorunsuz oluşmalı
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    legacy_summary = dict(summary)
    legacy_summary.pop("ground_duels", None)
    (legacy_dir / "match_analytics_summary.json").write_text(
        json.dumps(legacy_summary, ensure_ascii=False),
        encoding="utf-8",
    )
    legacy_html_path = build_match_report(str(legacy_dir))
    legacy_html = open(legacy_html_path, "r", encoding="utf-8").read()
    legacy_embedded = _extract_report_json(legacy_html)
    assert legacy_embedded["ground_duels"]["status"] == "not_available"


def test_ground_duels_rejects_tangential_flyby_opponent():
    """
    Yanından teğet geçen rakip, temas mesafesine (0,8 m) girip yakınlık bölgesinde yeterli süre
    (>= 0,50 sn) kalsa bile yüksek teğet hızı nedeniyle yerden ikili mücadele sayılmamalıdır.
    Elenme nedeni yalnızca "tangential" olmalıdır (mesafe, süre ve kapanma kapıları geçilir).
    """
    fps = 25.0
    rows = []
    # Top sahibi A1 sabit hızla sağa (+x) 4,0 m/sn ilerliyor (etkilenmeden devam ediyor).
    # Rakip B1, y ekseninde 6,0 m/sn hızla A1'in 0,8 m yanından dik/teğet geçip gidiyor.
    for f in range(60):
        t = f / fps
        a1_x = 30.0 + 4.0 * t
        a1_y = 34.0
        # f=25 (t=1.0s) anında B1, A1 ile aynı x konumunda ve y=34.8 (0,8 m yanından) geçer
        b1_x = 34.0 + 4.0 * (t - 1.0) * 0.1
        b1_y = 34.8 + 6.0 * (t - 1.0)
        rows.append(_row(f, "A_gk", "goalkeeper", "Team A", 5.0, 34.0, fps))
        rows.append(_row(f, "B_gk", "goalkeeper", "Team B", 100.0, 34.0, fps))
        rows.append(_row(f, "A1", "player", "Team A", a1_x, a1_y, fps))
        rows.append(_row(f, "B1", "player", "Team B", b1_x, b1_y, fps))
        rows.append(_row(f, "ball", "ball", None, a1_x, a1_y, fps))

    analyzer = MatchAnalyzer(pd.DataFrame(rows), fps=fps)
    tl, _ = analyzer.compute_possession()
    ps = analyzer.detect_passes(tl)
    res = analyzer.compute_ground_duels(tl, pass_stats=ps)

    assert res["status"] == "ok"
    assert res["total_duels"] == 0

    cands = _collect_candidates(analyzer, tl, ps, fps)
    assert len(cands) == 1
    assert cands[0]["system_decision"] == "not_duel"
    assert cands[0]["reject_reasons"] == ["tangential"]
    assert cands[0]["tangential_speed_mps"] > 1.4


def test_ground_duels_accepts_closing_challenger_staying_in_contact():
    """
    Top sahibine kapanıp temas mesafesinde (~0,8 m) yeterli süre kalan rakip yerden ikili
    mücadele olarak sayılmalı; olay kaydında kapanma ve teğet hız özellikleri yer almalıdır.
    """
    fps = 25.0
    rows = []
    # f=0..24: A1 5,0 m/sn ile +x yönünde sürüyor; B1 karşıdan gelip 1,0 m'ye kadar kapanıyor.
    # f=25..44 (0,80 sn): B1, A1'in önünde durup temas mesafesinde (~0,8 m) kalıyor;
    #                     A1'in hızı 5,0 m/sn'den ~0,5 m/sn'ye düşüyor.
    # f=45..70: A1 topu koruyup uzaklaşıyor.
    a1_x = 30.0
    b1_x = 42.0
    for f in range(75):
        if f < 25:
            a1_x += 5.0 / fps
            b1_x -= 4.0 / fps
        elif f <= 44:
            a1_x += 0.5 / fps
            b1_x = a1_x + 0.8
        else:
            a1_x += 2.5 / fps
            b1_x = a1_x + 4.0

        rows.append(_row(f, "A_gk", "goalkeeper", "Team A", 5.0, 34.0, fps))
        rows.append(_row(f, "B_gk", "goalkeeper", "Team B", 100.0, 34.0, fps))
        rows.append(_row(f, "A1", "player", "Team A", a1_x, 34.0, fps))
        rows.append(_row(f, "B1", "player", "Team B", b1_x, 34.0, fps))
        rows.append(_row(f, "ball", "ball", None, a1_x, 34.0, fps))

    analyzer = MatchAnalyzer(pd.DataFrame(rows), fps=fps)
    tl, _ = analyzer.compute_possession()
    ps = analyzer.detect_passes(tl)
    res = analyzer.compute_ground_duels(tl, pass_stats=ps)

    assert res["status"] == "ok"
    assert res["total_duels"] == 1
    ev = res["events"][0]
    assert ev["carrier_track_id"] == "A1"
    assert ev["challenger_track_id"] == "B1"
    assert ev["outcome"] == "carrier_won"
    assert ev["closing_speed_mps"] >= 1.5
    assert ev["tangential_speed_mps"] <= 0.5
    assert ev["active_close_sec"] >= 0.5
    # Kaldırılan kapılara (etki, bbox) bağlı alanlar olay kaydında yer almamalı
    for removed in ("impact_signals", "carrier_speed_drop_mps", "bbox_max_iou", "reopen_speed_mps"):
        assert removed not in ev


def test_ground_duels_rejects_challenger_that_never_closes_in():
    """
    Top sahibinin yanında baştan beri duran (kapanma hareketi olmayan) rakip, 1,0 m mesafede
    1,0 sn kalsa bile sayılmaz: kapanma hızı kapısı tek başına eler (özel istisna yok).
    """
    fps = 25.0
    rows = []
    for f in range(50):
        rows.append(_row(f, "A_gk", "goalkeeper", "Team A", 5.0, 34.0, fps))
        rows.append(_row(f, "B_gk", "goalkeeper", "Team B", 100.0, 34.0, fps))
        rows.append(_row(f, "A1", "player", "Team A", 40.0, 34.0, fps))
        rows.append(_row(f, "B1", "player", "Team B", 41.0, 34.0, fps))
        rows.append(_row(f, "ball", "ball", None, 40.0, 34.0, fps))

    analyzer = MatchAnalyzer(pd.DataFrame(rows), fps=fps)
    tl, _ = analyzer.compute_possession()
    ps = analyzer.detect_passes(tl)
    res = analyzer.compute_ground_duels(tl, pass_stats=ps)

    assert res["status"] == "ok"
    assert res["total_duels"] == 0

    cands = _collect_candidates(analyzer, tl, ps, fps)
    assert len(cands) == 1
    assert cands[0]["reject_reasons"] == ["closing_speed"]


def test_export_duel_candidates_evaluate_precision_recall_and_suggestions(tmp_path):
    """
    utils/export_duel_candidates.py --evaluate modunun precision/recall/F1 hesabı,
    etiketsiz satırları atlaması ve eşik önerisi üretmesi doğrulanır.
    """
    from utils.export_duel_candidates import (
        CSV_COLUMNS,
        evaluate_labeled_candidates,
        main as export_main,
        select_candidates_with_cap,
    )

    labeled_rows = [
        # TP (2 adet)
        {
            "candidate_id": 1, "time_mmss": "01:00", "start_sec": 60.0, "end_sec": 60.9,
            "carrier_team": "Team A", "carrier_track_id": "10",
            "challenger_team": "Team B", "challenger_track_id": "20",
            "min_dist_m": 0.65, "duration_sec": 0.90, "closing_speed_mps": 2.4,
            "tangential_speed_mps": 0.8,
            "system_decision": "duel", "system_outcome": "challenger_won",
            "human_label": "duel", "human_note": "",
        },
        {
            "candidate_id": 2, "time_mmss": "02:00", "start_sec": 120.0, "end_sec": 120.7,
            "carrier_team": "Team B", "carrier_track_id": "21",
            "challenger_team": "Team A", "challenger_track_id": "11",
            "min_dist_m": 0.80, "duration_sec": 0.70, "closing_speed_mps": 1.9,
            "tangential_speed_mps": 1.0,
            "system_decision": "duel", "system_outcome": "carrier_won",
            "human_label": "evet", "human_note": "",
        },
        # FP (1 adet)
        {
            "candidate_id": 3, "time_mmss": "03:00", "start_sec": 180.0, "end_sec": 180.5,
            "carrier_team": "Team A", "carrier_track_id": "12",
            "challenger_team": "Team B", "challenger_track_id": "22",
            "min_dist_m": 1.75, "duration_sec": 0.45, "closing_speed_mps": 0.9,
            "tangential_speed_mps": 2.2,
            "system_decision": "duel", "system_outcome": "carrier_won",
            "human_label": "not_duel", "human_note": "yanindan gecme",
        },
        # FN (1 adet)
        {
            "candidate_id": 4, "time_mmss": "04:00", "start_sec": 240.0, "end_sec": 240.35,
            "carrier_team": "Team B", "carrier_track_id": "23",
            "challenger_team": "Team A", "challenger_track_id": "13",
            "min_dist_m": 0.70, "duration_sec": 0.35, "closing_speed_mps": 2.1,
            "tangential_speed_mps": 0.9,
            "system_decision": "not_duel", "system_outcome": "challenger_won",
            "human_label": "duel", "human_note": "kisa sert mudahale",
        },
        # TN (2 adet)
        {
            "candidate_id": 5, "time_mmss": "05:00", "start_sec": 300.0, "end_sec": 300.2,
            "carrier_team": "Team A", "carrier_track_id": "14",
            "challenger_team": "Team B", "challenger_track_id": "24",
            "min_dist_m": 1.90, "duration_sec": 0.20, "closing_speed_mps": 0.3,
            "tangential_speed_mps": 3.1,
            "system_decision": "not_duel", "system_outcome": "carrier_won",
            "human_label": "0", "human_note": "",
        },
        {
            "candidate_id": 6, "time_mmss": "06:00", "start_sec": 360.0, "end_sec": 360.16,
            "carrier_team": "Team B", "carrier_track_id": "25",
            "challenger_team": "Team A", "challenger_track_id": "15",
            "min_dist_m": 2.20, "duration_sec": 0.16, "closing_speed_mps": 0.5,
            "tangential_speed_mps": 2.9,
            "system_decision": "not_duel", "system_outcome": "carrier_won",
            "human_label": "hayir", "human_note": "",
        },
        # Etiketsiz satır (atlanmalı)
        {
            "candidate_id": 7, "time_mmss": "07:00", "start_sec": 420.0, "end_sec": 420.2,
            "carrier_team": "Team A", "carrier_track_id": "16",
            "challenger_team": "Team B", "challenger_track_id": "26",
            "min_dist_m": 1.50, "duration_sec": 0.20, "closing_speed_mps": 1.0,
            "tangential_speed_mps": 1.5,
            "system_decision": "not_duel", "system_outcome": "uncertain",
            "human_label": "", "human_note": "",
        },
    ]

    csv_path = tmp_path / "labeled_duels.csv"
    df_lab = pd.DataFrame(labeled_rows, columns=CSV_COLUMNS)
    df_lab.to_csv(csv_path, index=False)

    res = evaluate_labeled_candidates(df_lab)
    assert res["status"] == "ok"
    assert res["total_rows"] == 7
    assert res["labeled_rows"] == 6
    assert res["unlabeled_rows"] == 1

    cm = res["current_metrics"]
    assert cm["tp"] == 2
    assert cm["fp"] == 1
    assert cm["fn"] == 1
    assert cm["tn"] == 2
    assert cm["precision"] == pytest.approx(2.0 / 3.0, abs=1e-4)
    assert cm["recall"] == pytest.approx(2.0 / 3.0, abs=1e-4)
    assert cm["f1"] == pytest.approx(2.0 / 3.0, abs=1e-4)

    # Eşik önerisi hem CLI hem fonksiyon üzerinden üretilmeli ve en az mevcut F1 kadar iyi olmalı
    sugg = res["threshold_suggestions"]
    assert sugg is not None
    assert sugg["projected_metrics"]["f1"] >= cm["f1"]

    json_out = tmp_path / "eval_out.json"
    cli_res = export_main(["--evaluate", str(csv_path), "--json-out", str(json_out)])
    assert json_out.is_file()
    assert cli_res["current_metrics"]["tp"] == 2

    # Sınırda seçim tavanı (max_candidates): tüm duel satırları korunmalı, en sınırda not_duel seçilmeli
    mock_cands = [
        {"start_time_sec": 10.0, "end_time_sec": 11.0, "carrier_track_id": "1", "challenger_track_id": "2",
         "system_decision": "duel", "borderline_score": 1.0, "min_distance_m": 0.5, "duration_sec": 1.0},
        {"start_time_sec": 20.0, "end_time_sec": 20.2, "carrier_track_id": "1", "challenger_track_id": "3",
         "system_decision": "not_duel", "borderline_score": 0.40, "min_distance_m": 2.3, "duration_sec": 0.2},
        {"start_time_sec": 30.0, "end_time_sec": 30.3, "carrier_track_id": "1", "challenger_track_id": "4",
         "system_decision": "not_duel", "borderline_score": 0.92, "min_distance_m": 1.1, "duration_sec": 0.3},
    ]
    sel, meta = select_candidates_with_cap(mock_cands, max_candidates=2)
    assert meta["capped"] is True
    assert len(sel) == 2
    assert [c["challenger_track_id"] for c in sel] == ["2", "4"]

