"""
advanced_stats.py
-----------------
2D saha (metre) koordinatlı pas olaylarından takım ve iz (`track_id`) bazlı
gelişmiş pas metrikleri üretir:

1. **Orta (Cross)**:
   Hücum yönüne göre rakip yarı saha son üçte birinde (`x >= PITCH_LENGTH_M * 2/3`)
   ve kanat koridorunda (ceza sahası genişliğinin dışında, yani
   `y < 13.84 m` veya `y > 54.16 m`) başlayan, bitişi rakip ceza sahası içinde
   (`x >= 88.5 m`, `13.84 <= y <= 54.16 m`) olan paslar.
   - `crosses`: toplam orta girişimi (tamamlanan + top kaybı)
   - `crosses_completed`: ceza sahasında takım arkadaşına ulaşan (`completed_pass`)
   - `cross_accuracy_pct`: `crosses > 0` ise yüzde, payda 0 ise `None`

2. **Progresif Pas (Progressive Pass)**:
   Hücum yönünde rakip kale merkezine `(PITCH_LENGTH_M, PITCH_WIDTH_M / 2)` olan
   Öklid mesafesini en az `%25` (`PROGRESSIVE_PASS_GOAL_DIST_REDUCTION_RATIO`)
   azaltan **tamamlanmış** paslar (`event_type == "completed_pass"`).

   *Tanım seçim gerekçesi*:
   Sabit bölge eşikleri (kendi yarıda >=30 m, yarı geçişte >=15 m, rakip yarıda >=10 m)
   yerine rakip kaleye mesafede en az %25 azalma kuralı (Wyscout / StatsBomb
   tarzı göreli yaklaşma) seçilmiştir; çünkü:
   - Orta saha çizgisinde (`x = 52.5 m`) yapay bir sıçrama / süreksizlik yaratmaz,
   - Kendi yarı sahasından atılan ~22-28 m'lik hat kıran pasları da, rakip yarıda
     kanattan merkeze / ceza sahasına çevrilen yüksek değerli çapraz pasları da
     saha konumuna göre orantılı biçimde yakalar,
   - Farklı saha boyutlarına (`PITCH_LENGTH_M`, `PITCH_WIDTH_M`) tek bir ölçekten
     bağımsız oran sabitiyle doğal olarak uyum sağlar.

3. **Son Üçte Bire Giriş (`final_third_entries`) ve Ceza Sahasına Giriş (`box_entries`)**:
   - Son 1/3 girişi: başlangıcı son üçte bir dışında (`x < 70.0 m`), bitişi son
     üçte bir içinde (`x >= 70.0 m`) olan tamamlanmış paslar (tüm denemeler ayrıca
     `final_third_entry_attempts` alanında raporlanır).
   - Ceza sahası girişi: başlangıcı rakip ceza sahası dışında, bitişi rakip ceza
     sahası içinde olan tamamlanmış paslar (tüm denemeler ayrıca
     `box_entry_attempts` alanında raporlanır; başarılı ortalar da geometrik olarak
     ceza sahasına pasla giriş sayılır).

İlkeler:
- Tüm koordinatlar `modules.pitch_orientation.normalize_to_attack_right` ile
  "soldan sağa (+x) hücum" düzenine çevrilir.
- Koordinatı (`start_x/start_y/end_x/end_y`) veya hücum yönü (`attack_dir`)
  eksik/geçersiz olan olaylar sayılmaz, hiçbir değer uydurulmaz; kapsam
  (`coverage`) alanında ayrıntılı olarak bildirilir.
- Payda 0 olduğunda yüzdeler `None` döner.
- Oyuncu kırılımı `track_id` bazlıdır; kalıcı oyuncu kimliği olmadığı Türkçe
  `player_id_note` alanında açıkça belirtilir.
"""

from collections import defaultdict
import math
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import config
from modules.pitch_orientation import normalize_to_attack_right

_EPS = 1e-9
_TEAMS: Tuple[str, str] = ("Team A", "Team B")

PLAYER_ID_NOTE_TR = (
    "Oyuncu bazlı değerler geçici takip kimliği (track_id) üzerinden hesaplanmıştır; "
    "kamera kesmesi, kadraj dışına çıkma veya takipçi kimlik değişiminde (ID switch) "
    "aynı oyuncuya farklı iz numaraları atanabileceğinden kalıcı oyuncu kimliği değildir."
)

METHODOLOGY_NOTE_TR = (
    "Progresif pas: tamamlanmış pasın rakip kale merkezine olan mesafeyi en az "
    "%{prog_pct:g} azaltması. Orta: hücum son üçte birinde kanat koridorundan "
    "(ceza sahası genişliği dışından) ceza sahası içine gönderilen paslar. "
    "Son 1/3 girişi ve ceza sahası girişi pasla tamamlanan girişleri (ayrıca tüm "
    "deneme sayılarını) verir. Koordinatı veya hücum yönü eksik olaylar sayılmaz."
)


def parse_attack_dir(val: Any) -> Optional[int]:
    """
    Hücum yönünü (`+1`/`-1`, `'+x'`/`'-x'`) katı biçimde `+1` veya `-1` tam sayısına çevirir.
    Bilinmeyen, eksik (`None`), `0`, `bool` veya geçersiz değerlerde `None` döndürür.
    """
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("+x", "1", "+1"):
            return 1
        if s in ("-x", "-1"):
            return -1
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fv) or fv == 0.0:
        return None
    return 1 if fv > 0.0 else -1


def _clean_track_id(val: Any) -> Optional[str]:
    """Geçerli `track_id` metnini döndürür; eksikse `None`."""
    if val is None:
        return None
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return None
    s = str(val).strip()
    if not s or s.lower() in ("none", "nan", "null"):
        return None
    return s


def _geometry_bounds(
    pitch_length: Optional[float] = None,
    pitch_width: Optional[float] = None,
) -> Dict[str, float]:
    """Config sabitlerinden saha, son üçte bir ve ceza sahası sınırlarını türetir."""
    L = float(config.PITCH_LENGTH_M if pitch_length is None else pitch_length)
    W = float(config.PITCH_WIDTH_M if pitch_width is None else pitch_width)
    box_len = float(getattr(config, "PENALTY_BOX_LENGTH_M", 16.5))
    box_w = float(getattr(config, "PENALTY_BOX_WIDTH_M", 40.32))
    ft_ratio = float(getattr(config, "ADVANCED_FINAL_THIRD_START_RATIO", 2.0 / 3.0))
    prog_ratio = float(getattr(config, "PROGRESSIVE_PASS_GOAL_DIST_REDUCTION_RATIO", 0.25))

    return {
        "pitch_length_m": L,
        "pitch_width_m": W,
        "final_third_start_ratio": ft_ratio,
        "final_third_start_x_m": L * ft_ratio,
        "penalty_box_length_m": box_len,
        "penalty_box_width_m": box_w,
        "penalty_box_x_min_m": L - box_len,
        "penalty_box_y_min_m": (W - box_w) / 2.0,
        "penalty_box_y_max_m": (W + box_w) / 2.0,
        "progressive_goal_dist_reduction_ratio": prog_ratio,
    }


def is_in_penalty_box(
    x: float,
    y: float,
    pitch_length: Optional[float] = None,
    pitch_width: Optional[float] = None,
) -> bool:
    """Soldan sağa (+x) normalize koordinatın rakip ceza sahası içinde olup olmadığını döndürür."""
    g = _geometry_bounds(pitch_length=pitch_length, pitch_width=pitch_width)
    return (
        (g["penalty_box_x_min_m"] - _EPS) <= x <= (g["pitch_length_m"] + _EPS)
        and (g["penalty_box_y_min_m"] - _EPS) <= y <= (g["penalty_box_y_max_m"] + _EPS)
    )


def is_in_wide_corridor(
    y: float,
    pitch_width: Optional[float] = None,
) -> bool:
    """Soldan sağa (+x) normalize y koordinatının ceza sahası genişliği dışında (kanat) olup olmadığını döndürür."""
    g = _geometry_bounds(pitch_width=pitch_width)
    return (y < g["penalty_box_y_min_m"] - _EPS) or (y > g["penalty_box_y_max_m"] + _EPS)


def classify_pass_event(
    event: Dict[str, Any],
    pitch_length: Optional[float] = None,
    pitch_width: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Tek bir pas olayını orta, progresif pas, son 1/3 girişi ve ceza sahası girişi
    açısından sınıflandırır. Koordinat veya hücum yönü eksikse `evaluable=False` döner.
    """
    base = {
        "evaluable": False,
        "exclusion_reason": None,
        "is_completed": False,
        "is_cross": False,
        "is_cross_completed": False,
        "is_progressive": False,
        "is_final_third_entry": False,
        "is_final_third_entry_attempt": False,
        "is_box_entry": False,
        "is_box_entry_attempt": False,
        "goal_distance_reduction_pct": None,
    }
    if not isinstance(event, dict):
        base["exclusion_reason"] = "missing_coords"
        return base

    g = _geometry_bounds(pitch_length=pitch_length, pitch_width=pitch_width)
    L = g["pitch_length_m"]
    W = g["pitch_width_m"]

    # Önce koordinatların varlığını ve sonluluğunu doğrula (yön eksikliğinden ayrı saymak için)
    raw_sx = event.get("start_x")
    raw_sy = event.get("start_y")
    raw_ex = event.get("end_x")
    raw_ey = event.get("end_y")
    check_s = normalize_to_attack_right(raw_sx, raw_sy, 1, pitch_length=L, pitch_width=W)
    check_e = normalize_to_attack_right(raw_ex, raw_ey, 1, pitch_length=L, pitch_width=W)
    if check_s[0] is None or check_s[1] is None or check_e[0] is None or check_e[1] is None:
        base["exclusion_reason"] = "missing_coords"
        return base

    adir = parse_attack_dir(event.get("attack_dir"))
    if adir is None:
        base["exclusion_reason"] = "missing_attack_dir"
        return base

    sx, sy = normalize_to_attack_right(raw_sx, raw_sy, adir, pitch_length=L, pitch_width=W)
    ex, ey = normalize_to_attack_right(raw_ex, raw_ey, adir, pitch_length=L, pitch_width=W)
    if sx is None or sy is None or ex is None or ey is None:
        base["exclusion_reason"] = "missing_coords"
        return base

    is_completed = event.get("event_type") == "completed_pass"
    ft_x = g["final_third_start_x_m"]
    box_x_min = g["penalty_box_x_min_m"]
    box_y_min = g["penalty_box_y_min_m"]
    box_y_max = g["penalty_box_y_max_m"]
    prog_ratio = g["progressive_goal_dist_reduction_ratio"]

    start_in_ft = sx >= (ft_x - _EPS)
    end_in_ft = ex >= (ft_x - _EPS)
    start_in_wide = (sy < box_y_min - _EPS) or (sy > box_y_max + _EPS)
    start_in_box = (box_x_min - _EPS) <= sx <= (L + _EPS) and (box_y_min - _EPS) <= sy <= (box_y_max + _EPS)
    end_in_box = (box_x_min - _EPS) <= ex <= (L + _EPS) and (box_y_min - _EPS) <= ey <= (box_y_max + _EPS)

    # 1. Orta (cross): son 1/3 + kanat koridorundan ceza sahası içine
    is_cross = bool(start_in_ft and start_in_wide and end_in_box)
    is_cross_completed = bool(is_cross and is_completed)

    # 2. Progresif pas: rakip kale merkezine (L, W/2) mesafeyi en az %25 azaltan tamamlanmış pas
    goal_x = L
    goal_y = W / 2.0
    dist_start = math.hypot(goal_x - sx, goal_y - sy)
    dist_end = math.hypot(goal_x - ex, goal_y - ey)
    if dist_start > _EPS:
        red_ratio = (dist_start - dist_end) / dist_start
        red_pct = round(red_ratio * 100.0, 2)
        is_progressive = bool(is_completed and (red_ratio >= prog_ratio - _EPS))
    else:
        red_pct = None
        is_progressive = False

    # 3. Son 1/3 girişi ve ceza sahası girişi (pasla)
    is_ft_attempt = bool((not start_in_ft) and end_in_ft)
    is_ft_entry = bool(is_ft_attempt and is_completed)

    is_box_attempt = bool((not start_in_box) and end_in_box)
    is_box_entry = bool(is_box_attempt and is_completed)

    return {
        "evaluable": True,
        "exclusion_reason": None,
        "is_completed": is_completed,
        "is_cross": is_cross,
        "is_cross_completed": is_cross_completed,
        "is_progressive": is_progressive,
        "is_final_third_entry": is_ft_entry,
        "is_final_third_entry_attempt": is_ft_attempt,
        "is_box_entry": is_box_entry,
        "is_box_entry_attempt": is_box_attempt,
        "goal_distance_reduction_pct": red_pct,
    }


def _build_coverage_dict(
    total: int,
    evaluable: int,
    missing_coords: int,
    missing_dir: int,
) -> Dict[str, Any]:
    """Kapsam istatistiklerini ve Türkçe açıklama notunu oluşturur."""
    evaluable_pct = round((evaluable / total) * 100.0, 1) if total > 0 else None
    excluded = total - evaluable
    if total == 0:
        note = "Değerlendirilecek pas olayı yok."
    elif excluded == 0:
        note = f"Tüm pas olayları ({evaluable}/{total}) geçerli saha koordinatı ve hücum yönüyle değerlendirildi."
    elif evaluable == 0:
        note = (
            f"Hiçbir pas olayı değerlendirilemedi (0/{total}); "
            f"{missing_coords} olay eksik koordinat, {missing_dir} olay eksik hücum yönü nedeniyle hariç tutuldu."
        )
    else:
        note = (
            f"{evaluable}/{total} pas olayı (%{evaluable_pct}) değerlendirildi; "
            f"{missing_coords} olay eksik koordinat, {missing_dir} olay eksik hücum yönü nedeniyle hariç tutuldu."
        )
    return {
        "total_pass_events": int(total),
        "evaluable_pass_events": int(evaluable),
        "excluded_missing_coords": int(missing_coords),
        "excluded_missing_attack_dir": int(missing_dir),
        "evaluable_pct": evaluable_pct,
        "note": note,
    }


def _new_counter_bucket() -> Dict[str, int]:
    return {
        "total": 0,
        "evaluable": 0,
        "missing_coords": 0,
        "missing_attack_dir": 0,
        "crosses": 0,
        "crosses_completed": 0,
        "progressive_passes": 0,
        "final_third_entries": 0,
        "final_third_entry_attempts": 0,
        "box_entries": 0,
        "box_entry_attempts": 0,
    }


def _accumulate(bucket: Dict[str, int], cls_res: Dict[str, Any]) -> None:
    bucket["total"] += 1
    if not cls_res["evaluable"]:
        if cls_res["exclusion_reason"] == "missing_attack_dir":
            bucket["missing_attack_dir"] += 1
        else:
            bucket["missing_coords"] += 1
        return
    bucket["evaluable"] += 1
    if cls_res["is_cross"]:
        bucket["crosses"] += 1
    if cls_res["is_cross_completed"]:
        bucket["crosses_completed"] += 1
    if cls_res["is_progressive"]:
        bucket["progressive_passes"] += 1
    if cls_res["is_final_third_entry"]:
        bucket["final_third_entries"] += 1
    if cls_res["is_final_third_entry_attempt"]:
        bucket["final_third_entry_attempts"] += 1
    if cls_res["is_box_entry"]:
        bucket["box_entries"] += 1
    if cls_res["is_box_entry_attempt"]:
        bucket["box_entry_attempts"] += 1


def compute_advanced_passing_stats(
    pass_events: Optional[List[Dict[str, Any]]],
    is_calibrated: bool = True,
    pitch_length: Optional[float] = None,
    pitch_width: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Pas olayları listesinden takım ve `track_id` bazlı gelişmiş pas metriklerini hesaplar.

    Parametreler:
      - `pass_events`: `MatchAnalyzer.detect_passes(...)["events"]` yapısındaki pas sözlükleri
      - `is_calibrated`: Saha kalibrasyonu yoksa sayı uydurmaz, `status="not_calibrated"` döner
      - `pitch_length`, `pitch_width`: İsteğe bağlı saha ölçüleri (varsayılan: `config.PITCH_LENGTH_M/WIDTH_M`)
    """
    if not is_calibrated:
        return {
            "status": "not_calibrated",
            "note": "Saha kalibrasyonu olmadığı için gelişmiş pas metrikleri üretilmedi.",
            "player_id_note": PLAYER_ID_NOTE_TR,
        }

    g = _geometry_bounds(pitch_length=pitch_length, pitch_width=pitch_width)
    events = pass_events or []

    overall_bucket = _new_counter_bucket()
    team_buckets: Dict[str, Dict[str, int]] = {t: _new_counter_bucket() for t in _TEAMS}
    player_buckets: Dict[Tuple[str, str], Dict[str, int]] = defaultdict(_new_counter_bucket)

    for ev in events:
        if not isinstance(ev, dict):
            continue
        team = ev.get("from_team")
        if team not in team_buckets:
            continue

        cls_res = classify_pass_event(
            ev,
            pitch_length=g["pitch_length_m"],
            pitch_width=g["pitch_width_m"],
        )
        _accumulate(overall_bucket, cls_res)
        _accumulate(team_buckets[team], cls_res)

        tid = _clean_track_id(ev.get("from_track_id"))
        if tid is not None and cls_res["evaluable"]:
            _accumulate(player_buckets[(tid, team)], cls_res)

    team_stats: Dict[str, Dict[str, Any]] = {}
    for tname in _TEAMS:
        b = team_buckets[tname]
        cross_pct = (
            round((b["crosses_completed"] / b["crosses"]) * 100.0, 1)
            if b["crosses"] > 0
            else None
        )
        team_stats[tname] = {
            "crosses": b["crosses"],
            "crosses_completed": b["crosses_completed"],
            "cross_accuracy_pct": cross_pct,
            "progressive_passes": b["progressive_passes"],
            "final_third_entries": b["final_third_entries"],
            "final_third_entry_attempts": b["final_third_entry_attempts"],
            "box_entries": b["box_entries"],
            "box_entry_attempts": b["box_entry_attempts"],
            "coverage": _build_coverage_dict(
                total=b["total"],
                evaluable=b["evaluable"],
                missing_coords=b["missing_coords"],
                missing_dir=b["missing_attack_dir"],
            ),
        }

    player_stats: List[Dict[str, Any]] = []
    for (tid, tm), b in player_buckets.items():
        cross_pct = (
            round((b["crosses_completed"] / b["crosses"]) * 100.0, 1)
            if b["crosses"] > 0
            else None
        )
        player_stats.append({
            "track_id": tid,
            "team": tm,
            "evaluable_passes": b["evaluable"],
            "crosses": b["crosses"],
            "crosses_completed": b["crosses_completed"],
            "cross_accuracy_pct": cross_pct,
            "progressive_passes": b["progressive_passes"],
            "final_third_entries": b["final_third_entries"],
            "final_third_entry_attempts": b["final_third_entry_attempts"],
            "box_entries": b["box_entries"],
            "box_entry_attempts": b["box_entry_attempts"],
        })

    player_stats.sort(
        key=lambda r: (
            r["progressive_passes"] + r["final_third_entries"] + r["box_entries"] + r["crosses"],
            r["progressive_passes"],
            r["evaluable_passes"],
            r["team"],
            r["track_id"],
        ),
        reverse=True,
    )

    thresholds = {
        "pitch_length_m": round(g["pitch_length_m"], 2),
        "pitch_width_m": round(g["pitch_width_m"], 2),
        "final_third_start_ratio": round(g["final_third_start_ratio"], 4),
        "final_third_start_x_m": round(g["final_third_start_x_m"], 2),
        "penalty_box_length_m": round(g["penalty_box_length_m"], 2),
        "penalty_box_width_m": round(g["penalty_box_width_m"], 2),
        "penalty_box_x_min_m": round(g["penalty_box_x_min_m"], 2),
        "penalty_box_y_min_m": round(g["penalty_box_y_min_m"], 2),
        "penalty_box_y_max_m": round(g["penalty_box_y_max_m"], 2),
        "progressive_goal_dist_reduction_ratio": g["progressive_goal_dist_reduction_ratio"],
    }

    return {
        "status": "ok",
        "methodology_note": METHODOLOGY_NOTE_TR.format(
            prog_pct=g["progressive_goal_dist_reduction_ratio"] * 100.0
        ),
        "player_id_note": PLAYER_ID_NOTE_TR,
        "thresholds": thresholds,
        "coverage": _build_coverage_dict(
            total=overall_bucket["total"],
            evaluable=overall_bucket["evaluable"],
            missing_coords=overall_bucket["missing_coords"],
            missing_dir=overall_bucket["missing_attack_dir"],
        ),
        "team_stats": team_stats,
        "player_stats": player_stats,
    }
