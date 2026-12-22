"""
match_plan.py
-------------
Teknik direktör için sade maç planı -> `match_plan.json`.

Her madde "ne gördük -> kanıt -> ne denenebilir" biçimindedir. Kurallar sabittir, metinler
hazır kalıptır; yapay metin üretimi yoktur. Bir konu üç sonuçtan birini verir:
madde, "yeterli veri yok" (insufficient) ya da "belirgin fark yok" (no_pattern).

Girdi (run_dir): match_analytics_summary.json, zone_summary.json, formation_phases.json
"""

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from modules.zone_stats import LANES, TEAMS, THIRDS, _cell, _half_table, _orient

OUTPUT_NAME = "match_plan.json"

# Ölçümlerin elle etiketli tek maçtaki doğruluğu (F1 / kare doğruluğu; 22 Aralık 2026, ihtiyatlı uç)
TRUST = {"possession": 0.84, "pass": 0.70, "turnover": 0.44}
MIN_TRUST = 0.50            # altındaki ölçüm yalnız "zayıf işaret" olur; dizilişte güven altındaysa madde çıkmaz

# En az örnek
MIN_POSSESSION_SEC = 60.0   # takımın topa sahip olduğu, topun yeri bilinen süre
MIN_PASSES = 30
MIN_TURNOVERS = 10
MIN_LANE_TURNOVERS = 5
SHORT_VIDEO_SEC = 40 * 60   # bundan kısa görüntüde "maçın bütününe genellemeyin" uyarısı

# Belirginlik eşikleri
SIDE_SHARE = 0.60           # sol+sağ içindeki pay
DEF_THIRD_SHARE = 0.50
ATT_THIRD_SHARE = 0.40
HIGH_LINE_M = 45.0          # kendi kalesine uzaklık; orta saha çizgisi 52,5 m
DEEP_LINE_M = 30.0
WILSON_Z = 1.96             # %95: farkın şansla açıklanamaması için

MAX_ITEMS_PER_TEAM = 3
MAX_TIMES = 6

NO_DATA = "Bunu söylemek için yeterli veri yok"

# Savunma hattındaki oyuncu sayısı -> (rakipse, kendi takımınızsa)
BACK_LINE_TIPS = {
    "3": ("Üçlü savunmanın dışında, kanat arkasına koşular deneyin.",
          "Üçlünün yanında kalan kanat arkasını kimin kapatacağını netleştirin."),
    "4": ("Bek ile stoperin arasına koşular deneyin.",
          "Bek ile stoper arasındaki mesafeyi kısa tutmayı çalışın."),
    "5": ("Beşli savunmanın önünde top yapıp uzaktan şut ve ters kanat deneyin.",
          "Beşli savunmanın önünde boş adam bırakmamaya çalışın."),
}


def _wilson_low(k: int, n: int) -> float:
    """k/n oranının %95 alt sınırı: az örnekte oranı şişirmemek için."""
    if n <= 0:
        return 0.0
    p, z2 = k / n, WILSON_Z ** 2
    return (p + z2 / (2 * n) - WILSON_Z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))) / (1 + z2 / n)


def _pct(share: float) -> str:
    return f"%{share * 100:.0f}"


def _spread(times: List[float]) -> List[float]:
    """En çok MAX_TIMES an: hep ilk dakikalardan değil, görüntünün tamamına yayılmış."""
    if len(times) <= MAX_TIMES:
        return times
    return [times[int(i)] for i in np.linspace(0, len(times) - 1, MAX_TIMES)]


def _item(seen: str, evidence: str, tips: Tuple[str, str], source: str, screen: str,
          times: Optional[List[float]] = None) -> Dict[str, Any]:
    return {"seen": seen, "evidence": evidence, "weak": TRUST.get(source, 1.0) < MIN_TRUST,
            "try_if_opponent": tips[0], "try_if_own": tips[1],
            "screen": screen, "times_sec": _spread(times or [])}


def _event_cells(summary: Dict[str, Any], team: str) -> List[Tuple[int, int, float, bool]]:
    """Takımın pasları: (koridor, bölüm, saniye, top kaybı mı) — Bölgeler ekranıyla aynı hesap."""
    starts, dirs = _half_table(summary)
    out = []
    for e in (summary.get("passes") or {}).get("events") or []:
        if e.get("from_team") != team or e.get("event_type") not in ("completed_pass", "turnover"):
            continue
        if None in (e.get("start_frame"), e.get("start_x"), e.get("start_y")):
            continue
        ox, oy = _orient(team, np.array([int(e["start_frame"])]), np.array([float(e["start_x"])]),
                         np.array([float(e["start_y"])]), starts, dirs)
        c = int(_cell(ox, oy)[0])
        if c >= 0:
            lane, third = divmod(c, len(THIRDS))
            out.append((lane, third, round(float(e["start_time_sec"]), 1), e["event_type"] == "turnover"))
    return sorted(out, key=lambda r: r[2])


# ----------------------------------------------------------------- kurallar
# Her kural: madde sözlüğü | "yeterli veri yok" gerekçesi (str) | None (belirgin fark yok)
def _rule_side(sec: np.ndarray, passes: List[Tuple]) -> Any:
    if sec.sum() < MIN_POSSESSION_SEC or len(passes) < MIN_PASSES:
        return _few(sec, passes)
    s_left, s_right = float(sec[:2].sum()), float(sec[3:].sum())
    p_left = [p for p in passes if p[0] < 2]
    p_right = [p for p in passes if p[0] > 2]
    left = s_left >= s_right
    share = max(s_left, s_right) / max(s_left + s_right, 1e-9)
    chosen = p_left if left else p_right
    n_side = len(p_left) + len(p_right)
    # süre ve pas aynı yönü göstermeli
    if share < SIDE_SHARE or _wilson_low(len(chosen), n_side) <= 0.5:
        return None
    side, other = ("sol", "sağ") if left else ("sağ", "sol")
    return _item(
        f"Oyunu daha çok {side} tarafından kuruyor.",
        f"Merkez dışında topla geçen sürenin {_pct(share)} kadarı {side} tarafta; "
        f"merkez dışından başlayan {n_side} pasın {len(chosen)} tanesi de oradan.",
        (f"Sizin {other} tarafınıza yükleniyorlar: orada bek ile kanat oyuncusu birlikte savunsun, "
         "topu kazanınca oyunu ters tarafa çevirmeyi deneyin.",
         f"Oyun tek tarafa yaslanıyor; topu {other} tarafa daha erken çevirmeyi deneyin."),
        "pass", "zones", [p[2] for p in chosen])


def _rule_territory(sec: np.ndarray, passes: List[Tuple]) -> Any:
    if sec.sum() < MIN_POSSESSION_SEC or len(passes) < MIN_PASSES:
        return _few(sec, passes)
    share = sec.sum(axis=0) / sec.sum()
    cnt = np.bincount([p[1] for p in passes], minlength=len(THIRDS))
    for k, limit, seen, tips in (
        (0, DEF_THIRD_SHARE, "Topu en çok kendi savunma bölümünde tutuyor.",
         ("Önde baskı deneyin: top zaten kendi kalelerine yakın dolaşıyor.",
          "Savunmadan çıkışta orta sahadan bir oyuncunun topa yaklaşmasını deneyin.")),
        (2, ATT_THIRD_SHARE, "Topu en çok hücum bölümünde tutuyor.",
         ("Ceza sahası önünü kalabalık tutun, topu kazanınca arkaya hızlı çıkın.",
          "Baskınız ileride; top kaybında arkada kimin kalacağını netleştirin.")),
    ):
        if share[k] >= limit and int(cnt.argmax()) == k:
            return _item(
                seen,
                f"Topla geçen {sec.sum():.0f} saniyenin {_pct(share[k])} kadarı orada; "
                f"{len(passes)} pasın {int(cnt[k])} tanesi de oradan başladı.",
                tips, "pass", "zones", [p[2] for p in passes if p[1] == k])
    return None


def _few(sec: np.ndarray, passes: List[Tuple]) -> str:
    return (f"Topla geçen süre {sec.sum():.0f} sn, pas {len(passes)}; "
            f"en az {MIN_POSSESSION_SEC:.0f} sn ve {MIN_PASSES} pas gerekir.")


def _rule_line(shape: Dict[str, Any], opp_sec: float) -> Any:
    line = shape.get("out_of_possession_defensive_line_m")
    if line is None:
        return "Savunma hattının yeri ölçülemedi."
    if (shape.get("coverage") or {}).get("level") != "high":
        return "Takımın tamamı kadrajda yeterince görünmüyor."
    if opp_sec < MIN_POSSESSION_SEC:
        return f"Topun rakipte olduğu süre {opp_sec:.0f} sn; en az {MIN_POSSESSION_SEC:.0f} sn gerekir."
    if DEEP_LINE_M < line < HIGH_LINE_M:
        return None
    evidence = (f"Top rakipteyken savunma hattı kendi kalesinden yaklaşık {line:.0f} metre uzakta "
                f"({opp_sec:.0f} saniyelik ölçüm).")
    if line >= HIGH_LINE_M:
        return _item("Savunmayı önde kuruyor, arkasında geniş alan kalıyor.", evidence,
                     ("Savunma arkasına erken koşu ve derin pas deneyin.",
                      "Arkaya atılan toplara karşı kaleci ve stoperlerin geri koşusunu çalışın."),
                     "possession", "summary")
    return _item("Savunmayı kendi kalesine yakın kuruyor.", evidence,
                 ("Arkada boşluk az: kanattan genişleyin, ceza sahası önüne geriden koşular deneyin.",
                  "Top rakipteyken hattı birkaç metre öne almayı deneyin; kazandığınız top kaleden uzak olur."),
                 "possession", "summary")


def _rule_formation(blocks: Dict[str, Any]) -> Any:
    best = 0.0
    for phase, intro in (("out_of_possession", "Top rakipteyken"), ("overall", "Genelde")):
        b = blocks.get(phase) or {}
        conf = float(b.get("confidence") or 0.0)
        if b.get("status") != "ok" or not b.get("formation"):
            continue
        best = max(best, conf)
        tips = BACK_LINE_TIPS.get(str(b["formation"]).split("-")[0])
        if conf >= MIN_TRUST and tips:
            return _item(f"{intro} {b['formation']} diziliyor.",
                         f"Diziliş güveni {_pct(conf)}, {float(b.get('seconds') or 0):.0f} saniyelik ölçüm.",
                         tips, "formation", "formation")
    if best == 0.0:
        return "Diziliş ölçülemedi."
    return f"Diziliş net değil (en yüksek güven {_pct(best)}, en az {_pct(MIN_TRUST)} gerekir)."


def _rule_turnover(passes: List[Tuple]) -> Any:
    lost = [p for p in passes if p[3]]
    if len(lost) < MIN_TURNOVERS:
        return f"Yalnız {len(lost)} top kaybı bulundu; en az {MIN_TURNOVERS} gerekir."
    cnt = np.bincount([p[0] for p in lost], minlength=len(LANES))
    k = int(cnt.argmax())
    base = sum(p[0] == k for p in passes) / len(passes)
    # o koridordan çok pas yapıldığı için değil, pas payına göre de fazla kayıp olmalı
    if cnt[k] < MIN_LANE_TURNOVERS or _wilson_low(int(cnt[k]), len(lost)) <= base:
        return None
    where = LANES[k][1].lower()
    mirror = LANES[len(LANES) - 1 - k][1].lower()
    return _item(
        f"Top kayıpları şu koridorda toplanıyor olabilir: {where}.",
        f"{len(lost)} top kaybının {int(cnt[k])} tanesi orada; paslarının ise {_pct(base)} kadarı oradan.",
        (f"Önce anları izleyin; doğruysa baskı tuzağını o koridora kurun (sizin için: {mirror}).",
         "Önce anları izleyin; doğruysa o koridorda topu alana yakın bir pas seçeneği daha verin."),
        "turnover", "zones", [p[2] for p in lost if p[0] == k])


# ----------------------------------------------------------------- ana işlev
def _read(run_dir: str, name: str) -> Dict[str, Any]:
    path = os.path.join(run_dir, name)
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, dict) else {}


def _zone_seconds(zones: Dict[str, Any], team: str) -> np.ndarray:
    """Topla geçen saniye: 5 koridor x 3 bölüm."""
    grid = np.zeros((len(LANES), len(THIRDS)))
    lanes, thirds = [k for k, _ in LANES], [k for k, _ in THIRDS]
    for z in ((zones.get("teams") or {}).get(team) or {}).get("zones") or []:
        grid[lanes.index(z["lane"]), thirds.index(z["third"])] = float(z.get("possession_sec") or 0)
    return grid


def _result(status: str, reason: Optional[str], teams: Dict[str, Any], notes: List[str]) -> Dict[str, Any]:
    return {"version": 1, "status": status, "reason": reason, "teams": teams, "notes": notes}


def compute_match_plan(run_dir: str) -> Dict[str, Any]:
    """Maç planını sözlük olarak üretir (yazmaz)."""
    summary = _read(run_dir, "match_analytics_summary.json")
    zones = _read(run_dir, "zone_summary.json")
    formation = _read(run_dir, "formation_phases.json")
    if zones.get("status") != "ok":
        return _result("insufficient", zones.get("reason") or "Bölge verisi yok.", {}, [])

    seconds = {t: _zone_seconds(zones, t) for t in TEAMS}
    teams: Dict[str, Any] = {}
    for team, opp in (TEAMS, TEAMS[::-1]):
        sec, passes = seconds[team], _event_cells(summary, team)
        shape = ((summary.get("team_shape") or {}).get("teams") or {}).get(team) or {}
        items, insufficient, no_pattern = [], [], []
        for topic, res in (
            ("Hangi taraftan oynadığı", _rule_side(sec, passes)),
            ("Topu nerede tuttuğu", _rule_territory(sec, passes)),
            ("Savunma hattının yeri", _rule_line(shape, float(seconds[opp].sum()))),
            ("Dizilişi", _rule_formation((formation.get("teams") or {}).get(team) or {})),
            ("Topu nerede kaybettiği", _rule_turnover(passes)),
        ):
            if isinstance(res, dict):
                items.append(res)
            elif res:
                insufficient.append({"topic": topic, "text": NO_DATA, "reason": res})
            else:
                no_pattern.append(topic)
        teams[team] = {"items": items[:MAX_ITEMS_PER_TEAM], "insufficient": insufficient,
                       "no_pattern": no_pattern}

    notes = [
        "Pas ve sahiplik kameradan kestirilir, kusursuz değildir: elle etiketli tek maçta pas doğruluğu yaklaşık "
        f"{_pct(TRUST['pass'])}, sahiplik {_pct(TRUST['possession'])}, top kaybı {_pct(TRUST['turnover'])} ölçüldü.",
        "Öneriler hazır kurallardan gelir; karar vermeden önce anları videodan izleyin.",
        "Pres sayıları henüz elle doğrulanmadığı için plana alınmadı.",
    ]
    fps = float(summary.get("fps") or 0)
    dur = float((summary.get("possession") or {}).get("total_frames") or 0) / fps if fps > 0 else 0.0
    if 0 < dur < SHORT_VIDEO_SEC:
        length = f"{dur / 60:.0f} dakika" if dur >= 120 else f"{dur:.0f} saniye"
        notes.insert(0, f"Görüntü yalnız {length}; bulguları maçın bütününe genellemeyin.")
    if not any(t["items"] for t in teams.values()):
        return _result("insufficient", "Eşikleri geçen bulgu çıkmadı.", teams, notes)
    return _result("ok", None, teams, notes)


def write_match_plan(run_dir: str) -> Optional[str]:
    """`match_plan.json` dosyasını run_dir içine yazar; analiz özeti yoksa ya da yazılamazsa None."""
    if not os.path.isfile(os.path.join(run_dir, "match_analytics_summary.json")):
        return None
    try:
        data = compute_match_plan(run_dir)
    except Exception:  # bozuk/sözleşme dışı girdi raporu düşürmesin, eski plan da ekranda kalmasın
        data = _result("insufficient", "Analiz dosyaları okunamadı.", {}, [])
    out = os.path.join(run_dir, OUTPUT_NAME)
    try:
        with open(out + ".tmp", "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2, allow_nan=False)
        os.replace(out + ".tmp", out)
    except (OSError, ValueError):
        return None
    return out
