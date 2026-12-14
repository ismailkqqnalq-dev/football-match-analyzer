"""
carry_stats.py
--------------
2D saha (metre) koordinatlı top sahiplik zaman çizelgesinden **top taşıma (ball carry —
yaklaşık)** metriklerini üretir.

*Taşıma*: bir oyuncunun topu kontrol ettiği kesintisiz süre boyunca topun başlangıç ve
bitiş konumu arasındaki net ilerleme. Sahiplik periyotları (`MatchAnalyzer._extract_spells`)
ve pas olayları yeniden kullanılır; sahiplik burada yeniden hesaplanmaz.

Sayılma koşulları (hepsi `config.CARRY_*` altında):
- net ilerleme >= `CARRY_MIN_DISTANCE_M` (3 m),
- süre >= `CARRY_MIN_DURATION_SEC` (0,5 sn),
- net mesafe / süre <= `CARRY_MAX_SPEED_MPS` (10 m/sn; oyuncu koşu hızı tavanı),
- taşıma içinde tek adımda >= `CARRY_JUMP_MIN_STEP_M` ve hız tavanını aşan top sıçraması yok,
- taşıma, `MatchAnalyzer` tarafından işaretlenen top süreksizliği (ışınlanma) içermiyor.

Top-oyuncu birlikte ilerleme (co-move) kuralı (izleme verisi `tracking_df` verilirse):
- oyuncu kaleci değil,
- oyuncunun kendi ayak noktası >= `CARRY_MIN_PLAYER_DISPLACEMENT_M` (5 m) ilerlemiş,
- topun gerçek tespitlerinin >= `CARRY_MIN_BALL_NEAR_FRACTION` (%70) kadarı oyuncuya
  `CARRY_BALL_NEAR_DIST_M` (2 m) içinde (top ayakta, boşta değil),
- süre >= `CARRY_COMOVE_MIN_DURATION_SEC` (1,2 sn; ~3 dokunuş).
Doğrulanamayan (oyuncu/top verisi yok) taşıma sayılmaz.

Aynı oyuncunun kontrol kareleri arasında `CARRY_MAX_CONTROL_GAP_SEC` aşan boşluk taşımayı
böler: top oyuncudan koptuysa sonraki temas yeni taşımadır, kopuk süredeki top yolu taşıma
mesafesine katılmaz.

Taşıma türleri (hücum yönü `normalize_to_attack_right` ile soldan sağa çevrilir):
- **Progresif taşıma**: rakip kale merkezine mesafeyi en az `%25`
  (`CARRY_PROGRESSIVE_GOAL_DIST_REDUCTION_RATIO`, progresif pasla aynı sabit) azaltan taşıma.
- **Son 1/3'e taşıma**: başlangıcı son üçte bir dışında, bitişi içinde.
- **Ceza sahasına taşıma**: başlangıcı rakip ceza sahası dışında, bitişi içinde.

İlkeler ("sıfır uydurma"):
- Hücum yönü bilinmeyen taşımada progresif / bölge alanları `None` kalır ve sayılmaz;
  hiçbiri belirlenemiyorsa takım/oyuncu sayacı `None` ("veri yok") döner.
- Taşıma yoksa ortalama mesafe `None` döner; kalibrasyon yoksa sayı üretilmez.
- Metrik her zaman "yaklaşık" etiketlidir (`approximate=True`): top tespiti gürültülüdür.
- Oyuncu kırılımı `track_id` bazlıdır; kalıcı oyuncu kimliği değildir.
"""

from collections import defaultdict
import math
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import config
from modules.advanced_stats import (
    _clean_track_id,
    _geometry_bounds,
    is_in_penalty_box,
    parse_attack_dir,
)
from modules.analytics_common import _encode_clean_strings
from modules.pitch_orientation import has_discontinuity_between, normalize_to_attack_right

_TEAMS: Tuple[str, str] = ("Team A", "Team B")
_EPS = 1e-9

PLAYER_ID_NOTE_TR = (
    "Oyuncu bazlı taşıma değerleri geçici takip kimliği (track_id) üzerinden hesaplanmıştır; "
    "kalıcı oyuncu kimliği değildir."
)

NOT_CALIBRATED_NOTE_TR = "Saha kalibrasyonu olmadığı için top taşıma metrikleri üretilmedi."

METHODOLOGY_NOTE_TR = (
    "Top taşıma (yaklaşık): oyuncunun topu kontrol ettiği kesintisiz sürede topun en az "
    "{min_dist:g} m ilerlemesi (en az {min_dur:g} sn). Top verisindeki sıçramalar "
    "(koşu hızı tavanı {max_speed:g} m/sn aşan veya süreksizlik içeren hareketler) elenir. "
    "Progresif taşıma: rakip kale merkezine mesafeyi en az %{prog_pct:g} azaltan taşıma. "
    "Oyuncunun kendisi de ilerlemeli, top çoğunlukla ayağında kalmalı ve kontrol yeterince "
    "uzun sürmeli; kaleci kontrolü, boştaki top ve kısa kontrol+pas taşıma sayılmaz. "
    "Hücum yönü bilinmeyen taşımalar progresif ve bölge sayılarına katılmaz. "
    "Top tespiti gürültülü olduğundan değerler yaklaşıktır."
)


def load_carry_thresholds(
    pitch_length: Optional[float] = None,
    pitch_width: Optional[float] = None,
) -> Dict[str, Any]:
    """`config.CARRY_*` eşiklerini ve saha geometrisini tek sözlükte toplar."""
    g = _geometry_bounds(pitch_length=pitch_length, pitch_width=pitch_width)
    prog_default = float(getattr(config, "PROGRESSIVE_PASS_GOAL_DIST_REDUCTION_RATIO", 0.25))
    return {
        "min_distance_m": float(getattr(config, "CARRY_MIN_DISTANCE_M", 3.0)),
        "min_duration_sec": float(getattr(config, "CARRY_MIN_DURATION_SEC", 0.5)),
        "max_speed_mps": float(getattr(config, "CARRY_MAX_SPEED_MPS", 10.0)),
        "max_control_gap_sec": float(getattr(config, "CARRY_MAX_CONTROL_GAP_SEC", 0.5)),
        "jump_min_step_m": float(getattr(config, "CARRY_JUMP_MIN_STEP_M", 5.0)),
        "min_player_displacement_m": float(getattr(config, "CARRY_MIN_PLAYER_DISPLACEMENT_M", 5.0)),
        "ball_near_dist_m": float(getattr(config, "CARRY_BALL_NEAR_DIST_M", 2.0)),
        "min_ball_near_fraction": float(getattr(config, "CARRY_MIN_BALL_NEAR_FRACTION", 0.7)),
        "comove_min_duration_sec": float(getattr(config, "CARRY_COMOVE_MIN_DURATION_SEC", 1.2)),
        "progressive_goal_dist_reduction_ratio": float(
            getattr(config, "CARRY_PROGRESSIVE_GOAL_DIST_REDUCTION_RATIO", prog_default)
        ),
        "pitch_length_m": round(g["pitch_length_m"], 2),
        "pitch_width_m": round(g["pitch_width_m"], 2),
        "final_third_start_x_m": round(g["final_third_start_x_m"], 2),
        "penalty_box_x_min_m": round(g["penalty_box_x_min_m"], 2),
        "penalty_box_y_min_m": round(g["penalty_box_y_min_m"], 2),
        "penalty_box_y_max_m": round(g["penalty_box_y_max_m"], 2),
    }


def _empty_rejected() -> Dict[str, int]:
    return {
        "jump_speed": 0,
        "jump_step": 0,
        "ball_discontinuity": 0,
        "short_distance": 0,
        "short_duration": 0,
        "goalkeeper": 0,
        "comove_no_data": 0,
        "player_short_displacement": 0,
        "ball_not_near": 0,
        "comove_short_duration": 0,
    }


def _build_comove_index(tracking_df: Optional[pd.DataFrame]) -> Optional[Dict[str, Any]]:
    """Ham izleme verisinden (gerçek top tespitleri + oyuncu ayak noktaları) co-move indeksi kurar."""
    need = {"frame_idx", "track_id", "class_name", "pitch_x", "pitch_y"}
    if tracking_df is None or tracking_df.empty or not need.issubset(tracking_df.columns):
        return None
    d = tracking_df
    ok = d["pitch_x"].notna() & d["pitch_y"].notna()
    if "is_predicted" in d.columns:
        pred = d["is_predicted"].astype(str).str.lower().isin(("true", "1"))
    else:
        pred = pd.Series(False, index=d.index)
    cls = d["class_name"].astype(str)
    ball = d[ok & (cls == "ball") & ~pred]
    people = d[ok & cls.isin(("player", "goalkeeper"))]

    def _arrays(g: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        f = g["frame_idx"].to_numpy(dtype=np.int64)
        order = np.argsort(f, kind="stable")
        f = f[order]
        keep = np.r_[True, np.diff(f) > 0] if len(f) else np.zeros(0, dtype=bool)
        x = g["pitch_x"].to_numpy(dtype=np.float64)[order][keep]
        y = g["pitch_y"].to_numpy(dtype=np.float64)[order][keep]
        return f[keep], x, y

    players: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, bool]] = {}
    pid = people["track_id"].map(_clean_track_id).astype(object)
    for tid, g in people[pid.notna()].groupby(pid[pid.notna()], sort=False, observed=True):
        f, x, y = _arrays(g)
        is_gk = bool((g["class_name"].astype(str) == "goalkeeper").mean() >= 0.5)
        players[str(tid)] = (f, x, y, is_gk)
    return {"ball": _arrays(ball) if len(ball) else None, "players": players}


def _comove_reject_reason(
    idx: Dict[str, Any], tid: str, f0: int, f1: int, dur: float, th: Dict[str, Any]
) -> Optional[str]:
    """Top-oyuncu birlikte ilerleme kuralı; reddedilirse `rejected` anahtarını döndürür."""
    pl = idx["players"].get(tid)
    if pl is None or idx["ball"] is None:
        return "comove_no_data"
    pf, px, py, is_gk = pl
    if is_gk:
        return "goalkeeper"
    lo, hi = np.searchsorted(pf, f0, side="left"), np.searchsorted(pf, f1, side="right")
    if hi - lo < 2:
        return "comove_no_data"
    disp = math.hypot(px[hi - 1] - px[lo], py[hi - 1] - py[lo])
    bf, bx, by = idx["ball"]
    blo, bhi = np.searchsorted(bf, f0, side="left"), np.searchsorted(bf, f1, side="right")
    common, ib, ip = np.intersect1d(bf[blo:bhi], pf[lo:hi], return_indices=True)
    if len(common) < 3:
        return "comove_no_data"
    dist = np.hypot(bx[blo:bhi][ib] - px[lo:hi][ip], by[blo:bhi][ib] - py[lo:hi][ip])
    near = float(np.mean(dist <= th["ball_near_dist_m"]))
    if disp < th["min_player_displacement_m"]:
        return "player_short_displacement"
    if near < th["min_ball_near_fraction"]:
        return "ball_not_near"
    if dur + 1e-6 < th["comove_min_duration_sec"]:
        return "comove_short_duration"
    return None


def _classify_zones(
    sx: float,
    sy: float,
    ex: float,
    ey: float,
    attack_dir: Optional[int],
    th: Dict[str, Any],
) -> Dict[str, Any]:
    """Taşımanın progresif / son 1/3 / ceza sahası niteliklerini hücum yönüne göre belirler."""
    out: Dict[str, Any] = {
        "progressive": None,
        "final_third": None,
        "box": None,
        "goal_distance_reduction_pct": None,
    }
    if attack_dir is None:
        return out
    L = th["pitch_length_m"]
    W = th["pitch_width_m"]
    nsx, nsy = normalize_to_attack_right(sx, sy, attack_dir, pitch_length=L, pitch_width=W)
    nex, ney = normalize_to_attack_right(ex, ey, attack_dir, pitch_length=L, pitch_width=W)
    if nsx is None or nsy is None or nex is None or ney is None:
        return out

    goal_y = W / 2.0
    d_start = math.hypot(L - nsx, goal_y - nsy)
    d_end = math.hypot(L - nex, goal_y - ney)
    if d_start > _EPS:
        ratio = (d_start - d_end) / d_start
        out["goal_distance_reduction_pct"] = round(ratio * 100.0, 2)
        out["progressive"] = bool(ratio >= th["progressive_goal_dist_reduction_ratio"] - _EPS)
    else:
        out["progressive"] = False

    ft_x = th["final_third_start_x_m"]
    out["final_third"] = bool(nsx < ft_x - _EPS and nex >= ft_x - _EPS)
    out["box"] = bool(
        (not is_in_penalty_box(nsx, nsy, pitch_length=L, pitch_width=W))
        and is_in_penalty_box(nex, ney, pitch_length=L, pitch_width=W)
    )
    return out


def _count_or_none(value: int, carries: int, direction_evaluable: int) -> Optional[int]:
    """Yönlü sayaç: taşıma var ama hiçbirinin yönü bilinmiyorsa `None` ("veri yok")."""
    if carries > 0 and direction_evaluable == 0:
        return None
    return int(value)


def _new_bucket() -> Dict[str, Any]:
    return {
        "carries": 0,
        "distance": 0.0,
        "direction_evaluable": 0,
        "progressive": 0,
        "final_third": 0,
        "box": 0,
    }


def _bucket_to_stats(b: Dict[str, Any]) -> Dict[str, Any]:
    n = b["carries"]
    de = b["direction_evaluable"]
    return {
        "carries": int(n),
        "total_distance_m": round(b["distance"], 2),
        "avg_distance_m": round(b["distance"] / n, 2) if n > 0 else None,
        "progressive_carries": _count_or_none(b["progressive"], n, de),
        "final_third_carries": _count_or_none(b["final_third"], n, de),
        "box_carries": _count_or_none(b["box"], n, de),
        "direction_evaluable_carries": int(de),
    }


def _link_end_actions(
    pass_events: Optional[List[Dict[str, Any]]],
) -> Dict[Tuple[str, int], str]:
    """(from_track_id, pas başlangıç karesi) -> `completed_pass` / `turnover` sözlüğü."""
    out: Dict[Tuple[str, int], str] = {}
    for ev in pass_events or []:
        if not isinstance(ev, dict):
            continue
        tid = _clean_track_id(ev.get("from_track_id"))
        sf = ev.get("start_frame")
        et = ev.get("event_type")
        if tid is None or sf is None or et not in ("completed_pass", "turnover"):
            continue
        try:
            out[(tid, int(sf))] = et
        except (TypeError, ValueError):
            continue
    return out


def compute_ball_carries(
    timeline_df: Optional[pd.DataFrame],
    spells: Optional[List[Dict[str, Any]]],
    fps: float,
    is_calibrated: bool = True,
    attack_dir_fn: Optional[Callable[[str, int], Optional[int]]] = None,
    pass_events: Optional[List[Dict[str, Any]]] = None,
    discontinuity_starts: Optional[np.ndarray] = None,
    discontinuity_ends: Optional[np.ndarray] = None,
    pitch_length: Optional[float] = None,
    pitch_width: Optional[float] = None,
    tracking_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """
    Sahiplik periyotlarından takım ve `track_id` bazlı top taşıma istatistiklerini hesaplar.

    Parametreler:
      - `timeline_df`: `MatchAnalyzer.compute_possession()` zaman çizelgesi
        (`frame_idx`, `ball_x`, `ball_y`, `smoothed_track_id`)
      - `spells`: `MatchAnalyzer._extract_spells(timeline_df)` sahiplik periyotları
      - `attack_dir_fn(team, frame_idx)`: hücum yönü (+1/-1) veya bilinmiyorsa `None`
      - `pass_events`: isteğe bağlı; taşımanın bir pasla mı top kaybıyla mı bittiğini işaretler
      - `discontinuity_starts/ends`: top süreksizliği kare aralıkları (`MatchAnalyzer` çekirdeği)
      - `tracking_df`: ham izleme verisi (pitch_x/pitch_y, class_name, is_predicted); verilirse
        top-oyuncu birlikte ilerleme (co-move) kuralı uygulanır, verilmezse uygulanmaz
    """
    th = load_carry_thresholds(pitch_length=pitch_length, pitch_width=pitch_width)
    base: Dict[str, Any] = {
        "approximate": True,
        "player_id_note": PLAYER_ID_NOTE_TR,
    }
    if not is_calibrated:
        return {
            **base,
            "status": "not_calibrated",
            "note": NOT_CALIBRATED_NOTE_TR,
        }

    fps_val = float(fps) if fps and fps > 0 else 25.0
    methodology = METHODOLOGY_NOTE_TR.format(
        min_dist=th["min_distance_m"],
        min_dur=th["min_duration_sec"],
        max_speed=th["max_speed_mps"],
        prog_pct=th["progressive_goal_dist_reduction_ratio"] * 100.0,
    )

    rejected = _empty_rejected()
    candidates_total = 0
    control_gap_splits = 0
    excluded_unknown_team = 0
    events: List[Dict[str, Any]] = []
    comove_idx = _build_comove_index(tracking_df) if tracking_df is not None else None
    comove_on = tracking_df is not None

    usable = (
        timeline_df is not None
        and not timeline_df.empty
        and spells
        and {"frame_idx", "ball_x", "ball_y", "smoothed_track_id"}.issubset(timeline_df.columns)
    )
    if usable:
        tid_codes, tid_list = _encode_clean_strings(timeline_df["smoothed_track_id"])
        c_fids_all = timeline_df["frame_idx"].to_numpy(dtype=np.int64)
        c_bx_all = timeline_df["ball_x"].to_numpy(dtype=np.float64)
        c_by_all = timeline_df["ball_y"].to_numpy(dtype=np.float64)
        ctrl = (tid_codes >= 0) & np.isfinite(c_bx_all) & np.isfinite(c_by_all)
        c_fids = c_fids_all[ctrl]
        c_codes = tid_codes[ctrl]
        c_bx = c_bx_all[ctrl]
        c_by = c_by_all[ctrl]
        code_of = {t: i for i, t in enumerate(tid_list)}
        end_actions = _link_end_actions(pass_events)
        max_gap_frames = max(1, int(round(th["max_control_gap_sec"] * fps_val)))
        disc_s = discontinuity_starts if discontinuity_starts is not None else np.empty(0, dtype=np.int64)
        disc_e = discontinuity_ends if discontinuity_ends is not None else np.empty(0, dtype=np.int64)

        for sp in spells:
            team = sp.get("team")
            tid = _clean_track_id(sp.get("track_id"))
            code = code_of.get(tid) if tid is not None else None
            if code is None:
                continue
            lo = int(np.searchsorted(c_fids, int(sp["start_frame"]), side="left"))
            hi = int(np.searchsorted(c_fids, int(sp["end_frame"]), side="right"))
            idx = lo + np.flatnonzero(c_codes[lo:hi] == code)
            if len(idx) == 0:
                continue

            cut = np.flatnonzero(np.diff(c_fids[idx]) > max_gap_frames) + 1
            control_gap_splits += len(cut)
            seg_starts = np.r_[0, cut]
            seg_ends = np.r_[cut, len(idx)]

            for a, b in zip(seg_starts, seg_ends):
                seg = idx[int(a):int(b)]
                if len(seg) < 2:
                    continue
                if team not in _TEAMS:
                    excluded_unknown_team += 1
                    continue
                candidates_total += 1

                f0 = int(c_fids[seg[0]])
                f1 = int(c_fids[seg[-1]])
                sx, sy = float(c_bx[seg[0]]), float(c_by[seg[0]])
                ex, ey = float(c_bx[seg[-1]]), float(c_by[seg[-1]])
                dist = math.hypot(ex - sx, ey - sy)
                dur = (f1 - f0) / fps_val

                # Sıçrama kontrolleri (sayılırsa "elenen sıçrama" olarak raporlanır)
                steps = np.hypot(np.diff(c_bx[seg]), np.diff(c_by[seg]))
                dts = np.diff(c_fids[seg]) / fps_val
                step_jump = bool(np.any(
                    (steps >= th["jump_min_step_m"]) & (steps / dts > th["max_speed_mps"])
                ))
                if step_jump:
                    rejected["jump_step"] += 1
                    continue
                if has_discontinuity_between(f0, f1, disc_s, disc_e):
                    rejected["ball_discontinuity"] += 1
                    continue
                if dist >= th["min_distance_m"] and dur > _EPS and dist / dur > th["max_speed_mps"]:
                    rejected["jump_speed"] += 1
                    continue
                if dist < th["min_distance_m"]:
                    rejected["short_distance"] += 1
                    continue
                if dur + 1e-6 < th["min_duration_sec"]:
                    rejected["short_duration"] += 1
                    continue

                if comove_on:
                    why = (
                        _comove_reject_reason(comove_idx, tid, f0, f1, dur, th)
                        if comove_idx is not None
                        else "comove_no_data"
                    )
                    if why is not None:
                        rejected[why] += 1
                        continue

                adir = None
                if attack_dir_fn is not None:
                    adir = parse_attack_dir(attack_dir_fn(team, f0))
                zones = _classify_zones(sx, sy, ex, ey, adir, th)
                end_action = (
                    end_actions.get((tid, f1), "other")
                    if f1 == int(sp["end_frame"])
                    else "other"
                )
                events.append({
                    "team": team,
                    "track_id": tid,
                    "start_frame": f0,
                    "end_frame": f1,
                    "start_time_sec": round(f0 / fps_val, 3),
                    "end_time_sec": round(f1 / fps_val, 3),
                    "duration_sec": round(dur, 2),
                    "distance_m": round(dist, 2),
                    "speed_mps": round(dist / dur, 2),
                    "start_x": round(sx, 2),
                    "start_y": round(sy, 2),
                    "end_x": round(ex, 2),
                    "end_y": round(ey, 2),
                    "attack_dir": adir,
                    "is_progressive": zones["progressive"],
                    "is_final_third_carry": zones["final_third"],
                    "is_box_carry": zones["box"],
                    "goal_distance_reduction_pct": zones["goal_distance_reduction_pct"],
                    "end_action": end_action,
                })

    team_buckets: Dict[str, Dict[str, Any]] = {t: _new_bucket() for t in _TEAMS}
    player_buckets: Dict[Tuple[str, str], Dict[str, Any]] = defaultdict(_new_bucket)
    for ev in events:
        for bucket in (team_buckets[ev["team"]], player_buckets[(ev["track_id"], ev["team"])]):
            bucket["carries"] += 1
            bucket["distance"] += ev["distance_m"]
            if ev["is_progressive"] is not None:
                bucket["direction_evaluable"] += 1
                bucket["progressive"] += int(ev["is_progressive"])
                bucket["final_third"] += int(bool(ev["is_final_third_carry"]))
                bucket["box"] += int(bool(ev["is_box_carry"]))

    team_stats = {t: _bucket_to_stats(team_buckets[t]) for t in _TEAMS}
    player_stats: List[Dict[str, Any]] = []
    for (tid, tm), b in player_buckets.items():
        player_stats.append({"track_id": tid, "team": tm, **_bucket_to_stats(b)})
    player_stats.sort(
        key=lambda r: (r["carries"], r["total_distance_m"], r["team"], r["track_id"]),
        reverse=True,
    )

    total_dir = sum(b["direction_evaluable"] for b in team_buckets.values())
    jumps = rejected["jump_speed"] + rejected["jump_step"] + rejected["ball_discontinuity"]
    n_events = len(events)
    comove_rej = sum(
        rejected[k] for k in (
            "goalkeeper", "comove_no_data", "player_short_displacement",
            "ball_not_near", "comove_short_duration",
        )
    )
    if candidates_total == 0:
        cov_note = "Değerlendirilecek top kontrol aralığı yok."
    else:
        cov_note = (
            f"{candidates_total} kontrol aralığından {n_events} taşıma sayıldı; "
            f"{jumps} top sıçraması, {rejected['short_distance']} kısa mesafe "
            f"(<{th['min_distance_m']:g} m), {rejected['short_duration']} kısa süre "
            f"(<{th['min_duration_sec']:g} sn) nedeniyle elendi; "
            f"{comove_rej} aralık top-oyuncu birlikte ilerleme kuralına takıldı. "
            f"{total_dir}/{n_events} taşımada hücum yönü biliniyor (progresif ve bölge sayıları bunlarla sınırlı)."
        )

    return {
        **base,
        "status": "ok",
        "note": methodology,
        "thresholds": th,
        "coverage": {
            "candidate_segments": int(candidates_total),
            "carries": int(n_events),
            "rejected_jumps": int(jumps),
            "rejected": rejected,
            "control_gap_splits": int(control_gap_splits),
            "excluded_unknown_team": int(excluded_unknown_team),
            "direction_evaluable_carries": int(total_dir),
            "note": cov_note,
        },
        "team_stats": team_stats,
        "player_stats": player_stats,
        "events": events,
    }
