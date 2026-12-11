"""
duel_stats.py
-------------
Takip verisinden "yerden ikili mücadele (ground duel) — yaklaşık" metriğini üretir.

2D saha (metre) koordinatları ve topa sahip olma zaman çizelgesi üzerinden, top bir
oyuncunun kontrolündeyken rakip bir oyuncunun top sahibine/topa temas mesafesine
girmesi, yeterli süre yakınlık bölgesinde kalması, top sahibine doğru kapanması ve
yanından teğet geçmemesi koşullarını birlikte denetleyerek yerden ikili mücadele
yaklaşığını tespit eder.
"""

import math
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import config
from modules.analytics_common import (
    _bool_mask,
    _clean_str,
    _encode_clean_strings,
    _get_human_class_names,
)
from modules.pitch_orientation import (
    resolve_goalkeeper_teams,
    sandwich_spell_keep_indices,
)

_GROUND_DUEL_NOTE_TR = (
    "Yerden ikili mücadele metriği, 2D saha konumları, hız vektörleri ve (varsa) piksel "
    "kutusu örtüşmesinden türetilen yaklaşık bir ölçüdür; kayarak müdahale (tackle), "
    "fiziksel temas şiddeti veya faul ayrımı yapmaz. "
    "Pres (compute_pressing) top sahibine uygulanan genel baskıyı (~3,0 m) ölçerken, "
    "yerden ikili mücadele rakibin top sahibine temas mesafesine (~1,4 m) girmesini, "
    "yakınlık bölgesinde (~2,5 m) yeterli süre (~0,5 sn) kalmasını ve top sahibine doğru "
    "kapanmasını (yanından teğet geçişlerin elenmesi) birlikte arar. "
    "Oyuncu kırılımı takip kimliği (track_id) bazlıdır; oyuncu kadrajdan çıkıp döndüğünde "
    "kimlik değişebileceğinden kalıcı oyuncu kimliği değildir."
)

_TRACK_ID_NOTE_TR = (
    "Oyuncu bazlı mücadele kırılımı geçici takip kimliği (track_id) üzerinden hesaplanır; "
    "kalıcı oyuncu kimliği değildir."
)

_NOT_CALIBRATED_NOTE_TR = (
    "Saha kalibrasyonu olmadığı için yerden ikili mücadele metrikleri üretilmedi."
)


def _pct_or_none(won: int, resolved: int) -> Optional[float]:
    """Payda 0 ise None, aksi halde yüzde (0..100, 2 ondalık) döndürür."""
    if resolved <= 0:
        return None
    return round((won / resolved) * 100.0, 2)


def _clamp01(val: float) -> float:
    return max(0.0, min(1.0, float(val)))


def _load_duel_thresholds() -> Dict[str, float]:
    """Config sabitlerinden tüm yerden ikili mücadele eşiklerini okur."""
    return {
        "duel_radius_m": float(getattr(config, "GROUND_DUEL_RADIUS_M", 1.4)),
        "duel_proximity_radius_m": float(getattr(config, "GROUND_DUEL_PROXIMITY_RADIUS_M", 2.5)),
        "duel_min_duration_sec": float(getattr(config, "GROUND_DUEL_MIN_DURATION_SEC", 0.50)),
        "duel_merge_gap_sec": float(getattr(config, "GROUND_DUEL_MERGE_GAP_SEC", 0.50)),
        "duel_outcome_window_sec": float(getattr(config, "GROUND_DUEL_OUTCOME_WINDOW_SEC", 2.5)),
        "duel_spell_max_gap_sec": float(getattr(config, "GROUND_DUEL_SPELL_MAX_GAP_SEC", 0.50)),
        "duel_min_retain_sec": float(getattr(config, "GROUND_DUEL_MIN_RETAIN_SEC", 0.16)),
        "duel_smooth_window_sec": float(getattr(config, "GROUND_DUEL_SMOOTH_WINDOW_SEC", 0.16)),
        "duel_vel_diff_half_sec": float(getattr(config, "GROUND_DUEL_VEL_DIFF_HALF_SEC", 0.08)),
        "duel_vel_max_gap_sec": float(getattr(config, "GROUND_DUEL_VEL_MAX_GAP_SEC", 0.25)),
        "duel_approach_window_sec": float(getattr(config, "GROUND_DUEL_APPROACH_WINDOW_SEC", 0.60)),
        "duel_min_closing_speed_mps": float(getattr(config, "GROUND_DUEL_MIN_CLOSING_SPEED_MPS", 1.0)),
        "duel_max_tangential_speed_mps": float(getattr(config, "GROUND_DUEL_MAX_TANGENTIAL_SPEED_MPS", 1.4)),
    }


def _extract_spells_from_timeline(timeline_df: pd.DataFrame, fps: float) -> List[Dict[str, Any]]:
    """Dışarıdan spell listesi verilmezse zaman çizelgesinden sahiplik periyotlarını çıkarır."""
    if timeline_df is None or timeline_df.empty or "smoothed_track_id" not in timeline_df.columns:
        return []

    tid_codes, tid_list = _encode_clean_strings(timeline_df["smoothed_track_id"])
    valid = tid_codes >= 0
    if not valid.any():
        return []

    c_tids = tid_codes[valid]
    team_codes, team_list = (
        _encode_clean_strings(timeline_df["smoothed_team"])
        if "smoothed_team" in timeline_df.columns
        else (np.full(len(timeline_df), -1, dtype=np.int32), [])
    )
    c_teams = team_codes[valid]
    c_fids = timeline_df["frame_idx"].to_numpy(dtype=np.int64)[valid]

    change_idx = np.flatnonzero(c_tids[1:] != c_tids[:-1]) + 1
    spell_starts = np.r_[0, change_idx]
    spell_ends = np.r_[change_idx - 1, len(c_tids) - 1]

    min_control_frames = max(
        int(getattr(config, "POSSESSION_MIN_CONTROL_FRAMES", 2)),
        int(round(float(getattr(config, "POSSESSION_MIN_CONTROL_SEC", 0.08)) * fps)),
    )

    spells: List[Dict[str, Any]] = []
    for st, en in zip(spell_starts, spell_ends):
        st_i = int(st)
        en_i = int(en)
        if (en_i - st_i + 1) < min_control_frames:
            continue
        tmc = int(c_teams[st_i])
        if tmc < 0 and en_i > st_i:
            sub_t = c_teams[st_i + 1:en_i + 1]
            pos = np.flatnonzero(sub_t >= 0)
            if len(pos) > 0:
                tmc = int(sub_t[pos[0]])
        spells.append({
            "track_id": tid_list[int(c_tids[st_i])],
            "team": team_list[tmc] if tmc >= 0 else None,
            "start_frame": int(c_fids[st_i]),
            "end_frame": int(c_fids[en_i]),
        })

    keep_idx = sandwich_spell_keep_indices(
        [sp["start_frame"] for sp in spells],
        [sp["end_frame"] for sp in spells],
        [sp["team"] for sp in spells],
        [sp["team"] for sp in spells],
        fps,
    )
    return [spells[k] for k in keep_idx]


def _empty_team_duel_stats() -> Dict[str, Any]:
    return {
        "duels": 0,
        "duels_won": 0,
        "duels_lost": 0,
        "duels_uncertain": 0,
        "resolved_duels": 0,
        "win_pct": None,
    }


def _build_track_kinematics(
    p_fids: np.ndarray,
    p_xs: np.ndarray,
    p_ys: np.ndarray,
    p_tid_codes: np.ndarray,
    tid_list: List[str],
    target_codes: Set[int],
    fps: float,
    thresholds: Dict[str, float],
    reset_frames: np.ndarray,
) -> Dict[str, Dict[int, Tuple[float, float, float, float, float]]]:
    """
    Yalnızca mücadele adaylarında yer alan track_id'ler için yumuşatılmış
    (sx, sy, vx, vy, speed) kinematik haritası üretir.

    data_exporter._summarize_track_rows ile tutarlı biçimde:
    - Kare boşluğu (> duel_vel_max_gap_sec) ve calib_reset sınırlarında segment böler,
    - Merkezli hareketli ortalama ile 2D homografi gürültüsünü bastırır,
    - Fiziksel üst hız sınırını (MAX_REALISTIC_PLAYER_SPEED_KMH) aşan sıçramaları kırpar.
    """
    if not target_codes:
        return {}

    min_smooth_frames = max(1, int(getattr(config, "SPEED_SMOOTHING_WINDOW_FRAMES", 5)))
    win_frames = max(min_smooth_frames, int(round(thresholds["duel_smooth_window_sec"] * fps)))
    if win_frames % 2 == 0:
        win_frames += 1

    diff_half = max(1, int(round(thresholds["duel_vel_diff_half_sec"] * fps)))
    max_gap_frames = max(2, int(round(thresholds["duel_vel_max_gap_sec"] * fps)))
    max_spd_mps = float(getattr(config, "MAX_REALISTIC_PLAYER_SPEED_KMH", 38.0)) / 3.6

    target_arr = np.fromiter(target_codes, dtype=np.int32)
    mask = np.isin(p_tid_codes, target_arr)
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return {}

    sub_tc = p_tid_codes[idx]
    sub_f = p_fids[idx]
    sub_x = p_xs[idx]
    sub_y = p_ys[idx]

    # (track_code, frame_idx) sırasına getirerek tek geçişte grupla
    ord_i = np.lexsort((sub_f, sub_tc))
    sub_tc = sub_tc[ord_i]
    sub_f = sub_f[ord_i]
    sub_x = sub_x[ord_i]
    sub_y = sub_y[ord_i]

    breaks = np.flatnonzero(sub_tc[1:] != sub_tc[:-1]) + 1
    g_starts = np.r_[0, breaks]
    g_ends = np.r_[breaks, len(sub_tc)]

    kin: Dict[str, Dict[int, Tuple[float, float, float, float, float]]] = {}
    for gs, ge in zip(g_starts.tolist(), g_ends.tolist()):
        tcode = int(sub_tc[gs])
        tid_str = tid_list[tcode]
        f = sub_f[gs:ge]
        x = sub_x[gs:ge]
        y = sub_y[gs:ge]

        # Aynı karedeki yinelenen kayıtları tekilleştir
        if len(f) > 1:
            keep = np.ones(len(f), dtype=bool)
            keep[1:] = f[1:] != f[:-1]
            if not np.all(keep):
                f = f[keep]
                x = x[keep]
                y = y[keep]

        n = len(f)
        out: Dict[int, Tuple[float, float, float, float, float]] = {}
        if n == 1:
            out[int(f[0])] = (float(x[0]), float(y[0]), 0.0, 0.0, 0.0)
            kin[tid_str] = out
            continue

        fdiff = np.diff(f)
        split = fdiff > max_gap_frames
        if len(reset_frames) > 0:
            split |= np.isin(f[1:], reset_frames)
        s_idx = np.flatnonzero(split) + 1
        s_starts = np.r_[0, s_idx]
        s_ends = np.r_[s_idx, n]

        for sa, sb in zip(s_starts.tolist(), s_ends.tolist()):
            sf = f[sa:sb]
            sx_raw = x[sa:sb]
            sy_raw = y[sa:sb]
            m = sb - sa
            if m == 1:
                out[int(sf[0])] = (float(sx_raw[0]), float(sy_raw[0]), 0.0, 0.0, 0.0)
                continue

            if m >= 3 and win_frames > 1:
                w = min(win_frames, m if (m % 2 == 1) else max(1, m - 1))
                sx = (
                    pd.Series(sx_raw, dtype=np.float64)
                    .rolling(window=w, center=True, min_periods=1)
                    .mean()
                    .to_numpy(dtype=np.float64)
                )
                sy = (
                    pd.Series(sy_raw, dtype=np.float64)
                    .rolling(window=w, center=True, min_periods=1)
                    .mean()
                    .to_numpy(dtype=np.float64)
                )
            else:
                sx = sx_raw
                sy = sy_raw

            i_idx = np.arange(m, dtype=np.int64)
            i0 = np.maximum(0, i_idx - diff_half)
            i1 = np.minimum(m - 1, i_idx + diff_half)
            dt = (sf[i1] - sf[i0]).astype(np.float64) / fps
            vx = np.zeros(m, dtype=np.float64)
            vy = np.zeros(m, dtype=np.float64)
            pos_dt = dt > 0.0
            vx[pos_dt] = (sx[i1[pos_dt]] - sx[i0[pos_dt]]) / dt[pos_dt]
            vy[pos_dt] = (sy[i1[pos_dt]] - sy[i0[pos_dt]]) / dt[pos_dt]

            spd = np.hypot(vx, vy)
            too_fast = spd > max_spd_mps
            if np.any(too_fast):
                scale = max_spd_mps / np.maximum(spd, 1e-9)
                vx = np.where(too_fast, vx * scale, vx)
                vy = np.where(too_fast, vy * scale, vy)
                spd = np.where(too_fast, max_spd_mps, spd)

            for k in range(m):
                out[int(sf[k])] = (
                    float(sx[k]),
                    float(sy[k]),
                    float(vx[k]),
                    float(vy[k]),
                    float(spd[k]),
                )

        kin[tid_str] = out

    return kin


def _resolve_candidate_outcome(
    s0: int,
    s1: int,
    poss_team: str,
    opp_team: str,
    carrier_tid: str,
    challenger_tid: str,
    tl_fids: np.ndarray,
    tl_clean_teams: np.ndarray,
    completed_passes_by_team: Dict[str, List[int]],
    reset_frames: np.ndarray,
    outcome_frames: int,
    min_retain_frames: int,
    next_same_team_start: Optional[int] = None,
) -> Tuple[str, Optional[str], Optional[str]]:
    """Yakınlık bitiminden sonraki sonuç penceresinde mücadelenin kazananını belirler."""
    if (s1 - s0) >= outcome_frames:
        return "carrier_won", poss_team, carrier_tid

    eval_end = s1 + outcome_frames
    if next_same_team_start is not None and next_same_team_start > s1 and next_same_team_start < eval_end:
        eval_end = int(next_same_team_start)

    if len(reset_frames) > 0:
        r_pos = int(np.searchsorted(reset_frames, s1, side="right"))
        if r_pos < len(reset_frames) and int(reset_frames[r_pos]) < eval_end:
            eval_end = int(reset_frames[r_pos]) - 1

    lo = int(np.searchsorted(tl_fids, s1, side="right"))
    hi = int(np.searchsorted(tl_fids, eval_end, side="right"))
    win_teams = tl_clean_teams[lo:hi]
    win_fids = tl_fids[lo:hi]

    opp_idx = np.flatnonzero(win_teams == opp_team)
    first_opp = int(win_fids[opp_idx[0]]) if len(opp_idx) > 0 else None

    pass_list = completed_passes_by_team[poss_team]
    p_lo = int(np.searchsorted(pass_list, s0, side="left"))
    first_pass = (
        int(pass_list[p_lo])
        if p_lo < len(pass_list) and int(pass_list[p_lo]) <= eval_end
        else None
    )

    poss_idx = np.flatnonzero(win_teams == poss_team)
    retained_span_frames = (
        int(win_fids[poss_idx[-1]]) - s1
        if len(poss_idx) > 0
        else 0
    )

    if first_opp is not None and (first_pass is None or first_opp <= first_pass):
        return "challenger_won", opp_team, challenger_tid
    if first_pass is not None:
        return "carrier_won", poss_team, carrier_tid
    if len(poss_idx) > 0 and retained_span_frames >= min_retain_frames:
        return "carrier_won", poss_team, carrier_tid
    return "uncertain", None, None


def _evaluate_candidate_signals(
    cand: Dict[str, Any],
    kin: Dict[str, Dict[int, Tuple[float, float, float, float, float]]],
    tl_fids: np.ndarray,
    tl_bx: np.ndarray,
    tl_by: np.ndarray,
    fps: float,
    thresholds: Dict[str, float],
) -> Dict[str, Any]:
    """
    Bir yakınlık adayı için niyet özelliklerini (top sahibine kapanma hızı ve teğet hız)
    hesaplayıp mesafe, süre, kapanma ve teğet hız eşiklerine göre karar (is_duel) üretir.
    """
    s0 = int(cand["start_frame"])
    s1 = int(cand["end_frame"])
    ct = cand["carrier_track_id"]
    ot = cand["challenger_track_id"]
    active_close_sec = float(cand["active_zone_frames"]) / fps
    min_dist_m = float(cand["min_distance_m"])

    ck = kin.get(ct, {})
    ok = kin.get(ot, {})

    approach_frames = max(1, int(round(thresholds["duel_approach_window_sec"] * fps)))

    # Kapanma hızı (closing speed) ve teğet hız (tangential speed)
    closing_samples: List[float] = []
    tangential_samples: List[float] = []

    for f in range(s0 - approach_frames, s1 + 1):
        if f not in ok:
            continue
        ox, oy, ovx, ovy, _ = ok[f]
        ref_x = ref_y = None
        ref_vx = ref_vy = 0.0
        if f in ck:
            ref_x, ref_y, ref_vx, ref_vy, _ = ck[f]
        else:
            ti = int(np.searchsorted(tl_fids, f, side="left"))
            if ti < len(tl_fids) and int(tl_fids[ti]) == f:
                bx_v = float(tl_bx[ti])
                by_v = float(tl_by[ti])
                if math.isfinite(bx_v) and math.isfinite(by_v):
                    ref_x, ref_y = bx_v, by_v

        if ref_x is None or ref_y is None:
            continue
        rx = ref_x - ox
        ry = ref_y - oy
        dist = math.hypot(rx, ry)
        if dist > 1e-4:
            ux = rx / dist
            uy = ry / dist
            rvx = ovx - ref_vx
            rvy = ovy - ref_vy
            closing_samples.append(rvx * ux + rvy * uy)
            if f >= s0:
                tangential_samples.append(abs(rvx * (-uy) + rvy * ux))

    closing_speed_mps = float(np.percentile(closing_samples, 80)) if closing_samples else 0.0
    tangential_speed_mps = float(np.median(tangential_samples)) if tangential_samples else 0.0

    # Birleşik kurallı karar (tüm kapılar birlikte sağlanmalı)
    passes_distance = min_dist_m <= thresholds["duel_radius_m"]
    passes_duration = active_close_sec >= thresholds["duel_min_duration_sec"]
    passes_closing = closing_speed_mps >= thresholds["duel_min_closing_speed_mps"]
    passes_tangential = tangential_speed_mps <= thresholds["duel_max_tangential_speed_mps"]

    reject_reasons: List[str] = []
    if not passes_distance:
        reject_reasons.append("distance")
    if not passes_duration:
        reject_reasons.append("duration")
    if not passes_closing:
        reject_reasons.append("closing_speed")
    if not passes_tangential:
        reject_reasons.append("tangential")

    is_duel = not reject_reasons

    # Sınırda kalma skoru (0..1; 1'e yakın = eşiklerin hemen altında, etiketleme önceliği yüksek)
    s_dist = _clamp01(1.0 - max(0.0, min_dist_m - thresholds["duel_radius_m"]) / 1.0)
    s_dur = _clamp01(active_close_sec / max(thresholds["duel_min_duration_sec"], 1e-6))
    s_close = _clamp01(
        closing_speed_mps / max(thresholds["duel_min_closing_speed_mps"], 1e-6)
    )
    s_tang = _clamp01(
        1.0 - max(0.0, tangential_speed_mps - thresholds["duel_max_tangential_speed_mps"]) / 2.0
    )
    borderline_score = round((s_dist + s_dur + s_close + s_tang) / 4.0, 4)

    return {
        "closing_speed_mps": round(closing_speed_mps, 3),
        "tangential_speed_mps": round(tangential_speed_mps, 3),
        "is_duel": is_duel,
        "reject_reasons": reject_reasons,
        "borderline_score": borderline_score,
    }


def _resolve_candidate_conflicts(
    candidates: List[Dict[str, Any]],
    merge_gap_frames: int,
) -> List[Dict[str, Any]]:
    """
    Çift sayımı önler:
    1) Aynı top sahibine aynı anda birden fazla rakip yaklaşırsa en baskın
       (önce is_duel, sonra en uzun aktif süre / en yakın mesafe) rakip seçilir.
    2) Aynı oyuncu çifti ({a, b}) top el değiştirdikten hemen sonra merge_gap içinde
       ters yönde yeniden tetiklenirse tek olay sayılır.
    """
    ordered = sorted(
        candidates,
        key=lambda c: (
            0 if c.get("is_duel") else 1,
            -int(c["active_frames"]),
            float(c["min_distance_m"]),
            int(c["start_frame"]),
        ),
    )
    selected: List[Dict[str, Any]] = []
    for cand in ordered:
        c_s0 = int(cand["start_frame"])
        c_s1 = int(cand["end_frame"])
        c_pair = frozenset((cand["carrier_track_id"], cand["challenger_track_id"]))
        conflict = False
        for kept in selected:
            k_s0 = int(kept["start_frame"])
            k_s1 = int(kept["end_frame"])
            if kept["carrier_track_id"] == cand["carrier_track_id"]:
                if not (c_s1 < k_s0 or c_s0 > k_s1):
                    conflict = True
                    break
            k_pair = frozenset((kept["carrier_track_id"], kept["challenger_track_id"]))
            if k_pair == c_pair:
                if not (c_s1 + merge_gap_frames < k_s0 or c_s0 > k_s1 + merge_gap_frames):
                    conflict = True
                    break
        if not conflict:
            selected.append(cand)

    selected.sort(
        key=lambda c: (int(c["start_frame"]), c["carrier_track_id"], c["challenger_track_id"])
    )
    return selected


def _prepare_and_scan_candidates(
    df: pd.DataFrame,
    timeline_df: pd.DataFrame,
    fps_val: float,
    spells: Optional[List[Dict[str, Any]]],
    pass_stats: Optional[Dict[str, Any]],
    resolved_team_codes: Optional[np.ndarray],
    resolved_team_list: Optional[List[str]],
    thresholds: Dict[str, float],
    scan_radius_m: float,
    scan_min_duration_sec: float,
) -> Optional[Dict[str, Any]]:
    """
    Ortak veri hazırlama, yakınlık segmentleme ve özellik çıkarımı çekirdeği.
    Hem compute_ground_duels hem de collect_ground_duel_candidates tarafından kullanılır.
    """
    if df is None or df.empty or timeline_df is None or timeline_df.empty:
        return None

    required_df_cols = ("frame_idx", "class_name", "pitch_x", "pitch_y")
    if any(col not in df.columns for col in required_df_cols):
        return None

    if resolved_team_codes is None or resolved_team_list is None:
        bounds = (0.0, float(config.PITCH_LENGTH_M), 0.0, float(config.PITCH_WIDTH_M))
        resolved_team_codes, resolved_team_list, _ = resolve_goalkeeper_teams(
            df=df,
            fps=fps_val,
            bounds=bounds,
            is_calibrated=True,
        )

    ta_code = resolved_team_list.index("Team A") if "Team A" in resolved_team_list else -2
    tb_code = resolved_team_list.index("Team B") if "Team B" in resolved_team_list else -2
    if ta_code < 0 or tb_code < 0:
        return None

    cls_s = df["class_name"]
    human_names = _get_human_class_names()
    ab_mask = (resolved_team_codes == ta_code) | (resolved_team_codes == tb_code)
    p_mask = (
        cls_s.isin(human_names).fillna(False).to_numpy(dtype=bool)
        & ~((cls_s == "referee").fillna(False).to_numpy(dtype=bool))
        & ab_mask
        & df["pitch_x"].notna().to_numpy(dtype=bool)
        & df["pitch_y"].notna().to_numpy(dtype=bool)
        & df["frame_idx"].notna().to_numpy(dtype=bool)
    )
    if "is_predicted" in df.columns:
        p_mask &= ~_bool_mask(df["is_predicted"], na_value=False)
    if "on_pitch" in df.columns:
        p_mask &= _bool_mask(df["on_pitch"], na_value=True)

    p_idx = np.flatnonzero(p_mask)
    if len(p_idx) == 0:
        return None

    p_fids = df["frame_idx"].iloc[p_idx].to_numpy(dtype=np.int64)
    p_xs = df["pitch_x"].iloc[p_idx].to_numpy(dtype=np.float64)
    p_ys = df["pitch_y"].iloc[p_idx].to_numpy(dtype=np.float64)
    p_tid_codes, tid_list = (
        _encode_clean_strings(df["track_id"].iloc[p_idx])
        if "track_id" in df.columns
        else (np.full(len(p_idx), -1, dtype=np.int32), [])
    )
    p_team_codes = resolved_team_codes[p_idx]

    if not tid_list:
        return None

    # Kare bazlı takım etiketi titremesini bastırmak için her track_id'ye çoğunluk takımı ata.
    votes_a = np.zeros(len(tid_list), dtype=np.int64)
    votes_b = np.zeros(len(tid_list), dtype=np.int64)
    valid_tid_mask = p_tid_codes >= 0
    if valid_tid_mask.any():
        vt = p_tid_codes[valid_tid_mask]
        vc = p_team_codes[valid_tid_mask]
        np.add.at(votes_a, vt[vc == ta_code], 1)
        np.add.at(votes_b, vt[vc == tb_code], 1)

    maj_team_code = np.full(len(tid_list), -1, dtype=np.int32)
    maj_team_code[votes_a > votes_b] = ta_code
    maj_team_code[votes_b > votes_a] = tb_code

    p_ord: Optional[np.ndarray] = None
    if len(p_fids) > 1 and np.any(p_fids[1:] < p_fids[:-1]):
        p_ord = np.argsort(p_fids, kind="mergesort")
        p_fids = p_fids[p_ord]
        p_xs = p_xs[p_ord]
        p_ys = p_ys[p_ord]
        p_tid_codes = p_tid_codes[p_ord]

    # Sahiplik zaman çizelgesini kare sırasına göre hazırla
    tl_fids = timeline_df["frame_idx"].to_numpy(dtype=np.int64)
    tl_bx = timeline_df["ball_x"].to_numpy(dtype=np.float64)
    tl_by = timeline_df["ball_y"].to_numpy(dtype=np.float64)
    tl_tids_arr = (
        timeline_df["smoothed_track_id"].astype(object).to_numpy()
        if "smoothed_track_id" in timeline_df.columns
        else np.array([None] * len(timeline_df), dtype=object)
    )
    tl_teams_arr = (
        timeline_df["smoothed_team"].astype(object).to_numpy()
        if "smoothed_team" in timeline_df.columns
        else np.array([None] * len(timeline_df), dtype=object)
    )
    if len(tl_fids) > 1 and np.any(tl_fids[1:] < tl_fids[:-1]):
        tl_ord = np.argsort(tl_fids, kind="mergesort")
        tl_fids = tl_fids[tl_ord]
        tl_bx = tl_bx[tl_ord]
        tl_by = tl_by[tl_ord]
        tl_tids_arr = tl_tids_arr[tl_ord]
        tl_teams_arr = tl_teams_arr[tl_ord]

    tl_clean_tids = [_clean_str(v) for v in tl_tids_arr]
    tl_clean_teams = np.array([_clean_str(v) for v in tl_teams_arr], dtype=object)

    reset_frames = np.empty(0, dtype=np.int64)
    if "calib_reset" in df.columns:
        rmask = _bool_mask(df["calib_reset"], na_value=False) & df["frame_idx"].notna().to_numpy(dtype=bool)
        if rmask.any():
            reset_frames = np.unique(df.loc[rmask, "frame_idx"].to_numpy(dtype=np.int64))

    if spells is None:
        spells = _extract_spells_from_timeline(timeline_df, fps_val)
    if not spells:
        return None

    tid_to_code = {t: i for i, t in enumerate(tid_list)}
    spell_max_gap_frames = max(1, int(round(thresholds["duel_spell_max_gap_sec"] * fps_val)))

    controlled_intervals: List[Tuple[int, int, str, str]] = []
    for sp in spells:
        poss_team = _clean_str(sp.get("team"))
        carrier_tid = _clean_str(sp.get("track_id"))
        if poss_team not in ("Team A", "Team B") or carrier_tid is None:
            continue
        c_code = tid_to_code.get(carrier_tid, -1)
        poss_code = ta_code if poss_team == "Team A" else tb_code
        if c_code >= 0 and maj_team_code[c_code] >= 0 and maj_team_code[c_code] != poss_code:
            continue

        sf = int(sp["start_frame"])
        ef = int(sp["end_frame"])
        t0 = int(np.searchsorted(tl_fids, sf, side="left"))
        t1 = int(np.searchsorted(tl_fids, ef, side="right"))
        ctrl_fs = [int(tl_fids[ti]) for ti in range(t0, t1) if tl_clean_tids[ti] == carrier_tid]
        if not ctrl_fs:
            continue

        seg_start = ctrl_fs[0]
        prev_f = ctrl_fs[0]
        for fv in ctrl_fs[1:]:
            if (fv - prev_f) > spell_max_gap_frames:
                controlled_intervals.append((seg_start, prev_f, carrier_tid, poss_team))
                seg_start = fv
            prev_f = fv
        controlled_intervals.append((seg_start, prev_f, carrier_tid, poss_team))

    if not controlled_intervals:
        return None

    pair_samples: Dict[Tuple[str, str, str], List[Tuple[int, float, float, float]]] = defaultdict(list)

    for sf, ef, carrier_tid, poss_team in controlled_intervals:
        opp_code = tb_code if poss_team == "Team A" else ta_code
        carrier_code = tid_to_code.get(carrier_tid, -1)

        p_s = int(np.searchsorted(p_fids, sf, side="left"))
        p_e = int(np.searchsorted(p_fids, ef, side="right"))
        if p_e <= p_s:
            continue

        sub_f = p_fids[p_s:p_e]
        sub_x = p_xs[p_s:p_e]
        sub_y = p_ys[p_s:p_e]
        sub_tc = p_tid_codes[p_s:p_e]

        f_breaks = np.flatnonzero(sub_f[1:] != sub_f[:-1]) + 1
        f_starts = np.r_[0, f_breaks]
        f_ends = np.r_[f_breaks, len(sub_f)]

        for a, b in zip(f_starts, f_ends):
            f_val = int(sub_f[a])

            cx = cy = None
            if carrier_code >= 0:
                car_off = np.flatnonzero(sub_tc[a:b] == carrier_code)
                if len(car_off) > 0:
                    cx = float(sub_x[a + int(car_off[0])])
                    cy = float(sub_y[a + int(car_off[0])])

            bx = by = None
            ti = int(np.searchsorted(tl_fids, f_val, side="left"))
            if ti < len(tl_fids) and int(tl_fids[ti]) == f_val:
                bx_v = float(tl_bx[ti])
                by_v = float(tl_by[ti])
                if math.isfinite(bx_v) and math.isfinite(by_v):
                    bx, by = bx_v, by_v

            if cx is None and bx is None:
                continue

            for r in range(a, b):
                op_c = int(sub_tc[r])
                if op_c < 0 or op_c == carrier_code:
                    continue
                if maj_team_code[op_c] != opp_code:
                    continue

                op_tid = tid_list[op_c]
                if op_tid == carrier_tid:
                    continue

                ox = float(sub_x[r])
                oy = float(sub_y[r])
                d_car = math.hypot(ox - cx, oy - cy) if cx is not None else float("inf")
                d_ball = math.hypot(ox - bx, oy - by) if bx is not None else float("inf")
                dist = min(d_car, d_ball)
                if dist <= scan_radius_m:
                    ref_x = cx if cx is not None else bx
                    ref_y = cy if cy is not None else by
                    mid_x = (ref_x + ox) * 0.5
                    mid_y = (ref_y + oy) * 0.5
                    pair_samples[(carrier_tid, op_tid, poss_team)].append((f_val, dist, mid_x, mid_y))

    if not pair_samples:
        return None

    merge_gap_frames = max(0, int(round(thresholds["duel_merge_gap_sec"] * fps_val)))
    min_scan_frames = max(1, int(round(scan_min_duration_sec * fps_val)))
    zone_radius_m = thresholds["duel_proximity_radius_m"]

    candidates: List[Dict[str, Any]] = []
    for (carrier_tid, op_tid, poss_team), recs in pair_samples.items():
        recs.sort(key=lambda r: (r[0], r[1]))
        dedup_recs: List[Tuple[int, float, float, float]] = []
        for rec in recs:
            if dedup_recs and dedup_recs[-1][0] == rec[0]:
                continue
            dedup_recs.append(rec)

        opp_team = "Team B" if poss_team == "Team A" else "Team A"
        seg_start = dedup_recs[0][0]
        seg_prev = dedup_recs[0][0]
        min_d = dedup_recs[0][1]
        sum_x = dedup_recs[0][2]
        sum_y = dedup_recs[0][3]
        active_cnt = 1
        zone_cnt = 1 if dedup_recs[0][1] <= zone_radius_m else 0

        def _flush_segment(
            s0: int, s1: int, cnt: int, zone_cnt: int, md: float, sx: float, sy: float
        ) -> None:
            if cnt < min_scan_frames:
                return
            candidates.append({
                "start_frame": s0,
                "end_frame": s1,
                "active_frames": cnt,
                "active_zone_frames": zone_cnt,
                "carrier_track_id": carrier_tid,
                "carrier_team": poss_team,
                "challenger_track_id": op_tid,
                "challenger_team": opp_team,
                "min_distance_m": round(md, 2),
                "x": round(sx / cnt, 2),
                "y": round(sy / cnt, 2),
            })

        for f_val, dist, mx, my in dedup_recs[1:]:
            if (f_val - seg_prev) <= merge_gap_frames:
                seg_prev = f_val
                if dist < min_d:
                    min_d = dist
                sum_x += mx
                sum_y += my
                active_cnt += 1
                if dist <= zone_radius_m:
                    zone_cnt += 1
            else:
                _flush_segment(seg_start, seg_prev, active_cnt, zone_cnt, min_d, sum_x, sum_y)
                seg_start = f_val
                seg_prev = f_val
                min_d = dist
                sum_x = mx
                sum_y = my
                active_cnt = 1
                zone_cnt = 1 if dist <= zone_radius_m else 0
        _flush_segment(seg_start, seg_prev, active_cnt, zone_cnt, min_d, sum_x, sum_y)

    if not candidates:
        return None

    # Yalnızca adaylarda yer alan oyuncular için yumuşatılmış kinematik haritasını çıkar
    target_codes: Set[int] = set()
    for c in candidates:
        cc = tid_to_code.get(c["carrier_track_id"], -1)
        oc = tid_to_code.get(c["challenger_track_id"], -1)
        if cc >= 0:
            target_codes.add(cc)
        if oc >= 0:
            target_codes.add(oc)

    kin = _build_track_kinematics(
        p_fids=p_fids,
        p_xs=p_xs,
        p_ys=p_ys,
        p_tid_codes=p_tid_codes,
        tid_list=tid_list,
        target_codes=target_codes,
        fps=fps_val,
        thresholds=thresholds,
        reset_frames=reset_frames,
    )

    completed_passes_by_team: Dict[str, List[int]] = {"Team A": [], "Team B": []}
    for ev in (pass_stats or {}).get("events") or []:
        if ev.get("event_type") == "completed_pass" and ev.get("from_team") in completed_passes_by_team:
            completed_passes_by_team[ev["from_team"]].append(int(ev["start_frame"]))
    for tname in completed_passes_by_team:
        completed_passes_by_team[tname].sort()

    for cand in candidates:
        sig = _evaluate_candidate_signals(
            cand=cand,
            kin=kin,
            tl_fids=tl_fids,
            tl_bx=tl_bx,
            tl_by=tl_by,
            fps=fps_val,
            thresholds=thresholds,
        )
        cand.update(sig)

    return {
        "candidates": candidates,
        "tl_fids": tl_fids,
        "tl_clean_teams": tl_clean_teams,
        "completed_passes_by_team": completed_passes_by_team,
        "reset_frames": reset_frames,
        "merge_gap_frames": merge_gap_frames,
    }


def _build_event_record(
    cand: Dict[str, Any],
    fps_val: float,
    outcome: str,
    winner_team: Optional[str],
    winner_tid: Optional[str],
) -> Dict[str, Any]:
    """Aday kaydını standart JSON / rapor olay sözlüğüne dönüştürür."""
    s0 = int(cand["start_frame"])
    s1 = int(cand["end_frame"])
    return {
        "start_frame": s0,
        "end_frame": s1,
        "start_time_sec": round(float(s0) / fps_val, 3),
        "end_time_sec": round(float(s1) / fps_val, 3),
        "duration_sec": round(float(s1 - s0 + 1) / fps_val, 2),
        "active_close_sec": round(float(cand["active_zone_frames"]) / fps_val, 2),
        "carrier_track_id": cand["carrier_track_id"],
        "carrier_team": cand["carrier_team"],
        "challenger_track_id": cand["challenger_track_id"],
        "challenger_team": cand["challenger_team"],
        "min_distance_m": cand["min_distance_m"],
        "x": cand["x"],
        "y": cand["y"],
        "closing_speed_mps": cand["closing_speed_mps"],
        "tangential_speed_mps": cand["tangential_speed_mps"],
        "outcome": outcome,
        "winner_team": winner_team,
        "winner_track_id": winner_tid,
    }


def compute_ground_duels(
    df: pd.DataFrame,
    timeline_df: Optional[pd.DataFrame],
    fps: float,
    is_calibrated: bool,
    spells: Optional[List[Dict[str, Any]]] = None,
    pass_stats: Optional[Dict[str, Any]] = None,
    resolved_team_codes: Optional[np.ndarray] = None,
    resolved_team_list: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Takip verisinden takım ve track_id bazında yaklaşık yerden ikili mücadele
    (ground duel) olaylarını ve istatistiklerini hesaplar.

    Kalibrasyon yoksa sayı üretmez ve ``status="not_calibrated"`` döndürür.
    """
    if not is_calibrated:
        return {
            "status": "not_calibrated",
            "note": _NOT_CALIBRATED_NOTE_TR,
            "methodology_note": _GROUND_DUEL_NOTE_TR,
            "track_id_note": _TRACK_ID_NOTE_TR,
        }

    fps_val = float(fps) if fps and fps > 0 else 25.0
    thresholds = _load_duel_thresholds()

    empty_ok: Dict[str, Any] = {
        "status": "ok",
        "note": _GROUND_DUEL_NOTE_TR,
        "track_id_note": _TRACK_ID_NOTE_TR,
        "thresholds": thresholds,
        "total_duels": 0,
        "resolved_duels": 0,
        "uncertain_duels": 0,
        "team_stats": {
            "Team A": _empty_team_duel_stats(),
            "Team B": _empty_team_duel_stats(),
        },
        "player_duels": [],
        "events": [],
    }

    if df is None or df.empty or timeline_df is None or timeline_df.empty:
        return empty_ok

    scan = _prepare_and_scan_candidates(
        df=df,
        timeline_df=timeline_df,
        fps_val=fps_val,
        spells=spells,
        pass_stats=pass_stats,
        resolved_team_codes=resolved_team_codes,
        resolved_team_list=resolved_team_list,
        thresholds=thresholds,
        scan_radius_m=thresholds["duel_proximity_radius_m"],
        scan_min_duration_sec=thresholds["duel_min_duration_sec"],
    )
    if scan is None:
        return empty_ok

    passing = [c for c in scan["candidates"] if c["is_duel"]]
    if not passing:
        return empty_ok

    selected = _resolve_candidate_conflicts(passing, scan["merge_gap_frames"])

    outcome_frames = max(1, int(round(thresholds["duel_outcome_window_sec"] * fps_val)))
    min_retain_frames = max(1, int(round(thresholds["duel_min_retain_sec"] * fps_val)))

    events: List[Dict[str, Any]] = []
    for idx_c, cand in enumerate(selected):
        s0 = int(cand["start_frame"])
        s1 = int(cand["end_frame"])
        poss_team = cand["carrier_team"]
        opp_team = cand["challenger_team"]

        next_start: Optional[int] = None
        for nxt in selected[idx_c + 1:]:
            if int(nxt["start_frame"]) > s1 and nxt["carrier_team"] == poss_team:
                next_start = int(nxt["start_frame"])
                break

        outcome, winner_team, winner_tid = _resolve_candidate_outcome(
            s0=s0,
            s1=s1,
            poss_team=poss_team,
            opp_team=opp_team,
            carrier_tid=cand["carrier_track_id"],
            challenger_tid=cand["challenger_track_id"],
            tl_fids=scan["tl_fids"],
            tl_clean_teams=scan["tl_clean_teams"],
            completed_passes_by_team=scan["completed_passes_by_team"],
            reset_frames=scan["reset_frames"],
            outcome_frames=outcome_frames,
            min_retain_frames=min_retain_frames,
            next_same_team_start=next_start,
        )
        events.append(_build_event_record(cand, fps_val, outcome, winner_team, winner_tid))

    won_by_team = {"Team A": 0, "Team B": 0}
    uncertain_cnt = 0
    player_acc: Dict[Tuple[str, str], Dict[str, int]] = defaultdict(
        lambda: {"duels": 0, "won": 0, "lost": 0, "uncertain": 0}
    )

    for ev in events:
        c_key = (ev["carrier_track_id"], ev["carrier_team"])
        o_key = (ev["challenger_track_id"], ev["challenger_team"])
        player_acc[c_key]["duels"] += 1
        player_acc[o_key]["duels"] += 1

        if ev["outcome"] == "carrier_won":
            won_by_team[ev["carrier_team"]] += 1
            player_acc[c_key]["won"] += 1
            player_acc[o_key]["lost"] += 1
        elif ev["outcome"] == "challenger_won":
            won_by_team[ev["challenger_team"]] += 1
            player_acc[o_key]["won"] += 1
            player_acc[c_key]["lost"] += 1
        else:
            uncertain_cnt += 1
            player_acc[c_key]["uncertain"] += 1
            player_acc[o_key]["uncertain"] += 1

    total_duels = len(events)
    resolved_duels = won_by_team["Team A"] + won_by_team["Team B"]

    team_stats = {
        "Team A": {
            "duels": total_duels,
            "duels_won": won_by_team["Team A"],
            "duels_lost": won_by_team["Team B"],
            "duels_uncertain": uncertain_cnt,
            "resolved_duels": resolved_duels,
            "win_pct": _pct_or_none(won_by_team["Team A"], resolved_duels),
        },
        "Team B": {
            "duels": total_duels,
            "duels_won": won_by_team["Team B"],
            "duels_lost": won_by_team["Team A"],
            "duels_uncertain": uncertain_cnt,
            "resolved_duels": resolved_duels,
            "win_pct": _pct_or_none(won_by_team["Team B"], resolved_duels),
        },
    }

    player_duels: List[Dict[str, Any]] = []
    for (tid, tm), st in player_acc.items():
        p_res = st["won"] + st["lost"]
        player_duels.append({
            "track_id": tid,
            "player_name": None,
            "team": tm,
            "duels": st["duels"],
            "duels_won": st["won"],
            "duels_lost": st["lost"],
            "duels_uncertain": st["uncertain"],
            "resolved_duels": p_res,
            "win_pct": _pct_or_none(st["won"], p_res),
        })
    player_duels.sort(
        key=lambda r: (r["duels"], r["duels_won"], r["track_id"]),
        reverse=True,
    )

    return {
        "status": "ok",
        "note": _GROUND_DUEL_NOTE_TR,
        "track_id_note": _TRACK_ID_NOTE_TR,
        "thresholds": thresholds,
        "total_duels": total_duels,
        "resolved_duels": resolved_duels,
        "uncertain_duels": uncertain_cnt,
        "team_stats": team_stats,
        "player_duels": player_duels,
        "events": events,
    }


def collect_ground_duel_candidates(
    df: pd.DataFrame,
    timeline_df: Optional[pd.DataFrame],
    fps: float,
    is_calibrated: bool,
    spells: Optional[List[Dict[str, Any]]] = None,
    pass_stats: Optional[Dict[str, Any]] = None,
    resolved_team_codes: Optional[np.ndarray] = None,
    resolved_team_list: Optional[List[str]] = None,
    relaxed_radius_m: float = 2.5,
    relaxed_min_duration_sec: float = 0.10,
) -> Dict[str, Any]:
    """
    İnsan etiketlemesi ve eşik kalibrasyonu için:
    - Resmi eşiklerle sayılan tüm mücadeleleri (system_decision='duel'),
    - Gevşetilmiş eşiklerle yakalanıp resmi eşiklerin altında kalan sınırda adayları
      (system_decision='not_duel') tek bir zaman sıralı listede toplar.
    """
    official = compute_ground_duels(
        df=df,
        timeline_df=timeline_df,
        fps=fps,
        is_calibrated=is_calibrated,
        spells=spells,
        pass_stats=pass_stats,
        resolved_team_codes=resolved_team_codes,
        resolved_team_list=resolved_team_list,
    )
    if official.get("status") != "ok":
        return {
            "status": official.get("status", "not_calibrated"),
            "thresholds": official.get("thresholds") or _load_duel_thresholds(),
            "candidates": [],
        }

    fps_val = float(fps) if fps and fps > 0 else 25.0
    thresholds = official["thresholds"]
    scan_r = max(float(relaxed_radius_m), thresholds["duel_proximity_radius_m"])
    scan_d = min(float(relaxed_min_duration_sec), thresholds["duel_min_duration_sec"])

    official_events = official["events"]
    duel_rows: List[Dict[str, Any]] = []
    for ev in official_events:
        row = dict(ev)
        row["system_decision"] = "duel"
        row["reject_reasons"] = []
        row["borderline_score"] = 1.0
        duel_rows.append(row)

    scan = _prepare_and_scan_candidates(
        df=df,
        timeline_df=timeline_df,
        fps_val=fps_val,
        spells=spells,
        pass_stats=pass_stats,
        resolved_team_codes=resolved_team_codes,
        resolved_team_list=resolved_team_list,
        thresholds=thresholds,
        scan_radius_m=scan_r,
        scan_min_duration_sec=scan_d,
    )
    if scan is None:
        return {
            "status": "ok",
            "thresholds": thresholds,
            "candidates": duel_rows,
        }

    merge_gap_frames = scan["merge_gap_frames"]
    outcome_frames = max(1, int(round(thresholds["duel_outcome_window_sec"] * fps_val)))
    min_retain_frames = max(1, int(round(thresholds["duel_min_retain_sec"] * fps_val)))

    # Resmi mücadelelerle zaman/çift çakışması olan gevşetilmiş adayları çıkar
    non_duel_raw: List[Dict[str, Any]] = []
    for cand in scan["candidates"]:
        c_s0 = int(cand["start_frame"])
        c_s1 = int(cand["end_frame"])
        c_pair = frozenset((cand["carrier_track_id"], cand["challenger_track_id"]))
        overlaps_official = False
        for ev in official_events:
            e_s0 = int(ev["start_frame"])
            e_s1 = int(ev["end_frame"])
            e_pair = frozenset((ev["carrier_track_id"], ev["challenger_track_id"]))
            if ev["carrier_track_id"] == cand["carrier_track_id"]:
                if not (c_s1 < e_s0 or c_s0 > e_s1):
                    overlaps_official = True
                    break
            if e_pair == c_pair:
                if not (c_s1 + merge_gap_frames < e_s0 or c_s0 > e_s1 + merge_gap_frames):
                    overlaps_official = True
                    break
        if not overlaps_official:
            non_duel_raw.append(cand)

    non_duel_selected = _resolve_candidate_conflicts(non_duel_raw, merge_gap_frames)
    not_duel_rows: List[Dict[str, Any]] = []
    for cand in non_duel_selected:
        outcome, winner_team, winner_tid = _resolve_candidate_outcome(
            s0=int(cand["start_frame"]),
            s1=int(cand["end_frame"]),
            poss_team=cand["carrier_team"],
            opp_team=cand["challenger_team"],
            carrier_tid=cand["carrier_track_id"],
            challenger_tid=cand["challenger_track_id"],
            tl_fids=scan["tl_fids"],
            tl_clean_teams=scan["tl_clean_teams"],
            completed_passes_by_team=scan["completed_passes_by_team"],
            reset_frames=scan["reset_frames"],
            outcome_frames=outcome_frames,
            min_retain_frames=min_retain_frames,
            next_same_team_start=None,
        )
        row = _build_event_record(cand, fps_val, outcome, winner_team, winner_tid)
        row["system_decision"] = "not_duel"
        row["reject_reasons"] = list(cand["reject_reasons"])
        row["borderline_score"] = float(cand["borderline_score"])
        not_duel_rows.append(row)

    all_rows = duel_rows + not_duel_rows
    all_rows.sort(
        key=lambda r: (float(r["start_time_sec"]), float(r["end_time_sec"]), r["carrier_track_id"], r["challenger_track_id"])
    )

    return {
        "status": "ok",
        "thresholds": thresholds,
        "relaxed_scan": {
            "radius_m": scan_r,
            "min_duration_sec": scan_d,
        },
        "duel_count": len(duel_rows),
        "not_duel_count": len(not_duel_rows),
        "candidates": all_rows,
    }
