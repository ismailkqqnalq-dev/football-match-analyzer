"""
carry_stats.py
--------------
2D saha (metre) koordinatlı top sahiplik zaman çizelgesinden **top taşıma (ball carry —
yaklaşık)** metriklerini üretir.

*Taşıma*: bir oyuncunun topu en az `CARRY_MIN_TOUCHES` (3) tahmini dokunuşla kontrol ederek
hem topu hem kendini en az `CARRY_MIN_DISTANCE_M` (5 m) ilerletmesi. Sahiplik periyotları
(`MatchAnalyzer._extract_spells`) ve pas olayları yeniden kullanılır; ham takip tablosu
(`tracking_df`) verildiğinde dokunuşlar oyuncu ayak noktası ile gerçek (`is_predicted=False`)
top tespitleri arasındaki açılma→kapanma döngüleriyle dolaylı tahmin edilir ve taşıma ilk
dokunuş ile son dokunuş arasına kırpılır (pas sonrası top uçuşu dışarıda bırakılır).

Sayılma koşulları (hepsi `config.CARRY_*` altında):
- tahmini dokunuş >= `CARRY_MIN_TOUCHES` (3; `CARRY_TOUCH_OPEN_M` >= 1,4 m → `CARRY_TOUCH_CLOSE_M` <= 1,0 m),
- net top ilerlemesi ve net oyuncu ilerlemesi >= `CARRY_MIN_DISTANCE_M` (5 m),
- süre >= `CARRY_MIN_DURATION_SEC` (0,5 sn),
- net mesafe / süre <= `CARRY_MAX_SPEED_MPS` (10 m/sn; oyuncu koşu hızı tavanı),
- taşıma içinde tek adımda >= `CARRY_JUMP_MIN_STEP_M` ve hız tavanını aşan top sıçraması yok,
- taşıma, `MatchAnalyzer` tarafından işaretlenen top süreksizliği (ışınlanma) içermiyor.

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
from modules.analytics_common import _bool_mask, _encode_clean_strings, _get_human_class_names
from modules.pitch_orientation import has_discontinuity_between, normalize_to_attack_right

_TEAMS: Tuple[str, str] = ("Team A", "Team B")
_EPS = 1e-9
_DEDUP_BALL_STEP_M = 0.04
_SPIKE_SPEED_MPS = 20.0
_MIN_TOUCH_SEP_SEC = 0.16

PLAYER_ID_NOTE_TR = (
    "Oyuncu bazlı taşıma değerleri geçici takip kimliği (track_id) üzerinden hesaplanmıştır; "
    "kalıcı oyuncu kimliği değildir."
)

NOT_CALIBRATED_NOTE_TR = "Saha kalibrasyonu olmadığı için top taşıma metrikleri üretilmedi."

METHODOLOGY_NOTE_TR = (
    "Top taşıma (yaklaşık): oyuncunun topu en az {min_touches:d} tahmini dokunuşla "
    "(açılma >={touch_open:g} m → kapanma <={touch_close:g} m) kontrol ederek topu ve "
    "kendini en az {min_dist:g} m ilerletmesi (en az {min_dur:g} sn; pas sonrası top uçuşu "
    "dışarıda bırakılır). Top verisindeki sıçramalar (koşu hızı tavanı {max_speed:g} m/sn "
    "aşan veya süreksizlik içeren hareketler) elenir. Progresif taşıma: rakip kale merkezine "
    "mesafeyi en az %{prog_pct:g} azaltan taşıma. Hücum yönü bilinmeyen taşımalar progresif "
    "ve bölge sayılarına katılmaz. Top tespiti gürültülü olduğundan değerler yaklaşıktır."
)


def load_carry_thresholds(
    pitch_length: Optional[float] = None,
    pitch_width: Optional[float] = None,
) -> Dict[str, Any]:
    """`config.CARRY_*` eşiklerini ve saha geometrisini tek sözlükte toplar."""
    g = _geometry_bounds(pitch_length=pitch_length, pitch_width=pitch_width)
    prog_default = float(getattr(config, "PROGRESSIVE_PASS_GOAL_DIST_REDUCTION_RATIO", 0.25))
    return {
        "min_distance_m": float(getattr(config, "CARRY_MIN_DISTANCE_M", 5.0)),
        "min_touches": int(getattr(config, "CARRY_MIN_TOUCHES", 3)),
        "touch_close_m": float(getattr(config, "CARRY_TOUCH_CLOSE_M", 1.0)),
        "touch_open_m": float(getattr(config, "CARRY_TOUCH_OPEN_M", 1.4)),
        "min_duration_sec": float(getattr(config, "CARRY_MIN_DURATION_SEC", 0.5)),
        "max_speed_mps": float(getattr(config, "CARRY_MAX_SPEED_MPS", 10.0)),
        "max_control_gap_sec": float(getattr(config, "CARRY_MAX_CONTROL_GAP_SEC", 0.5)),
        "jump_min_step_m": float(getattr(config, "CARRY_JUMP_MIN_STEP_M", 5.0)),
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
        "short_player_distance": 0,
        "short_duration": 0,
        "insufficient_touches": 0,
    }


def _dedup_doubled_frames(
    fids: np.ndarray,
    bx: np.ndarray,
    by: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """25 fps kaynaklı 50 fps çift kareleri (1 kare aralığında top <4 cm hareket) tekilleştirir."""
    n = len(fids)
    if n <= 1:
        return fids, bx, by, px, py
    keep = [0]
    for i in range(1, n):
        prev = keep[-1]
        if int(fids[i] - fids[prev]) == 1 and math.hypot(
            float(bx[i] - bx[prev]), float(by[i] - by[prev])
        ) < _DEDUP_BALL_STEP_M:
            continue
        keep.append(i)
    k = np.asarray(keep, dtype=np.int64)
    return fids[k], bx[k], by[k], px[k], py[k]


def _drop_single_frame_ball_spikes(
    fids: np.ndarray,
    bx: np.ndarray,
    by: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    fps: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Tek karelik sahte top sıçramalarını (giriş+çıkış >20 m/sn, atlayınca küçük) temizler."""
    n = len(fids)
    if n < 3:
        return fids, bx, by, px, py
    t = fids / fps
    good = np.ones(n, dtype=bool)
    for i in range(1, n - 1):
        dt1 = float(t[i] - t[i - 1])
        dt2 = float(t[i + 1] - t[i])
        if dt1 <= 0.0 or dt2 <= 0.0:
            continue
        d1 = math.hypot(float(bx[i] - bx[i - 1]), float(by[i] - by[i - 1]))
        d2 = math.hypot(float(bx[i + 1] - bx[i]), float(by[i + 1] - by[i]))
        d_skip = math.hypot(float(bx[i + 1] - bx[i - 1]), float(by[i + 1] - by[i - 1]))
        if (
            d1 / dt1 > _SPIKE_SPEED_MPS
            and d2 / dt2 > _SPIKE_SPEED_MPS
            and d_skip < 0.6 * min(d1, d2)
        ):
            good[i] = False
    return fids[good], bx[good], by[good], px[good], py[good]


def estimate_carry_touches(
    fids: np.ndarray,
    bx: np.ndarray,
    by: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    fps: float,
    touch_close_m: float,
    touch_open_m: float,
    min_touch_sep_sec: float = _MIN_TOUCH_SEP_SEC,
) -> Tuple[List[int], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Gerçek top ve oyuncu ayak konumlarından dolaylı dokunuş indekslerini tahmin eder.

    Top oyuncu ayak noktasına `<= touch_close_m` mesafeye girdiğinde dokunuş sayılır;
    yeni bir dokunuş sayılabilmesi için topun önce `>= touch_open_m` mesafeye açılıp
    tekrar yaklaşması gerekir (histerezis). Çift kareler tekilleştirilir ve tek karelik
    sahte top sıçramaları elenir.
    """
    f, cbx, cby, cpx, cpy = _dedup_doubled_frames(fids, bx, by, px, py)
    f, cbx, cby, cpx, cpy = _drop_single_frame_ball_spikes(f, cbx, cby, cpx, cpy, fps)
    if len(f) == 0:
        return [], f, cbx, cby, cpx, cpy

    dp = np.hypot(cbx - cpx, cby - cpy)
    t = f / fps
    state_far = True
    touch_indices: List[int] = []
    last_t = -1e9
    for i in range(len(dp)):
        d = float(dp[i])
        if state_far:
            if d <= touch_close_m:
                if float(t[i]) - last_t >= min_touch_sep_sec - _EPS:
                    touch_indices.append(i)
                    last_t = float(t[i])
                state_far = False
        elif d >= touch_open_m:
            state_far = True
    return touch_indices, f, cbx, cby, cpx, cpy


def _prepare_tracking_lookup(
    tracking_df: Optional[pd.DataFrame],
) -> Optional[Tuple[np.ndarray, Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]]]:
    """
    Ham takip tablosundan (1) gerçek top tespiti karelerini ve (2) oyuncu bazlı
    sıralı `(frame_idx, pitch_x, pitch_y)` dizilerini hazırlar.
    """
    if tracking_df is None or tracking_df.empty:
        return None
    req = {"frame_idx", "class_name", "pitch_x", "pitch_y"}
    if not req.issubset(tracking_df.columns):
        return None

    cls_s = tracking_df["class_name"]
    f_notna = tracking_df["frame_idx"].notna().to_numpy(dtype=bool)
    xy_notna = (
        tracking_df["pitch_x"].notna() & tracking_df["pitch_y"].notna()
    ).to_numpy(dtype=bool)
    is_pred = (
        _bool_mask(tracking_df["is_predicted"], na_value=False)
        if "is_predicted" in tracking_df.columns
        else np.zeros(len(tracking_df), dtype=bool)
    )
    on_pitch = (
        _bool_mask(tracking_df["on_pitch"], na_value=True)
        if "on_pitch" in tracking_df.columns
        else np.ones(len(tracking_df), dtype=bool)
    )

    ball_mask = (
        (cls_s == config.BALL_CLASS_NAME).fillna(False).to_numpy(dtype=bool)
        & f_notna
        & xy_notna
        & on_pitch
        & (~is_pred)
    )
    real_ball_fids = np.unique(
        tracking_df["frame_idx"].to_numpy()[ball_mask].astype(np.int64)
    )

    if "track_id" not in tracking_df.columns:
        return real_ball_fids, {}

    human_names = _get_human_class_names() - {"referee"}
    p_mask = (
        cls_s.isin(human_names).fillna(False).to_numpy(dtype=bool)
        & f_notna
        & xy_notna
        & (~is_pred)
    )
    p_idx = np.flatnonzero(p_mask)
    if len(p_idx) == 0:
        return real_ball_fids, {}

    p_codes, p_tid_list = _encode_clean_strings(tracking_df["track_id"].iloc[p_idx])
    valid_p = p_codes >= 0
    if not valid_p.any():
        return real_ball_fids, {}

    p_codes = p_codes[valid_p]
    p_fids = tracking_df["frame_idx"].iloc[p_idx].to_numpy(dtype=np.int64)[valid_p]
    p_xs = tracking_df["pitch_x"].iloc[p_idx].to_numpy(dtype=np.float64)[valid_p]
    p_ys = tracking_df["pitch_y"].iloc[p_idx].to_numpy(dtype=np.float64)[valid_p]

    order = np.lexsort((p_fids, p_codes))
    p_codes = p_codes[order]
    p_fids = p_fids[order]
    p_xs = p_xs[order]
    p_ys = p_ys[order]

    change = np.flatnonzero(p_codes[1:] != p_codes[:-1]) + 1
    starts = np.r_[0, change]
    ends = np.r_[change, len(p_codes)]
    player_lookup: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for st, en in zip(starts, ends):
        st_i, en_i = int(st), int(en)
        tid = p_tid_list[int(p_codes[st_i])]
        fs = p_fids[st_i:en_i]
        xs = p_xs[st_i:en_i]
        ys = p_ys[st_i:en_i]
        # Aynı karede yineleme varsa ilkini tut
        if len(fs) > 1:
            uniq = np.empty(len(fs), dtype=bool)
            uniq[0] = True
            uniq[1:] = fs[1:] != fs[:-1]
            fs, xs, ys = fs[uniq], xs[uniq], ys[uniq]
        player_lookup[tid] = (fs, xs, ys)

    return real_ball_fids, player_lookup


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
      - `tracking_df`: isteğe bağlı; ham takip verisi verildiğinde gerçek (`is_predicted=False`)
        top ve oyuncu ayak konumlarından dolaylı dokunuş sayımı + pas uçuşu kırpması uygulanır.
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
        min_touches=th["min_touches"],
        touch_open=th["touch_open_m"],
        touch_close=th["touch_close_m"],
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

    tracking_lookup = _prepare_tracking_lookup(tracking_df)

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
        real_ball_fids = tracking_lookup[0] if tracking_lookup is not None else None
        player_lookup = tracking_lookup[1] if tracking_lookup is not None else None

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
            n_segs = len(seg_starts)

            for seg_i, (a, b) in enumerate(zip(seg_starts, seg_ends)):
                seg = idx[int(a):int(b)]
                if len(seg) < 2:
                    continue
                if team not in _TEAMS:
                    excluded_unknown_team += 1
                    continue
                candidates_total += 1

                seg_fids = c_fids[seg]
                seg_bx = c_bx[seg]
                seg_by = c_by[seg]
                est_touches: Optional[int] = None
                player_dist: Optional[float] = None

                if tracking_lookup is not None and real_ball_fids is not None and player_lookup is not None:
                    p_entry = player_lookup.get(tid)
                    if p_entry is None or len(real_ball_fids) == 0:
                        rejected["insufficient_touches"] += 1
                        continue
                    # Yalnızca gerçek top tespitlerini tut
                    rb_pos = np.searchsorted(real_ball_fids, seg_fids)
                    rb_in = (rb_pos < len(real_ball_fids)) & (
                        real_ball_fids[np.minimum(rb_pos, len(real_ball_fids) - 1)] == seg_fids
                    )
                    if not np.any(rb_in):
                        rejected["insufficient_touches"] += 1
                        continue
                    rf = seg_fids[rb_in]
                    rbx = seg_bx[rb_in]
                    rby = seg_by[rb_in]

                    p_fids, p_xs, p_ys = p_entry
                    p_pos = np.searchsorted(p_fids, rf)
                    p_in = (p_pos < len(p_fids)) & (
                        p_fids[np.minimum(p_pos, len(p_fids) - 1)] == rf
                    )
                    if int(np.sum(p_in)) < 2:
                        rejected["insufficient_touches"] += 1
                        continue
                    mf = rf[p_in]
                    mbx = rbx[p_in]
                    mby = rby[p_in]
                    mpx = p_xs[p_pos[p_in]]
                    mpy = p_ys[p_pos[p_in]]

                    touch_idx, cf, cbx, cby, cpx, cpy = estimate_carry_touches(
                        mf,
                        mbx,
                        mby,
                        mpx,
                        mpy,
                        fps=fps_val,
                        touch_close_m=th["touch_close_m"],
                        touch_open_m=th["touch_open_m"],
                    )
                    est_touches = len(touch_idx)
                    if est_touches < th["min_touches"]:
                        rejected["insufficient_touches"] += 1
                        continue

                    i0, i1 = touch_idx[0], touch_idx[-1]
                    eval_fids = cf[i0:i1 + 1]
                    eval_bx = cbx[i0:i1 + 1]
                    eval_by = cby[i0:i1 + 1]
                    player_dist = math.hypot(
                        float(cpy[i1] - cpy[i0]), float(cpx[i1] - cpx[i0])
                    )
                else:
                    eval_fids = seg_fids
                    eval_bx = seg_bx
                    eval_by = seg_by

                f0 = int(eval_fids[0])
                f1 = int(eval_fids[-1])
                sx, sy = float(eval_bx[0]), float(eval_by[0])
                ex, ey = float(eval_bx[-1]), float(eval_by[-1])
                dist = math.hypot(ex - sx, ey - sy)
                dur = (f1 - f0) / fps_val

                # Sıçrama kontrolleri (sayılırsa "elenen sıçrama" olarak raporlanır)
                steps = np.hypot(np.diff(eval_bx), np.diff(eval_by))
                dts = np.diff(eval_fids) / fps_val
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
                if player_dist is not None and player_dist < th["min_distance_m"]:
                    rejected["short_player_distance"] += 1
                    continue
                if dur + 1e-6 < th["min_duration_sec"]:
                    rejected["short_duration"] += 1
                    continue

                adir = None
                if attack_dir_fn is not None:
                    adir = parse_attack_dir(attack_dir_fn(team, f0))
                zones = _classify_zones(sx, sy, ex, ey, adir, th)
                sp_end = int(sp["end_frame"])
                is_last_seg = (seg_i == n_segs - 1) and (int(seg_fids[-1]) == sp_end)
                end_action = (
                    end_actions.get((tid, sp_end), "other")
                    if is_last_seg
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
                    "player_distance_m": round(player_dist, 2) if player_dist is not None else None,
                    "estimated_touches": est_touches,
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
    if candidates_total == 0:
        cov_note = "Değerlendirilecek top kontrol aralığı yok."
    else:
        cov_note = (
            f"{candidates_total} kontrol aralığından {n_events} taşıma sayıldı; "
            f"{rejected['insufficient_touches']} yetersiz dokunuş (<{th['min_touches']}), "
            f"{jumps} top sıçraması, {rejected['short_distance']} kısa top mesafesi "
            f"(<{th['min_distance_m']:g} m), {rejected['short_player_distance']} kısa oyuncu "
            f"ilerlemesi, {rejected['short_duration']} kısa süre (<{th['min_duration_sec']:g} sn) "
            f"nedeniyle elendi. {total_dir}/{n_events} taşımada hücum yönü biliniyor "
            f"(progresif ve bölge sayıları bunlarla sınırlı)."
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
