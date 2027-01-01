"""
runner.py
---------
Bitmiş bir maç çıktısından önemli an listesini ve kliplerini üretir.

Asıl çıktı dosyalarına (tracking_data.csv, homography_log.csv ...) dokunmaz; her şey `key_moments/`
alt klasörüne yazılır. Rapor listeyi oradan okur.
"""

import json
import os
import shutil
from typing import Any, Dict, List, Optional

from config import config
from modules.key_moments import background_pitch, finder
from modules.report.clip_exporter import export_event_windows
from modules.rfdetr_pitch_calibrator import load_rfdetr_keypoints_json

DIRNAME = "key_moments"
RESULT_FILENAME = "key_moments.json"
POSES_FILENAME = "camera_poses.npz"
CLIPS_DIRNAME = "clips"
FULL_MATCH_SEC = 70 * 60       # bundan kısa kayıtta devre arası aranmaz
HALF_SHARE = 0.51              # tam maç kaydında ikinci yarı kaydın hemen ortasından sonra başlar (11 maç: 0,49-0,59)


def result_path(export_dir: str) -> str:
    return os.path.join(export_dir, DIRNAME, RESULT_FILENAME)


def parse_clock(text: str) -> float:
    """"48:30", "1:02:10" veya saniye -> saniye."""
    total = 0.0
    for part in str(text).split(":"):
        value = float(part)
        if value < 0:
            raise ValueError(f"Geçersiz zaman: {text!r}")
        total = total * 60 + value
    return total


def find_moments(tracks_dir: str, half: Optional[float] = None, per_10min: Optional[float] = None) -> Dict[str, Any]:
    """Saha konumu hazır klasörden klip listesi (video gerekmez)."""
    models = finder.load_models(config.KEY_MOMENTS_MODEL_PATH)
    tr = finder.load_tracks(tracks_dir)
    if tr.df.empty:
        raise background_pitch.BackgroundPitchError("saha konumu olan oyuncu yok")
    duration, given = tr.n / tr.fps, half is not None
    if half is None and duration >= FULL_MATCH_SEC:
        half = HALF_SHARE * duration
    kickoff = finder.kickoff_features(tr)
    rules = finder.rule_scores(tr, half)
    danger = finder.danger_features(tr, rules, kickoff)
    if list(kickoff.columns) != models["kickoff_columns"] or list(danger.columns) != models["danger_columns"]:
        raise ValueError("Önemli an modeli bu program sürümüyle uyumlu değil")
    kickoffs = finder.pick_kickoffs(finder.kickoff_scores(models["kickoff"], kickoff), models["kickoff_threshold"], half)
    importance = finder._average_proba(models["danger"], danger)
    moments = finder.rank_moments(importance, finder.likely_goals(rules, importance, kickoffs))
    picked = finder.select_clips(moments, duration, config.KEY_MOMENTS_PER_10MIN if per_10min is None else per_10min)
    for rank, m in enumerate(picked, start=1):
        m.update(rank=rank, reason=finder.describe(m, rules), score=round(m["score"], 3))
    return {
        "status": "ok",
        "duration_sec": round(duration, 1),
        "second_half_start_sec": None if half is None else round(half, 1),
        "second_half_given": given,
        "moments": picked,
    }


def _write_clips(video_path: str, out_dir: str, moments: List[Dict[str, Any]]) -> None:
    clips_dir = os.path.join(out_dir, CLIPS_DIRNAME)
    shutil.rmtree(clips_dir, ignore_errors=True)
    os.makedirs(clips_dir)
    windows = []
    for m in moments:
        t = int(m["time_sec"] + 0.5)                      # rapordaki dakika ile aynı yuvarlama
        m["clip"] = f"{m['rank']:02d}_{t // 60:02d}-{t % 60:02d}_{'gol' if m['likely_goal'] else 'an'}.mp4"
        windows.append((m["clip_start_sec"], m["clip_end_sec"], os.path.join(clips_dir, m["clip"])))
    export_event_windows(video_path, windows)


def run_key_moments(video_path: str, export_dir: str, keypoints_json: Optional[str] = None,
                    half: Optional[float] = None, per_10min: Optional[float] = None,
                    clips: bool = True) -> Optional[Dict[str, Any]]:
    """Sahayı oturtur, listeyi ve klipleri yazar. Yapılamazsa nedenini söyler ve None döner."""
    out_dir = os.path.join(export_dir, DIRNAME)
    target = result_path(export_dir)
    try:
        if os.path.isfile(target):
            os.remove(target)                              # eski liste yeni sonuç sanılmasın
        finder.load_models(config.KEY_MOMENTS_MODEL_PATH)  # uzun hesaptan önce model hazır mı
        keypoints_json = keypoints_json or os.path.join(export_dir, "pitch_keypoints_rfdetr.json")
        if not os.path.isfile(keypoints_json):
            raise FileNotFoundError("RF-DETR saha noktaları yok (--pitch-keypoint-source rfdetr gerekli)")
        # oyuncu kutuları analiz edilen videonun pikselindedir; buraya verilen video küçük kopyası olabilir
        size = load_rfdetr_keypoints_json(keypoints_json)[1]
        if not size:
            raise ValueError("saha noktaları dosyasında görüntü boyutu yok")
        if not os.path.isfile(video_path):
            raise FileNotFoundError(f"video bulunamadı: {video_path}")
        os.makedirs(out_dir, exist_ok=True)
        print("[Önemli Anlar] Saha arka plandan oturtuluyor; tam maçta uzun sürebilir...", flush=True)
        view = background_pitch.locate_pitch(video_path, keypoints_json, os.path.join(out_dir, POSES_FILENAME))
        background_pitch.write_positions(export_dir, out_dir, view, view["pitch"], size)
        result = find_moments(out_dir, half, per_10min)
        result["pitch_fit"] = round(float(view["fit"]), 2)
        if clips:
            _write_clips(video_path, out_dir, result["moments"])
        with open(target, "w", encoding="utf-8") as fh:
            json.dump(result, fh, ensure_ascii=False, indent=2)
    except Exception as exc:
        print(f"[Önemli Anlar] UYARI: liste çıkarılmadı: {exc}")
        return None
    goals = sum(m["likely_goal"] for m in result["moments"])
    print(f"[Önemli Anlar] {len(result['moments'])} an bulundu, {goals} tanesi gol olabilir: {out_dir}")
    return result
