"""
clip_exporter.py
----------------
Pas, top kaybı ve pres olayları için maç videosundan otomatik kısa klipler
(varsayılan: 5 sn önce – 5 sn sonra) ve birden fazla olayı tek videoda birleştiren
Toplantı Klibi (MP4 playlist) üretir.

Harici Python bağımlılığı gerektirmez; OpenCV (`cv2`) kullanır.
"""

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import cv2

from config import config

_TR_TO_ASCII = str.maketrans({
    "ç": "c", "Ç": "C",
    "ğ": "g", "Ğ": "G",
    "ı": "i", "İ": "I",
    "ö": "o", "Ö": "O",
    "ş": "s", "Ş": "S",
    "ü": "u", "Ü": "U",
})


def _ascii_label(text: str) -> str:
    """OpenCV Hershey yazı tipi Türkçe karakter basamadığı için metni ASCII'ye dönüştürür."""
    return str(text).translate(_TR_TO_ASCII)


def _fmt_mmss(sec: float) -> str:
    s = max(0, int(round(sec)))
    return f"{s // 60:02d}:{s % 60:02d}"


def resolve_event_window_sec(
    event: Dict[str, Any],
    fps: float = 25.0,
) -> Tuple[Optional[float], Optional[float]]:
    """Olay kaydından (başlangıç_sn, bitiş_sn) ikilisini çıkarır."""
    fps_safe = float(fps) if fps and fps > 0 else 25.0

    def _num(value: Any) -> Optional[float]:
        try:
            out = float(value)
        except (TypeError, ValueError):
            return None
        return out if math.isfinite(out) else None

    ts = _num(event.get("start_time_sec"))
    if ts is None:
        ts = _num(event.get("time_sec"))
    if ts is None:
        sf = _num(event.get("start_frame"))
        if sf is not None:
            ts = sf / fps_safe
    if ts is None:
        fi = _num(event.get("frame_idx"))
        if fi is not None:
            ts = fi / fps_safe
    if ts is None:
        return None, None

    te = _num(event.get("end_time_sec"))
    if te is None:
        ef = _num(event.get("end_frame"))
        if ef is not None:
            te = ef / fps_safe
    if te is None:
        dur = _num(event.get("duration_sec"))
        te = ts + (dur if dur is not None else 0.0)
    if te < ts:
        te = ts
    return ts, te


def _clip_frame_range(
    ts: float,
    te: float,
    pre: float,
    post: float,
    fps: float,
    total_frames: int,
) -> Optional[Tuple[int, int]]:
    """(başlangıç_kare, bitiş_kare) döndürür; pencere videonun tamamen dışındaysa None."""
    start_f = max(0, int(round((ts - pre) * fps)))
    end_f = int(round((te + post) * fps))
    if total_frames > 0:
        if start_f >= total_frames:
            return None
        end_f = min(total_frames - 1, end_f)
    end_f = max(start_f, end_f)
    return start_f, end_f


def format_event_banner(
    event: Dict[str, Any],
    index: Optional[int] = None,
    total: Optional[int] = None,
    fps: float = 25.0,
) -> str:
    """Klip üst sol köşesinde gösterilecek okunabilir ASCII olay bandı metnini üretir."""
    ts, _ = resolve_event_window_sec(event, fps=fps)
    time_tag = _fmt_mmss(ts if ts is not None else 0.0)
    team_raw = event.get("from_team") or event.get("team") or ""
    team_lbl = {"Team A": "Takim A", "Team B": "Takim B"}.get(team_raw, str(team_raw))

    if event.get("label"):
        desc = str(event["label"])
    else:
        ev_type = event.get("event_type")
        if ev_type == "completed_pass":
            dist = event.get("distance")
            desc = f"Isabetli Pas ({dist} m)" if dist is not None else "Isabetli Pas"
        elif ev_type == "turnover":
            desc = "Top Kaybi"
        elif "outcome" in event:
            oc = event.get("outcome")
            cp = " [Karsi Pres]" if event.get("is_counterpress") else ""
            desc = f"Pres ({oc}){cp}"
        else:
            desc = str(ev_type or "Olay")

    parts: List[str] = []
    if index is not None and total is not None and total > 1:
        parts.append(f"#{index}/{total}")
    parts.append(time_tag)
    if team_lbl:
        parts.append(team_lbl)
    parts.append(desc)
    return _ascii_label(" | ".join(parts))


def _draw_banner(frame, text: str) -> None:
    """Kare üzerine yarı saydam koyu şerit ve net beyaz başlık metni çizer."""
    if not text:
        return
    h, w = frame.shape[:2]
    scale = max(0.45, min(0.85, w / 1600.0))
    thickness = 2 if scale >= 0.65 else 1
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    pad_x, pad_y = 12, 8
    box_w = min(w - 16, tw + 2 * pad_x)
    box_h = min(h - 16, th + baseline + 2 * pad_y)
    x0, y0 = 10, 10
    x1, y1 = x0 + box_w, y0 + box_h

    overlay = frame[y0:y1, x0:x1].copy()
    cv2.rectangle(frame, (x0, y0), (x1, y1), (15, 22, 36), -1)
    cv2.addWeighted(frame[y0:y1, x0:x1], 0.72, overlay, 0.28, 0, frame[y0:y1, x0:x1])
    cv2.putText(
        frame,
        text,
        (x0 + pad_x, y0 + pad_y + th),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (245, 248, 255),
        thickness,
        cv2.LINE_AA,
    )


def _open_video_meta(video_path: str) -> Tuple[cv2.VideoCapture, float, int, int, int]:
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video dosyası bulunamadı: {video_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Video açılamadı: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not math.isfinite(fps) or fps <= 0:
        fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError(f"Video boyutları okunamadı: {video_path}")
    return cap, fps, width, height, total_frames


def _write_frame_range(
    cap: cv2.VideoCapture,
    writer: cv2.VideoWriter,
    start_frame: int,
    end_frame: int,
    banner_text: Optional[str] = None,
    scene: Optional[Any] = None,
) -> int:
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    written = 0
    for frame_index in range(start_frame, end_frame + 1):
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if scene is not None:
            scene.draw(frame, frame_index)
        if banner_text:
            _draw_banner(frame, banner_text)
        writer.write(frame)
        written += 1
    return written


def extract_event_clip(
    video_path: str,
    event: Dict[str, Any],
    output_path: str,
    pre_sec: Optional[float] = None,
    post_sec: Optional[float] = None,
    draw_banner: Optional[bool] = None,
    overlay: Optional[Any] = None,
) -> Dict[str, Any]:
    """Tek bir olay için [olay - pre_sec, olay_bitiş + post_sec] aralığını MP4 olarak keser."""
    pre = float(config.CLIP_PRE_SEC if pre_sec is None else pre_sec)
    post = float(config.CLIP_POST_SEC if post_sec is None else post_sec)
    banner_on = bool(config.CLIP_OVERLAY_BANNER if draw_banner is None else draw_banner)

    cap, fps, width, height, total_frames = _open_video_meta(video_path)
    try:
        ts, te = resolve_event_window_sec(event, fps=fps)
        if ts is None or te is None:
            raise ValueError("Olay kaydında zaman/kare bilgisi bulunamadı.")

        rng = _clip_frame_range(ts, te, pre, post, fps, total_frames)
        if rng is None:
            return {
                "output_path": None,
                "skipped": True,
                "warning": f"Olay video süresinin dışında ({ts:.1f} sn); klip üretilmedi.",
                "frames_written": 0,
                "duration_sec": 0.0,
                "fps": round(fps, 2),
            }
        start_f, end_f = rng
        # Çizim hazırlığı dosya açılmadan önce: hata olursa yarım klip kalmasın
        scene = overlay.prepare(start_f, end_f, fps, width, height) if overlay is not None else None

        parent = os.path.dirname(os.path.abspath(output_path))
        if parent:
            os.makedirs(parent, exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*getattr(config, "VIDEO_CODEC", "mp4v"))
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"Çıktı klibi oluşturulamadı: {output_path}")
        try:
            banner_txt = format_event_banner(event, fps=fps) if banner_on else None
            written = _write_frame_range(cap, writer, start_f, end_f, banner_text=banner_txt, scene=scene)
        finally:
            writer.release()

        if written <= 0:
            if os.path.isfile(output_path):
                os.remove(output_path)
            return {
                "output_path": None,
                "skipped": True,
                "warning": f"Olay için hiç kare okunamadı ({ts:.1f} sn); klip üretilmedi.",
                "frames_written": 0,
                "duration_sec": 0.0,
                "fps": round(fps, 2),
            }

        result = {
            "output_path": output_path,
            "start_sec": round(start_f / fps, 2),
            "end_sec": round((start_f + max(0, written - 1)) / fps, 2),
            "frames_written": written,
            "duration_sec": round(written / fps, 2),
            "fps": round(fps, 2),
        }
        if scene is not None:
            result["warnings"] = list(scene.warnings)
        return result
    finally:
        cap.release()


def export_event_windows(video_path: str, windows: List[Tuple[float, float, str]]) -> None:
    """Hazır (başlangıç_sn, bitiş_sn, çıktı yolu) aralıklarını yazısız ayrı MP4'lere keser."""
    cap, fps, width, height, _ = _open_video_meta(video_path)
    try:
        fourcc = cv2.VideoWriter_fourcc(*getattr(config, "VIDEO_CODEC", "mp4v"))
        for start, end, path in windows:
            writer = cv2.VideoWriter(path, fourcc, fps, (width, height))
            if not writer.isOpened():
                raise RuntimeError(f"Çıktı klibi oluşturulamadı: {path}")
            try:
                _write_frame_range(cap, writer, int(round(start * fps)), int(round(end * fps)))
            finally:
                writer.release()
    finally:
        cap.release()


def export_playlist_video(
    video_path: str,
    events: List[Dict[str, Any]],
    output_path: str,
    pre_sec: Optional[float] = None,
    post_sec: Optional[float] = None,
    draw_banner: Optional[bool] = None,
    preserve_order: bool = True,
    overlay: Optional[Any] = None,
) -> Dict[str, Any]:
    """Birden fazla olayı tek bir Toplantı Klibi (MP4 playlist) olarak birleştirir."""
    if not events:
        raise ValueError("Toplantı klibi için en az bir olay gereklidir.")

    pre = float(config.CLIP_PRE_SEC if pre_sec is None else pre_sec)
    post = float(config.CLIP_POST_SEC if post_sec is None else post_sec)
    banner_on = bool(config.CLIP_OVERLAY_BANNER if draw_banner is None else draw_banner)

    cap, fps, width, height, total_frames = _open_video_meta(video_path)
    try:
        items: List[Tuple[float, float, Dict[str, Any]]] = []
        warnings_list: List[str] = []
        for pos, ev in enumerate(events, start=1):
            ts, te = resolve_event_window_sec(ev, fps=fps)
            if ts is None or te is None:
                warnings_list.append(f"Olay #{pos} atlandı: geçersiz zaman bilgisi.")
                continue
            if _clip_frame_range(ts, te, pre, post, fps, total_frames) is None:
                warnings_list.append(f"Olay #{pos} atlandı: video süresinin dışında ({ts:.1f} sn).")
                continue
            items.append((ts, te, ev))
        if not items:
            raise ValueError("Geçerli zaman bilgisine sahip olay bulunamadı.")
        if not preserve_order:
            items.sort(key=lambda t: t[0])

        parent = os.path.dirname(os.path.abspath(output_path))
        if parent:
            os.makedirs(parent, exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*getattr(config, "VIDEO_CODEC", "mp4v"))
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"Toplantı klibi oluşturulamadı: {output_path}")

        total_written = 0
        clips_meta: List[Dict[str, Any]] = []
        try:
            n_total = len(items)
            for idx, (ts, te, ev) in enumerate(items, start=1):
                start_f, end_f = _clip_frame_range(ts, te, pre, post, fps, total_frames)  # type: ignore[misc]

                banner_txt = (
                    format_event_banner(ev, index=idx, total=n_total, fps=fps)
                    if banner_on
                    else None
                )
                scene = overlay.prepare(start_f, end_f, fps, width, height) if overlay is not None else None
                if scene is not None:
                    warnings_list.extend(f"Olay #{idx}: {w}" for w in scene.warnings)
                written = _write_frame_range(cap, writer, start_f, end_f, banner_text=banner_txt, scene=scene)
                if written <= 0:
                    warnings_list.append(f"Olay #{idx} atlandı: hiç kare okunamadı ({ts:.1f} sn).")
                    continue
                total_written += written
                clips_meta.append({
                    "index": len(clips_meta) + 1,
                    "start_sec": round(start_f / fps, 2),
                    "end_sec": round((start_f + max(0, written - 1)) / fps, 2),
                    "frames_written": written,
                    "banner": banner_txt,
                })
        finally:
            writer.release()

        if not clips_meta:
            if os.path.isfile(output_path):
                os.remove(output_path)
            raise ValueError("Videoda yazılabilir kare içeren olay bulunamadı: " + "; ".join(warnings_list))

        return {
            "output_path": output_path,
            "warnings": warnings_list,
            "clip_count": len(clips_meta),
            "total_frames": total_written,
            "duration_sec": round(total_written / fps, 2),
            "fps": round(fps, 2),
            "clips": clips_meta,
        }
    finally:
        cap.release()


def load_playlist_json(playlist_path: str) -> List[Dict[str, Any]]:
    """HTML raporundan indirilen `meeting_playlist.json` dosyasını okur."""
    with open(playlist_path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if isinstance(raw, dict) and isinstance(raw.get("events"), list):
        return [e for e in raw["events"] if isinstance(e, dict)]
    if isinstance(raw, list):
        return [e for e in raw if isinstance(e, dict)]
    raise ValueError(f"Geçersiz playlist JSON biçimi: {playlist_path}")


def filter_events_from_summary(
    summary_path: str,
    kind: str = "passes",
    team: Optional[str] = None,
    event_type: Optional[str] = None,
    min_time_sec: Optional[float] = None,
    max_time_sec: Optional[float] = None,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """`match_analytics_summary.json` içinden filtrelenmiş pas/pres olaylarını seçer."""
    with open(summary_path, "r", encoding="utf-8") as fh:
        summary = json.load(fh)
    fps = float(summary.get("fps") or 25.0)

    raw_events: List[Dict[str, Any]] = []
    if kind in ("passes", "all"):
        raw_events.extend((summary.get("passes") or {}).get("events") or [])
    if kind in ("pressing", "all"):
        pr = summary.get("pressing") or {}
        if pr.get("status") == "ok":
            raw_events.extend(pr.get("events") or [])

    selected: List[Dict[str, Any]] = []
    for ev in raw_events:
        ev_team = ev.get("from_team") or ev.get("team")
        if team and ev_team != team:
            continue
        if event_type:
            if event_type == "counterpress":
                if not ev.get("is_counterpress"):
                    continue
            elif ev.get("event_type") != event_type and ev.get("outcome") != event_type:
                continue
        ts, _ = resolve_event_window_sec(ev, fps=fps)
        if ts is None:
            continue
        if min_time_sec is not None and ts < min_time_sec:
            continue
        if max_time_sec is not None and ts > max_time_sec:
            continue
        selected.append(ev)

    selected.sort(key=lambda e: resolve_event_window_sec(e, fps=fps)[0] or 0.0)
    if limit is not None and limit > 0:
        selected = selected[: int(limit)]
    return selected
