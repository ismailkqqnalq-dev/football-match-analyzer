"""
profile_pipeline.py
-------------------
Futbol maç analiz boru hattının her aşamasında (video okuma, YOLO tespit,
saha kalibrasyonu, oyuncu takibi, top takibi, perspektif dönüşümü, takım
sınıflandırma, veri kaydı) harcanan gerçek duvar saati süresini ölçer.

CUDA etkinse GPU çekirdek sürelerinin bir sonraki aşamaya taşmasını önlemek
için GPU aşamaları çevresinde `torch.cuda.synchronize()` çağırır.

Kullanım:
    python utils/profile_pipeline.py --input tactical_10min.mp4 --max-frames 500 --tracker deepsort --embedding-stride 1
    python utils/profile_pipeline.py --input tactical_10min.mp4 --max-frames 500 --tracker bytetrack
"""

import argparse
import json
import os
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import config  # noqa: E402

STAGE_LABELS_TR: Dict[str, str] = {
    "video_read": "Video Okuma (OpenCV)",
    "detector_yolo": "Nesne Tespiti (YOLO)",
    "pitch_calibration": "Saha Kalibrasyonu (Pose + Optik Akış)",
    "player_tracker": "Oyuncu Takibi (Tracker)",
    "ball_tracker": "Top Takibi",
    "perspective_transform": "Perspektif Dönüşümü",
    "team_classifier": "Takım Sınıflandırma",
    "exporter_log": "Veri / Homografi Kaydı",
}


def _cuda_sync(torch_mod: Any) -> None:
    if torch_mod is not None and torch_mod.cuda.is_available():
        torch_mod.cuda.synchronize()


def summarize_stage_timings(
    stage_seconds: Dict[str, float],
    frames_processed: int,
    video_fps: float,
    wall_total_sec: Optional[float] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Aşama sürelerinden pay (%), ms/kare, işleme FPS'i ve 10/90 dk kestirimlerini üretir."""
    n = max(1, int(frames_processed))
    sum_stages = sum(max(0.0, float(v)) for v in stage_seconds.values())
    total_sec = float(wall_total_sec) if (wall_total_sec and wall_total_sec > 0) else max(sum_stages, 1e-9)
    throughput_fps = float(frames_processed) / total_sec if total_sec > 0 else 0.0
    v_fps = float(video_fps) if video_fps and video_fps > 0 else 25.0

    stages_out: List[Dict[str, Any]] = []
    for key, sec in sorted(stage_seconds.items(), key=lambda kv: kv[1], reverse=True):
        s_val = max(0.0, float(sec))
        stages_out.append({
            "stage": key,
            "label_tr": STAGE_LABELS_TR.get(key, key),
            "total_sec": round(s_val, 3),
            "ms_per_frame": round((s_val / n) * 1000.0, 2),
            "share_pct": round((s_val / max(sum_stages, 1e-9)) * 100.0, 1),
        })

    # 10 dakikalik (video_fps * 600 kare) ve 90 dakikalik (25 fps ve video_fps) kestirimler
    est_10min_min = round(((v_fps * 600.0) / throughput_fps) / 60.0, 1) if throughput_fps > 0 else None
    est_90min_at_vfps_min = round(((v_fps * 5400.0) / throughput_fps) / 60.0, 1) if throughput_fps > 0 else None
    est_90min_at_25fps_min = round(((25.0 * 5400.0) / throughput_fps) / 60.0, 1) if throughput_fps > 0 else None

    return {
        "meta": dict(meta or {}),
        "frames_processed": int(frames_processed),
        "video_fps": round(v_fps, 2),
        "wall_total_sec": round(total_sec, 3),
        "throughput_fps": round(throughput_fps, 2),
        "ms_per_frame_total": round((total_sec / n) * 1000.0, 2),
        "estimated_10min_minutes": est_10min_min,
        "estimated_90min_at_video_fps_minutes": est_90min_at_vfps_min,
        "estimated_90min_at_25fps_minutes": est_90min_at_25fps_min,
        "bottleneck_stage": stages_out[0]["stage"] if stages_out else None,
        "stages": stages_out,
    }


def format_profile_table(summary: Dict[str, Any]) -> str:
    """Ölçüm özetini okunabilir Türkçe Markdown tablosuna dönüştürür."""
    m = summary.get("meta") or {}
    header = (
        f"Cihaz: {m.get('device', '-')} | Tracker: {m.get('tracker', '-')} "
        f"(stride={m.get('embedding_stride', '-')}) | Batch: {m.get('batch_size', '-')}\n"
        f"İşlenen kare: {summary['frames_processed']} ({summary['video_fps']} fps video) | "
        f"Toplam: {summary['wall_total_sec']} sn | Hız: {summary['throughput_fps']} kare/sn "
        f"({summary['ms_per_frame_total']} ms/kare)\n"
        f"Kestirim -> 10 dk klip: {summary['estimated_10min_minutes']} dk | "
        f"90 dk maç (25 fps): {summary['estimated_90min_at_25fps_minutes']} dk | "
        f"90 dk maç ({summary['video_fps']} fps): {summary['estimated_90min_at_video_fps_minutes']} dk\n"
    )
    lines = [
        header,
        "| Aşama | Süre (sn) | ms / kare | Pay (%) |",
        "|---|---:|---:|---:|",
    ]
    for st in summary.get("stages") or []:
        lines.append(
            f"| {st['label_tr']} | {st['total_sec']:.2f} | {st['ms_per_frame']:.2f} | %{st['share_pct']:.1f} |"
        )
    return "\n".join(lines)


def profile_video(
    video_path: str,
    max_frames: int = 500,
    tracker: str = "deepsort",
    embedding_stride: int = 1,
    batch_size: Optional[int] = None,
    no_auto_calibrate: bool = False,
) -> Dict[str, Any]:
    """Gerçek video üzerinde boru hattı aşamalarını tek tek zamanlar."""
    import torch

    from modules.camera_motion_tracker import CameraMotionTracker
    from modules.data_exporter import DataExporter
    from modules.detector import ObjectDetector
    from modules.perspective_transformer import PerspectiveTransformer
    from modules.pitch_calibrator import AutoPitchCalibrator, HomographyLogWriter, HybridPitchCalibrator
    from modules.team_classifier import TeamClassifier
    from modules.tracker import BallTracker, PlayerTracker
    from modules.video_processor import VideoProcessor

    detector = ObjectDetector()
    eff_batch = (
        int(batch_size)
        if batch_size is not None
        else (config.DETECTION_BATCH_SIZE if detector.device.startswith("cuda") else 1)
    )
    player_tracker = PlayerTracker(tracker_type=tracker, embedding_stride=embedding_stride)
    ball_tracker = BallTracker()
    team_classifier = TeamClassifier()
    transformer = PerspectiveTransformer(quiet=not no_auto_calibrate)
    motion_tracker = CameraMotionTracker()
    hybrid_calibrator = None
    if not no_auto_calibrate and not transformer.is_calibrated:
        auto_cal = AutoPitchCalibrator()
        if auto_cal.is_available:
            hybrid_calibrator = HybridPitchCalibrator(
                calibrator=auto_cal,
                transformer=transformer,
                motion_tracker=motion_tracker,
            )

    stage_sec: Dict[str, float] = {k: 0.0 for k in STAGE_LABELS_TR}
    frames_done = 0
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    with tempfile.TemporaryDirectory(prefix="perf_profile_") as tmp_dir:
        with VideoProcessor(video_path, output_path=None) as vp:
            if hybrid_calibrator is not None:
                hybrid_calibrator.set_fps(vp.fps)
            exporter = DataExporter(
                fps=vp.fps,
                output_dir=tmp_dir,
                flush_interval=0,
                enable_csv=False,
                enable_sql=False,
            )
            h_log = HomographyLogWriter(os.path.join(tmp_dir, config.EXPORT_HOMOGRAPHY_LOG_FILENAME))

            def _run_frame(f_idx: int, frame: Any, raw_dets: List[Dict[str, Any]]) -> None:
                nonlocal frames_done

                _cuda_sync(torch)
                t0 = time.perf_counter()
                if hybrid_calibrator is not None:
                    motion_m = hybrid_calibrator.process_frame(f_idx, frame, raw_dets)
                elif f_idx >= config.CALIBRATION_FRAME_INDEX:
                    motion_m = motion_tracker.update(frame, raw_dets)
                else:
                    motion_m = None
                if getattr(motion_tracker, "scene_cut_detected", False):
                    if hasattr(player_tracker, "on_scene_cut"):
                        player_tracker.on_scene_cut()
                    if hasattr(ball_tracker, "on_scene_cut"):
                        ball_tracker.on_scene_cut()
                _cuda_sync(torch)
                stage_sec["pitch_calibration"] += time.perf_counter() - t0

                t0 = time.perf_counter()
                tracked_players = player_tracker.update(raw_dets, frame)
                _cuda_sync(torch)
                stage_sec["player_tracker"] += time.perf_counter() - t0

                t0 = time.perf_counter()
                tracked_ball = ball_tracker.update(raw_dets, frame_shape=frame.shape)
                stage_sec["ball_tracker"] += time.perf_counter() - t0

                all_tracked = tracked_players.copy()
                if tracked_ball is not None:
                    all_tracked.append(tracked_ball)

                t0 = time.perf_counter()
                if motion_m is not None:
                    all_tracked = transformer.add_pitch_coordinates(
                        all_tracked, camera_motion_matrix=motion_m
                    )
                else:
                    for det in all_tracked:
                        det["pitch_x"], det["pitch_y"], det["on_pitch"] = None, None, None
                stage_sec["perspective_transform"] += time.perf_counter() - t0

                t0 = time.perf_counter()
                team_classifier.assign_teams(tracked_players, frame)
                stage_sec["team_classifier"] += time.perf_counter() - t0

                t0 = time.perf_counter()
                eff_h = (
                    HybridPitchCalibrator._normalize_matrix(transformer.homography_matrix @ motion_m)
                    if motion_m is not None and transformer.is_calibrated
                    else None
                )
                log_info = hybrid_calibrator.frame_info if hybrid_calibrator is not None else {"source": "none"}
                h_log.write(f_idx, log_info, eff_h)
                exporter.append_frame_data(f_idx, all_tracked)
                stage_sec["exporter_log"] += time.perf_counter() - t0

                frames_done += 1

            t_wall_start = time.perf_counter()
            frame_batch: List[Any] = []
            gen = vp.read_frames()
            while True:
                t_rd = time.perf_counter()
                try:
                    f_idx, frame = next(gen)
                except StopIteration:
                    break
                stage_sec["video_read"] += time.perf_counter() - t_rd

                if max_frames and f_idx >= max_frames:
                    break
                frame_batch.append((f_idx, frame))
                if len(frame_batch) >= eff_batch:
                    _cuda_sync(torch)
                    t_det = time.perf_counter()
                    if eff_batch > 1:
                        b_dets = detector.detect_batch([f for _, f in frame_batch])
                    else:
                        b_dets = [detector.detect_frame(frame_batch[0][1])]
                    _cuda_sync(torch)
                    stage_sec["detector_yolo"] += time.perf_counter() - t_det

                    for (fi, fr), rd in zip(frame_batch, b_dets):
                        _run_frame(fi, fr, rd)
                    frame_batch.clear()

            if frame_batch:
                _cuda_sync(torch)
                t_det = time.perf_counter()
                if eff_batch > 1 and len(frame_batch) > 1:
                    b_dets = detector.detect_batch([f for _, f in frame_batch])
                else:
                    b_dets = [detector.detect_frame(f) for _, f in frame_batch]
                _cuda_sync(torch)
                stage_sec["detector_yolo"] += time.perf_counter() - t_det

                for (fi, fr), rd in zip(frame_batch, b_dets):
                    _run_frame(fi, fr, rd)
                frame_batch.clear()

            wall_total = time.perf_counter() - t_wall_start
            h_log.close()
            v_fps = vp.fps

    return summarize_stage_timings(
        stage_seconds=stage_sec,
        frames_processed=frames_done,
        video_fps=v_fps,
        wall_total_sec=wall_total,
        meta={
            "video": os.path.basename(video_path),
            "device": f"{detector.device} ({gpu_name})",
            "tracker": tracker,
            "embedding_stride": embedding_stride,
            "batch_size": eff_batch,
            "auto_calibrate": not no_auto_calibrate,
        },
    )


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Pipeline GPU/CPU aşama bazlı darboğaz ölçümü")
    ap.add_argument("--input", required=True, help="Ölçülecek maç videosu")
    ap.add_argument("--max-frames", type=int, default=500, help="İşlenecek kare sayısı (varsayılan: 500)")
    ap.add_argument("--tracker", choices=("deepsort", "bytetrack"), default="deepsort")
    ap.add_argument("--embedding-stride", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--no-auto-calibrate", action="store_true")
    ap.add_argument("--json-out", default=None, help="JSON sonuç çıktı yolu")
    return ap.parse_args(argv)


def main(argv=None) -> Dict[str, Any]:
    args = parse_args(argv)
    summary = profile_video(
        video_path=args.input,
        max_frames=args.max_frames,
        tracker=args.tracker,
        embedding_stride=args.embedding_stride,
        batch_size=args.batch_size,
        no_auto_calibrate=args.no_auto_calibrate,
    )
    print(format_profile_table(summary))
    if args.json_out:
        parent = os.path.dirname(os.path.abspath(args.json_out))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)
        print(f"JSON: {args.json_out}")
    return summary


if __name__ == "__main__":
    main()
