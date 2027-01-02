"""
main.py
-------
Projenin giriş noktası (entry point).

ŞU ANKİ DURUM (Adım 1 + 2 + 3 + 4 + 5 + 6 + 7 + 8 tamamlandı):
    Video okunuyor -> YOLO ile 4 sınıflı (ball, goalkeeper, player, referee)
    oyuncu/top tespiti yapılıyor -> DeepSORT veya ByteTrack ile oyunculara
    kalıcı ID atanıyor, top ayrıca takip ediliyor -> forma renklerine göre
    K-Means ile Takım A / Takım B / Hakem / Kaleci ayrımı yapılıyor ->
    optical flow + ORB anahtar kare bankası ile kamera hareketi (pan/tilt/zoom)
    ve TV yayın sahne kesmesi / tekrar dönüşü her karede tahmin edilip
    homografi buna göre güncelleniyor, piksel koordinatları kuş bakışı saha
    (metre) koordinatlarına çevriliyor -> (isteğe bağlı) kutular + ID'ler +
    takım renkleri + taktik minimap çizilip çıktı videosuna kaydediliyor ->
    90 dakikalık maç ölçeğinde periyodik disk akışı (SQLite WAL + CSV) ile
    bellek şişmeden kaydediliyor -> Adım 7 taktik analiz ve Adım 8 Taktik &
    Scouting ML raporları (xP/xT, oyuncu rol kümeleme, tempo/anomali tespiti)
    üretiliyor.

Kullanım:
    python main.py --input data/input_videos/match_sample.mp4 --output data/output_videos/match_sample_annotated.mp4
    python main.py --input "https://ornek-site.com/mac-ozeti" --no-video
"""

import argparse
import json
import os
import sys

import cv2

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import config
from modules.video_processor import VideoProcessor
from modules.deferred_video import annotate_frame
from modules.detector import ObjectDetector, RFDETRPlayerDetector, iter_frame_detections
from modules.tracker import PlayerTracker, BallTracker
from modules.team_classifier import TeamClassifier, relabel_players, split_track_ids
from modules.perspective_transformer import PerspectiveTransformer
from modules.camera_motion_tracker import CameraMotionTracker
from modules.ball_candidate_runner import prepare_ball_candidates
from modules.pitch_calibrator import (
    AutoPitchCalibrator,
    HomographyLogWriter,
    HybridPitchCalibrator,
)
from modules.pitch_keypoint_runner import prepare_pitch_keypoints
from modules.rfdetr_pitch_calibrator import RFDETRPitchCalibrator
from modules.data_exporter import DataExporter
from modules.key_moments.runner import parse_clock
from modules.match_analytics import MatchAnalyzer
from modules.ml_analyzer import MLAnalyzer
from modules.security import SecurityViolationError
from modules.url_input import VideoUrlError, resolve_input


def _positive_int(value: str) -> int:
    """Pozitif tam sayı (>= 1) CLI argüman doğrulayıcısı."""
    try:
        ival = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Geçerli bir tam sayı bekleniyor: {value!r}") from exc
    if ival < 1:
        raise argparse.ArgumentTypeError(f"Değer en az 1 olmalıdır (verilen: {ival}).")
    return ival


def parse_args(argv=None):
    """Komut satırı argümanlarını okur (video yolu ve 90 dk üretim bayrakları)."""
    parser = argparse.ArgumentParser(description="Futbol Maç Analiz ve Oyuncu Takip Sistemi")
    parser.add_argument(
        "--input", type=str, default=config.DEFAULT_INPUT_VIDEO,
        help="İşlenecek giriş videosunun yolu (.mp4) veya video/maç linki (http/https: video sitesi, gömülü videolu sayfa, .mp4, .m3u8 ...)"
    )
    parser.add_argument(
        "--output", type=str, default=config.DEFAULT_OUTPUT_VIDEO,
        help="Kutuların çizileceği çıktı videosunun yolu (.mp4)"
    )
    parser.add_argument(
        "--no-video", action="store_true",
        help="Çıktı videosu oluşturmayı ve kare çizimini devre dışı bırak (90 dk hızlı analiz modu)"
    )
    parser.add_argument(
        "--no-minimap", action="store_true",
        help="Çıktı videosu üzerine kuş bakışı 2D taktik minimap bindirmeyi devre dışı bırak"
    )
    parser.add_argument(
        "--no-csv", action="store_true",
        help="Ham takip verisini CSV dosyasına (tracking_data.csv) yazmayı atla"
    )
    parser.add_argument(
        "--no-sql", action="store_true",
        help="Ham takip verisini SQLite veritabanına (tracking_data.db) yazmayı atla"
    )
    parser.add_argument(
        "--export-dir", type=str, default=config.EXPORT_DIR,
        help="Tüm veri ve rapor çıktılarının yazılacağı dizin (varsayılan: config.EXPORT_DIR)"
    )
    parser.add_argument(
        "--flush-interval", type=int,
        default=2500,
        help="Verilerin kaç karede bir diske (SQLite WAL / CSV) akıtılacağı (0 = sadece video sonunda yaz)"
    )
    parser.add_argument(
        "--tracker", "--tracker-type", dest="tracker",
        choices=["deepsort", "bytetrack", "fast", "iou", "kalman_iou"],
        default=getattr(config, "TRACKER_TYPE", "deepsort"),
        help="Oyuncu takip algoritması: 'deepsort' (görünüm + hareket) veya 'bytetrack' (hızlı Kalman+IoU)"
    )
    parser.add_argument(
        "--embedding-stride", type=int,
        default=getattr(config, "TRACKER_EMBEDDING_STRIDE", 1),
        help="DeepSORT modunda görünüm embedding hesaplama adımı (1 = her kare, >1 = ara karelerde IoU)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=None,
        help="YOLO batch çıkarım boyutu (varsayılan: CUDA'da config.DETECTION_BATCH_SIZE, CPU'da 1)"
    )
    parser.add_argument(
        "--max-frames", type=int, default=None,
        help="Test için yalnızca ilk N kareyi işle (varsayılan: tüm video)"
    )
    parser.add_argument(
        "--frame-step", type=_positive_int, default=1,
        help="Her N kareden yalnızca birini işle (varsayılan: 1 = tüm kareler; ör. 50 fps klipte 2 -> 25 etkin fps)"
    )
    parser.add_argument(
        "--no-analytics", action="store_true",
        help="Video bitiminde Adım 7 taktik analiz ve ısı haritası üretimini atla"
    )
    parser.add_argument(
        "--no-ml", action="store_true",
        help="Video bitiminde Adım 8 taktik ve scouting ML analizini (xP/xT, rol kümeleme, tempo/anomali) atla"
    )
    parser.add_argument(
        "--no-auto-calibrate", action="store_true",
        help="Otomatik saha anahtar nokta (keypoint) kalibrasyonunu devre dışı bırak"
    )
    parser.add_argument(
        "--pitch-keypoint-source",
        choices=["yolo_pose", "rfdetr", "rfdetr_json"],
        default=None,
        help="Otomatik saha kalibrasyon anahtar nokta kaynağı: 'yolo_pose' (eski), 'rfdetr' (RF-DETR noktalarını kendisi üretir) veya 'rfdetr_json' (hazır JSON); verilmezse config ayarı geçerlidir (varsayılan 'auto': RF-DETR kuruluysa 'rfdetr', değilse 'yolo_pose')"
    )
    parser.add_argument(
        "--pitch-keypoints-json",
        type=str,
        default=None,
        help="RF-DETR önceden hesaplanmış 19-nokta saha JSON dosyası yolu (--pitch-keypoint-source rfdetr_json için)"
    )
    parser.add_argument(
        "--track-stitch", action=argparse.BooleanOptionalAction, default=None,
        help="Kopan oyuncu izlerini sonradan birleştir (varsayılan: config.TRACK_STITCH_ENABLED)"
    )
    parser.add_argument(
        "--ball-path", action=argparse.BooleanOptionalAction, default=None,
        help="Top yolunu çok adaylı küresel yol seçimiyle bul (varsayılan: config.BALL_PATH_ENABLED)"
    )
    parser.add_argument(
        "--player-detector", choices=["yolo", "rfdetr"], default=config.PLAYER_DETECTOR,
        help="Oyuncu dedektörü: 'yolo' veya 'rfdetr' (tribün çekimi için; isteğe bağlı 'rfdetr' paketi ve ağırlığı gerekir)"
    )
    parser.add_argument(
        "--player-conf", type=float, default=None,
        help="RF-DETR oyuncu güven eşiği, 0-1 (varsayılan: config.RFDETR_PLAYER_CONFIDENCE)"
    )
    parser.add_argument(
        "--no-homography-log", action="store_true",
        help="Kare bazında kalibrasyon kaydını (homography_log.csv) yazmayı atla"
    )
    parser.add_argument(
        "--key-moments", action=argparse.BooleanOptionalAction, default=None,
        help="Maç bitince golleri ve önemli anları bulup kısa klipler kes (varsayılan: config.KEY_MOMENTS_ENABLED)"
    )
    parser.add_argument(
        "--second-half-start", type=parse_clock, default=None,
        help="Önemli anlar için ikinci yarının videoda başladığı an (dk:sn); verilmezse kaydın ortası sayılır"
    )
    return parser.parse_args(argv)


def main():
    args = parse_args()

    try:
        args.input = resolve_input(args.input)
    except VideoUrlError as exc:
        print(f"[HATA] {exc}", file=sys.stderr)
        sys.exit(1)

    if not args.input or not os.path.isfile(args.input):
        print(f"[HATA] Giriş video dosyası bulunamadı: {args.input}", file=sys.stderr)
        sys.exit(1)

    export_dir = os.path.abspath(args.export_dir) if args.export_dir else os.path.abspath(config.EXPORT_DIR)
    os.makedirs(export_dir, exist_ok=True)
    output_video_path = None if args.no_video else args.output
    enable_csv = not args.no_csv
    enable_sql = not args.no_sql
    show_minimap = config.SHOW_TACTICAL_MINIMAP and (not args.no_minimap)

    print("=" * 60)
    print("FUTBOL MAÇ ANALİZ SİSTEMİ - Adım 1-8 Pipeline (90 Dk Ölçeklenebilir & Sahne Kesmesi Korumalı)")
    print("=" * 60)

    # RF-DETR saha noktaları ve top adayları (seçiliyse), ekran kartı boşken yani dedektörden önce üretilir
    pitch_run = prepare_pitch_keypoints(args, export_dir)
    ball_model_run = prepare_ball_candidates(args, export_dir)

    # --- Adım 2 için: YOLO dedektörünü bir kere yükle ---
    use_rfdetr_players = getattr(args, "player_detector", "yolo") == "rfdetr"
    if use_rfdetr_players:
        try:
            detector = RFDETRPlayerDetector(player_confidence=args.player_conf)
        except (ImportError, FileNotFoundError, SecurityViolationError) as exc:
            print(f"[HATA] {exc}", file=sys.stderr)
            sys.exit(1)
    else:
        detector = ObjectDetector()
    batch_size = (
        max(1, args.batch_size)
        if args.batch_size is not None
        else (config.DETECTION_BATCH_SIZE if detector.device.startswith("cuda") else 1)
    )
    frame_step = max(1, int(getattr(args, "frame_step", 1)))
    print(
        f"[Pipeline] YOLO batch_size={batch_size} | tracker={args.tracker} | "
        f"frame_step={frame_step} | flush_interval={args.flush_interval} | export_dir={export_dir}"
    )

    # --- Adım 3 için: Tracker'ları video döngüsünden ÖNCE bir kere oluştur ---
    player_tracker = PlayerTracker(
        tracker_type=args.tracker,
        embedding_stride=args.embedding_stride,
    )
    ball_tracker = BallTracker()

    # --- Adım 4 için: TeamClassifier ---
    team_classifier = TeamClassifier()

    # --- Adım 5 / Phase A2 için: PerspectiveTransformer, CameraMotionTracker & Otomatik Kalibrasyon ---
    pitch_json_arg = getattr(args, "pitch_keypoints_json", None)
    pitch_source_arg = getattr(args, "pitch_keypoint_source", None)
    if pitch_source_arg is not None:
        pitch_keypoint_source = str(pitch_source_arg).strip().lower()
    elif pitch_json_arg:
        pitch_keypoint_source = "rfdetr_json"
    else:
        pitch_keypoint_source = str(getattr(config, "PITCH_KEYPOINT_SOURCE", "yolo_pose")).strip().lower()
    if pitch_keypoint_source not in ("yolo_pose", "rfdetr_json"):
        print(
            f"[HATA] Geçersiz saha anahtar nokta kaynağı: {pitch_keypoint_source!r} "
            "(geçerli: 'yolo_pose', 'rfdetr_json')",
            file=sys.stderr,
        )
        sys.exit(1)
    pitch_keypoints_json = (
        pitch_json_arg
        if pitch_json_arg is not None
        else str(getattr(config, "PITCH_KEYPOINT_JSON_PATH", "") or "")
    )

    manual_points_configured = bool(getattr(config, "SOURCE_CALIBRATION_POINTS", None))
    auto_cal_requested = (
        (not manual_points_configured)
        and (not getattr(args, "no_auto_calibrate", False))
        and bool(getattr(config, "AUTO_CALIBRATE_PITCH", True))
    )

    transformer = PerspectiveTransformer(quiet=auto_cal_requested)

    motion_tracker = CameraMotionTracker()
    hybrid_calibrator = None

    if transformer.is_calibrated:
        if manual_points_configured:
            print(
                "[Kalibrasyon] Manuel kalibrasyon (config.SOURCE_CALIBRATION_POINTS) "
                "öncelikli olarak aktif."
            )
    elif auto_cal_requested:
        if pitch_keypoint_source == "rfdetr_json":
            auto_calibrator = RFDETRPitchCalibrator(
                json_path=pitch_keypoints_json,
                frame_step=frame_step,
            )
        else:
            auto_calibrator = AutoPitchCalibrator()
        if auto_calibrator.is_available:
            hybrid_calibrator = HybridPitchCalibrator(
                calibrator=auto_calibrator,
                transformer=transformer,
                motion_tracker=motion_tracker,
            )
            print(
                f"[Kalibrasyon] Otomatik saha anahtar nokta kalibrasyonu aktif "
                f"(kaynak={pitch_keypoint_source}, yenileme={hybrid_calibrator.refresh_interval} kare, "
                f"yumuşak geçiş={hybrid_calibrator.smooth_frames} kare)."
            )
        else:
            print(
                "\n[UYARI] Otomatik kalibrasyon kaynağı hazır değil; kalibrasyonsuz "
                "(T2) modda devam ediliyor. Saha koordinatları üretilmeyecek ve "
                "minimap gösterilmeyecek.\n"
            )
    else:
        print(
            "\n[UYARI] Homografi kalibrasyonu yapılmamış. Saha (metre) koordinatları "
            "üretilmeyecek VE taktik minimap görünümü çıktı videosuna eklenmeyecek "
            "(minimap, saha koordinatlarına ihtiyaç duyar). Kalibrasyon için: "
            "python utils/calibrate_homography.py --input <video_yolu>\n"
        )

    ball_path_on = config.BALL_PATH_ENABLED if args.ball_path is None else args.ball_path
    ball_path_on = bool(ball_path_on and (enable_csv or enable_sql) and hasattr(detector, "enable_ball_candidates"))
    ball_collector = None
    recluster_on = bool(config.TEAM_CLASSIFIER_FINAL_RECLUSTER)
    # Top yolu ve son takımlar maç bitince belli olduğu için video, ondan sonra tek geçişte yazılır (modules/deferred_video.py)
    # Sabit kamera: saha konumu maç bitince baştan hesaplanır (modules/ptz_pitch.py)
    ptz_on = bool(config.PITCH_FIXED_CAMERA_ENABLED and (enable_csv or enable_sql))
    relabel_on = bool(config.TEAM_RELABEL_ENABLED and (enable_csv or enable_sql))
    crop_collector = None
    if relabel_on:
        from modules.team_relabeler import CropCollector

        crop_collector = CropCollector()
    defer_video = bool(output_video_path and (
        ball_path_on or ptz_on or relabel_on or (recluster_on and (enable_csv or enable_sql))))
    annot_spool = None

    vp_kwargs = {"frame_step": frame_step} if frame_step > 1 else {}
    with VideoProcessor(args.input, None if defer_video else output_video_path, **vp_kwargs) as vp:
        effective_fps = vp.fps
        if ball_path_on:
            from modules.ball_path import BallCandidateCollector

            detector.enable_ball_candidates(
                config.BALL_PATH_CONF, config.BALL_PATH_MAX_CANDS,
                config.BALL_PATH_HI_IMGSZ, config.BALL_PATH_HI_STRIDE,
            )
            if ball_model_run is not None and not ball_model_run.error:
                detector.rfdetr_ball_boxes = ball_model_run.boxes
            ball_collector = BallCandidateCollector(effective_fps)
            print(
                f"[Top Yolu] Çok adaylı yol seçimi açık (aday eşiği={config.BALL_PATH_CONF}, "
                f"ikinci geçiş={config.BALL_PATH_HI_IMGSZ or 'yok'}/her {config.BALL_PATH_HI_STRIDE} kare)."
            )
        if defer_video:
            from modules.deferred_video import AnnotationSpool

            annot_spool = AnnotationSpool()
        source_fps = getattr(vp, "source_fps", effective_fps)
        cal_start_frame = int(getattr(config, "CALIBRATION_FRAME_INDEX", 0)) // frame_step
        if hybrid_calibrator is not None:
            hybrid_calibrator.set_fps(effective_fps)
        exporter = DataExporter(
            fps=effective_fps,
            output_dir=export_dir,
            flush_interval=args.flush_interval,
            enable_csv=enable_csv,
            enable_sql=enable_sql,
        )
        homography_log = (
            None
            if args.no_homography_log
            else HomographyLogWriter(
                os.path.join(export_dir, config.EXPORT_HOMOGRAPHY_LOG_FILENAME)
            )
        )

        try:
            def process_frame(frame_idx, frame, raw_detections):
                # 1) Kamera hareketini (pan/tilt/zoom) ve sahne kesmesini tahmin et -- Adım 5 / Phase A2
                if hybrid_calibrator is not None:
                    motion_matrix = hybrid_calibrator.process_frame(
                        frame_idx, frame, raw_detections
                    )
                elif frame_idx >= cal_start_frame:
                    motion_matrix = motion_tracker.update(frame, raw_detections)
                else:
                    motion_matrix = None

                # Sahne kesmesi tespit edildiyse aktif oyuncu/top izlerini sıfırla
                scene_cut = bool(getattr(motion_tracker, "scene_cut_detected", False))
                if scene_cut:
                    if hasattr(player_tracker, "on_scene_cut"):
                        player_tracker.on_scene_cut()
                    if hasattr(ball_tracker, "on_scene_cut"):
                        ball_tracker.on_scene_cut()

                # 2) Oyuncu/hakem/kaleci tespitlerine kalıcı track_id ata -- Adım 3
                if config.TRACKER_CAMERA_COMPENSATION:
                    player_tracker.apply_camera_motion(motion_tracker.last_step_matrix)
                tracked_players = player_tracker.update(raw_detections, frame)

                # 3) Topu sönümlenen hızlı tekil takipçiyle izle -- Adım 3
                #    Saha dışına düşen sahte top adayları (ör. kale arkası işaret) takipçiye girmez
                ball_inputs = (
                    transformer.drop_off_pitch_balls(raw_detections, camera_motion_matrix=motion_matrix)
                    if motion_matrix is not None
                    else raw_detections
                )
                tracked_ball = ball_tracker.update(ball_inputs, frame_shape=frame.shape)

                # 4) Oyuncu + top listelerini birleştir
                all_tracked = tracked_players.copy()
                if tracked_ball is not None:
                    all_tracked.append(tracked_ball)

                # 5) Piksel koordinatlarını saha (metre) koordinatlarına çevir -- Adım 5
                #    (takım atamasından ÖNCE: kaleci eşleştirmesi saha metresini kullanır)
                if motion_matrix is not None:
                    all_tracked = transformer.add_pitch_coordinates(
                        all_tracked, camera_motion_matrix=motion_matrix
                    )
                else:
                    for det in all_tracked:
                        det["pitch_x"], det["pitch_y"], det["on_pitch"] = None, None, None

                # 6) Forma rengine göre Takım A / Takım B / Hakem / Kaleci ata -- Adım 4
                team_classifier.frame_idx = frame_idx
                team_classifier.assign_teams(tracked_players, frame)
                if crop_collector is not None:
                    crop_collector.add(frame_idx, tracked_players, frame)

                # A2-2: bu karede kullanılan efektif tabloyu ve kalibrasyon kararını kaydet
                if homography_log is not None:
                    effective_h = (
                        HybridPitchCalibrator._normalize_matrix(
                            transformer.homography_matrix @ motion_matrix
                        )
                        if motion_matrix is not None and transformer.is_calibrated
                        else None
                    )
                    if hybrid_calibrator is not None:
                        log_info = hybrid_calibrator.frame_info
                    else:
                        log_info = {"source": "manual" if effective_h is not None else "none"}
                    homography_log.write(frame_idx, log_info, effective_h)

                # A2-3: kalibrasyon sıçrama karesi -> mesafe/hız hesabında segment bölünür
                calib_reset = bool(
                    hybrid_calibrator is not None
                    and hybrid_calibrator.frame_info.get("calib_reset")
                )
                if hybrid_calibrator is not None:
                    bdx = float(hybrid_calibrator.frame_info.get("blend_dx_m") or 0.0)
                    bdy = float(hybrid_calibrator.frame_info.get("blend_dy_m") or 0.0)
                    if (abs(bdx) > 1e-9 or abs(bdy) > 1e-9) and hasattr(exporter, "set_frame_blend_shift"):
                        exporter.set_frame_blend_shift(frame_idx, bdx, bdy)
                for det in all_tracked:
                    det["calib_reset"] = calib_reset

                # Top yolu seçimi: adayları saha metresiyle birlikte biriktir (yol maç bitince seçilir)
                if ball_collector is not None:
                    cand_dets = [dict(c) for c in getattr(raw_detections, "ball_candidates", [])]
                    if motion_matrix is not None and cand_dets:
                        transformer.add_pitch_coordinates(cand_dets, camera_motion_matrix=motion_matrix)
                    ball_collector.add_frame(frame_idx, cand_dets, is_break=calib_reset or scene_cut)

                # 7) Bu karenin tüm verisini dışa aktarım için biriktir / akıt -- Adım 6
                exporter.append_frame_data(frame_idx, all_tracked)

                # 8) Çıktı videosu aktifse kare üzerine çiz ve yaz
                draw_map = bool(show_minimap and transformer.is_calibrated and motion_matrix is not None)
                if annot_spool is not None:
                    annot_spool.add(frame_idx, [d for d in all_tracked if d is not tracked_ball],
                                    len(tracked_players), draw_map)
                elif getattr(vp, "has_writer", output_video_path is not None):
                    vp.write_frame(annotate_frame(
                        vp, frame, all_tracked, frame_idx, len(tracked_players), bool(tracked_ball),
                        transformer if draw_map else None))

            for f_idx, f, raw_detections in iter_frame_detections(
                vp.read_frames(), detector, batch_size, max_frames=args.max_frames
            ):
                process_frame(f_idx, f, raw_detections)

            # --- Video döngüsü bitti: Adım 6 dışa aktarım ---
            print("\n" + "=" * 60)
            print("VERİ DIŞA AKTARIMI (Adım 6)")
            print("=" * 60)
            final_teams = team_classifier.recluster_teams() if recluster_on else {}
            exporter.postprocess(team_map={**team_classifier.get_team_map(), **final_teams})
            if final_teams:
                exporter.relabel_teams(final_teams, team_classifier.track_splits)
            csv_out_path = exporter.export_to_csv() if enable_csv else None
            sql_out_path = exporter.export_to_sql() if enable_sql else None
            if ball_collector is not None and (csv_out_path or sql_out_path):
                ball_collector.save(export_dir)
            ptz = None
            if ptz_on:  # aday kaydından sonra, top yolu seçiminden önce: sonraki adımlar yeni konumu okur
                from modules.ptz_pitch import apply_ptz_export_dir

                if homography_log is not None:
                    homography_log.close()
                ptz = apply_ptz_export_dir(
                    export_dir, getattr(args, "ptz_keypoints_json", None), fps=effective_fps,
                    image_size=(vp.frame_width, vp.frame_height), frame_step=frame_step,
                )
                if ptz is not None:
                    ptz.reposition(exporter.records)
                    exporter.clear_frame_blend_shifts()
            relabels = {}
            if crop_collector is not None:  # yeni saha konumundan sonra, takım okuyan adımlardan önce
                from modules.team_relabeler import apply_labels, relabel_export

                relabels = relabel_export(crop_collector, exporter, csv_out_path, sql_out_path,
                                          team_classifier.track_splits if recluster_on else {})
            if ball_collector is not None and (csv_out_path or sql_out_path):
                from modules.ball_path import apply_ball_path_export_dir

                bp_sum = apply_ball_path_export_dir(export_dir)
                if bp_sum:
                    print(
                        f"[Top Yolu] {bp_sum['n_selected']} seçilen aday + {bp_sum['n_interpolated']} doldurulan | "
                        f"top satırı: {bp_sum['old_ball_rows']} -> {bp_sum['new_ball_rows']}"
                    )
            if ball_model_run is not None:
                ball_model_run.write_summary(export_dir)
            if annot_spool is not None:
                from modules.deferred_video import final_ball_detections, render_final_video

                has_export = bool(csv_out_path or sql_out_path)
                if not has_export:
                    print("[Top Yolu] UYARI: Dışa aktarım yok; videoda top çizilmeyecek.")
                balls = final_ball_detections(export_dir) if has_export else {}
                print("[Video] Çıktı videosu nihai top yoluyla yazılıyor...")
                with VideoProcessor(args.input, output_video_path, **vp_kwargs) as out_vp:
                    splits = team_classifier.track_splits if recluster_on else {}
                    spool = ((f, relabel_players(split_track_ids(d, splits, f), final_teams), n, m)
                             for f, d, n, m in annot_spool)
                    if ptz is not None:  # minimap yeni konumu göstersin
                        spool = ((f, ptz.reposition(d, f), n, m) for f, d, n, m in spool)
                    if relabels:
                        spool = ((f, apply_labels(d, f, relabels), n, m) for f, d, n, m in spool)
                    render_final_video(out_vp, spool, balls, transformer)
            stitch_on = config.TRACK_STITCH_ENABLED if args.track_stitch is None else args.track_stitch
            if stitch_on and (csv_out_path or sql_out_path):
                from modules.track_stitcher import stitch_export_dir

                stitch_sum = stitch_export_dir(export_dir)
                if stitch_sum:
                    print(
                        f"[İz Birleştirme] {stitch_sum['n_links']} bağ | iz: "
                        f"{stitch_sum['before']['tracks']} -> {stitch_sum['after']['tracks']} | "
                        f"ortanca ömür: {stitch_sum['before']['median_life_sec']} -> "
                        f"{stitch_sum['after']['median_life_sec']} sn"
                    )
            exporter.export_distance_summary()

            if homography_log is not None:
                homography_log.close()
                print(f"[Kalibrasyon] Kare bazında kalibrasyon kaydı: {homography_log.path}")
            if hybrid_calibrator is not None:
                cal_summary = hybrid_calibrator.summary()
                if pitch_run is not None:
                    cal_summary["pitch_model"] = pitch_run.summary(cal_summary["stats"])
                cal_summary_path = os.path.join(
                    export_dir, config.EXPORT_CALIBRATION_SUMMARY_FILENAME
                )
                with open(cal_summary_path, "w", encoding="utf-8") as fh:
                    json.dump(cal_summary, fh, ensure_ascii=False, indent=2)
                print(
                    f"[Kalibrasyon] Görüntü profili: {cal_summary['profile']} "
                    f"({cal_summary['profile_reason']}) | özet: {cal_summary_path}"
                )

            try:
                from modules.model_manifest import inspect_model_file, resolve_pitch_model_path, write_model_manifest

                manifest_path = write_model_manifest(
                    export_dir=export_dir,
                    detector_path=getattr(detector, "model_path", config.YOLO_MODEL_PATH),
                    pitch_model_path=(pitch_run and pitch_run.weights_path) or resolve_pitch_model_path(pitch_keypoint_source),
                    pitch_used=hybrid_calibrator is not None,
                    extra={
                        "tracker": args.tracker,
                        "fps": round(float(effective_fps), 3),
                        "source_fps": round(float(source_fps), 3),
                        "frame_step": frame_step,
                        "pitch_keypoint_source": pitch_keypoint_source,
                        **(
                            {
                                "player_detector": {
                                    **inspect_model_file(detector.player_model_path),
                                    "confidence": detector.player_confidence,
                                }
                            }
                            if use_rfdetr_players
                            else {}
                        ),
                        **(
                            {"ball_detector": inspect_model_file(ball_model_run.weights_path)}
                            if ball_model_run is not None and not ball_model_run.error
                            else {}
                        ),
                        **(
                            {"pitch_keypoints_json": os.path.basename(pitch_keypoints_json)}
                            if pitch_keypoint_source == "rfdetr_json" and pitch_keypoints_json
                            else {}
                        ),
                    },
                )
                print(f"[Manifest] Model parmak izi kaydedildi: {manifest_path}")
            except Exception as exc:
                print(f"[Manifest] UYARI: model_manifest.json yazılamadı: {exc}")

            # Adım 7 ve Adım 8 için veri kaynağını seç (SQLite -> CSV -> bellek)
            def _load_match_analyzer() -> MatchAnalyzer:
                if sql_out_path and os.path.isfile(sql_out_path):
                    return MatchAnalyzer.from_sql(sql_out_path, fps=effective_fps)
                if csv_out_path and os.path.isfile(csv_out_path):
                    return MatchAnalyzer.from_csv(csv_out_path, fps=effective_fps)
                return MatchAnalyzer(exporter.to_dataframe(), fps=effective_fps)

            def _load_ml_analyzer(analytics_sum) -> MLAnalyzer:
                blend_map = getattr(exporter, "_frame_blend_shifts", None) or None
                if sql_out_path and os.path.isfile(sql_out_path):
                    return MLAnalyzer.from_sql(
                        sql_out_path, fps=effective_fps, analytics_summary=analytics_sum,
                        blend_shifts=blend_map,
                    )
                if csv_out_path and os.path.isfile(csv_out_path):
                    return MLAnalyzer.from_csv(
                        csv_out_path, fps=effective_fps, analytics_summary=analytics_sum,
                        blend_shifts=blend_map,
                    )
                return MLAnalyzer(
                    exporter.to_dataframe(), fps=effective_fps, analytics_summary=analytics_sum,
                    blend_shifts=blend_map,
                )

            analytics_summary = None
            _cal_notice_printed = False
            if config.GENERATE_ANALYTICS_REPORT and not args.no_analytics:
                print("\n" + "=" * 60)
                print("TAKTİK ANALİZ VE ISI HARİTASI (Adım 7)")
                print("=" * 60)
                analyzer = _load_match_analyzer()
                analytics_summary = analyzer.export_all(
                    output_dir=export_dir,
                    **({"team_separation": team_classifier.team_separation} if recluster_on else {}),
                )
                if analytics_summary.get("calibration_notice"):
                    _cal_notice_printed = True
                poss = analytics_summary["possession"]
                passes = analytics_summary["passes"]
                print(
                    f"Topa Sahip Olma ({poss['mode']}) -> "
                    f"Team A: %{poss['team_a_pct']} | Team B: %{poss['team_b_pct']}"
                )
                print(
                    f"Pas Özeti -> Tamamlanan: {passes['total_completed_passes']} | "
                    f"Top Kaybı: {passes['total_turnovers']}"
                )

            if config.GENERATE_ML_REPORT and not args.no_ml:
                print("\n" + "=" * 60)
                print("TAKTİK VE SCOUTING ML MOTORU (Adım 8)")
                print("=" * 60)
                ml_out_dir = os.path.join(export_dir, "ml_reports")
                ml_analyzer = _load_ml_analyzer(analytics_summary)
                ml_summary = ml_analyzer.export_all(
                    output_dir=ml_out_dir,
                    suppress_calibration_notice=_cal_notice_printed,
                )
                xp = ml_summary.get("xp_modeling", {})
                xt = ml_summary.get("xt_analysis", {})
                if xp.get("synthetic_fallback_used") or xt.get("synthetic_fallback_used"):
                    print(f"UYARI: {MLAnalyzer._SYNTHETIC_WARNING_TR}")
                models_list = xp.get("models") or []
                best_m = next((m for m in models_list if m["model_name"] == xp.get("selected_model")), None)
                cl = ml_summary.get("player_clustering", {})
                tp = ml_summary.get("tempo_and_anomalies", {})
                if xp.get("status") == "ok" and best_m is not None:
                    print(
                        f"xP Model ({xp['selected_model']}) -> ROC-AUC: {best_m['test']['roc_auc']} | "
                        f"PR-AUC: {best_m['test']['pr_auc']} | Brier: {best_m['test']['brier_score']}"
                    )
                elif xp.get("status") == "insufficient_data":
                    req_n = xp.get("required", config.ML_MIN_SUPERVISED_EVENTS)
                    print(
                        f"xP hesaplanamadı: yeterli gerçek pas yok "
                        f"({xp.get('real_events', 0)}/{req_n})"
                    )
                elif xp.get("status") == "requires_calibration":
                    print("xP Model -> Saha kalibrasyonu gerekli.")
                if cl.get("status", "ok") == "ok":
                    print(
                        f"Rol Kümeleme -> Oyuncu: {cl['eligible_players']} | "
                        f"Optimal k: {cl['optimal_k']} | Silhouette: {cl['best_silhouette']}"
                    )
                else:
                    print("Rol Kümeleme -> Saha kalibrasyonu gerekli.")
                if tp.get("status", "ok") == "ok":
                    print(
                        f"Tempo & Anomali -> Tempo Düşüşü: {tp['tempo_drop_count']} | "
                        f"Yorgunluk: {tp['fatigue_players_count']} | Anomali: {tp['total_anomalies']}"
                    )
                else:
                    print("Tempo & Anomali -> Saha kalibrasyonu gerekli.")

            key_moments_on = getattr(args, "key_moments", None)
            if config.KEY_MOMENTS_ENABLED if key_moments_on is None else key_moments_on:
                from modules.key_moments.runner import run_key_moments

                run_key_moments(
                    args.input, export_dir,
                    getattr(args, "ptz_keypoints_json", None) or getattr(args, "pitch_keypoints_json", None),
                    getattr(args, "second_half_start", None),
                )

            if analytics_summary is not None:
                try:
                    from modules.formation_phases import write_formation_phases

                    write_formation_phases(export_dir)
                except Exception as exc:
                    print(f"[Rapor] UYARI: Diziliş özeti üretilemedi, rapor onsuz hazırlanacak: {exc}")
                try:
                    from modules.zone_stats import write_zone_summary

                    write_zone_summary(export_dir)
                except Exception as exc:
                    print(f"[Rapor] UYARI: Bölge özeti üretilemedi, rapor onsuz hazırlanacak: {exc}")
                try:
                    from modules.report.builder import build_match_report

                    report_path = build_match_report(export_dir)
                    print(f"[Rapor] Etkileşimli maç raporu oluşturuldu: {report_path}")
                except Exception as exc:
                    print(f"[Rapor] UYARI: Etkileşimli rapor üretilemedi: {exc}")
        finally:
            if annot_spool is not None:
                annot_spool.close()
            if homography_log is not None:
                homography_log.close()
            if hasattr(exporter, "close"):
                exporter.close()

    print("\nİşlem tamamlandı!")
    if pitch_run is not None:
        pitch_run.print_summary(hybrid_calibrator.stats if hybrid_calibrator is not None else None)
    if output_video_path:
        print(f"Çıktı videosu şurada: {output_video_path}")
    print(f"Dışa aktarılan veriler şurada: {export_dir}")


if __name__ == "__main__":
    main()
