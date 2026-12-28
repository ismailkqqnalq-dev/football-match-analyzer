"""
export_clips.py
---------------
Pas/pres olayları için maç videosundan kısa klipler (5 sn önce – 5 sn sonra)
veya tek bir Toplantı Klibi (MP4 playlist) üretir.

Örnekler:
    # HTML raporundan indirilen toplantı listesiyle:
    python utils/export_clips.py --video mac.mp4 --playlist meeting_playlist.json --output toplanti.mp4

    # Özet JSON üzerinden doğrudan filtreleyerek:
    python utils/export_clips.py --video mac.mp4 --summary data/exports/match_analytics_summary.json --kind passes --event-type turnover --limit 10 --output top_kayiplari.mp4

    # İsteğe bağlı taktik çizimle (verilmezse çizim yok):
    python utils/export_clips.py --video mac.mp4 --playlist meeting_playlist.json --output toplanti.mp4 --draw all --tracking data/exports/tracking_data.csv
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import config  # noqa: E402
from modules.report.clip_exporter import (  # noqa: E402
    export_playlist_video,
    extract_event_clip,
    filter_events_from_summary,
    load_playlist_json,
)
from modules.report.tactical_overlay import (  # noqa: E402
    SHAPE_TEAMS, TEAMS, TacticalOverlay, parse_draw_items,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Maç videosundan olay klipleri ve toplantı videosu (MP4) keser."
    )
    parser.add_argument("--video", required=True, help="Kaynak maç videosu (.mp4)")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--playlist", help="HTML raporundan indirilen meeting_playlist.json")
    src.add_argument("--summary", help="match_analytics_summary.json dosya yolu")
    parser.add_argument("--kind", choices=("passes", "pressing", "all"), default="passes")
    parser.add_argument("--team", default=None, help="Takım filtresi ('Team A' veya 'Team B')")
    parser.add_argument(
        "--event-type",
        default=None,
        help="Olay türü (completed_pass, turnover, won, lost, counterpress)",
    )
    parser.add_argument("--min-sec", type=float, default=None, help="En erken zaman (sn)")
    parser.add_argument("--max-sec", type=float, default=None, help="En geç zaman (sn)")
    parser.add_argument("--limit", type=int, default=None, help="En fazla klip sayısı")
    parser.add_argument("--pre-sec", type=float, default=config.CLIP_PRE_SEC, help="Olay öncesi pay (sn)")
    parser.add_argument("--post-sec", type=float, default=config.CLIP_POST_SEC, help="Olay sonrası pay (sn)")
    parser.add_argument("--output", default=None, help="Birleşik toplantı klibi MP4 yolu")
    parser.add_argument("--split-dir", default=None, help="Her olayı ayrı MP4 olarak yazılacak klasör")
    parser.add_argument("--no-banner", action="store_true", help="Üst sol olay başlığını kapat")
    parser.add_argument(
        "--draw",
        default=None,
        help=(
            "Klip üstüne taktik çizim: rings,line,ball,shape,marking,triangles,formation (virgülle) "
            "veya paket: defense, attack, all. Verilmezse çizim yapılmaz."
        ),
    )
    parser.add_argument("--tracking", default=None, help="tracking_data.csv yolu (--draw için zorunlu)")
    parser.add_argument(
        "--defending-team",
        choices=TEAMS,
        default=None,
        help="Savunan takım; verilmezse klip bazında otomatik bulunur",
    )
    parser.add_argument(
        "--shape-team",
        choices=SHAPE_TEAMS,
        default="defending",
        help="Hatları (shape) çizilecek takım: savunan (varsayılan) veya top kendisindeki",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not args.output and not args.split_dir:
        raise SystemExit("En az bir çıktı belirtin: --output <toplanti.mp4> veya --split-dir <klasor>")

    overlay = None
    if args.draw is not None:
        if not args.tracking:
            raise SystemExit("--draw için takip verisi gerekir: --tracking <tracking_data.csv> ekleyin.")
        try:
            overlay = TacticalOverlay(
                args.tracking, parse_draw_items(args.draw), args.defending_team, args.shape_team
            )
        except ValueError as exc:
            raise SystemExit(str(exc))

    if args.playlist:
        events = load_playlist_json(args.playlist)
        preserve_order = True
    else:
        events = filter_events_from_summary(
            summary_path=args.summary,
            kind=args.kind,
            team=args.team,
            event_type=args.event_type,
            min_time_sec=args.min_sec,
            max_time_sec=args.max_sec,
            limit=args.limit,
        )
        preserve_order = False

    if not events:
        print("[Klip] Seçilen filtrelere uyan olay bulunamadı.")
        return {"clip_count": 0}

    draw_banner = not args.no_banner
    result = {}

    if args.output:
        res = export_playlist_video(
            video_path=args.video,
            events=events,
            output_path=args.output,
            pre_sec=args.pre_sec,
            post_sec=args.post_sec,
            draw_banner=draw_banner,
            preserve_order=preserve_order,
            overlay=overlay,
        )
        print(
            f"[Klip] Toplantı videosu oluşturuldu: {res['output_path']} "
            f"({res['clip_count']} klip, {res['duration_sec']} sn)"
        )
        for w in res.get("warnings") or []:
            print(f"[Klip] Uyarı: {w}")
        result["playlist"] = res

    if args.split_dir:
        os.makedirs(args.split_dir, exist_ok=True)
        split_paths = []
        for idx, ev in enumerate(events, start=1):
            c_path = os.path.join(args.split_dir, f"clip_{idx:03d}.mp4")
            info = extract_event_clip(
                video_path=args.video,
                event=ev,
                output_path=c_path,
                pre_sec=args.pre_sec,
                post_sec=args.post_sec,
                draw_banner=draw_banner,
                overlay=overlay,
            )
            if info.get("skipped"):
                print(f"[Klip] Atlandı (#{idx}): {info.get('warning')}")
                continue
            for w in info.get("warnings") or []:
                print(f"[Klip] Uyarı (#{idx}): {w}")
            split_paths.append(info["output_path"])
        print(f"[Klip] {len(split_paths)} ayrı klip yazıldı: {args.split_dir}")
        result["split_clips"] = split_paths

    return result


if __name__ == "__main__":
    main()
