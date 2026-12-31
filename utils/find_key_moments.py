"""
find_key_moments.py
-------------------
Bitmiş bir maç çıktısından golleri ve önemli anları bulur, kısa klipler keser ve raporu yeniler.

Örnek:
    python utils/find_key_moments.py --video mac.mp4 --export-dir data/exports --second-half-start 48:30
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import config  # noqa: E402
from modules.key_moments.runner import parse_clock, run_key_moments  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Maçın gol ve önemli anlarını bulup kısa klipler keser.")
    parser.add_argument("--video", required=True, help="Maç videosu")
    parser.add_argument("--export-dir", required=True, help="main.py çıktı klasörü")
    parser.add_argument("--keypoints-json", default=None, help="RF-DETR saha noktaları (varsayılan: çıktı klasöründeki)")
    parser.add_argument("--second-half-start", type=parse_clock, default=None,
                        help="İkinci yarının videoda başladığı an (dk:sn); verilmezse kaydın ortası sayılır")
    parser.add_argument("--per-10min", type=float, default=None,
                        help=f"10 dakikaya düşen klip sayısı (varsayılan: {config.KEY_MOMENTS_PER_10MIN})")
    parser.add_argument("--no-clips", action="store_true", help="Yalnız listeyi yaz, video kesme")
    args = parser.parse_args(argv)
    result = run_key_moments(args.video, args.export_dir, args.keypoints_json, args.second_half_start,
                             args.per_10min, clips=not args.no_clips)
    if result is None:
        return 1
    if os.path.isfile(os.path.join(args.export_dir, config.EXPORT_ANALYTICS_SUMMARY_FILENAME)):
        from modules.report.builder import build_match_report

        print(f"[Rapor] Yenilendi: {build_match_report(args.export_dir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
