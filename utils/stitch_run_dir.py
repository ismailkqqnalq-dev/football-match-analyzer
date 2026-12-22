"""
stitch_run_dir.py
=================
Hazır bir çıktı klasörünü (tracking_data.csv + .db) KOPYALAR, kopyada iz birleştirmeyi uygular
ve taktik analizleri (MatchAnalyzer.export_all) yeniden üretir. Kaynak klasöre dokunulmaz.
GPU/video gerekmez; "önce / sonra" ölçümü içindir.

Kullanım:
    python utils/stitch_run_dir.py --src $env:TEMP\\gece\\trk_bytetrack --dst $env:TEMP\\gece\\trk_stitch --max-gap 2
"""
import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.match_analytics import MatchAnalyzer  # noqa: E402
from modules.track_stitcher import stitch_export_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="Kaynak çıktı klasörü (değiştirilmez)")
    ap.add_argument("--dst", required=True, help="Kopya klasörü (varsa silinip yeniden oluşturulur)")
    ap.add_argument("--max-gap", type=float, default=None)
    ap.add_argument("--max-speed", type=float, default=None)
    ap.add_argument("--margin", type=float, default=None)
    args = ap.parse_args()

    if os.path.abspath(args.src) == os.path.abspath(args.dst):
        ap.error("--src ve --dst aynı olamaz")
    if os.path.exists(args.dst):
        shutil.rmtree(args.dst)
    shutil.copytree(args.src, args.dst)

    kw = {k: v for k, v in (("max_gap_sec", args.max_gap), ("max_speed_mps", args.max_speed),
                            ("margin_m", args.margin)) if v is not None}
    s = stitch_export_dir(args.dst, **kw)
    print(f"bağ={s['n_links']} iz: {s['before']['tracks']} -> {s['after']['tracks']} "
          f"ortanca ömür: {s['before']['median_life_sec']} -> {s['after']['median_life_sec']} sn")

    fps = None
    p = os.path.join(args.dst, "match_analytics_summary.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            fps = float(json.load(fh).get("fps") or 0) or None
    MatchAnalyzer.from_csv(os.path.join(args.dst, "tracking_data.csv"), fps=fps).export_all(output_dir=args.dst)


if __name__ == "__main__":
    main()
