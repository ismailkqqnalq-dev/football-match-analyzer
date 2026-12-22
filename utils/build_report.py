"""
build_report.py
---------------
Videoyu yeniden işlemeden, mevcut çıktı klasöründeki `match_analytics_summary.json`
(ve varsa `ml_reports/ml_analysis_summary.json` ile `manual_events.csv`) dosyalarından
etkileşimli `match_report.html` raporunu anında üretir.

Kullanım:
    python utils/build_report.py --run-dir data/exports
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import config  # noqa: E402
from modules.report.builder import build_match_report  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Mevcut analiz çıktılarından kendi kendine yeten match_report.html üretir."
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        default=config.EXPORT_DIR,
        help="Analiz çıktı klasörü (match_analytics_summary.json içeren)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Hedef HTML dosya yolu (varsayılan: <run-dir>/match_report.html)",
    )
    parser.add_argument(
        "--tv-dir",
        type=str,
        default=None,
        help="utils/tv_pass_analysis.py çıktı klasörü (varsayılan: <run-dir>/tv_passes, yoksa bölüm gösterilmez)",
    )
    return parser.parse_args(argv)


def main(argv=None) -> str:
    args = parse_args(argv)
    for mod_name, func_name, title in (
        ("modules.formation_phases", "write_formation_phases", "Diziliş"),
        ("modules.zone_stats", "write_zone_summary", "Bölge"),
    ):
        try:
            module = __import__(mod_name, fromlist=[func_name])
            getattr(module, func_name)(args.run_dir)
        except Exception as exc:
            print(f"[Rapor] UYARI: {title} özeti üretilemedi, rapor onsuz hazırlanacak: {exc}")
    out_path = build_match_report(run_dir=args.run_dir, output_path=args.output, tv_dir=args.tv_dir)
    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"[Rapor] Etkileşimli maç raporu oluşturuldu: {out_path} ({size_kb:.1f} KB)")
    return out_path


if __name__ == "__main__":
    main()
