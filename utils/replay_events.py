"""
Pas / top kaybı hesabını hazır tracking_data.csv üzerinden yeniden koşturur (video ve GPU gerekmez).

    python utils/replay_events.py --run cikti/mac4 --gt mac4_gt.csv [--set AD=DEĞER ...]
    python utils/replay_events.py --run cikti/mac4 --check     # kayıtlı özetle olay olay aynı mı?

--run ve --gt aynı sırayla birden çok kez verilebilir; hiçbir dosyaya yazılmaz.
"""
import argparse
import ast
import json
import os
import sys
from typing import Any, Dict, List, Optional

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import config
from modules.match_analytics import MatchAnalyzer, _to_python_scalar
from utils.validate_events import evaluate_events, load_system_events


def apply_settings(pairs: List[str]) -> None:
    """AD=DEĞER çiftlerini bellekteki config'e yazar; bilinmeyen ad hatadır."""
    for pair in pairs:
        name, sep, raw = pair.partition("=")
        if not sep or not hasattr(config, name):
            raise SystemExit(f"[HATA] config içinde böyle bir ayar yok: {name!r}")
        setattr(config, name, ast.literal_eval(raw))


def load_saved_summary(run_dir: str) -> Dict[str, Any]:
    with open(os.path.join(run_dir, config.EXPORT_ANALYTICS_SUMMARY_FILENAME), encoding="utf-8") as f:
        return json.load(f)


def replay(run_dir: str, fps: float) -> Dict[str, Any]:
    """Kayıtlı takip CSV'sinden pas olaylarını yeniden hesaplar (özetle aynı biçimde)."""
    analyzer = MatchAnalyzer.from_csv(os.path.join(run_dir, "tracking_data.csv"), fps=fps)
    timeline, _ = analyzer.compute_possession()
    return _to_python_scalar({"fps": fps, "passes": analyzer.detect_passes(timeline)})


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Olay hesabını hazır takip CSV'sinden yeniden koşturur")
    ap.add_argument("--run", action="append", required=True, help="tracking_data.csv içeren çıktı klasörü")
    ap.add_argument("--gt", action="append", default=[], help="etiket CSV'si (--run ile aynı sırada)")
    ap.add_argument("--set", action="append", default=[], metavar="AD=DEĞER", help="config ayarı")
    ap.add_argument("--check", action="store_true", help="kayıtlı özetteki olaylarla karşılaştır")
    ap.add_argument("--tolerance", type=float, default=1.0)
    args = ap.parse_args(argv)
    if args.gt and len(args.gt) != len(args.run):
        ap.error("--gt sayısı --run sayısına eşit olmalı")
    apply_settings(args.set)

    failed = False
    for i, run_dir in enumerate(args.run):
        saved = load_saved_summary(run_dir)
        summary = replay(run_dir, float(saved["fps"]))
        parts = [run_dir]
        if args.check:
            same = json.loads(json.dumps(summary["passes"])) == saved["passes"]
            failed |= not same
            parts.append("AYNI" if same else "FARKLI")
        if args.gt:
            by_type = evaluate_events(load_system_events(summary), pd.read_csv(args.gt[i]), args.tolerance)["by_type"]
            for label, key in (("pas", "completed_pass"), ("kayıp", "turnover")):
                r = by_type[key]
                parts.append(f"{label} {r['tp']}/{r['system']} (gerçek {r['ground_truth']})")
        print(" | ".join(parts))
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
