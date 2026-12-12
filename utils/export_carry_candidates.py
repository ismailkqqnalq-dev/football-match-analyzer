"""
export_carry_candidates.py
--------------------------
Top taşıma (ball carry — yaklaşık) insan doğrulaması için aday listesi aracı.

Bir analiz klasöründeki (`--run-dir`) `tracking_data.csv` dosyasını SALT OKUNUR okur,
`MatchAnalyzer.compute_ball_carries` ile taşımaları üretir ve etiketleme için şunları
tek bir CSV'de (zaman sırasıyla) toplar:
- en uzun `--top` (varsayılan 10) taşıma,
- en kısa `--top` taşıma,
- kalanlardan rastgele (`--seed` ile tekrarlanabilir) `--top` taşıma.

`human_label` için önerilen değerler: `carry` (gerçek taşıma) / `not_carry` (taşıma değil).

Kullanım:
    python utils/export_carry_candidates.py --run-dir %TEMP%\\ball_fix \\
        --out C:\\football_data\\etiketleme\\2026-12-12\\carry_candidates.csv
"""

import argparse
import os
import random
import sys
from typing import Any, Dict, List, Optional

import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from config import config
from modules.match_analytics import MatchAnalyzer
from utils.export_duel_candidates import _infer_fps, format_time_mmss

CSV_COLUMNS = [
    "time_mmss",
    "start_sec",
    "end_sec",
    "team",
    "track_id",
    "distance_m",
    "progressive",
    "human_label",
    "human_note",
]


def select_carry_candidates(
    events: List[Dict[str, Any]],
    top_n: int = 10,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """En uzun, en kısa ve rastgele `top_n` taşımayı (tekrarsız) seçip zaman sırasıyla döndürür."""
    if not events:
        return []
    by_dist = sorted(
        range(len(events)),
        key=lambda i: (events[i]["distance_m"], events[i]["start_frame"], events[i]["track_id"]),
    )
    chosen: List[int] = list(reversed(by_dist[-top_n:]))
    for i in by_dist[:top_n]:
        if i not in chosen:
            chosen.append(i)
    rest = [i for i in range(len(events)) if i not in chosen]
    rng = random.Random(seed)
    chosen.extend(rng.sample(rest, min(top_n, len(rest))))
    return sorted((events[i] for i in chosen), key=lambda e: (e["start_frame"], e["track_id"]))


def candidates_to_dataframe(selected: List[Dict[str, Any]]) -> pd.DataFrame:
    """Seçilen taşımaları etiketleme CSV şemasına çevirir (`human_*` kolonları boş)."""
    rows = [
        {
            "time_mmss": format_time_mmss(e["start_time_sec"]),
            "start_sec": e["start_time_sec"],
            "end_sec": e["end_time_sec"],
            "team": e["team"],
            "track_id": e["track_id"],
            "distance_m": e["distance_m"],
            "progressive": e["is_progressive"],
            "human_label": "",
            "human_note": "",
        }
        for e in selected
    ]
    return pd.DataFrame(rows, columns=CSV_COLUMNS)


def export_candidates_from_run_dir(
    run_dir: str,
    out_csv: str,
    fps_override: Optional[float] = None,
    top_n: int = 10,
    seed: int = 42,
) -> Dict[str, Any]:
    """Verilen run-dir'den taşıma adaylarını okuyup CSV'ye yazar (girdi salt okunur)."""
    tracking_csv = os.path.join(run_dir, getattr(config, "EXPORT_CSV_FILENAME", "tracking_data.csv"))
    if not os.path.isfile(tracking_csv):
        raise FileNotFoundError(f"tracking_data.csv bulunamadı: {tracking_csv}")

    df = pd.read_csv(tracking_csv)
    fps = _infer_fps(run_dir, df, fps_override=fps_override)

    analyzer = MatchAnalyzer(df, fps=fps)
    timeline_df, _ = analyzer.compute_possession()
    pass_stats = analyzer.detect_passes(timeline_df)
    carries = analyzer.compute_ball_carries(timeline_df, pass_stats=pass_stats)
    events = carries.get("events") or []

    selected = select_carry_candidates(events, top_n=top_n, seed=seed)
    out_df = candidates_to_dataframe(selected)

    out_dir = os.path.dirname(os.path.abspath(out_csv))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    out_df.to_csv(out_csv, index=False, encoding="utf-8")

    return {
        "run_dir": os.path.abspath(run_dir),
        "out_csv": os.path.abspath(out_csv),
        "fps": fps,
        "status": carries.get("status"),
        "total_carries": len(events),
        "rows_written": len(out_df),
        "rejected_jumps": (carries.get("coverage") or {}).get("rejected_jumps"),
    }


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    parser = argparse.ArgumentParser(description="Top taşıma insan etiketleme aday listesi dışa aktarımı")
    parser.add_argument("--run-dir", required=True, help="tracking_data.csv içeren klasör")
    parser.add_argument("--out", required=True, help="Çıktı CSV dosya yolu (ör. carry_candidates.csv)")
    parser.add_argument("--fps", type=float, default=None, help="FPS değeri (yoksa özetten okunur)")
    parser.add_argument("--top", type=int, default=10, help="En uzun / en kısa / rastgele grup boyutu (varsayılan: 10)")
    parser.add_argument("--seed", type=int, default=42, help="Rastgele seçim tohumu (varsayılan: 42)")
    args = parser.parse_args(argv)

    res = export_candidates_from_run_dir(
        run_dir=args.run_dir,
        out_csv=args.out,
        fps_override=args.fps,
        top_n=args.top,
        seed=args.seed,
    )
    print(
        f"Aday listesi yazıldı: {res['out_csv']} "
        f"(satır={res['rows_written']} / toplam taşıma={res['total_carries']}, "
        f"elenen sıçrama={res['rejected_jumps']})"
    )
    return res


if __name__ == "__main__":
    main()
