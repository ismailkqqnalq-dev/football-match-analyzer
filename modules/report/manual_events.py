"""
manual_events.py
----------------
Videodan güvenilir çıkmayan maç olaylarının (`goal`, `shot`, `shot_on_target`,
`yellow_card`, `red_card`, `foul`, `corner`, `offside`) `manual_events.csv`
dosyasından okunması, doğrulanması, yazılması ve özetlenmesi.
"""

import csv
import math
import os
import warnings
from typing import Any, Dict, List, Tuple

MANUAL_EVENT_COLUMNS: Tuple[str, ...] = (
    "time_sec",
    "event_type",
    "team",
    "track_id",
    "player_name",
    "note",
)

ALLOWED_MANUAL_EVENT_TYPES: Tuple[str, ...] = (
    "goal",
    "shot",
    "shot_on_target",
    "yellow_card",
    "red_card",
    "foul",
    "corner",
    "offside",
)
_ALLOWED_EVENT_SET = frozenset(ALLOWED_MANUAL_EVENT_TYPES)

_TEAM_ALIASES: Dict[str, str] = {
    "team a": "Team A",
    "takım a": "Team A",
    "takim a": "Team A",
    "a": "Team A",
    "team b": "Team B",
    "takım b": "Team B",
    "takim b": "Team B",
    "b": "Team B",
}


def _normalize_team(raw: Any) -> str:
    if raw is None:
        return ""
    return _TEAM_ALIASES.get(str(raw).strip().lower(), "")


def _parse_time_sec(raw: Any) -> float:
    """'12.5', '12,5', 'm:ss' ve 'mm:ss' (ya da h:mm:ss) biçimlerini saniyeye çevirir; hatada nan."""
    text = str(raw if raw is not None else "").strip()
    try:
        if ":" in text:
            parts = text.split(":")
            if len(parts) not in (2, 3):
                return float("nan")
            nums = [float(p.strip().replace(",", ".")) for p in parts]
            if any(n < 0 or not math.isfinite(n) for n in nums):
                return float("nan")
            total = 0.0
            for n in nums:
                total = total * 60.0 + n
            return total
        return float(text.replace(",", "."))
    except (TypeError, ValueError):
        return float("nan")


def _normalize_event_type(raw: Any) -> str:
    text = str(raw if raw is not None else "").strip().lower()
    if text in _ALLOWED_EVENT_SET:
        return text
    candidate = "_".join(text.replace("-", " ").split())
    return candidate if candidate in _ALLOWED_EVENT_SET else text


def _csv_safe(value: Any) -> str:
    """CSV formül enjeksiyonuna karşı: = + - @ ile başlayan hücrenin başına ' ekler."""
    text = "" if value is None else str(value)
    if text and text[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + text
    return text


def _csv_unsafe(value: Any) -> str:
    """_csv_safe'in tersi: yazarken eklenen koruma tırnağını okurken geri alır."""
    text = "" if value is None else str(value)
    if len(text) >= 2 and text[0] == "'" and text[1] in ("=", "+", "-", "@", "\t", "\r"):
        return text[1:]
    return text


def read_manual_events_csv(csv_path: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    `manual_events.csv` dosyasını okur; geçersiz satırları uyararak atlar ve
    `(geçerli_olaylar, uyarılar)` ikilisini döndürür.
    """
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Elle olay dosyası bulunamadı: {csv_path}")

    events: List[Dict[str, Any]] = []
    warn_list: List[str] = []

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            return [], []

        clean_fields = {f.strip() for f in reader.fieldnames if f}
        required = {"time_sec", "event_type", "team"}
        missing = sorted(required - clean_fields)
        if missing:
            msg = f"manual_events.csv zorunlu sütunları eksik: {', '.join(missing)}"
            warnings.warn(msg, UserWarning, stacklevel=2)
            return [], [msg]

        for row_num, raw_row in enumerate(reader, start=2):
            row = {(k.strip() if k else ""): (v.strip() if isinstance(v, str) else "") for k, v in raw_row.items()}
            if not any(row.values()):
                continue

            raw_time = row.get("time_sec", "")
            t_sec = _parse_time_sec(raw_time)
            if not math.isfinite(t_sec) or t_sec < 0.0:
                msg = f"Satır {row_num} atlandı: geçersiz time_sec ('{raw_time}')."
                warnings.warn(msg, UserWarning, stacklevel=2)
                warn_list.append(msg)
                continue

            ev_type = _normalize_event_type(row.get("event_type", ""))
            if ev_type not in _ALLOWED_EVENT_SET:
                msg = f"Satır {row_num} atlandı: geçersiz event_type ('{ev_type}')."
                warnings.warn(msg, UserWarning, stacklevel=2)
                warn_list.append(msg)
                continue

            team = _normalize_team(row.get("team", ""))
            if team not in ("Team A", "Team B"):
                msg = f"Satır {row_num} atlandı: geçersiz takım ('{row.get('team', '')}')."
                warnings.warn(msg, UserWarning, stacklevel=2)
                warn_list.append(msg)
                continue

            events.append({
                "time_sec": round(t_sec, 2),
                "event_type": ev_type,
                "team": team,
                "track_id": _csv_unsafe(row.get("track_id", "")),
                "player_name": _csv_unsafe(row.get("player_name", "")),
                "note": _csv_unsafe(row.get("note", "")),
            })

    events.sort(key=lambda e: e["time_sec"])
    return events, warn_list


def write_manual_events_csv(csv_path: str, events: List[Dict[str, Any]]) -> str:
    """Elle girilen olay listesini `manual_events.csv` biçiminde diske yazar."""
    parent = os.path.dirname(os.path.abspath(csv_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(MANUAL_EVENT_COLUMNS), lineterminator="\n")
        writer.writeheader()
        for ev in events:
            writer.writerow({
                "time_sec": ev.get("time_sec", ""),
                "event_type": _csv_safe(str(ev.get("event_type", "")).strip().lower()),
                "team": _csv_safe(ev.get("team", "")),
                "track_id": _csv_safe(ev.get("track_id")),
                "player_name": _csv_safe(ev.get("player_name")),
                "note": _csv_safe(ev.get("note")),
            })
    return csv_path


def summarize_manual_events(events: List[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
    """Olay türü ve takım bazında toplam sayıları özetler."""
    summary: Dict[str, Dict[str, int]] = {}
    for ev in events:
        et = str(ev.get("event_type", "")).strip().lower()
        tm = _normalize_team(ev.get("team", ""))
        if et not in _ALLOWED_EVENT_SET or tm not in ("Team A", "Team B"):
            continue
        bucket = summary.setdefault(et, {"Team A": 0, "Team B": 0})
        bucket[tm] += 1
    return summary
