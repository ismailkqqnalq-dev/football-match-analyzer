"""
builder.py
----------
Tek dosya (self-contained) etkileşimli maç raporu (`match_report.html`) üretir.
İnternet bağlantısı, CDN veya harici kütüphane gerektirmez; şablon içine yalnızca
gerekli olay ve özet verilerini JSON olarak gömer.
"""

import csv
import json
import os
import re
from typing import Any, Dict, List, Optional

from config import config
from modules.advanced_stats import compute_advanced_passing_stats
from modules.match_plan import OUTPUT_NAME as _PLAN_FILENAME, write_match_plan
from modules.report.player_cards import build_player_cards

_TEMPLATE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "template.html")
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_FORMATION_FILENAME = "formation_phases.json"
_ZONE_FILENAME = "zone_summary.json"
TRUST_SUMMARY_FILENAME = "trust_summary.json"


def _strip_urls(obj: Any) -> Any:
    """Rapor JSON'unda yanlışlıkla harici URL kalmasını önler."""
    if isinstance(obj, str):
        return _URL_RE.sub("", obj).strip()
    if isinstance(obj, dict):
        return {str(k): _strip_urls(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_strip_urls(v) for v in obj]
    return obj


def _extract_xt_summary(run_dir: str) -> Optional[Dict[str, Any]]:
    """ml_reports/ml_analysis_summary.json varsa yalnızca temiz xT özetini okur (grid/URL hariç)."""
    ml_path = os.path.join(run_dir, "ml_reports", config.EXPORT_ML_SUMMARY_FILENAME)
    if not os.path.isfile(ml_path):
        return None
    try:
        with open(ml_path, "r", encoding="utf-8") as fh:
            ml_data = json.load(fh)
    except (OSError, ValueError):
        return None

    xt = ml_data.get("xt_analysis")
    if not isinstance(xt, dict) or xt.get("status") != "ok":
        return None

    team_xt = xt.get("team_xt_summary") or {}
    clean_teams: Dict[str, Dict[str, Any]] = {}
    for tname in ("Team A", "Team B"):
        info = team_xt.get(tname)
        if isinstance(info, dict):
            clean_teams[tname] = {
                "events": info.get("events"),
                "total_delta_xT": info.get("total_delta_xT"),
                "mean_delta_xT": info.get("mean_delta_xT"),
                "total_expected_xT": info.get("total_expected_xT"),
            }
    if not clean_teams:
        return None

    return {
        "status": "ok",
        "evaluated_events_count": xt.get("evaluated_events_count"),
        "mean_delta_xT": xt.get("mean_delta_xT"),
        "mean_expected_xT": xt.get("mean_expected_xT"),
        "team_xt_summary": clean_teams,
    }


def _extract_calibration_meta(run_dir: str) -> Dict[str, Any]:
    """calibration_summary.json varsa profil bilgisini okur."""
    cal_path = os.path.join(run_dir, config.EXPORT_CALIBRATION_SUMMARY_FILENAME)
    if not os.path.isfile(cal_path):
        return {}
    try:
        with open(cal_path, "r", encoding="utf-8") as fh:
            cal = json.load(fh)
        return {
            "profile": cal.get("profile"),
            "profile_reason": cal.get("profile_reason"),
            "frames_processed": cal.get("frames_processed"),
        }
    except (OSError, ValueError):
        return {}


def _extract_model_manifest(run_dir: str) -> Optional[Dict[str, Any]]:
    """model_manifest.json varsa dedektör ve saha modeli parmak izi özetini okur."""
    m_path = os.path.join(
        run_dir, getattr(config, "EXPORT_MODEL_MANIFEST_FILENAME", "model_manifest.json")
    )
    if not os.path.isfile(m_path):
        return None
    try:
        with open(m_path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except (OSError, ValueError):
        return None
    models_in = raw.get("models")
    if not isinstance(models_in, dict):
        return None
    out: Dict[str, Any] = {}
    for key in ("detector", "pitch_calibrator"):
        info = models_in.get(key)
        if isinstance(info, dict):
            sha = info.get("sha256")
            out[key] = {
                "filename": info.get("filename"),
                "exists": bool(info.get("exists", False)),
                "size_bytes": info.get("size_bytes"),
                "sha256_short": sha[:12] if isinstance(sha, str) and sha else None,
            }
    return out or None


def _read_tactic_json(run_dir: str, filename: str) -> Optional[Dict[str, Any]]:
    """Taktik JSON'unu okur; dosya yok/bozuk/sözleşme dışıysa None döner (rapor bozulmaz)."""
    path = os.path.join(run_dir, filename)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("status") not in ("ok", "insufficient"):
        return None
    return data


def _extract_tactics(run_dir: str) -> Dict[str, Any]:
    """Diziliş ve bölge özetlerini rapora taşır (yoksa ilgili anahtar None)."""
    return {
        "formation": _read_tactic_json(run_dir, _FORMATION_FILENAME),
        "zones": _read_tactic_json(run_dir, _ZONE_FILENAME),
    }


def _extract_key_moments(run_dir: str) -> Optional[Dict[str, Any]]:
    """Önemli an listesi (modules/key_moments); çalıştırılmadıysa None."""
    return _read_tactic_json(run_dir, os.path.join("key_moments", "key_moments.json"))


def _compact_team_shape(team_shape: Dict[str, Any]) -> Dict[str, Any]:
    """Takım şekli sözlüğünden rapor için gerekli hafif alanları seçer (ham kare listelerini daraltır)."""
    if not isinstance(team_shape, dict):
        return {"status": "unavailable"}
    if team_shape.get("status") != "ok":
        return {"status": team_shape.get("status", "unavailable")}

    teams_in = team_shape.get("teams") or {}
    teams_out: Dict[str, Any] = {}
    for tname in ("Team A", "Team B"):
        tinfo = teams_in.get(tname)
        if not isinstance(tinfo, dict):
            teams_out[tname] = None
            continue
        teams_out[tname] = {
            "coverage": tinfo.get("coverage"),
            "player_count": tinfo.get("player_count"),
            "attack_direction": tinfo.get("attack_direction"),
            "centroid_x": tinfo.get("centroid_x"),
            "centroid_y": tinfo.get("centroid_y"),
            "defensive_line_x": tinfo.get("defensive_line_x"),
            "attacking_line_x": tinfo.get("attacking_line_x"),
            "out_of_possession_defensive_line_m": tinfo.get("out_of_possession_defensive_line_m"),
            "depth": tinfo.get("depth"),
            "width": tinfo.get("width"),
            "compactness_area_m2": tinfo.get("compactness_area_m2"),
        }

    return {
        "status": "ok",
        "mode": team_shape.get("mode"),
        "halves_detected": team_shape.get("halves_detected"),
        "attack_directions": team_shape.get("attack_directions"),
        "teams": teams_out,
    }


def _extract_tv_passes(run_dir: str, tv_dir: Optional[str] = None) -> Dict[str, Any]:
    """`utils/tv_pass_analysis.py` çıktısından görüntü üzeri pas anlarını okur (yaklaşık).

    Klasör yoksa ya da özet okunamazsa ``status="not_available"`` döner; sayı uydurulmaz.
    """
    folder = tv_dir or os.path.join(run_dir, getattr(config, "EXPORT_TV_PASS_DIRNAME", "tv_passes"))
    summary_path = os.path.join(folder, "summary.json")
    moments_path = os.path.join(folder, "pass_moments.csv")
    if not (os.path.isfile(summary_path) and os.path.isfile(moments_path)):
        return {"status": "not_available", "note": "Görüntü üzeri pas analizi çalıştırılmamış."}
    try:
        with open(summary_path, "r", encoding="utf-8") as fh:
            summ = json.load(fh)
        with open(moments_path, "r", encoding="utf-8", newline="") as fh:
            times = [round(float(r["time_sec"]), 2) for r in csv.DictReader(fh)]
    except (OSError, ValueError, KeyError) as exc:
        return {"status": "not_available", "note": f"Görüntü üzeri pas özeti okunamadı: {exc}"}
    fps = float(summ.get("fps") or 0)
    frames = int(summ.get("frames") or 0)
    duration_sec = round(frames / fps, 1) if fps > 0 and frames > 0 else None
    per_min = round(len(times) / (duration_sec / 60.0), 1) if duration_sec else None
    teams_raw = summ.get("team_passes") or None
    team_block = None
    if teams_raw and isinstance(teams_raw.get("teams"), list):
        team_block = {
            "normal_passes": int(teams_raw.get("normal_passes") or 0),
            "scramble_moments": int(teams_raw.get("scramble_moments") or 0),
            "unknown_team": int(teams_raw.get("unknown_team") or 0),
            "teams": [
                {
                    "name": f"Takım {'AB'[k]}",
                    "color_hex": t.get("color_hex"),
                    "passes": int(t.get("passes") or 0),
                    "accurate": int(t.get("accurate") or 0),
                    "inaccurate": int(t.get("inaccurate") or 0),
                }
                for k, t in enumerate(teams_raw["teams"][:2])
            ],
            "note": (
                "Takım forma renginden (topa yakın oyuncular iki renk grubuna ayrılarak) bulunur. "
                "Topun dibinde iki takımdan oyuncu olan anlar karambol sayılır ve pas sayımına girmez. "
                "İsabet: pası atan takım sonraki pası da atıyorsa isabetli; top karambole gidiyorsa karar verilmez. "
                "Doğrulama (ürünün kendi bulduğu pas anları, elle etiket; Rochdale 10 dk + 3 CC BY klip): sayılan "
                "paslarda takım 68/70 doğru; iki an da gerçek pas olduğunda isabet kararı 31/32 doğru. Ancak "
                "isabet kararlarının yaklaşık yarısında anlardan biri yanlış alarm (ör. oyun dururken topa dokunuş); "
                "bu yüzden isabet oranı kaba bir göstergedir. Karambol filtresi etiketli karambollerin 19/29'unu, "
                "normal pasların da 12/78'ini eler."
            ),
        }
    return {
        "status": "ok",
        "approximate": True,
        "team_passes": team_block,
        "pass_moments": len(times),
        "per_minute": per_min,
        "duration_sec": duration_sec,
        "ball_coverage": summ.get("ball_coverage"),
        "times_sec": times,
        "note": (
            "Topun yön değiştirdiği / hızlandığı anlardan (kamera kayması düzeltilerek) bulunan pas anları"
            + ("" if team_block else "; takım ve isabet ayrımı yok") + ". Doğrulama: Rochdale tribün çekimi 10 dk, elle işaretli 95 pasın 69'u "
            "yakalandı, 24 yanlış alarm."
        ),
    }


def build_report_payload(run_dir: str, tv_dir: Optional[str] = None) -> Dict[str, Any]:
    """Dışa aktarım klasöründeki özetlerden rapor JSON payload'ını oluşturur."""
    summary_path = os.path.join(run_dir, config.EXPORT_ANALYTICS_SUMMARY_FILENAME)
    if not os.path.isfile(summary_path):
        raise FileNotFoundError(
            f"Analiz özeti bulunamadı: {summary_path}. Önce MatchAnalyzer çalıştırın."
        )

    with open(summary_path, "r", encoding="utf-8") as fh:
        analytics = json.load(fh)

    fps = float(analytics.get("fps") or 25.0)
    possession = analytics.get("possession") or {}
    total_frames = int(possession.get("total_frames") or 0)
    duration_sec = round(total_frames / fps, 1) if total_frames > 0 and fps > 0 else 0.0

    passes_raw = analytics.get("passes") or {}
    passes_payload = {
        "mode": passes_raw.get("mode"),
        "total_completed_passes": passes_raw.get("total_completed_passes", 0),
        "total_turnovers": passes_raw.get("total_turnovers", 0),
        "team_stats": passes_raw.get("team_stats") or {},
        "events": passes_raw.get("events") or [],
    }

    pressing_raw = analytics.get("pressing")
    if isinstance(pressing_raw, dict):
        pressing_payload = dict(pressing_raw)
        if "player_pressures" in pressing_payload and isinstance(pressing_payload["player_pressures"], list):
            pressing_payload["player_pressures"] = pressing_payload["player_pressures"][:30]
    else:
        pressing_payload = {
            "status": "not_available",
            "note": "Pres verisi üretilmemiş.",
        }

    adv_raw = analytics.get("advanced_passing")
    if isinstance(adv_raw, dict):
        advanced_passing_payload = dict(adv_raw)
        if isinstance(advanced_passing_payload.get("player_stats"), list):
            advanced_passing_payload["player_stats"] = advanced_passing_payload["player_stats"][:30]
    else:
        computed_adv = compute_advanced_passing_stats(
            passes_raw.get("events") or [],
            is_calibrated=bool(analytics.get("is_calibrated", False)),
        )
        advanced_passing_payload = dict(computed_adv)
        if isinstance(advanced_passing_payload.get("player_stats"), list):
            advanced_passing_payload["player_stats"] = advanced_passing_payload["player_stats"][:30]

    duels_raw = analytics.get("ground_duels")
    if isinstance(duels_raw, dict):
        ground_duels_payload = {
            "status": duels_raw.get("status"),
            "note": duels_raw.get("note"),
            "track_id_note": duels_raw.get("track_id_note"),
            "total_duels": duels_raw.get("total_duels"),
            "resolved_duels": duels_raw.get("resolved_duels"),
            "uncertain_duels": duels_raw.get("uncertain_duels"),
            "team_stats": duels_raw.get("team_stats") or {},
        }
    else:
        ground_duels_payload = {
            "status": "not_available",
            "note": "İkili mücadele verisi üretilmemiş.",
        }

    carries_raw = analytics.get("ball_carries")
    if not getattr(config, "CARRY_REPORT_ENABLED", False):
        ball_carries_payload = {
            "status": "disabled",
            "note": "Top taşıma metriği doğrulanana kadar raporda gösterilmiyor.",
        }
    elif isinstance(carries_raw, dict):
        ball_carries_payload = {
            "status": carries_raw.get("status"),
            "approximate": True,
            "note": carries_raw.get("note"),
            "player_id_note": carries_raw.get("player_id_note"),
            "coverage": carries_raw.get("coverage") or {},
            "team_stats": carries_raw.get("team_stats") or {},
            "player_stats": (carries_raw.get("player_stats") or [])[:10],
        }
    else:
        ball_carries_payload = {
            "status": "not_available",
            "note": "Top taşıma verisi üretilmemiş.",
        }

    cal_meta = _extract_calibration_meta(run_dir)

    manual_events_payload: Dict[str, Any] = {
        "events": [],
        "summary": {},
        "warnings": [],
    }
    try:
        from modules.report.manual_events import (  # noqa: WPS433
            read_manual_events_csv,
            summarize_manual_events,
        )

        manual_csv = os.path.join(
            run_dir,
            getattr(config, "EXPORT_MANUAL_EVENTS_FILENAME", "manual_events.csv"),
        )
        if os.path.isfile(manual_csv):
            m_events, m_warnings = read_manual_events_csv(manual_csv)
            manual_events_payload = {
                "events": m_events,
                "summary": summarize_manual_events(m_events),
                "warnings": m_warnings,
            }
    except ImportError:
        pass

    tv_passes = _extract_tv_passes(run_dir, tv_dir)
    cards = build_player_cards(run_dir, analytics)
    if tv_passes["status"] == "ok" and cards["trust"]:
        # pas anları bu modda ayrı yöntemden gelir; sahiplik uyarısı onları kapsamaz
        cards["trust"]["warnings"] = [w for w in cards["trust"]["warnings"] if w["kind"] != "ball"]

    payload: Dict[str, Any] = {
        "meta": {
            "fps": fps,
            "is_calibrated": bool(analytics.get("is_calibrated", False)),
            "pitch_length_m": float(config.PITCH_LENGTH_M),
            "pitch_width_m": float(config.PITCH_WIDTH_M),
            "duration_sec": duration_sec,
            "profile": cal_meta.get("profile"),
            "run_dir_name": os.path.basename(os.path.abspath(run_dir)),
            "models": _extract_model_manifest(run_dir),
        },
        "team_labels": {
            "Team A": "Takım A",
            "Team B": "Takım B",
        },
        # İleride oyuncu adı eşlemesi (track_id -> ad) doğrudan buraya doldurulabilir
        "player_names": {},
        "possession": {
            "mode": possession.get("mode"),
            "total_frames": total_frames,
            "controlled_frames": possession.get("controlled_frames", 0),
            "team_a_frames": possession.get("team_a_frames", 0),
            "team_b_frames": possession.get("team_b_frames", 0),
            "team_a_pct": possession.get("team_a_pct"),
            "team_b_pct": possession.get("team_b_pct"),
        },
        "passes": passes_payload,
        "advanced_passing": advanced_passing_payload,
        "pressing": pressing_payload,
        "ground_duels": ground_duels_payload,
        "ball_carries": ball_carries_payload,
        "team_shape": _compact_team_shape(analytics.get("team_shape") or {}),
        "xt_summary": _extract_xt_summary(run_dir),
        "manual_events": manual_events_payload,
        "tv_passes": tv_passes,
        "tactics": _extract_tactics(run_dir),
        "trust": cards["trust"],
        "player_cards": cards["player_cards"],
        "match_plan": _read_tactic_json(run_dir, _PLAN_FILENAME),
    }
    key_moments = _extract_key_moments(run_dir)
    if key_moments is not None:
        payload["key_moments"] = key_moments
    return _strip_urls(payload)


def build_match_report(
    run_dir: str,
    output_path: Optional[str] = None,
    template_path: Optional[str] = None,
    tv_dir: Optional[str] = None,
) -> str:
    """
    Verilen çıktı klasöründen kendi kendine yeten `match_report.html` dosyasını üretir.
    """
    tpl_path = template_path or _TEMPLATE_PATH
    with open(tpl_path, "r", encoding="utf-8") as fh:
        template_html = fh.read()

    write_match_plan(run_dir)  # diziliş ve bölge özetlerinden türer; main.py ve build_report.py buradan geçer
    payload = build_report_payload(run_dir, tv_dir=tv_dir)
    json_str = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    # '<' karakterini JSON içinde \u003c yap: </script> ve <!--<script> dizileri HTML ayrıştırıcısını bozamaz
    safe_json = json_str.replace("<", "\\u003c")

    placeholder = "__MATCH_REPORT_DATA_JSON__"
    if placeholder not in template_html:
        raise ValueError(f"Şablonda '{placeholder}' yer tutucusu bulunamadı: {tpl_path}")

    final_html = template_html.replace(placeholder, safe_json, 1)

    report_filename = getattr(config, "EXPORT_MATCH_REPORT_FILENAME", "match_report.html")
    out_file = output_path or os.path.join(run_dir, report_filename)
    parent = os.path.dirname(os.path.abspath(out_file))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as fh:
        fh.write(final_html)

    # web arayüzünün sonuç sayfası, rapordaki güven uyarısının aynısını buradan okur
    with open(os.path.join(run_dir, TRUST_SUMMARY_FILENAME), "w", encoding="utf-8") as fh:
        json.dump(payload["trust"] or {}, fh, ensure_ascii=False)

    return out_file
