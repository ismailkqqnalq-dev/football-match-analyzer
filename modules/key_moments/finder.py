"""
finder.py
---------
Saha konumlarından gol ve önemli an listesi çıkarır.

1. Santra: iki takım kendi yarısına dizilip durunca orta saha vuruşu aranır (öğrenen model).
   Golden sonra santra yapılır; santradan önceki en tehlikeli an "gol olabilir" sayılır (beklenen gecikme ağırlığıyla).
2. Tehlike: her saniyeye oyuncu dizilişi, hız ve toptan bir önem puanı verilir (öğrenen model).
Liste önce olası golleri, sonra puanı yüksek anları içerir. Skoru ya da hakem kararını bilmez.

Model, `background_pitch.py` ile oturtulmuş sabit tribün kamerası maçlarında öğrendi ve sınandı.
Sütun adları (`kendi_0`, `kutu@5` ...) kayıtlı modelin parçasıdır, değiştirilmez.
"""

import hashlib
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import config

L, W = 105.0, 68.0            # modelin öğrendiği saha ölçüsü
BOX_DEPTH, BOX_HALF = 16.5, 20.16
ZONE_DEPTH = 25.0             # atak sayılan bölge
MIN_GAP = 20                  # iki an arası en az süre (sn)
CLIP_BEFORE, CLIP_AFTER, GOAL_AFTER = 10, 5, 15
CLIP_UNIT = CLIP_BEFORE + CLIP_AFTER
KICKOFF_EDGE = 120            # maç başı ve ikinci yarı başı santrası gol sayılmaz (sn)
GOAL_LAG = (20, 70)           # bu aralıkta atak yoksa santra gol sayılmaz (sn)
GOAL_SEARCH = (12, 80)        # gol anının arandığı aralık, santradan geriye (sn)
GOAL_LAG_MEAN, GOAL_LAG_STD = 38.3, 14.4   # golden santraya geçen süre; 7 maç, 36 gol
MAX_MOMENTS = 200


@dataclass
class Tracks:
    """Saha içindeki takip satırları."""
    df: pd.DataFrame
    n: int
    fps: float

    @property
    def seconds(self) -> int:
        return int(self.n / self.fps) + 1


def load_tracks(export_dir: str) -> Tracks:
    cols = ["frame_idx", "timestamp_sec", "track_id", "class_name", "team", "pitch_x", "pitch_y", "on_pitch"]
    df = pd.read_csv(os.path.join(export_dir, config.EXPORT_CSV_FILENAME), usecols=cols, low_memory=False)
    log = pd.read_csv(os.path.join(export_dir, config.EXPORT_HOMOGRAPHY_LOG_FILENAME), usecols=["frame_idx", "source"])
    n = int(df.frame_idx.max()) + 1
    fps = df.frame_idx.max() / float(df.timestamp_sec.max())
    lost = np.zeros(n + 1, bool)
    idx = log.frame_idx[log.source == "none"].to_numpy() + 1
    lost[idx[idx <= n]] = True
    on_pitch = df.on_pitch.astype(str).str.lower().isin(["true", "1", "1.0"])
    return Tracks(df[on_pitch & ~lost[df.frame_idx.to_numpy()]], n, fps)


# --- Hücum yönü ve devre arası -------------------------------------------------
def _direction_votes(people: pd.DataFrame, fps: float) -> Tuple[np.ndarray, np.ndarray]:
    """30 sn'lik pencerelerde sol kaleyi kimin savunduğu: +1 Team A, -1 Team B."""
    g = people[people.team.isin(["Team A", "Team B"])].groupby(["frame_idx", "team"]).pitch_x.agg(["mean", "size"])
    mean, size = g["mean"].unstack(), g["size"].unstack()
    if "Team A" not in mean or "Team B" not in mean:
        return np.zeros(0), np.zeros(0)
    diff = (mean["Team B"] - mean["Team A"])[(size["Team A"] >= 3) & (size["Team B"] >= 3)]
    votes = np.sign(diff.groupby((diff.index.to_numpy() / fps // 30).astype(int)).median())
    return votes.index.to_numpy() * 30.0, votes.to_numpy(float)


def _defending_left(people: pd.DataFrame, n: int, fps: float, half: Optional[float]) -> Tuple[np.ndarray, float]:
    """Kare başına sol kaleyi savunan takım ve bu kararın oylarla uyumu."""
    t, v = _direction_votes(people, fps)
    if not len(v):
        return np.full(n, "Team A"), 0.0
    k = len(v) if half is None else int(np.searchsorted(t, half))
    before, after = v[:k], v[k:]
    if half is None:
        y1 = y2 = 1.0 if before.sum() >= 0 else -1.0
    else:                                    # devrede yön kesin değişir
        y1 = 1.0 if before.sum() - after.sum() >= 0 else -1.0
        y2 = -y1
    agree = (np.sum(before == y1) + np.sum(after == y2)) / max(1, len(v))
    change = t[k] if k < len(v) else np.inf
    side = np.where(np.arange(n) / fps < change, y1, y2)
    return np.where(side > 0, "Team A", "Team B"), float(agree)


# --- Santra --------------------------------------------------------------------
def _second_speeds(people: pd.DataFrame, sec: pd.Series) -> pd.Series:
    """Her izin ardışık iki saniyedeki konum farkı (m/sn)."""
    pos = people.assign(sn=sec).groupby(["sn", "track_id"])[["pitch_x", "pitch_y"]].median()
    prev = pos.reset_index()
    prev["sn"] += 1
    m = pos.join(prev.set_index(["sn", "track_id"]), rsuffix="_o", how="inner")
    return np.hypot(m.pitch_x - m.pitch_x_o, m.pitch_y - m.pitch_y_o)


def kickoff_features(tr: Tracks) -> pd.DataFrame:
    """Saniye başına santra dizilişinin izleri (oyuncular yarılarında mı, duruyor mu, orta yuvarlak boş mu)."""
    people = tr.df[tr.df.class_name != "ball"]
    sec = (people.frame_idx / tr.fps).astype(int).rename("sn")
    dx, dy = people.pitch_x - L / 2, people.pitch_y - W / 2
    r = np.hypot(dx, dy)
    frames = people.frame_idx.groupby(sec).nunique()

    def per_frame(mask):
        return mask.groupby(sec).sum() / frames

    a, b = people.team == "Team A", people.team == "Team B"
    valid = (a | b) & (dx.abs() > 1)
    d1 = per_frame(((a & (dx < 0)) | (b & (dx > 0))) & valid)
    d2 = per_frame(((a & (dx > 0)) | (b & (dx < 0))) & valid)
    circle = r < 9.15
    ca, cb = per_frame(a & circle), per_frame(b & circle)
    o = pd.DataFrame({
        "kendi": np.maximum(d1, d2) / (d1 + d2).clip(lower=1),
        "kisi": per_frame(r >= 0),
        "azyan": np.minimum(per_frame(dx < -.75), per_frame(dx > .75)),
        "yuvarlak": per_frame(circle),
        "tek": np.maximum(ca, cb) / (ca + cb).clip(lower=.5),
        "nokta": per_frame(r < 2),
        "cizgi": per_frame(dx.abs() < 2),
        "yayilim": dx.groupby(sec).std(),
    })
    o["hiz"] = _second_speeds(people, sec).groupby("sn").median()
    ball = tr.df[tr.df.class_name == "ball"].drop_duplicates("frame_idx")
    g = ball.groupby((ball.frame_idx / tr.fps).astype(int))
    o["top_var"] = g.size() / frames
    o["top_uzak"] = np.hypot(g.pitch_x.median() - L / 2, g.pitch_y.median() - W / 2)
    o["top_uzak"] = o.top_uzak.where(o.top_var >= .2)
    o = o.reindex(range(tr.seconds))
    o["yok"] = o.kisi.isna().astype(float)
    o["top_uzak"] = o.top_uzak.clip(upper=60).fillna(30)
    o["top_var"] = o.top_var.fillna(0)
    o["hiz"] = (o.hiz / np.nanmedian(o.hiz)).clip(upper=4).fillna(1)
    o = o.fillna(0).rolling(3, center=True, min_periods=1).mean()
    return pd.concat([o.shift(-s).add_suffix(f"_{s}") for s in (-8, -4, 0, 4, 8)], axis=1).fillna(0)


def _average_proba(models, x: pd.DataFrame) -> np.ndarray:
    return np.mean([m.predict_proba(x.to_numpy())[:, 1] for m in models], axis=0)


def kickoff_scores(models, features: pd.DataFrame) -> np.ndarray:
    return pd.Series(_average_proba(models, features)).rolling(3, center=True, min_periods=1).mean().to_numpy()


def pick_kickoffs(scores: np.ndarray, threshold: float, half: Optional[float]) -> List[int]:
    """Eşiği geçen santralar (saniye); maç başı ve ikinci yarı başı dışarıda."""
    q, t = scores.copy(), np.arange(len(scores))
    q[t <= KICKOFF_EDGE] = 0
    if half is not None:
        q[np.abs(t - half) <= KICKOFF_EDGE] = 0
    out = []
    while len(q) and q.max() >= threshold:
        i = int(q.argmax())
        out.append(i)
        q[max(0, i - 20):i + 21] = 0
    return sorted(out)


# --- Tehlike ---------------------------------------------------------------------
def _frame_danger(tr: Tracks, half: Optional[float]) -> Tuple[pd.DataFrame, float]:
    """Kare başına topun bölgesi, çevresindeki hücumcu/savunmacı sayısı, sert top, duran top."""
    df, n, fps = tr.df, tr.n, tr.fps
    ball = df[df.class_name == "ball"].drop_duplicates("frame_idx").set_index("frame_idx")[["pitch_x", "pitch_y"]]
    ball = ball.reindex(pd.RangeIndex(0, n))
    bx, by = ball.pitch_x.to_numpy(float), ball.pitch_y.to_numpy(float)
    people = df[(df.class_name != "ball") & (df.team != "Referee")]
    left_team, agree = _defending_left(people, n, fps, half)
    f = people.frame_idx.to_numpy()
    x, y = people.pitch_x.to_numpy(float), people.pitch_y.to_numpy(float)
    team = people.team.astype(str).to_numpy()

    def count(mask):
        return np.bincount(f[mask], minlength=n)[:n]

    in_width = np.abs(y - W / 2) <= BOX_HALF
    crowd_l, crowd_r = count(in_width & (x <= BOX_DEPTH)), count(in_width & (x >= L - BOX_DEPTH))
    seen = ~np.isnan(bx)
    right = np.where(seen, np.nan_to_num(bx) > L / 2, crowd_r > crowd_l)   # top yoksa kalabalık olan kutu
    depth = np.where(right, L - bx, bx)
    wide = np.abs(by - W / 2)
    other = np.where(left_team == "Team A", "Team B", "Team A")
    defending = np.where(right, other, left_team)

    dist = np.hypot(x - bx[f], y - by[f])
    in_team = (team == "Team A") | (team == "Team B")
    is_def, is_att = in_team & (team == defending[f]), in_team & (team != defending[f])
    own_depth = np.where(right[f], L - x, x)
    between = count(is_def & (own_depth < depth[f]) & in_width)
    near = pd.DataFrame(dict(f=f, m=dist, s=is_def))[in_team & (dist <= 2.0)].sort_values("m").drop_duplicates("f")
    def_ball, att_ball = np.zeros(n), np.zeros(n)
    def_ball[near.f[near.s].to_numpy()] = 1
    att_ball[near.f[~near.s].to_numpy()] = 1
    keeper = count((people.class_name.to_numpy() == "goalkeeper") & (dist <= 2.0)) > 0
    def_ball[keeper & (depth <= BOX_DEPTH)] = 1

    k = max(2, int(round(0.4 * fps)))
    sx = pd.Series(bx).rolling(5, center=True, min_periods=2).median()
    sy = pd.Series(by).rolling(5, center=True, min_periods=2).median()
    dx, dy = (sx - sx.shift(k)).to_numpy(), (sy - sy.shift(k)).to_numpy()
    speed = np.hypot(dx, dy) / (k / fps)
    forward = np.where(right, dx, -dx)
    with np.errstate(divide="ignore", invalid="ignore"):
        y_goal = sy.to_numpy() + dy / np.abs(dx) * np.where(right, L - sx.to_numpy(), sx.to_numpy())
    shot = (speed >= 12) & (speed <= 40) & (forward > 0) & (depth <= 30) & (np.abs(y_goal - W / 2) <= 8.66)

    w3 = int(round(3 * fps))
    spans = [s.rolling(w3, center=True, min_periods=int(w3 * 0.6)) for s in (pd.Series(bx), pd.Series(by))]
    still = np.logical_and(*[(r.max() - r.min() < 1.5).to_numpy() for r in spans])   # 3 sn yerinden oynamayan top

    with np.errstate(invalid="ignore"):
        zone = seen & (depth <= ZONE_DEPTH) & (wide <= 30)
        box = seen & (depth <= BOX_DEPTH) & (wide <= BOX_HALF)
        close = np.where(seen, np.clip(1 - np.hypot(depth, wide) / 35.0, 0, 1), 0.0)
    return pd.DataFrame(dict(
        var=seen, bolge=zone, kutu=box, yakin=np.nan_to_num(close), hizli=shot & seen,
        hucumcu=np.where(zone, count(is_att & (dist <= 8.0)), np.nan),
        arada=np.where(zone & (count(is_def) > 0), between, np.nan),
        cevrede=np.where(seen, count(dist <= 8.0), np.nan),
        kalabalik=np.where(right, crowd_r, crowd_l), sav_top=def_ball, huc_top=att_ball,
        duran=still & seen, sag=right)), agree


def rule_scores(tr: Tracks, half: Optional[float]) -> pd.DataFrame:
    """Saniye başına tehlike özetleri ve elle yazılmış kural puanı (`puan`)."""
    k, agree = _frame_danger(tr, half)
    g = k.groupby((np.arange(len(k)) / tr.fps).astype(int))
    o = g[["var", "bolge", "kutu", "hizli", "sav_top", "huc_top", "duran"]].mean()
    o["yakin"] = g.yakin.max()
    for c in ("hucumcu", "arada", "kalabalik", "cevrede"):
        o[c] = g[c].median()
    o["sag"] = g.sag.mean() > 0.5

    def win(c, how="mean"):
        return getattr(o[c].rolling(3, center=True, min_periods=1), how)()

    in_zone = win("bolge", "max") >= 0.3
    few_def = np.select([o.arada <= 2, o.arada <= 5], [1.0, 0.5], 0.0)
    s = (2.0 * win("kutu") + win("yakin")
         + np.minimum(1, win("hizli", "max") * 5) * in_zone
         + np.clip(win("hucumcu").fillna(0) / 3, 0, 1)
         + few_def * in_zone
         + 1.5 * np.clip((win("kalabalik") - 6) / 6, 0, 1))
    def_s, att_s = win("sav_top", "sum"), win("huc_top", "sum")
    if agree >= 0.8:
        s = s * np.where((def_s > 0.3) & (def_s > 2 * att_s), 0.5, 1.0)       # top savunmada
    else:
        s = s * 0.8                                                           # hücum yönü belirsiz
    s = s * np.where(win("duran") > 0.7, 0.5, 1.0)
    s = s * np.where(win("cevrede") < 0.5, 0.5, 1.0)                          # yanında kimse yok: şüpheli top
    o["puan"] = np.where(in_zone | (o.kalabalik >= 9), s, 0.0)
    return o


def danger_features(tr: Tracks, rules: pd.DataFrame, kickoff: pd.DataFrame) -> pd.DataFrame:
    """Önem modelinin girdisi: kural özetleri + diziliş + hız, beş zaman kaymasıyla."""
    o = rules.reindex(range(len(kickoff)))
    c = o[["var", "bolge", "kutu", "hizli", "sav_top", "huc_top", "duran", "yakin", "hucumcu", "arada",
           "kalabalik", "cevrede", "puan"]].astype(float)
    people = tr.df[tr.df.class_name != "ball"]
    sec = (people.frame_idx / tr.fps).astype(int).rename("sn")
    c["ileri"] = (people.pitch_x - L / 2).abs().groupby(sec).quantile(.9)
    c["orta"] = people.pitch_x.groupby(sec).median().sub(L / 2).abs()
    c["hiz90"] = _second_speeds(people, sec).clip(upper=10).groupby("sn").quantile(.9)
    c["kayma"] = c.orta.diff(3)
    c = c.join(kickoff[[q for q in kickoff.columns if q.endswith("_0")]])
    c = c.fillna(c.median()).fillna(0).rolling(3, center=True, min_periods=1).mean()
    return pd.concat([c.shift(-s).add_suffix(f"@{s}") for s in (-10, -5, 0, 5, 10)], axis=1).fillna(0)


# --- Liste -------------------------------------------------------------------------
def _spaced(scores: np.ndarray, taken: List[float], limit: int) -> List[Tuple[int, float]]:
    """En yüksek puanlı saniyeyi al, çevresini kapat, tekrarla."""
    out, used = [], list(taken)
    for i in np.argsort(-scores, kind="stable"):
        t = i + 0.5
        if any(abs(t - u) < MIN_GAP for u in used):
            continue
        used.append(t)
        out.append((int(i), t))
        if len(out) >= limit:
            break
    return out


def likely_goals(rules: pd.DataFrame, danger: np.ndarray, kickoffs: List[int]) -> List[Dict[str, Any]]:
    """Öncesinde atak olan her santra için golün en olası anı: önem puanı x beklenen gecikme."""
    puan = rules.puan.to_numpy()
    attacks = [t for i, t in _spaced(puan, [], len(puan)) if puan[i] > 0]
    goals: Dict[float, Dict[str, Any]] = {}
    for k in kickoffs:
        if not any(GOAL_LAG[0] <= k - t <= GOAL_LAG[1] for t in attacks):
            continue
        t = np.arange(max(0, k - GOAL_SEARCH[1]), k - GOAL_SEARCH[0] + 1) + 0.5
        s = danger[t.astype(int)] * np.exp(-0.5 * ((k - t - GOAL_LAG_MEAN) / GOAL_LAG_STD) ** 2)
        i = int(s.argmax())
        goals.setdefault(float(t[i]), {"time_sec": float(t[i]), "likely_goal": True, "score": float(s[i]), "kickoff_sec": k})
    return sorted(goals.values(), key=lambda m: -m["score"])


def rank_moments(danger: np.ndarray, goals: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Önce olası goller, sonra önem puanına göre diğer anlar."""
    rest = _spaced(danger, [g["time_sec"] for g in goals], max(0, MAX_MOMENTS + 1 - len(goals)))
    return goals + [{"time_sec": t, "likely_goal": False, "score": float(danger[i])} for i, t in rest]


def select_clips(moments: List[Dict[str, Any]], duration: float, per_10min: float) -> List[Dict[str, Any]]:
    """Toplam klip süresi bütçeyi (10 dakikada `per_10min` klip) aşmayacak kadar anı sırayla alır."""
    left = int(round(per_10min * duration / 600)) * CLIP_UNIT
    out = []
    for m in moments:
        after = GOAL_AFTER if m["likely_goal"] else CLIP_AFTER
        if left < CLIP_BEFORE + after:
            break
        left -= CLIP_BEFORE + after
        out.append({**m, "clip_start_sec": max(0.0, m["time_sec"] - CLIP_BEFORE),
                    "clip_end_sec": min(duration, m["time_sec"] + after)})
    return out


def describe(m: Dict[str, Any], rules: pd.DataFrame) -> str:
    """Koça gösterilecek kısa gerekçe."""
    i = int(m["time_sec"])
    r = rules.iloc[max(0, i - 2): i + 3]
    parts = []
    if m["likely_goal"]:
        k = m["kickoff_sec"]
        parts.append(f"ardından santra ({k // 60:02d}:{k % 60:02d})")
    if r.kutu.max() > 0.3:
        parts.append("top ceza sahasında")
    elif r.bolge.max() > 0.3:
        parts.append("top ceza sahası çevresinde")
    if r.hizli.max() > 0.15:
        parts.append("kaleye sert top")
    if r.kalabalik.max() >= 7:
        parts.append(f"kutuda {int(r.kalabalik.max())} oyuncu")
    text = ", ".join(parts) or "hareketli an"
    return text[0].upper() + text[1:]


def load_models(path: str) -> Dict[str, Any]:
    """Model dosyasını yalnız parmak izi config'dekiyle aynıysa açar (joblib dosyası kod çalıştırabilir)."""
    import joblib

    if not os.path.isfile(path):
        raise FileNotFoundError(f"Önemli an modeli bulunamadı: {path}")
    with open(path, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()
    if digest != config.KEY_MOMENTS_MODEL_SHA256:
        raise ValueError(f"Önemli an modelinin parmak izi tutmuyor, açılmadı: {path}")
    return joblib.load(path)
