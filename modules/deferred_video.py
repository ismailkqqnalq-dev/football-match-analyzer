"""Açıklamalı videoyu nihai top yoluyla (BALL_PATH) tek geçişte yazmak için ertelenmiş çizim.

Top yolu maç bitince seçildiği için ana döngüde çizilen top yanlış/eski olabilir. BALL_PATH açıkken ana
döngü kareyi YAZMAZ; yalnız oyuncu çizim verisini küçük bir geçici dosyaya (kare başına bir pickle) akıtır.
Yol seçilince kaynak video yeniden okunur, oyuncular + NİHAİ top çizilip çıktı tek kez kodlanır
(kayıplı çift kodlama yok, bellekte tüm kareler tutulmaz).
"""
import os
import pickle
import sqlite3
import tempfile
from typing import Any, Dict, Iterator, List, Optional, Tuple

import cv2
import pandas as pd

from config import config

_KEEP = ("bbox", "track_id", "class_name", "team", "is_predicted", "pitch_x", "pitch_y", "on_pitch", "confidence")


def annotate_frame(vp, frame, dets: List[Dict], frame_idx: int, n_players: int, ball_present: bool,
                   minimap_transformer=None):
    """Kareye kutuları, bilgi yazısını ve (verilirse) taktik minimap'i çizer; çizilmiş kareyi döndürür."""
    annotated = vp.draw_detections(frame, dets, inplace=True)
    cv2.putText(
        annotated,
        f"Frame: {frame_idx} | Oyuncu: {n_players} | Top: {'Var' if ball_present else 'Yok'}",
        (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
    )
    if minimap_transformer is not None:
        annotated = vp.overlay_minimap(annotated, minimap_transformer.draw_pitch_minimap(dets))
    return annotated


class AnnotationSpool:
    """Kare başına çizim verisini (top hariç) geçici dosyaya yazar, sırayla geri okur."""

    def __init__(self, directory: Optional[str] = None):
        fd, self.path = tempfile.mkstemp(prefix="fma_annot_", suffix=".spool", dir=directory)
        self._fh = os.fdopen(fd, "wb")
        self.n = 0

    def add(self, frame_idx: int, dets: List[Dict], n_players: int, minimap: bool) -> None:
        slim = [{k: d[k] for k in _KEEP if k in d} for d in dets]
        pickle.dump((int(frame_idx), slim, int(n_players), bool(minimap)), self._fh, protocol=pickle.HIGHEST_PROTOCOL)
        self.n += 1

    def __iter__(self) -> Iterator[Tuple[int, List[Dict], int, bool]]:
        self._fh.flush()
        with open(self.path, "rb") as fh:
            for _ in range(self.n):
                yield pickle.load(fh)

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()
        try:
            os.remove(self.path)
        except OSError:
            pass


def final_ball_detections(export_dir: str) -> Dict[int, Dict[str, Any]]:
    """Seçilmiş top yolunu (CSV/DB top satırları) kare -> çizim sözlüğü olarak okur."""
    cols = ["frame_idx", "class_name", "confidence", "is_predicted", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
            "pitch_x", "pitch_y", "on_pitch"]
    csv_path = os.path.join(export_dir, config.EXPORT_CSV_FILENAME)
    if os.path.isfile(csv_path):  # büyük CSV'de yalnız top satırlarını parça parça süz
        parts = [c[c["class_name"] == config.BALL_CLASS_NAME]
                 for c in pd.read_csv(csv_path, usecols=cols, chunksize=200_000)]
        df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)
    else:
        with sqlite3.connect(os.path.join(export_dir, config.EXPORT_SQL_FILENAME)) as conn:
            df = pd.read_sql_query(
                f'SELECT {",".join(cols)} FROM "{config.EXPORT_SQL_TABLE_NAME}" WHERE class_name = ?',
                conn, params=(config.BALL_CLASS_NAME,))

    def _v(x):
        return None if x != x else x  # NaN -> None

    out: Dict[int, Dict[str, Any]] = {}
    for r in df.itertuples(index=False):
        on = _v(r.on_pitch)
        out[int(r.frame_idx)] = {
            "bbox": [float(r.bbox_x1), float(r.bbox_y1), float(r.bbox_x2), float(r.bbox_y2)],
            "track_id": "ball", "class_name": config.BALL_CLASS_NAME, "team": None,
            "confidence": _v(r.confidence), "is_predicted": bool(r.is_predicted),
            "pitch_x": _v(r.pitch_x), "pitch_y": _v(r.pitch_y),
            "on_pitch": None if on is None else bool(on),
        }
    return out


def render_final_video(vp, spool: AnnotationSpool, ball_by_frame: Dict[int, Dict[str, Any]],
                       transformer=None) -> int:
    """`vp` (yazıcılı VideoProcessor) ile kaynağı yeniden okuyup nihai topla çizilmiş videoyu yazar."""
    frames = vp.read_frames()
    written = 0
    try:
        for frame_idx, dets, n_players, minimap in spool:
            idx, frame = next(frames)
            if idx != frame_idx:
                raise RuntimeError(f"Ertelenmiş çizim kare sırası uyuşmuyor: {idx} != {frame_idx}")
            ball = ball_by_frame.get(frame_idx)
            all_dets = dets + [ball] if ball is not None else dets
            use_map = transformer if minimap else None
            vp.write_frame(annotate_frame(vp, frame, all_dets, frame_idx, n_players, ball is not None, use_map))
            written += 1
    finally:
        frames.close()
    return written
