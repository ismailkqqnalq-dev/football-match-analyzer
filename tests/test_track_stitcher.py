"""track_stitcher birim testleri (sentetik veri; GPU/model gerekmez)."""
import numpy as np
import pandas as pd

from modules.track_stitcher import stitch_tracks

FPS = 25.0


def _track(tid, f0, f1, x0, y0, team="Team A", cls="player", vx=0.0, reset_frames=()):
    rows = []
    for f in range(f0, f1 + 1):
        rows.append({
            "frame_idx": f, "timestamp_sec": round(f / FPS, 3), "track_id": tid,
            "class_name": cls, "team": team,
            "pitch_x": x0 + vx * (f - f0) / FPS, "pitch_y": y0,
            "on_pitch": True, "calib_reset": f in reset_frames, "is_predicted": False,
        })
    return pd.DataFrame(rows)


def _ids(df, tid_rows_frame):
    return df.loc[df.frame_idx == tid_rows_frame, "track_id"].tolist()


def test_ayni_oyuncu_birlesir():
    df = pd.concat([_track(1, 0, 50, 10, 20), _track(7, 75, 150, 11, 20)])
    out, s = stitch_tracks(df)
    assert s["n_links"] == 1
    assert set(out.track_id) == {1}  # en eski id korunur
    assert s["after"]["tracks"] == 1


def test_farkli_takim_birlesmez():
    df = pd.concat([_track(1, 0, 50, 10, 20), _track(7, 75, 150, 11, 20, team="Team B")])
    out, s = stitch_tracks(df)
    assert s["n_links"] == 0 and set(out.track_id) == {1, 7}


def test_uzak_mesafe_birlesmez():
    df = pd.concat([_track(1, 0, 50, 10, 20), _track(7, 75, 150, 60, 20)])
    out, s = stitch_tracks(df)
    assert s["n_links"] == 0


def test_zaman_cakismasi_birlesmez():
    df = pd.concat([_track(1, 0, 50, 10, 20), _track(7, 40, 150, 10.5, 20)])
    out, s = stitch_tracks(df)
    assert s["n_links"] == 0


def test_bosluk_cok_uzunsa_birlesmez():
    df = pd.concat([_track(1, 0, 50, 10, 20), _track(7, 50 + 5 * 25, 300, 10, 20)])
    assert stitch_tracks(df, max_gap_sec=2.0)[1]["n_links"] == 0


def test_kalibrasyon_sifirlama_arasinda_birlesmez():
    # sıfırlama kare düzeyindedir: araya düşen karede (60) bir top satırı sıfırlama işaretler
    ball = _track(99, 60, 60, 50, 30, cls="ball", team=None, reset_frames=(60,))
    df = pd.concat([_track(1, 0, 50, 10, 20), _track(7, 75, 150, 11, 20), ball])
    assert stitch_tracks(df)[1]["n_links"] == 0
    # sıfırlama iki izin DIŞINDA (bosluktan sonra) ise birleşir
    ball2 = _track(99, 10, 10, 50, 30, cls="ball", team=None, reset_frames=(10,))
    df2 = pd.concat([_track(1, 0, 50, 10, 20), _track(7, 75, 150, 11, 20), ball2])
    assert stitch_tracks(df2)[1]["n_links"] == 1


def test_zincir_a_b_c():
    df = pd.concat([_track(3, 0, 50, 10, 20), _track(5, 75, 120, 11, 20), _track(9, 145, 200, 12, 20)])
    out, s = stitch_tracks(df)
    assert s["n_links"] == 2
    assert set(out.track_id) == {3}
    assert not out.duplicated(["frame_idx", "track_id"]).any()


def test_iki_aday_cakisirsa_birebir_atama():
    # A1 ve A2 aynı anda biter; B1 ve B2 aynı anda başlar -> her biri tek eşle
    a1, a2 = _track(1, 0, 50, 10, 20), _track(2, 0, 50, 30, 20)
    b1, b2 = _track(11, 75, 150, 10.4, 20), _track(12, 75, 150, 30.4, 20)
    out, s = stitch_tracks(pd.concat([a1, a2, b1, b2]))
    assert s["n_links"] == 2
    assert out[out.track_id == 1].frame_idx.nunique() == 127
    assert set(out.track_id) == {1, 2}
    # yakın olan eşleşir: 10 m civarı ile 30 m civarı karışmaz
    assert out[(out.frame_idx == 100)].set_index("track_id").pitch_x.round().to_dict() == {1: 10.0, 2: 30.0}


def test_top_ve_hakem_birlesmez_girdi_degismez():
    df = pd.concat([_track(1, 0, 50, 10, 20, cls="referee"), _track(7, 75, 150, 11, 20, cls="referee")])
    before = df.copy()
    out, s = stitch_tracks(df)
    assert s["n_links"] == 0
    pd.testing.assert_frame_equal(df, before)


def test_kaleci_ve_oyuncu_ayni_takimda_birlesebilir():
    df = pd.concat([_track(1, 0, 50, 10, 20, cls="goalkeeper"), _track(7, 75, 150, 11, 20)])
    assert stitch_tracks(df)[1]["n_links"] == 1
