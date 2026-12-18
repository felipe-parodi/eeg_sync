"""Tests for frame extraction, rapid compression, and the portal compressor script."""

from __future__ import annotations

import csv
import functools
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

import video_inference.frames as frames_module
from video_inference.compress import CompressionResult
from video_inference.frames import (
    AnalysisWindow,
    extract_frames_ffmpeg,
    parse_analysis_windows,
)
from video_inference.rapid_compress import (
    RapidCompressionConfig,
    discover_videos,
    run_rapid_compression,
)

_W = AnalysisWindow
_SCRIPT = (
    Path(__file__).resolve().parents[1] / "scripts" / "compress_videos_for_portal.py"
)


def _flag(cmd: list[str], name: str) -> str:
    return cmd[cmd.index(name) + 1]


def _fake_ffmpeg(counts: list[int], cmds: list[list[str]], pts=None):
    def fake_run(cmd: list[str], check: bool, **kw):
        assert check and kw.get("capture_output") and kw.get("text")
        cmds.append(cmd)
        seg = len(cmds) - 1
        start = int(_flag(cmd, "-start_number")) if "-start_number" in cmd else 1
        out_dir = Path(cmd[-1]).parent
        for off in range(counts[seg]):
            (out_dir / f"frame_{start + off:06d}.jpg").write_text("x", "utf-8")
        lines = [
            f"[Parsed_showinfo_1 @ 0000] n:{i} pts:{int(t * 10240)} pts_time:{t:g} duration:1024"
            for i, t in enumerate(pts[seg] if pts is not None else ())
        ]
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="\n".join(lines))

    return fake_run


def _extract(
    mp, src, out, counts, wins=None, *, fps=5.0, src_fps=10.0, pts=None, ow=False
):
    cmds: list[list[str]] = []
    mp.setattr(subprocess, "run", _fake_ffmpeg(counts, cmds, pts))
    mp.setattr(frames_module, "probe_source_frame_rate", lambda *a: src_fps)
    return (
        extract_frames_ffmpeg(
            src, out, frame_rate=fps, analysis_windows=wins, overwrite=ow
        ),
        cmds,
    )


def _rows(fdir: Path) -> list[dict[str, str]]:
    with (fdir / "frame_index.csv").open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _times(fdir: Path) -> list[float]:
    return [float(r["timestamp_s"]) for r in _rows(fdir)]


def _src(tmp_path: Path) -> Path:
    src = tmp_path / "source.mp4"
    src.write_text("fake", "utf-8")
    return src


def test_parse_windows_segmented_zero_frames_and_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wins = parse_analysis_windows("free,1:00,2:00;storybook,90,95.5")
    assert [(w.name, w.start_s, w.end_s) for w in wins] == [
        ("free", 60.0, 120.0),
        ("storybook", 90.0, 95.5),
    ]
    with pytest.raises(ValueError, match="non-negative"):
        parse_analysis_windows("bad,-5,10")

    src = _src(tmp_path)
    w2 = [_W("free", 10.0, 11.0), _W("storybook", 20.0, 20.5)]
    res, cmds = _extract(monkeypatch, src, tmp_path / "f", [2, 1], w2, fps=2.0)
    assert len(cmds) == 2 and _flag(cmds[1], "-ss") == "20.000000"
    assert (_flag(cmds[0], "-ss"), _flag(cmds[0], "-t")) == ("10.000000", "1.000000")
    assert [_flag(c, "-start_number") for c in cmds] == ["1", "3"]
    exp_names = ["frame_000001.jpg", "frame_000002.jpg", "frame_000003.jpg"]
    assert [p.name for p in res.frame_paths] == exp_names
    rows = _rows(tmp_path / "f")
    got = [
        (
            int(r["frame_idx"]),
            float(r["timestamp_s"]),
            r["image_name"],
            r["window_name"],
        )
        for r in rows
    ]
    assert got == [
        (0, 10.0, "frame_000001.jpg", "free"),
        (1, 10.5, "frame_000002.jpg", "free"),
        (2, 20.0, "frame_000003.jpg", "storybook"),
    ]

    er, _ = _extract(
        monkeypatch, src, tmp_path / "e", [0], [_W("eof", 999.0, 1000.0)], fps=2.0
    )
    assert er.frame_paths == [] and _rows(tmp_path / "e") == []

    def fail_run(cmd, **_kw):
        raise subprocess.CalledProcessError(1, cmd, stderr="Invalid data found")

    monkeypatch.setattr(subprocess, "run", fail_run)
    with pytest.raises(RuntimeError, match="Invalid data found"):
        extract_frames_ffmpeg(
            src,
            tmp_path / "bad",
            frame_rate=2.0,
            analysis_windows=[_W("b", 10.0, 11.0)],
        )


def test_extraction_grid_showinfo_overwrite_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _src(tmp_path)

    res, cmds = _extract(
        monkeypatch, src, tmp_path / "k", [5], [_W("g", 838.25, 839.25)]
    )
    vf = _flag(cmds[0], "-vf")
    assert vf.startswith(r"select=not(mod(n+8383\,2))") and "showinfo" in vf
    assert res.frame_rate == 5.0
    assert _times(tmp_path / "k") == pytest.approx([838.4, 838.6, 838.8, 839.0, 839.2])

    w_grid = [_W("a", 10.0, 10.6), _W("b", 100.31, 100.91)]
    _extract(monkeypatch, src, tmp_path / "g", [3, 3], w_grid)
    grid = [t * 5.0 for t in _times(tmp_path / "g")]
    assert grid == pytest.approx([round(g) for g in grid], abs=1e-6)

    _extract(
        monkeypatch,
        src,
        tmp_path / "p",
        [3],
        [_W("g", 838.25, 838.85)],
        pts=[[0.15, 0.35, 0.55]],
    )
    assert _times(tmp_path / "p") == pytest.approx([838.4, 838.6, 838.8])

    stale = tmp_path / "stale"
    stale.mkdir()
    (stale / "frame_000005.jpg").write_text("stale", "utf-8")
    rf, _ = _extract(monkeypatch, src, stale, [2], ow=True)
    assert [p.name for p in rf.frame_paths] == ["frame_000001.jpg", "frame_000002.jpg"]
    assert not (stale / "frame_000005.jpg").exists()

    w_sort = [_W("b", 20.0, 20.4), _W("a", 10.0, 10.4)]
    _, sc = _extract(monkeypatch, src, tmp_path / "s", [1, 1], w_sort)
    assert [_flag(c, "-ss") for c in sc] == ["10.000000", "20.000000"]

    with pytest.raises(ValueError, match="Overlapping"):
        w_ov = [_W("a", 10.0, 20.0), _W("b", 15.0, 25.0)]
        _extract(monkeypatch, src, tmp_path / "ov", [1, 1], w_ov)


@pytest.mark.parametrize(
    ("src_fps", "exp_rate"),
    [(10.0, 5.0), (8.0, 4.0), (15.0, 5.0), (30.0, 5.0), (59.94, 4.995)],
)
def test_extraction_reports_achieved_rate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, src_fps: float, exp_rate: float
) -> None:
    res, _ = _extract(
        monkeypatch,
        _src(tmp_path),
        tmp_path / "f",
        [2],
        [_W("g", 0.0, 1.0)],
        src_fps=src_fps,
    )
    assert res.frame_rate == pytest.approx(exp_rate)
    info = json.loads((tmp_path / "f" / "extraction_info.json").read_text("utf-8"))
    assert info["source_fps"] == pytest.approx(src_fps)
    assert info["achieved_frame_rate"] == pytest.approx(exp_rate)
    assert info["frame_step"] == round(src_fps / 5.0)


def test_rapid_compression_discover_and_summary(tmp_path: Path) -> None:
    listed, in_dir = tmp_path / "listed.mov", tmp_path / "inputs"
    in_dir.mkdir()
    for p in (listed, in_dir / "a.mp4", in_dir / "b.txt"):
        p.write_text("x", "utf-8")
    found = discover_videos(videos=[str(listed)], input_dir=str(in_dir))
    assert {p.name for p in found} == {"listed.mov", "a.mp4"}

    calls: list[dict] = []

    def fake_c(**kw):
        calls.append(kw)
        return CompressionResult(
            Path(kw["input_path"]), Path(kw["output_path"]), ["ffmpeg"], False
        )

    cfg = RapidCompressionConfig(
        [str(listed), str(in_dir / "a.mp4")], None, str(tmp_path / "out"), dry_run=True
    )
    s = run_rapid_compression(cfg, compress_fn=fake_c)
    assert s["count"] == 2 and len(calls) == 2
    names = {Path(o["output_path"]).name for o in s["outputs"]}
    assert names == {"listed_rapid.mp4", "a_rapid.mp4"}
    assert json.loads(Path(s["summary_path"]).read_text("utf-8"))["count"] == 2


@functools.lru_cache(maxsize=1)
def _comp_mod():
    spec = importlib.util.spec_from_file_location("compress_videos_for_portal", _SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    ("enc", "flags"),
    [
        ("h264_nvenc", {"-c:v": "h264_nvenc"}),
        ("libx264", {"-c:v": "libx264", "-preset": "ultrafast", "-crf": "34"}),
    ],
)
def test_colleague_compressor_build_command(
    tmp_path: Path, enc: str, flags: dict[str, str]
) -> None:
    mod = _comp_mod()
    cmd = mod.build_ffmpeg_command(
        tmp_path / "raw.mov",
        tmp_path / "raw_portal.mp4",
        mod.CompressionSettings(),
        enc,
    )
    assert cmd[:5] == ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    assert "fps=10.0,scale='min(854,iw)':-2" in cmd and "-an" in cmd
    assert all(_flag(cmd, k) == v for k, v in flags.items())


def test_colleague_compressor_discover_collisions_and_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _comp_mod()
    direct, folder = tmp_path / "direct.mov", tmp_path / "folder"
    folder.mkdir()
    nested = folder / "nested.mp4"
    for p in (direct, nested, folder / "notes.txt"):
        p.write_text("x", "utf-8")
    assert mod.discover_videos([direct], folder, recursive=False) == [direct, nested]

    a, b, od = tmp_path / "a/s.mov", tmp_path / "b/s.mp4", tmp_path / "out"
    outs = [mod.output_path_for(p, od, "_portal") for p in (a, b)]
    with pytest.raises(ValueError, match="same compressed output"):
        mod.validate_unique_output_paths([a, b], outs)

    inp, outp = tmp_path / "raw.mov", tmp_path / "raw_portal.mp4"
    inp.write_bytes(b"x" * 1024)
    attempts: list[str] = []

    def fallback(cmd, **_kw):
        enc = _flag(cmd, "-c:v")
        attempts.append(enc)
        if enc == "h264_nvenc":
            raise subprocess.CalledProcessError(1, cmd, stderr="No capable devices")
        outp.write_bytes(b"compressed")

    monkeypatch.setattr(subprocess, "run", fallback)
    res = mod.compress_one_video(
        inp, outp, mod.CompressionSettings(), ("h264_nvenc", "libx264")
    )
    assert attempts == ["h264_nvenc", "libx264"]
    assert res["encoder"] == "libx264" and res["executed"] is True

    outp.write_bytes(b"keep")
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("ran"))
    )
    sk = mod.compress_one_video(
        inp, outp, mod.CompressionSettings(overwrite=False), ("h264_nvenc", "libx264")
    )
    assert sk["skipped"] and not sk["executed"] and outp.read_bytes() == b"keep"

    monkeypatch.setattr(
        subprocess, "run", lambda *a, **kw: (_ for _ in ()).throw(FileNotFoundError())
    )
    with pytest.raises(RuntimeError, match="Install ffmpeg"):
        mod.compress_one_video(
            inp,
            tmp_path / "other.mp4",
            mod.CompressionSettings(ffmpeg_bin="missing_ffmpeg"),
            ("libx264",),
        )
