"""Tests for the new-session form backend: validation, min part length, archive, ffprobe."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest

import portal.app as pa
import portal.jobs as pj
from tests.conftest import csrf_headers_for, make_fake_ffprobe
from tests.factories import make_portal_job, make_session_dir
from video_analysis.session_report import build_all_sessions_table


def _has(text, pipe_needles):
    for n in pipe_needles.split("|"):
        assert n in text, n


def _metadata(ba="grocery,1:00,5:00", ea="", bb=None, eb=None, with_b=False):
    return pa.build_submission_metadata(
        job_id="job-001",
        created_at="2026-11-16T10:00:00",
        safe_session_id="P001",
        blocks_text=ba,
        exclusions_text=ea,
        blocks_text_b=bb,
        exclusions_text_b=eb,
        video_a_name="a.mp4",
        video_b_name="b.mp4" if with_b else "",
        video_a_size=1000,
        video_b_size=1000 if with_b else 0,
        include_gaze=False,
    )


def _form(sid="P001", **extra):
    base = dict(
        session_id=sid,
        video_a_name="a.mp4",
        video_a_size="1000",
        blocks_text_a="grocery,1:00,5:00",
        exclusions_text_a="",
    )
    base.update(extra)
    return base


def _upload_one(c, **form):
    h = csrf_headers_for(c)
    r = c.post("/uploads/init", data=_form(**form), headers=h)
    assert r.status_code == 200, r.text
    jid = r.json()["job_id"]
    ch = c.post(
        f"/uploads/{jid}/chunk",
        data={"camera_id": "camera_a", "chunk_index": "0", "total_chunks": "1"},
        files={"chunk": ("a.mp4", b"x" * 1000, "video/mp4")},
        headers=h,
    )
    assert ch.status_code == 200, ch.text
    return jid


def test_parse_timecode_and_format_clock():
    valid = {
        "83": 83.0,
        "83.5": 83.5,
        "13:26": 806.0,
        "0:05": 5.0,
        "75:30": 4530.0,
        "1:02:03.5": 3723.5,
        " 1:00 ": 60.0,
    }
    for text, sec in valid.items():
        assert pj.parse_timecode(text) == sec
    assert [
        pj.format_clock(t) for t in (5, 806, 47160, 65.5)
    ] == "0:05 13:26 13:06:00 1:05.5".split()

    bad = [
        ("", "Time is empty."),
        ("-5", '"-5" is negative. Times count from the start of the video.'),
        ("-0:05", '"-0:05" is negative. Times count from the start of the video.'),
        ("nan", '"nan" is not a time.'),
        ("inf", '"inf" is not a time.'),
        ("1e3", '"1e3" is not a time.'),
        (
            "1.5:30",
            '"1.5:30" is not a time. Use seconds (90), M:SS (1:30) or H:MM:SS (1:01:30).',
        ),
        ("1:2:3:4", '"1:2:3:4" is not a time.'),
        ("1:75", '"1:75" has 75 seconds. Seconds must be under 60.'),
        ("1:60", '"1:60" has 60 seconds. Seconds must be under 60.'),
        ("1:75:00", '"1:75:00" has 75 minutes. Minutes must be under 60.'),
        ("1:05:60", '"1:05:60" has 60 seconds. Seconds must be under 60.'),
        ("abc", '"abc" is not a time.'),
    ]
    for text, msg in bad:
        with pytest.raises(ValueError) as err:
            pj.parse_timecode(text)
        assert str(err.value).startswith(msg)


def _bad_meta(expected, **kw):
    with pytest.raises(ValueError) as err:
        _metadata(**kw)
    assert str(err.value) == expected


def test_metadata_validation_errors():
    _bad_meta(
        'Video A task "grocery" has a bad end time. "1:75" has 75 seconds. Seconds must be under 60.',
        ba="grocery,1:00,1:75",
    )
    _bad_meta(
        'Video A task "grocery" must end after it starts (start 13:26, end 13:20).',
        ba="grocery,13:26,13:20",
    )
    _bad_meta(
        'Video A task "grocery" is only 5 s long. Tasks must be at least 10 s.',
        ba="grocery,1:00,1:05",
    )
    _bad_meta(
        'Video A task 2 name "!!!" has no letters or numbers.',
        ba="grocery,1:00,2:00\n!!!,3:00,4:00",
    )
    _bad_meta("Video A task line 1 must be: name,start,end", ba="grocery,1:00")
    _bad_meta(
        'Video A has two tasks named "grocery". Give each task a different name.',
        ba="grocery,1:00,2:00\ngrocery,3:00,4:00",
    )
    _bad_meta(
        'Video A task names "récré" and "r cr" both become "r_cr" in file names. Give each task a different name.',
        ba="récré,1:00,2:00\nr cr,3:00,4:00",
    )
    _bad_meta(
        'Video B task "story" must end after it starts (start 2:00, end 1:00).',
        bb="story,2:00,1:00",
        with_b=True,
    )
    _bad_meta(
        'Video A extra-person window 1 has a bad end time. "inf" is not a time. Use seconds (90), M:SS (1:30) or H:MM:SS (1:01:30).',
        ea="1:20,inf,someone walked in",
    )
    _bad_meta(
        "Video A extra-person window 1 must end after it starts (start 1:30, end 1:20).",
        ea="1:30,1:20,experimenter",
    )
    _bad_meta(
        'Video A task "storybook" (6:00 to 7:00) is entirely inside an extra-person window, so none of it can be analysed. Remove the task or correct the window.',
        ba="grocery,1:00,5:00\nstorybook,6:00,7:00",
        ea="5:30,7:30,experimenter",
    )
    _bad_meta(
        'After removing extra-person windows, every piece of Video A task "grocery" is shorter than 10 s. Remove the task or correct the windows.',
        ba="grocery,1:00,1:30",
        ea="1:05,1:25,visitor",
    )
    _bad_meta(
        'Video A task name "story_part1" clashes with a piece of task "story", which an extra-person window splits into story_part1 and story_part2. Rename "story_part1".',
        ba="story,1:00,5:00\nstory_part1,10:00,12:00",
        ea="2:00,2:30,visitor",
    )


def test_metadata_valid_edge_cases_and_min_part_splitting():
    assert pj.MIN_PART_S == 10.0
    two = _metadata(ba="grocery,1:00,2:00", bb="grocery,1:30,2:30", with_b=True)
    assert set(two["analysis_blocks_by_camera"]) == {"camera_a", "camera_b"}

    unsplit = _metadata(ba="story,1:00,5:00\nstory_part1,10:00,12:00")
    assert [b["name"] for b in unsplit["analysis_blocks_by_camera"]["camera_a"]] == [
        "story",
        "story_part1",
    ]
    assert unsplit["dropped_parts_by_camera"] == {"camera_a": []}

    blks = [pj.SessionBlock("grocery", 960.0, 1610.0)]
    ex = [
        pj.ExclusionWindow(1086.0, 1101.0, "e"),
        pj.ExclusionWindow(1105.0, 1200.0, "e"),
    ]
    kept, dropped = pj.split_blocks_with_min_part(blks, ex)
    assert [(b.name, b.start_s, b.end_s) for b in kept] == [
        ("grocery_part1", 960.0, 1086.0),
        ("grocery_part3", 1200.0, 1610.0),
    ]
    assert [(b.name, b.start_s, b.end_s) for b in dropped] == [
        ("grocery_part2", 1101.0, 1105.0)
    ]

    ks, ds = pj.split_blocks_with_min_part(
        [pj.SessionBlock("free_play", 100.0, 200.0)],
        [pj.ExclusionWindow(100.2, 150.0, "v")],
    )
    assert [b.name for b in ks] == ["free_play_part2"] and ds[
        0
    ].name == "free_play_part1"
    assert ds[0].end_s - ds[0].start_s == pytest.approx(0.2)

    meta = _metadata(
        ba="grocery,16:00,26:50",
        ea="18:06,18:21,experimenter\n18:25,20:00,experimenter",
    )
    assert [b["name"] for b in meta["analysis_blocks_by_camera"]["camera_a"]] == [
        "grocery_part1",
        "grocery_part3",
    ]
    assert meta["min_part_s"] == pj.MIN_PART_S
    exp_drop = dict(
        name="grocery_part2",
        start_s=1101.0,
        end_s=1105.0,
        duration_s=4.0,
        reason="shorter than 10 s after removing extra-person windows",
    )
    assert meta["dropped_parts_by_camera"] == {"camera_a": [exp_drop]}


def test_new_session_form_and_init_accept_old_text_format(
    client, portal_env, csrf_headers
):
    txt = client.get("/new").text
    for (
        nm
    ) in "blocks_text_a blocks_text_b exclusions_text_a exclusions_text_b session_id include_gaze replace_existing".split():
        assert f'name="{nm}"' in txt
    for (
        eid
    ) in "tasks-camera_a tasks-camera_b windows-camera_a windows-camera_b timeline-camera_a timeline-camera_b copy-tasks-a-to-b session-exists task-name-suggestions".split():
        assert f'id="{eid}"' in txt
    _has(
        txt,
        f'<option value="grocery">|<option value="storybook">|<option value="synchrony">|clocks differ|const MIN_PART_S = {pj.MIN_PART_S};',
    )

    data = _form(
        blocks_text_a="grocery,16:00,26:50\nstorybook,29:22,37:06",
        exclusions_text_a="18:06,18:21,experimenter entered",
    )
    resp = client.post("/uploads/init", data=data, headers=csrf_headers)
    assert resp.status_code == 200, resp.text
    mp = portal_env / "portal_jobs" / resp.json()["job_id"] / "upload_meta.json"
    meta = json.loads(mp.read_text("utf-8"))
    assert [b["name"] for b in meta["analysis_blocks_by_camera"]["camera_a"]] == [
        "grocery_part1",
        "grocery_part2",
        "storybook",
    ]
    assert meta["replace_existing"] is False


@pytest.mark.parametrize(
    ("setup", "extra", "status", "detail"),
    [
        (
            "none",
            {"blocks_text_a": "grocery,1:00,1:75"},
            400,
            "Seconds must be under 60",
        ),
        ("none", {"session_id": "Portal_Jobs"}, 400, "used by the portal itself"),
        (
            "existing",
            {},
            409,
            'Session "P001" already has results. Choose a new session ID, or tick "Replace the earlier results" to move the old results to the archive folder.',
        ),
        (
            "active",
            {"replace_existing": "yes"},
            409,
            'Session "P001" is already being processed. Wait for that job to finish, or choose a new session ID.',
        ),
    ],
)
def test_init_validation_and_conflict_errors(
    client, portal_env, csrf_headers, setup, extra, status, detail
):
    h = csrf_headers
    if setup == "existing":
        make_session_dir(portal_env, "P001", blocks=("grocery",))
    elif setup == "active":
        assert client.post("/uploads/init", data=_form(), headers=h).status_code == 200
    resp = client.post("/uploads/init", data=_form(**extra), headers=h)
    assert resp.status_code == status and detail in resp.json()["detail"]
    if setup == "existing":
        jdir = portal_env / "portal_jobs"
        assert not jdir.exists() or not any(jdir.iterdir())
    elif setup == "active":
        assert client.get("/sessions/P001/exists").json()["active_job"] is True


def test_init_replace_exists_and_archive(client, anon_client, portal_env, csrf_headers):
    p = portal_env
    assert (
        anon_client.get(
            "/sessions/P001/exists", headers={"accept": "application/json"}
        ).status_code
        == 401
    )
    s = make_session_dir(p, "P001", blocks=("grocery",))
    (s / "camera_a" / "tracks.csv").write_text("x", encoding="utf-8")

    r = client.post(
        "/uploads/init", data=_form(replace_existing="yes"), headers=csrf_headers
    )
    assert r.status_code == 200
    meta = json.loads(
        (p / "portal_jobs" / r.json()["job_id"] / "upload_meta.json").read_text("utf-8")
    )
    assert meta["replace_existing"] is True and (s / "session_metrics.csv").is_file()

    assert client.get("/sessions/P001/exists").json() == dict(
        session_id="P001", valid=True, exists=True, active_job=True, message=""
    )
    assert client.get("/sessions/P002/exists").json()["exists"] is False
    slug = client.get("/sessions/P 001/exists").json()
    assert slug["session_id"] == "P_001" and slug["exists"] is False
    res = client.get("/sessions/portal_jobs/exists").json()
    assert res["valid"] is False and "used by the portal itself" in res["message"]

    assert pa.archive_session_dir("P404") is None
    first = pa.archive_session_dir("P001", stamp="20261116_101500")
    assert first == p / "_archive" / "P001_20261116_101500" and not s.exists()
    assert (first / "camera_a" / "tracks.csv").read_text("utf-8") == "x"
    make_session_dir(p, "P001", blocks=("grocery",))
    second = pa.archive_session_dir("P001", stamp="20261116_101500")
    assert first != second and first.is_dir() and second.is_dir()
    make_session_dir(p, "P001", blocks=("grocery",))
    pd.DataFrame([{"session_id": "stray", "camera_id": "camera_a"}]).to_csv(
        p / "_archive" / "session_metrics.csv", index=False
    )
    assert [row["session_id"] for row in pa.session_rows()] == ["P001"]
    assert list(build_all_sessions_table(p)["session_id"]) == ["P001"]
    assert "_archive" not in client.get("/").text


@pytest.mark.parametrize(
    ("dur", "blocks", "detail"),
    [
        (
            2530.0,
            "grocery,13:00,13:06:00",
            'Video A task "grocery" ends at 13:06:00, but Video A is only 42:10 long. Check the task times. For 13 minutes 6 seconds, type 13:06.',
        ),
        (
            600.0,
            "grocery,9:00,10:30",
            'Video A task "grocery" ends at 10:30, but Video A is only 10:00 long. Check the task times.',
        ),
    ],
)
def test_finish_rejects_task_past_video_length(
    client,
    portal_env,
    csrf_headers,
    monkeypatch,
    no_background_job,
    dur,
    blocks,
    detail,
):
    monkeypatch.setattr(pj.subprocess, "run", make_fake_ffprobe(dur))
    jid = _upload_one(client, blocks_text_a=blocks)
    resp = client.post(f"/uploads/{jid}/finish", headers=csrf_headers)
    assert resp.status_code == 400 and resp.json()["detail"] == detail
    assert no_background_job == []
    st = pj.read_status(portal_env / "portal_jobs" / jid)
    assert st["state"] == "failed" and "long" in st["message"]


def test_finish_queues_archives_race_and_probes(
    client, portal_env, csrf_headers, monkeypatch, no_background_job
):
    p, h = portal_env, csrf_headers
    monkeypatch.setattr(pj.subprocess, "run", make_fake_ffprobe(2530.0))
    j0 = _upload_one(client, sid="P000")
    assert client.post(f"/uploads/{j0}/finish", headers=h).status_code == 200
    assert no_background_job == [j0]
    m0 = json.loads((p / "portal_jobs" / j0 / "upload_meta.json").read_text("utf-8"))
    assert m0["videos"]["camera_a"]["duration_s"] == 2530.0

    make_session_dir(p, "P001", blocks=("grocery",))
    j1 = _upload_one(client, sid="P001", replace_existing="yes")
    assert client.post(f"/uploads/{j1}/finish", headers=h).status_code == 200
    assert not (p / "P001").exists()
    arch = list((p / "_archive").iterdir())
    assert len(arch) == 1 and arch[0].name.startswith("P001_")
    assert (arch[0] / "session_metrics.csv").is_file()
    m1 = json.loads((p / "portal_jobs" / j1 / "upload_meta.json").read_text("utf-8"))
    assert m1["archived_previous_results"] == str(arch[0])

    no_background_job.clear()
    j2 = _upload_one(client, sid="P002")
    make_session_dir(p, "P002", blocks=("grocery",))
    race = client.post(f"/uploads/{j2}/finish", headers=h)
    assert race.status_code == 409 and "already has results" in race.json()["detail"]
    assert (p / "P002" / "session_metrics.csv").is_file() and no_background_job == []

    monkeypatch.setattr(pj.subprocess, "run", make_fake_ffprobe(100.0))
    make_session_dir(p, "P003", blocks=("grocery",))
    j3 = _upload_one(client, sid="P003", replace_existing="yes")
    before = set((p / "_archive").iterdir())
    assert client.post(f"/uploads/{j3}/finish", headers=h).status_code == 400
    assert (p / "P003" / "session_metrics.csv").is_file()
    assert set((p / "_archive").iterdir()) == before

    monkeypatch.setattr(pj.subprocess, "run", make_fake_ffprobe(12.5))
    assert pj.probe_video_duration(p / "a.mp4") == 12.5


@pytest.mark.parametrize(
    "state", ["running", "failed", "queued", "uploading", "complete"]
)
def test_job_page_only_shows_results_when_complete(client, portal_env, state):
    make_portal_job(portal_env, "job-001", "P001", state=state, message="msg")
    make_session_dir(portal_env, "P001", (0.9,), blocks=("grocery",))
    txt = client.get("/jobs/job-001").text
    assert ("Both people tracked, per block" in txt) is (state == "complete")
    assert ("/jobs/job-001/gaze-label" in txt) is (state == "complete")


def test_job_page_lists_dropped_parts(client, portal_env):
    jdir = make_portal_job(
        portal_env, "job-001", state="running", message="msg", with_config=False
    )
    meta = _metadata(
        ba="<b>grocery</b>,16:00,26:50",
        ea="18:06,18:21,experimenter\n18:25,20:00,experimenter",
    )
    pa._write_submission_metadata(jdir, meta)
    _has(
        client.get("/jobs/job-001").text,
        "Skipped because shorter than 10 s|b_grocery_b_part2|Video A, 18:21 to 18:25 (4 s)",
    )


INDEX_JS = Path(pa.STATIC_DIR) / "index.js"
JS_TIMES = (
    "83|83.5|13:26|75:30|1:02:03.5||-5|nan|inf|1e3|1.5:30|1:75|1:75:00|1:05:60|abc"
).split("|")


def _run_js(expr):
    src = INDEX_JS.read_text(encoding="utf-8")
    hint = next(ln for ln in src.splitlines() if "const TIME_HINT" in ln)
    body = src[src.index("// ---- Time helpers") : src.index("// ---- Rows")]
    code = f"const MIN_PART_S = {pj.MIN_PART_S};\n{hint}\n{body}\nprocess.stdout.write(JSON.stringify({expr}));"
    out = subprocess.run(
        ["node", "-e", code], capture_output=True, text=True, check=True
    )
    return json.loads(out.stdout)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_browser_time_parsing_and_split_match_server():
    js = _run_js(f"{json.dumps(JS_TIMES)}.map((t) => parseTime(t))")
    for text, ans in zip(JS_TIMES, js):
        try:
            assert ans == {"value": pj.parse_timecode(text)}, text
        except ValueError as err:
            assert ans == {"error": str(err)}, text

    wins = [(1086.0, 1101.0), (1105.0, 1200.0), (1500.0, 1700.0)]
    wjson = json.dumps([{"start": a, "end": b} for a, b in wins])
    js_split = _run_js(
        f"splitTask({{slug: 'grocery', start: 960, end: 1610}}, {wjson})"
    )
    kept, dropped = pj.split_blocks_with_min_part(
        [pj.SessionBlock("grocery", 960.0, 1610.0)],
        [pj.ExclusionWindow(a, b) for a, b in wins],
    )
    exp = sorted(
        [(b.name, b.start_s, b.end_s, False) for b in kept]
        + [(b.name, b.start_s, b.end_s, True) for b in dropped]
    )
    got = sorted((p["name"], p["start"], p["end"], p["dropped"]) for p in js_split)
    assert got == exp
