# Pipeline reference

Stage-by-stage reference for the full video → analyzable outputs pipeline. This is the doc to point an LLM at when it needs to know which CLI to invoke at which step and what inputs/outputs each one expects.

For a hand-held walkthrough, read [COLLEAGUE_QUICKSTART.md](COLLEAGUE_QUICKSTART.md) first. For column-level output schemas, read [OUTPUTS.md](OUTPUTS.md). For input formats, read [INPUTS.md](INPUTS.md).

## Pipeline at a glance

```
                                                           ┌─ video-pose-metrics ─┐
                                                           │                      │
raw video → compress → infer → filter-tracks → smooth → ──┤                      ├──→ per-block plots + CSVs
                          │                                │                      │
                          │     (optional)                 └─ video-gaze-metrics ─┘
                          │      annotate-tracks → correct-tracks
                          │
                          └──────→ video-visualize, video-visualize-3d (sanity-check overlays)
                                          │
                          gaze-infer  ─→  gaze-synchrony  ─→  gaze-plot

(separate side track)
EEG files →  eeg-sync  →  sync_results.json  (offsets for joining EEG ↔ video time)
```

## Stage table

| # | Stage | CLI | Reads | Writes |
|---|---|---|---|---|
| 1 | Compress | `video-compress-rapid` | Raw video(s) | `<name>_rapid.mp4` |
| 2 | Inference | `video-infer run` | Compressed video(s), pose model | `tracks_2d.csv`, `pose_3d.csv`, `frames/`, `manifest.json`, `intermediate/inference_raw.json` per camera; `session_summary.json` |
| 3 | Offline association (portal default) | `video-assoc` | `intermediate/detections.npz`, optional `anchors.json`, `session_config.json` | `tracks_2d_filtered.csv`, `pose_3d_filtered.csv`, `two_person_summary.json` |
| 3 (legacy) | Block-filter | `video-filter-tracks` | `tracks_2d.csv`, `pose_3d.csv` | `tracks_2d_filtered.csv`, `pose_3d_filtered.csv` |
| 3b | Annotate (optional) | `video-annotate-tracks` | `tracks_2d.csv`, `frames/` | `track_corrections.json` |
| 3c | Apply corrections | `video-correct-tracks` | `track_corrections.json`, `tracks_2d.csv`, `pose_3d.csv` | `tracks_2d_corrected.csv`, `pose_3d_corrected.csv` |
| 3d | Keypoint refinement | `video-refine-keypoints` | `tracks_2d_filtered.csv`, `pose_3d_filtered.csv`, `frames/` | `pose_3d_refined.csv`, `intermediate/visibility_cues.npz`, `keypoint_refinement_summary.json` |
| 3e | Close-contact refine (opt-in) | `video-refine-close-contact` | `pose_3d_refined.csv`, `tracks_2d_filtered.csv` | `pose_3d_rts.csv`, `close_contact_rts_summary.json` |
| 3f | Shared depth cache (opt-in) | `python -m gaze_analysis.depth_metric` | `frames/` (DA3METRIC-LARGE weights) | `intermediate/depth_cache.npz` |
| 3g | Visibility scoring | `video-score-visibility` | `pose_3d_rts.csv` / `pose_3d_refined.csv` / `pose_3d_filtered.csv`, `tracks_2d_filtered.csv`, optional `visibility_cues.npz` & `depth_cache.npz` | `pose_3d_vis.csv` |
| 4 | Interpolate (optional) | `video-interpolate` | `tracks_2d*.csv`, `pose_3d*.csv` | `tracks_2d_interpolated.csv`, `pose_3d_interpolated.csv` |
| 4b | Smooth | `video-smooth` | `tracks_2d*.csv`, `pose_3d*.csv` | `tracks_2d_smooth.csv`, `pose_3d_smooth.csv`, `smoothing_summary.json` |
| 5a | Pose metrics | `video-pose-metrics` | `pose_3d*.csv`, `session_config.json` | `pose_metrics_*.png`, per-block CSVs |
| 5b | Gaze inference | `gaze-infer` | `tracks_2d*.csv`, `pose_3d*.csv`, `frames/`, `session_config.json` | `gaze_heatmap.csv`, `gaze_heatmaps.npz` |
| 5c | Synchrony | `gaze-synchrony` | All of the above | `synchrony_metrics.csv`, `synchrony_summary.json` |
| 5d | Synchrony plot | `gaze-plot` | `synchrony_metrics.csv`, `session_config.json` | `synchrony_dashboard.png` |
| 5e | Gaze metrics | `video-gaze-metrics` | `gaze_heatmap.csv`, `gaze_heatmaps.npz`, pose/tracks, `session_config.json` | `gaze_metrics_*.png`, per-block CSV |
| 5f | Gaze snapshots | `video-gaze-snapshots` | Same as 5e + `frames/` | sample heatmap-over-frame PNGs per block |
| 5g | Session report | `video-session-report` | per-camera metrics summaries, optional `session_config.json` | `session_metrics.csv`, `task_metrics.csv`, `report.html`, optional `all_sessions_*.csv` |
| 6 | 2D overlay | `video-visualize` | `tracks_2d*.csv`, `pose_3d*.csv`, `frames/` | `<name>.mp4` |
| 6b | 3D viz | `video-visualize-3d` | `pose_3d*.csv` | PNG snapshots, optional `.mp4` |
| — | EEG sync (separate) | `eeg-sync` | OpenBCI files, video(s) | `sync_results.json`, optional `sync_timeline.png` |

`*.csv` means "any of the suffix chain": `tracks_2d.csv` → `_filtered.csv` → `_corrected.csv` → `_interpolated.csv` → `_smooth.csv` (and for pose: `_filtered.csv` → `_refined.csv` → optional `_rts.csv` → `_vis.csv` → `_interpolated.csv` → `_smooth.csv`). Most downstream CLIs take `--tracks-input` / `--pose-input` so you choose which stage's output to feed in.

---

## Stage 1 — `video-compress-rapid`

Drops file size by ≥98% so all downstream steps run in reasonable time on CPU. **Required** before inference.

```bash
video-compress-rapid \
  --video data/videos/camera_a_raw.mov \
  --video data/videos/camera_b_raw.mov \
  --output-dir data/compressed
```

Key flags: `--target-fps 10` (default), `--max-width 960` (default), `--crf 30` (default — lower = larger file, higher quality). Output filename = `<input_stem>_rapid.mp4`. Writes `rapid_compression_summary.json` in `--output-dir`.

---

## Stage 2 — `video-infer run`

End-to-end orchestrator that extracts frames, runs pose inference, and writes a per-camera output directory.

```bash
video-infer run \
  --video-a data/compressed/camera_a_raw_rapid.mp4 \
  --video-b data/compressed/camera_b_raw_rapid.mp4 \
  --inference-backend ultralytics \
  --ultralytics-model-path yolo11m-pose.pt \
  --tracker-backend roboflow \
  --tracker-name bytetrack \
  --max-persons 4 \
  --frame-rate 5 \
  --device auto \
  --skip-compress \
  --output-dir data/output \
  --session-id P001c
```

| Flag | Default | Notes |
|---|---|---|
| `--video-a` (req) / `--video-b` | — | Source videos (use compressed paths + `--skip-compress`). |
| `--output-dir` | `data/output` | Per-session subdir is created. |
| `--session-id` | `session_YYYYMMDD_HHMMSS` | Subfolder name. |
| `--device` | `auto` | `auto` → CUDA > MPS > CPU. Also accepts `cpu`, `cuda`, `cuda:<N>` (e.g. `cuda:0`, `cuda:1` to pin a specific GPU), or `mps`. With 2+ CUDA GPUs and `auto`/`cuda`, parallel cameras are automatically pinned to `cuda:0`, `cuda:1`, etc. |
| `--inference-backend` | `sam3d` | `sam3d`, `ultralytics`, or `rtmlib`. |
| `--frame-rate` | `5.0` | Inference fps. Lower = faster, less data. |
| `--max-persons` | `2` | Upper bound on simultaneous tracks. Set to `4` when extra people may briefly appear; prune later with `video-filter-tracks`. |
| `--enforce-exact-person-count` | False | Drops frames that don't have exactly `--max-persons` detections. Off by default. |
| `--skip-compress` | False | Skip stage 1 if your inputs are already compressed. |

### Backends

| Backend | Output | Reads | When to use |
|---|---|---|---|
| `ultralytics` | 2D keypoints (`pose_3d.csv` is 2D when `z_m=0.0`) | `--ultralytics-model-path` (e.g. `yolo11m-pose.pt`) | **Default for the colleague workflow.** CPU-friendly. |
| `sam3d` | True 3D keypoints in metres | `--checkpoint-path`, `--mhr-path` (SAM-3D weights) | When you need 3D coordinates. Slower; requires the `third_party/sam-3d-body` submodule. |
| `rtmlib` | 2D (Body) or 3D (Wholebody3d) via onnxruntime | (downloads weights on first run) | Alternative if Ultralytics quality is poor. Set `--rtmlib-3d` for 3D output. |

### Trackers

| Tracker | Behaviour |
|---|---|
| `--tracker-backend internal` | Two-person heuristic: parent = largest bbox at frame 0, then IoU continuity. Only suitable when `--max-persons 2` and detections are clean. |
| `--tracker-backend roboflow --tracker-name bytetrack` | ByteTrack with `lost_track_buffer=60` (frames). Recommended for `--max-persons > 2` or any session with possible occlusions. |
| `--tracker-backend offline` | **Portal default (2 people).** Caches every detection down to conf 0.05 with keypoints and a ReID embedding (`intermediate/detections.npz`), then solves parent/child over the whole recording (`src/video_inference/offline_assoc.py`). Without anchors the taller person is the parent. Requires `--max-persons 2`. |

With the offline tracker, re-solve identities with anchor labels and write the
filtered CSVs directly (this replaces `video-filter-tracks`):

```bash
video-assoc \
  --camera-dir <camera_dir> \
  --anchors-json anchors.json \
  --session-config session_config.json \
  --camera-id camera_a
# -> tracks_2d_filtered.csv, pose_3d_filtered.csv, two_person_summary.json

video-refine-keypoints --camera-dir <camera_dir>
# -> pose_3d_refined.csv + intermediate/visibility_cues.npz (ViTPose-Large keypoints + heatmap uncertainty cues)
```

(`python -m video_inference.offline_assoc` and `python -m video_inference.topdown_refine` are equivalent module entry points.)

Optional `video-assoc` flags:

| Flag | Default | Notes |
|---|---|---|
| `--session-config` | None | Optional `session_config.json` providing per-camera `extra_person_windows_by_camera` so tracklets never link across exclusion windows. |
| `--camera-id` | `<camera_dir>` name | Camera key to look up inside `--session-config`. |
| `--reid-model` | `osnet` | Opt-in ReID representation: `osnet` (from cache), `siglip2`, or `hybrid`. |
| `--siglip2-clutter-gate` | False | Opt-in SigLIP 2 4-negative clutter bank gate to suppress static background objects (tuned with `--siglip2-model` and `--clutter-bank-thr`, default `0.25`). |

`anchors.json` is the portal's format: a list of `{frame_idx, parent_track_id,
child_track_id}` (or `{frame_idx, skipped: true}`) referring to `tracks_2d.csv`.
Benchmark and rationale: `docs/plans/pose-quality-overhaul_261009.md`.

### Close-contact refinement (opt-in) — `video-refine-close-contact`

Opt-in post-processing for overlapping/hugging dyads (bidirectional SAM 2.1 + Mask-Gated ViTPose-plus-Large + bone-length/velocity outlier gating and zero-lag bidirectional RTS Kalman smoothing; module `video_inference.close_contact`):

```bash
video-refine-close-contact \
  --camera-dir <camera_dir> \
  --pose-input pose_3d_refined.csv \
  --tracks-input tracks_2d_filtered.csv \
  --pose-output pose_3d_rts.csv
```

Writes `pose_3d_rts.csv` and `close_contact_rts_summary.json` (tuning flags: `--bone-ratio-thresh`, `--vel-body-h-thresh`, `--sigma`, `--q-acc`).

### Shared depth cache (opt-in) — `python -m gaze_analysis.depth_metric`

When local `DA3METRIC-LARGE` weights are installed and CV26 is enabled, the portal computes a compact `float16` per-frame depth cache **once** per camera and shares it with both `video-score-visibility` (Tier-2 depth occlusion) and `video-gaze-metrics --depth-gate` (3D partner-gaze gating):

```bash
python -m gaze_analysis.depth_metric \
  --camera-dir <camera_dir> \
  --frames-dir <camera_dir>/frames \
  --output <camera_dir>/intermediate/depth_cache.npz \
  --depth-model models/hf_models/DA3METRIC-LARGE \
  --device auto
```

### Multi-cue visibility scoring — `video-score-visibility`

Pure-CPU calibrated visibility scoring (`python -m video_inference.visibility`, `VISIBILITY_VERSION = "1.0.0"`). Combines Tier 1 cues (ViTPose heatmap uncertainty, cross-model disagreement, frame-edge OOB kill, lower-body bbox containment, 5-pillar toddler-safe kinematic gate) with optional Tier 2 (`intermediate/depth_cache.npz`) and Tier 3 (SAM 2.1 mask cues). Works cleanly with zero ML weights or GPU.

```bash
video-score-visibility \
  --camera-dir <camera_dir> \
  --pose-input pose_3d_refined.csv \
  --tracks-input tracks_2d_filtered.csv \
  --output pose_3d_vis.csv \
  --visibility-cues intermediate/visibility_cues.npz \
  --depth-cache intermediate/depth_cache.npz \
  --image-size 960x540 \
  --promote-to-confidence
```

Writes `pose_3d_vis.csv` with additive `visibility_score`, `vis_state` (`visible`, `inferred`, `occluded`, `out_of_frame`), and `raw_keypoint_confidence` columns. Passing `--promote-to-confidence` (portal default) copies `visibility_score` into `keypoint_confidence` while preserving the original score in `raw_keypoint_confidence`.

### Per-camera outputs

```
<output-dir>/<session_id>/<camera>/
  manifest.json
  tracks_2d.csv
  pose_3d.csv
  frames/frame_000001.jpg ...
  intermediate/inference_raw.json
```

Plus session-level `session_summary.json`.

Schema details: [OUTPUTS.md](OUTPUTS.md).

---

## Stage 3 — `video-filter-tracks`

Keeps only the two (or `--n-keep`) most persistent tracks within each named block, and assigns `track_id=0` to the larger person (parent) and `track_id=1` to the smaller (child) by mean bbox area within that block.

```bash
video-filter-tracks \
  --session-dir data/output/P001c \
  --camera camera_a \
  --blocks "grocery_free_play,13:26,23:40;synchrony_intervention,27:56,28:45;storybook_reading,29:22,37:06" \
  --source-fps 5.0 \
  --n-keep 2
```

| Flag | Default | Notes |
|---|---|---|
| `--session-dir` (req) | — | The `<output-dir>/<session_id>` from stage 2. |
| `--camera` | `camera_a` | |
| `--blocks` (req) | — | `name,start,end;name,start,end` — times in `MM:SS` or `HH:MM:SS`. Must match `session_blocks` in `session_config.json`. |
| `--source-fps` | `30.0` | **Set this to match the `--frame-rate` from stage 2.** It's how time strings convert to frame indices. |
| `--n-keep` | `2` | Top-N tracks per block. Use `2` for parent + child. |

Outputs in the camera dir: `tracks_2d_filtered.csv`, `pose_3d_filtered.csv` (if `pose_3d.csv` exists). Frames outside any block are dropped.

**Caveat**: assignment is per-block by mean bbox area. If the parent is sometimes physically smaller in frame than the child (e.g. parent sitting, child standing close to camera), assignment may flip between blocks. In that case use the annotator (stage 3b) to enforce a global mapping.

---

## Stage 3b — `video-annotate-tracks` (optional)

Interactive OpenCV viewer for click-to-reassign correction of track IDs.

```bash
video-annotate-tracks \
  --session-dir data/output/P001c \
  --camera camera_a \
  --start-time 8:00 --end-time 9:00 \
  --display-fps 5.0
```

Controls in-window:

| Key | Action |
|---|---|
| Click bbox | Select |
| `0` / `1` / `2` / `3` | Assign track_id to selected bbox |
| `P` | Propagate corrections forward (IoU continuity) |
| `S` | Save `track_corrections.json` |
| `←`/`→` or `A`/`D` | ±1 frame |
| `↑`/`↓` or `W`/`S` | ±30 frames (~1 s at 30 fps) |
| `[` / `]` | ±1 minute |
| `N` / `B` | ±keyframe interval (default 60 s) |
| `Q` / `Esc` | Quit (auto-saves) |

Writes `track_corrections.json` in the camera dir.

---

## Stage 3c — `video-correct-tracks`

Applies the corrections JSON. Per-frame remap is atomic (handles `0↔1` swaps correctly).

```bash
video-correct-tracks --session-dir data/output/P001c --camera camera_a
```

Writes `tracks_2d_corrected.csv`, `pose_3d_corrected.csv`. Use these as inputs to subsequent stages with `--tracks-input` / `--pose-input`.

---

## Stage 4 — `video-interpolate` (optional)

Fills short gaps (at most `--max-gap-seconds`, default 1 s) by straight-line interpolation at the extracted frame times listed in `frames/frame_index.csv`. Longer gaps stay empty, and filling never crosses from one block into another. Pose bridging requires both bracketing endpoints to have visibility/confidence `>= --min-endpoint-conf` (default `0.30`); occluded endpoints emit finite nearest-observation rows with confidence `0.0` and `vis_state = "occluded"`, while valid bridged rows get `fill_confidence = 0.0`, `interpolated = True`, and `vis_state = "inferred"`. Preserves `visibility_score`, `vis_state`, and `raw_keypoint_confidence`.

```bash
video-interpolate \
  --camera-dir data/output/P001c/camera_a \
  --target-fps 8 \
  --tracks-input tracks_2d.csv \
  --pose-input pose_3d.csv
```

---

## Stage 4b — `video-smooth`

Zero-bleed visibility-weighted bidirectional EMA. Uses `visibility_score` when present (otherwise `keypoint_confidence`): visible observed keypoints above `--conf-gate` pass through untouched; un-infilled `occluded` / `out_of_frame` frames get weight `0.0` and split the EMA so they cause zero bleed into adjacent visible frames; short (`<= 1 s`) valid low-confidence dips are infilled (never inflating confidence) and smoothly filtered with time constant `--tau`. The recommended cleanup before metrics.

```bash
video-smooth \
  --camera-dir data/output/P001c/camera_a \
  --tau 0.15 \
  --conf-gate 0.3 \
  --pose-input pose_3d_filtered.csv \
  --tracks-input tracks_2d_filtered.csv
```

Writes `pose_3d_smooth.csv`, `tracks_2d_smooth.csv`, `smoothing_summary.json`.

> **Footgun**: `video-smooth --pose-input` defaults to `pose_3d_interpolated.csv` (expects you ran stage 4 first). Pass it explicitly to point at whichever upstream file you actually have.

---

## Stage 5a — `video-pose-metrics`

Per-block torso proximity and movement cross-correlation between parent and child.

```bash
video-pose-metrics \
  --camera-dir data/output/P001c/camera_a \
  --session-config session_config.json \
  --pose-input pose_3d_smooth.csv \
  --xcorr-window 5.0 \
  --xcorr-max-lag 2.0
```

Pass `--camera-id`: each camera uses its own blocks (`session_blocks_by_camera` in `session_config.json`, falling back to `session_blocks`). Writes `pose_metrics_summary.json` (per block, stamped with `metrics_version` = `METRICS_VERSION` and `visibility_version`, including tracking coverage `frames_with_both`/`coverage_both`/`low_coverage` and additive visibility diagnostics `upper_body_vis_*`/`lower_body_vis_*`/`hip_vis_*`), `pose_metrics_proximity.csv`, `pose_metrics_sync.csv`, `pose_metrics_task_sync_chance.csv`, `pose_metrics_xcorr.csv`, and plots.

---

## Stage 5b–d — gaze

Three CLIs run in order: `gaze-infer` → `gaze-synchrony` → `gaze-plot`. `gaze-infer` runs PaGE ViT-B (weights from Hugging Face at a pinned revision; `uv sync --extra gaze`). `gaze-infer-gazelle` runs the previous model, Gaze-LLE, with the same outputs. PaGE was preferred in a blind side-by-side on 50 random lab frames and has lower published error on the ChildPlay child-gaze benchmark. Head boxes are normalized by the real frame size read from `frames/`.

```bash
gaze-infer \
  --camera-dir data/output/P001c/camera_a \
  --session-config session_config.json \
  --pose-input pose_3d_smooth.csv \
  --tracks-input tracks_2d_smooth.csv \
  --device auto

gaze-synchrony \
  --camera-dir data/output/P001c/camera_a \
  --session-config session_config.json \
  --pose-input pose_3d_smooth.csv \
  --tracks-input tracks_2d_smooth.csv

gaze-plot \
  --camera-dir data/output/P001c/camera_a \
  --session-config session_config.json
```

`gaze-infer` writes `gaze_heatmap.csv` (per-frame scalars) and `gaze_heatmaps.npz` (64×64 heatmaps). Images are found through `frames/frame_index.csv` by time, so gaze covers every block.
`gaze-synchrony` writes `synchrony_metrics.csv` (one row per frame, all four metrics) and `synchrony_summary.json`.
`gaze-plot` writes `synchrony_dashboard.png` (4-panel, shaded by `session_blocks` colors).

---

## Stage 5e — `video-gaze-metrics`

Per-block gaze category shares, each with a chance level (child's gaze shifted 60 s), and gaze convergence. Categories: mutual gaze, joint attention, parent watching, child watching, both watching, independent, unknown. Rules are in [`OUTPUTS.md`](OUTPUTS.md#synchrony_metricscsv).

```bash
video-gaze-metrics \
  --camera-dir data/output/P001c/camera_a \
  --session-config session_config.json \
  --pose-input pose_3d_smooth.csv \
  --tracks-input tracks_2d_smooth.csv
```

Optional flags:

- `--depth-gate`: opt-in 3D metric depth gating (DA3METRIC-LARGE) to filter false-positive partner-gaze hits where the gaze target depth differs from the partner's depth beyond the threshold (default `0.20` m).
- `--depth-cache <path>`: reuse a precomputed `intermediate/depth_cache.npz` (shared with `video-score-visibility`) so `DA3METRIC-LARGE` never runs a second time.
- `--save-depth-cache <path>`: save freshly predicted depth maps into `intermediate/depth_cache.npz` when running DA3 directly.

> **Defaults**: `video-gaze-metrics` and `video-gaze-snapshots` default to `--pose-input pose_3d_smooth.csv` and `--tracks-input tracks_2d_smooth.csv`. Pass them explicitly if you want to evaluate an earlier stage in the suffix chain.

Writes `gaze_metrics_summary.json`, `gaze_metrics_categories.csv`, `gaze_metrics_convergence.csv`, and plots.

After every camera is done, generate the session report and study tables:

```bash
video-session-report \
  --session-dir data/output/P001c \
  --session-config data/output/P001c/session_config.json \
  --all-sessions-root data/output \
  --latest-only
```

Writes `session_metrics.csv`, `task_metrics.csv`, `report.html`, and (when `--all-sessions-root` is given) the study-wide `all_sessions_metrics.csv` and `all_sessions_task_metrics.csv`. Optional flags:
- `--session-config <path>`: path to `session_config.json` (defaults to `<session-dir>/session_config.json` when present) so `task_metrics.csv` reports `excluded_seconds`.
- `--latest-only`: keep only the latest revision per participant (e.g. `v4` over `v3`) when rebuilding the study-wide tables.

---

## Stage 5f — `video-gaze-snapshots`

Samples N frames per block and renders the gaze heatmap overlaid on the source frame. Useful for sanity-checking that gaze actually landed where it claims.

```bash
video-gaze-snapshots \
  --camera-dir data/output/P001c/camera_a \
  --session-config session_config.json \
  --pose-input pose_3d_smooth.csv \
  --tracks-input tracks_2d_smooth.csv \
  --n-samples 8 \
  --output-dir block_checks
```

---

## Stage 6 — overlay videos

`video-visualize` renders 2D pose + bboxes onto the original frames:

```bash
video-visualize \
  --camera-dir data/output/P001c/camera_a \
  --output-video data/output/P001c/camera_a/overlay.mp4 \
  --tracks-csv tracks_2d_smooth.csv \
  --pose-csv pose_3d_smooth.csv \
  --visibility-mode clean \
  --output-fps 12
```

Visibility display options:
- `--visibility-mode clean` *(default, portal view)*: hides `occluded` / `out_of_frame` keypoints rather than drawing guessed limbs, and renders short (`<= 1 s`) `inferred` / `interpolated` bridges muted with dashed bones and hollow rings.
- `--visibility-mode debug` (or `--show-occluded` shortcut): also renders occluded keypoints as faint dashed rings and bones for technical QA.
- `--keypoint-conf-thresh <float>`: optional flat threshold overriding per-region visibility gating (`0.0` draws every keypoint).

`video-visualize-3d` renders 3D skeletons in matplotlib (headless), as PNG snapshots + optional MP4:

```bash
video-visualize-3d \
  --pose-csv data/output/P001c/camera_a/pose_3d_smooth.csv \
  --output-dir data/output/P001c/camera_a/viz_3d \
  --output-video data/output/P001c/camera_a/viz_3d/skeleton.mp4 \
  --snapshot-interval 30 \
  --rotate
```

---

## EEG sync (separate workflow)

Run `eeg-sync` from the repo root for an interactive walkthrough that produces `sync_results.json`. This is independent of the video pipeline — its only output (offsets in seconds) is what you use later to convert between EEG time and video time. Full walkthrough in the top-level [README](../README.md#optional-eeg-video-synchronization).
