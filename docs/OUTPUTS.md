# Outputs

What lives where after a pipeline run, with column dictionaries for every CSV. Use this to understand what to load into pandas/R/Excel and what each column means.

## Directory layout per session

```
data/output/<session_id>/
├── session_summary.json                  # written by video-infer run
├── session_metrics.csv                   # ← `video-session-report`: one row per camera × block
├── task_metrics.csv                      # ← `video-session-report`: one row per camera × task (parts rejoined)
├── report.html                           # ← `video-session-report`: one-page summary (start here)
└── <camera>/                             # camera_a, camera_b
    ├── manifest.json                     # provenance + assumptions
    ├── frames/                           # extracted JPGs
    │   └── frame_000001.jpg, ...
    ├── intermediate/
    │   ├── inference_raw.json            # backend's raw output (pre-tracking)
    │   ├── detections.npz                # offline tracker: every detection + ReID embedding (+ optional clutter_scores, window_names, rle_sigma)
    │   ├── visibility_cues.npz           # ← `video-refine-keypoints`: ViTPose 64×48 heatmap uncertainty cues + cross-model disagreement
    │   └── depth_cache.npz               # ← optional `gaze_analysis.depth_metric`: compact float16 DA3METRIC-LARGE maps shared by visibility + gaze
    │
    ├── tracks_2d.csv                     # ← raw output of `video-infer`
    ├── pose_3d.csv
    │
    ├── tracks_2d_filtered.csv            # ← after `video-filter-tracks` or `video-assoc`
    ├── pose_3d_filtered.csv
    ├── two_person_summary.json           # ← `video-assoc`: frames with parent / child / both
    ├── pose_3d_refined.csv               # ← `video-refine-keypoints`: ViTPose-refined keypoints
    ├── keypoint_refinement_summary.json
    ├── pose_3d_rts.csv                   # ← optional `video-refine-close-contact`: close-contact RTS-smoothed keypoints
    ├── close_contact_rts_summary.json
    ├── pose_3d_vis.csv                   # ← `video-score-visibility`: calibrated multi-cue visibility + promoted confidence
    │
    ├── track_corrections.json            # ← after `video-annotate-tracks`
    ├── tracks_2d_corrected.csv           # ← after `video-correct-tracks`
    ├── pose_3d_corrected.csv
    │
    ├── tracks_2d_interpolated.csv        # ← after `video-interpolate`
    ├── pose_3d_interpolated.csv
    │
    ├── tracks_2d_smooth.csv              # ← after `video-smooth`
    ├── pose_3d_smooth.csv
    ├── smoothing_summary.json
    │
    ├── gaze_heatmap.csv                  # ← after `gaze-infer`
    ├── gaze_heatmaps.npz
    │
    ├── synchrony_metrics.csv             # ← after `gaze-synchrony`
    ├── synchrony_summary.json
    ├── synchrony_dashboard.png           # ← after `gaze-plot`
    │
    ├── pose_metrics_summary.json         # ← `video-pose-metrics`: per block, incl. coverage
    ├── pose_metrics_proximity.csv
    ├── pose_metrics_sync.csv
    ├── pose_metrics_task_sync_chance.csv # ← synchrony chance level per task (parts joined)
    ├── pose_metrics_xcorr.csv
    ├── pose_proximity.png / pose_synchrony.png (+ .svg)
    ├── gaze_metrics_summary.json         # ← `video-gaze-metrics`: per block, with chance levels
    ├── gaze_metrics_categories.csv
    ├── gaze_metrics_convergence.csv
    ├── gaze_categories.png / gaze_convergence.png (+ .svg)
    ├── gaze_labels.json                  # ← optional portal gaze labels (human coding)
    ├── overlay_<block>.mp4, overlay_<block>_end.mp4   # ← portal overlay clips (H.264 MP4)
    │
    ├── block_checks/                     # ← after `video-gaze-snapshots`
    │   └── <block>_sample_*.png
    │
    └── <user-chosen>.mp4                 # ← after `video-visualize` (path is whatever you pass to --output-video)
    └── <user-chosen>/                    # ← after `video-visualize-3d` (path is whatever you pass to --output-dir)
```

Files only exist after the stage that produces them. Earlier-stage files are never overwritten — each cleanup stage writes a new suffix.

> **Always pass `--pose-input` and `--tracks-input` explicitly** to downstream CLIs. Defaults differ across modules (`video-smooth` expects `_interpolated.csv`, while `video-gaze-metrics` and `video-gaze-snapshots` expect `pose_3d_smooth.csv` / `tracks_2d_smooth.csv`). Pick the suffix you actually have on disk and pass it.

---

## `manifest.json`

| Key | Type | Notes |
|---|---|---|
| `schema_version` | string | e.g. `"1.0"`. |
| `session_id` | string | Matches the session subfolder name. |
| `source_videos` | object | `{camera_a: <path>, camera_b: <path>}`. |
| `assumptions.max_persons` | int (≥1) | What `--max-persons` was set to. |
| `assumptions.enforce_exact_person_count` | bool | |
| `outputs.tracks_2d` | string | Relative path. |
| `outputs.pose_3d` | string | Relative path. |

Validated by `video_inference.schema.validate_session_output`.

---

## `intermediate/detections.npz`

Written by `video-infer run --tracker-backend offline` (read by `video-assoc`). Flat compressed NumPy archive of every person detection in the camera:

| Array | Shape | Notes |
|---|---|---|
| `frame_idx`, `timestamp_s` | `(F,)` | Frame index and source-video timestamp per frame. |
| `offsets` | `(F + 1,)` | Row slices: frame `i`'s detections are `offsets[i]:offsets[i + 1]`. |
| `boxes` | `(N, 4)` | Detection bounding boxes `(x1, y1, x2, y2)` in pixels. |
| `conf` | `(N,)` | Detection confidence (`0..1`). |
| `keypoints` | `(N, 17, 3)` | COCO-17 keypoints `(x, y, conf)`. |
| `embeddings` | `(N, D)` | L2-normalized appearance embeddings. |
| `image_size` | `(2,)` | Frame `(width, height)` in pixels. |
| `clutter_scores` *(optional)* | `(N,)` | SigLIP 2 person-vs-clutter bank probability (`P(person_bank)`) when clutter scoring is enabled. Omitted in legacy/OSNet-only caches. |
| `window_names` *(optional)* | `(F,)` | Per-frame analysis window name (`str`) so association never links tracklets across disconnected windows. Omitted in legacy caches. |
| `rle_sigma` *(optional)* | `(N, 17, 2)` | `float16` per-keypoint YOLO26 RLE uncertainty `(sigma_x, sigma_y)` when available. |

---

## `intermediate/visibility_cues.npz`

Written by `video-refine-keypoints` (`src/video_inference/topdown_refine.py`) and read by `video-score-visibility` (`src/video_inference/visibility.py`). Stores ViTPose-Large 64×48 heatmap uncertainty cues and cross-model disagreement per tracked `(frame_idx, track_id)`:

| Array | Shape | Notes |
|---|---|---|
| `frame_idx`, `track_id` | `(M,)` | Frame index and canonical track ID (`0=parent`, `1=child`). |
| `vit_peak` | `(M, 17)` | Peak ViTPose heatmap value per keypoint (`float32`). |
| `hess_curv` | `(M, 17)` | Local DARK Hessian curvature at the heatmap peak (sharp peaks have high curvature). |
| `mass_5x5` | `(M, 17)` | Fraction of positive heatmap mass inside the 5×5 neighborhood around the peak. |
| `second_peak_ratio` | `(M, 17)` | Ratio of secondary peak to primary peak (catches bimodal / partner-bleed heatmaps). |
| `entropy_relu` | `(M, 17)` | Normalized entropy of positive heatmap mass. |
| `hm_border_dist` | `(M, 17)` | Distance in heatmap cells from the peak to the nearest crop border. |
| `d_yv` | `(M, 17)` | Euclidean pixel disagreement between YOLO and ViTPose predictions per keypoint. |
| `image_size` | `(2,)` | Source frame `(width, height)` in pixels. |

---

## `intermediate/depth_cache.npz`

Written once per camera by `python -m gaze_analysis.depth_metric` (when local `DA3METRIC-LARGE` weights exist and CV26 is enabled) and shared by BOTH `video-score-visibility` (Tier-2 asymmetric depth occlusion) and `video-gaze-metrics --depth-gate` (3D partner-gaze gating) so `DA3METRIC-LARGE` runs once per camera:

| Array | Shape | Notes |
|---|---|---|
| `frame_idx` | `(K,)` | Sorted frame indices (`int32`). |
| `depth_maps` | `(K, H_c, W_c)` | Compact `float16` metric depth maps in metres, downsampled to at most `max_width = 240` px preserving aspect ratio. |
| `orig_size` | `(2,)` | Source frame `(width, height)` in pixels used to scale coordinates cleanly back to `depth_maps`. |

---

## `tracks_2d.csv`

Per-frame bounding boxes. One row per (frame, person).

| Column | Type | Description |
|---|---|---|
| `frame_idx` | int | Sequential frame index, starts at 0. |
| `timestamp_s` | float | Seconds from video start (= `frame_idx / fps`). |
| `track_id` | int | `0..max_persons-1`. |
| `track_label` | string | Human-readable: `parent`/`child` in 2-person mode, or `person_XX` otherwise. Stable per `track_id` within a run. |
| `bbox_x1`, `bbox_y1`, `bbox_x2`, `bbox_y2` | float | Pixel coordinates in the **compressed** video frame. |
| `track_confidence` | float | `0..1`. Detection score. |

Constraints (enforced by `schema.validate_session_output`):
- No duplicate `(frame_idx, track_id)`.
- Each frame has 1..`max_persons` rows (or exactly `max_persons` when `--enforce-exact-person-count`).
- `track_id` ↔ `track_label` mapping is consistent across the file.

---

## `pose_3d.csv`

Per-keypoint pose data. **Despite the name, columns hold whatever the backend produced** — 2D keypoints from the Ultralytics or RTMLib `Body` backends use `z_m=0.0`; only `sam3d` and `rtmlib --rtmlib-3d` produce real depth.

| Column | Type | Description |
|---|---|---|
| `frame_idx` | int | Same as `tracks_2d.csv`. |
| `timestamp_s` | float | |
| `track_id` | int | Joins to `tracks_2d.csv`. |
| `track_label` | string | |
| `keypoint_name` | string | `kp_000`..`kp_016` — COCO-17 ordering: `0=nose, 1=L-eye, 2=R-eye, 3=L-ear, 4=R-ear, 5=L-shoulder, 6=R-shoulder, 7=L-elbow, 8=R-elbow, 9=L-wrist, 10=R-wrist, 11=L-hip, 12=R-hip, 13=L-knee, 14=R-knee, 15=L-ankle, 16=R-ankle`. |
| `x_m`, `y_m`, `z_m` | float | Coordinates. For 2D backends these are pixels in the compressed-video frame and `z_m=0.0` everywhere. For 3D backends, metres in camera space. |
| `keypoint_confidence` | float | `0..1`. From `pose_3d_vis.csv` onward (when run with `--promote-to-confidence`, the portal default), holds the calibrated `visibility_score` while the detector's original score is kept in `raw_keypoint_confidence`. |

Additive columns present from `pose_3d_vis.csv` onward (preserved through `pose_3d_interpolated.csv` and `pose_3d_smooth.csv`; older runs without these columns remain fully readable):

| Column | Type | Description |
|---|---|---|
| `visibility_score` | float | Calibrated multi-cue per-keypoint visibility in `[0, 1]` combining Tier 1 (heatmap uncertainty, cross-model disagreement, frame-edge OOB kill, lower-body bbox containment, 5-pillar toddler-safe kinematic gate) plus optional Tier 2 (DA3 depth occlusion) and Tier 3 (SAM 2.1 mask containment). |
| `vis_state` | string | Categorical visibility state: `visible` (score ≥ 0.30), `inferred` (valid short `<= 1 s` bridged/infilled gap between visible endpoints), `occluded`, or `out_of_frame`. |
| `raw_keypoint_confidence` | float | Original pre-calibration detector confidence (`0..1`) preserved losslessly when `--promote-to-confidence` updates `keypoint_confidence`. |
| `interpolated` | bool | Added from `pose_3d_interpolated.csv` onward: `True` when the row was short-gap bridged (`<= 1 s`) or short-infilled rather than directly observed. |

Constraints:
- No duplicate `(frame_idx, track_id, keypoint_name)`.
- All coordinates finite (lossless coordinates even on `occluded` / `out_of_frame` rows).

Downstream pose files in the suffix chain — `pose_3d_filtered.csv` → `pose_3d_refined.csv` → (optional `pose_3d_rts.csv`) → `pose_3d_vis.csv` → `pose_3d_interpolated.csv` → `pose_3d_smooth.csv` — share this schema; each stage writes a new file without overwriting earlier ones.

---

## `gaze_heatmap.csv`

Written by `gaze-infer` (PaGE ViT-B; `gaze-infer-gazelle` writes the same
format with Gaze-LLE). One row per (frame, person). `gaze_summary.json` records
the model, its pinned revision, and the frame size used.

| Column | Type | Description |
|---|---|---|
| `frame_idx` | int | |
| `timestamp_s` | float | |
| `track_id` | int | |
| `gaze_peak_x` | float | Gaze target x as a **fraction of image width** (`0..1`; argmax of the 64×64 heatmap). |
| `gaze_peak_y` | float | Gaze target y as a fraction of image height. |
| `gaze_peak_value` | float | Peak heatmap intensity (`0..1`). |
| `inout_score` | float | Probability the gaze target is inside the image (`0..1`; <0.5 = likely looking out of view). |
| `head_source` | string | `keypoints` (head bbox derived from face keypoints) or `bbox_fallback` (top 30% of body bbox when face keypoints are low-confidence). |

Companion file `gaze_heatmaps.npz` holds the full 64×64 heatmaps stored as `float16` to cut file size in half while remaining backward-compatible with `float32` readers (cast with `.astype(np.float32, copy=False)` when needed). Load with `np.load(...)["heatmaps"]` — shape `(N, 64, 64)` aligned to the CSV rows, with matching `keys` (`f<frame_idx>_t<track_id>`).

---

## `synchrony_metrics.csv`

Written by `gaze-synchrony`. One row per frame (parent and child collapsed into pairwise metrics).

| Column | Type | Description |
|---|---|---|
| `frame_idx` | int | |
| `timestamp_s` | float | |
| `torso_distance_px` | float | Euclidean distance between parent and child torso centroids in compressed-frame pixels. Torso centroids use visibility/confidence-gated `adaptive_offset`: 4-joint shoulder+hip mean when all four pass (`>= 0.30`), or `mid_shoulder + 0.5 * median(mid_hip - mid_shoulder)` when hips are occluded (and symmetric `mid_hip - 0.5 * offset` when shoulders are occluded), eliminating vertical centroid jumps on hip dropout. |
| `gaze_category` | string | One of the categories below. |
| `gaze_convergence_score` | float | Overlap of the parent's and child's gaze heatmaps after removing their background (`0` = disjoint, `1` = identical). |

Gaze categories (`src/gaze_analysis/gaze_categories.py`). Each person's gaze point
is placed relative to the other person's boxes, in pixels:

| Category | Rule |
|---|---|
| `mutual_gaze` | Each gaze point lands on the other's face (head box enlarged 1.5×). |
| `parent_watching` / `child_watching` | One gaze point lands on the other (face or body); the other's does not land back. |
| `both_watching` | Each looks at the other, not face to face. |
| `joint_attention` | Both look at something in view, neither at the other, gaze points within 1.5 mean head-heights. |
| `independent` | Both look at different things in view. |
| `unknown` | A gaze is out of view (`inout_score` < 0.5) or a box is missing. |

Single-frame category changes are absorbed into the surrounding category.

Plus a windowed cross-correlation table under `synchrony_summary.json`:

```json
{
  "movement_xcorr": [
    {"window_start_s": 0.0, "window_end_s": 5.0, "peak_xcorr": 0.42, "peak_lag_s": 0.2},
    ...
  ]
}
```

---

## Per-block metrics

`video-pose-metrics` writes `pose_metrics_summary.json`: one object per block on
that camera's own clock.

| Key | Description |
|---|---|
| `block`, `block_start_s`, `block_end_s`, `block_frames` | The block and its length in frames. |
| `frames_with_parent`, `frames_with_child`, `frames_with_both` | Frames in which each person (or both) was tracked. |
| `coverage_both` | `frames_with_both / block_frames`. All dyad metrics use only those frames. |
| `low_coverage` | `true` when `coverage_both` < 0.5: interpret the block's metrics with care. |
| `proximity_mean/std/median/n_frames` | Torso distance (pixels). Pixels depend on zoom and camera distance: do not compare across cameras. |
| `body_scale_px`, `proximity_scaled_mean/median` | **Torso-normalized distance.** The ruler `body_scale_px` is the average of the parent's and the child's median torso length (mid-shoulder to mid-hip, pixels), measured once per camera over all frames with both people tracked, using only frames where all four torso joints have confidence >= 0.5. `proximity_scaled_*` is the torso distance divided by it. It is not a physical distance. One ruler per camera keeps the contrast between tasks the same as in pixels. In 1011-1020 it reduced the overall difference between the two camera views (median A/B ratio of task medians 1.45 in pixels, 0.97 normalized; 9 dyad-tasks with >= 120 s on both cameras) but not the spread around it, because it cannot correct viewing angle, people moving nearer or farther, or lens distortion: a 2D camera does not see distance toward or away from itself. In 1018 grocery, frame-by-frame distance from the two cameras correlated at best r = 0.40 (best offset 23 s). Use one camera per dyad and include camera as a fixed effect. Runs before 2026-11-25 lack these columns until pose metrics are re-run. |
| `valid_seconds_both`, `n_segments`, `longest_segment_s` | Seconds with both people tracked, the number of unbroken stretches of such frames, and the longest one. |
| `quality_verdict`, `quality_reasons` | Data check and recommended inclusion rule: `insufficient` (both people tracked < 2 min), `check` (coverage < 50% or fewer than 10 synchrony windows; synchrony is then not shown in the report), else `usable`. Basis (1011-1020): a 2 min sample ranks dyads' distance like the full task at r = 0.85; 10 synchrony windows give r ~ 0.87 (3 windows r = 0.66). Always also check the overlay clips. Thresholds are `MIN_VALID_SECONDS`, `LOW_COVERAGE_THRESHOLD`, `MIN_SYNC_WINDOWS` in `src/video_analysis/pose_metrics.py`. Also in `task_metrics.csv`, from pooled values. |
| `sync_mean/std`, `sync_n_windows` | **Movement synchrony (the reported measure).** Each person's whole-body motion energy (mean speed across all 17 keypoints with `visibility_score` / `keypoint_confidence >= 0.30`, preserving visible legs and retaining valid short `<= 1 s` `inferred` bridges across confident endpoints while blanking `occluded`/`out_of_frame` joints) is correlated between parent and child at lag 0 in 20 s windows (50% overlap) inside unbroken stretches where both are tracked. |
| `upper_body_vis_parent`, `upper_body_vis_child`, `lower_body_vis_parent`, `lower_body_vis_child`, `hip_vis_parent`, `hip_vis_child` | Additive per-region visibility diagnostics (shares in `[0, 1]` over both-tracked frames: upper body `kp_000..010`, lower body `kp_011..016`, hips `kp_011..012`). Purely descriptive — never alters `quality_verdict`. Pooled weighted by `frames_with_both` into `task_metrics.csv` and used for calm inline notes in `report.html`. |
| `body_scale_n_frames` | Frames behind the ruler (the smaller of the parent's and the child's confident-torso counts); the normalized distance is left empty below 50 (10 s). |
| `sync_chance_sd`, `sync_chance_n_shifts` | Spread of the reference level across shifts, and how many shifts it averages (each shift counts equally and is evaluated at the same windows as the real value). |
| `metrics_version` | Version of the metric definitions (`METRICS_VERSION`, currently `2026-12-18`), stored with each block's metrics so tables never silently mix definitions (`2026-11-16 or earlier` for runs from before it was stored). |
| `visibility_version` | Version of the visibility calibration schema (`VISIBILITY_VERSION`, currently `1.0.0`), stamped alongside `metrics_version` in `pose_metrics_summary.json`, `session_metrics.csv`, and `run_info.json`. |
| `sync_chance_mean`, `sync_minus_chance` | A time-shift reference level: the same measure with the child's movement shifted in time, averaged over shifts every 10 s from 20 s up to 20 s short of the block length, thinned evenly to at most 10 (since 2026-11-25; one rule for all block lengths). With fewer than 3 possible shifts (under about 60 s of data) there is no reference and both columns are empty. In the task table the reference is the task's own (since 2026-12-17): the same procedure over all parts of the task at once, at exactly the task's pooled windows, so a part too short for its own reference still has one through its task. A task with at least 10 windows always has a reference. `sync_minus_chance` is the real value minus the reference; it is descriptive, not a significance test. Windows where either person's movement is flat or unmeasured are left out, not counted as 0. On usable 1011v4-1020v4 task rows it averaged +0.17. |
| `xcorr_mean/std`, `lag_mean_s/std_s`, `xcorr_n_windows` | *Superseded* (kept so older tables still line up). Movement synchrony in 5 s windows. Windows sit inside unbroken stretches where both people are tracked and never cross a gap; stretches shorter than 5 s give no window. |
| `xcorr_chance_mean`, `xcorr_minus_chance` | *Superseded.* The same torso-speed score with the child's movement shifted 60 s (half the usable data when shorter), i.e. the level expected by chance, and the real score minus it. Synchrony is meaningful only when `xcorr_minus_chance` is clearly above 0. |

Frame-level tables: `pose_metrics_proximity.csv` (with `parent_torso_px`, `child_torso_px` per frame), `pose_metrics_sync.csv` (one row per 20 s window: `segment_id`, `window_start_s`, `window_end_s`, `sync_r`, `block`), `pose_metrics_task_sync_chance.csv` (one row per task: `task`, `parts`, `sync_n_windows`, `sync_chance_mean`, `sync_chance_sd`, `sync_chance_n_shifts`; the reference used in the task table) and the superseded `pose_metrics_xcorr.csv`.

`video-gaze-metrics` writes `gaze_metrics_summary.json`: per block, `n_frames`
and `<category>_pct` for every category (summing to 100). It also writes
`<category>_chance_pct`, the same share with the child's gaze shifted 60 s in
time (half the block when shorter; blocks under 40 s get no chance level). That shift keeps seating positions but breaks the moment-to-moment
pairing, so a category means something only when it clearly exceeds its
chance level. `convergence_mean/std/n_frames` and `convergence_chance` give
the gaze-map overlap. Frame-level tables: `gaze_metrics_categories.csv` and
`gaze_metrics_convergence.csv`.

## `session_metrics.csv` and `all_sessions_metrics.csv`

`video-session-report` joins the per-camera summaries into one row per camera ×
block:
- `session_id`, `camera_id`, `block`, and the coverage columns above.
- Pose metrics, under their own names.
- Gaze metrics, prefixed `gaze_`.
- Whole-camera tracking stats from `two_person_summary.json`, prefixed `tracking_`.

`task_metrics.csv` has one row per camera × task. A task split by extra-person
windows (`grocery_part1`, `grocery_part2`, ...) is rejoined by pooling, not
averaging: distance mean/median/sd are recomputed from all per-frame
distances; movement synchrony pools the 20 s windows of all parts (windows
never cross the gaps between parts), and its chance level is computed once
over the whole task, with the child's movement shifted across all parts
(`pose_metrics_task_sync_chance.csv`); gaze shares and convergence are weighted by gaze frames;
coverage sums frame counts. Extra columns: `task`, `n_parts`, `parts`,
`task_start_s`, `task_end_s`, `duration_s` (analysed time, gaps excluded), and
optional `excluded_seconds` (total seconds removed from the task by
`extra_person_windows_by_camera`, populated when `session_config.json` includes
`input_blocks_by_camera` and `extra_person_windows_by_camera`).

Every row carries `metrics_version` (currently `2026-12-18`; rows from older runs show earlier dates or `before-2026-11-16`) and `session_metrics.csv` also carries `visibility_version` (`1.0.0`) plus the additive visibility diagnostic columns (`upper_body_vis_*`, `lower_body_vis_*`, `hip_vis_*`, also pooled into `task_metrics.csv`). Do not pool rows with different `metrics_version` values: let portal refresh recalculate or re-process older sessions instead.

`data/output/all_sessions_metrics.csv` stacks every session's block
table, and `all_sessions_task_metrics.csv` every session's task table
(including `excluded_seconds` when present).
The portal home page offers it as "Download all sessions table". `report.html`
shows the same numbers with coverage warnings, excluded durations, chance
levels, gaze category columns (including **Both watching**,
`gaze_both_watching_pct`), figures, and links to the overlay clips.

## `gaze_labels.json` (optional, portal gaze labeling page)

A human coder marks, for a sample of frames, what the parent and the child are
looking at:
- `target` is one of `partner_face`, `partner_body`, `object`, `elsewhere`, or
  `cant_tell`.
- `point` optionally records where they look, as `[x, y]` image fractions.

`gaze-label-eval --camera-dir <cam> --gaze gaze_heatmap.csv` scores any gaze
table against these labels.

---

## `track_corrections.json` (from `video-annotate-tracks`)

```json
{
  "<frame_idx>": {"<old_track_id>": <new_track_id>, ...},
  ...
}
```

`apply_corrections` does the swap atomically per frame, so `{"0": 1, "1": 0}` actually swaps the two IDs rather than mapping both to 1.

---

## Sanity-check files

| File | Produced by | Use |
|---|---|---|
| `overlay.mp4` / `overlay_<block>.mp4` | `video-visualize` (portal: first and last 30 s of each block) | Watch the pose tracking play back over the original frames. The fastest way to spot a swap or a missed detection. Supports `--visibility-mode clean` (default: hides occluded/out-of-frame limbs and draws short `<= 1 s` bridged gaps muted with dashed bones and hollow rings) and `--visibility-mode debug` (or `--show-occluded`: also draws occluded joints as faint dashed rings/bones for QA). Encoded as browser-compatible H.264 MP4 via `ffmpeg` (`libx264`, `yuv420p`, `+faststart`), falling back to OpenCV `mp4v` if `ffmpeg` is unavailable. |
| `viz_3d/*.png` (+ optional `skeleton.mp4`) | `video-visualize-3d` | Confirm 3D pose looks plausible (limb lengths constant, no jitter to infinity). |
| `block_checks/<block>_sample_*.png` | `video-gaze-snapshots` | Confirm gaze heatmaps land in plausible places (e.g. on a toy during joint attention). |
| `synchrony_dashboard.png` | `gaze-plot` | Summary across the whole session, shaded by block: distance, movement synchrony windows with chance (the earlier cross-correlation panels for runs without `pose_metrics_sync.csv`), gaze categories, gaze convergence. |

---

## EEG-side outputs (sync workflow only)

`sync_results.json` — produced by `eeg-sync`. Documented in [`../README.md`](../README.md#sync_resultsjson-schema).

## `run_info.json` and `portal_runs.jsonl` (portal run records)

For troubleshooting and planning, every portal job writes a run record:
`run_info.json` in the job folder and in the session folder (so it is in the
results zip), plus one line per job in `data/output/portal_runs.jsonl`,
which survives portal restarts. Fields: job and session id, state (`complete` /
`failed`), submission and upload-finished times, code (`git_commit`,
`metrics_version`, `visibility_version`, pose and gaze model, frame rate), GPUs, per video (file
name, size, length, source fps, achieved frame rate, frames extracted), tasks
submitted and pieces skipped, durations in seconds (`upload`, `phase1`,
`label_wait` = waiting for the parent labels, `phase2`, `processing` =
phase 1 + phase 2 wall time), every step with its duration and success, the
per-task verdicts, and for failures the failing step, the error and the last
30 log lines. Per-step timings are also in the job folder's
`step_timings.jsonl`.
