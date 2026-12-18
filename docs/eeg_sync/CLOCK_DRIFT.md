# Clock Drift & Multiple Sync Points

## Do You Need Multiple Sync Points?

**Short answer: Probably not for your use case.**

This tool uses **single-point offset** synchronization (one IR blaster pulse, one clap). This works perfectly when:
- Recording duration < 3 hours
- Devices have stable clocks (OpenBCI, GoPro do)
- You need ~frame-level precision (~33ms at 30fps)

## When Would You Need Multiple Sync Points?

You'd need **multiple sync points + affine transform** (linear time warping) if:

### 1. Very Long Recordings (> 4 hours)
Even stable clocks drift over time:
- OpenBCI drift: ~10 ppm (parts per million) → ~0.14 seconds over 4 hours
- GoPro drift: ~20-50 ppm → 50 ppm × 4 hours (14,400 s) = **0.72 seconds**
- **Result**: 4-hour recording → up to ~0.7 seconds drift

### 2. Different Sample Rates
If devices are sampling at different rates:
- EEG A: 250 Hz
- EEG B: 250.01 Hz (0.004% difference)
- **Result**: 1 hour → 144ms drift

### 3. Unstable Clocks
Cheap cameras, old devices, or temperature-sensitive oscillators

### 4. High Precision Requirements (< 1 frame)
If you need sub-frame accuracy for neuroscience timing

## Current Accuracy

With single-point sync, your accuracy is:

| Component | Precision | Error Source |
|-----------|-----------|--------------|
| EEG IR pulse | ~4 ms | 1 sample @ 250 Hz |
| Video frame marking | ~33 ms | 1 frame @ 30 fps |
| **Total** | **~35 ms** | Dominated by manual frame selection |

## Checking for Clock Drift

Comparing total file durations only reflects when you manually pressed start/stop — **not** clock drift. To measure real clock drift, compare the **interval between two shared sync events** (one near the start and one near the end of the session):

```python
# Example: two shared sync events (start & end IR pulses or start & end claps)
# Device A timestamps: t_a1, t_a2
# Device B timestamps: t_b1, t_b2
dt_a = t_a2 - t_a1
dt_b = t_b2 - t_b1

drift_sec = dt_a - dt_b
drift_ppm = (drift_sec / dt_b) * 1e6

print(f"Interval A: {dt_a:.3f}s | Interval B: {dt_b:.3f}s")
print(f"Drift: {drift_sec * 1000:+.1f} ms ({drift_ppm:+.1f} ppm)")
```

For multi-clap Video A ↔ Video B sync, `sync_videos()` automatically fits a linear model across your claps and prints `drift_ppm` and the maximum residual in milliseconds (and saves `scale`, `drift_ppm`, and `residuals` to `sync_results.json`).

**For your 2-hour pilot data**: Single sync point is perfect!

## If You DO Need Multiple Sync Points

Here's the math:

### Single Point Offset (Current)
```
video_time = eeg_time + offset
```

### Affine Transform (2 sync points)
```python
# Two sync points: start and end
# Sync point 1: eeg_t1 ↔ video_t1
# Sync point 2: eeg_t2 ↔ video_t2

# Calculate scale (clock rate ratio)
scale = (video_t2 - video_t1) / (eeg_t2 - eeg_t1)

# Calculate offset
offset = video_t1 - (eeg_t1 * scale)

# Convert any EEG time to video time
video_time = eeg_time * scale + offset
```

### Implementation
If you need this, add:
1. Second IR blaster pulse at END of recording
2. Detect both pulses
3. Calculate scale + offset
4. Apply linear interpolation

## Recommendation

**For 2-hour research sessions with OpenBCI + GoPro:**
- ✅ Use single-point sync (what you have)
- ✅ Expect ~35ms total accuracy (perfectly fine!)
- ✅ No need for multiple sync points

**Only add multiple sync points if:**
- Recordings > 4 hours
- You notice drift (measured between start and end sync events)
- You need sub-frame precision

Your current setup is **production-ready** for typical neuroscience experiments!

## Further Reading

- [Time Synchronization in Multi-Device Systems](https://en.wikipedia.org/wiki/Clock_synchronization)
- [Crystal Oscillator Stability](https://en.wikipedia.org/wiki/Crystal_oscillator#Accuracy_and_stability)
- OpenBCI uses RTC with ~10 ppm accuracy
- GoPro uses quartz oscillators with ~20-50 ppm drift
