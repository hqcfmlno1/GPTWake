"""Create realistic derived recordings from existing processed phrases of one speaker.

Each variant simulates a new take: slightly different voice (pitch/formant +-1.4 semitones,
speaking rate), a room (synthetic RIR with early reflections and a decaying tail, near/far),
a microphone/channel colour (laptop, phone, headset EQ), real background noise from
data/noise/raw at a random SNR, and a random level. The result is re-cropped to the speech
span +-0.2 s and written as mono 16 kHz PCM16 (<= window), with a JSON sidecar recording the
source file and every parameter. Derived files must stay in the same split as their source.

Usage:
  uv run python scripts/make_realistic_variants.py --kind positive --sources a.wav b.wav \
      --per-source 2 --prefix Duc_var_positive --apply
"""

from __future__ import annotations

import argparse
import json
from math import gcd
from pathlib import Path

import numpy as np
import python_stretch as ps
import soundfile as sf
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt

ROOT = Path(__file__).resolve().parents[1]
SR = 16000
PAD = 0.2


def stretch(x, transpose, time_factor):
    st = ps.Signalsmith.Stretch()
    st.preset(1, SR)
    st.setTransposeFactor(float(transpose))
    st.setTimeFactor(float(time_factor))
    y = st.process(x[None, :].astype(np.float32))[0]
    return y.astype(np.float32)


def synthetic_rir(rng, rt60, drr_db):
    """Direct path + sparse early reflections + exponentially decaying diffuse tail."""
    n = int(SR * max(0.08, rt60 * 1.2))
    t = np.arange(n) / SR
    tail = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    tail = sosfilt(butter(2, rng.uniform(3500, 7000), "low", fs=SR, output="sos"), tail)
    onset = int(rng.uniform(0.002, 0.006) * SR)
    tail[:onset] = 0
    early = np.zeros(n)
    for _ in range(rng.integers(4, 9)):
        d = int(rng.uniform(0.002, 0.030) * SR)
        early[d] += rng.uniform(0.2, 0.7) * rng.choice([-1, 1])
    rev = tail / (np.sqrt((tail**2).sum()) + 1e-9) + 0.3 * early
    rev /= np.sqrt((rev**2).sum()) + 1e-9
    rir = rev * 10 ** (-drr_db / 20)
    rir[0] += 1.0
    return rir / np.abs(rir).max()


def channel(x, rng, kind):
    if kind == "laptop":
        sos = butter(2, [rng.uniform(120, 250), rng.uniform(6500, 7800)], "band", fs=SR, output="sos")
    elif kind == "phone":
        sos = butter(3, [rng.uniform(250, 400), rng.uniform(3200, 3800)], "band", fs=SR, output="sos")
    else:  # headset / usb mic: mild high-pass only
        sos = butter(2, rng.uniform(60, 120), "high", fs=SR, output="sos")
    y = sosfilt(sos, x)
    # gentle random tilt / presence peak via a second band added back
    lo, hi = sorted(rng.uniform(600, 4500, 2))
    band = sosfilt(butter(2, [lo, max(hi, lo * 1.3)], "band", fs=SR, output="sos"), y)
    y = y + rng.uniform(-0.35, 0.45) * band
    if kind == "phone" and rng.random() < 0.6:  # small-speaker/AGC style soft saturation
        drive = rng.uniform(1.5, 3.5)
        y = np.tanh(drive * y / (np.abs(y).max() + 1e-9)) / np.tanh(drive) * np.abs(y).max()
    return y.astype(np.float32)


def noise_segment(rng, n):
    files = [p for p in sorted((ROOT / "data/noise/raw").glob("*.wav")) if sf.info(p).frames > 0]
    f = files[rng.integers(len(files))]
    info = sf.info(f)
    need = int(np.ceil(n * info.samplerate / SR)) + 64
    start = int(rng.integers(0, max(1, info.frames - need)))
    seg, rate = sf.read(f, start=start, frames=need, dtype="float32", always_2d=True)
    seg = seg.mean(1)
    if rate != SR:
        g = gcd(rate, SR)
        seg = resample_poly(seg, SR // g, rate // g)
    seg = np.resize(seg, n).astype(np.float32)
    return seg, f, start / info.samplerate


def speech_bounds(x):
    hop = 160
    n = len(x) // hop
    xb = sosfilt(butter(4, [150, 4000], "band", fs=SR, output="sos"), x)
    db = 20 * np.log10(np.sqrt((xb[: n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-10)
    floor, peak = np.percentile(db, 15), np.percentile(db, 99)
    act = np.flatnonzero(db > floor + max(10, 0.25 * (peak - floor)))
    if not len(act):
        return 0, len(x)
    return act[0] * hop, (act[-1] + 1) * hop


def make_variant(src, rng, window):
    p = {}
    x = src.copy()
    # voice: ~25% keep original voice, otherwise small pitch/formant + rate change
    if rng.random() < 0.75:
        p["transpose_semitones"] = float(rng.uniform(-1.4, 1.4))
    else:
        p["transpose_semitones"] = 0.0
    p["time_factor"] = float(rng.uniform(0.88, 1.15))
    x = stretch(x, 2 ** (p["transpose_semitones"] / 12), p["time_factor"])
    # room
    room = rng.choice(["dry", "small", "medium", "bathroom"], p=[0.25, 0.35, 0.25, 0.15])
    p["room"] = str(room)
    if room != "dry":
        rt60 = {"small": (0.15, 0.35), "medium": (0.35, 0.6), "bathroom": (0.6, 1.0)}[room]
        p["rt60"] = float(rng.uniform(*rt60))
        p["distance"] = str(rng.choice(["near", "mid", "far"], p=[0.4, 0.35, 0.25]))
        p["drr_db"] = float({"near": rng.uniform(6, 12), "mid": rng.uniform(0, 6), "far": rng.uniform(-6, 0)}[p["distance"]])
        rir = synthetic_rir(rng, p["rt60"], p["drr_db"])
        x = fftconvolve(np.concatenate([x, np.zeros(len(rir))]), rir)[: len(x) + len(rir)].astype(np.float32)
    # microphone / channel
    p["mic"] = str(rng.choice(["laptop", "phone", "headset"], p=[0.4, 0.3, 0.3]))
    x = channel(x, rng, p["mic"])
    # pad with context, add real background noise (also gives natural room tone)
    lead = np.zeros(int(0.5 * SR), np.float32)
    x = np.concatenate([lead, x, lead])
    if rng.random() < 0.6:
        p["snr_db"] = float(rng.uniform(8, 30))
        noise, nf, off = noise_segment(rng, len(x))
        sig = np.sqrt((x**2).mean()) + 1e-9
        noise = noise / (np.sqrt((noise**2).mean()) + 1e-9) * sig / 10 ** (p["snr_db"] / 20)
        x = x + noise
        p["noise_file"] = str(nf.relative_to(ROOT)).replace("\\", "/")
        p["noise_offset_s"] = round(off, 3)
    else:
        floor = rng.standard_normal(len(x)).astype(np.float32)
        floor = sosfilt(butter(1, 2000, "low", fs=SR, output="sos"), floor).astype(np.float32)
        x = x + floor * np.sqrt((x**2).mean()) * 10 ** (-rng.uniform(35, 50) / 20)
    # crop to speech +- PAD
    a, b = speech_bounds(x)
    a, b = max(0, a - int(PAD * SR)), min(len(x), b + int(PAD * SR))
    x = x[a:b]
    if len(x) > int(window * SR):
        raise ValueError(f"variant {len(x) / SR:.2f}s exceeds window")
    p["peak_dbfs"] = float(rng.uniform(-28, -6))
    x = x / (np.abs(x).max() + 1e-9) * 10 ** (p["peak_dbfs"] / 20)
    return x.astype(np.float32), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["positive", "hard_negative"], required=True)
    ap.add_argument("--sources", nargs="+", required=True, help="processed WAVs (16 kHz mono)")
    ap.add_argument("--per-source", type=int, nargs="+", required=True, help="one value or one per source")
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--window", type=float, default=2.5)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    counts = args.per_source * len(args.sources) if len(args.per_source) == 1 else args.per_source
    assert len(counts) == len(args.sources)
    out_dir = ROOT / "data" / args.kind / "processed"
    rng = np.random.default_rng(args.seed)
    n = args.start
    for src_path, k in zip(args.sources, counts):
        src_path = Path(src_path)
        x, rate = sf.read(src_path, dtype="float32")
        assert rate == SR and x.ndim == 1
        src_meta_path = src_path.with_suffix(".json")
        src_meta = json.loads(src_meta_path.read_text(encoding="utf8")) if src_meta_path.exists() else {}
        for _ in range(k):
            for attempt in range(5):
                try:
                    y, p = make_variant(x, rng, args.window)
                    break
                except ValueError:
                    continue
            else:
                raise SystemExit(f"could not fit a variant of {src_path.name} in the window")
            name = f"{args.prefix}_{n:04d}"
            n += 1
            meta = {
                "recording_id": name,
                "category": args.kind,
                "label": 1 if args.kind == "positive" else 0,
                "sample_rate": SR,
                "speaker_id": src_meta.get("speaker_id", "unassigned"),
                "split": src_meta.get("split", "unassigned"),
                "source_type": "derived",
                "derived_from": str(src_path.resolve().relative_to(ROOT)).replace("\\", "/"),
                "note": "Simulated new take from a real recording; keep in the same split as derived_from.",
                "transform": p,
                "duration_seconds": round(len(y) / SR, 3),
            }
            print(f"{name} <- {src_path.name}  {len(y) / SR:.2f}s  {p['room']}/{p['mic']}"
                  f"  st={p['transpose_semitones']:+.2f} t={p['time_factor']:.2f} snr={p.get('snr_db', '-')}")
            if args.apply:
                sf.write(out_dir / f"{name}.wav", y, SR, subtype="PCM_16")
                (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    main()
