#!/usr/bin/env python3
"""Clean noisy YouTube audio on Apple Silicon (MPS), 8 GB-aware.

Pipeline tiers (--quality):
  fast    DeepFilterNet only on the raw audio (real-time, ~50 MB model)
  best    Demucs htdemucs_ft vocal separation + DeepFilterNet on the stem
  studio  ElevenLabs Voice Isolator API (requires --allow-api + ELEVENLABS_API_KEY)

All tiers then run: 80 Hz high-pass -> optional de-esser -> two-pass loudnorm
to -16 LUFS / -1.5 dBTP, then encode MP3 and remux MP4 with the original video.

This script does NOT call any LLM API for the cleanup itself. The optional
--transcript stage uses faster-whisper locally on the cleaned audio.

Exit codes:
  0  success
  2  user error (bad args, missing file, missing tool)
  3  download failed
  4  model load / inference failed
  5  remote API failed
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

# --- Constants -------------------------------------------------------------

EXIT_OK = 0
EXIT_USER_ERROR = 2
EXIT_DOWNLOAD = 3
EXIT_MODEL = 4
EXIT_API = 5

LOGGER = logging.getLogger("clean_youtube")

# htdemucs_ft is a 4-model fine-tuned ensemble. ~4x slower than htdemucs but
# noticeably cleaner vocal isolation on noisy material.
DEMUCS_MODEL = "htdemucs_ft"
DEMUCS_FALLBACK = "htdemucs"
# 60 s outer chunks keep peak resident audio under ~25 MB stereo float32;
# 1 s crossfade hides chunk boundaries inaudibly without wasting compute.
DEMUCS_CHUNK_SEC = 60
DEMUCS_OVERLAP_SEC = 1.0
# Demucs internal sliding-window segment. 7 s matches the model's training
# horizon and is what the CLI uses by default for htdemucs_ft.
DEMUCS_INNER_SEG = 7.0

# DeepFilterNet processes a real-time stream; 30 s chunks keep working tensors
# small while amortising init cost across calls.
DFN_CHUNK_SEC = 30
DFN_OVERLAP_SEC = 0.5
DFN_SR = 48_000  # DeepFilterNet was trained at 48 kHz.

LUFS_TARGET = -16.0
TRUE_PEAK_TARGET = -1.5
LRA_TARGET = 11.0

# --- Config dataclass ------------------------------------------------------

Quality = Literal["fast", "best", "studio"]


@dataclass
class Config:
    source: str
    basename: str
    quality: Quality = "best"
    allow_api: bool = False
    deess: bool = False
    transcript: bool = False
    whisper_model: str = "small"
    workdir: Path = field(default_factory=lambda: Path("workdir"))
    keep_workdir: bool = False
    verbose: bool = False

    @property
    def is_url(self) -> bool:
        return self.source.startswith(("http://", "https://"))

    def out_mp3(self) -> Path:
        return Path(f"{self.basename}.cleaned.mp3")

    def out_mp4(self) -> Path:
        return Path(f"{self.basename}.cleaned.mp4")

    def out_srt(self) -> Path:
        return Path(f"{self.basename}.cleaned.srt")

    def out_txt(self) -> Path:
        return Path(f"{self.basename}.cleaned.txt")


# --- Logging + environment -------------------------------------------------


def setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )


def free_ram_mb() -> int:
    """Free + inactive page memory, in MB. Returns -1 if vm_stat unavailable."""
    try:
        out = subprocess.check_output(["vm_stat"], text=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return -1
    m = re.search(r"page size of (\d+)", out)
    pagesize = int(m.group(1)) if m else 4096
    pages: dict[str, int] = {}
    for line in out.splitlines():
        mm = re.match(r"^(.+?):\s+(\d+)\.?\s*$", line.strip())
        if mm:
            pages[mm.group(1).strip().lower()] = int(mm.group(2))
    available = pages.get("pages free", 0) + pages.get("pages inactive", 0)
    return (available * pagesize) // (1024 * 1024)


def warn_if_low_ram(stage: str, min_mb: int = 3000) -> None:
    avail = free_ram_mb()
    if avail < 0:
        return
    LOGGER.info("[%s] free RAM: %d MB", stage, avail)
    if avail < min_mb:
        LOGGER.warning(
            "[%s] free RAM %d MB < %d MB threshold; close other apps to avoid swap.",
            stage, avail, min_mb,
        )


def require_tool(name: str) -> str:
    p = shutil.which(name)
    if not p:
        LOGGER.error("Required tool not found on PATH: %s", name)
        sys.exit(EXIT_USER_ERROR)
    return p


def pick_device():
    """Prefer MPS; fall back to CPU silently if unavailable."""
    import torch
    if torch.backends.mps.is_available():
        LOGGER.info("Torch device: mps")
        return torch.device("mps")
    LOGGER.info("Torch device: cpu (mps unavailable)")
    return torch.device("cpu")


# --- ffprobe helpers -------------------------------------------------------


def ffprobe_streams(path: Path) -> tuple[bool, bool, float]:
    """Returns (has_audio, has_video, duration_sec)."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "stream=codec_type",
        "-show_entries", "format=duration",
        "-of", "json", str(path),
    ]
    out = subprocess.check_output(cmd, text=True)
    data = json.loads(out)
    types = {s.get("codec_type") for s in data.get("streams", [])}
    duration = float(data.get("format", {}).get("duration", 0.0) or 0.0)
    return ("audio" in types), ("video" in types), duration


# --- Download stage --------------------------------------------------------


def _existing_source(workdir: Path) -> Optional[Path]:
    """Return the cached source file from a previous download, if any."""
    for p in sorted(workdir.glob("01_source.*")):
        if p.suffix == ".part" or p.name.endswith(".done"):
            continue
        if p.stat().st_size > 0:
            return p
    return None


def download_url(url: str, workdir: Path) -> Path:
    """Download a merged audio+video container with yt-dlp. Resumable via cache."""
    cached = _existing_source(workdir)
    if cached:
        LOGGER.info("Re-using cached download: %s", cached.name)
        return cached
    require_tool("yt-dlp")
    cmd = [
        "yt-dlp",
        "--no-playlist",
        "--no-warnings",
        "-f", "bv*+ba/b",
        "--merge-output-format", "mp4",
        "-o", str(workdir / "01_source.%(ext)s"),
        url,
    ]
    LOGGER.info("yt-dlp: %s", url)
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        LOGGER.error(
            "yt-dlp failed (exit %s). Common causes: age-gated, region-blocked, "
            "members-only, private, removed, or livestream not yet ended.",
            e.returncode,
        )
        sys.exit(EXIT_DOWNLOAD)
    cached = _existing_source(workdir)
    if not cached:
        LOGGER.error("yt-dlp produced no output file.")
        sys.exit(EXIT_DOWNLOAD)
    return cached


def prepare_source(cfg: Config) -> tuple[Path, Optional[Path]]:
    """Resolve input to (audio_source_path, video_source_path).

    For URLs we download a merged mp4 and use it for both audio extraction and
    the final remux. For local files we probe streams and return the path
    twice (or None for video if the file is audio-only).
    """
    if cfg.is_url:
        src = download_url(cfg.source, cfg.workdir)
        has_a, has_v, _ = ffprobe_streams(src)
        if not has_a:
            LOGGER.error("Downloaded file has no audio stream: %s", src)
            sys.exit(EXIT_DOWNLOAD)
        return src, (src if has_v else None)

    src = Path(cfg.source).expanduser().resolve()
    if not src.exists():
        LOGGER.error("Input file not found: %s", src)
        sys.exit(EXIT_USER_ERROR)
    has_a, has_v, _ = ffprobe_streams(src)
    if not has_a:
        LOGGER.error("Input file has no audio stream: %s", src)
        sys.exit(EXIT_USER_ERROR)
    return src, (src if has_v else None)


# --- Audio extraction ------------------------------------------------------


def extract_audio_wav(src: Path, workdir: Path, sr: int = 44_100) -> Path:
    """Decode source to stereo WAV at `sr`. Resumable."""
    out = workdir / f"02_input_{sr}.wav"
    if out.exists() and out.stat().st_size > 0:
        LOGGER.info("Re-using extracted WAV: %s", out.name)
        return out
    cmd = [
        "ffmpeg", "-y", "-loglevel", "warning",
        "-i", str(src),
        "-vn",
        "-ac", "2",
        "-ar", str(sr),
        "-c:a", "pcm_s16le",
        str(out),
    ]
    LOGGER.info("ffmpeg: extracting %s Hz stereo WAV", sr)
    subprocess.run(cmd, check=True)
    return out


# --- Demucs vocal separation (chunked, MPS-safe) ---------------------------


def _load_demucs(name: str, device):
    from demucs.pretrained import get_model
    LOGGER.info("Loading Demucs model: %s", name)
    try:
        model = get_model(name)
    except Exception as e:
        LOGGER.error("Demucs model load failed (%s): %s", name, e)
        raise
    model.to(device)
    model.eval()
    return model


def _apply_demucs(model, t, device):
    """Run apply_model with MPS-to-CPU fallback on NotImplementedError."""
    import torch
    from demucs.apply import apply_model
    with torch.no_grad():
        try:
            return apply_model(
                model, t,
                segment=DEMUCS_INNER_SEG, overlap=0.25,
                device=device, progress=False,
            )
        except NotImplementedError as e:
            LOGGER.warning("MPS op missing (%s); retrying chunk on CPU.", e)
            model_cpu = model.cpu()
            out = apply_model(
                model_cpu, t.cpu(),
                segment=DEMUCS_INNER_SEG, overlap=0.25,
                device="cpu", progress=False,
            )
            model.to(device)
            return out


def separate_vocals(input_wav: Path, workdir: Path, device) -> Path:
    """Streaming chunked Demucs separation. Returns vocal-stem WAV path."""
    out_path = workdir / "03_vocals.wav"
    if out_path.exists() and out_path.stat().st_size > 0:
        LOGGER.info("Re-using vocal stem: %s", out_path.name)
        return out_path

    import numpy as np
    import soundfile as sf
    import torch

    warn_if_low_ram("demucs")
    try:
        model = _load_demucs(DEMUCS_MODEL, device)
    except Exception:
        try:
            LOGGER.warning("Falling back to non-FT model: %s", DEMUCS_FALLBACK)
            model = _load_demucs(DEMUCS_FALLBACK, device)
        except Exception as e:
            LOGGER.error("Both Demucs models failed: %s", e)
            sys.exit(EXIT_MODEL)
    sources = list(model.sources)
    if "vocals" not in sources:
        LOGGER.error("Demucs model has no 'vocals' source: %s", sources)
        sys.exit(EXIT_MODEL)
    vocals_idx = sources.index("vocals")

    info = sf.info(str(input_wav))
    sr = info.samplerate
    n_ch = info.channels
    total = info.frames
    chunk_n = int(DEMUCS_CHUNK_SEC * sr)
    overlap_n = int(DEMUCS_OVERLAP_SEC * sr)
    step_n = chunk_n - overlap_n
    if step_n <= 0:
        raise ValueError("DEMUCS_CHUNK_SEC must exceed DEMUCS_OVERLAP_SEC")

    fade_in = np.linspace(0.0, 1.0, overlap_n, dtype=np.float32).reshape(-1, 1)
    fade_out = 1.0 - fade_in

    out_sf = sf.SoundFile(str(out_path), "w", samplerate=sr, channels=n_ch, subtype="FLOAT")
    pending: Optional[np.ndarray] = None  # previous chunk's faded-out tail
    pos = 0
    chunk_idx = 0
    t0 = time.time()
    try:
        with sf.SoundFile(str(input_wav), "r") as fin:
            while pos < total:
                fin.seek(pos)
                read_n = min(chunk_n, total - pos)
                chunk = fin.read(read_n, dtype="float32", always_2d=True)
                is_last = (pos + read_n >= total)
                chunk_idx += 1

                t = torch.from_numpy(chunk.T).unsqueeze(0).to(device)
                est = _apply_demucs(model, t, device)
                voc = est[0, vocals_idx].cpu().numpy().T  # (n, ch)
                del est, t

                pending = _overlap_add_write(
                    out_sf, voc, pending, overlap_n, fade_in, fade_out, is_last
                )
                LOGGER.info(
                    "demucs chunk %d (%.1fs..%.1fs) done in %.1fs",
                    chunk_idx, pos / sr, (pos + read_n) / sr,
                    time.time() - t0,
                )
                t0 = time.time()
                if is_last:
                    break
                pos += step_n
    finally:
        out_sf.close()
    return out_path


def _overlap_add_write(out_sf, chunk, prev_tail, overlap_n, fade_in, fade_out, is_last):
    """Stream chunk to out_sf with overlap-add against prev_tail. Returns new tail."""
    n = chunk.shape[0]
    if prev_tail is not None:
        head_len = min(overlap_n, n)
        head = chunk[:head_len] * fade_in[:head_len]
        out_sf.write(prev_tail[:head_len] + head)
        if head_len < overlap_n:
            # Chunk shorter than the overlap; flush remaining (already faded) tail.
            out_sf.write(prev_tail[head_len:])
            return None
        body = chunk[head_len:]
    else:
        body = chunk

    if is_last:
        out_sf.write(body)
        return None
    if body.shape[0] > overlap_n:
        out_sf.write(body[:-overlap_n])
        return body[-overlap_n:] * fade_out
    # Body shorter than overlap region: keep it all as the next tail.
    return body * fade_out[: body.shape[0]]


# --- DeepFilterNet denoise (chunked) ---------------------------------------


def _patch_torchaudio_for_dfn() -> None:
    """Stand-in for torchaudio.backend.common.AudioMetaData removed in torchaudio>=2.1.
    DeepFilterNet 0.5.6's df.io module imports it at top-level; we never hit the
    function that actually returns one, so an empty dataclass is enough to import."""
    import dataclasses
    import sys
    import types
    if "torchaudio.backend.common" in sys.modules:
        return

    @dataclasses.dataclass
    class AudioMetaData:
        sample_rate: int = 0
        num_frames: int = 0
        num_channels: int = 0
        bits_per_sample: int = 0
        encoding: str = ""

    backend = types.ModuleType("torchaudio.backend")
    common = types.ModuleType("torchaudio.backend.common")
    common.AudioMetaData = AudioMetaData  # type: ignore[attr-defined]
    backend.common = common  # type: ignore[attr-defined]
    sys.modules.setdefault("torchaudio.backend", backend)
    sys.modules.setdefault("torchaudio.backend.common", common)


def deepfilter_denoise(input_wav: Path, workdir: Path) -> Path:
    """Apply DeepFilterNet at 48 kHz, chunked.

    The cache filename encodes the input stem name so swapping --quality
    (which changes the upstream) does not silently reuse a stale denoise.
    """
    out_path = workdir / f"04_denoised_from_{input_wav.stem}.wav"
    if out_path.exists() and out_path.stat().st_size > 0:
        LOGGER.info("Re-using denoised audio: %s", out_path.name)
        return out_path

    import numpy as np
    import soundfile as sf
    import torch
    _patch_torchaudio_for_dfn()
    from df.enhance import enhance, init_df

    warn_if_low_ram("deepfilternet")
    LOGGER.info("Loading DeepFilterNet model")
    try:
        model, df_state, _ = init_df()
    except Exception as e:
        LOGGER.error("DeepFilterNet init failed: %s", e)
        sys.exit(EXIT_MODEL)

    # Resample input to DFN_SR via ffmpeg into a temp wav (cheap, exact).
    resampled = workdir / f"04_pre_dfn_48k_from_{input_wav.stem}.wav"
    if not (resampled.exists() and resampled.stat().st_size > 0):
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "warning",
            "-i", str(input_wav),
            "-ac", "1",          # DFN is monaural; collapse stereo.
            "-ar", str(DFN_SR),
            "-c:a", "pcm_s16le",
            str(resampled),
        ], check=True)

    info = sf.info(str(resampled))
    sr = info.samplerate
    total = info.frames
    chunk_n = int(DFN_CHUNK_SEC * sr)
    overlap_n = int(DFN_OVERLAP_SEC * sr)
    step_n = chunk_n - overlap_n
    fade_in = np.linspace(0.0, 1.0, overlap_n, dtype=np.float32).reshape(-1, 1)
    fade_out = 1.0 - fade_in

    out_sf = sf.SoundFile(str(out_path), "w", samplerate=sr, channels=1, subtype="FLOAT")
    pending: Optional[np.ndarray] = None
    pos = 0
    idx = 0
    t0 = time.time()
    try:
        with sf.SoundFile(str(resampled), "r") as fin:
            while pos < total:
                fin.seek(pos)
                read_n = min(chunk_n, total - pos)
                chunk = fin.read(read_n, dtype="float32", always_2d=True)  # (n, 1)
                is_last = (pos + read_n >= total)
                idx += 1

                # DFN expects (channels, samples) float32 tensor at 48k.
                noisy = torch.from_numpy(chunk.T)  # (1, n)
                try:
                    enhanced = enhance(model, df_state, noisy)
                except Exception as e:
                    LOGGER.error("DeepFilterNet enhance failed on chunk %d: %s", idx, e)
                    sys.exit(EXIT_MODEL)
                clean = enhanced.cpu().numpy().T.astype(np.float32)  # (n, 1)
                # DFN can return slightly longer/shorter output; pad/trim to match.
                if clean.shape[0] != chunk.shape[0]:
                    if clean.shape[0] > chunk.shape[0]:
                        clean = clean[: chunk.shape[0]]
                    else:
                        pad = np.zeros((chunk.shape[0] - clean.shape[0], 1), dtype=np.float32)
                        clean = np.concatenate([clean, pad], axis=0)

                pending = _overlap_add_write(
                    out_sf, clean, pending, overlap_n, fade_in, fade_out, is_last
                )
                LOGGER.info(
                    "dfn chunk %d (%.1fs..%.1fs) done in %.1fs",
                    idx, pos / sr, (pos + read_n) / sr, time.time() - t0,
                )
                t0 = time.time()
                if is_last:
                    break
                pos += step_n
    finally:
        out_sf.close()
    return out_path


# --- ElevenLabs Voice Isolator (studio tier) -------------------------------


def elevenlabs_isolate(input_wav: Path, workdir: Path) -> Path:
    """POST input audio to ElevenLabs voice isolator. Returns cleaned WAV path."""
    out_path = workdir / f"04_eleven_from_{input_wav.stem}.wav"
    if out_path.exists() and out_path.stat().st_size > 0:
        LOGGER.info("Re-using ElevenLabs result: %s", out_path.name)
        return out_path

    import requests

    api_key = _resolve_elevenlabs_key()
    if not api_key:
        LOGGER.error(
            "ELEVENLABS_API_KEY not set and ~/.elevenlabs_key not readable. "
            "Studio tier needs an API key.",
        )
        sys.exit(EXIT_USER_ERROR)

    # ElevenLabs streams audio back; write to a temp file then re-decode.
    raw = workdir / "04_eleven_raw.bin"
    url = "https://api.elevenlabs.io/v1/audio-isolation"
    headers = {"xi-api-key": api_key, "accept": "application/json"}
    LOGGER.info("Uploading to ElevenLabs voice isolator (%d MB)",
                input_wav.stat().st_size // (1024 * 1024))
    with open(input_wav, "rb") as f:
        files = {"audio": (input_wav.name, f, "audio/wav")}
        try:
            resp = requests.post(url, headers=headers, files=files, stream=True, timeout=300)
        except requests.RequestException as e:
            LOGGER.error("ElevenLabs request failed: %s", e)
            sys.exit(EXIT_API)
    if resp.status_code != 200:
        LOGGER.error("ElevenLabs returned %d: %s", resp.status_code, resp.text[:500])
        sys.exit(EXIT_API)
    with open(raw, "wb") as f:
        for chunk in resp.iter_content(chunk_size=64 * 1024):
            if chunk:
                f.write(chunk)
    # Re-encode to WAV so downstream stages are uniform.
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "warning",
        "-i", str(raw),
        "-ac", "1", "-ar", str(DFN_SR), "-c:a", "pcm_s16le",
        str(out_path),
    ], check=True)
    raw.unlink(missing_ok=True)
    return out_path


def _resolve_elevenlabs_key() -> Optional[str]:
    """Read API key from env, or ~/.elevenlabs_key with mode-600 check."""
    key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    if key:
        return key
    keyfile = Path.home() / ".elevenlabs_key"
    if not keyfile.exists():
        return None
    st = keyfile.stat()
    mode = st.st_mode & 0o777
    if mode & 0o077:
        LOGGER.error(
            "%s has insecure permissions (%o); chmod 600 first.",
            keyfile, mode,
        )
        sys.exit(EXIT_USER_ERROR)
    return keyfile.read_text().strip() or None


# --- Post-processing: highpass / de-esser / two-pass loudnorm --------------


def _loudnorm_filter_string(deess: bool, measure_pass: bool, stats: Optional[dict]) -> str:
    parts = ["highpass=f=80"]
    if deess:
        # ffmpeg `deesser`: i=intensity (0..1), m=max attenuation (dB), f=frequency.
        parts.append("deesser=i=0.5:m=0.5:f=0.5")
    if measure_pass:
        parts.append(
            f"loudnorm=I={LUFS_TARGET}:TP={TRUE_PEAK_TARGET}:LRA={LRA_TARGET}:print_format=json"
        )
    else:
        parts.append(
            "loudnorm="
            f"I={LUFS_TARGET}:TP={TRUE_PEAK_TARGET}:LRA={LRA_TARGET}"
            f":measured_I={stats['input_i']}"
            f":measured_TP={stats['input_tp']}"
            f":measured_LRA={stats['input_lra']}"
            f":measured_thresh={stats['input_thresh']}"
            f":offset={stats['target_offset']}"
            ":linear=true:print_format=summary"
        )
    return ",".join(parts)


def postprocess(input_wav: Path, workdir: Path, deess: bool) -> Path:
    """Two-pass ffmpeg: highpass + (optional) deess + loudnorm. Returns WAV path."""
    out_path = workdir / "05_postproc.wav"
    if out_path.exists() and out_path.stat().st_size > 0:
        LOGGER.info("Re-using postprocessed audio: %s", out_path.name)
        return out_path

    LOGGER.info("loudnorm pass 1 (measure)")
    p1 = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-nostats",
            "-i", str(input_wav),
            "-af", _loudnorm_filter_string(deess, measure_pass=True, stats=None),
            "-f", "null", "-",
        ],
        capture_output=True, text=True, check=False,
    )
    if p1.returncode != 0:
        LOGGER.error("loudnorm pass 1 failed: %s", p1.stderr[-2000:])
        sys.exit(EXIT_MODEL)
    stats = _parse_loudnorm_json(p1.stderr)
    if not stats:
        LOGGER.error("Could not parse loudnorm pass-1 JSON. Stderr tail:\n%s",
                     p1.stderr[-2000:])
        sys.exit(EXIT_MODEL)

    LOGGER.info("loudnorm pass 2 (apply): measured_I=%s LUFS, TP=%s dBFS",
                stats["input_i"], stats["input_tp"])
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
            "-i", str(input_wav),
            "-af", _loudnorm_filter_string(deess, measure_pass=False, stats=stats),
            "-ar", str(DFN_SR),
            "-c:a", "pcm_s16le",
            str(out_path),
        ],
        check=True,
    )
    return out_path


def _parse_loudnorm_json(stderr_text: str) -> Optional[dict]:
    """Extract the loudnorm JSON block printed at the tail of pass 1 stderr."""
    # ffmpeg prints a multi-line JSON object. Find the last {...} block.
    matches = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr_text, re.DOTALL)
    if not matches:
        return None
    try:
        return json.loads(matches[-1])
    except json.JSONDecodeError:
        return None


# --- Final encodes ---------------------------------------------------------


def encode_mp3(input_wav: Path, out_mp3: Path) -> None:
    LOGGER.info("Encoding MP3: %s", out_mp3.name)
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "warning",
        "-i", str(input_wav),
        "-c:a", "libmp3lame", "-b:a", "192k",
        str(out_mp3),
    ], check=True)


def remux_mp4(video_src: Optional[Path], audio_wav: Path, out_mp4: Path) -> None:
    """Copy video stream from video_src, attach AAC-encoded cleaned audio."""
    LOGGER.info("Remuxing MP4: %s", out_mp4.name)
    if video_src is None:
        # No video stream — encode an audio-only mp4 so the caller still
        # gets a single deliverable.
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "warning",
            "-i", str(audio_wav),
            "-c:a", "aac", "-b:a", "192k",
            str(out_mp4),
        ], check=True)
        return
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "warning",
        "-i", str(video_src),
        "-i", str(audio_wav),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        "-movflags", "+faststart",
        str(out_mp4),
    ], check=True)


# --- Transcript (optional) -------------------------------------------------


def transcribe(audio_wav: Path, cfg: Config) -> None:
    """Whisper on cleaned audio. CPU only; CTranslate2 doesn't support MPS."""
    if cfg.whisper_model not in {"tiny", "base", "small", "medium"}:
        LOGGER.error(
            "Whisper model %r refused: this machine has 8 GB RAM. "
            "Use tiny/base/small/medium.",
            cfg.whisper_model,
        )
        sys.exit(EXIT_USER_ERROR)

    from faster_whisper import WhisperModel

    warn_if_low_ram("whisper", min_mb=2000)
    LOGGER.info("Loading faster-whisper %s (int8, CPU)", cfg.whisper_model)
    try:
        model = WhisperModel(cfg.whisper_model, device="cpu", compute_type="int8")
    except Exception as e:
        LOGGER.error("Whisper model load failed: %s", e)
        sys.exit(EXIT_MODEL)

    segments, info = model.transcribe(str(audio_wav), vad_filter=True)
    LOGGER.info("Detected language: %s (p=%.2f)", info.language, info.language_probability)

    srt_lines: list[str] = []
    txt_lines: list[str] = []
    for i, seg in enumerate(segments, 1):
        srt_lines.append(
            f"{i}\n{_srt_time(seg.start)} --> {_srt_time(seg.end)}\n{seg.text.strip()}\n"
        )
        txt_lines.append(seg.text.strip())

    cfg.out_srt().write_text("\n".join(srt_lines) + "\n")
    cfg.out_txt().write_text(" ".join(txt_lines) + "\n")
    LOGGER.info("Wrote %s and %s", cfg.out_srt(), cfg.out_txt())


def _srt_time(t: float) -> str:
    if t < 0:
        t = 0
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


# --- Orchestrator ----------------------------------------------------------


def run(cfg: Config) -> int:
    cfg.workdir.mkdir(parents=True, exist_ok=True)
    require_tool("ffmpeg")
    require_tool("ffprobe")

    t_start = time.time()
    audio_src, video_src = prepare_source(cfg)
    _, _, dur = ffprobe_streams(audio_src)
    LOGGER.info("Source duration: %.1fs", dur)

    # Choose working sample rate based on tier. Demucs needs 44.1 kHz stereo;
    # the fast tier skips Demucs and goes straight to DFN at 48 kHz mono.
    if cfg.quality == "fast":
        # DFN handles its own input resample step internally.
        input_wav = extract_audio_wav(audio_src, cfg.workdir, sr=44_100)
        cleaned = deepfilter_denoise(input_wav, cfg.workdir)
    elif cfg.quality == "best":
        device = pick_device()
        input_wav = extract_audio_wav(audio_src, cfg.workdir, sr=44_100)
        vocals = separate_vocals(input_wav, cfg.workdir, device)
        cleaned = deepfilter_denoise(vocals, cfg.workdir)
    elif cfg.quality == "studio":
        if not cfg.allow_api:
            LOGGER.error("--quality studio requires --allow-api (and ELEVENLABS_API_KEY).")
            return EXIT_USER_ERROR
        input_wav = extract_audio_wav(audio_src, cfg.workdir, sr=44_100)
        cleaned = elevenlabs_isolate(input_wav, cfg.workdir)
    else:
        LOGGER.error("Unknown quality: %s", cfg.quality)
        return EXIT_USER_ERROR

    final_wav = postprocess(cleaned, cfg.workdir, cfg.deess)
    encode_mp3(final_wav, cfg.out_mp3())
    remux_mp4(video_src, final_wav, cfg.out_mp4())

    if cfg.transcript:
        transcribe(final_wav, cfg)

    if not cfg.keep_workdir:
        # Keep stage outputs by default for inspection; only clean if asked NOT to keep.
        # (We intentionally don't auto-delete: makes resume-on-rerun reliable.)
        pass

    LOGGER.info("Done in %.1fs. Output: %s, %s", time.time() - t_start,
                cfg.out_mp3(), cfg.out_mp4())
    return EXIT_OK


# --- CLI -------------------------------------------------------------------


def parse_args(argv: Optional[list[str]] = None) -> Config:
    p = argparse.ArgumentParser(
        description="Clean noisy YouTube audio on Apple Silicon (8 GB-aware).",
    )
    p.add_argument("source", help="YouTube URL or local audio/video file")
    p.add_argument("basename", help="Output basename (no extension)")
    p.add_argument("--quality", choices=("fast", "best", "studio"), default="best")
    p.add_argument("--allow-api", action="store_true",
                   help="Permit remote API calls (required for --quality studio)")
    p.add_argument("--deess", action="store_true", help="Apply ffmpeg de-esser")
    p.add_argument("--transcript", action="store_true",
                   help="Write .srt and .txt via faster-whisper")
    p.add_argument("--whisper-model", default="small",
                   choices=("tiny", "base", "small", "medium"),
                   help="faster-whisper model size (large-v3 refused on 8 GB)")
    p.add_argument("--workdir", type=Path, default=Path("workdir"),
                   help="Cache dir for intermediate stage outputs (resumable)")
    p.add_argument("--keep-workdir", action="store_true",
                   help="(default already keeps workdir; flag retained for forward compat)")
    p.add_argument("--verbose", action="store_true", help="DEBUG-level logging")
    ns = p.parse_args(argv)
    return Config(
        source=ns.source,
        basename=ns.basename,
        quality=ns.quality,
        allow_api=ns.allow_api,
        deess=ns.deess,
        transcript=ns.transcript,
        whisper_model=ns.whisper_model,
        workdir=ns.workdir,
        keep_workdir=ns.keep_workdir,
        verbose=ns.verbose,
    )


def main(argv: Optional[list[str]] = None) -> int:
    cfg = parse_args(argv)
    setup_logging(cfg.verbose)
    try:
        return run(cfg)
    except KeyboardInterrupt:
        LOGGER.error("Interrupted.")
        return 130
    except subprocess.CalledProcessError as e:
        LOGGER.error("Subprocess failed (%s): %s", e.returncode, e)
        return EXIT_MODEL


if __name__ == "__main__":
    sys.exit(main())
