# youtube-audio-cleanup

Clean noisy YouTube audio (static, hiss, hum, wind, low SNR, voice buried under
noise) on Apple Silicon, producing a watchable MP4 + a standalone cleaned MP3,
with an optional Whisper transcript.

Local-first: free models do the work. An optional paid API tier is available
for the hardest cases.

## What this does (and doesn't)

**Fixes well**
- Broadband hiss, mains hum, HVAC rumble, wind buffeting, room tone
- Soft background music or chatter that's masking speech
- Inconsistent loudness across a video (output is normalised to broadcast spec)

**Does not fix**
- **Hard clipping** — once a waveform is squared off, the original peaks are gone.
- **Fully masked speech** — if the SNR is below ~ -6 dB the vocal stem will be
  more artifact than voice.
- **Unsupported languages** — Demucs is trained primarily on English/European
  vocal material. Tonal languages and singing in non-Western styles still work
  but with more residue.
- **Audio that was never recorded** — no model can hallucinate missing words.
  The cleanup stops at "make what's there clearer."

This is not magic. If a clip is unrecoverable the output will still sound
better than the input, but it will not match a clean studio recording.

## Hardware target

Designed for: MacBook Neo (Mac17,5), Apple A18 Pro, **8 GB unified memory**,
macOS 26.5, PyTorch with MPS.

The script streams chunks instead of loading whole audio tensors. Peak RAM
in `best` mode on a 10-minute video stays under ~3 GB.

If you're on a different Apple Silicon Mac with more RAM, it'll still work
and will not get faster than the MPS bottleneck of the active model.

## Install

```bash
# system
brew install ffmpeg
# Rust toolchain is needed to build `deepfilterlib` (no Py3.12 wheel as of writing):
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
source "$HOME/.cargo/env"

# repo
git clone https://github.com/shubhambakre/youtube-audio-cleanup.git
cd youtube-audio-cleanup

python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

First run will additionally download:
- Demucs `htdemucs_ft` ensemble weights (~320 MB)
- DeepFilterNet weights (~50 MB)
- faster-whisper model (~250 MB for `small`)

## Usage

```bash
python clean_youtube.py URL_OR_PATH BASENAME [options]
```

Outputs:
- `BASENAME.cleaned.mp3` — standalone cleaned voice
- `BASENAME.cleaned.mp4` — original video stream + cleaned audio
- `BASENAME.cleaned.srt`, `BASENAME.cleaned.txt` — only with `--transcript`

### Examples

```bash
# Best local quality (default):
python clean_youtube.py "https://youtu.be/XXXX" lecture

# Fast pass for previewing:
python clean_youtube.py "https://youtu.be/XXXX" lecture --quality fast

# Studio tier (ElevenLabs API; requires ELEVENLABS_API_KEY env var):
export ELEVENLABS_API_KEY=...
python clean_youtube.py "https://youtu.be/XXXX" lecture --quality studio --allow-api

# With sibilance reduction + transcript:
python clean_youtube.py "https://youtu.be/XXXX" lecture --deess --transcript
```

## Quality tiers

| Tier   | Pipeline                                  | Measured on 10-min clip (A18 Pro / 8 GB) | Cost |
|--------|-------------------------------------------|------------------------------------------|------|
| fast   | DeepFilterNet only                        | **38 s** wall-clock (~16x realtime)      | free |
| best   | Demucs `htdemucs_ft` -> DeepFilterNet     | **14 min 10 s** (~0.7x realtime)         | free |
| studio | ElevenLabs Voice Isolator API             | ~2 min (network bound, not benchmarked here) | paid |

Peak system memory observed during `best` (vm_stat sampled every 2 s):
**~5.5 GB used / ~750 MB free**. Demucs is the dominant cost; DFN adds <15 s.

`best` is the right default for noisy talking-head and lecture material. `fast`
is a preview; the cleanup is real but doesn't pull voice out from underneath
heavy interference. `studio` matters when local separation isn't enough and
you don't mind round-tripping a few MB to a vendor.

### Why not Resemble Enhance locally?

On 8 GB unified memory Resemble Enhance will OOM-kill the process during
inference. We intentionally don't include it. If you have a 16 GB+ machine
and want to add it as a fourth tier, the integration point is the `cleaned`
variable in `run()`.

## Resumability

Every stage writes a deterministic file in `workdir/`. Re-running the same
command after a crash skips completed stages:

```
workdir/01_source.*           downloaded merged video+audio
workdir/02_input_44100.wav    decoded stereo wav
workdir/03_vocals.wav         Demucs vocal stem (best/studio only)
workdir/04_denoised_from_*    DFN / ElevenLabs output (suffix names its input
                              stem so changing --quality won't reuse a stale
                              denoise from a different upstream)
workdir/05_postproc.wav       highpass + deess + loudnorm
```

Pass `--workdir somewhere` to keep multiple jobs separate.

## API key handling

The script reads `ELEVENLABS_API_KEY` from the environment. As a fallback it
will read `~/.elevenlabs_key`, but only if that file is mode 600. **Never
paste an API key into a chat with an AI assistant** — if you have, rotate it
immediately.

## Exit codes

| Code | Meaning           |
|------|-------------------|
| 0    | success           |
| 2    | user error (bad args, missing tool, missing file) |
| 3    | download failed   |
| 4    | model load / inference failed |
| 5    | remote API failed |
| 130  | interrupted (Ctrl-C) |

## Model licences

- **Demucs (`htdemucs_ft`)**: MIT, weights released by Facebook AI Research.
- **DeepFilterNet**: MIT.
- **faster-whisper**: MIT; the model checkpoints carry OpenAI's MIT-style
  release.
- **ElevenLabs**: their terms apply to anything you upload. Don't send
  recordings whose contents you aren't authorised to send.

## Known failure modes

1. yt-dlp can fail on age-gated, members-only, region-blocked, private, or
   livestream-not-yet-ended URLs. Error message tells you which.
2. A handful of PyTorch ops still aren't ported to MPS. When that happens the
   script catches `NotImplementedError`, runs the failing chunk on CPU, and
   continues on MPS. Logged at WARNING level.
3. `htdemucs_ft` on a host with <2 GB free RAM may stall on swap. Close
   browsers before running `best` on long inputs.
4. The two-pass loudnorm pass-1 occasionally emits malformed JSON on very
   short inputs (<10 s); the script will exit 4 with a clear message.

## Repo layout

```
clean_youtube.py     single-file pipeline; main() is a thin orchestrator
requirements.txt     pinned deps
README.md            you're reading it
LICENSE              MIT
.gitignore           excludes media, secrets, caches
```
