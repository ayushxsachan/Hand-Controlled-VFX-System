# AI Gesture-Controlled Audio Reactive VFX System

An Iron Man / Doctor Strange inspired webcam VFX demo built with Python, OpenCV, MediaPipe, and audio-reactive visual effects.

## Features

- Real-time hand tracking with MediaPipe
- Finger counting from 0 to 5
- Gesture-based effect switching
- Fireball, lightning, neon trail, aura, spell circle, and explosion effects
- Pinch-triggered burst effects
- Audio-reactive pulses, particle bursts, glow intensity, and bass-driven visuals
- Works with:
  - a local music file for beat-synced playback analysis
  - a live microphone for reactive mode
  - a demo pulse mode if audio dependencies are unavailable

## Project Structure

- `hand_tracker.py` - MediaPipe hand landmarks, finger counting, gesture detection
- `vfx_engine.py` - real-time VFX rendering and particle systems
- `music_visualizer.py` - beat detection from music file or microphone
- `main.py` - webcam loop, input handling, rendering, and HUD

## Recommended Python Version

Use Python `3.10` or `3.11` for the smoothest package compatibility on Windows.
If you are on Python `3.12`, use `mediapipe==0.10.14` or newer because `0.10.9` may not be available.

## Installation

Create and activate a virtual environment, then install the tested package set:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install opencv-python==4.10.0.84
pip install mediapipe==0.10.9
pip install numpy==1.26.4
pip install pygame==2.6.1
pip install librosa==0.10.2.post1
pip install sounddevice==0.4.7
```

For Python `3.12`, use:

```powershell
pip install opencv-python==4.10.0.84
pip install mediapipe==0.10.14
pip install numpy==1.26.4
pip install pygame==2.6.1
pip install librosa==0.10.2.post1
pip install sounddevice==0.4.7
```

Or install everything at once:

```powershell
pip install -r requirements.txt
```

## Run

### 1. Demo pulse mode

```powershell
python main.py
```

### 2. Microphone reactive mode

```powershell
python main.py --mic
```

### 3. Music file beat-sync mode

```powershell
python main.py --music "C:\path\to\track.mp3"
```

## Gesture Controls

- One finger -> Fireball mode
- Two fingers -> Lightning mode
- Three fingers -> Neon trail mode
- Closed fist -> Explosion mode
- Open palm -> Aura mode
- Four fingers -> Magic spell mode
- Thumb-index pinch -> Instant explosion burst

## Keyboard Controls

- `Q` or `Esc` -> quit
- `Space` -> return to gesture-driven mode
- `1` -> Fireball
- `2` -> Lightning
- `3` -> Neon
- `4` -> Explosion
- `5` -> Aura
- `6` -> Spell

## Notes

- If `sounddevice` is missing or your microphone is blocked, the app still runs in demo pulse mode.
- Music-file sync uses `librosa` to analyze the track before playback starts.
- Webcam view is mirrored by default for a natural AR feel.
