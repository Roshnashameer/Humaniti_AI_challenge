---
title: 8x8 Class Quality Assessor
emoji: 🎓
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: mit
---

# 8x8 Class Quality Assessor

An AI-powered tool that analyzes teaching class recordings to provide quality feedback. Classifies recordings as **Poor / Average / Good / Excellent** using criteria that 8x8 supervisors actually use.

## Features

The assessor evaluates multiple quality dimensions:

- ✅ **Homework assignment** - Was homework given?
- ✅ **Rapport building** - Greeting at start
- ✅ **Class conclusion** - Proper closing/recap
- ✅ **New joiner intro** - Welcoming new students
- ✅ **One-to-one engagement** - Individual student questions
- ✅ **Encouraging tone** - Praise and positive reinforcement
- ✅ **Energetic delivery** - Voice energy and pitch variation
- ✅ **Camera visibility** - Face detection and camera-on time
- ✅ **Lighting quality** - Proper brightness levels
- ✅ **Professional background** - 8x8 background detection

## How It Works

Uses three signal groups:

1. **Transcript analysis** (Faster Whisper) - greeting, homework, questions, praise, recap
2. **Audio features** (librosa) - energy and pitch variation for vocal engagement
3. **Video analysis** (OpenCV) - face visibility, camera-off detection, lighting, background matching

Each metric maps to a weighted rubric score, producing a final grade with detailed evidence and timestamps.

## Usage

1. Upload a class recording (mp4, mov, mkv, webm)
2. Select Whisper model:
   - **tiny** = fastest (good for testing)
   - **base** = balanced (recommended)
   - **small** = most accurate (slower)
3. Enable **quick mode** for long classes (analyzes first & last 10 minutes)
4. Click **Assess** to get detailed feedback

## Privacy

✅ **Fully local processing** - recordings never leave this machine  
✅ Uses Faster Whisper, OpenCV, and librosa  
✅ No third-party API calls

## Technical Approach

Supervisor feedback shows quality is judged on observable behaviors, not just speech. The system:

- Extracts transcript, audio, and video signals
- Maps each to weighted rubric scores
- Generates evidence-based reports with timestamps

## Limitations

- Weights/thresholds are hand-set based on supervisor feedback patterns
- Regex-based detection for individual questions and new joiners is heuristic
- Face detection (Haar cascades) struggles with side profiles/low light
- Designed for 8x8 teaching context - may need calibration for other settings

## Run Locally

```bash
# Install ffmpeg
sudo apt install ffmpeg  # Linux
# brew install ffmpeg    # macOS

# Install dependencies
pip install -r requirements.txt

# Optional: add 8x8 background reference image at assets/bg.png

# Run the app
python app.py
```

---

Built for the Humaniti AI Challenge
