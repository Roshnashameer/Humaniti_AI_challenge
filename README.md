# 8x8 Class Quality Assessor

Classifies a class recording as Poor / Average / Good / Excellent and explains why, using the
criteria 8x8 supervisors actually use (background, rapport, one-to-one questions, homework,
intro/conclusion, new-joiner intro, energy, camera/face/lighting).

## Run
    sudo apt install ffmpeg
    pip install -r requirements.txt
    # optional: put a screenshot of the official 8x8 background at assets/bg.png
    python app.py

## Privacy
Everything is local (Whisper, OpenCV, librosa). No recording is sent to a third-party API.
Do not commit recordings. For hosting, use a private Hugging Face Space / private VM and share access with the organiser only.

## Approach (<300 words for submission)
Supervisor feedback shows quality is judged on observable behaviours, not just speech. I extract
three signal groups: transcript (greeting, homework, questions to named kids, praise, recap),
audio (energy and pitch variation), video (face visibility, camera-off, lighting, background
template match). Each maps to a weighted rubric score, then to a label. The report cites evidence
with timestamps.

## Limitations
- Weights/thresholds are hand-set; calibrate against the labelled recordings (tune until the 9 known classes sort correctly).
- Regex-based "individual question" and "new joiner" detection is crude; Whisper may mishear child speech/names.
- Haar face detection struggles with side profiles/low light. "Face not clear" cases (e.g. B441) are only approximated.
- Only 9 labelled examples, so no learned model: a rubric is more honest than overfitting.
