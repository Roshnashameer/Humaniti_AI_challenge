"""8x8 class quality assessor. Fully local: ffmpeg + faster-whisper + OpenCV + librosa."""
import os
os.makedirs("tmp_uploads", exist_ok=True)
os.environ.setdefault("GRADIO_TEMP_DIR", os.path.abspath("tmp_uploads"))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # Windows OpenMP clash workaround
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
import re, subprocess, tempfile, traceback
import numpy as np, cv2, librosa, gradio as gr
from faster_whisper import WhisperModel

BG_REF = "assets/bg.png"  # screenshot of the official 8x8 background (optional)
_models = {}

def whisper(name="base"):
    if name not in _models:
        print(f"Loading Whisper model '{name}' (first time downloads it)...", flush=True)
        _models[name] = WhisperModel(name, compute_type="int8")
    return _models[name]

def extract_audio(video):
    wav = tempfile.mktemp(suffix=".wav")
    import shutil
    try:
        import imageio_ffmpeg; ff = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        ff = shutil.which("ffmpeg")
    if not ff or not os.path.exists(ff):
        raise RuntimeError("ffmpeg not found. Run: pip install imageio-ffmpeg")
    subprocess.run([ff, "-y", "-i", video, "-ac", "1", "-ar", "16000", wav],
                   check=True, capture_output=True)
    return wav

def transcribe(wav, name="base", quick=True):
    audio, _sr = librosa.load(wav, sr=16000)  # raw audio: avoids PyAV decode issues
    audio = audio.astype(np.float32)
    total = len(audio) / 16000
    W = 600 * 16000  # 10 minutes
    if quick and total > 1200:  # long class: first 10 + last 10 minutes
        parts = [(0.0, audio[:W]), (total - 600, audio[-W:])]
    else:
        parts = [(0.0, audio)]
    out = []
    for off, a in parts:
        segs, _ = whisper(name).transcribe(a, beam_size=1, vad_filter=True)
        for sg in segs:
            out.append((sg.start + off, sg.end + off, sg.text.strip()))
            print(f"  transcribed up to {fmt(sg.end + off)}", flush=True)
    return out

def fmt(t): return f"{int(t//60):02d}:{int(t%60):02d}"

# ---------- transcript signals ----------
PATTERNS = {
    "greeting": r"\b(hello|hi everyone|good (morning|evening|afternoon)|how are you|welcome)\b",
    "homework": r"\b(homework|home work|assignment|worksheet|practice at home)\b",
    "newjoin": r"\b(new (student|joiner|friend|member)|introduce yourself|tell us your name|your name)\b",
    "conclusion": r"\b(see you|bye|that's all for today|next class|thank you everyone|today we learned|recap)\b",
    "praise": r"\b(good job|well done|excellent|very good|great|wonderful|super|nice)\b",
}
def first_hit(segs, pat):
    for s, e, t in segs:
        if re.search(pat, t.lower()): return s, t
    return None

def transcript_features(segs):
    dur = max(segs[-1][1], 1) if segs else 1
    f = {k: first_hit(segs, p) for k, p in PATTERNS.items()}
    f["praise_n"] = sum(len(re.findall(PATTERNS["praise"], t.lower())) for _, _, t in segs)
    f["questions"] = sum(t.count("?") for _, _, t in segs)
    # "<Name>, can you / what is..." style individual calls
    f["individual"] = sum(bool(re.search(r"\b[A-Z][a-z]+,? (can you|what|tell me|your turn|please)", t))
                          for _, _, t in segs)
    f["greet_early"] = bool(f["greeting"] and f["greeting"][0] < 0.1 * dur)
    f["concl_late"] = bool(f["conclusion"] and f["conclusion"][0] > 0.8 * dur)
    words = sum(len(t.split()) for _, _, t in segs)
    f["wpm"] = words / (dur / 60)
    f["dur"] = dur
    return f

# ---------- audio signals ----------
def audio_features(wav):
    y, sr = librosa.load(wav, sr=16000)
    rms = librosa.feature.rms(y=y)[0]
    rms = rms[rms > 0.3 * np.median(rms)]  # speech-ish frames
    f0 = librosa.yin(y[: sr * 120], fmin=75, fmax=400, sr=sr)
    st = 12 * np.log2(f0 / np.median(f0))
    return {"energy_var": float(np.std(rms) / (np.mean(rms) + 1e-9)),
            "pitch_sd": float(np.std(st))}

# ---------- video signals ----------
def video_features(path, every=10):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    try:
        face_cc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if face_cc.empty(): face_cc = None
    except Exception as e:
        print("Face detection unavailable:", e, "| cv2 file:", getattr(cv2, "__file__", "?"), flush=True)
        face_cc = None
    orb = cv2.ORB_create(500); bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    ref = cv2.imread(BG_REF, 0) if os.path.exists(BG_REF) else None
    if ref is None and os.path.exists(BG_REF):
        print(f"Warning: Could not read background reference image at {BG_REF}", flush=True)
    rk = orb.detectAndCompute(ref, None) if ref is not None else None
    faces = dark = off = bg = tot = 0; bright = []; off_times = []
    for i in range(0, n, int(fps * every)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, fr = cap.read()
        if not ok: break
        fr = cv2.resize(fr, (480, int(fr.shape[0] * 480 / fr.shape[1])))
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY); tot += 1
        if g.std() < 8: off += 1; off_times.append(i / fps); continue
        bright.append(g.mean())
        if face_cc is not None:
            faces += len(face_cc.detectMultiScale(g, 1.2, 5, minSize=(40, 40))) > 0
        if rk and rk[1] is not None:
            kp, d = orb.detectAndCompute(g, None)
            if d is not None:
                m = bf.match(rk[1], d); bg += len([x for x in m if x.distance < 40]) > 25
    t = max(tot, 1)
    return {"face": (faces / t) if face_cc is not None else None, "off": off / t, "off_times": off_times,
            "bright": float(np.mean(bright)) if bright else 0,
            "bg": (bg / t) if rk else None}

# ---------- scoring (weights mirror the supervisors' feedback) ----------
def score(tf, af, vf):
    S, ev = {}, []
    def add(name, w, val, msg): S[name] = (w, val); ev.append((val, name, msg))
    h = tf["homework"]
    add("Homework given", 15, 1.0 if h else 0.0,
        f"Homework mentioned at {fmt(h[0])}." if h else "No homework was assigned (supervisors flag this repeatedly).")
    g = tf["greeting"]
    add("Rapport building / intro", 12, 1.0 if tf["greet_early"] else (0.5 if g else 0.0),
        "Greeted the class at the start." if tf["greet_early"] else
        "No proper greeting/rapport before jumping into content." if not g else "Greeting came late.")
    add("Conclusion", 8, 1.0 if tf["concl_late"] else 0.3,
        "Closed with a recap/goodbye." if tf["concl_late"] else "No clear conclusion near the end.")
    add("New joiner intro", 8, 1.0 if tf["newjoin"] else 0.3,
        "Gave new joiners a chance to introduce themselves." if tf["newjoin"] else
        "No sign that new joiners were invited to introduce themselves (may be N/A).")
    ind = min(tf["individual"] / 5, 1)
    add("One-to-one questions", 15, ind,
        f"{tf['individual']} individual questions detected; {tf['questions']} questions in total.")
    add("Pleasant / encouraging", 7, min(tf["praise_n"] / 6, 1),
        f"{tf['praise_n']} praise phrases.")
    en = min(af["energy_var"] / 0.9, 1) * 0.5 + min(af["pitch_sd"] / 3.5, 1) * 0.5
    add("Energetic voice", 10, en,
        f"Vocal variation energy={af['energy_var']:.2f}, pitch SD={af['pitch_sd']:.1f} semitones "
        + ("(lively)." if en > .6 else "(flat; needs more energy)."))
    fv = vf["face"] if vf["face"] is not None else 0.85  # unknown: assume mostly fine
    add("Camera & face visible", 10, max(0, min(fv * 1.2, 1)) * (1 - vf["off"]),
        (f"Face found in {vf['face']:.0%} of samples; " if vf["face"] is not None else "Face detection unavailable; ")
        + f"camera off {vf['off']:.0%}"
        + (f" (e.g. around {fmt(vf['off_times'][0])})." if vf["off_times"] else "."))
    add("Lighting", 5, 1.0 if 70 < vf["bright"] < 200 else 0.3,
        f"Mean brightness {vf['bright']:.0f}/255" + ("." if 70 < vf["bright"] < 200 else " (too dark/bright)."))
    if vf["bg"] is not None:
        add("8x8 background", 10, min(vf["bg"] * 1.2, 1), f"Background detected in {vf['bg']:.0%} of frames.")
    tw = sum(w for w, _ in S.values()); pts = sum(w * v for w, v in S.values())
    total = 100 * pts / tw
    label = "Excellent" if total >= 80 else "Good" if total >= 62 else "Average" if total >= 45 else "Poor"
    return total, label, ev

def assess(video, model_name="base", quick=True, progress=gr.Progress()):
    try:
        return _assess(video, model_name, quick, progress)
    except Exception:
        tb = traceback.format_exc(); print(tb)
        return "## Something failed\nSee the traceback in the box below.", tb

def _assess(video, model_name, quick, progress):
    if video is None: return "Upload a recording.", ""
    import hashlib, json
    print("1/4 video analysis (fast)", flush=True); progress(0.05, desc="Analysing video")
    vf = video_features(video)
    print("2/4 extracting audio", flush=True); progress(0.15, desc="Extracting audio")
    wav = extract_audio(video)
    key = hashlib.md5(f"{os.path.getsize(video)}|{os.path.basename(video)}|{model_name}|{quick}".encode()).hexdigest()
    cp = os.path.join("tmp_uploads", f"tr_{key}.json")
    if os.path.exists(cp):
        print("3/4 transcript loaded from local cache", flush=True)
        segs = [tuple(x) for x in json.load(open(cp, encoding="utf-8"))]
    else:
        print("3/4 transcribing (slow: several minutes, progress bar will not move)", flush=True)
        progress(0.25, desc="Transcribing: slowest step, bar will not move")
        segs = transcribe(wav, model_name, quick)
        json.dump(segs, open(cp, "w", encoding="utf-8"))
    print("4/4 audio analysis", flush=True); progress(0.9, desc="Analysing audio")
    tf, af = transcript_features(segs), audio_features(wav)
    print("done", flush=True)
    total, label, ev = score(tf, af, vf)
    good = [f"- ✅ **{n}**: {m}" for v, n, m in ev if v >= .7]
    bad = [f"- ⚠️ **{n}**: {m}" for v, n, m in ev if v < .7]
    md = (f"## {label}  ({total:.0f}/100)\n\n### Strengths\n" + ("\n".join(good) or "- none") +
          "\n\n### Needs improvement\n" + ("\n".join(bad) or "- none"))
    return md, "\n".join(f"[{fmt(s)}] {t}" for s, _, t in segs)

with gr.Blocks(title="8x8 Class Quality") as demo:
    gr.Markdown("# 8x8 Class Quality Assessor\nRuns fully locally: recordings never leave this machine.")
    inp = gr.File(label="Class recording (mp4, mov, mkv, webm)", file_types=["video"], type="filepath")
    model_dd = gr.Dropdown(["tiny", "base", "small"], value="base", label="Whisper model (tiny=fastest, small=most accurate)")
    quick = gr.Checkbox(True, label="Quick mode: transcribe only first 10 + last 10 min of long classes")
    btn = gr.Button("Assess")
    out = gr.Markdown(); tr = gr.Textbox(label="Transcript", lines=10)
    btn.click(assess, [inp, model_dd, quick], [out, tr])

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port, share=False)