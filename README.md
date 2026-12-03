# Face Recognition Login

A desktop face-login demo: register a face once, then authenticate from a webcam by comparing face embeddings.

Built with InsightFace's `buffalo_sc` (ArcFace) model on ONNX Runtime — small enough to run real-time on a CPU, no GPU required. The UI is a two-page Tkinter app with a live camera preview, deliberately holding off on any inference until a button is pressed so the preview stays at 30 fps.

> **Not production-ready.** This demonstrates the recognition loop, not a secure biometric system. See [Limitations](#limitations) before using it for anything that matters.

## How it works

```
 webcam ──► live preview (Tkinter, ~30 fps, no AI)
                 │
        button press only
                 ▼
      InsightFace FaceAnalysis (buffalo_sc)
                 │  512-d normalised embedding
                 ├── register: pickle to face_db/<name>.pkl
                 └── login:   cosine similarity vs. every .pkl
                              sim > 0.5 → access granted
```

Embeddings are stored instead of images, so the app never keeps a photo of the user — but a leaked embedding is still biometric data; treat `face_db/` as sensitive.

## Requirements

- Python 3.9+
- A working webcam
- `insightface`, `onnxruntime`, `opencv-python`, `numpy`, `Pillow` (see `requirements.txt`)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

The `buffalo_sc` model (~10 MB) is downloaded automatically by InsightFace on first run.

## Usage

1. **Register** — open *Register New User*, type a name, show exactly one face, and press *Capture Face*. An embedding is written to `face_db/<name>.pkl`.
2. **Log in** — return to the login page and press *Login Now*. The app reports the matched name, or denies access.
3. Ctrl-C or close the window to release the camera.

## Tuning

- **Similarity threshold** — `sim > 0.5` in `main.py`. Lower admits more false accepts; higher rejects legitimate users. Tune against your own captures rather than trusting the default.
- **Model size** — `FaceAnalysis(name='buffalo_sc')` prioritises speed. `buffalo_l` is more accurate and substantially slower on CPU.
- **Camera index** — `cv2.VideoCapture(0)`; change if you have more than one camera.

## Limitations

- **No liveness detection.** A printed photo or a phone screen showing the enrolled face will authenticate. This is why the project is described as a recognition demo, not a secure login.
- **One enrolled face per name**, single frame per registration — no multi-sample averaging, no re-enrolment flow.
- **Plain pickle storage**, no encryption at rest, and `face_db/` is a local directory.
- **Threshold is a constant**, not calibrated per user or per camera.
- **No lockout, audit log, or rate limiting.**

Adding blink/head-movement liveness (or an anti-spoofing model) is the prerequisite for any real deployment.

## Files

```
main.py           Tkinter app: login page, register page, camera loop, matching
utils.py          Small Tkinter widget helpers
requirements.txt  insightface, onnxruntime, opencv-python, numpy, Pillow
face_db/          Enrolled embeddings (git-ignored)
```

## License

MIT — see [LICENSE](LICENSE).
