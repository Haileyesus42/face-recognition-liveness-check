# 🔐 Secure FaceID System

A professional-grade biometric authentication system built with **Python**, featuring a modern UI and State-of-the-Art (SOTA) face recognition.

---

## Key Features
* **SOTA Recognition:** Uses the **InsightFace (ArcFace)** backbone for high-precision matching.
* **Modern UI:** Built with **CustomTkinter** for a sleek, dark-themed user experience.
* **CPU Optimized:** Defaults to the `buffalo_sc` model for real-time performance without a GPU.
* **Biometric Encryption:** Saves faces as mathematical embeddings (`.pkl`) rather than raw images for improved security.
* **Liveness Check:** Detects eye blinks to prevent access using static photos.

## Tech Stack
* **GUI:** [CustomTkinter](https://github.com/TomSchimansky/CustomTkinter)
* **AI Engine:** [InsightFace](https://github.com/deepinsight/insightface)
* **Processing:** OpenCV & ONNX Runtime
