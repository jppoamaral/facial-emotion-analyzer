# Facial Emotion Analyzer

Deep Learning final project · Dallas Baptist University · December 2026

A deep learning system that detects a face and classifies its expression into **7 emotions** (angry, disgust, fear, happy, sad, surprise, neutral), with **Grad-CAM** heatmaps that show which parts of the face drive each prediction. It runs on a photo or live from a webcam.

**Live demo:** https://jppoamaral-facial-emotion-analyzer.hf.space
**Colab notebook:** https://colab.research.google.com/drive/1L8PAS4pUt4-xqygq-PghzuCypbpqr83C?usp=sharing

## Purpose

**Research question:** *How well does a model trained on one dataset work on another, and what is it looking at?*

- Train on **FER2013** (natural faces from the web) and test on **CK+** (posed faces from a lab) **without retraining**.
- Compare a **SmallCNN** trained from scratch with a pretrained **ResNet18** (transfer learning).
- Use **Grad-CAM** to see where the model looks, comparing layer 4 (4×4 grid) and layer 3 (7×7 grid).
- Main metric: **macro-F1**, so every emotion counts the same despite class imbalance (happy has 17× more images than disgust).

## Results

| Model | FER2013 accuracy | FER2013 macro-F1 | CK+ accuracy | CK+ macro-F1 |
|---|---|---|---|---|
| SmallCNN (1.2M params, from scratch) | 0.679 | 0.644 | **0.746** | **0.705** |
| ResNet18 (11.2M params, ImageNet pretrained) | **0.712** | **0.707** | 0.722 | 0.682 |

- Transfer learning improved FER2013 macro-F1 by about 6 points, mostly on the hardest emotions (disgust 0.57 → 0.77, fear 0.45 → 0.56), but did **not** improve on CK+.
- Both models scored higher on posed CK+ faces than on natural FER2013 faces: going from natural to posed faces is the easy direction.
- Grad-CAM (layer 3) shows real facial cues (lowered eyebrows for anger, wide eyes for fear and surprise) but also shortcuts (hands, image borders, watermark text).

## Repository structure

```
facial-emotion-analyzer/
├── notebooks/
│   └── Emotion_Analyzer.ipynb   # data, training, evaluation and Grad-CAM (Colab)
├── app/
│   ├── app.py                   # Gradio web app (photo + live webcam, model switch)
│   ├── demo_core.py             # face detection, preprocessing, prediction, Grad-CAM
│   ├── requirements.txt         # Python packages for the app
│   └── packages.txt             # Linux system libraries (Hugging Face Spaces)
└── README.md
```

## How to run the code

### 1. Training and evaluation (Google Colab)

1. Open `notebooks/Emotion_Analyzer.ipynb` in Google Colab (or use the Colab link above).
2. Select **Runtime → Change runtime type → T4 GPU**. On CPU, one epoch takes about 11 minutes instead of about 13 seconds.
3. Run the cells in order. The notebook:
   - mounts Google Drive and saves everything to `MyDrive/emotion_project/` (checkpoints, history, figures, results table);
   - downloads FER2013 and CK+ from Hugging Face (no API key needed);
   - trains the SmallCNN (30 epochs, about 7 minutes on a T4) and ResNet18 (15 epochs, about 9 minutes);
   - evaluates both models on FER2013 test and CK+, and draws the Grad-CAM heatmaps.
4. To skip retraining the SmallCNN, run the cell under *"Use code cell below to load CNN instead of retraining it"* instead of the training cell.

### 2. Live demo

**Online:** open https://jppoamaral-facial-emotion-analyzer.hf.space. Free Hugging Face Spaces sleep after inactivity, so the first load can take about a minute.

**Locally** (Python 3.10–3.12):

```bash
git clone https://github.com/jppoamaral/facial-emotion-analyzer.git
cd facial-emotion-analyzer/app
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt gradio spaces

# Download the trained weights from the Hugging Face Space into this folder
curl -L -o ResNet18_best.pt https://huggingface.co/spaces/jppoamaral/facial-emotion-analyzer/resolve/main/ResNet18_best.pt
curl -L -o SmallCNN_best.pt https://huggingface.co/spaces/jppoamaral/facial-emotion-analyzer/resolve/main/SmallCNN_best.pt

python app.py
```

Then open the local URL that Gradio prints (http://127.0.0.1:7860). The MediaPipe face detector model is downloaded automatically on the first run.

**In Google Colab:** install with `!pip install -q mediapipe grad-cam gradio spaces "qrcode[pil]"`, copy `app.py` and `demo_core.py` into `/content`, mount Google Drive (the app loads the weights from `MyDrive/emotion_project/`), then run:

```python
import app
app.demo.launch(share=True, prevent_thread_lock=True)
print(app.demo.share_url)
```

## Important setup notes

- **Model weights** (`ResNet18_best.pt`, 45 MB, and `SmallCNN_best.pt`, 5 MB) are not stored in this repository. They are created by the notebook, and the trained copies are hosted on the [Hugging Face Space](https://huggingface.co/spaces/jppoamaral/facial-emotion-analyzer/tree/main).
- **OpenCV conflict in Colab:** installing MediaPipe can leave two OpenCV packages that break `cv2` (`module 'cv2' has no attribute 'CascadeClassifier'`). Fix it, then restart the session:
  ```
  !pip uninstall -y -q opencv-python opencv-contrib-python opencv-python-headless
  !pip install -q opencv-contrib-python
  ```
- **Linux system libraries:** MediaPipe needs `libgl1`, `libglib2.0-0`, `libegl1` and `libgles2` (listed in `app/packages.txt`). Colab already has them.
- **Hugging Face ZeroGPU:** free Gradio Spaces run on ZeroGPU, which requires one `@spaces.GPU` function and `import spaces` as the first import. The app includes both, but runs the model on CPU (about 0.05 s per image), so it uses no GPU quota.
- **Privacy:** the app does not save any images.

## Data

| Dataset | Use | Source |
|---|---|---|
| FER2013 | Training and in-domain test (28,709 / 3,589 / 3,589) | Hugging Face `AutumnQiu/fer2013` |
| CK+ | Cross-dataset test (927 images after dropping 54 "contempt") | Hugging Face `AlirezaF138/ckplus-dataset` |

Both datasets are mapped to the same 7 labels. CK+ has no "neutral" class.

## Limitations

- A facial expression is not the same as a feeling: posed expressions are strong, real ones are subtle.
- Labels are subjective (human agreement on FER2013 is about 65%).
- CK+ is small (309 expressions × 3 frames), so the cross-dataset result suggests rather than proves.
- Fairness across age, gender and skin tone was not tested. This model should not be used to make decisions about people.

## Team

| Name | GitHub |
|---|---|
| João Amaral | [@jppoamaral](https://github.com/jppoamaral) |

Single-member project.

## References

- Goodfellow et al. (2013). *Challenges in Representation Learning: A report on three machine learning contests* (FER2013).
- Lucey et al. (2010). *The Extended Cohn-Kanade Dataset (CK+)*.
- He et al. (2016). *Deep Residual Learning for Image Recognition* (ResNet).
- Selvaraju et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*.
- Deng et al. (2009). *ImageNet: A Large-Scale Hierarchical Image Database*.
- Libraries: PyTorch, torchvision, pytorch-grad-cam, MediaPipe, Gradio, Hugging Face Datasets and Spaces, scikit-learn, Google Colab.
- AI assistance: Claude (Anthropic) was used as a coding and writing assistant.
