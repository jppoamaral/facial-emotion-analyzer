import os, threading
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from PIL import Image
from torchvision import models, transforms as T
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

CLASSES = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
DEVICE = 'cpu'  # fast enough (~0.05 s per image) and avoids ZeroGPU limits
LOCK = threading.Lock()  # Grad-CAM is not thread-safe: one image at a time

# 1. Model: same architecture as training, then load the saved weights
def load_model(path):
    m = models.resnet18(weights=None)
    m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, 7))
    m.load_state_dict(torch.load(path, map_location=DEVICE))
    return m.to(DEVICE).eval()

class SmallCNN(nn.Module):
    # Same architecture as in training
    def __init__(self, n_classes=7):
        super().__init__()
        def block(c_in, c_out, drop):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                nn.MaxPool2d(2), nn.Dropout(drop))
        self.features = nn.Sequential(block(1, 32, 0.1), block(32, 64, 0.2), block(64, 128, 0.3), block(128, 256, 0.3))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Linear(256, 128), nn.ReLU(inplace=True), nn.Dropout(0.4), nn.Linear(128, n_classes))
    def forward(self, x):
        return self.head(self.features(x))

def load_small(path):
    m = SmallCNN()
    m.load_state_dict(torch.load(path, map_location=DEVICE))
    return m.to(DEVICE).eval()

# SmallCNN preprocessing: exactly eval_tf from training (48x48, 1 channel)
small_tf = T.Compose([T.Grayscale(1), T.Resize((48, 48)), T.ToTensor(), T.Normalize([0.5], [0.5])])

# 2. Preprocessing: exactly res_eval_tf from training
eval_tf = T.Compose([
    T.Grayscale(3), T.Resize((112, 112)), T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# 3. Face detector: MediaPipe, with OpenCV as a backup
detector = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
    base_options=mp_python.BaseOptions(model_asset_path=os.path.abspath('blaze_face_short_range.tflite')),
    min_detection_confidence=0.5))
try:
    haar = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
except Exception:
    haar = cv2.CascadeClassifier()  # empty: backup not available

def find_face(rgb):
    """Returns (x, y, w, h) of the largest face, or None."""
    res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    boxes = [(d.bounding_box.origin_x, d.bounding_box.origin_y, d.bounding_box.width, d.bounding_box.height)
             for d in res.detections]
    if not boxes and not haar.empty():  # backup detector
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        boxes = [tuple(b) for b in haar.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))]
    return max(boxes, key=lambda b: b[2] * b[3]) if boxes else None

def crop_face(rgb, box, margin=0.2):
    """Square crop around the face with a margin, like FER2013 faces."""
    x, y, w, h = box
    side = int(max(w, h) * (1 + 2 * margin))
    cx, cy = x + w // 2, y + h // 2
    H, W = rgb.shape[:2]
    x0, y0 = max(cx - side // 2, 0), max(cy - side // 2, 0)
    x1, y1 = min(x0 + side, W), min(y0 + side, H)
    return rgb[y0:y1, x0:x1], (x0, y0, x1, y1)

def analyze(model, cam, rgb, tf=None):
    """rgb: HxWx3 uint8. Returns (probs dict, annotated frame, heatmap) or None if no face."""
    box = find_face(rgb)
    if box is None:
        return None
    face, (x0, y0, x1, y1) = crop_face(rgb, box)
    x = (tf or eval_tf)(Image.fromarray(face)).unsqueeze(0).to(DEVICE)
    with LOCK:
        with torch.no_grad():
            probs = F.softmax(model(x), dim=1)[0].cpu().numpy()
        top = int(probs.argmax())
        heat = cam(input_tensor=x, targets=[ClassifierOutputTarget(top)])[0]
    gray3 = np.array(Image.fromarray(face).convert('L').convert('RGB').resize((heat.shape[1], heat.shape[0])), dtype=np.float32) / 255
    overlay = show_cam_on_image(gray3, heat, use_rgb=True)
    overlay = cv2.resize(overlay, (336, 336), interpolation=cv2.INTER_CUBIC)
    annotated = rgb.copy()
    cv2.rectangle(annotated, (x0, y0), (x1, y1), (31, 122, 112), 4)
    cv2.putText(annotated, f"{CLASSES[top]} {probs[top]:.0%}", (x0, max(y0 - 12, 30)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (31, 122, 112), 3)
    return {c: float(p) for c, p in zip(CLASSES, probs)}, annotated, overlay
