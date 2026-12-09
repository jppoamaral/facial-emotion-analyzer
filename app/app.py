import spaces  # must be the first import on ZeroGPU
import os, urllib.request
import numpy as np
import gradio as gr
from pytorch_grad_cam import GradCAM

# Face detector model file (downloaded once if missing)
TFLITE = 'blaze_face_short_range.tflite'
if not os.path.exists(TFLITE):
    urllib.request.urlretrieve(
        'https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite',
        TFLITE)

import demo_core as d

# Trained model: next to app.py on the Space, or in Google Drive on Colab
MODEL_PATH = 'ResNet18_best.pt' if os.path.exists('ResNet18_best.pt') \
    else '/content/drive/MyDrive/emotion_project/ResNet18_best.pt'
SMALL_PATH = 'SmallCNN_best.pt' if os.path.exists('SmallCNN_best.pt') \
    else '/content/drive/MyDrive/emotion_project/SmallCNN_best.pt'

resnet = d.load_model(MODEL_PATH)
small = d.load_small(SMALL_PATH)
# name -> (model, Grad-CAM, preprocessing)
MODELS = {
    'ResNet18': (resnet, GradCAM(model=resnet, target_layers=[resnet.layer3[-1]]), d.eval_tf),
    'SmallCNN': (small, GradCAM(model=small, target_layers=[small.features[3][4]]), d.small_tf),  # last conv, 6x6
}

@spaces.GPU(duration=5)
def _zerogpu_check():
    """ZeroGPU needs one GPU function to exist. We never call it: the model runs on CPU."""
    return True

NO_FACE = 'No face found: face the camera, in good light'

def analyze_photo(img, choice):
    """Photo mode: one picture in, full result out."""
    if img is None:
        return None, None, None
    m, c, tf = MODELS[choice]
    out = d.analyze(m, c, img, tf)
    if out is None:
        return img, None, NO_FACE
    probs, annotated, heat = out
    return annotated, heat, probs

def analyze_live(frame, smooth, choice):
    """Live mode: called for each webcam frame. Smooths the probabilities over time."""
    if frame is None:
        return None, None, smooth
    m, c, tf = MODELS[choice]
    out = d.analyze(m, c, frame, tf)
    if out is None:
        return None, NO_FACE, None
    probs, _, heat = out
    p = np.array([probs[c] for c in d.CLASSES])
    if smooth is not None:
        p = 0.6 * np.array(smooth) + 0.4 * p   # moving average: stops the label from flickering
    return heat, {c: float(v) for c, v in zip(d.CLASSES, p)}, p.tolist()

with gr.Blocks(title='Facial Emotion Analyzer') as demo:
    gr.Markdown(
        '# Facial Emotion Analyzer\n'
        'ResNet18 or SmallCNN, trained on FER2013 · 7 emotions · Grad-CAM shows where the model looks (red = important).\n\n'
        '**Try to fool it!** Images are processed and **not saved**.')
    choice = gr.Radio(['ResNet18', 'SmallCNN'], value='ResNet18', label='Model')
    with gr.Tab('📸 Photo'):
        with gr.Row():
            photo_in = gr.Image(sources=['webcam', 'upload'], type='numpy', label='Take a photo')
            photo_out = gr.Image(label='Detected face', interactive=False)
        with gr.Row():
            photo_heat = gr.Image(label='Grad-CAM', interactive=False)
            photo_label = gr.Label(num_top_classes=3, label='Top 3 emotions')
        photo_in.change(analyze_photo, [photo_in, choice], [photo_out, photo_heat, photo_label])
        choice.change(analyze_photo, [photo_in, choice], [photo_out, photo_heat, photo_label])
    with gr.Tab('🎥 Live'):
        smooth = gr.State(None)
        with gr.Row():
            live_in = gr.Image(sources=['webcam'], streaming=True, type='numpy', label='Webcam')
            live_heat = gr.Image(label='Grad-CAM', interactive=False)
        live_label = gr.Label(num_top_classes=3, label='Top 3 emotions (smoothed)')
        choice.change(lambda: None, None, smooth)  # reset smoothing when the model changes
        live_in.stream(analyze_live, [live_in, smooth, choice], [live_heat, live_label, smooth],
                       stream_every=0.3, concurrency_limit=4)
    gr.Markdown('Deep Learning final project · João Amaral · Dallas Baptist University')

if __name__ == '__main__':
    demo.launch(share=True, debug=True)
