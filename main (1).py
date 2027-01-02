import io
import os
import tempfile
import urllib.request
import numpy as np
import soundfile as sf
import librosa
import tensorflow as tf
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Long Audio Denoiser API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

SR = 16000
N_FFT = 512
HOP_LENGTH = 128
CHUNK_SECONDS = 2.0
CHUNK_SAMPLES = int(SR * CHUNK_SECONDS)
OVERLAP_SAMPLES = CHUNK_SAMPLES // 2

def build_unet(input_shape=(257, 256, 1)):
    inputs = tf.keras.Input(shape=input_shape)
    
    c1 = tf.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same")(inputs)
    p1 = tf.keras.layers.MaxPooling2D((2, 2), padding="same")(c1)
    
    c2 = tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same")(p1)
    p2 = tf.keras.layers.MaxPooling2D((2, 2), padding="same")(c2)
    
    b = tf.keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same")(p2)
    
    u1 = tf.keras.layers.UpSampling2D((2, 2))(b)
    u1 = tf.keras.layers.Cropping2D(((0, 1), (0, 0)))(u1)
    concat1 = tf.keras.layers.Concatenate()([u1, c2])
    c3 = tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same")(concat1)
    
    u2 = tf.keras.layers.UpSampling2D((2, 2))(c3)
    u2 = tf.keras.layers.Cropping2D(((0, 1), (0, 0)))(u2)
    concat2 = tf.keras.layers.Concatenate()([u2, c1])
    c4 = tf.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same")(concat2)
    
    mask = tf.keras.layers.Conv2D(1, (1, 1), activation="sigmoid", padding="same")(c4)
    outputs = tf.keras.layers.Multiply()([inputs, mask])
    
    return tf.keras.Model(inputs, outputs)

model = build_unet()

WEIGHTS_PATH = "model.weights.h5"
WEIGHTS_URL = os.environ.get("WEIGHTS_URL", "").strip()

if WEIGHTS_URL and (not os.path.exists(WEIGHTS_PATH) or os.path.getsize(WEIGHTS_PATH) < 1024):
    urllib.request.urlretrieve(WEIGHTS_URL, WEIGHTS_PATH)

if os.path.exists(WEIGHTS_PATH) and os.path.getsize(WEIGHTS_PATH) >= 1024:
    model.load_weights(WEIGHTS_PATH)

def denoise_long_audio(audio: np.ndarray) -> np.ndarray:
    orig_len = len(audio)
    step = CHUNK_SAMPLES - OVERLAP_SAMPLES
    
    pad_len = (step - (orig_len - CHUNK_SAMPLES) % step) % step
    if orig_len < CHUNK_SAMPLES:
        pad_len = CHUNK_SAMPLES - orig_len
    padded_audio = np.pad(audio, (0, pad_len), mode="constant")
    
    chunks, positions = [], []
    for start in range(0, len(padded_audio) - CHUNK_SAMPLES + 1, step):
        chunks.append(padded_audio[start : start + CHUNK_SAMPLES])
        positions.append(start)
        
    mags, phases = [], []
    for chunk in chunks:
        stft = librosa.stft(chunk, n_fft=N_FFT, hop_length=HOP_LENGTH)[:, :256]
        mags.append(np.log1p(np.abs(stft))[..., np.newaxis])
        phases.append(np.angle(stft))
        
    batch_input = np.array(mags, dtype=np.float32)
    denoised_mags_norm = model.predict(batch_input, batch_size=16, verbose=0)
    
    output_audio = np.zeros_like(padded_audio, dtype=np.float32)
    window_sum = np.zeros_like(padded_audio, dtype=np.float32)
    fade_window = np.hanning(CHUNK_SAMPLES).astype(np.float32)
    
    for idx, start in enumerate(positions):
        clean_mag = np.expm1(denoised_mags_norm[idx, :, :, 0])
        clean_stft = clean_mag * np.exp(1j * phases[idx])
        clean_chunk = librosa.istft(clean_stft, hop_length=HOP_LENGTH, length=CHUNK_SAMPLES)
        
        output_audio[start : start + CHUNK_SAMPLES] += clean_chunk * fade_window
        window_sum[start : start + CHUNK_SAMPLES] += fade_window
        
    output_audio = output_audio / np.maximum(window_sum, 1e-8)
    return output_audio[:orig_len]

@app.get("/")
def health_check():
    weights_loaded = os.path.exists(WEIGHTS_PATH) and os.path.getsize(WEIGHTS_PATH) >= 1024
    return {"status": "ready", "weights_loaded": weights_loaded}

@app.post("/denoise")
async def denoise_endpoint(file: UploadFile = File(...)):
    suffix = os.path.splitext(file.filename)[1] or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        audio, _ = librosa.load(tmp_path, sr=SR, mono=True, duration=180.0)
        if len(audio) == 0:
            raise HTTPException(status_code=400, detail="Invalid or empty audio file.")
            
        clean_audio = denoise_long_audio(audio)
        
        out_buffer = io.BytesIO()
        sf.write(out_buffer, clean_audio, SR, format="WAV")
        out_buffer.seek(0)
        
        return StreamingResponse(
            out_buffer,
            media_type="audio/wav",
            headers={"Content-Disposition": "attachment; filename=denoised_audio.wav"}
        )
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
