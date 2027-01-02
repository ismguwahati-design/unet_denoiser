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

# Full CORS support for Wix Velo & sandboxed Wix HTML iframes
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
)

# --- AUDIO & CHUNKING CONFIGURATION ---
SR = 16000
N_FFT = 512
HOP_LENGTH = 128
CHUNK_SECONDS = 2.0
CHUNK_SAMPLES = int(SR * CHUNK_SECONDS)  # 32,000 samples -> 256 STFT frames
OVERLAP_SAMPLES = CHUNK_SAMPLES // 2     # 50% overlap for seamless stitching

# --- BUILD U-NET ARCHITECTURE ---
def build_unet(input_shape=(257, 256, 1)):
    inputs = tf.keras.Input(shape=input_shape)

    # Encoder
    c1 = tf.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same")(inputs)
    p1 = tf.keras.layers.MaxPooling2D((2, 2), padding="same")(c1)

    c2 = tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same")(p1)
    p2 = tf.keras.layers.MaxPooling2D((2, 2), padding="same")(c2)

    # Bottleneck
    b = tf.keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same")(p2)

    # Decoder
    u1 = tf.keras.layers.UpSampling2D((2, 2))(b)
    u1 = tf.keras.layers.Cropping2D(((0, 1), (0, 0)))(u1)
    concat1 = tf.keras.layers.Concatenate()([u1, c2])
    c3 = tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same")(concat1)

    u2 = tf.keras.layers.UpSampling2D((2, 2))(c3)
    u2 = tf.keras.layers.Cropping2D(((0, 1), (0, 0)))(u2)
    concat2 = tf.keras.layers.Concatenate()([u2, c1])
    c4 = tf.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same")(concat2)

    # Soft Time-Frequency Mask (0 to 1)
    mask = tf.keras.layers.Conv2D(1, (1, 1), activation="sigmoid", padding="same")(c4)
    outputs = tf.keras.layers.Multiply()([inputs, mask])

    return tf.keras.Model(inputs, outputs)

# --- LOAD MODEL WEIGHTS (LOCAL OR FROM WEIGHTS_URL) ---
model = build_unet()
weights_loaded = False
weight_error = None

WEIGHTS_PATH = "model.weights.h5"
WEIGHTS_URL = os.getenv("WEIGHTS_URL", "").strip()

try:
    # Download from Cloud Storage if WEIGHTS_URL is provided
    if WEIGHTS_URL:
        print(f"Downloading weights from WEIGHTS_URL...")
        urllib.request.urlretrieve(WEIGHTS_URL, WEIGHTS_PATH)

    # Check that file exists and is not a tiny 130-byte Git LFS pointer
    if os.path.exists(WEIGHTS_PATH) and os.path.getsize(WEIGHTS_PATH) > 1024:
        model.load_weights(WEIGHTS_PATH)
        weights_loaded = True
        print(f"Loaded weights successfully ({os.path.getsize(WEIGHTS_PATH)} bytes).")
    else:
        size = os.path.getsize(WEIGHTS_PATH) if os.path.exists(WEIGHTS_PATH) else 0
        weight_error = f"Weights file missing or invalid size ({size} bytes)."
        print(weight_error)
except Exception as e:
    weight_error = str(e)
    print(f"Failed to load weights: {weight_error}")

# --- LONG AUDIO CHUNKING & HANN OVERLAP-ADD ---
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

    # batch_size=4 keeps peak RAM low on 1-minute+ audio files
    denoised_mags_norm = model.predict(batch_input, batch_size=4, verbose=0)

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
    return {
        "status": "ready",
        "weights_loaded": weights_loaded,
        "detail": weight_error if not weights_loaded else "ok"
    }

@app.post("/denoise")
async def denoise_endpoint(file: UploadFile = File(...)):
    suffix = os.path.splitext(file.filename)[1] or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        # Supports MP3, WAV, M4A, OGG up to 3 minutes (180s)
        audio, _ = librosa.load(tmp_path, sr=SR, mono=True, duration=180.0)
        if len(audio) == 0:
            raise HTTPException(status_code=400, detail="Empty or invalid audio file.")

        clean_audio = denoise_long_audio(audio)

        out_buffer = io.BytesIO()
        sf.write(out_buffer, clean_audio, SR, format="WAV")
        out_buffer.seek(0)

        return StreamingResponse(
            out_buffer,
            media_type="audio/wav",
            headers={"Content-Disposition": "attachment; filename=denoised_audio.wav"}
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
