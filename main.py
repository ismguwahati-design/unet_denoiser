import os
import io
import glob
import tempfile
import threading
import numpy as np
import librosa
import soundfile as sf
import tensorflow as tf
from fastapi import FastAPI, UploadFile, File, Header, HTTPException
from fastapi.responses import Response

app = FastAPI(title="U-Net Audio Denoiser API")

# --- Configuration ---
API_KEY = os.environ.get("API_KEY", "your-secret-key")
TARGET_SR = 16000
MAX_SECONDS = 12  # Safely handles 10-second WAV and MP3 files
HOP_LENGTH = 128

model = None
INPUT_SHAPE = None
model_lock = threading.Lock()


def find_model_path() -> str:
    """Finds MODEL_PATH or auto-detects the first .keras / .h5 file in /app."""
    env_path = os.environ.get("MODEL_PATH", "model.keras")
    if os.path.exists(env_path):
        return env_path

    matches = glob.glob("**/*.keras", recursive=True) + glob.glob("**/*.h5", recursive=True)
    if matches:
        print(f"Auto-detected model file: {matches[0]}", flush=True)
        return matches[0]

    print("ERROR: Model file not found. Files inside /app:", os.listdir("."), flush=True)
    raise FileNotFoundError(
        f"No .keras or .h5 model file found in /app (checked '{env_path}'). "
        "Verify the file is committed and pushed to your GitHub repo."
    )


def get_model():
    """Thread-safe lazy loader so Uvicorn binds port 8080 immediately."""
    global model, INPUT_SHAPE
    if model is None:
        with model_lock:
            if model is None:
                path = find_model_path()
                print(f"Loading TensorFlow model from {path}...", flush=True)
                loaded = tf.keras.models.load_model(path, compile=False)
                INPUT_SHAPE = loaded.input_shape
                model = loaded
                print(f"Model loaded successfully. Input shape: {INPUT_SHAPE}", flush=True)
    return model


@app.on_event("startup")
def warmup_in_background():
    """Starts loading the model in the background right after port 8080 opens."""
    threading.Thread(target=get_model, daemon=True).start()


def load_audio_bytes(raw_bytes: bytes, filename: str) -> np.ndarray:
    """Reads WAV directly in RAM or decodes MP3/M4A via ffmpeg + librosa."""
    ext = os.path.splitext(filename or "")[1].lower()
    if ext == ".wav":
        audio, orig_sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if orig_sr != TARGET_SR:
            audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=TARGET_SR)
        return audio

    suffix = ext if ext else ".mp3"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(raw_bytes)
        tmp.flush()
        audio, _ = librosa.load(tmp.name, sr=TARGET_SR, mono=True)
    return audio


def denoise_1d_waveform(net, audio: np.ndarray) -> np.ndarray:
    """Chunked inference for 1D waveform U-Nets: (batch, samples, 1)."""
    chunk_samples = INPUT_SHAPE[1] or 32000
    orig_len = len(audio)

    remainder = orig_len % chunk_samples
    if remainder != 0:
        audio = np.pad(audio, (0, chunk_samples - remainder))

    chunks = audio.reshape(-1, chunk_samples)
    model_in = np.expand_dims(chunks, axis=-1).astype(np.float32)

    preds = net.predict(model_in, verbose=0)
    return preds.squeeze(-1).reshape(-1)[:orig_len]


def denoise_2d_spectrogram(net, audio: np.ndarray) -> np.ndarray:
    """Chunked inference for 2D STFT spectrogram U-Nets: (batch, freq_bins, frames, 1)."""
    freq_bins = INPUT_SHAPE[1] or 256
    time_frames = INPUT_SHAPE[2] or 128
    n_fft = (freq_bins - 1) * 2

    stft = librosa.stft(audio, n_fft=n_fft, hop_length=HOP_LENGTH)
    mag = np.abs(stft)
    phase = np.angle(stft)

    log_mag = np.log1p(mag)
    orig_frames = log_mag.shape[1]

    remainder = orig_frames % time_frames
    if remainder != 0:
        log_mag_padded = np.pad(log_mag, ((0, 0), (0, time_frames - remainder)))
    else:
        log_mag_padded = log_mag

    num_chunks = log_mag_padded.shape[1] // time_frames
    patches = np.split(log_mag_padded, num_chunks, axis=1)
    model_in = np.stack(patches, axis=0)[..., np.newaxis].astype(np.float32)

    preds = net.predict(model_in, verbose=0).squeeze(-1)
    denoised_log_mag = np.concatenate(list(preds), axis=1)[:, :orig_frames]
    denoised_mag = np.expm1(np.maximum(denoised_log_mag, 0.0))

    denoised_stft = denoised_mag * np.exp(1j * phase)
    return librosa.istft(denoised_stft, hop_length=HOP_LENGTH, length=len(audio))


@app.get("/")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "input_shape": str(INPUT_SHAPE),
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    x_api_key: str = Header(None),
):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty audio file")

    try:
        net = get_model()
        audio = load_audio_bytes(raw_bytes, file.filename)

        # Cap at MAX_SECONDS to protect RAM and Wix's 14s timeout
        max_samples = TARGET_SR * MAX_SECONDS
        if len(audio) > max_samples:
            audio = audio[:max_samples]

        peak = np.max(np.abs(audio))
        if peak > 0:
            audio = audio / peak

        if len(INPUT_SHAPE) == 4:
            denoised = denoise_2d_spectrogram(net, audio)
        else:
            denoised = denoise_1d_waveform(net, audio)

        if peak > 0:
            denoised = denoised * peak
        denoised = np.clip(denoised, -1.0, 1.0)

        out_buf = io.BytesIO()
        sf.write(out_buf, denoised, TARGET_SR, format="WAV")
        return Response(content=out_buf.getvalue(), media_type="audio/wav")

    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Denoising failed: {str(e)}")
