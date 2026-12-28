import os
import io
import tempfile
import numpy as np
import librosa
import soundfile as sf
import tensorflow as tf
from fastapi import FastAPI, UploadFile, File, Header, HTTPException
from fastapi.responses import Response

app = FastAPI(title="U-Net Audio Denoiser API")

# --- Configuration ---
MODEL_PATH = os.environ.get("MODEL_PATH", "model.keras")
API_KEY = os.environ.get("API_KEY", "your-secret-key")
TARGET_SR = 16000
MAX_SECONDS = 12  # Safely handles 10-second WAV and MP3 uploads

# STFT settings (used automatically if your U-Net expects a 4D spectrogram input)
N_FFT = 510       # Produces 256 frequency bins (N_FFT // 2 + 1)
HOP_LENGTH = 128

# Load model once at startup
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
INPUT_SHAPE = model.input_shape  # e.g., (None, 32000, 1) OR (None, 256, 128, 1)


def load_audio_bytes(raw_bytes: bytes, filename: str) -> np.ndarray:
    """Loads WAV directly in RAM or decodes MP3 via ffmpeg/librosa."""
    ext = os.path.splitext(filename or "")[1].lower()
    if ext == ".wav":
        audio, orig_sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if orig_sr != TARGET_SR:
            audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=TARGET_SR)
        return audio

    # Fallback for .mp3, .m4a, .ogg, etc.
    suffix = ext if ext else ".mp3"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(raw_bytes)
        tmp.flush()
        audio, _ = librosa.load(tmp.name, sr=TARGET_SR, mono=True)
    return audio


def denoise_1d_waveform(audio: np.ndarray) -> np.ndarray:
    """Runs chunked inference for 1D U-Net models: (batch, samples, 1)."""
    chunk_samples = INPUT_SHAPE[1] or 32000
    orig_len = len(audio)

    remainder = orig_len % chunk_samples
    if remainder != 0:
        audio = np.pad(audio, (0, chunk_samples - remainder))

    chunks = audio.reshape(-1, chunk_samples)
    model_in = np.expand_dims(chunks, axis=-1).astype(np.float32)

    preds = model.predict(model_in, verbose=0)
    denoised = preds.squeeze(-1).reshape(-1)
    return denoised[:orig_len]


def denoise_2d_spectrogram(audio: np.ndarray) -> np.ndarray:
    """Runs chunked inference for 2D STFT U-Net models: (batch, freq_bins, frames, 1)."""
    freq_bins = INPUT_SHAPE[1] or 256
    time_frames = INPUT_SHAPE[2] or 128
    n_fft = (freq_bins - 1) * 2

    stft = librosa.stft(audio, n_fft=n_fft, hop_length=HOP_LENGTH)
    mag = np.abs(stft)
    phase = np.angle(stft)

    # Log-compress magnitude
    log_mag = np.log1p(mag)
    orig_frames = log_mag.shape[1]

    # Pad time frames to an exact multiple of time_frames
    remainder = orig_frames % time_frames
    if remainder != 0:
        pad_width = time_frames - remainder
        log_mag_padded = np.pad(log_mag, ((0, 0), (0, pad_width)))
    else:
        log_mag_padded = log_mag

    # Slice into patches of (freq_bins, time_frames)
    num_chunks = log_mag_padded.shape[1] // time_frames
    patches = np.split(log_mag_padded, num_chunks, axis=1)
    model_in = np.stack(patches, axis=0)[..., np.newaxis].astype(np.float32)

    preds = model.predict(model_in, verbose=0).squeeze(-1)

    # Stitch patches back together
    denoised_log_mag = np.concatenate(list(preds), axis=1)[:, :orig_frames]
    denoised_mag = np.expm1(np.maximum(denoised_log_mag, 0.0))

    # Reconstruct audio using original phase
    denoised_stft = denoised_mag * np.exp(1j * phase)
    denoised_audio = librosa.istft(denoised_stft, hop_length=HOP_LENGTH, length=len(audio))
    return denoised_audio


@app.get("/")
def health():
    return {"status": "ok", "model_input_shape": str(INPUT_SHAPE)}


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    x_api_key: str = Header(None)
):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty audio file")

    try:
        audio = load_audio_bytes(raw_bytes, file.filename)

        # Cap at MAX_SECONDS to prevent Wix 14s timeout or RAM spikes
        max_samples = TARGET_SR * MAX_SECONDS
        if len(audio) > max_samples:
            audio = audio[:max_samples]

        # Normalize peak amplitude safely before inference
        peak = np.max(np.abs(audio))
        if peak > 0:
            audio = audio / peak

        # Automatically route based on U-Net input dimensions
        if len(INPUT_SHAPE) == 4:
            denoised = denoise_2d_spectrogram(audio)
        else:
            denoised = denoise_1d_waveform(audio)

        # Restore original volume scale and prevent clipping
        if peak > 0:
            denoised = denoised * peak
        denoised = np.clip(denoised, -1.0, 1.0)

        out_buf = io.BytesIO()
        sf.write(out_buf, denoised, TARGET_SR, format="WAV")
        return Response(content=out_buf.getvalue(), media_type="audio/wav")

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Denoising failed: {str(e)}")
