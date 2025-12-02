import torch
import numpy as np
import scipy.io.wavfile
from transformers import VitsModel, AutoTokenizer
from fastapi import FastAPI
from fastapi.responses import FileResponse
import uuid
import os

app = FastAPI()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_name = "Benjamin-png/swahili-mms-tts-finetuned"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name)

print("Loading VITS model...")
model = VitsModel.from_pretrained(model_name).to(device)
model.eval()

@app.get("/")
def home():
    return {"status": "Swahili TTS model is running"}

@app.post("/tts")
def tts(text: str):
    if not text:
        return {"error": "Text input is required"}

    # Tokenize text
    inputs = tokenizer(text, return_tensors="pt").to(device)

    # Generate waveform
    with torch.no_grad():
        audio = model(**inputs).waveform

    # Convert to numpy
    audio = audio.squeeze().cpu().numpy()

    # Save WAV to /tmp
    filename = f"/tmp/{uuid.uuid4()}.wav"
    scipy.io.wavfile.write(filename, rate=model.config.sampling_rate, data=audio)

    return FileResponse(
        filename,
        media_type="audio/wav",
        filename="swahili_tts.wav"
    )
