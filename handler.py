import runpod
import torch
import numpy as np
import scipy.io.wavfile
from transformers import VitsModel, AutoTokenizer
import uuid
import os

# ------------------------------------------------------------------------------
# Load model
# ------------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_name = "Benjamin-png/swahili-mms-tts-finetuned"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name)

print("Loading VITS model...")
model = VitsModel.from_pretrained(model_name).to(device)
model.eval()

# ------------------------------------------------------------------------------
# Inference Handler
# ------------------------------------------------------------------------------
def handler(event):

    text = event.get("input", {}).get("text", "")

    if not text:
        return {"error": "Missing 'text' field"}

    # Tokenize
    inputs = tokenizer(text, return_tensors="pt").to(device)

    # Generate waveform
    with torch.no_grad():
        audio = model(**inputs).waveform

    # Convert to numpy
    audio = audio.squeeze().cpu().numpy()

    # Output path
    out_path = f"/tmp/{uuid.uuid4()}.wav"
    scipy.io.wavfile.write(out_path, rate=model.config.sampling_rate, data=audio)

    # Upload output & return a link
    return {
        "audio_url": runpod.serverless.utils.upload_output(out_path),
        "sampling_rate": model.config.sampling_rate,
        "text": text
    }

# ------------------------------------------------------------------------------
# Start Serverless
# ------------------------------------------------------------------------------
runpod.serverless.start({"handler": handler})
