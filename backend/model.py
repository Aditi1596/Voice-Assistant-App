#import sys, os


import torch

from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
import librosa
import soundfile as sf

processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h")



def speech_to_text(audio_path):
    audio, rate = librosa.load(audio_path, sr=16000)
    input_values = processor(audio, return_tensors="pt", padding="longest").input_values
    logits = model(input_values).logits
    predicted_ids = torch.argmax(logits, dim=-1)
    transcription = processor.decode(predicted_ids[0])
    return transcription

