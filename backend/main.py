import os
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.requests import Request

from backend.model import speech_to_text

app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

@app.get("/")
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/recognize")
async def recognize_audio(file: UploadFile = File(...)):
    path = "temp.wav"
    with open(path, "wb") as f:
        f.write(await file.read())

    text = speech_to_text(path)

    # Simple logic (can be upgraded to LLM)
    if "hello" in text:
        response = "Hi! How can I help you?"
    elif "time" in text:
        from datetime import datetime
        response = f"The time is {datetime.now().strftime('%I:%M %p')}"
    elif "your name" in text:
        response = "I am your deep learning voice assistant."
    else:
        response = "Sorry, I did not understand."

    return JSONResponse({"text": text, "response": response})


