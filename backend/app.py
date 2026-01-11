from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from inference import generate_caption   # ✅ SAME-FOLDER IMPORT

app = FastAPI(title="Image Captioning API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/predict")
async def predict_caption(file: UploadFile = File(...)):
    image = Image.open(file.file).convert("RGB")
    caption = generate_caption(image)
    return {"caption": caption}
