from fastapi import FastAPI, File, UploadFile
from ultralytics import YOLO
from PIL import Image
import io

app = FastAPI(
    title="Helmet Detection API",
    version="1.0.0"
)

# Load the model once when the server starts
model = YOLO("best.pt")


@app.get("/")
def home():
    return {
        "message": "Helmet Detection API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # Read uploaded image
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes))

    # Run inference
    results = model(image)

    predictions = []

    for box in results[0].boxes:

        cls = int(box.cls[0])
        conf = float(box.conf[0])

        predictions.append({
            "class": model.names[cls],
            "confidence": round(conf, 3)
        })

    return {
        "filename": file.filename,
        "detections": predictions
    }