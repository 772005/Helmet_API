from ultralytics import YOLO

model = YOLO("best.pt")

results = model("helmet.jpg", save=True)