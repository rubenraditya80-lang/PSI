import torch
from pathlib import Path
import cv2
import os
from ultralytics import YOLO

model = YOLO("yolo11n.pt")  

results = model.train(
    data="data.yaml",
    epochs=100,
    imgsz=64,
    batch=32,
    name="trash-detection",
)

model = YOLO("runs/detect/trash-detection4/weights/best.pt")

results = model.predict(
    source="valid/images",
    conf=0.5,
    save=True
)
