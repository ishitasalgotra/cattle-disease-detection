from ultralytics import YOLO

# Load YOLOv8 nano model
model = YOLO("yolov8n.pt")

# Train model
model.train(
    data="yolo/data.yaml",
    epochs=20,
    imgsz=640
)

print("YOLO training completed!")