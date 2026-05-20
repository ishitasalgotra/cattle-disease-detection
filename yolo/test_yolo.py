from ultralytics import YOLO
import cv2

# Load trained YOLO model
model = YOLO("runs/detect/train-4/weights/best.pt")


def detect_disease(image_path):

    # Run YOLO prediction
    results = model.predict(
        source=image_path,
        conf=0.01,
        save=False
    )

    result = results[0]

    boxes = result.boxes

    disease_name = "No Disease Detected"

    confidence = 0.0

    # If detections exist
    if len(boxes) > 0:

        class_id = int(boxes[0].cls[0])

        confidence = float(boxes[0].conf[0])

        disease_name = model.names[class_id]

    # Draw bounding boxes
    plotted_image = result.plot()

    # Convert image colors
    plotted_image = cv2.cvtColor(
        plotted_image,
        cv2.COLOR_BGR2RGB
    )

    return disease_name, confidence, plotted_image