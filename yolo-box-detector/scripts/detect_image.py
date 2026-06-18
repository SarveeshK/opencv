from ultralytics import YOLO

# Load pretrained model
model = YOLO("yolov8n.pt")

# Run inference
results = model("../models/runs/detect/predict/bus.jpg")

# First image result
result = results[0]

# Iterate through every detected object
for box in result.boxes:

    # Bounding box coordinates
    x1, y1, x2, y2 = box.xyxy[0]

    # Confidence
    confidence = box.conf[0]

    # Class ID
    class_id = int(box.cls[0])

    # Class name
    class_name = result.names[class_id]

    print("-" * 40)
    print("Class      :", class_name)
    print("Confidence :", float(confidence))
    print("Top Left   :", (int(x1), int(y1)))
    print("Bottom Right:", (int(x2), int(y2)))