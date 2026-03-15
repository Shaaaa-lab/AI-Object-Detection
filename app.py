import warnings
warnings.filterwarnings("ignore")

import torch
import cv2

# Load AI model
model = torch.hub.load('ultralytics/yolov5', 'custom', path='yolov5x.pt')
model.conf = 0.5
# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # AI detection
    results = model(frame)

    # Draw boxes
    frame = results.render()[0]

    cv2.imshow("AI Object Detection", frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
