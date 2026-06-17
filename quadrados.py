from ultralytics import YOLO
import numpy as np
import cv2 as cv
import math
import random


# Load a model
model = YOLO("yolo11n.pt")  # load an official model

font = cv.FONT_HERSHEY_PLAIN

start_point=(0,0)
end_point=(1,1)

cap = cv.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open camera")
    exit()


while True:
    # Capture frame-by-frame
    ret, frame = cap.read()
    frame_processado=model(frame)
    for r in frame_processado:
        boxes = r.boxes
        for box in boxes:
            a,b,c=(int(random.randint(0,256))),(int(random.randint(0,256))),(int(random.randint(0,256)))
            #conf = math.ceil((box.conf[0] * 100)) / 100
            #current_class = box.cls[0]
            #print(box)
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            end_point=(x2,y2)

            #print(start_point, "\n\n\n", end_point)
            cv.line(frame, start_point, end_point, (a,b,c), 1)
            start_point=(x1,y2)
            cv.rectangle(frame, (x1, y1), (x2, y2), (a,b,c), 1)
            cv.putText(frame, "vasco", (x1, y1), font, 1, (a,b,c), 1)
    # if frame is read correctly ret is True
    if not ret:
        print("Can't receive frame (stream end?). Exiting ...")
        break
    # Our operations on the frame come here
    #gray = cv.cvtColor(frame, cv.COLOR_BGR2BGR565)
    # Display the resulting frame
    cv.imshow('frame', frame)
    if cv.waitKey(1) == ord('q'):
        break

# When everything done, release the capture
cap.release()
cv.destroyAllWindows()

