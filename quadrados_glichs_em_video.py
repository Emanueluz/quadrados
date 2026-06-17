from ultralytics import YOLO
import numpy as np
import cv2 as cv
import math
import random
from glitch_this import *
from PIL import Image



# Load a model
video_input_path = '/home/emanuel/Vídeos/VID_20241130_172428_367.mp4'
video_output_path = '/home/emanuel/Vídeos/video_saida.mp4'
 
model = YOLO("yolo11n.pt")  # load an official model

font = cv.FONT_HERSHEY_PLAIN

start_point=(0,0)
end_point=(1,1)

#
cap = cv.VideoCapture(video_input_path)
width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv.CAP_PROP_FPS))

#configuração de saida
fourcc = cv.VideoWriter_fourcc(*'mp4v')
out = cv.VideoWriter(video_output_path, fourcc, fps, (width, height))
glit= ImageGlitcher()
 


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
            cv.line(frame, start_point, end_point, (a,b,c), 3)
            start_point=(x1,y2)
            cv.rectangle(frame, (x1, y1), (x2, y2), (a,b,c), 3)
            cv.putText(frame, "vasco", (x1, y1), font, 1, (a,b,c), 3)
    # if frame is read correctly ret is True
    #annotated_frame = (ret,frame).plot()

    # Escreve no vídeo de saída
    
    
    frame= Image.fromarray(frame)
    frame=glit.glitch_image(frame,4, color_offset=True,gif=False,glitch_change=-1)
 
    frame=np.array(frame)
 
    #frame=cv.cvtColor(frame, cv.COLOR_BGR2RGB)

    out.write(frame)
    if not ret:
        print("Can't receive frame (stream end?). Exiting ...")
        break
    # Our operations on the frame come here
    #gray = cv.cvtColor(frame, cv.COLOR_BGR2BGR565)
    # Display the resulting frame

    cv.imshow('frame', frame)

    if cv.waitKey(1) == ord('q'):
        break

# Libera recursos
cap.release()
out.release()
cv.destroyAllWindows()

