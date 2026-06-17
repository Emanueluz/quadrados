import cv2
import numpy as np


def mudar_opacidade_frames(frame):
    img=frame
    overlay=img.copy()
    alpha=0.5 # porcentagem da opacidade
    cv2.rectangle(overlay, (100,100),(640,640), (0,155,150),-1)
    resultado = cv2.addWeighted(overlay,alpha,img,1-alpha,0)
    return resultado

def main(cam_index=0):
    alpha=0.5; beta=0.5; gamma=0;
    cap = cv2.VideoCapture(cam_index)
    lorena=cv2.imread("/home/emanuel/Documentos/quadrados/lorena.jpeg",)
    while True:
        ret,frame = cap.read()
        frame_shape=frame.shape
        print(frame_shape)
        lorena = cv2.resize(lorena,(640,480))

        frame_espelhado = cv2.flip(frame, 1)
        gray= cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        blurred = cv2.GaussianBlur(gray,(3,3),2)

        edges = cv2.Canny(blurred,100,150)
        opaco= mudar_opacidade_frames(frame)
        

        cv2.imshow("frame", frame)
        cv2.imshow("frame espelhado", frame_espelhado)
        cv2.imshow('soma das imagens', cv2.addWeighted(frame, alpha, lorena, beta, gamma))
        cv2.imshow("edges", edges)
        cv2.imshow("opaco", opaco)
        
        if cv2.waitKey(1) & 0xFF == ord("q") :
            break
    cap.release()
    cv2.destroyAllWindows() 
main()