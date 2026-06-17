import cv2
import numpy as np

import cv2
import numpy as np

def aplicar_filtro_laplace_colorido(imagem, ksize=3, escala=1, delta=0, realcar=False):
    """
    Aplica o filtro Laplace em imagens coloridas.
    
    Parâmetros:
    - imagem: imagem colorida (BGR ou RGB)
    - ksize: tamanho do kernel (1, 3, 5, 7...)
    - escala: fator de escala aplicado ao resultado
    - delta: valor adicionado ao resultado
    - realcar: se True, retorna imagem original + laplace (realce)
              se False, retorna apenas o laplace
    
    Retorna:
    - imagem_resultado: imagem colorida com bordas realçadas
    """
    # Garantir que a imagem está em formato uint8
    if imagem.dtype != np.uint8:
        imagem = cv2.convertScaleAbs(imagem)
    
    # Aplicar Laplace em cada canal separadamente
    canais = cv2.split(imagem)
    canais_laplace = []
    
    for canal in canais:
        laplace = cv2.Laplacian(canal, cv2.CV_64F, ksize=ksize, scale=escala, delta=delta)
        laplace = np.absolute(laplace)
        laplace = np.uint8(np.clip(laplace, 0, 255))
        canais_laplace.append(laplace)
    
    # Combinar os canais
    laplace_colorido = cv2.merge(canais_laplace)
    
    # Realçar ou retornar apenas as bordas
    if realcar:
        resultado = cv2.addWeighted(imagem, 1.0, laplace_colorido, 1.0, 0)
        return resultado
    else:
        return laplace_colorido
def aplicar_filtro_passa_baixa_colorido(imagem, tipo='gaussiano', tamanho_kernel=20, sigma=1.0):
    """
    Aplica filtro passa-baixa em imagens coloridas.
    
    Parâmetros:
    - imagem: imagem colorida (BGR ou RGB)
    - tipo: 'media', 'gaussiano', 'mediana' ou 'bilateral'
    - tamanho_kernel: tamanho do kernel (ímpar)
    - sigma: desvio padrão (apenas para gaussiano)
    
    Retorna:
    - imagem_suavizada: imagem colorida com ruídos reduzidos
    """
    # Garantir que a imagem está em formato uint8
    if imagem.dtype != np.uint8:
        imagem = cv2.convertScaleAbs(imagem)
    
    # Aplicar o filtro conforme o tipo escolhido
    if tipo == 'media':
        # Filtro de média simples
        resultado = cv2.blur(imagem, (tamanho_kernel, tamanho_kernel))
    
    elif tipo == 'gaussiano':
        # Filtro Gaussiano
        resultado = cv2.GaussianBlur(imagem, (tamanho_kernel, tamanho_kernel), sigma)
    
    elif tipo == 'mediana':
        # Filtro de mediana (bom para ruído sal e pimenta)
        resultado = cv2.medianBlur(imagem, tamanho_kernel)
    
    elif tipo == 'bilateral':
        # Filtro bilateral (preserva bordas enquanto suaviza)
        # Para colorido, o bilateral funciona diretamente nos 3 canais
        resultado = cv2.bilateralFilter(imagem, tamanho_kernel, sigma*50, sigma*50)
    
    else:
        raise ValueError("Tipo deve ser: 'media', 'gaussiano', 'mediana' ou 'bilateral'")
    
    return resultado
def mudar_opacidade_frames(frame):
    img=frame
    overlay=img.copy()
    alpha=0.5 # porcentagem da opacidade
    cv2.rectangle(overlay, (100,100),(640,640), (0,155,150),-1)
    resultado = cv2.addWeighted(overlay,alpha,img,1-alpha,0)
    return resultado

def main(cam_index=0):
    cap = cv2.VideoCapture(cam_index)
    while True:
        ret,frame = cap.read()
        frame_shape=frame.shape
 
 
        frame_laplace=aplicar_filtro_laplace_colorido(frame)
        frame_passa_baixa=aplicar_filtro_passa_baixa_colorido(frame,tipo="bilateral")
        cv2.imshow("frame", frame)
        cv2.imshow("laplace", frame_laplace)
        cv2.imshow("passa baixa", frame_passa_baixa)
        
        if cv2.waitKey(1) & 0xFF == ord("q") :
            break
    cap.release()
    cv2.destroyAllWindows() 
main()