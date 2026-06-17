import cv2
import mediapipe as mp
import numpy as np
def pontos_das_mãos(mao_esquerda,mao_direita,dedo):
    ponto_esquerdo = mao_esquerda[dedo]  # Dicionário do ponto
    ponto_direito = mao_direita[dedo]    # Dicionário do ponto
    
    # Pega as coordenadas em pixels
    pt1 = (ponto_esquerdo['x_pixel'], ponto_esquerdo['y_pixel'])
    pt2 = (ponto_direito['x_pixel'], ponto_direito['y_pixel'])
    return pt1, pt2
 

def encontrar_areas_fechadas(imagem, linhas):
    """
    Encontra áreas fechadas formadas por linhas
    
    Args:
        imagem: imagem original
        linhas: lista de 4 linhas no formato [(pt1, pt2), ...]
               onde pt1 = (x1, y1) e pt2 = (x2, y2)
    
    Returns:
        áreas: lista de polígonos das áreas fechadas
    """
    
    # Criar um canvas preto
    canvas = np.zeros(imagem.shape[:2], dtype=np.uint8)
    
    # Desenhar as linhas no canvas (formato modificado)
    for linha in linhas:
        pt1, pt2 = linha  # Desempacota os dois pontos
        x1, y1 = pt1      # Extrai coordenadas do primeiro ponto
        x2, y2 = pt2      # Extrai coordenadas do segundo ponto
        cv2.line(canvas, (x1, y1), (x2, y2), 255, 2)
    
    # Fechar as linhas (conectar as extremidades)
    # Encontrar todos os pontos finais das linhas
    pontos_extremidades = []
    for linha in linhas:
        pt1, pt2 = linha
        pontos_extremidades.append(pt1)  # Adiciona o primeiro ponto
        pontos_extremidades.append(pt2)  # Adiciona o segundo ponto
    
    # Conectar as extremidades mais próximas (formar polígono fechado)
    # Método: encontrar o casco convexo dos pontos
    pontos_array = np.array(pontos_extremidades)
    casco = cv2.convexHull(pontos_array)
    
    # Desenhar o polígono fechado
    cv2.fillPoly(canvas, [casco], 255)
    
    # Encontrar contornos das áreas fechadas
    contornos, _ = cv2.findContours(canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Para cada contorno, criar a máscara da área
    areas = []
    for contorno in contornos:
        mascara = np.zeros(imagem.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mascara, [contorno], 255)
        areas.append({
            'contorno': contorno,
            'mascara': mascara,
            'area': cv2.contourArea(contorno)
        })
    
    return areas

def modificar_area(imagem_original,imagem_fonte, mascara):
    resultado = imagem_original.copy()
    
    # Aplicar a máscara: onde a máscara é 255, substituir pelo pixel da imagem fonte
    resultado[mascara == 255] = imagem_fonte[mascara == 255]
    
    return resultado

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
# Inicializa o detector de mãos
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Webcam
cap = cv2.VideoCapture(0)

# ============================================
# DICIONÁRIOS PARA ARMAZENAR OS PONTOS DAS MÃOS
# ============================================
# Inicializa os dicionários vazios a cada frame
# Cada dicionário conterá os 21 pontos da mão com suas coordenadas (x, y, z)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    h, w, _ = frame.shape

    # ============================================
    # CRIA OS DICIONÁRIOS PARA CADA MÃO
    # ============================================
    # A cada frame, recria os dicionários vazios
    mao_esquerda = {}  # Dicionário para armazenar os pontos da mão esquerda
    mao_direita = {}   # Dicionário para armazenar os pontos da mão direita

    if results.multi_hand_landmarks:
        
        # Itera sobre as mãos detectadas junto com suas classificações
        for hand_landmarks, hand_classification in zip(
            results.multi_hand_landmarks,
            results.multi_handedness
        ):
            
            # Identifica se é mão esquerda ou direita
            lado = hand_classification.classification[0].label  # "Left" ou "Right"
            
            # ============================================
            # PREENCHE O DICIONÁRIO CORRESPONDENTE
            # ============================================
            
            # Cria um dicionário temporário para armazenar os pontos desta mão
            pontos_mao = {}
            
            # Percorre todos os 21 pontos da mão
            for idx, lm in enumerate(hand_landmarks.landmark):
                # Cada ponto é armazenado com suas coordenadas x, y, z
                # lm.x, lm.y, lm.z estão em coordenadas normalizadas (0 a 1)
                pontos_mao[idx] = {
                    'x': lm.x,      # Coordenada X normalizada (0-1)
                    'y': lm.y,      # Coordenada Y normalizada (0-1)
                    'z': lm.z,      # Profundidade (relativa ao punho)
                    'x_pixel': int(lm.x * w),  # Coordenada X em pixels
                    'y_pixel': int(lm.y * h)   # Coordenada Y em pixels
                }
            
            # Armazena no dicionário correto baseado no lado
            if lado == "Left":
                mao_esquerda = pontos_mao  # Dicionário com os 21 pontos da mão esquerda
            elif lado == "Right":
                mao_direita = pontos_mao   # Dicionário com os 21 pontos da mão direita
            
            # ============================================
            # DESENHA OS PONTOS NA TELA (OPCIONAL)
            # ============================================
            
            # Desenha as conexões da mão
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )
            
            # Desenha cada ponto com seu número
            for idx, lm in enumerate(hand_landmarks.landmark):
                x = int(lm.x * w)
                y = int(lm.y * h)
                # COMENTANDO TEMPORARIAMENTE OS PONTOS DAS MÃOS  
               
                # Círculo no ponto
                cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)
                
                # Número do ponto
                cv2.putText(
                    frame,
                    str(idx),
                    (x + 5, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 255, 255),
                    1
                )
               
            # Mostra o lado da mão na tela (L ou R)
            ponto_punho = hand_landmarks.landmark[0]
            x_punho = int(ponto_punho.x * w)
            y_punho = int(ponto_punho.y * h)
            
            cor_lado = (0, 0, 255) if lado == "Left" else (255, 0, 0)  # Esquerda=vermelho, Direita=azul
            
            cv2.putText(
                frame,
                f"{lado[0]}",  # "L" ou "R"
                (x_punho - 20, y_punho - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                cor_lado,
                2
            )
          
    # ============================================
    # EXEMPLOS DE COMO ACESSAR OS DICIONÁRIOS
    # ============================================
    
    # Mostra informações no terminal a cada 30 frames (opcional)
    if cv2.getTickCount() % 30 == 0:  # A cada ~30 frames
        if mao_esquerda:
            print(f"\n🖐️ MÃO ESQUERDA detectada!")
            print(f"   Total de pontos: {len(mao_esquerda)}")
            print(f"   Coordenada do punho (ponto 0): x={mao_esquerda[0]['x']:.3f}, y={mao_esquerda[0]['y']:.3f}")
            print(f"   Ponta do dedão (ponto 4): x={mao_esquerda[4]['x']:.3f}, y={mao_esquerda[4]['y']:.3f}")
        
        if mao_direita:
            print(f"\n✋ MÃO DIREITA detectada!")
            print(f"   Total de pontos: {len(mao_direita)}")
            print(f"   Coordenada do punho (ponto 0): x={mao_direita[0]['x']:.3f}, y={mao_direita[0]['y']:.3f}")
            print(f"   Ponta do dedão (ponto 4): x={mao_direita[4]['x']:.3f}, y={mao_direita[4]['y']:.3f}")
    
    # ============================================
    # MOSTRA OS DICIONÁRIOS NA TELA (DEBUG)
    # ============================================
    
    # Exibe os dicionários no canto superior esquerdo da tela
    y_offset = 30
    """
    if mao_esquerda:
        cv2.putText(frame, f"Esquerda: {len(mao_esquerda)} pontos", (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        y_offset += 20
    
    if mao_direita:
        cv2.putText(frame, f"Direita: {len(mao_direita)} pontos", (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    """

    if mao_direita and mao_esquerda:
        #cv2.line(    imagem,    ponto_inicial,    ponto_final,    cor,    espessura)
        #CINZAA
        #linha entre indicadores
        pt1,pt2=pontos_das_mãos(mao_esquerda,mao_direita,8)
        cv2.line(    frame,    pt1,pt2,    (255,255,255),    1)

        #linha entre polegares
        pt3,pt4=pontos_das_mãos(mao_esquerda,mao_direita,4)
        cv2.line(    frame,    pt3,pt4,    (255,255,255),    1)


        #linha entre indicador e polegar esquerdos
        cv2.line(    frame,    pt1,pt3,    (255,255,255),    1)
        
        #linha entre indicador e polegar direitos
        cv2.line(    frame,    pt2,pt4,    (255,255,255),    1)
        

        #SOBEL
        #linha entre   medios
        pt5,pt6=pontos_das_mãos(mao_esquerda,mao_direita,12)
        cv2.line(    frame,    pt5,pt6,    (255,255,255),    1)

        
        #linha entre indicador e polegar esquerdos
        cv2.line(    frame,    pt1,pt5,    (255,255,255),    1)
        #linha entre indicador e polegar direitos
        cv2.line(    frame,    pt2,pt6,    (255,255,255),    1)


        #OTSU
        #linha entre   medios
        pt7,pt8=pontos_das_mãos(mao_esquerda,mao_direita,16)
        cv2.line(    frame,    pt7,pt8,    (255,255,255),    1)

        
        #linha entre indicador e polegar esquerdos
        cv2.line(    frame,    pt5,pt7,    (255,255,255),    1)
        #linha entre indicador e polegar direitos
        cv2.line(    frame,    pt6,pt8,    (255,255,255),    1)

        #OURIER
        #linha entre   medios
        pt9,pt10=pontos_das_mãos(mao_esquerda,mao_direita,20)
        cv2.line(    frame,    pt9,pt10,    (255,255,255),    1)

        
        #linha entre indicador e polegar esquerdos
        cv2.line(    frame,    pt7,pt9,    (255,255,255),    1)
        #linha entre indicador e polegar direitos
        cv2.line(    frame,    pt8,pt10,    (255,255,255),    1)





        areas1=encontrar_areas_fechadas(frame, [(pt1,pt2),(pt3,pt4),(pt1,pt3),(pt2,pt4)])
        areas2=encontrar_areas_fechadas(frame, [(pt5,pt6),(pt1,pt2),(pt1,pt5),(pt2,pt6)])
        areas3=encontrar_areas_fechadas(frame, [(pt7,pt8),(pt5,pt6),(pt5,pt7),(pt6,pt8)])   
        areas4=encontrar_areas_fechadas(frame, [(pt9,pt10),(pt7,pt8),(pt7,pt9),(pt8,pt10)])     
        for i, area in enumerate(areas1):
            kernel_size=(5,5)
            media_filter = cv2.blur(frame, kernel_size)
            '''frame_cinza=cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frame_cinza_bgr = cv2.cvtColor(frame_cinza, cv2.COLOR_GRAY2BGR)'''
            frame = modificar_area(frame, media_filter, area['mascara'])
        for i, area in enumerate(areas2):
            '''frame_cinza=cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frame_SOBEL = cv2.cvtColor(frame_cinza, cv2.COLOR_GRAY2BGR)
            gX = cv2.Sobel(frame_SOBEL, ddepth=cv2.CV_32F, dx=1, dy=0,  )
            gY = cv2.Sobel(frame_SOBEL, ddepth=cv2.CV_32F, dx=0, dy=1,  )  
            combined = cv2.addWeighted(gX, 0.5, gY, 0.5, 0)'''
            gaussian_filter = cv2.GaussianBlur(frame, (5, 5), sigmaX=1.5)
            frame = modificar_area(frame, gaussian_filter, area['mascara'])
        for i, area in enumerate(areas3):
            
            #frame_LAPLACE=aplicar_filtro_laplace_colorido(frame, ksize=3, escala=1, delta=0, realcar=False)
            median_filter = cv2.medianBlur(frame, 5)
            frame = modificar_area(frame, median_filter, area['mascara'])
        for i, area in enumerate(areas4):
            
            '''frame_RGB=cv2.bitwise_not(frame_LAPLACE )'''
            bilateral_filter = cv2.bilateralFilter(frame, d=9, sigmaColor=75, sigmaSpace=75)

            frame = modificar_area(frame, bilateral_filter, area['mascara'])
            
    
    
    cv2.imshow("Hand Keypoints", frame)
    
    key = cv2.waitKey(1)
    if key == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()



# ============================================
# FUNÇÕES ÚTEIS PARA ACESSAR OS DICIONÁRIOS
# ============================================



def get_ponto_mao(mao_dict, ponto_id):
    """
    Retorna as coordenadas de um ponto específico da mão
    
    Args:
        mao_dict: Dicionário da mão ('mao_esquerda' ou 'mao_direita')
        ponto_id: Índice do ponto (0 a 20)
    
    Returns:
        Dicionário com as coordenadas do ponto ou None se não existir
    """
    if mao_dict and ponto_id in mao_dict:
        return mao_dict[ponto_id]
    return None

def get_coordenadas_pixel(mao_dict, ponto_id):
    """
    Retorna as coordenadas em pixel de um ponto específico
    """
    ponto = get_ponto_mao(mao_dict, ponto_id)
    if ponto:
        return (ponto['x_pixel'], ponto['y_pixel'])
    return None

def calcular_distancia_pontos(mao_dict, ponto1, ponto2):
    """
    Calcula a distância entre dois pontos da mesma mão
    """
    if mao_dict and ponto1 in mao_dict and ponto2 in mao_dict:
        p1 = mao_dict[ponto1]
        p2 = mao_dict[ponto2]
        distancia = ((p1['x'] - p2['x'])**2 + (p1['y'] - p2['y'])**2)**0.5
        return distancia
    return None

# Exemplo de uso após o loop (os dicionários estarão vazios aqui)
# Para usar as funções, você precisaria armazenar os dicionários em uma lista
# ou processar dentro do loop principal