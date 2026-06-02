"""
utils.py - Funções auxiliares
Processamento comum para todos os scripts
"""

import cv2
import numpy as np
from pathlib import Path


class ImagemUtils:
    """Utilitários para processamento de imagens"""
    
    @staticmethod
    def carregar_imagem(caminho, mostrar_info=True):
        """Carrega imagem com tratamento de erros"""
        imagem = cv2.imread(caminho)
        if imagem is None:
            raise FileNotFoundError(f"Não consegui abrir: {caminho}")
        
        if mostrar_info:
            altura, largura = imagem.shape[:2]
            print(f"✓ Imagem carregada: {largura}x{altura}")
        
        return imagem
    
    @staticmethod
    def salvar_imagem(imagem, pasta="results", nome_base="resultado"):
        """Salva imagem com timestamp automático"""
        pasta = Path(pasta)
        pasta.mkdir(exist_ok=True)
        
        caminho = pasta / f"{nome_base}.jpg"
        cv2.imwrite(str(caminho), imagem)
        print(f"💾 Salvo: {caminho}")
        
        return str(caminho)
    
    @staticmethod
    def redimensionar(imagem, largura=None, altura=None, proporcao=None):
        """Redimensiona mantendo proporção"""
        h, w = imagem.shape[:2]
        
        if proporcao:
            nova_w = int(w * proporcao)
            nova_h = int(h * proporcao)
        elif largura and not altura:
            proporcao = largura / w
            nova_h = int(h * proporcao)
            nova_w = largura
        elif altura and not largura:
            proporcao = altura / h
            nova_w = int(w * proporcao)
            nova_h = altura
        else:
            return imagem
        
        return cv2.resize(imagem, (nova_w, nova_h))
    
    @staticmethod
    def converter_cinza(imagem):
        """Converte para escala de cinza"""
        if len(imagem.shape) == 3:
            return cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
        return imagem
    
    @staticmethod
    def aplicar_blur(imagem, kernel_size=5):
        """Aplica Gaussian Blur"""
        if kernel_size % 2 == 0:
            kernel_size += 1
        return cv2.GaussianBlur(imagem, (kernel_size, kernel_size), 0)


class DeteccaoUtils:
    """Utilitários para detecção de objetos"""
    
    @staticmethod
    def desenhar_rectangulos(imagem, deteccoes, cor=(0, 255, 0), espessura=2):
        """Desenha retângulos ao redor das detecções"""
        imagem_copia = imagem.copy()
        
        for (x, y, w, h) in deteccoes:
            cv2.rectangle(imagem_copia, (x, y), (x+w, y+h), cor, espessura)
        
        return imagem_copia
    
    @staticmethod
    def desenhar_circulos(imagem, deteccoes, raio=30, cor=(0, 255, 0), espessura=2):
        """Desenha círculos ao redor das detecções"""
        imagem_copia = imagem.copy()
        
        for (x, y, w, h) in deteccoes:
            cx = x + w // 2
            cy = y + h // 2
            cv2.circle(imagem_copia, (cx, cy), raio, cor, espessura)
        
        return imagem_copia
    
    @staticmethod
    def contar_deteccoes(deteccoes):
        """Conta número de detecções"""
        return len(deteccoes)
    
    @staticmethod
    def maior_deteccao(deteccoes):
        """Retorna a maior detecção por área"""
        if not deteccoes:
            return None
        
        areas = [(x, y, w, h, w*h) for (x, y, w, h) in deteccoes]
        return max(areas, key=lambda x: x[4])[:4]
    
    @staticmethod
    def filtrar_por_tamanho(deteccoes, tamanho_min=30):
        """Filtra detecções por tamanho mínimo"""
        return [(x, y, w, h) for (x, y, w, h) in deteccoes if w >= tamanho_min and h >= tamanho_min]


class StatisticsUtils:
    """Utilitários para estatísticas"""
    
    @staticmethod
    def calcular_iou(box1, box2):
        """Calcula Intersection over Union"""
        x1_min, y1_min, w1, h1 = box1
        x2_min, y2_min, w2, h2 = box2
        
        x1_max = x1_min + w1
        y1_max = y1_min + h1
        x2_max = x2_min + w2
        y2_max = y2_min + h2
        
        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)
        
        inter_area = max(0, inter_x_max - inter_x_min) * max(0, inter_y_max - inter_y_min)
        
        box1_area = w1 * h1
        box2_area = w2 * h2
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0
    
    @staticmethod
    def comparar_deteccoes(deteccoes1, deteccoes2, iou_threshold=0.5):
        """Compara duas listas de detecções"""
        verdadeiros_positivos = 0
        
        for det1 in deteccoes1:
            for det2 in deteccoes2:
                iou = StatisticsUtils.calcular_iou(det1, det2)
                if iou > iou_threshold:
                    verdadeiros_positivos += 1
                    break
        
        precisao = verdadeiros_positivos / len(deteccoes2) if len(deteccoes2) > 0 else 0
        recall = verdadeiros_positivos / len(deteccoes1) if len(deteccoes1) > 0 else 0
        
        return {
            'precisao': precisao,
            'recall': recall,
            'verdadeiros_positivos': verdadeiros_positivos,
            'falsos_positivos': len(deteccoes2) - verdadeiros_positivos,
            'falsos_negativos': len(deteccoes1) - verdadeiros_positivos
        }


class VideoUtils:
    """Utilitários para processamento de vídeo"""
    
    @staticmethod
    def processar_video(caminho_video, funcao_processamento, salvar=False):
        """Processa vídeo frame a frame"""
        cap = cv2.VideoCapture(caminho_video)
        
        if not cap.isOpened():
            raise FileNotFoundError(f"Não consegui abrir: {caminho_video}")
        
        largura = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        altura = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        
        if salvar:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter('video_processado.mp4', fourcc, fps, (largura, altura))
        
        contador = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_processado = funcao_processamento(frame)
            
            if salvar:
                out.write(frame_processado)
            
            contador += 1
            if contador % 30 == 0:
                print(f"Processado frame {contador}")
        
        cap.release()
        if salvar:
            out.release()
            print(f"✓ Vídeo salvo: video_processado.mp4")
        
        return contador


# Exemplo de uso
if __name__ == "__main__":
    print("📚 Utils carregado com sucesso!")
    print("\nClasses disponíveis:")
    print("- ImagemUtils: Processamento de imagens")
    print("- DeteccaoUtils: Ferramentas de detecção")
    print("- StatisticsUtils: Cálculo de estatísticas")
    print("- VideoUtils: Processamento de vídeos")
