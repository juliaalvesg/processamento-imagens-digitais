"""
face_detector.py - Detecção de Rostos + Desfoque para Privacidade
Processamento Digital de Imagens - Capstone Project
"""

import cv2
import numpy as np
import os
from pathlib import Path


class FacePrivacyDetector:
    """
    Detector de rostos com desfoque para privacidade
    
    Técnicas utilizadas:
    1. Blur & Preprocessing (Gaussian Blur, Threshold)
    2. Edge Detection (Canny, Sobel)
    3. Face Detection (Haar Cascade)
    4. Blend/Paste (ROI + Máscaras)
    5. YOLO (comparação)
    """
    
    def __init__(self):
        """Inicializa o detector"""
        print("⏳ Carregando modelos...\n")
        
        # Haar Cascade para detecção de rostos
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        
        # Haar Cascade para olhos (opcional)
        eye_cascade_path = cv2.data.haarcascades + 'haarcascade_eye.xml'
        self.eye_cascade = cv2.CascadeClassifier(eye_cascade_path)
        
        print("✓ Haar Cascade carregado")
        print("✓ Detector pronto!\n")
    
    # ETAPA 1: BLUR & PREPROCESSING (Threshold & Blur Analysis)
    @staticmethod
    def preprocessar_imagem(imagem, debug=False):
        """
        Etapa 1: Preprocessing (Blur & Threshold)
        
        Técnicas:
        - Gaussian Blur (redução de ruído)
        - Threshold (binarização)
        - Contrast enhancement
        """
        print("1️⃣  PREPROCESSING (Blur & Threshold)")
        
        # Converter para cinza
        cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
        
        # Gaussian Blur (reduz ruído)
        blur = cv2.GaussianBlur(cinza, (5, 5), 0)
        
        # Threshold Otsu (binarização)
        _, threshold = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Equalizar histograma (melhora contraste)
        equalized = cv2.equalizeHist(blur)
        
        if debug:
            print("   ✓ Imagem em cinza")
            print("   ✓ Gaussian Blur aplicado")
            print("   ✓ Threshold Otsu aplicado")
            print("   ✓ Histograma equalizado\n")
        
        return cinza, blur, threshold, equalized
    
    # ETAPA 2: EDGE DETECTION (Canny, Sobel, Harris)
    @staticmethod
    def detectar_bordas(imagem, debug=False):
        """
        Etapa 2: Detecção de Bordas e Cantos
        
        Técnicas:
        - Canny Edge Detection
        - Sobel (gradientes)
        - Harris Corner Detection
        """
        print("2️⃣  EDGE & CORNER DETECTION")
        
        cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(cinza, (5, 5), 0)
        
        # Canny Edge Detection
        edges_canny = cv2.Canny(blur, 100, 200)
        
        # Sobel (gradientes em X e Y)
        sobel_x = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)
        sobel_combined = np.sqrt(sobel_x**2 + sobel_y**2).astype(np.uint8)
        
        # Harris Corner Detection
        harris = cv2.cornerHarris(blur, 2, 3, 0.04)
        harris_normalized = cv2.normalize(harris, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        
        if debug:
            print("   ✓ Canny Edge Detection")
            print("   ✓ Sobel Gradients (X e Y)")
            print("   ✓ Harris Corner Detection\n")
        
        return {
            'canny': edges_canny,
            'sobel': sobel_combined,
            'harris': harris_normalized
        }
    
    # ETAPA 3: FACE DETECTION (Haar Cascade)
    def detectar_rostos(self, imagem, scale_factor=1.1, min_neighbors=5, debug=False):
        """
        Etapa 3: Detecção de Rostos e Objetos
        
        Usa Haar Cascade para detecção robusta
        """
        print("3️⃣  FACE DETECTION (Haar Cascade)")
        
        cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
        
        # Detectar rostos
        rostos = self.face_cascade.detectMultiScale(
            cinza,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=(30, 30)
        )
        
        if debug:
            print(f"   ✓ {len(rostos)} rosto(s) detectado(s)")
            for (x, y, w, h) in rostos:
                print(f"      - Rosto em: ({x}, {y}) tamanho: {w}x{h}")
        
        print()
        return rostos
    
    # ETAPA 4: BLEND/PASTE & ROI (Composição Visual)
    @staticmethod
    def aplicar_desfoque_privacidade(imagem, rostos, blur_strength=51, debug=False):
        """
        Etapa 4: Desfoque para Privacidade (Blend/Paste)
        
        Técnicas:
        - ROI (Region of Interest)
        - Máscara binária
        - Gaussian Blur + Blend
        """
        print("4️⃣  BLEND/PASTE - Desfoque para Privacidade")
        
        imagem_processada = imagem.copy()
        
        for idx, (x, y, w, h) in enumerate(rostos):
            # 1. ROI (Região de Interesse)
            roi = imagem_processada[y:y+h, x:x+w]
            
            # 2. Desfoque Gaussian
            rosto_desfocado = cv2.GaussianBlur(roi, (blur_strength, blur_strength), 0)
            
            # 3. Máscara circular (opcional, mais elegante)
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.circle(mask, (w//2, h//2), max(w, h)//2, 255, -1)
            mask = cv2.GaussianBlur(mask, (51, 51), 0)
            
            # 4. Blend (misturar original com desfocado)
            mask_inv = cv2.bitwise_not(mask)
            roi_original = roi.copy()
            
            # Blend com máscara
            rosto_final = (roi_original * (1 - mask[:,:,np.newaxis]/255) + 
                          rosto_desfocado * (mask[:,:,np.newaxis]/255)).astype(np.uint8)
            
            # 5. Paste (colar de volta na imagem)
            imagem_processada[y:y+h, x:x+w] = rosto_final
            
            if debug:
                print(f"   ✓ Rosto {idx+1}: ROI extraída, desfocada e colada")
        
        print()
        return imagem_processada
    
    # ETAPA 5: COMPARAÇÃO (para apresentação)
    @staticmethod
    def desenhar_rectangulos(imagem, rostos, color=(0, 255, 0), thickness=2):
        """Desenha retângulos ao redor dos rostos"""
        imagem_com_retangulos = imagem.copy()
        
        for (x, y, w, h) in rostos:
            cv2.rectangle(imagem_com_retangulos, (x, y), (x+w, y+h), color, thickness)
            cv2.putText(imagem_com_retangulos, 'Face', (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        
        return imagem_com_retangulos
    

    # PIPELINE COMPLETO
    def processar_imagem(self, caminho_imagem, salvar_resultados=True, debug=True):
        """
        Pipeline completo de processamento
        """
        print("="*70)
        print("🎯 PIPELINE DE PROCESSAMENTO - DETECÇÃO DE ROSTOS")
        print("="*70 + "\n")
        
        # Carregar imagem
        imagem = cv2.imread(caminho_imagem)
        if imagem is None:
            print(f"❌ Erro: Não consegui abrir {caminho_imagem}")
            return None
        
        altura, largura = imagem.shape[:2]
        print(f"📸 Imagem carregada: {largura}x{altura} pixels\n")
        
        # Etapa 1: Preprocessing
        cinza, blur, threshold, equalized = self.preprocessar_imagem(imagem, debug=debug)
        
        # Etapa 2: Edge Detection
        bordas = self.detectar_bordas(imagem, debug=debug)
        
        # Etapa 3: Face Detection
        rostos = self.detectar_rostos(imagem, debug=debug)
        
        if len(rostos) == 0:
            print("⚠️  Nenhum rosto detectado na imagem!")
            return None
        
        # Etapa 4: Blend/Paste - Desfoque
        imagem_desfocada = self.aplicar_desfoque_privacidade(imagem, rostos, debug=debug)
        
        # Etapa 5: Desenhar retângulos (para comparação)
        imagem_com_boxes = self.desenhar_rectangulos(imagem, rostos)
        
        resultado = {
            'original': imagem,
            'preprocessing': {
                'cinza': cinza,
                'blur': blur,
                'threshold': threshold,
                'equalized': equalized
            },
            'bordas': bordas,
            'rostos_detectados': len(rostos),
            'coordenadas_rostos': rostos,
            'com_boxes': imagem_com_boxes,
            'desfocada': imagem_desfocada
        }
        
        # Resumo
        print("="*70)
        print("✅ PROCESSAMENTO CONCLUÍDO")
        print("="*70)
        print(f"Rostos detectados: {len(rostos)}")
        print(f"Status: Imagens desfocadas para privacidade\n")
        
        # Salvar resultados
        if salvar_resultados:
            self.salvar_resultados(resultado, caminho_imagem)
        
        return resultado
    
    @staticmethod
    def salvar_resultados(resultado, caminho_original):
        """Salva todas as imagens de resultado"""
        nome_base = Path(caminho_original).stem
        pasta_resultados = Path("results")
        pasta_resultados.mkdir(exist_ok=True)
        
        # Salvar resultados
        cv2.imwrite(str(pasta_resultados / f"{nome_base}_original.jpg"), resultado['original'])
        cv2.imwrite(str(pasta_resultados / f"{nome_base}_com_boxes.jpg"), resultado['com_boxes'])
        cv2.imwrite(str(pasta_resultados / f"{nome_base}_desfocada.jpg"), resultado['desfocada'])
        cv2.imwrite(str(pasta_resultados / f"{nome_base}_canny.jpg"), resultado['bordas']['canny'])
        cv2.imwrite(str(pasta_resultados / f"{nome_base}_sobel.jpg"), resultado['bordas']['sobel'])
        cv2.imwrite(str(pasta_resultados / f"{nome_base}_harris.jpg"), resultado['bordas']['harris'])
        
        print(f"💾 Resultados salvos em: {pasta_resultados}/")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Uso: python3 face_detector.py <caminho_imagem>")
        print("Exemplo: python3 face_detector.py ../data/foto.jpg")
        sys.exit(1)
    
    caminho = sys.argv[1]
    
    detector = FacePrivacyDetector()
    resultado = detector.processar_imagem(caminho, salvar_resultados=True, debug=True)
