"""
yolo_detector.py - Detecção com YOLO (para comparação)
"""

import cv2
from ultralytics import YOLO
import numpy as np
from pathlib import Path


class YOLOFaceDetector:
    """
    Detector de rostos usando YOLO
    Para comparar com Haar Cascade
    """
    
    def __init__(self, model_name='yolov8n.pt'):
        """Inicializa YOLO"""
        print("⏳ Carregando YOLO...\n")
        
        # Usar modelo YOLOv8 nano (rápido)
        self.model = YOLO(model_name)
        
        print("✓ YOLO carregado!\n")
    
    def detectar_rostos(self, imagem_path, confianca=0.3, debug=True):
        """
        Detecta rostos com YOLO
        """
        print("="*70)
        print("🤖 DETECÇÃO COM YOLO")
        print("="*70 + "\n")
        
        # Inferência
        resultados = self.model(imagem_path, conf=confianca)
        
        # Contar detecções
        num_deteccoes = len(resultados[0].boxes)
        
        if debug:
            print(f"Detecções YOLO: {num_deteccoes}")
            print(f"Confiança mínima: {confianca}\n")
        
        return resultados
    
    def comparar_metodos(self, caminho_imagem, haar_cascade, yolo_results):
        """
        Compara resultados de Haar Cascade vs YOLO
        """
        print("="*70)
        print("📊 COMPARAÇÃO: Haar Cascade vs YOLO")
        print("="*70 + "\n")
        
        imagem = cv2.imread(caminho_imagem)
        cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
        
        # Detecções Haar Cascade
        rostos_haar = haar_cascade.detectMultiScale(cinza, 1.1, 5)
        
        # Detecções YOLO
        num_yolo = len(yolo_results[0].boxes) if yolo_results else 0
        
        print(f"Rostos (Haar Cascade): {len(rostos_haar)}")
        print(f"Rostos (YOLO): {num_yolo}")
        print(f"\nDiferença: {abs(len(rostos_haar) - num_yolo)}")
        
        # Análise
        print("\n📋 ANÁLISE:")
        print("Haar Cascade:")
        print("  + Rápido")
        print("  + Baixo uso de memória")
        print("  - Menos preciso em ângulos difíceis")
        print("  - Sensível a iluminação")
        
        print("\nYOLO:")
        print("  + Mais preciso")
        print("  + Funciona em ângulos variados")
        print("  + Deep learning")
        print("  - Mais lento")
        print("  - Mais memória")
        
        print("\n✅ Conclusão: YOLO é melhor, mas Haar Cascade é prático!\n")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Uso: python3 yolo_detector.py <caminho_imagem>")
        sys.exit(1)
    
    caminho = sys.argv[1]
    
    detector = YOLOFaceDetector()
    resultados = detector.detectar_rostos(caminho)
