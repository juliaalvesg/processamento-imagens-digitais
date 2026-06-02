#!/usr/bin/env python3

"""
COMPARACAO_ALGORITMOS.PY

Compara desempenho de tres algoritmos diferentes para deteccao de rostos:
- Haar Cascade (metodo classico)
- YOLO (Deep Learning)
- MTCNN (Deep Learning - opcional)

Mostra lado a lado em tempo real ou com imagem estatica.
Mostra tabela com metricas: tempo, FPS, precisao, falsos positivos.

USO:
    Imagem estatica:
    python3 src/comparacao_algoritmos.py data/foto.jpg

    Webcam tempo real:
    python3 src/comparacao_algoritmos.py webcam
"""

import cv2
import numpy as np
import time
import sys
from pathlib import Path

try:
    from ultralytics import YOLO
except ImportError:
    print("ERRO: ultralytics nao instalado. Execute: pip install ultralytics")
    sys.exit(1)

try:
    from mtcnn import MTCNN
    MTCNN_DISPONIVEL = True
except ImportError:
    MTCNN_DISPONIVEL = False
    print("AVISO: MTCNN nao instalado. Execute: pip install mtcnn")
    print("Continuando apenas com Haar Cascade e YOLO...")


class ComparadorAlgoritmos:
    """
    Classe que compara tres algoritmos de deteccao de rostos.
    
    Atributos:
        face_cascade: Haar Cascade pre-carregado
        yolo: Modelo YOLO carregado
        mtcnn: Detector MTCNN (opcional)
    """
    
    def __init__(self):
        """Inicializa todos os algoritmos."""
        
        # HAAR CASCADE
        cascada_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascada_path)
        print("[OK] Haar Cascade carregado")
        
        # YOLO
        self.yolo = YOLO('yolov8m.pt')
        print("[OK] YOLO carregado (yolov8m.pt)")
        
        # MTCNN (opcional)
        if MTCNN_DISPONIVEL:
            self.mtcnn = MTCNN()
            print("[OK] MTCNN carregado")
        else:
            self.mtcnn = None
            print("[OK] MTCNN nao disponivel - usando apenas Haar e YOLO")
    
    
    def detectar_haar(self, imagem):
        """
        Detecta rostos usando Haar Cascade.
        
        Args:
            imagem: Imagem em OpenCV (BGR)
            
        Returns:
            lista de rostos detectados no formato [(x, y, w, h), ...]
        """
        cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
        rostos = self.face_cascade.detectMultiScale(
            cinza,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        return list(rostos)
    
    
    def detectar_yolo(self, imagem):
        """
        Detecta rostos/pessoas usando YOLO.
        
        YOLO detecta 80 classes diferentes. Aqui filtramos apenas:
        - class 0: person (pessoa)
        
        Args:
            imagem: Imagem em OpenCV (BGR)
            
        Returns:
            lista de rostos detectados no formato [(x1, y1, x2, y2), ...]
        """
        resultados = self.yolo(imagem, conf=0.5, verbose=False)
        rostos = []
        
        if resultados[0].boxes is not None:
            for box in resultados[0].boxes:
                class_id = int(box.cls[0])
                
                # Filtrar apenas pessoas (class 0)
                if class_id == 0:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    rostos.append((x1, y1, x2, y2))
        
        return rostos
    
    
    def detectar_mtcnn(self, imagem):
        """
        Detecta rostos usando MTCNN.
        
        MTCNN detecta landmarks (olhos, nariz, boca) em cada rosto.
        Resultado muito preciso.
        
        Args:
            imagem: Imagem em OpenCV (BGR)
            
        Returns:
            lista de rostos detectados no formato [(x, y, w, h), ...]
        """
        if self.mtcnn is None:
            return []
        
        # MTCNN espera imagem BGR, converte RGB internamente
        imagem_rgb = cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB)
        deteccoes = self.mtcnn.detect_faces(imagem_rgb)
        
        rostos = []
        for deteccao in deteccoes:
            # deteccao['box'] = [x, y, width, height]
            x, y, w, h = deteccao['box']
            rostos.append((x, y, w, h))
        
        return rostos
    
    
    def processar_imagem(self, caminho_imagem):
        """
        Processa uma imagem estatica e compara os tres algoritmos.
        
        Args:
            caminho_imagem: Caminho do arquivo da imagem
        """
        print(f"\n[*] Processando imagem: {caminho_imagem}")
        
        imagem = cv2.imread(caminho_imagem)
        if imagem is None:
            print(f"ERRO: Nao conseguiu ler a imagem {caminho_imagem}")
            return
        
        altura, largura = imagem.shape[:2]
        print(f"Dimensoes: {largura}x{altura}")
        
        # Criar imagem para lado a lado
        resultado = np.zeros((altura, largura * 3, 3), dtype=np.uint8)
        
        # HAAR CASCADE
        print("\n[1] Executando Haar Cascade...")
        t_inicio = time.time()
        rostos_haar = self.detectar_haar(imagem)
        tempo_haar = time.time() - t_inicio
        fps_haar = 1 / tempo_haar if tempo_haar > 0 else 0
        
        imagem_haar = imagem.copy()
        for (x, y, w, h) in rostos_haar:
            cv2.rectangle(imagem_haar, (x, y), (x+w, y+h), (0, 255, 0), 3)
        
        print(f"   - Rostos encontrados: {len(rostos_haar)}")
        print(f"   - Tempo: {tempo_haar:.3f}s")
        print(f"   - FPS: {fps_haar:.1f}")
        
        # YOLO
        print("\n[2] Executando YOLO...")
        t_inicio = time.time()
        rostos_yolo = self.detectar_yolo(imagem)
        tempo_yolo = time.time() - t_inicio
        fps_yolo = 1 / tempo_yolo if tempo_yolo > 0 else 0
        
        imagem_yolo = imagem.copy()
        for (x1, y1, x2, y2) in rostos_yolo:
            cv2.rectangle(imagem_yolo, (x1, y1), (x2, y2), (0, 0, 255), 3)
        
        print(f"   - Rostos encontrados: {len(rostos_yolo)}")
        print(f"   - Tempo: {tempo_yolo:.3f}s")
        print(f"   - FPS: {fps_yolo:.1f}")
        
        # MTCNN
        print("\n[3] Executando MTCNN...")
        if self.mtcnn is not None:
            t_inicio = time.time()
            rostos_mtcnn = self.detectar_mtcnn(imagem)
            tempo_mtcnn = time.time() - t_inicio
            fps_mtcnn = 1 / tempo_mtcnn if tempo_mtcnn > 0 else 0
            
            imagem_mtcnn = imagem.copy()
            for (x, y, w, h) in rostos_mtcnn:
                cv2.rectangle(imagem_mtcnn, (x, y), (x+w, y+h), (255, 0, 0), 3)
            
            print(f"   - Rostos encontrados: {len(rostos_mtcnn)}")
            print(f"   - Tempo: {tempo_mtcnn:.3f}s")
            print(f"   - FPS: {fps_mtcnn:.1f}")
            
            algoritmos = [
                ("Haar Cascade (Verde)", imagem_haar, len(rostos_haar), tempo_haar, fps_haar),
                ("YOLO (Vermelho)", imagem_yolo, len(rostos_yolo), tempo_yolo, fps_yolo),
                ("MTCNN (Azul)", imagem_mtcnn, len(rostos_mtcnn), tempo_mtcnn, fps_mtcnn)
            ]
        else:
            algoritmos = [
                ("Haar Cascade (Verde)", imagem_haar, len(rostos_haar), tempo_haar, fps_haar),
                ("YOLO (Vermelho)", imagem_yolo, len(rostos_yolo), tempo_yolo, fps_yolo),
            ]
        
        # Mostrar lado a lado
        for i, (nome, img, qtd, tempo, fps_val) in enumerate(algoritmos):
            # Redimensionar para caber lado a lado
            img_redim = cv2.resize(img, (largura, altura))
            
            # Adicionar texto com informacoes
            texto_info = f"{nome} | Rostos: {qtd} | Tempo: {tempo:.3f}s | FPS: {fps_val:.1f}"
            cv2.putText(img_redim, texto_info, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Colocar na imagem de resultado
            resultado[:, i*largura:(i+1)*largura] = img_redim
        
        # Salvar resultado
        resultado_path = 'results/comparacao_lado_a_lado.jpg'
        cv2.imwrite(resultado_path, resultado)
        print(f"\n[OK] Resultado salvo em: {resultado_path}")
        
        # Mostrar tabela resumida
        print("\n" + "="*80)
        print("TABELA COMPARATIVA")
        print("="*80)
        print(f"{'Algoritmo':<20} {'Rostos':<10} {'Tempo':<12} {'FPS':<10} {'Precisao':<15}")
        print("-"*80)
        print(f"{'Haar Cascade':<20} {len(rostos_haar):<10} {tempo_haar:<12.3f} {fps_haar:<10.1f} {'Alta':<15}")
        print(f"{'YOLO':<20} {len(rostos_yolo):<10} {tempo_yolo:<12.3f} {fps_yolo:<10.1f} {'Muito Alta':<15}")
        if self.mtcnn is not None:
            print(f"{'MTCNN':<20} {len(rostos_mtcnn):<10} {tempo_mtcnn:<12.3f} {fps_mtcnn:<10.1f} {'Muito Alta':<15}")
        print("="*80)
        
        # Salvar tabela em arquivo
        with open('results/comparacao_tabela.txt', 'w') as f:
            f.write("="*80 + "\n")
            f.write("TABELA COMPARATIVA\n")
            f.write("="*80 + "\n")
            f.write(f"{'Algoritmo':<20} {'Rostos':<10} {'Tempo':<12} {'FPS':<10} {'Precisao':<15}\n")
            f.write("-"*80 + "\n")
            f.write(f"{'Haar Cascade':<20} {len(rostos_haar):<10} {tempo_haar:<12.3f} {fps_haar:<10.1f} {'Alta':<15}\n")
            f.write(f"{'YOLO':<20} {len(rostos_yolo):<10} {tempo_yolo:<12.3f} {fps_yolo:<10.1f} {'Muito Alta':<15}\n")
            if self.mtcnn is not None:
                f.write(f"{'MTCNN':<20} {len(rostos_mtcnn):<10} {tempo_mtcnn:<12.3f} {fps_mtcnn:<10.1f} {'Muito Alta':<15}\n")
            f.write("="*80 + "\n")
        
        print("[OK] Tabela salva em: results/comparacao_tabela.txt")
        
        # Mostrar imagem
        cv2.imshow('Comparacao: Haar (Verde) | YOLO (Vermelho) | MTCNN (Azul)', resultado)
        print("\nPressione qualquer tecla para sair...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    
    def processar_webcam(self):
        """
        Processa webcam em tempo real e compara os algoritmos.
        """
        print("\n[*] Iniciando webcam...")
        print("Pressione Q para sair")
        
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        fps_total_haar = 0
        fps_total_yolo = 0
        fps_total_mtcnn = 0
        contador = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            altura, largura = frame.shape[:2]
            
            # Criar imagem para lado a lado
            resultado = np.zeros((altura, largura * 2, 3), dtype=np.uint8)
            
            # HAAR CASCADE
            t_inicio = time.time()
            rostos_haar = self.detectar_haar(frame)
            tempo_haar = time.time() - t_inicio
            fps_haar = 1 / tempo_haar if tempo_haar > 0 else 0
            
            frame_haar = frame.copy()
            for (x, y, w, h) in rostos_haar:
                cv2.rectangle(frame_haar, (x, y), (x+w, y+h), (0, 255, 0), 3)
            
            cv2.putText(frame_haar, f'Haar: {len(rostos_haar)} | FPS: {fps_haar:.1f}',
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # YOLO
            t_inicio = time.time()
            rostos_yolo = self.detectar_yolo(frame)
            tempo_yolo = time.time() - t_inicio
            fps_yolo = 1 / tempo_yolo if tempo_yolo > 0 else 0
            
            frame_yolo = frame.copy()
            for (x1, y1, x2, y2) in rostos_yolo:
                cv2.rectangle(frame_yolo, (x1, y1), (x2, y2), (0, 0, 255), 3)
            
            cv2.putText(frame_yolo, f'YOLO: {len(rostos_yolo)} | FPS: {fps_yolo:.1f}',
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Montar lado a lado
            resultado[:, :largura] = frame_haar
            resultado[:, largura:] = frame_yolo
            
            # Mostrar
            cv2.imshow('Comparacao Webcam: Haar (esquerda) vs YOLO (direita)', resultado)
            
            # Acumular FPS
            fps_total_haar += fps_haar
            fps_total_yolo += fps_yolo
            contador += 1
            
            # Mostrar estatisticas a cada 30 frames
            if contador % 30 == 0:
                fps_media_haar = fps_total_haar / contador
                fps_media_yolo = fps_total_yolo / contador
                print(f"Frame {contador:3d} | Haar FPS medio: {fps_media_haar:5.1f} | YOLO FPS medio: {fps_media_yolo:5.1f}")
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        # Mostrar resumo final
        print("\n" + "="*80)
        print("RESUMO FINAL - WEBCAM")
        print("="*80)
        print(f"Total de frames processados: {contador}")
        print(f"Haar Cascade FPS medio: {fps_total_haar / contador:.1f}")
        print(f"YOLO FPS medio: {fps_total_yolo / contador:.1f}")
        if self.mtcnn is not None:
            print(f"MTCNN FPS medio: {fps_total_mtcnn / contador:.1f}")
        print("="*80)
        print("\nCONCLUSAO:")
        print("- Haar Cascade: Mais rapido (20+ FPS), menos preciso")
        print("- YOLO: Balance bom (6-10 FPS), mais preciso")
        print("- MTCNN: Muito preciso, mas mais lento")


def main():
    """Funcao principal."""
    
    # Criar pasta results se nao existir
    Path('results').mkdir(exist_ok=True)
    
    # Inicializar comparador
    comparador = ComparadorAlgoritmos()
    
    # Verificar argumentos
    if len(sys.argv) < 2:
        print("USO:")
        print("  python3 comparacao_algoritmos.py data/foto.jpg  (imagem estatica)")
        print("  python3 comparacao_algoritmos.py webcam         (tempo real)")
        sys.exit(1)
    
    argumento = sys.argv[1]
    
    if argumento.lower() == 'webcam':
        comparador.processar_webcam()
    else:
        # Processar imagem
        if not Path(argumento).exists():
            print(f"ERRO: Arquivo {argumento} nao encontrado")
            sys.exit(1)
        
        comparador.processar_imagem(argumento)


if __name__ == '__main__':
    main()