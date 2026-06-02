import cv2
import numpy as np
import sys


class WebcamFaceDetector:
    """
    Detector de rostos em tempo real via webcam
    """
    
    def __init__(self):
        """Inicializa o detector"""
        print("Carregando Haar Cascade...\n")
        
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        
        eye_cascade_path = cv2.data.haarcascades + 'haarcascade_eye.xml'
        self.eye_cascade = cv2.CascadeClassifier(eye_cascade_path)
        
        print("Haar Cascade carregado!")
        print("Detector pronto!\n")
        
        self.cap = cv2.VideoCapture(0)
        
        if not self.cap.isOpened():
            print("ERRO: Nao consegui abrir a webcam!")
            sys.exit(1)
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("Webcam inicializada!")
        print("Resolucao: 640x480")
        print("FPS: 30\n")
    
    def detectar_e_desfocar(self, frame):
        """
        Detecta rostos e aplica desfoque em tempo real
        """
        cinza = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        rostos = self.face_cascade.detectMultiScale(
            cinza,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        frame_processado = frame.copy()
        
        for (x, y, w, h) in rostos:
            rosto_roi = frame_processado[y:y+h, x:x+w]
            rosto_desfocado = cv2.GaussianBlur(rosto_roi, (51, 51), 0)
            frame_processado[y:y+h, x:x+w] = rosto_desfocado
            
            cv2.rectangle(frame_processado, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame_processado, 'Face Detectado', (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        return frame_processado, len(rostos)
    
    def processar_video(self, modo='desfoque'):
        """
        Processa video em tempo real
        """
        print("INICIANDO CAPTURA DE WEBCAM")
        print("="*70)
        print("\nPressione:")
        print("  [SPACE] - Mudar modo (blur, box, light, pixelate)")
        print("  [S] - Salvar screenshot")
        print("  [Q] - Sair\n")
        print("="*70 + "\n")
        
        modos = ['desfoque', 'box', 'blur_light', 'pixelate']
        modo_atual = 0
        contador_frames = 0
        
        while True:
            ret, frame = self.cap.read()
            
            if not ret:
                print("ERRO ao ler frame!")
                break
            
            frame = cv2.flip(frame, 1)
            
            cinza = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rostos = self.face_cascade.detectMultiScale(
                cinza,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30)
            )
            
            if modos[modo_atual] == 'desfoque':
                frame_processado = self.aplicar_desfoque(frame, rostos)
                modo_nome = "DESFOQUE TOTAL"
            
            elif modos[modo_atual] == 'box':
                frame_processado = self.aplicar_box(frame, rostos)
                modo_nome = "BOX APENAS"
            
            elif modos[modo_atual] == 'blur_light':
                frame_processado = self.aplicar_blur_leve(frame, rostos)
                modo_nome = "DESFOQUE LEVE"
            
            elif modos[modo_atual] == 'pixelate':
                frame_processado = self.aplicar_pixelate(frame, rostos)
                modo_nome = "PIXELIZACAO"
            
            altura, largura = frame_processado.shape[:2]
            
            cv2.rectangle(frame_processado, (0, 0), (largura, 100), (0, 0, 0), -1)
            cv2.rectangle(frame_processado, (0, 0), (largura, 100), (0, 255, 0), 2)
            
            cv2.putText(frame_processado, modo_nome, (20, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
            cv2.putText(frame_processado, f'Rostos: {len(rostos)} | Frame: {contador_frames}', 
                       (20, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            cv2.imshow('Face Privacy Detector - Tempo Real', frame_processado)
            
            contador_frames += 1
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("\nSaindo...")
                break
            
            elif key == ord(' '):
                modo_atual = (modo_atual + 1) % len(modos)
                print(f"Modo alterado para: {modos[modo_atual].upper()}")
            
            elif key == ord('s'):
                filename = f"screenshot_{contador_frames}.jpg"
                cv2.imwrite(filename, frame_processado)
                print(f"Screenshot salvo: {filename}")
        
        self.cap.release()
        cv2.destroyAllWindows()
        
        print(f"\nEstatisticas:")
        print(f"Total de frames: {contador_frames}")
        print(f"FPS medio: {contador_frames / (contador_frames / 30):.1f}")
    
    @staticmethod
    def aplicar_desfoque(frame, rostos):
        """Desfoque completo nos rostos"""
        frame_processado = frame.copy()
        
        for (x, y, w, h) in rostos:
            rosto_roi = frame_processado[y:y+h, x:x+w]
            rosto_desfocado = cv2.GaussianBlur(rosto_roi, (51, 51), 0)
            frame_processado[y:y+h, x:x+w] = rosto_desfocado
            
            cv2.rectangle(frame_processado, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        return frame_processado
    
    @staticmethod
    def aplicar_box(frame, rostos):
        """Apenas desenha caixa ao redor"""
        frame_processado = frame.copy()
        
        for (x, y, w, h) in rostos:
            cv2.rectangle(frame_processado, (x, y), (x+w, y+h), (0, 255, 0), 3)
            cv2.putText(frame_processado, 'Face', (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        return frame_processado
    
    @staticmethod
    def aplicar_blur_leve(frame, rostos):
        """Desfoque leve (mantém identidade mais visível)"""
        frame_processado = frame.copy()
        
        for (x, y, w, h) in rostos:
            rosto_roi = frame_processado[y:y+h, x:x+w]
            rosto_desfocado = cv2.GaussianBlur(rosto_roi, (21, 21), 0)
            
            rosto_final = cv2.addWeighted(rosto_roi, 0.3, rosto_desfocado, 0.7, 0)
            frame_processado[y:y+h, x:x+w] = rosto_final
            
            cv2.rectangle(frame_processado, (x, y), (x+w, y+h), (255, 165, 0), 2)
        
        return frame_processado
    
    @staticmethod
    def aplicar_pixelate(frame, rostos):
        """Pixelizacao (bloco de cores)"""
        frame_processado = frame.copy()
        tamanho_pixel = 15
        
        for (x, y, w, h) in rostos:
            rosto_roi = frame_processado[y:y+h, x:x+w]
            
            temp = cv2.resize(rosto_roi, (w//tamanho_pixel, h//tamanho_pixel))
            rosto_pixelado = cv2.resize(temp, (w, h), interpolation=cv2.INTER_NEAREST)
            
            frame_processado[y:y+h, x:x+w] = rosto_pixelado
            
            cv2.rectangle(frame_processado, (x, y), (x+w, y+h), (200, 100, 0), 2)
        
        return frame_processado


if __name__ == "__main__":
    detector = WebcamFaceDetector()
    
    try:
        detector.processar_video(modo='desfoque')
    except KeyboardInterrupt:
        print("\nInterrompido pelo usuario")
    except Exception as e:
        print(f"ERRO: {e}")
    
    print("Programa encerrado!")