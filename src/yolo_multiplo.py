"""
Script de teste - Detecta celular, garrafa, óculos
"""

import cv2
from ultralytics import YOLO

print("⏳ Carregando YOLO...")
# Usar modelo MELHOR (não nano!)
model = YOLO('yolov8m.pt')
print("✓ YOLO carregado!\n")

print("🎥 Abrindo webcam...")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Erro: Webcam não abriu!")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("✓ Webcam pronta!\n")
print("📱 Segure na frente da câmera:")
print("  - Celular")
print("  - Garrafa")
print("  - Óculos")
print("  - Seu rosto\n")
print("Pressione Q para sair\n")

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv2.flip(frame, 1)
    
    # DETECTAR COM CONFIANÇA MUITO BAIXA
    print(f"\n🔍 Frame {frame_count}: Detectando...", end="")
    resultados = model(frame, conf=0.15, verbose=False)  # ← 15%!
    
    # Contar detecções
    total_deteccoes = 0
    objetos_encontrados = []
    
    if resultados[0].boxes is not None:
        for box in resultados[0].boxes:
            class_id = int(box.cls[0])
            confianca = float(box.conf[0])
            nome = resultados[0].names[class_id]
            
            total_deteccoes += 1
            objetos_encontrados.append(f"{nome}({confianca:.0%})")
            
            # Desenhar
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            texto = f"{nome} {confianca:.0%}"
            cv2.putText(frame, texto, (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Mostrar no terminal
    if total_deteccoes > 0:
        print(f" ✓ {total_deteccoes} objeto(s)!")
        for obj in objetos_encontrados:
            print(f"   └─ {obj}")
    else:
        print(" (nenhum)")
    
    # Mostrar na tela
    altura, largura = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (largura, 40), (0, 0, 0), -1)
    cv2.putText(frame, f"Deteccoes: {total_deteccoes}", (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    cv2.imshow("🔍 TESTE YOLO - Celular, Garrafa, Óculos", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("\n\n✅ Encerrando...")
        break
    
    frame_count += 1

cap.release()
cv2.destroyAllWindows()

print("✓ Programa finalizado!")