"""
lgpd_detector.py - CORRIGIDO
Posição correta da placa!
"""

import cv2
from ultralytics import YOLO
from pathlib import Path
import sys


def tampar_placa(caminho_imagem):
    """
    Tampa placa na posição CORRETA
    """
    print("="*70)
    print("🛡️  TAMPANDO PLACA - POSIÇÃO CORRIGIDA")
    print("="*70 + "\n")
    
    # Carregar
    imagem = cv2.imread(caminho_imagem)
    if imagem is None:
        print(f"❌ Erro: Não consegui abrir {caminho_imagem}")
        return
    
    altura_img, largura_img = imagem.shape[:2]
    print(f"📸 Imagem: {largura_img}x{altura_img}\n")
    
    imagem_processada = imagem.copy()
    
    # YOLO
    print("⏳ Carregando YOLO...\n")
    model = YOLO('yolov8m.pt')
    
    # Detectar
    print("🚗 Detectando veículos...\n")
    resultados = model(caminho_imagem, conf=0.3, verbose=False)
    
    VEICULOS = [1, 2, 3, 5, 6, 7, 8]
    
    tampou = False
    
    if resultados[0].boxes is not None:
        for box in resultados[0].boxes:
            class_id = int(box.cls[0])
            
            if class_id in VEICULOS:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                nome = model.names[class_id]
                
                print(f"✓ {nome.upper()} encontrado!")
                print(f"  Veículo: X({x1} → {x2}) Y({y1} → {y2})\n")
                
                altura_v = y2 - y1
                largura_v = x2 - x1
                
                # ===== POSIÇÃO CORRIGIDA DA PLACA =====
                # A placa está entre 60% e 80% da altura
                # (não nos últimos 15-25%)
                
                placa_y1 = int(y1 + altura_v * 0.60)  # Começa em 60%
                placa_y2 = int(y1 + altura_v * 0.80)  # Termina em 80%
                
                # Laterais: 10% de margem
                placa_x1 = int(x1 + largura_v * 0.05)
                placa_x2 = int(x2 - largura_v * 0.70)
                
                altura_placa = placa_y2 - placa_y1
                largura_placa = placa_x2 - placa_x1
                
                print(f"📍 Área da placa (CORRIGIDA):")
                print(f"   X: {placa_x1} → {placa_x2} (largura: {largura_placa})")
                print(f"   Y: {placa_y1} → {placa_y2} (altura: {altura_placa})\n")
                
                # ===== EXTRAIR E TAMPAR =====
                try:
                    placa = imagem_processada[placa_y1:placa_y2, placa_x1:placa_x2].copy()
                    
                    print(f"✓ Placa extraída: {placa.shape[1]} x {placa.shape[0]} pixels\n")
                    
                    # Calcular kernel
                    tamanho_medio = (altura_placa + largura_placa) // 2
                    kernel = int(tamanho_medio * 0.5)
                    
                    if kernel % 2 == 0:
                        kernel += 1
                    
                    kernel = max(31, min(kernel, 151))
                    
                    print(f"🔵 Aplicando BLUR com kernel {kernel}x{kernel}\n")
                    
                    # Aplicar BLUR 3 vezes
                    for i in range(3):
                        placa = cv2.GaussianBlur(placa, (kernel, kernel), 0)
                        print(f"   Blur {i+1}/3 aplicado...")
                    
                    # Colocar de volta
                    imagem_processada[placa_y1:placa_y2, placa_x1:placa_x2] = placa
                    
                    print(f"\n✓ Blur aplicado com sucesso!\n")
                    
                    # Desenhar caixa
                    cv2.rectangle(imagem_processada, (placa_x1, placa_y1), 
                                (placa_x2, placa_y2), (0, 0, 255), 3)
                    
                    cv2.putText(imagem_processada, "PLACA PROTEGIDA",
                               (placa_x1, placa_y1 - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    
                    tampou = True
                    
                except Exception as e:
                    print(f"❌ Erro: {e}\n")
    
    if not tampou:
        print("❌ Falhou!")
        return
    
    # SALVAR
    pasta = Path("results")
    pasta.mkdir(exist_ok=True)
    
    nome_base = Path(caminho_imagem).stem
    caminho_saida = pasta / f"{nome_base}_placa_tampada.jpg"
    
    cv2.imwrite(str(caminho_saida), imagem_processada)
    
    print("="*70)
    print(f"✅ SUCESSO!")
    print(f"💾 Salvo em: {caminho_saida}")
    print("="*70 + "\n")
    
    # MOSTRAR
    cv2.imshow("🛡️ PLACA TAMPADA", imagem_processada)
    print("Pressione qualquer tecla para fechar...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python3 lgpd_detector.py <imagem.jpg>")
        sys.exit(1)
    
    tampar_placa(sys.argv[1])