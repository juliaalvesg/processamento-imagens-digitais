#!/bin/bash

# Setup do projeto Face Privacy Detector
# Executa: bash setup.sh

echo "🚀 INSTALAÇÃO DO PROJETO - Face Privacy Detector"
echo "=================================================="
echo ""

# 1. Criar pastas se não existirem
echo "📁 Criando pastas..."
mkdir -p data
mkdir -p results
mkdir -p src
mkdir -p notebooks
mkdir -p presentation
echo "✓ Pastas criadas\n"

# 2. Criar arquivo __init__.py em src
echo "📝 Criando __init__.py..."
touch src/__init__.py
echo "✓ __init__.py criado\n"

# 3. Instalar dependências
echo "⏳ Instalando dependências (isso pode demorar)..."
pip install -r requirements.txt
echo "✓ Dependências instaladas\n"

# 4. Verificação
echo "✅ VERIFICAÇÃO"
echo "=============="
python3 -c "import cv2; print('✓ OpenCV:', cv2.__version__)"
python3 -c "import numpy; print('✓ NumPy:', numpy.__version__)"
python3 -c "from ultralytics import YOLO; print('✓ YOLO: OK')"

echo ""
echo "✅ INSTALAÇÃO CONCLUÍDA!"
echo ""
echo "📖 PRÓXIMOS PASSOS:"
echo "1. Coloque suas imagens em: data/"
echo "2. Execute: python3 src/face_detector.py data/sua_foto.jpg"
echo "3. Resultados aparecerão em: results/"
echo ""
echo "boa sorte! 🍀"
