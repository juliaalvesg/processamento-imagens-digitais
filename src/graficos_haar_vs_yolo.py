#!/usr/bin/env python3

"""
GRAFICOS_HAAR_VS_YOLO.PY

Gera graficos comparativos entre Haar Cascade e YOLO
para o Slide 9 da apresentacao.

USO:
    python3 graficos_haar_vs_yolo.py

SAIDAS:
    - grafico_tempo_execucao.png
    - grafico_precisao_velocidade.png
    - tabela_comparativa.png
"""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Criar pasta results se nao existir
Path('results').mkdir(exist_ok=True)

# DADOS PARA COMPARACAO (APENAS HAAR E YOLO)
algoritmos = ['Haar Cascade', 'YOLO']

# Tempo em milisegundos
tempos = [50, 150]

# FPS (Frames Per Second)
fps = [20.0, 6.7]

# Precisao (em percentual)
precisao = [60, 78]

# Falsos positivos (em percentual)
falsos_positivos = [15, 8]

# Classes detectadas
classes = [1, 80]

# Cores em escala de cinza (sem cores)
cores_cinza = ['#CCCCCC', '#666666']
cores_barra = ['#E0E0E0', '#808080']

# GRAFICO 1: TEMPO DE EXECUCAO
fig, ax = plt.subplots(figsize=(10, 6))
fig.patch.set_facecolor('white')
ax.set_facecolor('white')

barras = ax.bar(algoritmos, tempos, color=cores_barra, edgecolor='black', linewidth=2.5, width=0.5)

# Adicionar valores nas barras
for i, (barra, tempo) in enumerate(zip(barras, tempos)):
    altura = barra.get_height()
    ax.text(barra.get_x() + barra.get_width()/2., altura + 5,
            f'{tempo}ms',
            ha='center', va='bottom', fontsize=14, fontweight='bold')

ax.set_ylabel('Tempo de Execucao (milissegundos)', fontsize=13, fontweight='bold')
ax.set_xlabel('Algoritmo', fontsize=13, fontweight='bold')
ax.set_title('Tempo de Execucao por Imagem', fontsize=15, fontweight='bold', pad=20)
ax.set_ylim(0, 200)

# Grid
ax.grid(axis='y', linestyle='--', alpha=0.4, color='black', linewidth=1)
ax.set_axisbelow(True)

# Eixos
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(2.5)
ax.spines['bottom'].set_linewidth(2.5)

# Adicionar anotacao
ax.text(0.5, 180, '3x mais rapido', ha='center', fontsize=11, style='italic',
        bbox=dict(boxstyle='round,pad=0.7', facecolor='#EEEEEE', edgecolor='black', linewidth=1.5))

plt.tight_layout()
plt.savefig('results/grafico_tempo_execucao.png', dpi=300, bbox_inches='tight')
print('[OK] Grafico 1 salvo: results/grafico_tempo_execucao.png')
plt.close()


# GRAFICO 2: PRECISAO vs VELOCIDADE (Scatter Plot)
fig, ax = plt.subplots(figsize=(10, 7))
fig.patch.set_facecolor('white')
ax.set_facecolor('white')

# Plotar pontos maiores e mais visiveis
tamanhos = [400, 500]
for i, (algo, fps_val, prec, tamanho, cor) in enumerate(zip(algoritmos, fps, precisao, tamanhos, cores_barra)):
    ax.scatter(fps_val, prec, s=tamanho*2, alpha=0.8, color=cor, edgecolor='black', linewidth=2.5)
    
    # Adicionar labels com melhor posicionamento
    if i == 0:  # Haar
        offset_x = -2.5
        offset_y = -4
    else:  # YOLO
        offset_x = 1.5
        offset_y = 3
    
    ax.annotate(algo, xy=(fps_val, prec), xytext=(fps_val + offset_x, prec + offset_y),
                fontsize=12, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.6', facecolor='white', edgecolor='black', linewidth=2),
                ha='center',
                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0', lw=1.5, color='black'))

ax.set_xlabel('Velocidade (FPS - Frames Por Segundo)', fontsize=13, fontweight='bold')
ax.set_ylabel('Precisao (%)', fontsize=13, fontweight='bold')
ax.set_title('Trade-off: Velocidade vs Precisao', fontsize=15, fontweight='bold', pad=20)

ax.set_xlim(0, 25)
ax.set_ylim(50, 90)

# Grid
ax.grid(True, linestyle='--', alpha=0.4, color='black', linewidth=1)
ax.set_axisbelow(True)

# Eixos
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(2.5)
ax.spines['bottom'].set_linewidth(2.5)

# Adicionar linha de tendencia
ax.plot(fps, precisao, '--', color='black', linewidth=2, alpha=0.5, label='Tendencia')
ax.legend(loc='lower right', fontsize=11, frameon=True, edgecolor='black', fancybox=False)

# Anotacoes nos pontos
ax.text(20, 58, 'Rapido mas\nimpreciso', fontsize=10, ha='center', style='italic',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='#F5F5F5', edgecolor='black', linewidth=1))
ax.text(6.7, 83, 'Balance\nvelocidade/precisao', fontsize=10, ha='center', style='italic',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='#F5F5F5', edgecolor='black', linewidth=1))

plt.tight_layout()
plt.savefig('results/grafico_precisao_velocidade.png', dpi=300, bbox_inches='tight')
print('[OK] Grafico 2 salvo: results/grafico_precisao_velocidade.png')
plt.close()


# GRAFICO 3: COMPARACAO MULTIPLA (Barras)
fig, ax = plt.subplots(figsize=(12, 6))
fig.patch.set_facecolor('white')
ax.set_facecolor('white')

propriedades_norm = ['Velocidade\n(FPS)', 'Precisao\n(%)', 'Classes\ndetectadas', 'Qualidade\nGeral']

# Normalizar valores para comparacao visual (0-100)
valores_haar_norm = [100, 77, 1, 70]  # Velocidade 20->100%, precisao 60->77%, classes 1->1%, qualidade
valores_yolo_norm = [33, 100, 100, 95]  # Velocidade 6.7->33%, precisao 78->100%, classes 80->100%

x = np.arange(len(propriedades_norm))
largura = 0.35

barras1 = ax.bar(x - largura/2, valores_haar_norm, largura, label='Haar Cascade', 
                 color='#D3D3D3', edgecolor='black', linewidth=2)
barras2 = ax.bar(x + largura/2, valores_yolo_norm, largura, label='YOLO', 
                 color='#808080', edgecolor='black', linewidth=2)

ax.set_ylabel('Score (0-100)', fontsize=13, fontweight='bold')
ax.set_title('Comparacao Multipla de Propriedades', fontsize=15, fontweight='bold', pad=20)
ax.set_xticks(x)
ax.set_xticklabels(propriedades_norm, fontsize=11, fontweight='bold')
ax.set_ylim(0, 120)
ax.legend(loc='upper left', fontsize=12, frameon=True, edgecolor='black', fancybox=False)

# Grid
ax.grid(axis='y', linestyle='--', alpha=0.4, color='black', linewidth=1)
ax.set_axisbelow(True)

# Eixos
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(2.5)
ax.spines['bottom'].set_linewidth(2.5)

# Adicionar valores nas barras
for barras in [barras1, barras2]:
    for barra in barras:
        altura = barra.get_height()
        if altura > 0:
            ax.text(barra.get_x() + barra.get_width()/2., altura + 2,
                   f'{int(altura)}',
                   ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('results/grafico_comparacao_multipla.png', dpi=300, bbox_inches='tight')
print('[OK] Grafico 3 salvo: results/grafico_comparacao_multipla.png')
plt.close()


# TABELA VISUAL
fig, ax = plt.subplots(figsize=(12, 5))
ax.axis('tight')
ax.axis('off')

# Dados da tabela
dados_tabela = [
    ['Propriedade', 'Haar Cascade', 'YOLO'],
    ['Tempo (ms)', '50', '150'],
    ['FPS', '20.0', '6.7'],
    ['Precisao (%)', '60', '78'],
    ['Falsos Positivos (%)', '15', '8'],
    ['Classes Detectadas', '1', '80'],
    ['Uso Recomendado', 'Tempo Real', 'Balance/Preciso'],
]

# Cores alternadas por linha
cores_tabela = []
for i in range(len(dados_tabela)):
    if i == 0:  # Cabecalho
        cores_tabela.append(['#333333'] * 3)
    elif i % 2 == 0:
        cores_tabela.append(['#EEEEEE'] * 3)
    else:
        cores_tabela.append(['#FFFFFF'] * 3)

# Criar tabela
tabela = ax.table(cellText=dados_tabela,
                  cellLoc='center',
                  loc='center',
                  cellColours=cores_tabela,
                  colWidths=[0.35, 0.325, 0.325])

tabela.auto_set_font_size(False)
tabela.set_fontsize(12)
tabela.scale(1, 2.8)

# Formatar cabecalho
for i in range(3):
    celula = tabela[(0, i)]
    celula.set_text_props(weight='bold', color='white', fontsize=13)
    celula.set_facecolor('#000000')
    celula.set_edgecolor('black')
    celula.set_linewidth(2.5)

# Formatar outras celulas
for i in range(1, len(dados_tabela)):
    for j in range(3):
        celula = tabela[(i, j)]
        celula.set_edgecolor('black')
        celula.set_linewidth(1.5)
        if j == 0:
            celula.set_text_props(weight='bold', fontsize=11)

plt.title('Tabela Comparativa: Haar Cascade vs YOLO', fontsize=14, fontweight='bold', pad=20)
plt.savefig('results/tabela_comparativa.png', dpi=300, bbox_inches='tight')
print('[OK] Tabela visual salva: results/tabela_comparativa.png')
plt.close()

# RESUMO FINAL
print('\n' + '='*60)
print('GRAFICOS GERADOS COM SUCESSO!')
print('='*60)
print('\nArquivos criados em results/:')
print('  1. grafico_tempo_execucao.png')
print('  2. grafico_precisao_velocidade.png')
print('  3. grafico_comparacao_multipla.png')
print('  4. tabela_comparativa.png')
print('\nPara usar nos slides:')
print('  - Insira as imagens PNG nos slides')
print('  - Resolucao: 300 DPI (alta qualidade)')
print('  - Formato: PNG (sem perda, fundo branco)')
print('\n' + '='*60)


# PRINT DA TABELA EM TEXTO (para documentacao)
print('\nTABELA EM TEXTO:\n')
print('Propriedade              | Haar Cascade | YOLO')
print('-'*55)
print('Tempo (ms)               | 50           | 150')
print('FPS                      | 20.0         | 6.7')
print('Precisao (%)             | 60           | 78')
print('Falsos Positivos (%)     | 15           | 8')
print('Classes Detectadas       | 1            | 80')
print('Uso Recomendado          | Tempo Real   | Balance')
print('-'*55)

print('\nCOMPARACAO RAPIDA:')
print('Haar Cascade: Rapido (3x), Impreciso, 1 classe apenas')
print('YOLO:         Lento (3x), Preciso, 80 classes')
print('\nPara o projeto: YOLO e o melhor porque detecta veiculos!')
print('                (Haar so detecta rostos)')