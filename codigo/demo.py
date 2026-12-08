"""
A demonstração: a mesma foto atravessando todas as etapas.

Mostra, em uma figura só, o que cada etapa faz com duas fotos — uma com poro
e uma normal (as duas de calibração). As duas são escolhidas pelo nome, nas
constantes FOTO_DO_PORO e FOTO_DA_NORMAL abaixo; deixe "" para valer a
primeira dos exemplos.
Cada linha é uma etapa; a última linha é a resposta final do sistema.
É a figura do funcionamento da solução, para o relatório e o vídeo.
O resultado de cada etapa também sai em arquivo próprio, na pasta
resultados/imagens/demo/, com nomes que ordenam na pasta, pronto para os
slides da apresentação.

Rápido: roda o pipeline duas vezes, poucos segundos.

Como rodar (na pasta do projeto), depois de rodar o etapa6.py:
    .venv/bin/python codigo/demo.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")   # salva as figuras em arquivo, sem abrir janela
import matplotlib.pyplot as plt

# As etapas estão na pasta codigo/etapas/; o demo fica em codigo/, então
# colocamos a pasta das etapas no caminho de busca do Python.
sys.path.insert(0, str(Path(__file__).resolve().parent / "etapas"))

from funcoes import (
    RAIZ, PASTA_IMAGENS, abrir_tons_de_cinza, escolher_exemplos, ler_lista,
    salvar_figura, rodar_passos,
)
from etapa1 import pre_processar
from etapa2 import detectar_bordas, LIMITE_DE_FORCA_NA_FIGURA
from etapa3 import espectro_da_foto, COR_DO_ESPECTRO
from etapa4 import segmentar, numerar_regioes, pintar_regioes, tons_inteiros
from etapa5 import medir_as_regioes, AREA_MINIMA_DO_SUSPEITO
from etapa6 import acusa


# ======================================================================
# AS LINHAS DA FIGURA: UMA POR ETAPA
# ======================================================================

# A foto com poro da demo, escolhida à mão pelo nome (sem extensão).
# É escolha de exibição: muda só a figura, nenhum número do projeto.
# Deixe "" para voltar à primeira com poro entre os exemplos.
FOTO_DO_PORO = "exp1_num_40410"

# A foto normal da demo, pelo mesmo critério: escolhida à mão, vazia volta
# à primeira dos exemplos. A exp1_num_10334 é uma calibração em que o
# sistema responde NORMAL, sem acusar nenhuma região (tabela da Etapa 6).
FOTO_DA_NORMAL = "exp1_num_10334"

# O nome de arquivo de cada linha da figura, NA MESMA ORDEM em que elas
# aparecem. Vira, por exemplo, demo_poro_01_a_foto_e_o_gabarito.png.
NOMES_DAS_ETAPAS = [
    "01_a_foto_e_o_gabarito",
    "02_pre_processamento",
    "03_bordas_do_sobel",
    "04_espectro_da_fft",
    "05_mascara_da_segmentacao",
    "06_regioes_medidas",
    "07_resposta_das_regras",
]

def com_o_gabarito(foto, gabarito):
    """A foto crua em cores, com o contorno do gabarito em verde."""
    imagem = np.stack([foto, foto, foto], axis=-1)
    contornos, _ = cv2.findContours(gabarito, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(imagem, contornos, -1, (0, 255, 0), 1)
    return imagem


def linhas_da_demo(item):
    """Roda o pipeline completo em uma foto e devolve as sete imagens da
    figura, uma para cada etapa. Cada linha é (imagem, mapa de cor, título,
    tom mais claro da escala)."""
    foto = abrir_tons_de_cinza(RAIZ / item["foto"])
    gabarito = abrir_tons_de_cinza(RAIZ / item["gabarito"])

    # O pipeline, na mesma ordem do rodar_o_pipeline da Etapa 7
    _, suavizada = pre_processar(foto)
    mascara = segmentar(suavizada)
    _, rotulos = numerar_regioes(mascara)
    medidas = medir_as_regioes(mascara, suavizada)
    acusadas = [medida for medida in medidas if acusa(medida)]
    resposta = "DEFEITO" if acusadas else "NORMAL"

    # Etapa 5 no desenho: só as regiões medidas (20 pixels ou mais), pintadas
    rotulos_medidos = np.zeros_like(rotulos)
    for novo, medida in enumerate(medidas, start=1):
        rotulos_medidos[rotulos == medida["regiao"]] = novo
    pintura, _ = pintar_regioes(suavizada, rotulos_medidos)

    # Etapa 6 no desenho: as regiões acusadas em vermelho
    resposta_desenhada = np.stack([tons_inteiros(suavizada)] * 3, axis=-1)
    for medida in acusadas:
        da_regiao = rotulos == medida["regiao"]
        resposta_desenhada[da_regiao] = (0.4 * resposta_desenhada[da_regiao]
                                         + 0.6 * np.array([255, 0, 0])).astype(np.uint8)

    plural = "s" if len(acusadas) != 1 else ""
    return [
        (com_o_gabarito(foto, gabarito), None, None,
         f"{Path(item['foto']).name} ({item['classe']})\na foto crua; o gabarito é o contorno verde"),
        (suavizada, "gray", None,
         "Etapa 1: a foto arrumada\nluz corrigida e ruído suavizado"),
        (detectar_bordas(suavizada), "gray", LIMITE_DE_FORCA_NA_FIGURA,
         "Etapa 2: as bordas do Sobel\n(a escala é a mesma nas duas fotos)"),
        (espectro_da_foto(suavizada), COR_DO_ESPECTRO, None,
         "Etapa 3: o espectro da FFT\n(no centro as repetições largas; na ponta, as finas)"),
        (mascara, "gray", None,
         "Etapa 4: a máscara da segmentação\nlimiarização adaptativa + abertura"),
        (pintura, None, None,
         f"Etapa 5: as regiões medidas, pintadas e numeradas\n{len(medidas)} regiões com "
         f"{AREA_MINIMA_DO_SUSPEITO} pixels ou mais"),
        (resposta_desenhada, "gray", None,
         f"Etapa 6: as regras — resposta {resposta}\n{len(acusadas)} região{plural} acusada{plural}, em vermelho"),
    ]


def salvar_as_etapas(linhas, item):
    """Salva o resultado de cada etapa em um arquivo próprio, para os slides.

    Fica na pasta resultados/imagens/demo/, um arquivo por etapa, com o
    número da etapa no nome para ordenar na pasta: demo_poro_01_... até
    demo_poro_07_... (e demo_normal_01_... para a foto normal).
    """
    pasta = PASTA_IMAGENS / "demo"
    pasta.mkdir(exist_ok=True)   # cria a pasta das figuras do demo
    classe = item["classe"]
    for (imagem, cmap, teto, titulo), nome_da_etapa in zip(linhas, NOMES_DAS_ETAPAS):
        fig, eixo = plt.subplots(figsize=(6, 6))
        if cmap is not None:
            eixo.imshow(imagem, cmap=cmap, vmin=0, vmax=teto,
                        interpolation="nearest")
        else:
            eixo.imshow(imagem, interpolation="nearest")
        eixo.set_title(titulo, fontsize=11)
        eixo.axis("off")
        fig.tight_layout()
        salvar_figura(fig, pasta / f"demo_{classe}_{nome_da_etapa}.png")


def passo_a_demonstracao():
    """Mostra a mesma foto atravessando as etapas, para uma foto com poro e
    uma normal."""
    exemplos = escolher_exemplos()
    fotos = ler_lista("calibracao")
    poro = next(item for item in exemplos if item["classe"] == "poro")
    if FOTO_DO_PORO:
        # a foto escolhida à mão; procuramos na lista inteira de calibração
        poro = next(item for item in fotos
                    if Path(item["foto"]).stem == FOTO_DO_PORO)
    normal = next(item for item in exemplos if item["classe"] == "normal")
    if FOTO_DA_NORMAL:
        normal = next(item for item in fotos
                      if Path(item["foto"]).stem == FOTO_DA_NORMAL)
    fotos_da_demo = [poro, normal]

    linhas = [linhas_da_demo(item) for item in fotos_da_demo]

    # cada etapa também vira um arquivo próprio, para os slides
    for item, linhas_da_foto in zip(fotos_da_demo, linhas):
        salvar_as_etapas(linhas_da_foto, item)

    fig, eixos = plt.subplots(7, 2, figsize=(8, 21))

    for linha in range(7):
        for coluna in range(2):
            imagem, cmap, teto, titulo = linhas[coluna][linha]
            if cmap is not None:
                eixos[linha, coluna].imshow(imagem, cmap=cmap, vmin=0, vmax=teto,
                                            interpolation="nearest")
            else:
                eixos[linha, coluna].imshow(imagem, interpolation="nearest")
            eixos[linha, coluna].set_title(titulo, fontsize=8)
            eixos[linha, coluna].axis("off")

    fig.suptitle("A demonstração: a mesma foto atravessando todas as etapas — "
                 "uma com poro (esquerda) e uma normal (direita)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    salvar_figura(fig, PASTA_IMAGENS / "demo_a_foto_em_todas_as_etapas.png")


# ======================================================================
# PROGRAMA PRINCIPAL
# ======================================================================

def main():
    rodar_passos([
        ("A demonstração: a mesma foto em todas as etapas", passo_a_demonstracao),
    ])


if __name__ == "__main__":
    main()
