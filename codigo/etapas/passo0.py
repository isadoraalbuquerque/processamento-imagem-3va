"""
Passo 0 — Preparação da base.

Deixa a base pronta para as etapas:
1. lista as fotos, separa os grupos de calibração e avaliação e salva a tabela;
2. mostra uma foto normal e uma com poro, cada uma com o gabarito ao lado.

"""

import numpy as np
import matplotlib
matplotlib.use("Agg")   # salva as figuras em arquivo, sem abrir janela
import matplotlib.pyplot as plt

from funcoes import (
    RAIZ, LISTA_DE_FOTOS, PASTA_IMAGENS,
    abrir_tons_de_cinza, montar_lista_de_fotos, escolher_exemplos,
    salvar_figura, salvar_tabela, rodar_passos,
)

COLUNAS_DA_LISTA = ["foto", "gabarito", "classe", "sessao", "grupo"]


def fotos_do_exemplo():
    """As duas fotos mostradas: a primeira normal e a primeira com poro, entre
    as seis fotos de exemplo do projeto (as da função `escolher_exemplos`).
    Assim as duas são de calibração, como pede a regra das figuras, e nenhuma
    foto é escolhida à mão."""
    exemplos = escolher_exemplos()
    return [next(item for item in exemplos if item["classe"] == classe)
            for classe in ("normal", "poro")]


def passo1_listar_fotos():
    """Lista as fotos da base, separa os grupos e salva a tabela."""
    lista = montar_lista_de_fotos()
    salvar_tabela(LISTA_DE_FOTOS, COLUNAS_DA_LISTA, lista)

    # Resumo na tela: quantas fotos há em cada classe e grupo
    contagem = {}
    for item in lista:
        chave = (item["classe"], item["grupo"])
        contagem[chave] = contagem.get(chave, 0) + 1

    print(f"Total de fotos: {len(lista)}")
    print(f"{'classe':<8}{'grupo':<12}{'fotos':>6}")
    for (classe, grupo), quantidade in sorted(contagem.items()):
        print(f"{classe:<8}{grupo:<12}{quantidade:>6}")


def pintar_defeito(foto, gabarito):
    """Devolve a foto em cores, com a região do gabarito pintada de vermelho."""
    # A mesma foto repetida 3 vezes: um canal para cada cor (R, G, B)
    sobreposta = np.stack([foto, foto, foto], axis=-1)
    # Onde o gabarito é branco, o pixel vira vermelho
    sobreposta[gabarito > 0] = [255, 0, 0]
    return sobreposta


def passo2_mostrar_fotos():
    """Mostra uma foto normal e uma com poro, cada uma com o gabarito ao lado."""
    exemplos = fotos_do_exemplo()
    fig, eixos = plt.subplots(len(exemplos), 3, figsize=(10, 7))

    for linha, item in enumerate(exemplos):
        classe = item["classe"]
        caminho_foto = RAIZ / item["foto"]

        foto = abrir_tons_de_cinza(caminho_foto)
        gabarito = abrir_tons_de_cinza(RAIZ / item["gabarito"])
        sobreposta = pintar_defeito(foto, gabarito)

        # Números para conferir o que a foto é por dentro
        pixels_defeito = int(np.count_nonzero(gabarito))
        porcentagem = 100 * pixels_defeito / gabarito.size
        print(f"[{classe}] {caminho_foto.name}")
        print(f"  tamanho (altura x largura): {foto.shape[0]} x {foto.shape[1]}")
        print(f"  tons de cinza: minimo {foto.min()}, maximo {foto.max()}, media {foto.mean():.1f}")
        print(f"  pixels do defeito no gabarito: {pixels_defeito} ({porcentagem:.2f}% da foto)")

        # As três imagens da linha: foto, gabarito e sobreposição
        imagens = [foto, gabarito, sobreposta]
        titulos = ["foto", "gabarito", "gabarito em vermelho"]
        for coluna in range(3):
            eixos[linha, coluna].imshow(imagens[coluna], cmap="gray", vmin=0, vmax=255)
            eixos[linha, coluna].set_title(f"{titulos[coluna]} ({classe})", fontsize=10)
            eixos[linha, coluna].axis("off")

    fig.suptitle("Passo 0: foto, gabarito e sobreposição", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    salvar_figura(fig, PASTA_IMAGENS / "passo0_foto_e_gabarito.png")


def main():
    rodar_passos([
        ("Passo 0, passo 1: listar as fotos", passo1_listar_fotos),
        ("Passo 0, passo 2: mostrar a foto com o gabarito", passo2_mostrar_fotos),
    ])


if __name__ == "__main__":
    main()
