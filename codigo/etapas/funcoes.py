"""
Funções usadas por várias partes do projeto.


"""

import csv
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")   # salva as figuras em arquivo, sem abrir janela
import matplotlib.pyplot as plt




RAIZ = Path(__file__).resolve().parent.parent.parent
PASTA_BASE = RAIZ / "dataset"
PASTA_IMAGENS = RAIZ / "resultados" / "imagens"
PASTA_TABELAS = RAIZ / "resultados" / "tabelas"
LISTA_DE_FOTOS = PASTA_TABELAS / "lista_de_arquivos.csv"

# Pastas da base que o projeto usa, e a classe de cada uma
CLASSES = {
    "MT_Free": "normal",
    "MT_Blowhole": "poro",
}

# Sessões de captura (o "expN" no nome do arquivo) do grupo de calibração.
# As demais vão para avaliação.
SESSOES_CALIBRACAO = {"exp1", "exp2", "exp3"}

# Lado do recorte ampliado nas figuras, em pixels
LADO_DO_RECORTE = 50


# ======================================================================
# A BASE DE FOTOS
# ======================================================================

def abrir_tons_de_cinza(caminho):
    """Abre uma imagem em tons de cinza: devolve uma tabela de números de 0 a 255."""
    imagem = cv2.imread(str(caminho), cv2.IMREAD_GRAYSCALE)
    if imagem is None:
        raise FileNotFoundError(f"Não foi possível abrir: {caminho}")
    return imagem


def sessao_da_foto(nome_foto):
    """Extrai a sessão de captura: 'exp1_num_108719.jpg' -> 'exp1'."""
    return nome_foto.split("_")[0]


def grupo_da_sessao(sessao):
    """Decide o grupo: 'calibracao' ou 'avaliacao'."""
    if sessao in SESSOES_CALIBRACAO:
        return "calibracao"
    return "avaliacao"


def montar_lista_de_fotos():
    """Percorre a base e monta a lista de todas as fotos."""
    lista = []
    for pasta, classe in CLASSES.items():
        # Todas as fotos .jpg da pasta, sempre na mesma ordem
        fotos = sorted((PASTA_BASE / pasta / "Imgs").glob("*.jpg"))
        for foto in fotos:
            # O gabarito tem o mesmo nome, só muda a extensão
            gabarito = foto.with_suffix(".png")
            if not gabarito.exists():
                raise FileNotFoundError(f"Gabarito não encontrado: {gabarito}")

            sessao = sessao_da_foto(foto.name)
            lista.append({
                "foto": str(foto.relative_to(RAIZ)),
                "gabarito": str(gabarito.relative_to(RAIZ)),
                "classe": classe,
                "sessao": sessao,
                "grupo": grupo_da_sessao(sessao),
            })
    return lista


def ler_lista(grupo=None):
    """Lê a tabela de fotos. Se receber um grupo ('calibracao' ou 'avaliacao'),
    devolve só as fotos desse grupo."""
    with open(LISTA_DE_FOTOS, newline="", encoding="utf-8") as arquivo:
        linhas = list(csv.DictReader(arquivo))
    if grupo is not None:
        linhas = [linha for linha in linhas if linha["grupo"] == grupo]
    return linhas


def escolher_exemplos():
    """Pega a primeira foto de calibração de cada classe, em cada sessão.

    Devolve seis fotos: uma normal e uma com poro da exp1, da exp2 e da exp3.
    A ordem é a da tabela, que é alfabética, e nenhuma foto é escolhida à mão.
    Assim toda figura mostra as três sessões de captura.
    """
    exemplos = []
    ja_escolhidas = {}   # para cada par (sessão, classe), quantas fotos já saíram
    for item in ler_lista("calibracao"):
        par = (item["sessao"], item["classe"])
        if ja_escolhidas.get(par, 0) == 0:
            exemplos.append(item)
            ja_escolhidas[par] = 1
    return exemplos


# ======================================================================
# MEDIDAS
# ======================================================================

def medir_clareza(foto):
    """Claridade média de cada metade da foto (0 = preto, 255 = branco)."""
    meio_coluna = foto.shape[1] // 2
    meio_linha = foto.shape[0] // 2
    return {
        "esquerda": float(foto[:, :meio_coluna].mean()),
        "direita": float(foto[:, meio_coluna:].mean()),
        "cima": float(foto[:meio_linha, :].mean()),
        "baixo": float(foto[meio_linha:, :].mean()),
    }


def maior_diferenca(clareza):
    """A maior diferença de claridade entre as metades de uma foto."""
    return max(abs(clareza["esquerda"] - clareza["direita"]),
               abs(clareza["cima"] - clareza["baixo"]))


def texto_da_medida(clareza):
    """A medida da claridade em uma linha: esquerda, direita, cima e baixo."""
    return (f"esquerda {clareza['esquerda']:.1f} | direita {clareza['direita']:.1f}   "
            f"cima {clareza['cima']:.1f} | baixo {clareza['baixo']:.1f}")


def rugosidade(imagem):
    """Quanto, em média, cada pixel difere do pixel de baixo. Mede a 'areia'."""
    return float(np.abs(imagem[1:, :] - imagem[:-1, :]).mean())


# ======================================================================
# FIGURAS, TABELAS E A TELA
# ======================================================================

def achar_recorte(foto, gabarito):
    """Escolhe o canto de um recorte quadrado: em cima do poro, se a foto tem
    poro; se não tem, no meio da foto. Devolve a linha e a coluna do canto."""
    pixels_do_poro = np.argwhere(gabarito > 0)     # lista de (linha, coluna)
    if len(pixels_do_poro) > 0:
        centro = pixels_do_poro.mean(axis=0)
    else:
        centro = np.array(foto.shape) / 2

    meia = LADO_DO_RECORTE // 2
    linha = int(round(centro[0])) - meia
    coluna = int(round(centro[1])) - meia
    # O recorte não pode sair da foto
    linha = min(max(linha, 0), foto.shape[0] - LADO_DO_RECORTE)
    coluna = min(max(coluna, 0), foto.shape[1] - LADO_DO_RECORTE)
    return linha, coluna


def salvar_tabela(caminho, colunas, linhas):
    """Salva uma lista de dicionários como tabela (CSV)."""
    with open(caminho, "w", newline="", encoding="utf-8") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=colunas)
        escritor.writeheader()
        escritor.writerows(linhas)
    print(f"Tabela salva em: {caminho.relative_to(RAIZ)}")


def salvar_figura(fig, caminho, dpi=130):
    """Salva a figura em arquivo e fecha a figura."""
    fig.savefig(caminho, dpi=dpi)
    plt.close(fig)
    print(f"Figura salva em: {caminho.relative_to(RAIZ)}")


def rodar_passos(passos):
    """Roda os passos de um arquivo na ordem, com um título antes de cada um."""
    # As pastas de resultados, caso ainda não existam
    PASTA_IMAGENS.mkdir(parents=True, exist_ok=True)
    PASTA_TABELAS.mkdir(parents=True, exist_ok=True)

    for titulo, passo in passos:
        print()
        print("=" * 70)
        print(titulo)
        print("=" * 70)
        passo()
