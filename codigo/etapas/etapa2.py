"""
Etapa 2 — Detecção de bordas.

Achar os lugares onde a foto muda de tom de repente. A técnica é o Sobel
(do OpenCV), aplicado na foto já arrumada pela Etapa 1.

Os passos deste arquivo:
1. ver as bordas;
2. medir a densidade de bordas, isto é, que porcentagem dos pixels é borda;
3. o resultado da etapa em todas as fotos de calibração.

"""

from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")   # salva as figuras em arquivo, sem abrir janela
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from funcoes import (
    RAIZ, PASTA_IMAGENS, PASTA_TABELAS, LADO_DO_RECORTE,
    abrir_tons_de_cinza, escolher_exemplos, ler_lista, achar_recorte,
    salvar_tabela, salvar_figura, rodar_passos,
)
from etapa1 import pre_processar

# ---------- Configuração da Etapa 2 ----------

# Nas figuras, uma mudança deste tamanho, em tons por pixel, já aparece branca
LIMITE_DE_FORCA_NA_FIGURA = 10.0

# Um pixel conta como borda se a força da borda dele passa deste valor,
# em tons por pixel. O passo 2 mostra se este corte serve.
CORTE_DE_BORDA = 7.0

# Outros cortes, só para a tela e para a tabela: mostram como a densidade
# muda quando o corte muda
OUTROS_CORTES = [3.0, 5.0, 10.0, 15.0]

# A faixa das beiradas da foto, em pixels, que fica de fora da contagem.
# Depois da correção da iluminação, as beiradas de muitas fotos ficam com
# uma faixa clara, e essa faixa acende no mapa de bordas.
FAIXA_DA_BEIRADA = 10


# ======================================================================
# AS TÉCNICAS DA ETAPA 2
# ======================================================================

def detectar_bordas(foto):
    """Detecção de bordas com Sobel (OpenCV).

    Devolve a magnitude: para cada pixel, a força da mudança de tom naquele
    lugar. Zero quer dizer que o tom não muda. Quanto maior, mais brusca é
    a mudança. O número é, mais ou menos, de quantos tons a foto muda a cada
    pixel.
    """
    # A mudança na horizontal: compara o lado direito com o lado esquerdo
    horizontal = cv2.Sobel(foto, cv2.CV_32F, 1, 0, ksize=3, scale=1.0 / 8.0)
    # A mudança na vertical: compara o lado de baixo com o lado de cima
    vertical = cv2.Sobel(foto, cv2.CV_32F, 0, 1, ksize=3, scale=1.0 / 8.0)
    # As duas viram um número só por pixel: a magnitude
    return cv2.magnitude(horizontal, vertical)


def pixels_de_borda(bordas, corte):
    """Decide, pixel por pixel, se é borda: a força da borda passa do corte.
    Devolve uma tabela de True (é borda) e False (não é borda)."""
    return bordas > corte


def tirar_a_beirada(tabela, faixa=FAIXA_DA_BEIRADA):
    """Corta a faixa das beiradas da foto. O que sobra é o miolo da foto."""
    return tabela[faixa:-faixa, faixa:-faixa]


def densidade_de_bordas(bordas, corte):
    """A densidade de bordas: que porcentagem do miolo da foto é borda."""
    return 100.0 * tirar_a_beirada(pixels_de_borda(bordas, corte)).mean()


# ======================================================================
# OS PASSOS DA ETAPA 2
# ======================================================================

def passo1_ver_as_bordas():
    """Mostra o mapa de bordas das fotos de exemplo, com um recorte ampliado."""
    exemplos = escolher_exemplos()
    fig, eixos = plt.subplots(len(exemplos), 3, figsize=(10, 2.9 * len(exemplos)))

    for i, item in enumerate(exemplos):
        foto = abrir_tons_de_cinza(RAIZ / item["foto"])
        gabarito = abrir_tons_de_cinza(RAIZ / item["gabarito"])
        classe = item["classe"]
        nome = Path(item["foto"]).name

        # As bordas são procuradas na foto já arrumada pela Etapa 1
        _, suavizada = pre_processar(foto)
        bordas = detectar_bordas(suavizada)

        # Números: a força das bordas na foto toda. Os percentis dizem até
        # onde vai a força em 90% e em 99% dos pixels.
        print(f"[{classe}] {nome}")
        print(f"  forca das bordas: media {bordas.mean():.2f}"
              f" | 90% dos pixels ate {np.percentile(bordas, 90):.2f}"
              f" | 99% ate {np.percentile(bordas, 99):.2f}"
              f" | maximo {bordas.max():.2f}")

        # O recorte ampliado: em cima do poro, se a foto tem poro
        linha_recorte, coluna_recorte = achar_recorte(foto, gabarito)
        recorte = bordas[linha_recorte:linha_recorte + LADO_DO_RECORTE,
                         coluna_recorte:coluna_recorte + LADO_DO_RECORTE]

        # As três imagens da linha: a foto pronta, as bordas e o recorte das bordas.
        # A escala é a mesma para todas as fotos, para dar para comparar.
        imagens = [suavizada, bordas, recorte]
        limites = [255, LIMITE_DE_FORCA_NA_FIGURA, LIMITE_DE_FORCA_NA_FIGURA]
        titulos = [f"{nome} ({classe}): foto pronta",
                   "bordas encontradas pelo Sobel",
                   "recorte ampliado das bordas"]
        for coluna_figura in range(3):
            eixos[i, coluna_figura].imshow(imagens[coluna_figura], cmap="gray",
                                           vmin=0, vmax=limites[coluna_figura],
                                           interpolation="nearest")
            eixos[i, coluna_figura].set_title(titulos[coluna_figura], fontsize=8)
            eixos[i, coluna_figura].axis("off")

    fig.suptitle("Etapa 2, passo 1 — Detecção de bordas com Sobel: "
                 "a foto pronta, as bordas e o recorte ampliado", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    salvar_figura(fig, PASTA_IMAGENS / "etapa2_passo1_bordas.png")


# Os cortes medidos no passo 2: o escolhido e os outros
TODOS_OS_CORTES = [CORTE_DE_BORDA] + OUTROS_CORTES

COLUNAS_DA_DENSIDADE = (["foto", "classe", "forca_media", "forca_90", "forca_99", "forca_maxima"]
                        + [f"densidade_com_corte_{corte:g}" for corte in TODOS_OS_CORTES])


def passo2_medir_a_densidade_de_bordas():
    """Marca os pixels de borda das fotos de exemplo e mede a densidade."""
    exemplos = escolher_exemplos()
    linhas = []
    fig, eixos = plt.subplots(len(exemplos), 4, figsize=(13, 2.9 * len(exemplos)))

    for i, item in enumerate(exemplos):
        foto = abrir_tons_de_cinza(RAIZ / item["foto"])
        gabarito = abrir_tons_de_cinza(RAIZ / item["gabarito"])
        classe = item["classe"]
        nome = Path(item["foto"]).name

        # As bordas são procuradas na foto já arrumada pela Etapa 1
        _, suavizada = pre_processar(foto)
        bordas = detectar_bordas(suavizada)
        sao_bordas = pixels_de_borda(bordas, CORTE_DE_BORDA)

        # As medidas, todas no miolo da foto, sem a faixa das beiradas
        forca = tirar_a_beirada(bordas)
        densidade = densidade_de_bordas(bordas, CORTE_DE_BORDA)
        print(f"[{classe}] {nome}")
        print(f"  forca das bordas no miolo: media {forca.mean():.2f}"
              f" | 90% dos pixels ate {np.percentile(forca, 90):.2f}"
              f" | 99% ate {np.percentile(forca, 99):.2f}"
              f" | maximo {forca.max():.2f}")
        print(f"  corte {CORTE_DE_BORDA:.0f}: densidade de bordas = {densidade:.2f}% do miolo")
        # A mesma densidade com outros cortes, para conferir se o corte serve
        outros = " | ".join(f"corte {corte:.0f}: {densidade_de_bordas(bordas, corte):.2f}%"
                            for corte in OUTROS_CORTES)
        print(f"  outros cortes: {outros}")

        # A linha da tabela
        valores = {
            "foto": item["foto"], "classe": classe,
            "forca_media": round(float(forca.mean()), 2),
            "forca_90": round(float(np.percentile(forca, 90)), 2),
            "forca_99": round(float(np.percentile(forca, 99)), 2),
            "forca_maxima": round(float(forca.max()), 2),
        }
        # A densidade com o corte escolhido e com os outros cortes
        for corte in TODOS_OS_CORTES:
            valores[f"densidade_com_corte_{corte:g}"] = round(densidade_de_bordas(bordas, corte), 2)
        linhas.append(valores)

        # O recorte ampliado: em cima do poro, se a foto tem poro
        linha_recorte, coluna_recorte = achar_recorte(foto, gabarito)
        recorte_de_forca = bordas[linha_recorte:linha_recorte + LADO_DO_RECORTE,
                                  coluna_recorte:coluna_recorte + LADO_DO_RECORTE]
        recorte_de_bordas = sao_bordas[linha_recorte:linha_recorte + LADO_DO_RECORTE,
                                       coluna_recorte:coluna_recorte + LADO_DO_RECORTE]

        # No recorte, a força das bordas aparece em cinza, na mesma escala da
        # figura, e os pixels que passam do corte aparecem em vermelho
        cinza = np.clip(recorte_de_forca * (255.0 / LIMITE_DE_FORCA_NA_FIGURA), 0, 255)
        cinza = cinza.astype(np.uint8)
        recorte = np.stack([cinza, cinza, cinza], axis=-1)
        recorte[recorte_de_bordas] = (255, 0, 0)

        # Colunas 1 a 3: a foto pronta, a força das bordas e os pixels de borda.
        # A escala é a mesma para todas as fotos, para dar para comparar.
        imagens = [suavizada, bordas, sao_bordas.astype(np.float32)]
        limites = [255, LIMITE_DE_FORCA_NA_FIGURA, 1]
        titulos = [f"{nome} ({classe}): foto pronta",
                   "força das bordas (Sobel)",
                   f"pixels de borda: força acima de {CORTE_DE_BORDA:.0f}\n"
                   f"densidade = {densidade:.2f}% do miolo"]
        for coluna_figura in range(3):
            eixos[i, coluna_figura].imshow(imagens[coluna_figura], cmap="gray",
                                           vmin=0, vmax=limites[coluna_figura],
                                           interpolation="nearest")
            eixos[i, coluna_figura].set_title(titulos[coluna_figura], fontsize=8)
            eixos[i, coluna_figura].axis("off")

        # O retângulo vermelho mostra o miolo: só o que está dentro dele entra
        # na contagem da densidade
        altura, largura = foto.shape
        eixos[i, 2].add_patch(Rectangle((FAIXA_DA_BEIRADA, FAIXA_DA_BEIRADA),
                                        largura - 2 * FAIXA_DA_BEIRADA,
                                        altura - 2 * FAIXA_DA_BEIRADA,
                                        fill=False, edgecolor="red", linewidth=1))

        # Coluna 4: o recorte ampliado, com os pixels de borda em vermelho
        eixos[i, 3].imshow(recorte, interpolation="nearest")
        eixos[i, 3].set_title("recorte ampliado: em vermelho, os pixels de borda", fontsize=8)
        eixos[i, 3].axis("off")

    fig.suptitle("Etapa 2, passo 2 — Densidade de bordas: os pixels com força "
                 "acima do corte e a porcentagem do miolo que é borda", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    salvar_figura(fig, PASTA_IMAGENS / "etapa2_passo2_densidade_de_bordas.png")
    salvar_tabela(PASTA_TABELAS / "etapa2_passo2_densidade_de_bordas.csv",
                  COLUNAS_DA_DENSIDADE, linhas)


# ---------- Configuração do passo 3 ----------

# O histograma do passo 3 vai até este valor de densidade, em %. As fotos que
# passam dele entram na última faixa. Na primeira rodada o teto era 5%, e 71
# fotos passaram; por isso subiu para 15%.
TETO_DO_GRAFICO = 15.0
LARGURA_DA_FAIXA = 0.5

CORES_DAS_CLASSES = {"normal": "tab:blue", "poro": "tab:red"}

COLUNAS_DO_RESULTADO = (["foto", "classe", "sessao", "altura", "largura",
                         "forca_media", "forca_90", "forca_99", "forca_maxima"]
                        + [f"densidade_com_corte_{corte:g}" for corte in TODOS_OS_CORTES])

# A coluna da densidade com o corte escolhido
COLUNA_DA_DENSIDADE = f"densidade_com_corte_{CORTE_DE_BORDA:g}"


def medir_em_todas_as_fotos_de_calibracao():
    """Mede a Etapa 2 em todas as fotos de calibração e devolve a tabela."""
    itens = ler_lista("calibracao")
    linhas = []

    for i, item in enumerate(itens):
        foto = abrir_tons_de_cinza(RAIZ / item["foto"])
        _, suavizada = pre_processar(foto)
        bordas = detectar_bordas(suavizada)

        # A força das bordas no miolo, resumida em quatro números
        forca = tirar_a_beirada(bordas)
        valores = {
            "foto": item["foto"],
            "classe": item["classe"],
            "sessao": item["sessao"],
            "altura": foto.shape[0],
            "largura": foto.shape[1],
            "forca_media": round(float(forca.mean()), 2),
            "forca_90": round(float(np.percentile(forca, 90)), 2),
            "forca_99": round(float(np.percentile(forca, 99)), 2),
            "forca_maxima": round(float(forca.max()), 2),
        }
        # A densidade com o corte escolhido e com os outros cortes
        for corte in TODOS_OS_CORTES:
            valores[f"densidade_com_corte_{corte:g}"] = round(densidade_de_bordas(bordas, corte), 2)
        linhas.append(valores)

        # Mostra o andamento, porque são muitas fotos
        if (i + 1) % 100 == 0:
            print(f"  medidas: {i + 1} de {len(itens)} fotos")

    return linhas


def densidades_da_classe(linhas, classe):
    """A densidade de bordas (com o corte escolhido) das fotos de uma classe."""
    return [linha[COLUNA_DA_DENSIDADE] for linha in linhas if linha["classe"] == classe]


def mostrar_resumo(linhas):
    """Resumo da tabela: a densidade de bordas de cada classe."""
    print(f"Resumo das {len(linhas)} fotos de calibracao")
    print(f"  densidade de bordas (corte {CORTE_DE_BORDA:.0f}), em % do miolo:")
    for classe in CORES_DAS_CLASSES:
        densidades = densidades_da_classe(linhas, classe)
        print(f"    {classe} ({len(densidades)} fotos): media {np.mean(densidades):.2f}"
              f" | mediana {np.median(densidades):.2f}"
              f" | minimo {min(densidades):.2f} | maximo {max(densidades):.2f}")


def passo3_resultado():
    """Mede a densidade de bordas em todas as fotos de calibração."""
    print("Medindo a Etapa 2 em todas as fotos de calibracao...")
    linhas = medir_em_todas_as_fotos_de_calibracao()

    print()
    mostrar_resumo(linhas)
    salvar_tabela(PASTA_TABELAS / "etapa2_medida_em_todas_as_fotos_de_calibracao.csv",
                  COLUNAS_DO_RESULTADO, linhas)

    # O histograma: de cada 100 fotos da classe, quantas têm cada valor de
    # densidade. Em porcentagem, porque as classes têm tamanhos diferentes.
    # As faixas vão de 0 até o teto; quem passa do teto entra na última faixa.
    faixas = np.arange(0, TETO_DO_GRAFICO + LARGURA_DA_FAIXA, LARGURA_DA_FAIXA)
    meios = faixas[:-1] + LARGURA_DA_FAIXA / 2

    fig, eixo = plt.subplots(figsize=(9, 4.5))
    for classe, cor in CORES_DAS_CLASSES.items():
        densidades = densidades_da_classe(linhas, classe)
        contagens, _ = np.histogram(np.minimum(densidades, TETO_DO_GRAFICO), bins=faixas)
        eixo.plot(meios, 100.0 * contagens / len(densidades), color=cor,
                  marker="o", markersize=4,
                  label=f"{classe}: {len(densidades)} fotos, mediana {np.median(densidades):.2f}%")

    # O título mostra a maior densidade. Se alguma foto passou do teto, diz quantas.
    maior = max(linha[COLUNA_DA_DENSIDADE] for linha in linhas)
    acima_do_teto = sum(linha[COLUNA_DA_DENSIDADE] > TETO_DO_GRAFICO for linha in linhas)
    segunda_linha = f"maior densidade: {maior:.2f}%"
    if acima_do_teto > 0:
        segunda_linha += (f" | {acima_do_teto} fotos acima de {TETO_DO_GRAFICO:.0f}% "
                          "entram na última faixa")
    eixo.set_title("Etapa 2, passo 3 — Densidade de bordas (corte "
                   f"{CORTE_DE_BORDA:.0f}) nas {len(linhas)} fotos de calibração: "
                   f"fotos normais × fotos com poro\n{segunda_linha}", fontsize=10)
    eixo.set_xlabel("densidade de bordas, em % do miolo da foto")
    eixo.set_ylabel("% das fotos da classe")
    eixo.set_xlim(0, TETO_DO_GRAFICO)
    eixo.grid(alpha=0.3)
    eixo.legend()
    fig.tight_layout()
    salvar_figura(fig, PASTA_IMAGENS / "etapa2_passo3_densidade_em_todas_as_fotos.png")


# ======================================================================
# PROGRAMA PRINCIPAL
# ======================================================================

def main():
    rodar_passos([
        ("Etapa 2, passo 1: ver as bordas", passo1_ver_as_bordas),
        ("Etapa 2, passo 2: medir a densidade de bordas", passo2_medir_a_densidade_de_bordas),
        ("Etapa 2, passo 3: resultado em todas as fotos de calibração", passo3_resultado),
    ])


if __name__ == "__main__":
    main()
