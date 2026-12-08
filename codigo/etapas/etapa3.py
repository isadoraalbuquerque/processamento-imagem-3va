"""
Etapa 3 — Domínio da frequência.

Ver a foto pelas repetições que a formam, em vez de pelos pixels. A técnica é
a FFT (Transformada Rápida de Fourier), do numpy, aplicada na foto já arrumada
pela Etapa 1.

Os passos deste arquivo:
1. ver o espectro;
2. medir a energia em alta frequência;
3. o resultado da etapa em todas as fotos de calibração.

"""

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")   # salva as figuras em arquivo, sem abrir janela
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

from funcoes import (
    RAIZ, PASTA_IMAGENS, PASTA_TABELAS,
    abrir_tons_de_cinza, escolher_exemplos, ler_lista,
    salvar_tabela, salvar_figura, rodar_passos,
)
from etapa1 import pre_processar

# ---------- Configuração da Etapa 3 ----------

# O mapa de cor do espectro nas figuras: preto é sem força e amarelo é a força máxima
COR_DO_ESPECTRO = "inferno"


# ======================================================================
# AS TÉCNICAS DA ETAPA 3
# ======================================================================

def janela_de_hann(forma):
    """Um véu do tamanho da foto: vale 1 no centro e vai sumindo até 0 nas beiradas."""
    altura, largura = forma
    return np.outer(np.hanning(altura), np.hanning(largura))


def repeticoes_da_foto(foto, com_janela=False):
    """A FFT (numpy) da foto: desmonta a foto nas repetições que a formam.

    Devolve a tabela das repetições, com o zero no centro. Cada ponto guarda
    a força e a direção de uma repetição da foto.
    """
    # Tira a claridade média da foto. Ela não é repetição nenhuma e deixaria
    # o centro do espectro tão forte que esconderia o resto.
    variacao = foto.astype(np.float64) - foto.mean()
    if com_janela:
        # Multiplica pelo véu, para a foto sumir nas beiradas. A FFT imagina a
        # foto repetida como papel de parede; com o véu, a beirada direita e a
        # esquerda se encontram sem salto, e o mesmo vale para cima e baixo.
        variacao = variacao * janela_de_hann(foto.shape)
    # A FFT de linhas e colunas ao mesmo tempo. O numpy põe o zero no canto;
    # o fftshift leva o zero para o centro, para o mapa ficar fácil de ler.
    return np.fft.fftshift(np.fft.fft2(variacao))


def espectro_da_foto(foto):
    """O espectro para mostrar: a força de cada repetição, apertada pelo log.

    É um mapa do tamanho da foto. O centro é o zero. Perto do centro ficam as
    repetições largas, de baixa frequência. Longe do centro, as finas, de
    alta frequência.
    """
    forca = np.abs(repeticoes_da_foto(foto))
    # O log aperta os números grandes, para as repetições fracas aparecerem
    # no desenho junto com as fortes.
    return np.log(1 + forca)


def distancia_ao_centro(forma):
    """Para cada ponto do espectro, a distância até o centro, em porcentagem
    da frequência máxima. Os 100% são a repetição mais fina que existe, de 2
    em 2 pixels: é a metade do lado da foto."""
    altura, largura = forma
    linhas = np.arange(altura) - altura // 2
    colunas = np.arange(largura) - largura // 2
    return np.sqrt((linhas[:, None] / (altura / 2)) ** 2
                   + (colunas[None, :] / (largura / 2)) ** 2)


def energia_alta(repeticoes, periodo):
    """A porcentagem da energia da foto que está em alta frequência, isto é,
    nas repetições mais finas que o período de corte.

    A energia de uma repetição é a força dela ao quadrado. O resultado diz:
    de cada 100 partes da energia da foto, quantas estão nas repetições finas.
    """
    energia = np.abs(repeticoes) ** 2
    # A linha de corte: a repetição mais fina que existe é de 2 em 2 pixels.
    # Por isso o período de corte vira 2 dividido pelo período.
    limite = 2.0 / periodo
    alta = distancia_ao_centro(repeticoes.shape) > limite
    return 100.0 * energia[alta].sum() / energia.sum()


# ======================================================================
# OS PASSOS DA ETAPA 3
# ======================================================================

def passo1_ver_o_espectro():
    """Mostra o espectro das fotos de exemplo, ao lado da foto."""
    exemplos = escolher_exemplos()
    fig, eixos = plt.subplots(len(exemplos), 2, figsize=(9, 2.9 * len(exemplos)))

    for i, item in enumerate(exemplos):
        foto = abrir_tons_de_cinza(RAIZ / item["foto"])
        classe = item["classe"]
        nome = Path(item["foto"]).name

        # A FFT é aplicada na foto já arrumada pela Etapa 1
        _, suavizada = pre_processar(foto)
        espectro = espectro_da_foto(suavizada)

        # O ponto mais forte do espectro é medido a partir do centro. Ele diz
        # qual é a repetição mais forte da foto: quantas vezes ela cabe na
        # largura e na altura, e a cada quantos pixels ela se repete.
        linha, coluna = np.unravel_index(np.argmax(espectro), espectro.shape)
        altura, largura = foto.shape
        vezes_largura, vezes_altura = coluna - largura // 2, linha - altura // 2
        print(f"[{classe}] {nome}")
        if vezes_largura == 0 and vezes_altura == 0:
            print("  repeticao mais forte: nenhuma, a foto nao varia")
        else:
            periodo = 1 / np.sqrt((vezes_largura / largura) ** 2 + (vezes_altura / altura) ** 2)
            print(f"  repeticao mais forte: {vezes_largura} vezes na largura e {vezes_altura} na altura"
                  f" | se repete a cada {periodo:.1f} pixels")

        # As duas imagens da linha: a foto pronta e o espectro.
        # O espectro tem a escala de cada foto: do zero até o ponto mais forte.
        imagens = [suavizada, espectro]
        limites = [255, None]
        mapas = ["gray", COR_DO_ESPECTRO]
        titulos = [f"{nome} ({classe}): foto pronta",
                   "espectro: cada ponto é uma repetição\n"
                   "perto do centro = larga; longe do centro = fina"]
        for coluna_figura in range(2):
            eixos[i, coluna_figura].imshow(imagens[coluna_figura], cmap=mapas[coluna_figura],
                                           vmin=0, vmax=limites[coluna_figura],
                                           interpolation="nearest")
            eixos[i, coluna_figura].set_title(titulos[coluna_figura], fontsize=8)
            eixos[i, coluna_figura].axis("off")

    fig.suptitle("Etapa 3, passo 1 — Domínio da frequência: a foto pronta "
                 "e o seu espectro (FFT)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    salvar_figura(fig, PASTA_IMAGENS / "etapa3_passo1_espectro.png")


# ---------- Configuração do passo 2 ----------

# Repetição mais fina que este período, em pixels, é alta frequência.
# O passo 2 mostra se este corte serve.
PERIODO_DE_CORTE = 10.0

# Outros períodos de corte, só para a tela e para a tabela: mostram como a
# energia muda quando o corte muda
OUTROS_PERIODOS = [5.0, 20.0, 40.0]

# Os períodos medidos no passo 2: o escolhido e os outros
TODOS_OS_PERIODOS = [PERIODO_DE_CORTE] + OUTROS_PERIODOS

COLUNAS_DA_ENERGIA = ["foto", "classe"] + [f"energia_alta_{periodo:g}px" for periodo in TODOS_OS_PERIODOS]

# A coluna da energia com o período escolhido
COLUNA_DA_ENERGIA = f"energia_alta_{PERIODO_DE_CORTE:g}px"


def passo2_medir_a_energia_em_alta_frequencia():
    """Mostra o espectro com o véu e a linha de corte, e mede a energia alta."""
    exemplos = escolher_exemplos()
    linhas = []
    fig, eixos = plt.subplots(len(exemplos), 3, figsize=(13, 2.9 * len(exemplos)))

    for i, item in enumerate(exemplos):
        foto = abrir_tons_de_cinza(RAIZ / item["foto"])
        classe = item["classe"]
        nome = Path(item["foto"]).name
        altura, largura = foto.shape

        # A FFT é aplicada na foto já arrumada pela Etapa 1, com o véu
        _, suavizada = pre_processar(foto)
        repeticoes = repeticoes_da_foto(suavizada, com_janela=True)
        espectro = np.log(1 + np.abs(repeticoes))

        # A energia em alta frequência com o período escolhido e com os outros
        valores = {"foto": item["foto"], "classe": classe}
        for periodo in TODOS_OS_PERIODOS:
            valores[f"energia_alta_{periodo:g}px"] = round(float(energia_alta(repeticoes, periodo)), 2)
        linhas.append(valores)
        energia = valores[COLUNA_DA_ENERGIA]
        outros = " | ".join(f"{periodo:g} px: {valores[f'energia_alta_{periodo:g}px']:.2f}%"
                            for periodo in OUTROS_PERIODOS)
        print(f"[{classe}] {nome}")
        print(f"  corte em {PERIODO_DE_CORTE:g} pixels: energia em alta frequencia = {energia:.2f}%")
        print(f"  outros cortes: {outros}")

        # Colunas 1 e 2: a foto pronta e a mesma foto com o véu. O véu é
        # somado à claridade média só para o desenho, para a foto não sumir.
        com_veu = (suavizada - suavizada.mean()) * janela_de_hann(foto.shape) + suavizada.mean()
        imagens = [suavizada, com_veu]
        titulos = [f"{nome} ({classe}): foto pronta",
                   "a foto com o véu (janela de Hann)"]
        for coluna_figura in range(2):
            eixos[i, coluna_figura].imshow(imagens[coluna_figura], cmap="gray",
                                           vmin=0, vmax=255, interpolation="nearest")
            eixos[i, coluna_figura].set_title(titulos[coluna_figura], fontsize=8)
            eixos[i, coluna_figura].axis("off")

        # Coluna 3: o espectro da foto com o véu, com a linha de corte por cima.
        # A escala é a de cada foto: do zero até o ponto mais forte.
        eixos[i, 2].imshow(espectro, cmap=COR_DO_ESPECTRO, vmin=0, interpolation="nearest")
        eixos[i, 2].add_patch(Ellipse((largura / 2, altura / 2),
                                      (2.0 / PERIODO_DE_CORTE) * largura,
                                      (2.0 / PERIODO_DE_CORTE) * altura,
                                      fill=False, edgecolor="white", linewidth=1.2))
        eixos[i, 2].set_title(f"espectro da foto com o véu\n"
                              f"fora da linha: repetição mais fina que {PERIODO_DE_CORTE:g} pixels\n"
                              f"energia em alta frequência = {energia:.2f}%", fontsize=8)
        eixos[i, 2].axis("off")

    fig.suptitle("Etapa 3, passo 2 — Energia em alta frequência: o véu, "
                 "a linha de corte e a porcentagem de energia fora dela", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    salvar_figura(fig, PASTA_IMAGENS / "etapa3_passo2_energia_em_alta_frequencia.png")
    salvar_tabela(PASTA_TABELAS / "etapa3_passo2_energia_em_alta_frequencia.csv",
                  COLUNAS_DA_ENERGIA, linhas)


# ---------- Configuração do passo 3 ----------

# A largura de cada faixa do histograma do passo 3, em % de energia
LARGURA_DA_FAIXA = 2.5

CORES_DAS_CLASSES = {"normal": "tab:blue", "poro": "tab:red"}

COLUNAS_DO_RESULTADO = (["foto", "classe", "sessao", "altura", "largura"]
                        + [f"energia_alta_{periodo:g}px" for periodo in TODOS_OS_PERIODOS])


def medir_em_todas_as_fotos_de_calibracao():
    """Mede a Etapa 3 em todas as fotos de calibração e devolve a tabela."""
    itens = ler_lista("calibracao")
    linhas = []

    for i, item in enumerate(itens):
        foto = abrir_tons_de_cinza(RAIZ / item["foto"])
        _, suavizada = pre_processar(foto)
        repeticoes = repeticoes_da_foto(suavizada, com_janela=True)

        valores = {
            "foto": item["foto"],
            "classe": item["classe"],
            "sessao": item["sessao"],
            "altura": foto.shape[0],
            "largura": foto.shape[1],
        }
        # A energia em alta frequência com o período escolhido e com os outros
        for periodo in TODOS_OS_PERIODOS:
            valores[f"energia_alta_{periodo:g}px"] = round(float(energia_alta(repeticoes, periodo)), 2)
        linhas.append(valores)

        # Mostra o andamento, porque são muitas fotos
        if (i + 1) % 100 == 0:
            print(f"  medidas: {i + 1} de {len(itens)} fotos")

    return linhas


def energias_da_classe(linhas, classe, sessao=None):
    """A energia em alta frequência (com o período escolhido) das fotos de uma
    classe. Se receber uma sessão, devolve só as fotos dela."""
    return [linha[COLUNA_DA_ENERGIA] for linha in linhas
            if linha["classe"] == classe and (sessao is None or linha["sessao"] == sessao)]


def mostrar_resumo(linhas):
    """Resumo da tabela: a energia em alta frequência de cada classe e de cada sessão."""
    print(f"Resumo das {len(linhas)} fotos de calibracao")
    print(f"  energia em alta frequencia (corte de {PERIODO_DE_CORTE:g} pixels),"
          " em % da energia da foto:")
    for classe in CORES_DAS_CLASSES:
        energias = energias_da_classe(linhas, classe)
        print(f"    {classe} ({len(energias)} fotos): media {np.mean(energias):.2f}"
              f" | mediana {np.median(energias):.2f}"
              f" | minimo {min(energias):.2f} | maximo {max(energias):.2f}")
    print("  mediana por sessao:")
    for sessao in sorted({linha["sessao"] for linha in linhas}):
        for classe in CORES_DAS_CLASSES:
            energias = energias_da_classe(linhas, classe, sessao)
            print(f"    {sessao} | {classe} ({len(energias)} fotos):"
                  f" mediana {np.median(energias):.2f}")


def passo3_resultado():
    """Mede a energia em alta frequência em todas as fotos de calibração."""
    print("Medindo a Etapa 3 em todas as fotos de calibracao...")
    linhas = medir_em_todas_as_fotos_de_calibracao()

    print()
    mostrar_resumo(linhas)
    salvar_tabela(PASTA_TABELAS / "etapa3_medida_em_todas_as_fotos_de_calibracao.csv",
                  COLUNAS_DO_RESULTADO, linhas)

    # O histograma: de cada 100 fotos da classe, quantas têm cada valor de
    # energia. Em porcentagem, porque as classes têm tamanhos diferentes.
    # O eixo vai até onde chegam 99% das fotos; as mais altas entram na última
    # faixa. Assim, umas poucas fotos muito diferentes não apertam o resto.
    todas = [linha[COLUNA_DA_ENERGIA] for linha in linhas]
    teto = float(np.ceil(np.percentile(todas, 99) / LARGURA_DA_FAIXA) * LARGURA_DA_FAIXA)
    faixas = np.arange(0, teto + LARGURA_DA_FAIXA, LARGURA_DA_FAIXA)
    meios = faixas[:-1] + LARGURA_DA_FAIXA / 2

    fig, eixo = plt.subplots(figsize=(9, 4.5))
    for classe, cor in CORES_DAS_CLASSES.items():
        energias = energias_da_classe(linhas, classe)
        contagens, _ = np.histogram(np.minimum(energias, teto), bins=faixas)
        eixo.plot(meios, 100.0 * contagens / len(energias), color=cor,
                  marker="o", markersize=4,
                  label=f"{classe}: {len(energias)} fotos, mediana {np.median(energias):.2f}%")

    acima_do_teto = sum(valor > teto for valor in todas)
    eixo.set_title("Etapa 3, passo 3 — Energia em alta frequência (repetição mais fina que "
                   f"{PERIODO_DE_CORTE:g} pixels) nas {len(linhas)} fotos de calibração: "
                   "fotos normais × fotos com poro\n"
                   f"o eixo vai até {teto:.0f}%: {acima_do_teto} fotos mais altas "
                   "entram na última faixa", fontsize=10)
    eixo.set_xlabel("energia em alta frequência, em % da energia da foto")
    eixo.set_ylabel("% das fotos da classe")
    eixo.set_xlim(0, teto)
    eixo.grid(alpha=0.3)
    eixo.legend()
    fig.tight_layout()
    salvar_figura(fig, PASTA_IMAGENS / "etapa3_passo3_energia_em_todas_as_fotos.png")


# ======================================================================
# PROGRAMA PRINCIPAL
# ======================================================================

def main():
    rodar_passos([
        ("Etapa 3, passo 1: ver o espectro", passo1_ver_o_espectro),
        ("Etapa 3, passo 2: medir a energia em alta frequência",
         passo2_medir_a_energia_em_alta_frequencia),
        ("Etapa 3, passo 3: resultado em todas as fotos de calibração", passo3_resultado),
    ])


if __name__ == "__main__":
    main()
