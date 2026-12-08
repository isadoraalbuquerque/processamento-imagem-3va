"""
Etapa 4 — Segmentação.

Achar as regiões suspeitas da foto: os lugares escuros que podem ser defeito.
As técnicas rodam na foto já arrumada pela Etapa 1. O passo 1 mostra que a
limiarização de Otsu não serve para estas fotos. Do passo 2 em diante usamos a
limiarização adaptativa, que era o plano B do roteiro. Depois vem a morfologia,
para limpar a máscara.

Os passos deste arquivo:
1. ver o Otsu;
2. limiarização adaptativa (o plano B);
3. limpar a máscara e numerar as regiões;
4. o resultado da etapa em todas as fotos de calibração.

"""

from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")   # salva as figuras em arquivo, sem abrir janela
import matplotlib.patheffects as patheffects   # contorno preto nos números das regiões
import matplotlib.pyplot as plt

from funcoes import (
    RAIZ, PASTA_IMAGENS, PASTA_TABELAS, LADO_DO_RECORTE,
    abrir_tons_de_cinza, escolher_exemplos, achar_recorte, ler_lista,
    salvar_tabela, salvar_figura, rodar_passos,
)
from etapa1 import pre_processar

# ---------- Configuração da Etapa 4 ----------

# O Otsu (passo 1) não tem número para ajustar: ele escolhe o corte sozinho.

# Limiarização adaptativa (passo 2): lado da janela de vizinhos, em pixels.
# A janela precisa ser maior que o poro, para o próprio poro não puxar a média
# dos vizinhos para baixo.
LADO_DA_JANELA = 31

# Quantos tons um pixel precisa ser mais escuro que a média dos vizinhos para
# ser marcado. O passo 2 mostra se este valor serve.
DIFERENCA_MINIMA = 10.0

# Outros valores, só para a tela e para a tabela: mostram como a máscara muda
# quando o valor muda
OUTRAS_DIFERENCAS = [6.0, 8.0, 12.0, 15.0]

# A faixa das beiradas da foto onde a máscara é apagada, em pixels. Só a
# beiradinha: uma faixa mais larga apagaria poros de verdade.
FAIXA_DA_BEIRADA = 5

# Morfologia (passo 3): o lado do elemento estruturante, em pixels. O elemento
# é um quadrado de 3 × 3. Para sobrar na máscara depois da abertura, uma região
# precisa ter lugar para esse quadrado dentro dela. Pontinhos e traços mais
# finos do que 3 pixels somem. É um chute inicial; o passo 3 mostra se serve.
LADO_DO_ELEMENTO = 3

# Outros lados, só para a tela e para a tabela: mostram como a limpeza muda
# quando o quadrado cresce.
OUTROS_LADOS = [5]

# No desenho das regiões numeradas, só as regiões com pelo menos esta quantidade
# de pixels recebem o número. As menores ficam só com cor, para os números não
# se empilharem uns nos outros. O poro menor da calibração tem 30 pixels.
AREA_MINIMA_PARA_NUMERAR = 20

# O nome, nas tabelas, da medida de quantas regiões da foto têm pelo menos essa
# quantidade de pixels
COLUNA_DAS_REGIOES_GRANDES = f"regioes_com_{AREA_MINIMA_PARA_NUMERAR}_pixels_ou_mais"

# As cores das regiões no desenho, em RGB. Da décima primeira região em diante
# as cores recomeçam; os números é que diferenciam uma região da outra.
CORES_DAS_REGIOES = [
    (230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180),
    (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212), (0, 128, 128),
]


# ======================================================================
# AS TÉCNICAS DA ETAPA 4
# ======================================================================

def tons_inteiros(foto):
    """A foto em tons inteiros, de 0 a 255, como as funções do OpenCV pedem."""
    return np.clip(np.round(foto), 0, 255).astype(np.uint8)


def segmentar_com_otsu(foto):
    """A limiarização de Otsu (OpenCV).

    Ela olha o histograma da foto e escolhe sozinha o número de corte que
    melhor divide os pixels em dois grupos. Devolve o corte escolhido, em tons,
    e a máscara: branco onde o tom é mais escuro que o corte, preto no resto.
    Como o poro é escuro, os pixels escuros são os que viram branco.
    """
    corte, mascara = cv2.threshold(tons_inteiros(foto), 0, 255,
                                   cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return float(corte), mascara


def media_dos_vizinhos(foto):
    """Para cada pixel, a média dos vizinhos numa janela quadrada (OpenCV).
    É uma versão bem borrada da foto, em que o poro quase desaparece."""
    return cv2.blur(tons_inteiros(foto), (LADO_DA_JANELA, LADO_DA_JANELA))


def apagar_a_beirada(mascara, faixa=FAIXA_DA_BEIRADA):
    """Apaga a máscara numa faixa das beiradas da foto."""
    limpa = mascara.copy()
    limpa[:faixa, :] = 0
    limpa[-faixa:, :] = 0
    limpa[:, :faixa] = 0
    limpa[:, -faixa:] = 0
    return limpa


def segmentar_adaptativa(foto, diferenca=DIFERENCA_MINIMA):
    """A limiarização adaptativa (OpenCV).

    O Otsu usava um corte só para a foto inteira. Aqui cada pixel tem o seu
    corte: a média dos vizinhos ao redor dele. Fica marcado quem é mais escuro
    que essa média por mais de `diferenca` tons. Devolve a máscara: branco nos
    pixels marcados, preto no resto, com a faixa das beiradas apagada.
    """
    mascara = cv2.adaptiveThreshold(tons_inteiros(foto), 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                    cv2.THRESH_BINARY_INV, LADO_DA_JANELA, diferenca)
    return apagar_a_beirada(mascara)


def recorte_com_mascara(suavizada, marcados, gabarito, linha, coluna):
    """Um recorte ampliado da foto, com a máscara avermelhada e o contorno do
    gabarito em verde."""
    pedaco = (slice(linha, linha + LADO_DO_RECORTE), slice(coluna, coluna + LADO_DO_RECORTE))
    cinza = tons_inteiros(suavizada[pedaco])
    recorte = np.stack([cinza, cinza, cinza], axis=-1)
    recorte[marcados[pedaco]] = (0.4 * recorte[marcados[pedaco]]
                                 + 0.6 * np.array([255, 0, 0])).astype(np.uint8)
    contornos, _ = cv2.findContours(gabarito[pedaco], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(recorte, contornos, -1, (0, 255, 0), 1)
    return recorte


def recorte_antes_e_depois(suavizada, antes, depois, gabarito, linha, coluna):
    """Dois recortes ampliados lado a lado, separados por um risco branco: a
    máscara antes da limpeza e a máscara depois dela."""
    pedaco_antes = recorte_com_mascara(suavizada, antes, gabarito, linha, coluna)
    pedaco_depois = recorte_com_mascara(suavizada, depois, gabarito, linha, coluna)
    risco = np.full((pedaco_antes.shape[0], 2, 3), 255, np.uint8)
    return np.hstack([pedaco_antes, risco, pedaco_depois])


def limpar_mascara(mascara, lado=LADO_DO_ELEMENTO):
    """A abertura morfológica (OpenCV): apaga da máscara o que é fino demais.

    A abertura tem duas partes. Primeiro a erosão: um pixel branco só continua
    branco se o quadrado de `lado` × `lado` centrado nele está todo branco.
    Depois a dilatação, que devolve uma casca de pixels brancos em volta do que
    sobrou. O que era largo volta quase inteiro. O que era fino some na erosão
    e não tem de onde voltar.
    """
    elemento = cv2.getStructuringElement(cv2.MORPH_RECT, (lado, lado))
    return cv2.morphologyEx(mascara, cv2.MORPH_OPEN, elemento)


def numerar_regioes(mascara):
    """Agrupa os pixels brancos encostados: por cima, por baixo, do lado ou na
    diagonal (OpenCV). Devolve quantas regiões há e um mapa do tamanho da
    máscara, com o número da região em cada pixel. O 0 é o fundo, o preto.
    """
    quantidade, rotulos = cv2.connectedComponents(mascara, connectivity=8)
    return quantidade - 1, rotulos


def pintar_regioes(suavizada, rotulos):
    """A foto em tons de cinza com cada região pintada de uma cor. Devolve a
    imagem pintada e, para cada região, a posição do centro dela, o número e a
    quantidade de pixels."""
    cinza = tons_inteiros(suavizada)
    pintura = np.stack([cinza, cinza, cinza], axis=-1).astype(float)
    centros = []
    for numero in range(1, int(rotulos.max()) + 1):
        da_regiao = rotulos == numero
        cor = np.array(CORES_DAS_REGIOES[(numero - 1) % len(CORES_DAS_REGIOES)])
        pintura[da_regiao] = 0.35 * pintura[da_regiao] + 0.65 * cor
        linhas, colunas = np.nonzero(da_regiao)
        centros.append((float(linhas.mean()), float(colunas.mean()), numero, int(da_regiao.sum())))
    return pintura.astype(np.uint8), centros


def achar_recorte_da_maior_regiao(foto, gabarito, marcados):
    """O canto do recorte ampliado. Se a foto tem poro, é em cima do poro. Se
    não tem poro, mas tem algo marcado, é em cima da maior região marcada, para
    o recorte mostrar o que a limpeza fez. Se não tem nada marcado, fica no
    meio da foto."""
    if gabarito.max() > 0 or not marcados.any():
        return achar_recorte(foto, gabarito)
    _, rotulos = numerar_regioes(marcados.astype(np.uint8) * 255)
    areas = np.bincount(rotulos.ravel())          # a posição 0 é o fundo
    maior = int(areas[1:].argmax()) + 1
    # A maior região vira um "gabarito", para o achar_recorte usar o centro dela
    return achar_recorte(foto, (rotulos == maior).astype(np.uint8) * 255)


def medir_mascara(mascara, gabarito):
    """Mede uma máscara: quanto da foto está marcado, quantas regiões há, o
    tamanho da maior e, se a foto tem poro, quanto dele está marcado e como é
    a região em que ele caiu."""
    marcados = mascara > 0
    quantidade, rotulos = numerar_regioes(mascara)
    medidas = {
        "da_foto_marcada": round(100.0 * marcados.mean(), 2),
        "regioes": quantidade,
        "area_da_maior_regiao": 0,
        "poro_marcado": "",
        "area_da_regiao_do_poro": "",
        "da_regiao_do_poro_que_e_poro": "",
    }
    areas = np.bincount(rotulos.ravel())          # a posição 0 é o fundo
    if quantidade > 0:
        medidas["area_da_maior_regiao"] = int(areas[1:].max())

    pixels_do_poro = gabarito > 0
    if pixels_do_poro.any():
        medidas["poro_marcado"] = round(100.0 * marcados[pixels_do_poro].mean(), 2)
        # Os pixels do poro que sobraram, cada um com o número da região dele
        no_poro = rotulos[pixels_do_poro]
        no_poro = no_poro[no_poro > 0]
        if len(no_poro) > 0:
            # A região do poro é a que tem mais pixels dele
            regiao_do_poro = int(np.bincount(no_poro).argmax())
            dentro_do_gabarito = int(np.count_nonzero(no_poro == regiao_do_poro))
            medidas["area_da_regiao_do_poro"] = int(areas[regiao_do_poro])
            medidas["da_regiao_do_poro_que_e_poro"] = round(
                100.0 * dentro_do_gabarito / areas[regiao_do_poro], 1)
    return medidas


def segmentar(foto):
    """A Etapa 4 inteira em uma foto já arrumada pela Etapa 1: a limiarização
    adaptativa seguida da abertura. Devolve a máscara limpa."""
    return limpar_mascara(segmentar_adaptativa(foto))


def medir_a_segmentacao(foto, gabarito):
    """A Etapa 4 inteira em uma foto, seguida das medidas da tabela final."""
    _, suavizada = pre_processar(foto)
    mascara = segmentar(suavizada)
    medidas = medir_mascara(mascara, gabarito)

    _, rotulos = numerar_regioes(mascara)
    areas = np.bincount(rotulos.ravel())[1:]      # a posição 0, o fundo, sai
    # As regiões grandes demais para serem pontinho
    medidas[COLUNA_DAS_REGIOES_GRANDES] = int(np.count_nonzero(areas >= AREA_MINIMA_PARA_NUMERAR))

    # O lugar da região do poro entre as regiões da foto: 1 é a maior região
    medidas["pixels_do_poro_no_gabarito"] = ""
    medidas["lugar_da_regiao_do_poro"] = ""
    pixels_do_poro = gabarito > 0
    if pixels_do_poro.any():
        medidas["pixels_do_poro_no_gabarito"] = int(np.count_nonzero(pixels_do_poro))
        no_poro = rotulos[pixels_do_poro]
        no_poro = no_poro[no_poro > 0]
        if len(no_poro) > 0:
            regiao_do_poro = int(np.bincount(no_poro).argmax())
            maiores = int(np.count_nonzero(areas > areas[regiao_do_poro - 1]))
            medidas["lugar_da_regiao_do_poro"] = maiores + 1
        else:
            medidas["lugar_da_regiao_do_poro"] = 0     # o poro sumiu da máscara
    return medidas


# ======================================================================
# OS PASSOS DA ETAPA 4
# ======================================================================

COLUNAS_DO_OTSU = ["foto", "classe", "corte_de_otsu", "tom_medio", "porcentagem_marcada",
                   "tom_do_poro", "porcentagem_do_poro_marcada"]


def passo1_ver_o_otsu():
    """Mostra o corte escolhido pelo Otsu e a máscara das fotos de exemplo."""
    exemplos = escolher_exemplos()
    linhas = []
    fig, eixos = plt.subplots(len(exemplos), 4, figsize=(14, 2.9 * len(exemplos)))

    for i, item in enumerate(exemplos):
        foto = abrir_tons_de_cinza(RAIZ / item["foto"])
        gabarito = abrir_tons_de_cinza(RAIZ / item["gabarito"])
        classe = item["classe"]
        nome = Path(item["foto"]).name

        # O Otsu é aplicado na foto já arrumada pela Etapa 1
        _, suavizada = pre_processar(foto)
        corte, mascara = segmentar_com_otsu(suavizada)
        marcados = mascara > 0

        # As medidas
        valores = {
            "foto": item["foto"], "classe": classe,
            "corte_de_otsu": round(corte, 1),
            "tom_medio": round(float(suavizada.mean()), 1),
            "porcentagem_marcada": round(100.0 * marcados.mean(), 2),
            "tom_do_poro": "", "porcentagem_do_poro_marcada": "",
        }
        # Se a foto tem poro, confere se ele caiu dentro da máscara
        tem_poro = gabarito.max() > 0
        if tem_poro:
            valores["tom_do_poro"] = round(float(suavizada[gabarito > 0].mean()), 1)
            valores["porcentagem_do_poro_marcada"] = round(100.0 * marcados[gabarito > 0].mean(), 2)
        linhas.append(valores)
        print(f"[{classe}] {nome}")
        print(f"  corte do Otsu: {corte:.1f} tons | tom medio da foto: {valores['tom_medio']:.1f}"
              f" | marcados: {valores['porcentagem_marcada']:.2f}% da foto")
        if tem_poro:
            print(f"  poro: tom medio {valores['tom_do_poro']:.1f}"
                  f" | do poro marcado: {valores['porcentagem_do_poro_marcada']:.2f}%")

        # O recorte: em cima do poro, se a foto tem poro
        linha_recorte, coluna_recorte = achar_recorte(foto, gabarito)
        recorte = recorte_com_mascara(suavizada, marcados, gabarito, linha_recorte, coluna_recorte)

        # Coluna 1: a foto pronta
        eixos[i, 0].imshow(suavizada, cmap="gray", vmin=0, vmax=255)
        eixos[i, 0].set_title(f"{nome} ({classe}): foto pronta", fontsize=8)
        eixos[i, 0].axis("off")

        # Coluna 2: o histograma, com o corte do Otsu em vermelho e, em azul,
        # o tom médio do poro, se a foto tem poro. O eixo só vai do tom mais
        # escuro ao mais claro da foto, para o histograma caber inteiro.
        eixos[i, 1].hist(suavizada.ravel(), bins=256, range=(0, 256), color="gray")
        eixos[i, 1].axvline(corte, color="red", linewidth=1.5,
                            label=f"corte do Otsu: {corte:.0f} tons")
        if tem_poro:
            eixos[i, 1].axvline(valores["tom_do_poro"], color="blue", linewidth=1.5,
                                label=f"poro: {valores['tom_do_poro']:.0f} tons")
        eixos[i, 1].set_xlim(float(suavizada.min()) - 2, float(suavizada.max()) + 2)
        eixos[i, 1].set_title("histograma da foto pronta", fontsize=8)
        eixos[i, 1].legend(fontsize=7)
        eixos[i, 1].set_xlabel("tom (0 = preto, 255 = branco)", fontsize=7)
        eixos[i, 1].set_ylabel("pixels", fontsize=7)
        eixos[i, 1].tick_params(labelsize=7)

        # Coluna 3: a máscara do Otsu
        eixos[i, 2].imshow(mascara, cmap="gray", vmin=0, vmax=255)
        eixos[i, 2].set_title("máscara do Otsu: o que é mais escuro que o corte\n"
                              f"{valores['porcentagem_marcada']:.1f}% da foto marcada", fontsize=8)
        eixos[i, 2].axis("off")

        # Coluna 4: o recorte ampliado
        eixos[i, 3].imshow(recorte, interpolation="nearest")
        eixos[i, 3].set_title("recorte ampliado: máscara em vermelho\ngabarito em verde", fontsize=8)
        eixos[i, 3].axis("off")

    fig.suptitle("Etapa 4, passo 1 — Segmentação com Otsu: o corte escolhido, "
                 "a máscara e o recorte", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    salvar_figura(fig, PASTA_IMAGENS / "etapa4_passo1_otsu.png")
    salvar_tabela(PASTA_TABELAS / "etapa4_passo1_otsu.csv", COLUNAS_DO_OTSU, linhas)


# Os valores da diferença medidos no passo 2: o escolhido e os outros
TODAS_AS_DIFERENCAS = [DIFERENCA_MINIMA] + OUTRAS_DIFERENCAS

COLUNAS_DA_ADAPTATIVA = (["foto", "classe"]
                         + [f"marcado_com_diferenca_{d:g}" for d in TODAS_AS_DIFERENCAS]
                         + [f"poro_marcado_com_diferenca_{d:g}" for d in TODAS_AS_DIFERENCAS])


def passo2_limiarizacao_adaptativa():
    """Mostra a média dos vizinhos e a máscara da limiarização adaptativa."""
    exemplos = escolher_exemplos()
    linhas = []
    fig, eixos = plt.subplots(len(exemplos), 4, figsize=(14, 2.9 * len(exemplos)))

    for i, item in enumerate(exemplos):
        foto = abrir_tons_de_cinza(RAIZ / item["foto"])
        gabarito = abrir_tons_de_cinza(RAIZ / item["gabarito"])
        classe = item["classe"]
        nome = Path(item["foto"]).name
        tem_poro = gabarito.max() > 0

        # A limiarização adaptativa é aplicada na foto já arrumada pela Etapa 1
        _, suavizada = pre_processar(foto)
        mascara = segmentar_adaptativa(suavizada)
        marcados = mascara > 0

        # A linha da tabela: com a diferença escolhida e com as outras
        valores = {"foto": item["foto"], "classe": classe}
        for diferenca in TODAS_AS_DIFERENCAS:
            marcados_d = segmentar_adaptativa(suavizada, diferenca) > 0
            valores[f"marcado_com_diferenca_{diferenca:g}"] = round(100.0 * marcados_d.mean(), 2)
            if tem_poro:
                valores[f"poro_marcado_com_diferenca_{diferenca:g}"] = round(
                    100.0 * marcados_d[gabarito > 0].mean(), 2)
        linhas.append(valores)

        marcada = valores[f"marcado_com_diferenca_{DIFERENCA_MINIMA:g}"]
        print(f"[{classe}] {nome}")
        print(f"  diferenca de {DIFERENCA_MINIMA:g} tons: marcados {marcada:.2f}% da foto")
        if tem_poro:
            print(f"    do poro marcado: {valores[f'poro_marcado_com_diferenca_{DIFERENCA_MINIMA:g}']:.2f}%")
        outros = " | ".join(
            f"{d:g} tons: {valores[f'marcado_com_diferenca_{d:g}']:.2f}% da foto"
            + (f", {valores[f'poro_marcado_com_diferenca_{d:g}']:.2f}% do poro" if tem_poro else "")
            for d in OUTRAS_DIFERENCAS)
        print(f"    outras diferencas: {outros}")

        # Coluna 1: a foto pronta
        eixos[i, 0].imshow(suavizada, cmap="gray", vmin=0, vmax=255)
        eixos[i, 0].set_title(f"{nome} ({classe}): foto pronta", fontsize=8)
        eixos[i, 0].axis("off")

        # Coluna 2: a média dos vizinhos, com a qual cada pixel é comparado
        eixos[i, 1].imshow(media_dos_vizinhos(suavizada), cmap="gray", vmin=0, vmax=255)
        eixos[i, 1].set_title(f"a média dos vizinhos: janela de {LADO_DA_JANELA} × {LADO_DA_JANELA}\n"
                              "cada pixel é comparado com ela", fontsize=8)
        eixos[i, 1].axis("off")

        # Coluna 3: a máscara
        eixos[i, 2].imshow(mascara, cmap="gray", vmin=0, vmax=255)
        eixos[i, 2].set_title(f"máscara adaptativa: mais escuro que a média por {DIFERENCA_MINIMA:g} tons\n"
                              f"{marcada:.1f}% da foto marcada", fontsize=8)
        eixos[i, 2].axis("off")

        # Coluna 4: o recorte ampliado
        linha_recorte, coluna_recorte = achar_recorte(foto, gabarito)
        recorte = recorte_com_mascara(suavizada, marcados, gabarito, linha_recorte, coluna_recorte)
        eixos[i, 3].imshow(recorte, interpolation="nearest")
        eixos[i, 3].set_title("recorte ampliado: máscara em vermelho\ngabarito em verde", fontsize=8)
        eixos[i, 3].axis("off")

    fig.suptitle("Etapa 4, passo 2 — Limiarização adaptativa: a média dos vizinhos, "
                 "a máscara e o recorte", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    salvar_figura(fig, PASTA_IMAGENS / "etapa4_passo2_adaptativa.png")
    salvar_tabela(PASTA_TABELAS / "etapa4_passo2_adaptativa.csv", COLUNAS_DA_ADAPTATIVA, linhas)


# As medidas de cada máscara, feitas antes e depois da limpeza
MEDIDAS_DO_PASSO3 = ["da_foto_marcada", "regioes", "area_da_maior_regiao", "poro_marcado",
                     "area_da_regiao_do_poro", "da_regiao_do_poro_que_e_poro"]

# As medidas repetidas com os outros lados do quadrado
MEDIDAS_COM_OUTROS_LADOS = ["regioes", "poro_marcado", "area_da_regiao_do_poro"]

COLUNAS_DO_PASSO3 = (["foto", "classe"]
                     + [f"{medida}_antes" for medida in MEDIDAS_DO_PASSO3]
                     + [f"{medida}_depois" for medida in MEDIDAS_DO_PASSO3]
                     + [f"{medida}_com_lado_{lado}" for lado in OUTROS_LADOS
                        for medida in MEDIDAS_COM_OUTROS_LADOS])


def passo3_limpar_e_numerar():
    """Mostra a máscara antes e depois da abertura e as regiões numeradas."""
    exemplos = escolher_exemplos()
    linhas = []
    fig, eixos = plt.subplots(len(exemplos), 4, figsize=(14, 2.9 * len(exemplos)))

    for i, item in enumerate(exemplos):
        foto = abrir_tons_de_cinza(RAIZ / item["foto"])
        gabarito = abrir_tons_de_cinza(RAIZ / item["gabarito"])
        classe = item["classe"]
        nome = Path(item["foto"]).name
        tem_poro = gabarito.max() > 0

        # A máscara é a do passo 2. A limpeza é a abertura com o quadrado.
        _, suavizada = pre_processar(foto)
        antes = segmentar_adaptativa(suavizada)
        depois = limpar_mascara(antes)

        # A linha da tabela: as medidas antes, depois e com os outros lados
        valores = {"foto": item["foto"], "classe": classe}
        for sufixo, mascara in (("antes", antes), ("depois", depois)):
            for medida, valor in medir_mascara(mascara, gabarito).items():
                valores[f"{medida}_{sufixo}"] = valor
        for lado in OUTROS_LADOS:
            medido = medir_mascara(limpar_mascara(antes, lado), gabarito)
            for medida in MEDIDAS_COM_OUTROS_LADOS:
                valores[f"{medida}_com_lado_{lado}"] = medido[medida]
        linhas.append(valores)

        # A tela
        print(f"[{classe}] {nome}")
        print(f"  antes da limpeza: {valores['regioes_antes']} regiões, "
              f"{valores['da_foto_marcada_antes']:.2f}% da foto marcada")
        print(f"  depois da abertura com o quadrado de {LADO_DO_ELEMENTO} × {LADO_DO_ELEMENTO}: "
              f"{valores['regioes_depois']} regiões, {valores['da_foto_marcada_depois']:.2f}% da foto")
        if tem_poro:
            print(f"  poro marcado: {valores['poro_marcado_antes']:.2f}% antes, "
                  f"{valores['poro_marcado_depois']:.2f}% depois")
            if valores["area_da_regiao_do_poro_depois"] != "":
                print(f"  a região do poro tem {valores['area_da_regiao_do_poro_depois']} pixels; "
                      f"{valores['da_regiao_do_poro_que_e_poro_depois']:.1f}% deles são do gabarito")
        for lado in OUTROS_LADOS:
            texto = f"  quadrado de {lado} × {lado}: {valores[f'regioes_com_lado_{lado}']} regiões"
            if tem_poro:
                texto += f", poro marcado {valores[f'poro_marcado_com_lado_{lado}']:.2f}%"
            print(texto)

        # Coluna 1: a máscara do passo 2, antes da limpeza
        eixos[i, 0].imshow(antes, cmap="gray", vmin=0, vmax=255)
        eixos[i, 0].set_title(f"{nome} ({classe}): máscara antes da limpeza\n"
                              f"{valores['regioes_antes']} regiões", fontsize=8)
        eixos[i, 0].axis("off")

        # Coluna 2: a máscara depois da abertura
        eixos[i, 1].imshow(depois, cmap="gray", vmin=0, vmax=255)
        eixos[i, 1].set_title(f"depois da abertura com o quadrado de {LADO_DO_ELEMENTO} × {LADO_DO_ELEMENTO}\n"
                              f"{valores['regioes_depois']} regiões", fontsize=8)
        eixos[i, 1].axis("off")

        # Coluna 3: as regiões numeradas, pintadas sobre a foto. O número só
        # vai nas regiões grandes; as pequenas ficam só com a cor.
        quantidade, rotulos = numerar_regioes(depois)
        pintura, centros = pintar_regioes(suavizada, rotulos)
        eixos[i, 2].imshow(pintura, interpolation="nearest")
        numeradas = 0
        for linha_c, coluna_c, numero, area in centros:
            if area >= AREA_MINIMA_PARA_NUMERAR:
                eixos[i, 2].text(coluna_c, linha_c, str(numero), color="yellow", fontsize=6,
                                 fontweight="bold", ha="center", va="center",
                                 path_effects=[patheffects.withStroke(linewidth=1.5, foreground="black")])
                numeradas += 1
        eixos[i, 2].set_title("as regiões numeradas, sobre a foto\n"
                              f"{numeradas} de {quantidade} regiões têm {AREA_MINIMA_PARA_NUMERAR} pixels ou mais",
                              fontsize=8)
        eixos[i, 2].axis("off")

        # Coluna 4: o recorte ampliado, antes e depois da limpeza
        linha_recorte, coluna_recorte = achar_recorte_da_maior_regiao(foto, gabarito, antes > 0)
        recorte = recorte_antes_e_depois(suavizada, antes > 0, depois > 0, gabarito,
                                         linha_recorte, coluna_recorte)
        eixos[i, 3].imshow(recorte, interpolation="nearest")
        titulo = "recorte ampliado: antes | depois da limpeza\ngabarito em verde"
        if tem_poro:
            titulo = ("recorte ampliado: antes | depois da limpeza\n"
                      f"poro marcado: {valores['poro_marcado_antes']:.1f}% | "
                      f"{valores['poro_marcado_depois']:.1f}%")
        eixos[i, 3].set_title(titulo, fontsize=8)
        eixos[i, 3].axis("off")

    fig.suptitle("Etapa 4, passo 3 — Limpeza da máscara: a abertura morfológica "
                 "e as regiões numeradas", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    salvar_figura(fig, PASTA_IMAGENS / "etapa4_passo3_abertura_e_regioes.png")
    salvar_tabela(PASTA_TABELAS / "etapa4_passo3_abertura_e_regioes.csv", COLUNAS_DO_PASSO3, linhas)


# ---------- Configuração do passo 4 ----------

CORES_DAS_CLASSES = {"normal": "tab:blue", "poro": "tab:red"}

# A largura de cada faixa do histograma de regiões por foto
LARGURA_DA_FAIXA_DE_REGIOES = 10

# Só para o resumo na tela: a partir de que porcentagem do poro marcado o poro
# conta como bem encontrado, e abaixo de que porcentagem ele conta como perdido.
# Não são números do sistema: são marcas para ler a tabela.
PORO_BEM_MARCADO = 80.0
PORO_PERDIDO = 50.0

COLUNAS_DO_RESULTADO = (["foto", "classe", "sessao", "altura", "largura"]
                        + MEDIDAS_DO_PASSO3
                        + [COLUNA_DAS_REGIOES_GRANDES, "pixels_do_poro_no_gabarito",
                           "lugar_da_regiao_do_poro"])


def medir_em_todas_as_fotos_de_calibracao():
    """Mede a Etapa 4 em todas as fotos de calibração e devolve a tabela."""
    itens = ler_lista("calibracao")
    linhas = []

    for i, item in enumerate(itens):
        foto = abrir_tons_de_cinza(RAIZ / item["foto"])
        gabarito = abrir_tons_de_cinza(RAIZ / item["gabarito"])
        valores = {
            "foto": item["foto"],
            "classe": item["classe"],
            "sessao": item["sessao"],
            "altura": foto.shape[0],
            "largura": foto.shape[1],
        }
        valores.update(medir_a_segmentacao(foto, gabarito))
        linhas.append(valores)

        # Mostra o andamento, porque são muitas fotos
        if (i + 1) % 100 == 0:
            print(f"  medidas: {i + 1} de {len(itens)} fotos")

    return linhas


def fotos_da_classe(linhas, classe, sessao=None):
    """As fotos de uma classe. Se receber uma sessão, devolve só as fotos dela."""
    return [linha for linha in linhas
            if linha["classe"] == classe and (sessao is None or linha["sessao"] == sessao)]


def mostrar_resumo(linhas):
    """Resumo da tabela: como ficou o poro nas fotos com poro, e quantas regiões
    grandes cada foto tem, por classe e por sessão."""
    com_poro = fotos_da_classe(linhas, "poro")
    marcados = [linha["poro_marcado"] for linha in com_poro]
    lugares = [linha["lugar_da_regiao_do_poro"] for linha in com_poro]
    do_gabarito = [linha["da_regiao_do_poro_que_e_poro"] for linha in com_poro
                   if linha["da_regiao_do_poro_que_e_poro"] != ""]

    print(f"Resumo das {len(linhas)} fotos de calibracao")
    print(f"  nas {len(com_poro)} fotos com poro, depois da limpeza com o quadrado de "
          f"{LADO_DO_ELEMENTO} × {LADO_DO_ELEMENTO}:")
    print(f"    poro marcado, em % do gabarito: minimo {min(marcados):.2f}"
          f" | mediana {np.median(marcados):.2f} | media {np.mean(marcados):.2f}"
          f" | maximo {max(marcados):.2f}")
    print(f"    fotos com {PORO_BEM_MARCADO:g}% ou mais do poro marcado: "
          f"{sum(marcado >= PORO_BEM_MARCADO for marcado in marcados)} de {len(com_poro)}")
    print(f"    fotos com menos de {PORO_PERDIDO:g}% do poro marcado: "
          f"{sum(marcado < PORO_PERDIDO for marcado in marcados)} de {len(com_poro)}")
    print(f"    a região do poro é a maior da foto em {lugares.count(1)} de {len(com_poro)} fotos"
          f" e está entre as 3 maiores em "
          f"{sum(lugar in (1, 2, 3) for lugar in lugares)} de {len(com_poro)}")
    print(f"    fotos em que o poro sumiu da máscara: {lugares.count(0)} de {len(com_poro)}")
    if do_gabarito:
        print(f"    da região do poro que é do gabarito, em %: minimo {min(do_gabarito):.1f}"
              f" | mediana {np.median(do_gabarito):.1f} | maximo {max(do_gabarito):.1f}")

    print(f"  regiões com {AREA_MINIMA_PARA_NUMERAR} pixels ou mais, por foto:")
    for classe in CORES_DAS_CLASSES:
        quantidades = [linha[COLUNA_DAS_REGIOES_GRANDES] for linha in fotos_da_classe(linhas, classe)]
        print(f"    {classe} ({len(quantidades)} fotos): media {np.mean(quantidades):.1f}"
              f" | mediana {np.median(quantidades):.0f} | minimo {min(quantidades)}"
              f" | maximo {max(quantidades)}")
    print("  mediana por sessao:")
    for sessao in sorted({linha["sessao"] for linha in linhas}):
        for classe in CORES_DAS_CLASSES:
            quantidades = [linha[COLUNA_DAS_REGIOES_GRANDES]
                           for linha in fotos_da_classe(linhas, classe, sessao)]
            print(f"    {sessao} | {classe} ({len(quantidades)} fotos): "
                  f"mediana {np.median(quantidades):.0f}")


def passo4_resultado():
    """Mede a Etapa 4 em todas as fotos de calibração."""
    print("Medindo a Etapa 4 em todas as fotos de calibracao...")
    linhas = medir_em_todas_as_fotos_de_calibracao()

    print()
    mostrar_resumo(linhas)
    salvar_tabela(PASTA_TABELAS / "etapa4_medida_em_todas_as_fotos_de_calibracao.csv",
                  COLUNAS_DO_RESULTADO, linhas)

    com_poro = fotos_da_classe(linhas, "poro")
    fig, eixos = plt.subplots(1, 3, figsize=(16, 4.8))

    # Painel 1: quanto do poro ficou marcado, em cada foto com poro
    marcados = [linha["poro_marcado"] for linha in com_poro]
    bem_marcadas = sum(marcado >= PORO_BEM_MARCADO for marcado in marcados)
    eixos[0].hist(marcados, bins=np.arange(0, 101, 10), color=CORES_DAS_CLASSES["poro"],
                  edgecolor="white")
    eixos[0].axvline(PORO_BEM_MARCADO, color="black", linestyle="--",
                     label=f"{PORO_BEM_MARCADO:g}% ou mais: {bem_marcadas} de {len(com_poro)} fotos")
    eixos[0].set_title(f"quanto do poro ficou marcado, em % do gabarito,\n"
                       f"nas {len(com_poro)} fotos com poro", fontsize=10)
    eixos[0].set_xlabel("poro marcado, em % do gabarito")
    eixos[0].set_ylabel("fotos")
    eixos[0].set_xlim(0, 100)
    eixos[0].legend(fontsize=8)

    # Painel 2: o lugar da região do poro entre as regiões da foto
    lugares = [linha["lugar_da_regiao_do_poro"] for linha in com_poro]
    contagens = [lugares.count(1), lugares.count(2), lugares.count(3),
                 sum(1 for lugar in lugares if lugar >= 4), lugares.count(0)]
    nomes = ["1ª\n(a maior)", "2ª", "3ª", "4ª ou mais", "o poro\nsumiu"]
    eixos[1].bar(nomes, contagens, color=CORES_DAS_CLASSES["poro"], edgecolor="white")
    for posicao, contagem in enumerate(contagens):
        eixos[1].text(posicao, contagem, str(contagem), ha="center", va="bottom")
    eixos[1].set_title(f"o lugar da região do poro entre as regiões da foto,\n"
                       f"nas {len(com_poro)} fotos com poro", fontsize=10)
    eixos[1].set_ylabel("fotos")

    # Painel 3: quantas regiões grandes cada foto tem. Em porcentagem das fotos
    # da classe, porque as classes têm tamanhos diferentes. O eixo vai até onde
    # chegam 99% das fotos; as fotos com mais regiões entram na última faixa.
    todas = [linha[COLUNA_DAS_REGIOES_GRANDES] for linha in linhas]
    teto = max(LARGURA_DA_FAIXA_DE_REGIOES,
               float(np.ceil(np.percentile(todas, 99) / LARGURA_DA_FAIXA_DE_REGIOES)
                     * LARGURA_DA_FAIXA_DE_REGIOES))
    faixas = np.arange(0, teto + LARGURA_DA_FAIXA_DE_REGIOES, LARGURA_DA_FAIXA_DE_REGIOES)
    meios = faixas[:-1] + LARGURA_DA_FAIXA_DE_REGIOES / 2
    for classe, cor in CORES_DAS_CLASSES.items():
        quantidades = [linha[COLUNA_DAS_REGIOES_GRANDES] for linha in fotos_da_classe(linhas, classe)]
        por_faixa, _ = np.histogram(np.minimum(quantidades, teto), bins=faixas)
        eixos[2].plot(meios, 100.0 * por_faixa / len(quantidades), color=cor, marker="o",
                      markersize=4, label=f"{classe}: {len(quantidades)} fotos, "
                      f"mediana {np.median(quantidades):.0f}")
    acima_do_teto = sum(1 for quantidade in todas if quantidade > teto)
    eixos[2].set_title(f"regiões com {AREA_MINIMA_PARA_NUMERAR} pixels ou mais em cada foto,\n"
                       f"nas {len(linhas)} fotos de calibração", fontsize=10)
    eixos[2].set_xlabel(f"regiões com {AREA_MINIMA_PARA_NUMERAR} pixels ou mais, por foto")
    eixos[2].set_ylabel("% das fotos da classe")
    eixos[2].set_xlim(0, teto)
    eixos[2].grid(alpha=0.3)
    eixos[2].legend(fontsize=8)

    fig.suptitle(f"Etapa 4, passo 4 — A segmentação nas {len(linhas)} fotos de calibração: "
                 "limiarização adaptativa e abertura com quadrado de "
                 f"{LADO_DO_ELEMENTO} × {LADO_DO_ELEMENTO}", fontsize=12)
    # A nota sobre o eixo do painel da direita vai numa linha menor, embaixo do
    # título geral. Dentro do título do painel ela saía cortada na beirada da figura.
    fig.text(0.5, 0.90, f"No painel da direita, o eixo vai até onde chegam 99% das fotos: "
             f"{acima_do_teto} fotos com mais regiões entram na última faixa.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    salvar_figura(fig, PASTA_IMAGENS / "etapa4_passo4_segmentacao_em_todas_as_fotos.png")


# ======================================================================
# PROGRAMA PRINCIPAL
# ======================================================================

def main():
    rodar_passos([
        ("Etapa 4, passo 1: ver o Otsu", passo1_ver_o_otsu),
        ("Etapa 4, passo 2: limiarização adaptativa", passo2_limiarizacao_adaptativa),
        ("Etapa 4, passo 3: limpar a máscara e numerar as regiões", passo3_limpar_e_numerar),
        ("Etapa 4, passo 4: resultado em todas as fotos de calibração", passo4_resultado),
    ])


if __name__ == "__main__":
    main()
