"""
Etapa 5 — Extração de características.

Medir cada região suspeita que a Etapa 4 separou: transformar cada região em
números que a descrevem. As medidas usam a foto já arrumada pela Etapa 1 e as
técnicas das etapas anteriores: a segmentação da Etapa 4, o Sobel da Etapa 2 e
a FFT da Etapa 3.

Os passos deste arquivo:
1. medir as regiões das seis fotos de exemplo;
2. o resultado da etapa em todas as fotos de calibração.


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
    abrir_tons_de_cinza, escolher_exemplos, ler_lista,
    salvar_tabela, salvar_figura, rodar_passos,
)
from etapa1 import pre_processar
from etapa2 import detectar_bordas, CORTE_DE_BORDA
from etapa3 import repeticoes_da_foto, energia_alta, PERIODO_DE_CORTE
from etapa4 import (
    segmentar, numerar_regioes, pintar_regioes, tons_inteiros,
    AREA_MINIMA_PARA_NUMERAR,
)

# ---------- Configuração da Etapa 5 ----------

# A menor área, em pixels, para uma região ser medida. Regiões menores são
# pontinho demais para serem poro: o poro menor dos gabaritos de calibração
# tem 30 pixels. É o mesmo limite que a Etapa 4 usou para numerar as regiões.
AREA_MINIMA_DO_SUSPEITO = AREA_MINIMA_PARA_NUMERAR

# Contraste: até que distância da região, em pixels, vai a casca de superfície
# com a qual ela é comparada. O poro tem uns 10 a 20 pixels de largura, e uma
# casca de 10 pixels em volta dele já é a superfície ao redor. É um chute
# inicial; o passo 1 mostra se serve.
RAIO_DA_VIZINHANCA = 10

# Bordas: a faixa em volta da região, em pixels, em que as bordas são contadas.
# O contorno do poro fica em cima da beirada da região; dois pixels para dentro
# e para fora já o pegam. É um chute inicial.
FAIXA_DAS_BORDAS = 2

# Frequência: o lado da janela quadrada, em pixels, em volta do centro da
# região, em que a energia em alta frequência é medida. É um chute inicial.
LADO_DA_JANELA_DA_FFT = 64


# ======================================================================
# AS TÉCNICAS DA ETAPA 5
# ======================================================================

def janela_em_volta(suavizada, da_regiao, lado=LADO_DA_JANELA_DA_FFT):
    """Um recorte quadrado de `lado` × `lado` da foto, com o centro da região
    no meio dele. Quando isso sairia da foto, a janela desloca para caber."""
    altura, largura = suavizada.shape
    linhas, colunas = np.nonzero(da_regiao)
    topo = int(np.clip(round(float(linhas.mean())) - lado // 2, 0, altura - lado))
    esquerda = int(np.clip(round(float(colunas.mean())) - lado // 2, 0, largura - lado))
    return suavizada[topo:topo + lado, esquerda:esquerda + lado]


def medir_as_regioes(mascara, suavizada):
    """Mede cada região suspeita da máscara da Etapa 4, sobre a foto já
    arrumada pela Etapa 1.

    Recebe a máscara limpa, que é o resultado de `segmentar`. Não usa o
    gabarito: estas são as medidas do sistema, as únicas que as regras da
    Etapa 6 usam. Devolve uma lista de medidas, uma para cada região que tem
    pelo menos `AREA_MINIMA_DO_SUSPEITO` pixels, na ordem dos números da
    Etapa 4.
    """
    marcados = mascara > 0
    quantidade, rotulos = numerar_regioes(mascara)
    bordas = detectar_bordas(suavizada)
    pixels_de_borda = bordas > CORTE_DE_BORDA
    energia_da_foto = float(energia_alta(repeticoes_da_foto(suavizada, com_janela=True),
                                         PERIODO_DE_CORTE))
    altura_foto, largura_foto = suavizada.shape

    elemento_da_vizinhanca = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * RAIO_DA_VIZINHANCA + 1, 2 * RAIO_DA_VIZINHANCA + 1))
    elemento_das_bordas = np.ones((2 * FAIXA_DAS_BORDAS + 1, 2 * FAIXA_DAS_BORDAS + 1), np.uint8)

    medidas = []
    for numero in range(1, quantidade + 1):
        da_regiao = rotulos == numero
        area = int(da_regiao.sum())
        if area < AREA_MINIMA_DO_SUSPEITO:
            continue

        # Tamanho: a área e o retângulo que envolve a região
        linhas, colunas = np.nonzero(da_regiao)
        altura = int(linhas.max() - linhas.min() + 1)
        largura = int(colunas.max() - colunas.min() + 1)

        # Formato: o perímetro é o comprimento do contorno da região (OpenCV)
        contornos, _ = cv2.findContours(da_regiao.astype(np.uint8), cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_NONE)
        perimetro = float(cv2.arcLength(max(contornos, key=cv2.contourArea), True))

        # Intensidade: o tom da região e o tom da casca em volta dela. A casca
        # não inclui os pixels de outras regiões marcadas.
        tons = suavizada[da_regiao]
        vizinhanca = (cv2.dilate(da_regiao.astype(np.uint8), elemento_da_vizinhanca) > 0) & ~marcados

        # Bordas: a região com uma faixa em volta, para o contorno entrar
        faixa = cv2.dilate(da_regiao.astype(np.uint8), elemento_das_bordas) > 0

        # Frequência: a energia em alta frequência da janela em volta da região
        janela = janela_em_volta(suavizada, da_regiao)
        energia_local = float(energia_alta(repeticoes_da_foto(janela, com_janela=True),
                                           PERIODO_DE_CORTE))

        medidas.append({
            "regiao": numero,
            "area": area,
            "area_da_foto": round(100.0 * area / (altura_foto * largura_foto), 3),
            "largura": largura,
            "altura": altura,
            "razao_de_aspecto": round(max(largura, altura) / min(largura, altura), 2),
            "preenchimento": round(area / (largura * altura), 2),
            "circularidade": round(4.0 * np.pi * area / perimetro ** 2, 2),
            "tom_medio": round(float(tons.mean()), 1),
            "desvio_padrao": round(float(tons.std()), 1),
            "contraste": (round(float(suavizada[vizinhanca].mean() - tons.mean()), 1)
                          if vizinhanca.any() else ""),
            "densidade_de_bordas": round(100.0 * pixels_de_borda[faixa].mean(), 1),
            "energia_alta_local": round(energia_local, 2),
            "energia_alta_da_foto": round(energia_da_foto, 2),
            "energia_alta_local_menos_a_da_foto": round(energia_local - energia_da_foto, 2),
        })

    # O lugar de cada região entre as medidas da foto: a maior é a número 1
    ordem = sorted(range(len(medidas)), key=lambda k: -medidas[k]["area"])
    for lugar, k in enumerate(ordem, start=1):
        medidas[k]["lugar_pela_area"] = lugar
    return medidas


def conferencia_das_regioes(mascara, gabarito):
    """As duas medidas de conferência de cada região: a porcentagem da região
    que está no gabarito e a porcentagem do poro que a região cobre.

    São as únicas medidas que usam o gabarito, e não fazem parte do sistema:
    servem só para calibrar (Etapa 6) e para avaliar (Etapa 7). As regras
    nunca as usam. Devolve um dicionário: o número da região -> as duas
    medidas.
    """
    _, rotulos = numerar_regioes(mascara)
    pixels_do_poro = gabarito > 0
    conferencia = {}
    for numero in range(1, int(rotulos.max()) + 1):
        da_regiao = rotulos == numero
        dentro = int(np.count_nonzero(da_regiao & pixels_do_poro))
        conferencia[numero] = {
            "da_regiao_no_gabarito": round(100.0 * dentro / da_regiao.sum(), 1),
            "do_poro_coberto": (round(100.0 * np.count_nonzero(pixels_do_poro & da_regiao)
                                      / max(np.count_nonzero(pixels_do_poro), 1), 1)
                                if pixels_do_poro.any() else ""),
        }
    return conferencia


def recorte_da_regiao(suavizada, da_regiao, gabarito):
    """Um recorte da foto em volta de uma região. O lado começa em
    LADO_DO_RECORTE e cresce com a região. A região fica avermelhada e o
    contorno do gabarito fica verde."""
    altura_foto, largura_foto = suavizada.shape
    linhas, colunas = np.nonzero(da_regiao)
    lado = max(LADO_DO_RECORTE,
               int(1.25 * max(linhas.max() - linhas.min() + 1, colunas.max() - colunas.min() + 1)))
    lado_vertical, lado_horizontal = min(lado, altura_foto), min(lado, largura_foto)
    topo = int(np.clip(round(float(linhas.mean())) - lado_vertical // 2, 0, altura_foto - lado_vertical))
    esquerda = int(np.clip(round(float(colunas.mean())) - lado_horizontal // 2, 0,
                           largura_foto - lado_horizontal))
    pedaco = (slice(topo, topo + lado_vertical), slice(esquerda, esquerda + lado_horizontal))

    cinza = tons_inteiros(suavizada[pedaco])
    recorte = np.stack([cinza, cinza, cinza], axis=-1)
    dentro = da_regiao[pedaco]
    recorte[dentro] = (0.4 * recorte[dentro] + 0.6 * np.array([255, 0, 0])).astype(np.uint8)
    contornos, _ = cv2.findContours(gabarito[pedaco], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(recorte, contornos, -1, (0, 255, 0), 1)
    return recorte


# ======================================================================
# OS PASSOS DA ETAPA 5
# ======================================================================

COLUNAS_DAS_REGIOES = (["foto", "classe", "sessao", "regiao", "lugar_pela_area", "area",
                        "area_da_foto", "largura", "altura", "razao_de_aspecto", "preenchimento",
                        "circularidade", "tom_medio", "desvio_padrao", "contraste",
                        "densidade_de_bordas", "energia_alta_local", "energia_alta_da_foto",
                        "energia_alta_local_menos_a_da_foto", "da_regiao_no_gabarito",
                        "do_poro_coberto"])


def regioes_em_evidencia(medidas, tem_poro):
    """As duas regiões que a figura mostra: a região do poro, se a foto tem
    poro (se não tem, a maior da foto), e a maior das outras."""
    if not medidas:
        return None, None
    if tem_poro:
        principal = max(medidas, key=lambda medida: medida["do_poro_coberto"])
    else:
        principal = max(medidas, key=lambda medida: medida["area"])
    outras = [medida for medida in medidas if medida is not principal]
    segunda = max(outras, key=lambda medida: medida["area"]) if outras else None
    return principal, segunda


def titulo_da_regiao(medida, qual):
    """O título de um recorte: que região é e os números principais dela."""
    if medida["contraste"] == "":
        contraste = "sem vizinhança"
    else:
        contraste = f"{medida['contraste']:.1f} tons"
    return (f"{qual}: região {medida['regiao']}, {medida['area']} px, contraste {contraste}\n"
            f"bordas {medida['densidade_de_bordas']:.1f}% | circularidade {medida['circularidade']:.2f}"
            f" | razão de aspecto {medida['razao_de_aspecto']:.1f}")


def passo1_medir_as_regioes():
    """Mede as regiões suspeitas das seis fotos de exemplo e mostra os números
    das duas regiões mais importantes de cada foto."""
    exemplos = escolher_exemplos()
    linhas = []
    fig, eixos = plt.subplots(len(exemplos), 3, figsize=(13, 2.9 * len(exemplos)))

    for i, item in enumerate(exemplos):
        foto = abrir_tons_de_cinza(RAIZ / item["foto"])
        gabarito = abrir_tons_de_cinza(RAIZ / item["gabarito"])
        classe = item["classe"]
        nome = Path(item["foto"]).name
        tem_poro = gabarito.max() > 0

        # As regiões vêm da Etapa 4, sobre a foto já arrumada pela Etapa 1. As
        # medidas do sistema ficam separadas das de conferência, que usam o
        # gabarito. A conferência volta para dentro de cada ficha aqui, porque
        # a figura e a tabela usam os dois grupos de medidas lado a lado.
        _, suavizada = pre_processar(foto)
        mascara = segmentar(suavizada)
        _, rotulos = numerar_regioes(mascara)
        medidas = medir_as_regioes(mascara, suavizada)
        conferencia = conferencia_das_regioes(mascara, gabarito)
        for medida in medidas:
            medida.update(conferencia[medida["regiao"]])
        for medida in medidas:
            linhas.append({"foto": item["foto"], "classe": classe, "sessao": item["sessao"],
                           **medida})
        principal, segunda = regioes_em_evidencia(medidas, tem_poro)

        # A tela
        print(f"[{classe}] {nome}: {len(medidas)} regiões medidas")
        qual_da_principal = "o poro" if tem_poro else "a maior região"
        for medida, qual in ((principal, qual_da_principal), (segunda, "a maior das outras")):
            if medida is not None:
                print(f"  {qual}: região {medida['regiao']} | área {medida['area']} px"
                      f" | contraste {medida['contraste']} tons"
                      f" | bordas {medida['densidade_de_bordas']:.1f}%"
                      f" | circularidade {medida['circularidade']:.2f}"
                      f" | energia alta local {medida['energia_alta_local']:.2f}%"
                      f" (a da foto: {medida['energia_alta_da_foto']:.2f}%)")

        # Coluna 1: as regiões medidas, pintadas e com o número da Etapa 4. As
        # menores, que não são medidas, somem da pintura. Para isso as medidas
        # são renumeradas em sequência só no desenho.
        rotulos_medidos = np.zeros_like(rotulos)
        for novo, medida in enumerate(medidas, start=1):
            rotulos_medidos[rotulos == medida["regiao"]] = novo
        pintura, centros = pintar_regioes(suavizada, rotulos_medidos)
        eixos[i, 0].imshow(pintura, interpolation="nearest")
        for linha_c, coluna_c, novo, _area in centros:
            eixos[i, 0].text(coluna_c, linha_c, str(medidas[novo - 1]["regiao"]), color="yellow",
                             fontsize=6, fontweight="bold", ha="center", va="center",
                             path_effects=[patheffects.withStroke(linewidth=1.5, foreground="black")])
        eixos[i, 0].set_title(f"{nome} ({classe}): as {len(medidas)} regiões medidas\n"
                              f"as que têm {AREA_MINIMA_DO_SUSPEITO} pixels ou mais", fontsize=8)
        eixos[i, 0].axis("off")

        # Colunas 2 e 3: o recorte da região principal e o da maior das outras
        em_evidencia = ((1, principal, qual_da_principal),
                        (2, segunda, "a maior das outras"))
        for coluna_figura, medida, qual in em_evidencia:
            eixos[i, coluna_figura].axis("off")
            if medida is None:
                eixos[i, coluna_figura].set_title(f"{qual}: não há", fontsize=8)
                continue
            recorte = recorte_da_regiao(suavizada, rotulos == medida["regiao"], gabarito)
            eixos[i, coluna_figura].imshow(recorte, interpolation="nearest")
            eixos[i, coluna_figura].set_title(titulo_da_regiao(medida, qual), fontsize=8)

    fig.suptitle("Etapa 5, passo 1 — Extração de características: as regiões medidas "
                 "e os números de duas delas", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    salvar_figura(fig, PASTA_IMAGENS / "etapa5_passo1_medidas_das_regioes.png")
    salvar_tabela(PASTA_TABELAS / "etapa5_passo1_medidas_das_regioes.csv",
                  COLUNAS_DAS_REGIOES, linhas)


# ---------- Configuração do passo 2 ----------

# Só para a calibração: uma região conta como "o poro" quando pelo menos esta
# porcentagem dela está em cima do gabarito. O gabarito serve para conferir o
# resultado; as regras da Etapa 6 nunca usam esta marcação.
PORCENTAGEM_NO_GABARITO_PARA_SER_PORO = 50.0

# As medidas que ganham painel no passo 2, com o nome que vai na tela e na figura
NOMES_DAS_MEDIDAS = {
    "area": "área, em pixels",
    "razao_de_aspecto": "razão de aspecto",
    "preenchimento": "preenchimento do retângulo",
    "circularidade": "circularidade",
    "tom_medio": "tom médio da região",
    "desvio_padrao": "desvio padrão do tom",
    "contraste": "contraste, em tons",
    "densidade_de_bordas": "densidade de bordas, em %",
    "energia_alta_local": "energia em alta frequência local, em %",
    "energia_alta_local_menos_a_da_foto": "energia local menos a da foto, em pontos",
    "lugar_pela_area": "lugar pela área, entre as regiões da foto",
}
MEDIDAS_NOS_GRAFICOS = list(NOMES_DAS_MEDIDAS)

# A tabela do passo 2: o tamanho da foto, depois as medidas da região, e no fim
# a marcação de calibração que diz se a região é o poro
COLUNAS_DO_RESULTADO = (["foto", "classe", "sessao", "altura_foto", "largura_foto"]
                        + COLUNAS_DAS_REGIOES[3:] + ["e_o_poro"])


def medir_todas_as_regioes_de_calibracao():
    """Mede as regiões suspeitas de todas as fotos de calibração e devolve a
    tabela, com uma linha por região."""
    itens = ler_lista("calibracao")
    linhas = []

    for i, item in enumerate(itens):
        foto = abrir_tons_de_cinza(RAIZ / item["foto"])
        gabarito = abrir_tons_de_cinza(RAIZ / item["gabarito"])
        _, suavizada = pre_processar(foto)
        mascara = segmentar(suavizada)
        conferencia = conferencia_das_regioes(mascara, gabarito)
        for medida in medir_as_regioes(mascara, suavizada):
            conferida = conferencia[medida["regiao"]]
            linhas.append({
                "foto": item["foto"],
                "classe": item["classe"],
                "sessao": item["sessao"],
                "altura_foto": foto.shape[0],
                "largura_foto": foto.shape[1],
                **medida,
                **conferida,
                "e_o_poro": ("sim" if conferida["da_regiao_no_gabarito"] >= PORCENTAGEM_NO_GABARITO_PARA_SER_PORO
                             else "nao"),
            })

        # Mostra o andamento, porque são muitas fotos
        if (i + 1) % 50 == 0:
            print(f"  medidas: {i + 1} de {len(itens)} fotos")

    return linhas


def regioes_que(linhas, e_o_poro):
    """As regiões que são o poro ('sim') ou as que não são ('nao')."""
    return [linha for linha in linhas if linha["e_o_poro"] == e_o_poro]


def mostrar_resumo(linhas, total_de_fotos):
    """Resumo da tabela: quantas regiões há, em quantas fotos o poro apareceu,
    e a mediana de cada medida nas regiões que são o poro e nas outras."""
    poro = regioes_que(linhas, "sim")
    outras = regioes_que(linhas, "nao")
    fotos_com_poro = {linha["foto"] for linha in linhas if linha["classe"] == "poro"}
    fotos_com_o_poro = {linha["foto"] for linha in poro}

    print(f"Resumo das regiões medidas nas fotos de calibracao")
    print(f"  fotos: {total_de_fotos} | com alguma região medida: {len({linha['foto'] for linha in linhas})}")
    print(f"  regiões medidas: {len(linhas)} | que são o poro: {len(poro)} | que não são: {len(outras)}")
    print(f"  das {len(fotos_com_poro)} fotos com poro que têm alguma região medida,"
          f" {len(fotos_com_o_poro)} têm uma região que é o poro e"
          f" {len(fotos_com_poro - fotos_com_o_poro)} não têm")
    print(f"  {'medida':<36}{'mediana do poro':>16}{'mediana das outras':>20}")
    for medida in MEDIDAS_NOS_GRAFICOS:
        print(f"  {NOMES_DAS_MEDIDAS[medida]:<36}"
              f"{np.median([linha[medida] for linha in poro]):>16.2f}"
              f"{np.median([linha[medida] for linha in outras]):>20.2f}")


def passo2_resultado():
    """Mede as regiões de todas as fotos de calibração e compara, medida por
    medida, as regiões que são o poro com as outras."""
    print("Medindo as regiões de todas as fotos de calibracao...")
    total_de_fotos = len(ler_lista("calibracao"))
    linhas = medir_todas_as_regioes_de_calibracao()

    print()
    mostrar_resumo(linhas, total_de_fotos)
    salvar_tabela(PASTA_TABELAS / "etapa5_medida_em_todas_as_fotos_de_calibracao.csv",
                  COLUNAS_DO_RESULTADO, linhas)

    # Os dois grupos: as regiões que não são o poro (azul) e as que são (vermelho).
    # As que não são são milhares e vão primeiro; as que são são poucas e vão
    # por cima, para ficarem visíveis.
    poro, outras = regioes_que(linhas, "sim"), regioes_que(linhas, "nao")
    grupos = [("as outras regiões", outras, "tab:blue"), ("o poro", poro, "tab:red")]
    fig, eixos = plt.subplots(3, 4, figsize=(17, 11))

    # Um painel para cada medida. Em porcentagem do grupo, porque os grupos têm
    # tamanhos muito diferentes. O eixo vai do 1% ao 99% das regiões, para umas
    # poucas regiões muito diferentes não apertarem o resto.
    paineis = list(eixos.ravel())
    for eixo, medida in zip(paineis[:len(MEDIDAS_NOS_GRAFICOS)], MEDIDAS_NOS_GRAFICOS):
        todas = [linha[medida] for linha in linhas]
        chao = float(np.floor(np.percentile(todas, 1)))
        teto = float(np.ceil(np.percentile(todas, 99)))
        if teto <= chao:
            teto = chao + 1.0
        faixas = np.linspace(chao, teto, 26)
        meios = faixas[:-1] + (teto - chao) / 50
        for nome, grupo, cor in grupos:
            valores = [linha[medida] for linha in grupo]
            contagens, _ = np.histogram(np.clip(valores, chao, teto), bins=faixas)
            eixo.plot(meios, 100.0 * contagens / len(grupo), color=cor, marker="o", markersize=3,
                      label=f"{nome}: {len(grupo)} regiões, mediana {np.median(valores):.2f}")
        fora = sum(1 for valor in todas if valor < chao or valor > teto)
        eixo.set_title(f"{NOMES_DAS_MEDIDAS[medida]}\n"
                       f"eixo de {chao:g} a {teto:g}; {fora} regiões fora disso entram nas pontas",
                       fontsize=9)
        eixo.set_ylabel("% das regiões do grupo")
        eixo.grid(alpha=0.3)
        eixo.legend(fontsize=7)

    # O painel que sobra: a mediana de cada medida nos dois grupos
    resumo = paineis[len(MEDIDAS_NOS_GRAFICOS)]
    resumo.axis("off")
    texto = [f"{'medida':<24}{'poro':>8}{'outras':>8}"]
    for medida in MEDIDAS_NOS_GRAFICOS:
        texto.append(f"{NOMES_DAS_MEDIDAS[medida]:<24}"
                     f"{np.median([linha[medida] for linha in poro]):>8.2f}"
                     f"{np.median([linha[medida] for linha in outras]):>8.2f}")
    resumo.text(0.0, 1.0, "\n".join(texto), family="monospace", fontsize=8, va="top")
    resumo.set_title(f"mediana de cada medida\n{len(linhas)} regiões: {len(poro)} são o poro e "
                     f"{len(outras)} não são", fontsize=9)

    fig.suptitle(f"Etapa 5, passo 2 — As medidas das regiões nas {total_de_fotos} fotos de calibração: "
                 "regiões que são o poro × as outras", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    salvar_figura(fig, PASTA_IMAGENS / "etapa5_passo2_medidas_em_todas_as_fotos.png")


# ======================================================================
# PROGRAMA PRINCIPAL
# ======================================================================

def main():
    rodar_passos([
        ("Etapa 5, passo 1: medir as regiões das fotos de exemplo", passo1_medir_as_regioes),
        ("Etapa 5, passo 2: resultado em todas as fotos de calibração", passo2_resultado),
    ])


if __name__ == "__main__":
    main()
