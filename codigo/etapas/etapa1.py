"""
Etapa 1 — Pré-processamento.

Arrumar a foto antes de analisar. São duas técnicas, na ordem em que a foto
passa por elas:
1. correção da iluminação: dividir a foto por uma versão bem borrada dela,
   que guarda só a luz (a divisão é escrita por nós em numpy);
2. filtro Gaussiano com borrão pequeno, para tirar o ruído fino, a "areia"
   (do OpenCV).

Os passos deste arquivo:
1. medir a luz antes de consertar;
2. corrigir a iluminação;
3. tirar a areia;
4. o resultado da etapa em todas as fotos de calibração.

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
    abrir_tons_de_cinza, escolher_exemplos, ler_lista,
    medir_clareza, maior_diferenca, texto_da_medida, rugosidade,
    achar_recorte, salvar_tabela, salvar_figura, rodar_passos,
)

# ---------- Configuração da Etapa 1 ----------

PORCENTAGEM_DO_BORRAO = 0.10   # borrão grande (deixa só a luz): 10% do menor lado da foto
SIGMA_RUIDO = 1.0              # borrão pequeno (tira a areia)


# ======================================================================
# AS TÉCNICAS DA ETAPA 1
# ======================================================================

def sigma_da_luz(foto):
    """Tamanho do borrão grande: uma porcentagem do menor lado da foto.
    É proporcional porque as fotos têm tamanhos diferentes."""
    return round(PORCENTAGEM_DO_BORRAO * min(foto.shape), 1)


def corrigir_iluminacao(foto, sigma):
    """Correção da iluminação: divide a foto por uma versão bem borrada dela,
    que guarda só a luz. Devolve essa versão borrada e a foto corrigida."""
    # O filtro Gaussiano (OpenCV) com borrão grande apaga os detalhes e deixa só a luz
    luz = cv2.GaussianBlur(foto.astype(np.float32), (0, 0), sigma)
    # Cada pixel é comparado com a luz do lugar onde ele está.
    # Multiplicar pela média devolve a foto ao nível de claridade que ela tinha.
    corrigida = foto / np.maximum(luz, 1.0) * foto.mean()
    return luz, np.clip(corrigida, 0, 255).astype(np.float32)


def pre_processar(foto):
    """Aplica a Etapa 1 inteira.

    Recebe a foto original e devolve duas: a foto com a luz corrigida e a
    foto corrigida e suavizada.
    """
    _, corrigida = corrigir_iluminacao(foto, sigma_da_luz(foto))
    # O filtro Gaussiano (OpenCV) com borrão pequeno tira a areia
    suavizada = cv2.GaussianBlur(corrigida, (0, 0), SIGMA_RUIDO)
    return corrigida, suavizada


# ======================================================================
# OS PASSOS DA ETAPA 1
# ======================================================================

def passo1_medir_a_luz_antes():
    """Mostra as fotos de exemplo com o histograma e mede a claridade das metades."""
    exemplos = escolher_exemplos()
    fig, eixos = plt.subplots(len(exemplos), 2, figsize=(9, 2.6 * len(exemplos)))

    for i, item in enumerate(exemplos):
        foto = abrir_tons_de_cinza(RAIZ / item["foto"])
        classe = item["classe"]
        nome = Path(item["foto"]).name

        # Medida da luz: claridade média de cada metade
        clareza = medir_clareza(foto)
        print(f"[{classe}] {nome}")
        print(f"  {texto_da_medida(clareza)}")

        # Histograma: quantos pixels têm cada tom, de 0 a 255
        contagens = np.bincount(foto.ravel(), minlength=256)

        eixos[i, 0].imshow(foto, cmap="gray", vmin=0, vmax=255)
        eixos[i, 0].set_title(f"{nome} ({classe})\n{texto_da_medida(clareza)}", fontsize=8)
        eixos[i, 0].axis("off")

        eixos[i, 1].plot(contagens)
        eixos[i, 1].set_title("histograma", fontsize=9)
        eixos[i, 1].set_xlabel("tom (0 = preto, 255 = branco)")
        eixos[i, 1].set_ylabel("pixels")

    fig.suptitle("Etapa 1, passo 1 — Medida do ANTES: a luz desigual nas fotos, "
                 "antes de qualquer correção", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    salvar_figura(fig, PASTA_IMAGENS / "etapa1_passo1_fotos_e_histogramas.png")


COLUNAS_DA_LUZ = ["foto", "classe", "sigma",
                  "antes_esquerda", "antes_direita", "antes_cima", "antes_baixo",
                  "depois_esquerda", "depois_direita", "depois_cima", "depois_baixo"]


def passo2_corrigir_a_iluminacao():
    """Corrige a luz das fotos de exemplo e repete a medida do passo 1."""
    exemplos = escolher_exemplos()
    linhas = []
    fig, eixos = plt.subplots(len(exemplos), 3, figsize=(11, 3.0 * len(exemplos)))

    for i, item in enumerate(exemplos):
        foto = abrir_tons_de_cinza(RAIZ / item["foto"])
        classe = item["classe"]
        nome = Path(item["foto"]).name

        sigma = sigma_da_luz(foto)
        luz, corrigida = corrigir_iluminacao(foto, sigma)
        antes = medir_clareza(foto)
        depois = medir_clareza(corrigida)

        print(f"[{classe}] {nome}  (sigma = {sigma})")
        print(f"  ANTES:  {texto_da_medida(antes)}")
        print(f"  DEPOIS: {texto_da_medida(depois)}")
        print(f"  maior diferenca entre metades: antes {maior_diferenca(antes):.1f}"
              f" -> depois {maior_diferenca(depois):.1f}")

        # A linha da tabela
        linhas.append({
            "foto": item["foto"], "classe": classe, "sigma": sigma,
            "antes_esquerda": round(antes["esquerda"], 1),
            "antes_direita": round(antes["direita"], 1),
            "antes_cima": round(antes["cima"], 1),
            "antes_baixo": round(antes["baixo"], 1),
            "depois_esquerda": round(depois["esquerda"], 1),
            "depois_direita": round(depois["direita"], 1),
            "depois_cima": round(depois["cima"], 1),
            "depois_baixo": round(depois["baixo"], 1),
        })

        # As três imagens da linha: a foto, a luz e a foto corrigida
        imagens = [foto, luz, corrigida]
        titulos = [f"{nome} ({classe})\nANTES:  {texto_da_medida(antes)}",
                   f"a luz: a foto muito borrada (sigma = {sigma})",
                   f"DEPOIS: {texto_da_medida(depois)}"]
        for coluna in range(3):
            eixos[i, coluna].imshow(imagens[coluna], cmap="gray", vmin=0, vmax=255)
            eixos[i, coluna].set_title(titulos[coluna], fontsize=8)
            eixos[i, coluna].axis("off")

    fig.suptitle("Etapa 1, passo 2 — Correção da iluminação: a foto, a luz e a foto corrigida",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    salvar_figura(fig, PASTA_IMAGENS / "etapa1_passo2_correcao_da_iluminacao.png")
    salvar_tabela(PASTA_TABELAS / "etapa1_passo2_medida_da_luz.csv", COLUNAS_DA_LUZ, linhas)


COLUNAS_DA_RUGOSIDADE = ["foto", "classe", "rugosidade_antes", "rugosidade_depois",
                         "tom_do_poro_antes", "tom_do_poro_depois"]


def passo3_tirar_a_areia():
    """Aplica o filtro com borrão pequeno e mostra um recorte, antes e depois."""
    exemplos = escolher_exemplos()
    linhas = []
    fig, eixos = plt.subplots(len(exemplos), 3, figsize=(10, 2.9 * len(exemplos)))

    for i, item in enumerate(exemplos):
        foto = abrir_tons_de_cinza(RAIZ / item["foto"])
        gabarito = abrir_tons_de_cinza(RAIZ / item["gabarito"])
        classe = item["classe"]
        nome = Path(item["foto"]).name

        corrigida, suavizada = pre_processar(foto)

        # O recorte, antes e depois do filtro
        linha, coluna = achar_recorte(foto, gabarito)
        recorte_antes = corrigida[linha:linha + LADO_DO_RECORTE, coluna:coluna + LADO_DO_RECORTE]
        recorte_depois = suavizada[linha:linha + LADO_DO_RECORTE, coluna:coluna + LADO_DO_RECORTE]

        # As medidas
        r_antes = rugosidade(corrigida)
        r_depois = rugosidade(suavizada)
        print(f"[{classe}] {nome}")
        print(f"  rugosidade (a areia): antes {r_antes:.2f} -> depois {r_depois:.2f}")

        valores = {"foto": item["foto"], "classe": classe,
                   "rugosidade_antes": round(r_antes, 2), "rugosidade_depois": round(r_depois, 2),
                   "tom_do_poro_antes": "", "tom_do_poro_depois": ""}

        # Se a foto tem poro, confere se ele continua escuro depois do filtro
        if gabarito.max() > 0:
            tom_antes = float(corrigida[gabarito > 0].mean())
            tom_depois = float(suavizada[gabarito > 0].mean())
            print(f"  tom medio do poro: antes {tom_antes:.1f} -> depois {tom_depois:.1f}")
            valores["tom_do_poro_antes"] = round(tom_antes, 1)
            valores["tom_do_poro_depois"] = round(tom_depois, 1)
        linhas.append(valores)

        # Coluna 1: a foto corrigida, com o recorte marcado em vermelho
        eixos[i, 0].imshow(corrigida, cmap="gray", vmin=0, vmax=255)
        eixos[i, 0].add_patch(Rectangle((coluna, linha), LADO_DO_RECORTE, LADO_DO_RECORTE,
                                        fill=False, edgecolor="red", linewidth=1.5))
        eixos[i, 0].set_title(f"{nome} ({classe})\n"
                              f"recorte de {LADO_DO_RECORTE} x {LADO_DO_RECORTE} pixels", fontsize=8)
        eixos[i, 0].axis("off")

        # Colunas 2 e 3: o recorte ampliado, antes e depois do filtro.
        # O contraste é esticado do mínimo ao máximo do recorte, para a
        # areia dar para ver.
        menor = float(recorte_antes.min())
        maior = float(recorte_antes.max())
        eixos[i, 1].imshow(recorte_antes, cmap="gray", vmin=menor, vmax=maior,
                           interpolation="nearest")
        eixos[i, 1].set_title(f"antes do filtro: recorte ampliado\nrugosidade = {r_antes:.2f}", fontsize=8)
        eixos[i, 1].axis("off")

        eixos[i, 2].imshow(recorte_depois, cmap="gray", vmin=menor, vmax=maior,
                           interpolation="nearest")
        eixos[i, 2].set_title(f"depois do filtro Gaussiano (sigma = {SIGMA_RUIDO})\n"
                              f"rugosidade = {r_depois:.2f}", fontsize=8)
        eixos[i, 2].axis("off")

    fig.suptitle("Etapa 1, passo 3 — Filtro Gaussiano com borrão pequeno: "
                 "o recorte ampliado antes e depois do filtro", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    salvar_figura(fig, PASTA_IMAGENS / "etapa1_passo3_filtro_gaussiano.png")
    salvar_tabela(PASTA_TABELAS / "etapa1_passo3_rugosidade.csv", COLUNAS_DA_RUGOSIDADE, linhas)


COLUNAS_DO_RESULTADO = ["foto", "classe", "altura", "largura", "sigma",
                        "maior_diferenca_antes", "maior_diferenca_depois",
                        "rugosidade_antes", "rugosidade_depois"]

TITULOS_DAS_VERSOES = ["1. foto original", "2. luz corrigida", "3. corrigida e suavizada"]


def medir_em_todas_as_fotos_de_calibracao():
    """Mede a Etapa 1 em todas as fotos de calibração e devolve a tabela."""
    itens = ler_lista("calibracao")
    linhas = []

    for i, item in enumerate(itens):
        foto = abrir_tons_de_cinza(RAIZ / item["foto"])
        corrigida, suavizada = pre_processar(foto)

        linhas.append({
            "foto": item["foto"],
            "classe": item["classe"],
            "altura": foto.shape[0],
            "largura": foto.shape[1],
            "sigma": sigma_da_luz(foto),
            "maior_diferenca_antes": round(maior_diferenca(medir_clareza(foto)), 1),
            "maior_diferenca_depois": round(maior_diferenca(medir_clareza(corrigida)), 1),
            "rugosidade_antes": round(rugosidade(corrigida), 2),
            "rugosidade_depois": round(rugosidade(suavizada), 2),
        })

        # Mostra o andamento, porque são muitas fotos
        if (i + 1) % 100 == 0:
            print(f"  medidas: {i + 1} de {len(itens)} fotos")

    return linhas


def mostrar_resumo(linhas):
    """Resumo da tabela: média e maior valor, antes e depois."""
    def valores(nome_da_coluna):
        return [linha[nome_da_coluna] for linha in linhas]

    print(f"Resumo das {len(linhas)} fotos de calibracao")
    medidores = [("maior diferenca entre metades (a luz desigual)",
                  "maior_diferenca_antes", "maior_diferenca_depois"),
                 ("rugosidade (a areia)",
                  "rugosidade_antes", "rugosidade_depois")]
    for titulo, antes, depois in medidores:
        print(f"  {titulo}:")
        print(f"    antes:  media {sum(valores(antes)) / len(linhas):.1f} | maior {max(valores(antes)):.1f}")
        print(f"    depois: media {sum(valores(depois)) / len(linhas):.1f} | maior {max(valores(depois)):.1f}")


def passo4_resultado():
    """Parte 1: o antes e o depois nas seis fotos de exemplo, com os histogramas.
    Parte 2: a medida da Etapa 1 em todas as fotos de calibração."""
    exemplos = escolher_exemplos()
    fig, eixos = plt.subplots(2 * len(exemplos), 3, figsize=(10, 3.1 * len(exemplos)))

    for n, item in enumerate(exemplos):
        foto = abrir_tons_de_cinza(RAIZ / item["foto"])
        corrigida, suavizada = pre_processar(foto)
        versoes = [foto, corrigida, suavizada]

        linha_das_fotos = 2 * n
        linha_dos_histogramas = 2 * n + 1
        nome = f"{Path(item['foto']).name} ({item['classe']})"

        # A mesma altura nos três histogramas da foto, para dar para comparar
        contagens = [np.histogram(versoes[k].ravel(), bins=256, range=(0, 256))[0]
                     for k in range(3)]
        altura_maxima = 1.05 * max(contagem.max() for contagem in contagens)

        for coluna in range(3):
            # A foto
            eixos[linha_das_fotos, coluna].imshow(versoes[coluna], cmap="gray", vmin=0, vmax=255)
            eixos[linha_das_fotos, coluna].set_title(
                f"{TITULOS_DAS_VERSOES[coluna]}\n{nome}", fontsize=8)
            eixos[linha_das_fotos, coluna].axis("off")

            # O histograma dessa versão da foto: quantos pixels têm cada tom
            eixos[linha_dos_histogramas, coluna].hist(versoes[coluna].ravel(), bins=256,
                                                      range=(0, 256), color="gray")
            eixos[linha_dos_histogramas, coluna].set_ylim(0, altura_maxima)
            eixos[linha_dos_histogramas, coluna].set_title(
                f"histograma: {TITULOS_DAS_VERSOES[coluna]}", fontsize=8)
            eixos[linha_dos_histogramas, coluna].set_xlim(0, 255)
            eixos[linha_dos_histogramas, coluna].set_ylabel("pixels")

    fig.suptitle("Etapa 1 — Pré-processamento: antes, com a luz corrigida "
                 "e suavizada, com os histogramas", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    salvar_figura(fig, PASTA_IMAGENS / "etapa1_passo4_resultado.png")

    print()
    print("Medindo a Etapa 1 em todas as fotos de calibracao...")
    linhas = medir_em_todas_as_fotos_de_calibracao()

    print()
    mostrar_resumo(linhas)
    salvar_tabela(PASTA_TABELAS / "etapa1_medida_em_todas_as_fotos_de_calibracao.csv",
                  COLUNAS_DO_RESULTADO, linhas)


# ======================================================================
# PROGRAMA PRINCIPAL
# ======================================================================

def main():
    rodar_passos([
        ("Etapa 1, passo 1: medir a luz antes de consertar", passo1_medir_a_luz_antes),
        ("Etapa 1, passo 2: correção da iluminação", passo2_corrigir_a_iluminacao),
        ("Etapa 1, passo 3: filtro Gaussiano com borrão pequeno", passo3_tirar_a_areia),
        ("Etapa 1, passo 4: resultado em todas as fotos de calibração", passo4_resultado),
    ])


if __name__ == "__main__":
    main()
