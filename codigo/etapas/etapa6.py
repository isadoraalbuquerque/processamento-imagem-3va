"""
Etapa 6 — Classificação.

Decidir, com regras simples, o que é defeito. Uma regra por região diz se a
região é suspeita o bastante; uma regra por foto diz que a foto tem defeito
quando tem pelo menos uma região assim. Os números de corte são escolhidos
olhando só as fotos de calibração, nas medidas que a Etapa 5 guardou na tabela.

Os passos deste arquivo:
1. ver o efeito de cada medida e escolher os cortes;
2. o resultado das regras nas 532 fotos de calibração.


"""

import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")   # salva as figuras em arquivo, sem abrir janela
import matplotlib.pyplot as plt

from funcoes import (
    PASTA_IMAGENS, PASTA_TABELAS, ler_lista,
    salvar_tabela, salvar_figura, rodar_passos,
)

# ---------- Configuração da Etapa 6 ----------

# A tabela com as medidas de todas as regiões, feita pela Etapa 5. É dela que
# saem os cortes; todas as fotos nela são de calibração.
TABELA_DA_ETAPA5 = PASTA_TABELAS / "etapa5_medida_em_todas_as_fotos_de_calibracao.csv"

# As medidas candidatas às regras, com os cortes que o passo 1 testa. São as
# quatro que melhor separaram na Etapa 5. A energia em alta frequência local
# ficou de fora, porque não separou (e ficou invertida).
MEDIDAS_CANDIDATAS = {
    "contraste": [10, 15, 20, 25, 30, 35],
    "desvio_padrao": [3, 4, 5, 6, 8, 10],
    "densidade_de_bordas": [5, 10, 20, 30, 40, 50],
    "area": [50, 80, 100, 150, 200],
}

# O nome de cada medida, como vai na tela, na tabela e na figura
NOME_BONITO = {
    "contraste": "contraste, em tons",
    "desvio_padrao": "desvio padrão do tom, em tons",
    "densidade_de_bordas": "densidade de bordas, em %",
    "area": "área, em pixels",
}


# ======================================================================
# AS TÉCNICAS DA ETAPA 6
# ======================================================================

def ler_a_tabela_da_etapa5():
    """Lê a tabela das regiões medida pela Etapa 5, com os números prontos."""
    with open(TABELA_DA_ETAPA5, newline="", encoding="utf-8") as arquivo:
        linhas = list(csv.DictReader(arquivo))
    textos = ("foto", "classe", "sessao", "e_o_poro")
    for linha in linhas:
        for chave, valor in linha.items():
            if chave not in textos:
                linha[chave] = float(valor) if valor != "" else None
    return linhas


def passa(linha, medida, corte):
    """A regra em uma medida: a região passa se o número dela alcança o corte.
    Região sem medida (não deu para calcular) não passa."""
    valor = linha[medida]
    return valor is not None and valor >= corte


# ======================================================================
# OS PASSOS DA ETAPA 6
# ======================================================================

COLUNAS_DO_PASSO1 = ["medida", "corte", "do_poro_que_passa", "outras_regioes_que_passam",
                     "fotos_normais_acusadas"]


def passo1_escolher_os_cortes():
    """Mostra, medida por medida, o que cada corte pega do poro e o que acusa
    por engano nas fotos normais. A escolha do corte sai daqui."""
    linhas = ler_a_tabela_da_etapa5()
    poro = [linha for linha in linhas if linha["e_o_poro"] == "sim"]
    outras = [linha for linha in linhas if linha["e_o_poro"] == "nao"]
    fotos_normais = {linha["foto"] for linha in linhas if linha["classe"] == "normal"}

    print(f"Tabela da Etapa 5: {len(linhas)} regiões de "
          f"{len({linha['foto'] for linha in linhas})} fotos de calibração")
    print(f"regiões que são o poro: {len(poro)} | que não são: {len(outras)} "
          f"| fotos normais: {len(fotos_normais)}")

    linhas_da_tabela = []
    fig, eixos = plt.subplots(2, 2, figsize=(13, 9))

    for eixo, (medida, cortes) in zip(eixos.ravel(), MEDIDAS_CANDIDATAS.items()):
        print(f"\n{NOME_BONITO[medida]}:")
        print(f"{'corte':>8}{'do poro, passa':>16}{'outras, passam':>17}"
              f"{'fotos normais acusadas':>26}")
        porcento_do_poro = []
        porcento_das_fotos = []
        for corte in cortes:
            pegou = [linha for linha in poro if passa(linha, medida, corte)]
            falsas = [linha for linha in outras if passa(linha, medida, corte)]
            acusadas = {linha["foto"] for linha in falsas} & fotos_normais
            porcento_poro = 100.0 * len(pegou) / len(poro)
            porcento_fotos = 100.0 * len(acusadas) / len(fotos_normais)
            porcento_do_poro.append(porcento_poro)
            porcento_das_fotos.append(porcento_fotos)
            print(f"{corte:>8g}{len(pegou):>12} de {len(poro)}{len(falsas):>13} regiões"
                  f"{len(acusadas):>17} de {len(fotos_normais)}")
            linhas_da_tabela.append({
                "medida": medida, "corte": corte,
                "do_poro_que_passa": f"{len(pegou)} de {len(poro)}",
                "outras_regioes_que_passam": len(falsas),
                "fotos_normais_acusadas": f"{len(acusadas)} de {len(fotos_normais)}",
            })

        # O gráfico: de cada 100 regiões do poro, quantas o corte pega; e de
        # cada 100 fotos normais com regiões medidas, quantas ele acusa por
        # engano. Os dois em %, para caberem no mesmo eixo. Um corte bom sobe
        # depressa na linha vermelha e demora a subir na azul.
        eixo.plot(cortes, porcento_do_poro, color="tab:red", marker="o",
                  label=f"do poro que passa (% das {len(poro)} regiões)")
        eixo.plot(cortes, porcento_das_fotos, color="tab:blue", marker="s",
                  label=f"fotos normais acusadas (% das {len(fotos_normais)} com regiões)")
        eixo.set_title(NOME_BONITO[medida], fontsize=10)
        eixo.set_xlabel("corte")
        eixo.set_ylabel("%")
        eixo.grid(alpha=0.3)
        eixo.legend(fontsize=8)

    fig.suptitle("Etapa 6, passo 1 — A escolha dos cortes: o que cada corte pega do poro "
                 "e quantas fotos normais acusa por engano", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    salvar_figura(fig, PASTA_IMAGENS / "etapa6_passo1_escolha_dos_cortes.png")
    salvar_tabela(PASTA_TABELAS / "etapa6_passo1_escolha_dos_cortes.csv",
                  COLUNAS_DO_PASSO1, linhas_da_tabela)


# ======================================================================
# PROGRAMA PRINCIPAL
# ======================================================================

# ---------- Configuração do passo 2 ----------

# Os cortes das regras, escolhidos com o passo 1 e com tentativas na tabela da
# Etapa 5 (registradas no caderno; só fotos de calibração). Uma região é
# acusada quando passa nos três cortes. A foto tem defeito quando tem pelo
# menos uma região acusada.
CONTRASTE_MINIMO = 20.0
DESVIO_PADRAO_MINIMO = 5.0
AREA_MINIMA = 50.0

CORES_DAS_CLASSES = {"normal": "tab:blue", "poro": "tab:red"}

# Para o painel da figura: a última faixa junta as fotos com esta quantidade de
# regiões acusadas ou mais
FAIXA_FINAL_DE_ACUSADAS = 4

COLUNAS_DO_PASSO2 = ["foto", "classe", "sessao", "regioes_medidas", "regioes_acusadas",
                     "resposta", "resposta_correta"]


def acusa(linha):
    """A regra por região: a região é acusada quando passa nos três cortes."""
    return (passa(linha, "contraste", CONTRASTE_MINIMO)
            and passa(linha, "desvio_padrao", DESVIO_PADRAO_MINIMO)
            and passa(linha, "area", AREA_MINIMA))


def classificar_as_fotos(linhas_da_etapa5):
    """Aplica as regras a todas as fotos de calibração.

    Devolve a tabela com uma linha por foto e um número de conferência: em
    quantas regiões acusadas a região é o poro. Foto sem nenhuma região medida
    não tem acusada nenhuma: a resposta dela é NORMAL.
    """
    itens = ler_lista("calibracao")
    medidas_por_foto = {}
    acusadas_por_foto = {}
    do_poro_acusadas = 0
    total_acusadas = 0
    for linha in linhas_da_etapa5:
        medidas_por_foto[linha["foto"]] = medidas_por_foto.get(linha["foto"], 0) + 1
        if acusa(linha):
            total_acusadas += 1
            acusadas_por_foto[linha["foto"]] = acusadas_por_foto.get(linha["foto"], 0) + 1
            if linha["e_o_poro"] == "sim":
                do_poro_acusadas += 1

    linhas_do_resultado = []
    for item in itens:
        regioes = medidas_por_foto.get(item["foto"], 0)
        acusadas = acusadas_por_foto.get(item["foto"], 0)
        tem_defeito = acusadas > 0
        linhas_do_resultado.append({
            "foto": item["foto"], "classe": item["classe"], "sessao": item["sessao"],
            "regioes_medidas": regioes, "regioes_acusadas": acusadas,
            "resposta": "DEFEITO" if tem_defeito else "NORMAL",
            "resposta_correta": "sim" if (item["classe"] == "poro") == tem_defeito else "nao",
        })
    return linhas_do_resultado, total_acusadas, do_poro_acusadas


def passo2_regras_em_todas_as_fotos():
    """Aplica as regras às 532 fotos de calibração e confere com o gabarito."""
    linhas_da_etapa5 = ler_a_tabela_da_etapa5()
    print("Regra por região: acusada quando o contraste é de "
          f"{CONTRASTE_MINIMO:g} tons ou mais, o desvio padrão é de {DESVIO_PADRAO_MINIMO:g} "
          f"ou mais e a área é de {AREA_MINIMA:g} pixels ou mais.")
    print("Regra por foto: tem defeito quando tem pelo menos uma região acusada.\n")

    resultado, total_acusadas, do_poro_acusadas = classificar_as_fotos(linhas_da_etapa5)
    poro_fotos = [l for l in resultado if l["classe"] == "poro"]
    normal_fotos = [l for l in resultado if l["classe"] == "normal"]

    # A matriz de confusão: o que a regra respondeu × o que a foto é
    vp = sum(1 for l in poro_fotos if l["resposta"] == "DEFEITO")
    fn = len(poro_fotos) - vp
    fp = sum(1 for l in normal_fotos if l["resposta"] == "DEFEITO")
    vn = len(normal_fotos) - fp
    acerto = 100.0 * (vp + vn) / len(resultado)

    print(f"Nas {len(resultado)} fotos de calibração:")
    print(f"  respondeu DEFEITO e é com poro:  {vp}")
    print(f"  respondeu DEFEITO e é normal:    {fp}  (falso positivo)")
    print(f"  respondeu NORMAL e é com poro:   {fn}  (falso negativo)")
    print(f"  respondeu NORMAL e é normal:     {vn}")
    print(f"  acertou {vp + vn} de {len(resultado)} fotos: {acerto:.1f}% de acerto")
    print(f"\n  as falsas negativas (poros que passaram):")
    for l in poro_fotos:
        if l["resposta"] == "NORMAL":
            print(f"    {l['foto']}")
    poro_acusadas_fotos = {l["foto"] for l in linhas_da_etapa5
                           if l["e_o_poro"] == "sim" and acusa(l)}
    print(f"\nNas regiões: {total_acusadas} regiões acusadas; "
          f"{do_poro_acusadas} delas são o poro ({100.0 * do_poro_acusadas / max(total_acusadas, 1):.1f}%); "
          f"em {len(poro_acusadas_fotos)} das {len({l['foto'] for l in linhas_da_etapa5 if l['e_o_poro'] == 'sim'})} "
          "fotos que têm uma região-poro, ela foi acusada")
    print()

    salvar_tabela(PASTA_TABELAS / "etapa6_medida_em_todas_as_fotos_de_calibracao.csv",
                  COLUNAS_DO_PASSO2, resultado)

    # A figura: a matriz de confusão, quantas regiões cada foto tem acusada e
    # um painel com a regra e os números principais
    fig, eixos = plt.subplots(1, 3, figsize=(17, 5.2))

    matriz = np.array([[vn, fn], [fp, vp]])
    eixos[0].imshow(matriz, cmap="Blues")
    nomes = [["acertou", "falso negativo"], ["falso positivo", "acertou"]]
    for i in range(2):
        for j in range(2):
            eixos[0].text(j, i, f"{matriz[i, j]}\n{nomes[i][j]}", ha="center", va="center",
                          fontsize=13, fontweight="bold",
                          color="white" if matriz[i, j] > matriz.max() / 2 else "black")
    eixos[0].set_xticks([0, 1]); eixos[0].set_xticklabels(["real: normal", "real: com poro"])
    eixos[0].set_yticks([0, 1]); eixos[0].set_yticklabels(["resposta\nNORMAL", "resposta\nDEFEITO"])
    eixos[0].set_title(f"a matriz de confusão nas {len(resultado)} fotos\nde calibração", fontsize=10)

    teto = FAIXA_FINAL_DE_ACUSADAS
    largura = 0.4
    for deslocamento, (classe, cor) in zip((-largura / 2, largura / 2), CORES_DAS_CLASSES.items()):
        da_classe = [min(l["regioes_acusadas"], teto) for l in resultado if l["classe"] == classe]
        valores = [100.0 * da_classe.count(n) / len(da_classe) for n in range(teto + 1)]
        eixos[1].bar(np.arange(teto + 1) + deslocamento, valores, largura, color=cor,
                     label=f"{classe}: {len(da_classe)} fotos")
    eixos[1].set_xticks(range(teto + 1))
    eixos[1].set_xticklabels([str(n) for n in range(teto)] + [f"{teto} ou mais"])
    eixos[1].set_title("em quantas fotos as regras acusam 0, 1, 2...\nregiões, em % das fotos de cada classe",
                       fontsize=10)
    eixos[1].set_xlabel("regiões acusadas na foto")
    eixos[1].set_ylabel("% das fotos da classe")
    eixos[1].legend(fontsize=8)

    eixos[2].axis("off")
    eixos[2].text(0.0, 1.0, "\n".join([
        "A regra por região (acusada quando passa nos três cortes):",
        f"  contraste ≥ {CONTRASTE_MINIMO:g} tons",
        f"  desvio padrão do tom ≥ {DESVIO_PADRAO_MINIMO:g}",
        f"  área ≥ {AREA_MINIMA:g} pixels",
        "A regra por foto: DEFEITO com pelo menos uma região acusada.",
        "",
        f"acerto por foto: {acerto:.1f}% ({vp + vn} de {len(resultado)})",
        f"fotos com poro acusadas: {vp} de {len(poro_fotos)}",
        f"fotos normais acusadas: {fp} de {len(normal_fotos)}",
        f"regiões acusadas: {total_acusadas}; são o poro: {do_poro_acusadas}",
    ]), family="monospace", fontsize=9, va="top")
    eixos[2].set_title("a regra e o resultado", fontsize=10)

    fig.suptitle("Etapa 6, passo 2 — As regras nas 532 fotos de calibração: "
                 "o que a regra respondeu e o que a foto é", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    salvar_figura(fig, PASTA_IMAGENS / "etapa6_passo2_regras_em_todas_as_fotos.png")


def main():
    rodar_passos([
        ("Etapa 6, passo 1: ver o efeito de cada medida e escolher os cortes",
         passo1_escolher_os_cortes),
        ("Etapa 6, passo 2: as regras em todas as fotos de calibração",
         passo2_regras_em_todas_as_fotos),
    ])


if __name__ == "__main__":
    main()
