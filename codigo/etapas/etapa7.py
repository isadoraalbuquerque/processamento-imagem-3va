"""
Etapa 7 — Avaliação.

A prova final do sistema. Rodar o pipeline completo (Etapas 1 a 6, com os
cortes fixados na calibração) nas fotos de avaliação, que ficaram guardadas
até agora, e conferir as respostas com o gabarito. Nenhum número muda aqui:
quem responde é o sistema pronto. Não há aprendizado de máquina: o sistema é
o mesmo conjunto de regras da Etapa 6.

As métricas por foto: a matriz de confusão, a acurácia (de cada 100 fotos,
quantas o sistema acertou), a precisão (das respostas DEFEITO, quantas
tinham poro mesmo), o recall (dos poros que existiam, quantos foram achados)
e o F1 (um número só, de 0 a 1, que junta precisão e recall e castiga o que
estiver baixo).

Os passos deste arquivo:
1. o sistema nas 535 fotos de avaliação: as métricas por foto;
2. a sobreposição com o gabarito e os acertos e erros.

"""

import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")   # salva as figuras em arquivo, sem abrir janela
import matplotlib.pyplot as plt

from funcoes import (
    RAIZ, PASTA_IMAGENS, PASTA_TABELAS, ler_lista, abrir_tons_de_cinza,
    achar_recorte, salvar_tabela, salvar_figura, rodar_passos,
)
from etapa1 import pre_processar
from etapa4 import segmentar, numerar_regioes, recorte_com_mascara
from etapa5 import medir_as_regioes, recorte_da_regiao
from etapa6 import acusa, CONTRASTE_MINIMO, DESVIO_PADRAO_MINIMO, AREA_MINIMA

# ---------- Configuração da Etapa 7 ----------

# A tabela com a resposta do sistema nas fotos de calibração (Etapa 6). Serve
# só para a comparação: os números de avaliação devem vir um pouco piores,
# porque os cortes foram escolhidos olhando a calibração.
TABELA_DA_ETAPA6 = PASTA_TABELAS / "etapa6_medida_em_todas_as_fotos_de_calibracao.csv"

# A tabela do passo 1, com a resposta por foto nas fotos de avaliação
TABELA_DO_PASSO1 = PASTA_TABELAS / "etapa7_medida_em_todas_as_fotos_de_avaliacao.csv"

COLUNAS_DO_PASSO1 = ["foto", "classe", "sessao", "regioes_medidas", "regioes_acusadas",
                     "resposta", "resposta_correta"]


# ======================================================================
# AS TÉCNICAS DA ETAPA 7
# ======================================================================

def rodar_o_pipeline(foto):
    """O sistema completo em uma foto: Etapas 1 a 6, com os cortes fixados.

    Não recebe o gabarito — e não precisaria receber: nenhuma medida do sistema
    e nenhuma regra usa o gabarito. Ele só entra depois, na avaliação, para
    conferir a resposta que já foi dada. Devolve as contagens e a resposta.
    """
    _, suavizada = pre_processar(foto)
    mascara = segmentar(suavizada)
    medidas = medir_as_regioes(mascara, suavizada)
    acusadas = sum(1 for medida in medidas if acusa(medida))
    tem_defeito = acusadas > 0
    return {"regioes_medidas": len(medidas), "regioes_acusadas": acusadas,
            "resposta": "DEFEITO" if tem_defeito else "NORMAL"}


def matriz_de_confusao(linhas):
    """A matriz de confusão: o que o sistema respondeu × o que a foto é."""
    return {
        "vp": sum(1 for l in linhas if l["classe"] == "poro" and l["resposta"] == "DEFEITO"),
        "fp": sum(1 for l in linhas if l["classe"] == "normal" and l["resposta"] == "DEFEITO"),
        "fn": sum(1 for l in linhas if l["classe"] == "poro" and l["resposta"] == "NORMAL"),
        "vn": sum(1 for l in linhas if l["classe"] == "normal" and l["resposta"] == "NORMAL"),
    }


def metricas(matriz):
    """As quatro métricas por foto. Acurácia, precisão e recall em %; F1 de 0 a 1."""
    vp, fp, fn, vn = matriz["vp"], matriz["fp"], matriz["fn"], matriz["vn"]
    total = vp + fp + fn + vn
    p = vp / (vp + fp) if (vp + fp) > 0 else 0.0
    r = vp / (vp + fn) if (vp + fn) > 0 else 0.0
    return {
        "acuracia": 100.0 * (vp + vn) / total,
        "precisao": 100.0 * p,
        "recall": 100.0 * r,
        "f1": 2.0 * p * r / (p + r) if (p + r) > 0 else 0.0,
    }


def metricas_da_calibracao():
    """As mesmas métricas nas fotos de calibração, lendo a tabela da Etapa 6."""
    with open(TABELA_DA_ETAPA6, newline="", encoding="utf-8") as arquivo:
        linhas = list(csv.DictReader(arquivo))
    return metricas(matriz_de_confusao(linhas))


# ======================================================================
# OS PASSOS DA ETAPA 7
# ======================================================================

def passo1_o_sistema_nas_fotos_de_avaliacao():
    """Rodar o sistema completo nas 535 fotos de avaliação e conferir com o
    gabarito."""
    print(f"Os cortes do sistema, fixados na calibração: contraste ≥ {CONTRASTE_MINIMO:g} tons, "
          f"desvio padrão ≥ {DESVIO_PADRAO_MINIMO:g}, área ≥ {AREA_MINIMA:g} pixels.")
    print("Rodando o pipeline (Etapas 1 a 6) nas fotos de avaliação...")
    itens = ler_lista("avaliacao")
    linhas = []
    for i, item in enumerate(itens):
        foto = abrir_tons_de_cinza(RAIZ / item["foto"])
        resultado = rodar_o_pipeline(foto)
        tem_defeito = resultado["resposta"] == "DEFEITO"
        linhas.append({
            "foto": item["foto"], "classe": item["classe"], "sessao": item["sessao"],
            **resultado,
            "resposta_correta": "sim" if (item["classe"] == "poro") == tem_defeito else "nao",
        })
        # Mostra o andamento, porque são muitas fotos
        if (i + 1) % 50 == 0:
            print(f"  medidas: {i + 1} de {len(itens)} fotos")

    matriz = matriz_de_confusao(linhas)
    valores = metricas(matriz)
    calibracao = metricas_da_calibracao()
    # Se o sistema respondesse "normal" para tudo, acertaria todas as normais
    tudo_normal = 100.0 * (matriz["vn"] + matriz["fp"]) / len(linhas)

    print(f"\nNas {len(linhas)} fotos de avaliacao (o sistema nunca as viu):")
    print(f"  respondeu DEFEITO e tem poro:  {matriz['vp']}")
    print(f"  respondeu DEFEITO e é normal:  {matriz['fp']}  (falso positivo)")
    print(f"  respondeu NORMAL e tem poro:   {matriz['fn']}  (falso negativo)")
    print(f"  respondeu NORMAL e é normal:   {matriz['vn']}")
    print(f"  acurácia: {valores['acuracia']:.1f}%  (o 'tudo normal' acertaria {tudo_normal:.1f}%)")
    print(f"  precisão: {valores['precisao']:.1f}%  (das respostas DEFEITO, quantas tinham poro)")
    print(f"  recall:   {valores['recall']:.1f}%  (dos poros que existiam, quantos foram achados)")
    print(f"  F1:       {valores['f1']:.2f}")
    print("\n  comparação com a calibração (as fotos que escolheram os cortes):")
    print(f"  {'métrica':<10}{'calibração':>12}{'avaliação':>12}")
    for nome in ("acuracia", "precisao", "recall"):
        print(f"  {nome:<10}{calibracao[nome]:>11.1f}%{valores[nome]:>11.1f}%")
    print(f"  {'f1':<10}{calibracao['f1']:>12.2f}{valores['f1']:>12.2f}")

    salvar_tabela(PASTA_TABELAS / "etapa7_medida_em_todas_as_fotos_de_avaliacao.csv",
                  COLUNAS_DO_PASSO1, linhas)

    # A figura: a matriz de avaliação, as métricas comparadas com a calibração
    # e o painel do resumo
    fig, eixos = plt.subplots(1, 3, figsize=(17, 5.2))

    m = np.array([[matriz["vn"], matriz["fn"]], [matriz["fp"], matriz["vp"]]])
    eixos[0].imshow(m, cmap="Blues")
    nomes = [["acertou", "falso negativo"], ["falso positivo", "acertou"]]
    for i in range(2):
        for j in range(2):
            eixos[0].text(j, i, f"{m[i, j]}\n{nomes[i][j]}", ha="center", va="center",
                          fontsize=13, fontweight="bold",
                          color="white" if m[i, j] > m.max() / 2 else "black")
    eixos[0].set_xticks([0, 1]); eixos[0].set_xticklabels(["real: normal", "real: com poro"])
    eixos[0].set_yticks([0, 1]); eixos[0].set_yticklabels(["resposta\nNORMAL", "resposta\nDEFEITO"])
    eixos[0].set_title(f"a matriz de confusão nas {len(linhas)} fotos\nde avaliação", fontsize=10)

    comparadas = [("acuracia", "acurácia"), ("precisao", "precisão"), ("recall", "recall")]
    posicoes = np.arange(len(comparadas))
    largura = 0.4
    eixos[1].bar(posicoes - largura / 2, [calibracao[n] for n, _ in comparadas], largura,
                 color="tab:green", label="calibração (532 fotos)")
    eixos[1].bar(posicoes + largura / 2, [valores[n] for n, _ in comparadas], largura,
                 color="tab:orange", label="avaliação (535 fotos)")
    eixos[1].set_xticks(posicoes)
    eixos[1].set_xticklabels([nome for _, nome in comparadas])
    for posicao, (n, _) in zip(posicoes, comparadas):
        eixos[1].text(posicao - largura / 2, calibracao[n], f"{calibracao[n]:.1f}",
                      ha="center", va="bottom", fontsize=8)
        eixos[1].text(posicao + largura / 2, valores[n], f"{valores[n]:.1f}",
                      ha="center", va="bottom", fontsize=8)
    eixos[1].set_ylabel("%")
    eixos[1].set_ylim(0, 105)
    eixos[1].set_title("as métricas: calibração × avaliação\n(o F1 fica no painel ao lado)", fontsize=10)
    eixos[1].legend(fontsize=8)

    eixos[2].axis("off")
    eixos[2].text(0.0, 1.0, "\n".join([
        "O sistema: Etapas 1 a 6, com os cortes fixados na calibração:",
        f"  contraste ≥ {CONTRASTE_MINIMO:g} tons | desvio padrão ≥ {DESVIO_PADRAO_MINIMO:g} | área ≥ {AREA_MINIMA:g} px",
        "",
        f"Nas {len(linhas)} fotos de avaliação:",
        f"  acurácia {valores['acuracia']:.1f}% | precisão {valores['precisao']:.1f}%",
        f"  recall {valores['recall']:.1f}% | F1 {valores['f1']:.2f}",
        f"  o 'tudo normal' acertaria {tudo_normal:.1f}%",
        "",
        "O F1 é a média harmônica de precisão e recall:",
        "um número só, de 0 a 1, que castiga o que estiver baixo.",
    ]), family="monospace", fontsize=9, va="top")
    eixos[2].set_title("o resumo", fontsize=10)

    fig.suptitle("Etapa 7, passo 1 — A prova final: o sistema nas 535 fotos de avaliação "
                 "que ele nunca viu", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    salvar_figura(fig, PASTA_IMAGENS / "etapa7_passo1_resultado_final.png")


# ======================================================================
# PROGRAMA PRINCIPAL
# ======================================================================

# ---------- Configuração do passo 2 ----------

# Só para a leitura do resultado: uma acusação conta como "achou o poro" quando
# o IoU da melhor região acusada com o gabarito passa deste valor. Não é um
# número do sistema; é uma marca para ler a tabela.
IOU_BOM = 0.5

COLUNAS_DO_IOU = ["foto", "sessao", "regioes_acusadas", "maior_iou",
                  "area_da_regiao_que_mais_cobre", "do_poro_coberto"]


def iou(da_regiao, gabarito):
    """O IoU: a interseção dividida pela união entre a região marcada e o
    gabarito. Vale de 0 (nada em comum) a 1 (idênticas)."""
    intersecao = np.count_nonzero(da_regiao & (gabarito > 0))
    uniao = np.count_nonzero(da_regiao | (gabarito > 0))
    return intersecao / uniao if uniao > 0 else 0.0


def rodar_com_mascaras(item):
    """O pipeline completo, devolvendo também a foto arrumada e as máscaras das
    regiões acusadas. O gabarito entra aqui só para a avaliação que vem depois:
    o IoU é medido contra ele, fora do sistema."""
    foto = abrir_tons_de_cinza(RAIZ / item["foto"])
    gabarito = abrir_tons_de_cinza(RAIZ / item["gabarito"])
    _, suavizada = pre_processar(foto)
    mascara = segmentar(suavizada)
    medidas = medir_as_regioes(mascara, suavizada)
    acusadas = [medida for medida in medidas if acusa(medida)]
    _, rotulos = numerar_regioes(mascara)
    mascaras = [(medida, rotulos == medida["regiao"]) for medida in acusadas]
    return foto, gabarito, suavizada, mascaras


def passo2_iou_e_acertos_e_erros():
    """Mede o IoU entre as regiões acusadas e o gabarito nas fotos com poro, e
    mostra recortes de acertos e de erros."""
    print(f"Marca de leitura: um poro conta como achado quando o IoU passa de {IOU_BOM:g}.")
    print("Rodando o pipeline nas fotos com poro de avaliação, para medir o IoU...")

    linhas_de_iou = []
    exemplo_de_acerto = {}
    itens = ler_lista("avaliacao")
    fotos_com_poro = [item for item in itens if item["classe"] == "poro"]
    for i, item in enumerate(fotos_com_poro):
        foto, gabarito, suavizada, mascaras = rodar_com_mascaras(item)
        # Para cada acusada: o IoU dela com o gabarito e quanto do poro ela cobre
        valores = []
        for medida, mascara_da_regiao in mascaras:
            valores.append((medida, mascara_da_regiao, iou(mascara_da_regiao, gabarito),
                            100.0 * np.count_nonzero(mascara_da_regiao & (gabarito > 0))
                            / max(np.count_nonzero(gabarito > 0), 1)))
        if valores:
            melhor, melhor_mascara, maior, coberto = max(valores, key=lambda par: par[2])
        else:
            melhor, melhor_mascara, maior, coberto = None, None, 0.0, 0.0
        linhas_de_iou.append({
            "foto": item["foto"], "sessao": item["sessao"],
            "regioes_acusadas": len(mascaras), "maior_iou": round(maior, 2),
            "area_da_regiao_que_mais_cobre": melhor["area"] if melhor else "",
            "do_poro_coberto": round(coberto, 1) if melhor else "",
        })
        # Guarda a melhor foto de cada sessão, para a linha de acertos da figura
        atual = exemplo_de_acerto.get(item["sessao"])
        if atual is None or maior > atual["maior"]:
            exemplo_de_acerto[item["sessao"]] = {
                "item": item, "maior": maior, "mascara": melhor_mascara,
                "regioes_acusadas": len(mascaras),
                "dados": (foto, gabarito, suavizada)}
        if (i + 1) % 20 == 0:
            print(f"  medidas: {i + 1} de {len(fotos_com_poro)} fotos")

    ious = [linha["maior_iou"] for linha in linhas_de_iou]
    print(f"\nNas {len(linhas_de_iou)} fotos com poro de avaliação, o IoU da região acusada "
          "que mais cobre o gabarito:")
    print(f"  mediana {np.median(ious):.2f} | minimo {min(ious):.2f} | maximo {max(ious):.2f}")
    print(f"  fotos com IoU >= {IOU_BOM:g}: {sum(1 for v in ious if v >= IOU_BOM)}")
    print(f"  fotos com IoU = 0 (nenhuma acusada encosta no poro): {sum(1 for v in ious if v == 0)}")

    # As fotos dos exemplos de erro, tiradas da tabela do passo 1, sem critério
    # à mão: as falsas negativas todas, e a normal com mais regiões acusadas de
    # cada sessão (o falso positivo mais forte de cada sessão)
    with open(TABELA_DO_PASSO1, newline="", encoding="utf-8") as arquivo:
        linhas_do_passo1 = list(csv.DictReader(arquivo))
    falsas_negativas = [l for l in linhas_do_passo1 if l["classe"] == "poro" and l["resposta"] == "NORMAL"]
    mais_acusada = {}
    for l in linhas_do_passo1:
        if l["classe"] == "normal" and l["resposta"] == "DEFEITO":
            atual = mais_acusada.get(l["sessao"])
            if atual is None or int(l["regioes_acusadas"]) > int(atual["regioes_acusadas"]):
                mais_acusada[l["sessao"]] = l

    print("Rodando o pipeline nos exemplos de erro...")
    exemplos_de_poro_passado = []
    for l in falsas_negativas:
        item = next(i for i in itens if i["foto"] == l["foto"])
        foto, gabarito, suavizada, mascaras = rodar_com_mascaras(item)
        exemplos_de_poro_passado.append({"item": item, "dados": (foto, gabarito, suavizada)})
    exemplos_de_falso_positivo = []
    for sessao in sorted(mais_acusada):
        item = next(i for i in itens if i["foto"] == mais_acusada[sessao]["foto"])
        foto, gabarito, suavizada, mascaras = rodar_com_mascaras(item)
        maior_mascara = max((mascara for _, mascara in mascaras), key=np.count_nonzero)
        exemplos_de_falso_positivo.append({
            "item": item, "mascara": maior_mascara, "regioes_acusadas": len(mascaras)})

    salvar_tabela(PASTA_TABELAS / "etapa7_iou_das_regioes_acusadas.csv", COLUNAS_DO_IOU, linhas_de_iou)

    # A figura, em três linhas: acertos, poros que passaram e normais acusadas
    sessoes = sorted(exemplo_de_acerto)
    fig, eixos = plt.subplots(3, 3, figsize=(13, 11))

    for coluna, sessao in enumerate(sessoes):
        d = exemplo_de_acerto[sessao]
        foto, gabarito, suavizada = d["dados"]
        recorte = recorte_da_regiao(suavizada, d["mascara"], gabarito)
        eixos[0, coluna].imshow(recorte, interpolation="nearest")
        eixos[0, coluna].set_title(f"acerto ({sessao}): IoU {d['maior']:.2f}\n"
                                   "a região acusada em vermelho, o gabarito em verde", fontsize=8)
    for coluna in range(len(sessoes), 3):
        eixos[0, coluna].axis("off")

    for coluna, d in enumerate(exemplos_de_poro_passado[:2]):
        foto, gabarito, suavizada = d["dados"]
        linha_recorte, coluna_recorte = achar_recorte(foto, gabarito)
        nada = np.zeros(suavizada.shape, dtype=bool)
        recorte = recorte_com_mascara(suavizada, nada, gabarito, linha_recorte, coluna_recorte)
        eixos[1, coluna].imshow(recorte, interpolation="nearest")
        eixos[1, coluna].set_title(f"poro que passou ({d['item']['sessao']}): falso negativo\n"
                                   "nenhuma região acusada; o gabarito é o contorno verde", fontsize=8)
    eixos[1, 2].axis("off")
    eixos[1, 2].text(0.05, 0.6, "Os dois poros que passaram são pequenos,\n"
                     "com o mesmo padrão dos poros 308xxx\n"
                     "da calibração: perto da beirada,\n"
                     "fraquinhos depois da segmentação.", fontsize=8, va="top")

    for coluna, d in enumerate(exemplos_de_falso_positivo[:3]):
        foto, gabarito, suavizada, _ = rodar_com_mascaras(d["item"])
        recorte = recorte_da_regiao(suavizada, d["mascara"], gabarito)
        eixos[2, coluna].imshow(recorte, interpolation="nearest")
        eixos[2, coluna].set_title(f"falso positivo ({d['item']['sessao']}): normal acusada\n"
                                   f"{d['regioes_acusadas']} regiões acusadas na foto inteira\n"
                                   "(a maior, em vermelho)", fontsize=7)

    fig.suptitle("Etapa 7, passo 2 — Acertos e erros nas fotos de avaliação: "
                 "o que o sistema marcou e onde o poro estava", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    salvar_figura(fig, PASTA_IMAGENS / "etapa7_passo2_acertos_e_erros.png")


def main():
    rodar_passos([
        ("Etapa 7, passo 1: o sistema nas fotos de avaliação",
         passo1_o_sistema_nas_fotos_de_avaliacao),
        ("Etapa 7, passo 2: a sobreposição com o gabarito e os acertos e erros",
         passo2_iou_e_acertos_e_erros),
    ])


if __name__ == "__main__":
    main()
