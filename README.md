# Inspeção automática de superfícies — poros em pastilhas magnéticas

Projeto da 3ª VA de Processamento de Imagens: encontrar defeitos do tipo **poro**
(blowhole) em fotos de superfícies de pastilhas magnéticas, usando técnicas
clássicas de processamento de imagens — **sem aprendizado de máquina**.

- Base de dados: Magnetic Tile Surface Defects (já inclusa na pasta `dataset/`).
- Linguagem: Python 3, com **numpy**, **OpenCV** (cv2) e **matplotlib**.
  As versões usadas estão travadas no `requirements.txt`.

---

## 1. Preparar o ambiente (uma vez só)

Na pasta do projeto, com Python 3 instalado:

```bash
python3 -m venv .venv                       # cria o ambiente virtual
.venv/bin/pip install -r requirements.txt   # instala numpy, OpenCV e matplotlib
```

No Windows, use `.venv\Scripts\pip install -r requirements.txt` e rode os
programas com `.venv\Scripts\python` no lugar de `.venv/bin/python`.

Testado com: Python 3.14 · numpy 2.5.5 · opencv-python 5.1.0 · matplotlib 3.11.2.

---

## 2. A base de dados

A pasta `dataset/` contém as fotos em tons de cinza (`.jpg`) e o gabarito de
cada uma (`.png`, mesma pasta `Imgs`, mesmo nome). O projeto usa só duas classes:

| Pasta | Classe | Papel no projeto |
|---|---|---|
| `dataset/MT_Free/Imgs/` | normal | 952 fotos |
| `dataset/MT_Blowhole/Imgs/` | com poro | 115 fotos |

As outras quatro pastas da base ficam fora do escopo. O nome do arquivo começa
com a sessão de captura (`exp1_num_108719.jpg` → sessão `exp1`): as sessões
**exp1, exp2 e exp3** são o grupo de **calibração** (532 fotos), onde os cortes
das regras foram escolhidos; **exp0, exp4, exp5 e exp6** são o grupo de
**avaliação** (535 fotos), que o sistema nunca viu. **Nenhum programa altera a
pasta `dataset/`.**

---

## 3. Rodar o projeto inteiro (jeito rápido)

Na pasta do projeto:

```bash
.venv/bin/python codigo/main.py
```

O `main.py` chama os oito programas do projeto na ordem (passo 0 e etapas 1 a 7),
cada um em um processo novo. Se um falhar, os seguintes não começam.
Salvo em `resultados/imagens/` e `resultados/tabelas/`.

---

## 4. Rodar passo a passo (na ordem)

Cada programa é rodado da pasta do projeto com
`.venv/bin/python codigo/etapas/<arquivo>.py`, imprime um resumo na tela e salva
suas figuras (`.png`) e tabelas (`.csv`) com o nome do passo no arquivo.

**A ordem importa**: a etapa 6 lê a tabela que a etapa 5 salvou, e a etapa 7 lê a
da etapa 6 (as etapas 1 a 5 são independentes entre si, cada uma lê o `dataset/`).

| Comando | O que faz | O que deve aparecer |
|---|---|---|
| `passo0.py` | Confere a base e lista todas as fotos | `lista_de_arquivos.csv`; figura com uma foto e o gabarito dela |
| `etapa1.py` | Pré-processamento: correção da iluminação + suavização Gaussiana | Histogramas iguais nas três versões de cada foto; nas 532 fotos de calibração, a diferença de luz entre metades cai de 11,64 para 0,78 tons |
| `etapa2.py` | Detecção de bordas (Sobel, corte de 7 tons/pixel) | O anel do poro acende nos recortes; nas 532 fotos, a densidade de bordas da foto inteira não separa as classes |
| `etapa3.py` | Domínio da frequência (FFT) | Espectro da foto; energia em alta frequência separa pouco (mediana 13,7% × 14,8%) |
| `etapa4.py` | Segmentação: limiarização adaptativa + abertura morfológica + regiões | Em 48 das 59 fotos com poro da calibração, o poro fica 80% ou mais marcado; nas normais também sobram suspeitos |
| `etapa5.py` | Extração de características: ficha com 15 medidas por região | 7.924 regiões medidas; a melhor separação é contraste (94 de 100 pares) |
| `etapa6.py` | Classificação por regras (contraste ≥ 20, desvio ≥ 5, área ≥ 50) | Na calibração: pega 51 das 59 fotos com poro; matriz 51/207/8/266, acurácia 59,6% |
| `etapa7.py` | Avaliação nas 535 fotos de avaliação + IoU das regiões acusadas | Matriz 54/438/2/41: acurácia 17,8%, precisão 11,0%, recall 96,4%, F1 0,20; IoU mediano 0,70 |

---

## 5. Ver uma foto atravessar o sistema (demonstração)

```bash
.venv/bin/python codigo/demo.py
```

Pega uma foto com poro e uma normal de exemplo e mostra cada etapa aplicada a
elas em uma única figura (da foto crua até a resposta NORMAL/DEFEITO). Salva as
figuras do demo em `resultados/imagens/demo/`. É opcional e rápido; não depende
dos resultados das outras etapas.

---

## 6. Como os resultados se organizam

```
codigo/
  main.py              roda o projeto inteiro
  demo.py              demonstração visual de uma foto em todas as etapas
  etapas/
    funcoes.py         funções comuns (não rodar sozinho)
    passo0.py          conferência da base
    etapa1.py … etapa7.py   as sete etapas do enunciado
resultados/
  imagens/             figuras geradas (.png), nome = etapa + passo
  tabelas/             tabelas geradas (.csv), abrem em qualquer planilha
dataset/               a base, intocada
requirements.txt       as bibliotecas e versões usadas
```

Tudo em `resultados/` é gerado pelos programas: pode ser apagado e refeito
rodando o `main.py` de novo.

---

## 7. O que o sistema entrega (leitura honesta)

O pipeline é: pré-processamento → segmentação → medidas de cada região suspeita
→ regras → NORMAL ou DEFEITO. Nas fotos de avaliação, o sistema acha o poro na
quase totalidade das fotos com defeito (recall 96,4%; quando acusa um poro,
marca no lugar certo — IoU mediano 0,70) — mas ao preço de acusar defeito em
muitas fotos normais (precisão 11,0%). A causa, medida e registrada: as sessões
de avaliação têm textura mais forte e os cortes fixos, escolhidos na calibração,
não generalizam. Essa é a limitação principal do projeto; melhorias possíveis
(cortes por sessão, tratar a faixa da beirada, classificador aprendido) estão
registradas e discutidas nos slides.
