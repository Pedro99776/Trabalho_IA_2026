"""
Passo extra (CARACTERES COMPLETO): validação cruzada em 5 partes e ambiente mais difícil.

1. Validação cruzada: as 1118 amostras de treino + validação (o teste fica de fora) são divididas em
   5 partes, separadas por letra. São as mesmas 5 partes do estudo de recortes do passo 2.
   Cada parte vira validação uma vez e as outras 4 viram treino, com 3 seeds de pesos iniciais.
   Juntando as 5 partes, cada uma das 1118 imagens é validada uma vez, o que dá uma matriz geral.
2. Ambiente mais difícil (slide 11): na base normal a validação quase não sobe, então a parada
   antecipada quase não muda nada. Aqui o problema fica mais difícil de dois jeitos:
   - ruído: troca a cor de 5%, 10%, 20% ou 30% dos pixels de cada imagem. O ruído de cada imagem é
     sorteado uma vez só, então a rede consegue decorar o ruído das imagens de treino;
   - letras parecidas juntas: treina só com D, O, Q, P, R, I e J, que são as que mais se confundem.
   Cada ambiente é treinado com e sem parada antecipada (5 seeds) para comparar os dois.
   O teste recebe o mesmo ruído do treino e serve só para essa comparação; nada do modelo final sai daqui.
"""

from pathlib import Path
import csv
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DIRETORIO_RAIZ = Path(__file__).resolve().parent.parent
if str(DIRETORIO_RAIZ) not in sys.path:
    sys.path.insert(0, str(DIRETORIO_RAIZ))

import matplotlib.pyplot as plt
import numpy as np

from experimentos.caracteres_2_estudos import _construir_recortes_dev, _obter_dev_cache
from mlp.dados import adicionar_bias, ajustar_alvo, carregar_caracteres_completo, dividir_estratificado
from mlp.metricas import calcular_acuracia, extrair_classes_reais, matriz_confusao, prever_classes_mlp
from mlp.mlp import MLP
from mlp.paralelo import executar_em_paralelo
from mlp.visualizacao import (
    LoggerAbas,
    PASTA_RESULTADOS,
    _salvar_figura_caminho,
    plotar_matriz_confusao_completa,
    plotar_matrizes_lado_a_lado,
)


# Configuração do modelo final (passo 3)
P, ALPHA, ATIVACAO = 60, 0.05, "sigmoide_bipolar"
PACIENCIA = 30
EPOCAS_MAX = 500

# Validação cruzada
SEEDS_KFOLD = (50, 51, 52)

# Ambiente mais difícil: mesma divisão do modelo final (936 / 182 / 208)
SEED = 50
N_TREINO, N_VAL, N_TESTE = 36, 7, 8
SEEDS_AMBIENTE = (50, 51, 52, 53, 54)
SEED_RUIDO = 50
LETRAS_PARECIDAS = ("D", "O", "Q", "P", "R", "I", "J")

# (nome, fração de pixels trocados, letras usadas; None = as 26)
AMBIENTES = [
    ("Base (26 letras, sem ruído)", 0.0, None),
    ("26 letras, 5% de ruído", 0.05, None),
    ("26 letras, 10% de ruído", 0.10, None),
    ("26 letras, 20% de ruído", 0.20, None),
    ("26 letras, 30% de ruído", 0.30, None),
    ("Só letras parecidas", 0.0, LETRAS_PARECIDAS),
    ("Letras parecidas + 5% de ruído", 0.05, LETRAS_PARECIDAS),
    ("Letras parecidas + 20% de ruído", 0.20, LETRAS_PARECIDAS),
]

PASTA_SAIDA = PASTA_RESULTADOS / "caracteres_completo" / "extras"
PASTA_KFOLD = PASTA_SAIDA / "validacao_cruzada"
PASTA_AMBIENTE = PASTA_SAIDA / "ambiente_dificil"

_CACHE_AMBIENTES = {}


def arredondar(valor):
    # Só para o CSV não ficar com 15 casas decimais
    if isinstance(valor, float):
        return round(valor, 5)
    else:
        return valor


def treinar_mlp(X_tr, T_tr, X_val, T_val, seed, parada=True):
    # Mesmo treino do modelo final; com parada=False a validação só é registrada e vai até 500 épocas
    mlp = MLP(n_entradas=X_tr.shape[1] - 1, n_escondidos=P, n_saidas=T_tr.shape[1], ativacao=ATIVACAO,
              alpha=ALPHA, epocas_max=EPOCAS_MAX, seed=seed, limite_pesos="auto")
    t0 = time.perf_counter()
    hist_tr = mlp.treinar(X_tr, ajustar_alvo(T_tr, mlp.faixa_saida),
                          X_val, ajustar_alvo(T_val, mlp.faixa_saida),
                          parada_antecipada=parada, paciencia=PACIENCIA)
    tempo = time.perf_counter() - t0
    return mlp, hist_tr, tempo


# ---------------------------------------------------------------------------------------------
# 1. Validação cruzada em 5 partes
# ---------------------------------------------------------------------------------------------

def _treinar_parte(tarefa):
    # Roda em outro processo (paralelo.py), por isso recebe tudo numa tupla
    idx_tr, idx_val, seed_init, seed_parte = tarefa
    cache = _obter_dev_cache()
    X = adicionar_bias(cache["X_dev"])
    reais = cache["reais_dev"]
    T = np.eye(26)[reais]

    mlp, hist_tr, tempo = treinar_mlp(X[idx_tr], T[idx_tr], X[idx_val], T[idx_val], seed_init)
    prev_val = prever_classes_mlp(mlp, X[idx_val])

    return dict(
        parte=seed_parte - 49,
        seed_init=seed_init,
        n_treino=len(idx_tr),
        n_val=len(idx_val),
        acc_tr=calcular_acuracia(reais[idx_tr], prever_classes_mlp(mlp, X[idx_tr])),
        acc_val=calcular_acuracia(reais[idx_val], prev_val),
        epocas=len(hist_tr),
        melhor_epoca=mlp.melhor_epoca + 1,
        tempo_s=tempo,
        cm=matriz_confusao(reais[idx_val], prev_val, n_classes=26),
        hist_tr_medio=np.array(hist_tr) / len(idx_tr),
        hist_val_medio=np.array(mlp.hist_val) / len(idx_val),
    )


def executar_validacao_cruzada(nomes):
    print("=" * 100)
    print("1. VALIDAÇÃO CRUZADA EM 5 PARTES (1118 amostras de treino + validação, o teste fica de fora)")
    print("=" * 100)

    # Pega as mesmas 5 partes do estudo de recortes do passo 2, para os números baterem
    cache = _obter_dev_cache()
    recortes = dict(_construir_recortes_dev(cache["X_dev"], cache["letras_dev"], cache["divisoes"]))
    tarefas = recortes["5-Fold estratificado (80/20)"]

    # Confere que as 5 partes de validação não se repetem e cobrem as 1118 imagens
    partes_val = {}
    for _, idx_val, _, seed_parte in tarefas:
        partes_val[seed_parte] = idx_val
    todas = np.concatenate(list(partes_val.values()))
    assert len(todas) == len(cache["X_dev"]) and len(np.unique(todas)) == len(todas)

    runs = executar_em_paralelo(_treinar_parte, tarefas)

    print(f"\n  {'Parte':>5} | {'Treino':>6} | {'Val':>4} | {'Seed':>4} | {'Acc treino':>10} | {'Acc val':>7} | "
          f"{'Épocas':>6} | {'Melhor':>6}")
    print("  " + "-" * 72)
    for r in runs:
        print(f"  {r['parte']:>5} | {r['n_treino']:>6} | {r['n_val']:>4} | {r['seed_init']:>4} | "
              f"{r['acc_tr']:9.2f}% | {r['acc_val']:6.2f}% | {r['epocas']:>6} | {r['melhor_epoca']:>6}")

    acc = np.array([r["acc_val"] for r in runs])
    print(f"\n  Média das 15 execuções: {acc.mean():.2f}% ± {acc.std(ddof=1):.2f}")
    for k in range(1, 6):
        acc_k = [r["acc_val"] for r in runs if r["parte"] == k]
        print(f"  Parte {k}: {np.mean(acc_k):.2f}% (seeds: {', '.join(f'{a:.1f}' for a in acc_k)})")

    # Matriz geral: soma as 5 partes da seed 50, assim cada imagem aparece uma vez
    runs_50 = [r for r in runs if r["seed_init"] == SEEDS_KFOLD[0]]
    cm_total = sum(r["cm"] for r in runs_50)
    acc_total = 100.0 * np.trace(cm_total) / cm_total.sum()
    print(f"\n  Matriz geral (seed {SEEDS_KFOLD[0]}, {int(cm_total.sum())} imagens validadas uma vez cada): "
          f"{acc_total:.2f}%")
    print("  Confusões mais comuns (real -> respondida):")
    for real, prev, n in maiores_confusoes(cm_total, 8):
        print(f"    {nomes[real]} -> {nomes[prev]}: {n}")

    salvar_csv_kfold(runs)
    PASTA_KFOLD.mkdir(parents=True, exist_ok=True)
    for r in runs_50:
        np.savetxt(PASTA_KFOLD / f"matriz_parte_{r['parte']}.csv", r["cm"], fmt="%d", delimiter=",")
    np.savetxt(PASTA_KFOLD / "matriz_geral.csv", cm_total, fmt="%d", delimiter=",")

    plotar_kfold(runs, PASTA_KFOLD / "validacao_cruzada.png")
    plotar_matrizes_lado_a_lado(
        [r["cm"] for r in runs_50] + [cm_total],
        [f"Parte {r['parte']} ({r['n_val']} imagens) — {r['acc_val']:.1f}%" for r in runs_50]
        + [f"Geral: as 5 partes juntas ({int(cm_total.sum())}) — {acc_total:.1f}%"],
        nomes, PASTA_KFOLD / "matrizes_partes.png",
        titulo=f"Validação cruzada em 5 partes — matriz de cada parte de validação (seed {SEEDS_KFOLD[0]})",
    )
    plotar_matriz_confusao_completa(
        cm_total, nomes, acc_total, PASTA_KFOLD / "matriz_geral.png",
        titulo=f"Validação cruzada: as {int(cm_total.sum())} imagens validadas uma vez — {acc_total:.1f}%",
    )


def maiores_confusoes(cm, n):
    # Posições fora da diagonal com mais erros
    fora = cm.copy()
    np.fill_diagonal(fora, 0)
    ordem = np.argsort(fora, axis=None)[::-1][:n]
    lista = []
    for pos in ordem:
        real, prev = np.unravel_index(pos, cm.shape)
        if fora[real, prev] > 0:
            lista.append((int(real), int(prev), int(fora[real, prev])))
    return lista


def salvar_csv_kfold(runs):
    PASTA_KFOLD.mkdir(parents=True, exist_ok=True)
    colunas = ["parte", "seed_init", "n_treino", "n_val", "acc_tr", "acc_val", "epocas", "melhor_epoca", "tempo_s"]
    with open(PASTA_KFOLD / "validacao_cruzada.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(colunas)
        for r in runs:
            w.writerow([arredondar(r[c]) for c in colunas])


def plotar_kfold(runs, caminho):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.2), constrained_layout=True)

    # Barras: média de cada parte, com um ponto para cada seed
    partes = range(1, 6)
    medias = [np.mean([r["acc_val"] for r in runs if r["parte"] == k]) for k in partes]
    ax1.bar(partes, medias, color="#1976d2", alpha=0.85, edgecolor="#212121")
    for k, m in zip(partes, medias):
        accs = [r["acc_val"] for r in runs if r["parte"] == k]
        ax1.scatter([k] * len(accs), accs, color="#212121", s=18, zorder=3)
        ax1.text(k, max(accs) + 0.6, f"{m:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    media_geral = np.mean([r["acc_val"] for r in runs])
    ax1.axhline(media_geral, color="#e65100", linestyle="--", linewidth=1.6,
                label=f"Média das 15 execuções: {media_geral:.1f}%")
    ax1.set_xticks(list(partes))
    ax1.set_xticklabels([f"Parte {k}" for k in partes])
    ax1.set_ylim(80, 100)
    ax1.set_ylabel("Acurácia na parte de validação (%)")
    ax1.set_title("Acurácia de cada parte (barra = média, pontos = 3 seeds)", fontweight="bold")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="lower right")

    # Curvas de erro de cada parte (seed 50): validação contínua, treino pontilhado
    cores = ["#c62828", "#e65100", "#2e7d32", "#1976d2", "#6a1b9a"]
    for r in runs:
        if r["seed_init"] != SEEDS_KFOLD[0]:
            continue
        cor = cores[r["parte"] - 1]
        ep = np.arange(1, len(r["hist_val_medio"]) + 1)
        ax2.plot(ep, r["hist_val_medio"], color=cor, linewidth=2, label=f"Parte {r['parte']} (melhor {r['melhor_epoca']})")
        ax2.plot(ep, r["hist_tr_medio"], color=cor, linewidth=1.2, linestyle=":", alpha=0.8)
    ax2.set_yscale("log")
    ax2.set_xlabel("Época")
    ax2.set_ylabel("Erro quadrático médio por amostra (log)")
    ax2.set_title("Curvas de erro de cada parte (seed 50)\nlinha cheia = validação, pontilhada = treino",
                  fontweight="bold")
    ax2.grid(True, which="both", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.5, loc="upper right")

    fig.suptitle("Validação cruzada em 5 partes (1118 imagens, cada parte com ~9 imagens de cada letra)",
                 fontsize=13, fontweight="bold")
    return _salvar_figura_caminho(fig, caminho, fechar=True)


# ---------------------------------------------------------------------------------------------
# 2. Ambiente mais difícil
# ---------------------------------------------------------------------------------------------

def colocar_ruido(X, fracao, seed):
    # Troca a cor (-1 vira +1 e +1 vira -1) de uma fração dos pixels de cada imagem
    # Cada imagem tem o seu sorteio, feito uma vez só antes do treino
    rng = np.random.default_rng(seed)
    X_ruido = X.copy()
    n_trocar = int(round(fracao * X.shape[1]))
    for i in range(len(X)):
        pixels = rng.choice(X.shape[1], size=n_trocar, replace=False)
        X_ruido[i, pixels] = -X_ruido[i, pixels]
    return X_ruido


def montar_ambiente(i_amb):
    # Monta treino, validação e teste de um ambiente (guarda em memória para não montar de novo)
    if i_amb in _CACHE_AMBIENTES:
        return _CACHE_AMBIENTES[i_amb]

    _, fracao, letras_sel = AMBIENTES[i_amb]
    X, T, letras = carregar_caracteres_completo(DIRETORIO_RAIZ / "data" / "caracteres_completo")
    nomes = [str(letras[np.argmax(T, axis=1) == k][0]) for k in range(T.shape[1])]
    idx_tr, idx_val, idx_te = dividir_estratificado(letras, N_TREINO, N_VAL, N_TESTE, SEED)

    if fracao > 0:
        X = colocar_ruido(X, fracao, SEED_RUIDO)

    # Letras parecidas: fica só com as amostras dessas letras e com uma saída para cada uma
    if letras_sel is not None:
        colunas = [nomes.index(l) for l in letras_sel]
        manter = np.isin(letras, letras_sel)
        idx_tr, idx_val, idx_te = idx_tr[manter[idx_tr]], idx_val[manter[idx_val]], idx_te[manter[idx_te]]
        T = T[:, colunas]
        nomes = list(letras_sel)

    X = adicionar_bias(X)
    amb = dict(
        nomes=nomes,
        X_tr=X[idx_tr], T_tr=T[idx_tr],
        X_val=X[idx_val], T_val=T[idx_val],
        X_te=X[idx_te], T_te=T[idx_te],
    )
    _CACHE_AMBIENTES[i_amb] = amb
    return amb


def _treinar_ambiente(tarefa):
    # Roda em outro processo (paralelo.py)
    i_amb, seed, parada = tarefa
    amb = montar_ambiente(i_amb)
    mlp, hist_tr, tempo = treinar_mlp(amb["X_tr"], amb["T_tr"], amb["X_val"], amb["T_val"], seed, parada)

    reais_te = extrair_classes_reais(amb["T_te"])
    prev_te = prever_classes_mlp(mlp, amb["X_te"])
    hist_val_medio = np.array(mlp.hist_val) / len(amb["X_val"])

    if parada:
        melhor_epoca = mlp.melhor_epoca + 1
    else:
        melhor_epoca = len(hist_tr)

    return dict(
        ambiente=AMBIENTES[i_amb][0],
        i_amb=i_amb,
        seed=seed,
        parada=parada,
        n_treino=len(amb["X_tr"]),
        epocas=len(hist_tr),
        melhor_epoca=melhor_epoca,
        tempo_s=tempo,
        acc_tr=calcular_acuracia(extrair_classes_reais(amb["T_tr"]), prever_classes_mlp(mlp, amb["X_tr"])),
        acc_val=calcular_acuracia(extrair_classes_reais(amb["T_val"]), prever_classes_mlp(mlp, amb["X_val"])),
        acc_te=calcular_acuracia(reais_te, prev_te),
        erro_val_min=float(hist_val_medio.min()),
        erro_val_final=float(hist_val_medio[-1]),
        cm=matriz_confusao(reais_te, prev_te, n_classes=len(amb["nomes"])),
        hist_tr_medio=np.array(hist_tr) / len(amb["X_tr"]),
        hist_val_medio=hist_val_medio,
    )


def executar_ambiente_dificil():
    print("\n" + "=" * 100)
    print("2. AMBIENTE MAIS DIFÍCIL (ruído e letras parecidas), com e sem parada antecipada")
    print("=" * 100)

    for i_amb, (nome, _, _) in enumerate(AMBIENTES):
        amb = montar_ambiente(i_amb)
        print(f"  {nome:<34} treino {len(amb['X_tr']):>4} | validação {len(amb['X_val']):>3} | "
              f"teste {len(amb['X_te']):>3} | saídas {len(amb['nomes'])}")

    tarefas = [(i_amb, seed, parada) for i_amb in range(len(AMBIENTES))
               for parada in (True, False) for seed in SEEDS_AMBIENTE]
    runs = executar_em_paralelo(_treinar_ambiente, tarefas)

    # Resumo: média das 5 seeds de cada ambiente, com e sem parada
    print(f"\n  {'Ambiente':<34} | {'Parada':<6} | {'Acc treino':>10} | {'Acc val':>7} | {'Acc teste':>12} | "
          f"{'Épocas':>6} | {'Melhor':>6} | {'Erro val fim/mín':>16}")
    print("  " + "-" * 118)
    resumo = []
    for i_amb, (nome, _, _) in enumerate(AMBIENTES):
        for parada in (True, False):
            rs = [r for r in runs if r["i_amb"] == i_amb and r["parada"] == parada]
            acc_te = np.array([r["acc_te"] for r in rs])
            linha = dict(
                ambiente=nome,
                parada=parada,
                acc_tr=np.mean([r["acc_tr"] for r in rs]),
                acc_val=np.mean([r["acc_val"] for r in rs]),
                acc_te=acc_te.mean(),
                acc_te_desvio=acc_te.std(ddof=1),
                epocas=np.mean([r["epocas"] for r in rs]),
                melhor_epoca=np.mean([r["melhor_epoca"] for r in rs]),
                subida_val=np.mean([r["erro_val_final"] / r["erro_val_min"] for r in rs]),
            )
            resumo.append(linha)
            if parada:
                tipo = "com"
            else:
                tipo = "sem"
            print(f"  {nome:<34} | {tipo:<6} | {linha['acc_tr']:9.1f}% | {linha['acc_val']:6.1f}% | "
                  f"{linha['acc_te']:5.1f}% ± {linha['acc_te_desvio']:3.1f} | {linha['epocas']:6.0f} | "
                  f"{linha['melhor_epoca']:6.0f} | {linha['subida_val']:15.2f}x")

    print("\n  Diferença no teste (com parada - sem parada), média das 5 seeds:")
    for i_amb, (nome, _, _) in enumerate(AMBIENTES):
        com = np.array([r["acc_te"] for r in runs if r["i_amb"] == i_amb and r["parada"]])
        sem = np.array([r["acc_te"] for r in runs if r["i_amb"] == i_amb and not r["parada"]])
        print(f"    {nome:<34} {np.mean(com - sem):+6.2f} pontos")

    salvar_csv_ambiente(runs)
    plotar_exemplos_ruido(PASTA_AMBIENTE / "exemplos_ruido.png")
    plotar_curvas_ambientes(runs, PASTA_AMBIENTE / "curvas_ambientes.png")
    plotar_com_vs_sem(resumo, PASTA_AMBIENTE / "com_vs_sem_parada.png")

    # Matrizes das letras parecidas (com parada, seed 50), sem ruído, com 5% e com 20%
    parecidas = [
        ("Só letras parecidas", "matriz_letras_parecidas.csv"),
        ("Letras parecidas + 5% de ruído", "matriz_letras_parecidas_ruido5.csv"),
        ("Letras parecidas + 20% de ruído", "matriz_letras_parecidas_ruido20.csv"),
    ]
    escolhidos = []
    for nome, nome_arq in parecidas:
        r = [r for r in runs if r["ambiente"] == nome and r["parada"] and r["seed"] == SEED][0]
        np.savetxt(PASTA_AMBIENTE / nome_arq, r["cm"], fmt="%d", delimiter=",")
        escolhidos.append((nome, r))
    plotar_matrizes_lado_a_lado(
        [r["cm"] for _, r in escolhidos],
        [f"{nome} — {r['acc_te']:.1f}%" for nome, r in escolhidos],
        list(LETRAS_PARECIDAS), PASTA_AMBIENTE / "matrizes_letras_parecidas.png",
        titulo=f"Teste com as letras parecidas ({int(escolhidos[0][1]['cm'].sum())} imagens, com parada antecipada, seed {SEED})",
    )


def salvar_csv_ambiente(runs):
    PASTA_AMBIENTE.mkdir(parents=True, exist_ok=True)
    colunas = ["ambiente", "seed", "parada", "n_treino", "epocas", "melhor_epoca", "acc_tr", "acc_val", "acc_te",
               "erro_val_min", "erro_val_final", "tempo_s"]
    with open(PASTA_AMBIENTE / "ambiente_dificil.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(colunas)
        for r in runs:
            w.writerow([arredondar(r[c]) for c in colunas])


def plotar_exemplos_ruido(caminho):
    # Mostra como fica a mesma letra em cada nível de ruído
    X, T, letras = carregar_caracteres_completo(DIRETORIO_RAIZ / "data" / "caracteres_completo")
    fracoes = (0.0, 0.05, 0.10, 0.20, 0.30)
    exemplos = ["A", "D", "O", "R"]
    fig, eixos = plt.subplots(len(exemplos), len(fracoes), figsize=(9.2, 9.5), constrained_layout=True)
    for j, fracao in enumerate(fracoes):
        if fracao > 0:
            X_r = colocar_ruido(X, fracao, SEED_RUIDO)
        else:
            X_r = X
        for i, letra in enumerate(exemplos):
            idx = int(np.where(letras == letra)[0][0])
            ax = eixos[i, j]
            ax.imshow(X_r[idx].reshape(10, 12), cmap="gray", vmin=-1, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(f"{int(fracao * 100)}% de ruído", fontweight="bold")
            if j == 0:
                ax.set_ylabel(letra, fontsize=14, fontweight="bold", rotation=0, labelpad=14)
    fig.suptitle("Ruído: troca a cor de uma parte dos pixels (sorteio fixo por imagem)", fontsize=12, fontweight="bold")
    return _salvar_figura_caminho(fig, caminho, fechar=True)


def plotar_curvas_ambientes(runs, caminho):
    # Para cada ambiente: curva inteira do treino sem parada (500 épocas) e onde a parada teria cortado
    # Com a mesma seed os dois treinos são iguais até a parada, então dá para mostrar no mesmo gráfico
    fig, eixos = plt.subplots(2, 4, figsize=(22, 9.2), constrained_layout=True)
    for ax, (i_amb, (nome, _, _)) in zip(eixos.ravel(), enumerate(AMBIENTES)):
        sem = [r for r in runs if r["i_amb"] == i_amb and not r["parada"] and r["seed"] == SEED][0]
        com = [r for r in runs if r["i_amb"] == i_amb and r["parada"] and r["seed"] == SEED][0]
        ep = np.arange(1, len(sem["hist_tr_medio"]) + 1)
        ax.plot(ep, np.maximum(sem["hist_tr_medio"], 1e-12), color="#1976d2", linewidth=1.8, label="Treino")
        ax.plot(ep, sem["hist_val_medio"], color="#e65100", linewidth=1.8, label="Validação")
        ax.axvline(com["melhor_epoca"], color="#2e7d32", linestyle="--", linewidth=1.4,
                   label=f"Melhor época ({com['melhor_epoca']})")
        ax.axvline(com["epocas"], color="#424242", linestyle=":", linewidth=1.4,
                   label=f"Parada ({com['epocas']})")
        ax.set_yscale("log")
        ax.set_xlabel("Época")
        ax.set_ylabel("Erro quadrático médio por amostra (log)")
        ax.set_title(f"{nome}\nteste: com parada {com['acc_te']:.1f}% | sem parada {sem['acc_te']:.1f}%",
                     fontsize=10.5, fontweight="bold")
        ax.grid(True, which="both", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8, loc="center right")
    fig.suptitle(f"Treino de 500 épocas sem parada e onde a parada antecipada cortaria (seed {SEED})",
                 fontsize=13, fontweight="bold")
    return _salvar_figura_caminho(fig, caminho, fechar=True)


def plotar_com_vs_sem(resumo, caminho):
    fig, ax = plt.subplots(figsize=(16, 5.6), constrained_layout=True)
    x = np.arange(len(AMBIENTES))
    largura = 0.38
    for desloc, parada, cor, rotulo in ((-largura / 2, True, "#2e7d32", "Com parada antecipada"),
                                        (largura / 2, False, "#c62828", "Sem parada (500 épocas)")):
        linhas = [l for l in resumo if l["parada"] == parada]
        medias = [l["acc_te"] for l in linhas]
        desvios = [l["acc_te_desvio"] for l in linhas]
        barras = ax.bar(x + desloc, medias, largura, yerr=desvios, capsize=3, color=cor, alpha=0.85,
                        edgecolor="#212121", label=rotulo)
        for b, l in zip(barras, linhas):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + l["acc_te_desvio"] + 0.5,
                    f"{l['acc_te']:.1f}%\n{l['epocas']:.0f} ép.", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels([nome for nome, _, _ in AMBIENTES], fontsize=9, rotation=12, ha="right")
    ax.set_ylabel("Acurácia no teste (%, média ± desvio, 5 seeds)")
    menor = min(l["acc_te"] - l["acc_te_desvio"] for l in resumo)
    ax.set_ylim(max(0, menor - 10), 105)
    ax.set_title("Com e sem parada antecipada em ambientes mais difíceis", fontsize=12, fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper center")
    return _salvar_figura_caminho(fig, caminho, fechar=True)


def main():
    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
    with LoggerAbas(PASTA_SAIDA / "caracteres_5_extras.txt"):
        t0 = time.perf_counter()
        X, T, letras = carregar_caracteres_completo(DIRETORIO_RAIZ / "data" / "caracteres_completo")
        nomes = [str(letras[np.argmax(T, axis=1) == k][0]) for k in range(T.shape[1])]
        executar_validacao_cruzada(nomes)
        executar_ambiente_dificil()
        print(f"\nTempo total: {time.perf_counter() - t0:.1f}s | arquivos em {PASTA_SAIDA}")


if __name__ == "__main__":
    main()
