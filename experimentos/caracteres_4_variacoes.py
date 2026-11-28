"""
Passo 4 de 4 (CARACTERES COMPLETO): tempo de treino e matrizes de confusão em condições diferentes.

Slide 9: hardware e tempo de treino mudando p, alpha e o número de épocas.
Slide 12: matrizes de confusão do mesmo teste em condições diferentes (com e sem parada antecipada,
rede pequena e passo grande demais).

Os treinos rodam um de cada vez, num processo só, para os tempos poderem ser comparados.
A divisão é a mesma do modelo final: 936 treino / 182 validação / 208 teste (seed 50).
O teste aqui só é usado para comparar as condições, nenhuma escolha é feita com ele.
"""

from pathlib import Path
import csv
import json
import os
import platform
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DIRETORIO_RAIZ = Path(__file__).resolve().parent.parent
if str(DIRETORIO_RAIZ) not in sys.path:
    sys.path.insert(0, str(DIRETORIO_RAIZ))

import matplotlib.pyplot as plt
import numpy as np

from mlp.dados import adicionar_bias, carregar_caracteres_completo, dividir_estratificado, ajustar_alvo
from mlp.metricas import calcular_acuracia, extrair_classes_reais, matriz_confusao, prever_classes_mlp
from mlp.mlp import MLP, erro_quadratico
from mlp.visualizacao import (
    LoggerAbas,
    PASTA_RESULTADOS,
    _salvar_figura_caminho,
    plotar_matriz_confusao_completa,
    plotar_matrizes_lado_a_lado,
)


# Configuração
CPU_NOME = "AMD Ryzen 5 7600 6-Core Processor 3.80 GHz"   # visto no Gerenciador de Tarefas

SEED = 50
N_TREINO, N_VAL, N_TESTE = 36, 7, 8            # por letra -> 936 / 182 / 208
PACIENCIA = 30
EPOCAS_MAX = 500

# Configuração do modelo final (passo 3), cada grade abaixo muda só um fator por vez
P_BASE, ALPHA_BASE, ATIVACAO_BASE = 60, 0.05, "sigmoide_bipolar"

GRADE_P = (10, 30, 60, 90, 120)                 # com parada antecipada, alpha = 0.05
GRADE_ALPHA = (0.01, 0.02, 0.05, 0.1)           # com parada antecipada, p = 60
GRADE_EPOCAS = (25, 50, 100, 200, 500)          # sem parada antecipada, p = 60, alpha = 0.05

PASTA_SAIDA = PASTA_RESULTADOS / "caracteres_completo" / "variacoes"


def descrever_hardware():
    # Informações da máquina, para o slide 9
    return dict(
        cpu=CPU_NOME,
        nucleos_logicos=os.cpu_count(),
        sistema=f"{platform.system()} {platform.release()}",
        python=platform.python_version(),
        numpy=np.__version__,
        observacao="treinos em 1 processo, um de cada vez, só CPU",
    )


def executar():
    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)

    hw = descrever_hardware()
    print("=== HARDWARE ===")
    for chave, valor in hw.items():
        print(f"  {chave:<16}: {valor}")
    with open(PASTA_SAIDA / "hardware.json", "w", encoding="utf-8") as f:
        json.dump(hw, f, indent=2, ensure_ascii=False)

    # Dados e divisão (iguais aos do modelo final)
    X, T, letras = carregar_caracteres_completo(DIRETORIO_RAIZ / "data" / "caracteres_completo")
    nomes = [str(letras[np.argmax(T, axis=1) == k][0]) for k in range(T.shape[1])]
    idx_tr, idx_val, idx_te = dividir_estratificado(letras, N_TREINO, N_VAL, N_TESTE, SEED)
    X_tr, X_val, X_te = adicionar_bias(X[idx_tr]), adicionar_bias(X[idx_val]), adicionar_bias(X[idx_te])
    T_tr, T_val, T_te = T[idx_tr], T[idx_val], T[idx_te]
    reais_tr, reais_val, reais_te = extrair_classes_reais(T_tr), extrair_classes_reais(T_val), extrair_classes_reais(T_te)
    print(f"\nDivisão: treino {len(idx_tr)} | validação {len(idx_val)} | teste {len(idx_te)}")

    # Guarda o que já foi treinado, para não treinar duas vezes a mesma configuração
    ja_treinados = {}

    def treinar(p=P_BASE, alpha=ALPHA_BASE, ativacao=ATIVACAO_BASE, epocas=EPOCAS_MAX, parada=True):
        chave = (p, alpha, ativacao, epocas, parada)
        if chave in ja_treinados:
            return ja_treinados[chave]

        mlp = MLP(n_entradas=X.shape[1], n_escondidos=p, n_saidas=T.shape[1], ativacao=ativacao,
                  alpha=alpha, epocas_max=epocas, seed=SEED, limite_pesos="auto")
        t_tr = ajustar_alvo(T_tr, mlp.faixa_saida)

        t0 = time.perf_counter()
        if parada:
            hist = mlp.treinar(X_tr, t_tr, X_val, ajustar_alvo(T_val, mlp.faixa_saida), paciencia=PACIENCIA)
        else:
            hist = mlp.treinar(X_tr, t_tr)          # sem validação, roda todas as épocas
        tempo = time.perf_counter() - t0

        if parada:
            melhor_epoca = mlp.melhor_epoca + 1
            tipo = "ES"
        else:
            melhor_epoca = len(hist)
            tipo = "fixo"

        saidas_te = mlp.saidas(X_te)
        previstas_te = np.argmax(saidas_te, axis=1)
        r = dict(
            p=p, alpha=alpha, ativacao=ativacao, parada_antecipada=parada,
            epocas_executadas=len(hist),
            melhor_epoca=melhor_epoca,
            tempo_s=round(tempo, 2),
            ms_por_epoca=round(1000 * tempo / len(hist), 1),
            acc_treino=round(calcular_acuracia(reais_tr, prever_classes_mlp(mlp, X_tr)), 2),
            acc_val=round(calcular_acuracia(reais_val, prever_classes_mlp(mlp, X_val)), 2),
            acc_teste=round(calcular_acuracia(reais_te, previstas_te), 2),
            erro_teste=round(erro_quadratico(ajustar_alvo(T_te, mlp.faixa_saida), saidas_te) / len(T_te), 5),
            cm=matriz_confusao(reais_te, previstas_te, n_classes=T.shape[1]),
        )
        print(f"  p={p:<4} alpha={alpha:<5} {ativacao:<17} {tipo:<4} | "
              f"épocas={r['epocas_executadas']:>3} (melhor {r['melhor_epoca']:>3}) | tempo={r['tempo_s']:6.2f} s "
              f"({r['ms_por_epoca']:5.1f} ms/época) | val={r['acc_val']:5.1f}% | teste={r['acc_teste']:5.1f}% "
              f"| erro teste={r['erro_teste']:.4f}")
        ja_treinados[chave] = r
        return r

    # Slide 9: tempo x neurônios, tempo x alpha e tempo x épocas
    print("\n=== TEMPO x NEURÔNIOS NA CAMADA ESCONDIDA (alpha = 0.05, parada antecipada) ===")
    res_p = [treinar(p=p) for p in GRADE_P]

    print("\n=== TEMPO x TAXA DE APRENDIZADO (p = 60, parada antecipada) ===")
    res_alpha = [treinar(alpha=a) for a in GRADE_ALPHA]

    print("\n=== TEMPO x NÚMERO DE ÉPOCAS (p = 60, alpha = 0.05, sem parada antecipada) ===")
    res_ep = [treinar(epocas=e, parada=False) for e in GRADE_EPOCAS]

    # Slide 12: as mesmas 208 letras de teste em condições diferentes
    print("\n=== CONDIÇÕES PARA AS MATRIZES DE CONFUSÃO ===")
    condicoes = [
        ("Com parada antecipada (modelo final)", treinar()),
        ("Sem parada antecipada (500 épocas)", treinar(epocas=500, parada=False)),
        ("Rede pequena (p = 10)", treinar(p=10)),
        ("Passo grande demais (tanh, alpha = 0.1)", treinar(ativacao="tanh", alpha=0.1)),
    ]

    # Arquivos de saída
    colunas = ["grupo", "p", "alpha", "ativacao", "parada_antecipada", "epocas_executadas", "melhor_epoca",
               "tempo_s", "ms_por_epoca", "acc_treino", "acc_val", "acc_teste", "erro_teste"]
    with open(PASTA_SAIDA / "tempo_execucao.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(colunas)
        for grupo, lista in (("neuronios", res_p), ("taxa_aprendizado", res_alpha), ("epocas_fixas", res_ep)):
            for r in lista:
                w.writerow([grupo] + [r[c] for c in colunas[1:]])

    pasta_cm = PASTA_SAIDA / "matrizes"
    pasta_cm.mkdir(exist_ok=True)
    print("\n=== RESUMO DAS MATRIZES (mesmo teste de 208 letras) ===")
    for i, (titulo, r) in enumerate(condicoes, start=1):
        print(f"  {i}. {titulo:<42} acurácia = {r['acc_teste']:5.1f}% | erro = {r['erro_teste']:.4f} | "
              f"épocas = {r['epocas_executadas']}")
        plotar_matriz_confusao_completa(r["cm"], nomes, r["acc_teste"], pasta_cm / f"matriz_{i}.png",
                                        titulo=f"{titulo} — {r['acc_teste']:.1f}%")
        np.savetxt(pasta_cm / f"matriz_{i}.csv", r["cm"], fmt="%d", delimiter=",")
    plotar_matrizes_lado_a_lado(
        [r["cm"] for _, r in condicoes],
        [f"{i}. {t} — {r['acc_teste']:.1f}%" for i, (t, r) in enumerate(condicoes, start=1)],
        nomes, PASTA_SAIDA / "matrizes_condicoes.png",
        titulo="Matrizes de confusão no mesmo teste (208 letras) em condições diferentes",
    )

    plotar_tempos(res_p, res_alpha, res_ep, PASTA_SAIDA / "tempo_treino.png")
    print(f"\nArquivos gravados em: {PASTA_SAIDA}")


def plotar_tempos(res_p, res_alpha, res_ep, caminho):
    # Três gráficos do slide 9: tempo x p, tempo x alpha e tempo x épocas (com a acurácia de teste)
    fig, eixos = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)

    def barras(ax, rotulos, lista, titulo, xlabel):
        tempos = [r["tempo_s"] for r in lista]
        barras_ = ax.bar(rotulos, tempos, color="#1976d2")
        for b, r in zip(barras_, lista):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{r['epocas_executadas']} ép.\n{r['acc_teste']:.0f}%",
                    ha="center", va="bottom", fontsize=8)
        ax.set_title(titulo, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("tempo de treino (s)")
        ax.set_ylim(0, max(tempos) * 1.3)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    barras(eixos[0], [str(r["p"]) for r in res_p], res_p, "Neurônios escondidos × tempo", "p (com parada antecipada)")
    barras(eixos[1], [str(r["alpha"]) for r in res_alpha], res_alpha, "Taxa de aprendizado × tempo", "alpha (p = 60)")

    ax = eixos[2]
    ep = [r["epocas_executadas"] for r in res_ep]
    ax.plot(ep, [r["tempo_s"] for r in res_ep], "o-", color="#1976d2", linewidth=2, label="tempo (s)")
    ax.set_xlabel("épocas fixas (sem parada antecipada)")
    ax.set_ylabel("tempo de treino (s)")
    ax.set_title("Épocas × tempo", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax2 = ax.twinx()
    ax2.plot(ep, [r["acc_teste"] for r in res_ep], "s--", color="#e65100", label="acurácia teste (%)")
    ax2.set_ylabel("acurácia no teste (%)")
    ax2.set_ylim(80, 100)
    ax.legend(loc="upper left", fontsize=8)
    ax2.legend(loc="lower right", fontsize=8)
    fig.suptitle(f"Tempo de treino — {CPU_NOME} (1 processo)", fontsize=12, fontweight="bold")
    return _salvar_figura_caminho(fig, caminho, fechar=True)


def main():
    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
    with LoggerAbas(PASTA_SAIDA / "caracteres_4_variacoes.txt"):
        executar()


if __name__ == "__main__":
    main()
