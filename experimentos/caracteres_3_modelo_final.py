"""
Passo 3 de 4 (CARACTERES COMPLETO): modelo final, o que aparece no vídeo.

Configuração escolhida nos estudos do passo 2 (que nunca usaram o teste):
sigmoide bipolar, 26 saídas (uma por letra) com alvos -1/1, com bias, p = 60, alpha = 0.05,
pesos iniciais "auto" e parada antecipada com paciência 30 (máximo 500 épocas).

1. Modelo principal: 36 treino / 7 validação / 8 teste por letra (936 / 182 / 208), seed 50.
   Testado no teste oficial (208 imagens do X.npy) e nos dois CSVs que o grupo criou:
   novos testes (260, letras deslocadas e com ruído) e novas fontes (258).
2. O mesmo modelo treinado com 5 seeds (50 a 54), para ver o quanto o resultado varia.
   O teste oficial fica sempre o mesmo; só muda a divisão entre treino e validação.
3. Complemento: treino com a base inteira (1144 treino / 182 validação, sem teste oficial),
   avaliado só nos CSVs do grupo, para ver se mais dados de treino ajudam.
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
from matplotlib.gridspec import GridSpec
import numpy as np

from mlp.dados import (
    adicionar_bias,
    carregar_caracteres_completo,
    carregar_novos_testes_caracteres,
    dividir_estratificado,
    ajustar_alvo,
)
from mlp.metricas import calcular_acuracia, extrair_classes_reais, matriz_confusao, prever_classes_mlp
from mlp.mlp import MLP, erro_quadratico
from mlp.persistencia import (
    salvar_erros,
    salvar_experimento,
    salvar_hiperparametros,
    salvar_indices_divisao,
    salvar_matriz_confusao,
    salvar_pesos,
    salvar_saidas_teste,
)
from mlp.visualizacao import (
    LoggerAbas,
    PASTA_RESULTADOS,
    _salvar_figura_caminho,
    plotar_acuracia_por_letra,
    plotar_amostras_caracteres_completo,
    plotar_convergencia_pesos,
    plotar_curva_erro_validacao,
    plotar_erros_teste_completo,
    plotar_matriz_confusao_completa,
    salvar_comparacao_3colunas_completo,
)


# Configuração escolhida nos estudos (passo 2)
SEED_PRINCIPAL = 50
SEEDS_AVALIACAO = (50, 51, 52, 53, 54)

ATIVACAO = "sigmoide_bipolar"
N_ESCONDIDOS = 60
ALPHA = 0.05
EPOCAS_MAX = 500
PACIENCIA = 30
MIN_DELTA = 1e-4
LIMITE_PESOS = "auto"
INICIALIZACAO = "uniforme"
USAR_BIAS = True

N_TREINO_PRINC, N_VAL_PRINC, N_TESTE_PRINC = 36, 7, 8      # 936 / 182 / 208
N_TREINO_COMP, N_VAL_COMP, N_TESTE_COMP = 44, 7, 0        # 1144 / 182 / 0 (a base inteira)

PASTA_SAIDA_FINAL = PASTA_RESULTADOS / "caracteres_completo" / "modelo_final"
MOSTRAR_GRAFICOS = False


def erro_quadratico_medio(saidas, T, faixa):
    # Mesmo erro do treino (erro_quadratico, em mlp.py), dividido pelo número de amostras
    # para dar para comparar treino, validação e teste, que têm tamanhos diferentes
    alvo = ajustar_alvo(T, faixa)
    return erro_quadratico(alvo, saidas) / len(saidas)


def criar_mlp(n_entradas, n_classes, seed):
    # A mesma configuração em todos os treinos, só a seed muda
    return MLP(
        n_entradas=n_entradas,
        n_escondidos=N_ESCONDIDOS,
        n_saidas=n_classes,
        ativacao=ATIVACAO,
        alpha=ALPHA,
        epocas_max=EPOCAS_MAX,
        seed=seed,
        limite_pesos=LIMITE_PESOS,
        inicializacao=INICIALIZACAO,
        usar_bias=USAR_BIAS,
    )


def avaliar_conjunto(mlp, X_eval_sem_bias, T_eval, X_treino_sem_bias, nomes):
    # Passa o conjunto pela rede e calcula acurácia, erro, matriz de confusão e as letras mais erradas
    saidas = mlp.saidas(adicionar_bias(X_eval_sem_bias))
    reais = extrair_classes_reais(T_eval)
    previstas = np.argmax(saidas, axis=1)
    cm = matriz_confusao(reais, previstas, n_classes=len(nomes))
    acertos = reais == previstas

    # Imagens que não aparecem iguais no treino (a base tem imagens repetidas)
    vistos_treino = {x.tobytes() for x in X_treino_sem_bias}
    ineditas = np.array([x.tobytes() not in vistos_treino for x in X_eval_sem_bias])

    # Acurácia de cada letra e os pares de letras que a rede mais confunde
    acc_por_letra = np.diag(cm) / cm.sum(axis=1) * 100.0
    piores = np.argsort(acc_por_letra)[:5]
    piores_letras = [f"{nomes[k]} ({int(cm[k, k])}/{int(cm[k].sum())} = {acc_por_letra[k]:.0f}%)" for k in piores]

    fora = cm.copy()
    np.fill_diagonal(fora, 0)
    pares = sorted(((int(fora[i, j]), nomes[i], nomes[j]) for i, j in zip(*np.nonzero(fora))), reverse=True)[:5]
    confusoes = [f"{a}->{b} ({n}x)" for n, a, b in pares]

    return dict(
        saidas=saidas,
        reais=reais,
        previstas=previstas,
        cm=cm,
        erro_medio=erro_quadratico_medio(saidas, T_eval, mlp.faixa_saida),
        n_total=len(reais),
        n_acertos=int(acertos.sum()),
        n_erros=int((~acertos).sum()),
        acc=calcular_acuracia(reais, previstas),
        n_ineditas=int(ineditas.sum()),
        n_acertos_ineditas=int(acertos[ineditas].sum()),
        acc_ineditas=calcular_acuracia(reais[ineditas], previstas[ineditas]),
        acc_por_letra=acc_por_letra,
        piores_letras=piores_letras,
        confusoes=confusoes,
    )


def resumir_5_seeds(rodadas, conjunto):
    # Média, desvio, mínimo e máximo da acurácia nas 5 seeds
    valores = np.array([r["avaliacoes"][conjunto]["acc"] for r in rodadas], dtype=float)
    return dict(
        valores=valores,
        media=float(np.mean(valores)),
        desvio=float(np.std(valores, ddof=1)),
        minimo=float(np.min(valores)),
        maximo=float(np.max(valores)),
    )


def imprimir_relatorio_conjunto(nome, av, resumo_5seeds):
    print(f"\n--- {nome} ({av['n_total']} amostras) ---")
    print(f"  Acurácia (seed 50)  : {av['acc']:5.1f}% ({av['n_acertos']}/{av['n_total']})")
    print(
        f"  Média nas 5 seeds   : {resumo_5seeds['media']:.2f} ± {resumo_5seeds['desvio']:.2f}% "
        f"(de {resumo_5seeds['minimo']:.1f}% a {resumo_5seeds['maximo']:.1f}%)"
    )
    print(f"  Erro quadrático     : {av['erro_medio']:.5f} por amostra (mesmo erro do treino)")
    print(f"  Só nas inéditas     : {av['acc_ineditas']:5.1f}% ({av['n_acertos_ineditas']}/{av['n_ineditas']})")
    print("  Letras mais difíceis: " + ", ".join(av["piores_letras"]))
    if av["confusoes"]:
        print("  Confusões principais: " + ", ".join(av["confusoes"]))


def treinar_rodada(seed, idx_tr, idx_val, X_orig, T_orig, reais_orig, mostrar_progresso):
    # Treina uma MLP com a divisão informada e devolve a rede e os números do treino
    X_tr_b = adicionar_bias(X_orig[idx_tr])
    X_val_b = adicionar_bias(X_orig[idx_val])
    mlp = criar_mlp(X_orig.shape[1], T_orig.shape[1], seed=seed)

    # Só a seed 50 mostra o progresso no console (as outras rodam em silêncio)
    if mostrar_progresso:
        verbose = 10
    else:
        verbose = 0

    t0 = time.perf_counter()
    hist = mlp.treinar(
        X_tr_b, ajustar_alvo(T_orig[idx_tr], mlp.faixa_saida),
        X_val_b, ajustar_alvo(T_orig[idx_val], mlp.faixa_saida),
        paciencia=PACIENCIA, min_delta=MIN_DELTA, verbose=verbose,
    )
    tempo_s = time.perf_counter() - t0

    return dict(
        seed=seed, mlp=mlp, hist=hist, idx_tr=idx_tr, idx_val=idx_val,
        melhor_epoca=mlp.melhor_epoca + 1, tempo_s=tempo_s,
        acc_tr=calcular_acuracia(reais_orig[idx_tr], prever_classes_mlp(mlp, X_tr_b)),
        acc_val=calcular_acuracia(reais_orig[idx_val], prever_classes_mlp(mlp, X_val_b)),
    )


def plotar_comparativo_desempenho_final(rodadas_princ, rodadas_comp, nomes, caminho_saida, fechar=True):
    # Esquerda: acurácia média nas 5 seeds (com o desvio) nos três conjuntos,
    # comparando o modelo principal (936 de treino) com o complemento (1144 de treino)
    # Direita: acurácia de cada letra no modelo principal (seed 50)
    fig = plt.figure(figsize=(16.5, 5.7), constrained_layout=True)
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.05, 1.45])

    ax1 = fig.add_subplot(gs[0, 0])
    conjuntos = [
        ("Teste Oficial\n(208)", "teste_oficial"),
        ("Novos Testes\n(260)", "novos_testes"),
        ("Novas Fontes\n(258)", "fontes_novos_testes"),
    ]
    x = np.arange(len(conjuntos)) * 1.48
    largura = 0.46

    med_p = [resumir_5_seeds(rodadas_princ, ch)["media"] for _, ch in conjuntos]
    dp_p = [resumir_5_seeds(rodadas_princ, ch)["desvio"] for _, ch in conjuntos]
    s50_p = [rodadas_princ[0]["avaliacoes"][ch]["acc"] for _, ch in conjuntos]

    # O complemento não tem teste oficial (treinou com a base inteira)
    med_c = [resumir_5_seeds(rodadas_comp, ch)["media"] for _, ch in conjuntos[1:]]
    dp_c = [resumir_5_seeds(rodadas_comp, ch)["desvio"] for _, ch in conjuntos[1:]]
    s50_c = [rodadas_comp[0]["avaliacoes"][ch]["acc"] for _, ch in conjuntos[1:]]

    b_p0 = ax1.bar(
        [x[0]], [med_p[0]], largura, yerr=[dp_p[0]], capsize=5,
        color="#1565c0", edgecolor="#0d47a1", alpha=0.88,
        error_kw=dict(ecolor="#0d47a1", lw=1.6),
        label="Modelo Principal — 936 treino (média ± DP, 5 seeds)",
    )
    b_p = ax1.bar(
        x[1:] - largura / 2, med_p[1:], largura, yerr=dp_p[1:], capsize=5,
        color="#1565c0", edgecolor="#0d47a1", alpha=0.88,
        error_kw=dict(ecolor="#0d47a1", lw=1.6),
    )
    b_c = ax1.bar(
        x[1:] + largura / 2, med_c, largura, yerr=dp_c, capsize=5,
        color="#78909c", edgecolor="#37474f", alpha=0.88,
        error_kw=dict(ecolor="#263238", lw=1.6),
        label="Complemento — 1144 treino (média ± DP, 5 seeds)",
    )

    # Losango amarelo = resultado da seed 50, que é a execução mostrada no vídeo
    xs_s50_p = np.concatenate([[x[0]], x[1:] - largura / 2])
    ax1.scatter(xs_s50_p, s50_p, marker="D", s=44, color="#ffca28", edgecolor="#263238",
                linewidth=1.1, zorder=5, label="Execução do vídeo (seed=50)")
    ax1.scatter(x[1:] + largura / 2, s50_c, marker="D", s=44, color="#ffca28",
                edgecolor="#263238", linewidth=1.1, zorder=5)

    # Textos acima das barras
    ax1.text(
        b_p0[0].get_x() + b_p0[0].get_width() / 2,
        max(med_p[0] + dp_p[0], s50_p[0]) + 1.0,
        f"{med_p[0]:.1f}±{dp_p[0]:.1f}%\ns50: {s50_p[0]:.1f}%",
        ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0d47a1",
    )
    for i, bar in enumerate(b_p):
        topo = max(med_p[i + 1] + dp_p[i + 1], s50_p[i + 1]) + 1.0
        ax1.text(
            bar.get_x() + bar.get_width() * 0.42, topo,
            f"{med_p[i + 1]:.1f}±{dp_p[i + 1]:.1f}%\ns50: {s50_p[i + 1]:.1f}%",
            ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#0d47a1",
        )
    for i, bar in enumerate(b_c):
        topo = max(med_c[i] + dp_c[i], s50_c[i]) + 1.0
        diferenca = med_c[i] - med_p[i + 1]
        ax1.text(
            bar.get_x() + bar.get_width() * 0.58, topo,
            f"{med_c[i]:.1f}±{dp_c[i]:.1f}%\ns50: {s50_c[i]:.1f}%",
            ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#37474f",
        )
        topo_dif = max(med_p[i + 1] + dp_p[i + 1], med_c[i] + dp_c[i], s50_p[i + 1], s50_c[i]) + 6.9
        ax1.text(
            x[i + 1], topo_dif, f"diferença: {diferenca:+.1f} pontos",
            ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#37474f",
            bbox=dict(boxstyle="round,pad=0.18", fc="#eceff1", ec="#cfd8dc"),
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([c[0] for c in conjuntos], fontsize=9.8, fontweight="bold")
    ax1.set_ylim(55, 125)                       # espaço extra só para os textos e a legenda
    ax1.set_yticks(range(60, 101, 10))         # o eixo de acurácia para em 100%
    ax1.set_ylabel("Acurácia (%)", fontsize=10.5)
    ax1.set_title("Principal (936 treino) vs Complemento (1144 treino)", fontsize=11.2, fontweight="bold")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax1.legend(loc="upper left", fontsize=8.0, framealpha=0.95)

    ax2 = fig.add_subplot(gs[0, 1])
    av_p50 = rodadas_princ[0]["avaliacoes"]
    matriz_letras = np.vstack([
        av_p50["teste_oficial"]["acc_por_letra"],
        av_p50["novos_testes"]["acc_por_letra"],
        av_p50["fontes_novos_testes"]["acc_por_letra"],
    ])
    rotulos_y = [
        f"Teste Oficial ({av_p50['teste_oficial']['acc']:.1f}%)",
        f"Novos Testes ({av_p50['novos_testes']['acc']:.1f}%)",
        f"Novas Fontes ({av_p50['fontes_novos_testes']['acc']:.1f}%)",
    ]
    im = ax2.imshow(matriz_letras, cmap="YlGn", vmin=35, vmax=100, aspect="auto", interpolation="nearest")
    ax2.set_xticks(range(len(nomes)))
    ax2.set_xticklabels(nomes, fontsize=9, fontweight="bold")
    ax2.set_yticks(range(3))
    ax2.set_yticklabels(rotulos_y, fontsize=9.5, fontweight="bold")
    ax2.set_xlabel("Letra (A–Z)", fontsize=10.5)
    ax2.set_title("Acurácia por Letra (%) — Modelo Principal (936 treino, seed=50)", fontsize=11.2, fontweight="bold")

    for r in range(matriz_letras.shape[0]):
        for c in range(matriz_letras.shape[1]):
            valor = matriz_letras[r, c]
            if valor >= 78:
                cor_texto = "white"
            else:
                cor_texto = "#1a1a1a"
            ax2.text(c, r, f"{valor:.0f}", ha="center", va="center", fontsize=7.6,
                     fontweight="bold", color=cor_texto)

    fig.colorbar(im, ax=ax2, fraction=0.025, pad=0.02, label="Acurácia (%)")
    fig.suptitle(
        "Avaliação Final — MLP Sigmoide Bipolar (p=60, α=0,05, Com Bias, One-Hot 26)",
        fontsize=13,
        fontweight="bold",
    )
    return _salvar_figura_caminho(fig, caminho_saida, fechar=fechar)


def salvar_graficos_e_3colunas_subconjunto(pasta_sub, nome_curto, desc_conjunto, X_orig, T_orig,
                                           idx_tr, idx_eval, X_ext_sem_bias, T_ext, nomes, av,
                                           titulo_modelo, fechar_figuras, nome_csv_ext=None):
    # Gráficos (matriz, acurácia por letra, letras erradas) e o arquivo de 3 colunas de um conjunto
    # O teste oficial usa os índices do X.npy; os CSVs do grupo vêm em X_ext_sem_bias
    pasta_sub.mkdir(parents=True, exist_ok=True)
    eh_externo = X_ext_sem_bias is not None
    if eh_externo:
        X_erros = X_ext_sem_bias
    else:
        X_erros = X_orig[idx_eval]

    if eh_externo:
        # O teste oficial já tem saidas_teste.csv e matriz_confusao.csv na raiz da pasta;
        # só os conjuntos do grupo precisam dos seus próprios arquivos
        salvar_saidas_teste(pasta_sub, idx_eval, av["reais"], av["previstas"], av["saidas"], nomes)
        salvar_matriz_confusao(pasta_sub, av["cm"], nomes)
    plotar_matriz_confusao_completa(
        av["cm"], nomes, av["acc"],
        pasta_sub / f"matriz_confusao_{nome_curto}.png",
        fechar=fechar_figuras,
        titulo=f"Matriz de Confusão — {desc_conjunto} ({av['n_total']} amostras) — {av['acc']:.1f}%",
    )
    plotar_acuracia_por_letra(
        av["cm"], nomes, av["acc"],
        pasta_sub / f"acuracia_por_letra_{nome_curto}.png",
        fechar=fechar_figuras,
        titulo=f"Acurácia por Letra — {desc_conjunto} ({av['acc']:.1f}%)",
    )
    plotar_erros_teste_completo(
        X_erros, av["reais"], av["previstas"], av["saidas"], nomes, idx_eval,
        pasta_sub / f"erros_{nome_curto}.png",
        max_amostras=30, fechar=fechar_figuras,
        titulo=f"Amostras Erradas — {desc_conjunto}",
    )

    if eh_externo:
        idx_tr_local = np.arange(len(idx_tr))
        salvar_comparacao_3colunas_completo(
            X_orig[idx_tr], T_orig[idx_tr], nomes, idx_tr_local, idx_eval, av["saidas"],
            pasta_sub / f"previsoes_3colunas_{nome_curto}.txt",
            titulo_modelo=titulo_modelo,
            X_teste_ext=X_ext_sem_bias, T_teste_ext=T_ext, nome_origem_ext=nome_csv_ext,
        )
    else:
        salvar_comparacao_3colunas_completo(
            X_orig, T_orig, nomes, idx_tr, idx_eval, av["saidas"],
            pasta_sub / f"previsoes_3colunas_{nome_curto}.txt",
            titulo_modelo=titulo_modelo,
        )


def executar(pasta_saida=None):
    t_inicio = time.perf_counter()
    if pasta_saida is None:
        pasta_saida = PASTA_SAIDA_FINAL
    else:
        pasta_saida = Path(pasta_saida)
    pasta_saida.mkdir(parents=True, exist_ok=True)
    pasta_dados = DIRETORIO_RAIZ / "data" / "caracteres_completo"
    fechar_figuras = not MOSTRAR_GRAFICOS

    print("=" * 88)
    print("MODELO FINAL — CARACTERES COMPLETO (10x12, 26 LETRAS)")
    print("=" * 88)
    print(f"  Modelo principal: 936 treino / 182 validação / 208 teste (seed {SEED_PRINCIPAL})")
    print("  Complemento     : 1144 treino / 182 validação, avaliado só nos CSVs do grupo")
    print(
        f"  Configuração    : {ATIVACAO}, 26 saídas, bias={USAR_BIAS}, p={N_ESCONDIDOS}, "
        f"pesos iniciais {INICIALIZACAO} ({LIMITE_PESOS}), alpha={ALPHA}, "
        f"paciência={PACIENCIA}, máximo de {EPOCAS_MAX} épocas"
    )

    # 1. Dados: a base original (X.npy) e os dois CSVs criados pelo grupo
    X_orig, T_orig, letras_orig = carregar_caracteres_completo(pasta_dados)
    nomes = [str(letras_orig[np.argmax(T_orig, axis=1) == k][0]) for k in range(T_orig.shape[1])]
    reais_orig = extrair_classes_reais(T_orig)

    X_novos, T_novos, _ = carregar_novos_testes_caracteres(
        pasta_dados / "caracteres_completo_novos_testes.csv", nomes_classes=nomes
    )
    X_fontes, T_fontes, _ = carregar_novos_testes_caracteres(
        pasta_dados / "caracteres_fontes_novos_testes.csv", nomes_classes=nomes
    )

    # Divisão da seed 50: o teste oficial (208) é sempre esse
    # As outras seeds sorteiam treino e validação só dentro das 1118 que sobram
    idx_tr_50, idx_val_50, idx_te_oficial = dividir_estratificado(
        letras_orig, N_TREINO_PRINC, N_VAL_PRINC, N_TESTE_PRINC, seed=SEED_PRINCIPAL
    )
    idx_dev = np.sort(np.concatenate([idx_tr_50, idx_val_50]))

    set_orig = {x.tobytes() for x in X_orig}
    print("\n=== CONJUNTOS ===")
    print(f"  Base original (X.npy)            : {len(X_orig)} amostras (1118 treino+validação + 208 teste)")
    print(
        f"  caracteres_completo_novos_testes : {len(X_novos)} amostras (10 por letra) | "
        f"iguais a alguma do X.npy = {sum(x.tobytes() in set_orig for x in X_novos)}"
    )
    print(
        f"  caracteres_fontes_novos_testes   : {len(X_fontes)} amostras (3 a 11 por letra) | "
        f"iguais a alguma do X.npy = {sum(x.tobytes() in set_orig for x in X_fontes)}"
    )

    # 2. Modelo principal, treinado com as 5 seeds
    print("\n" + "=" * 88)
    print("MODELO PRINCIPAL (936 treino / 182 validação, seeds 50 a 54)")
    print("=" * 88)
    rodadas_princ = []
    for seed in SEEDS_AVALIACAO:
        if seed == SEED_PRINCIPAL:
            idx_tr, idx_val = idx_tr_50, idx_val_50
        else:
            rel_tr, rel_val, _ = dividir_estratificado(
                letras_orig[idx_dev], N_TREINO_PRINC, N_VAL_PRINC, 0, seed=seed
            )
            idx_tr, idx_val = idx_dev[rel_tr], idx_dev[rel_val]

        rodada = treinar_rodada(seed, idx_tr, idx_val, X_orig, T_orig, reais_orig,
                                mostrar_progresso=(seed == SEED_PRINCIPAL))
        mlp = rodada["mlp"]
        rodada["avaliacoes"] = dict(
            teste_oficial=avaliar_conjunto(mlp, X_orig[idx_te_oficial], T_orig[idx_te_oficial], X_orig[idx_tr], nomes),
            novos_testes=avaliar_conjunto(mlp, X_novos, T_novos, X_orig[idx_tr], nomes),
            fontes_novos_testes=avaliar_conjunto(mlp, X_fontes, T_fontes, X_orig[idx_tr], nomes),
        )
        av = rodada["avaliacoes"]
        print(
            f"  seed={seed} | melhor época {rodada['melhor_epoca']:2d} de {len(rodada['hist']):2d} "
            f"({rodada['tempo_s']:.2f}s) | treino={rodada['acc_tr']:.1f}% | val={rodada['acc_val']:.1f}% | "
            f"teste={av['teste_oficial']['acc']:.1f}% | novos testes={av['novos_testes']['acc']:.1f}% | "
            f"novas fontes={av['fontes_novos_testes']['acc']:.1f}%"
        )
        rodadas_princ.append(rodada)

    r_p50 = rodadas_princ[0]
    m50 = r_p50["mlp"]
    erro_tr50 = erro_quadratico_medio(m50.saidas(adicionar_bias(X_orig[r_p50["idx_tr"]])), T_orig[r_p50["idx_tr"]], m50.faixa_saida)
    erro_val50 = erro_quadratico_medio(m50.saidas(adicionar_bias(X_orig[r_p50["idx_val"]])), T_orig[r_p50["idx_val"]], m50.faixa_saida)
    erro_te50 = r_p50["avaliacoes"]["teste_oficial"]["erro_medio"]
    print("\n=== ERRO QUADRÁTICO POR AMOSTRA (seed 50, pesos da melhor época) ===")
    print(f"  Treino (936)        : {erro_tr50:.5f}")
    print(f"  Validação (182)     : {erro_val50:.5f}")
    print(f"  Teste oficial (208) : {erro_te50:.5f}")
    print(f"  Convergência dos pesos: ||ΔV|| caiu de {m50.hist_delta_V[0]:.3f} (época 1) para "
          f"{m50.hist_delta_V[-1]:.3f} (época {len(m50.hist_delta_V)}); "
          f"||ΔW|| de {m50.hist_delta_W[0]:.3f} para {m50.hist_delta_W[-1]:.3f}")

    res5_p = {
        ch: resumir_5_seeds(rodadas_princ, ch)
        for ch in ("teste_oficial", "novos_testes", "fontes_novos_testes")
    }
    imprimir_relatorio_conjunto("Modelo Principal — Teste Oficial", r_p50["avaliacoes"]["teste_oficial"], res5_p["teste_oficial"])
    imprimir_relatorio_conjunto("Modelo Principal — Novos Testes", r_p50["avaliacoes"]["novos_testes"], res5_p["novos_testes"])
    imprimir_relatorio_conjunto("Modelo Principal — Novas Fontes", r_p50["avaliacoes"]["fontes_novos_testes"], res5_p["fontes_novos_testes"])

    # 3. Complemento: treino com a base inteira (sem teste oficial), também com 5 seeds
    print("\n" + "=" * 88)
    print("COMPLEMENTO COM A BASE INTEIRA (1144 treino / 182 validação, seeds 50 a 54)")
    print("=" * 88)
    rodadas_comp = []
    for seed in SEEDS_AVALIACAO:
        idx_tr_c, idx_val_c, _ = dividir_estratificado(
            letras_orig, N_TREINO_COMP, N_VAL_COMP, N_TESTE_COMP, seed=seed
        )
        rodada = treinar_rodada(seed, idx_tr_c, idx_val_c, X_orig, T_orig, reais_orig,
                                mostrar_progresso=(seed == SEED_PRINCIPAL))
        mlp_c = rodada["mlp"]
        rodada["avaliacoes"] = dict(
            novos_testes=avaliar_conjunto(mlp_c, X_novos, T_novos, X_orig[idx_tr_c], nomes),
            fontes_novos_testes=avaliar_conjunto(mlp_c, X_fontes, T_fontes, X_orig[idx_tr_c], nomes),
        )
        av_c = rodada["avaliacoes"]
        print(
            f"  seed={seed} | melhor época {rodada['melhor_epoca']:2d} de {len(rodada['hist']):2d} "
            f"({rodada['tempo_s']:.2f}s) | treino={rodada['acc_tr']:.1f}% | val={rodada['acc_val']:.1f}% | "
            f"novos testes={av_c['novos_testes']['acc']:.1f}% | novas fontes={av_c['fontes_novos_testes']['acc']:.1f}%"
        )
        rodadas_comp.append(rodada)

    r_c50 = rodadas_comp[0]
    res5_c = {ch: resumir_5_seeds(rodadas_comp, ch) for ch in ("novos_testes", "fontes_novos_testes")}
    imprimir_relatorio_conjunto("Complemento — Novos Testes", r_c50["avaliacoes"]["novos_testes"], res5_c["novos_testes"])
    imprimir_relatorio_conjunto("Complemento — Novas Fontes", r_c50["avaliacoes"]["fontes_novos_testes"], res5_c["fontes_novos_testes"])

    # Mais dados de treino ajudaram? Compara as médias das 5 seeds nos mesmos CSVs
    print("\n=== COMPLEMENTO (1144) MENOS PRINCIPAL (936), MÉDIA DAS 5 SEEDS ===")
    diferencas = {}
    for ch, nome in (("novos_testes", "Novos Testes"), ("fontes_novos_testes", "Novas Fontes")):
        diferencas[ch] = res5_c[ch]["media"] - res5_p[ch]["media"]
        print(f"  {nome:<13}: {diferencas[ch]:+.2f} pontos")

    # 4. Arquivos do modelo principal (seed 50) na raiz da pasta: são os pedidos na especificação
    av_of50 = r_p50["avaliacoes"]["teste_oficial"]
    extras_principal = dict(
        papel_modelo="modelo principal (o do vídeo)",
        criterio_parada=dict(tipo="parada antecipada pelo erro de validação", paciencia=PACIENCIA, min_delta=MIN_DELTA),
        epocas_executadas=len(r_p50["hist"]),
        melhor_epoca=r_p50["melhor_epoca"],
        tempo_treino_s=round(r_p50["tempo_s"], 2),
        divisao=dict(por_letra=[N_TREINO_PRINC, N_VAL_PRINC, N_TESTE_PRINC], seed=SEED_PRINCIPAL),
        erro_quadratico_medio_seed50=dict(
            treino=round(erro_tr50, 5), validacao=round(erro_val50, 5), teste_oficial=round(erro_te50, 5),
        ),
        acuracia_seed50=dict(
            treino=round(r_p50["acc_tr"], 2),
            validacao=round(r_p50["acc_val"], 2),
            teste_oficial=round(av_of50["acc"], 2),
            teste_oficial_ineditas=round(av_of50["acc_ineditas"], 2),
            novos_testes=round(r_p50["avaliacoes"]["novos_testes"]["acc"], 2),
            fontes_novos_testes=round(r_p50["avaliacoes"]["fontes_novos_testes"]["acc"], 2),
        ),
        media_5_seeds=dict(
            seeds=list(SEEDS_AVALIACAO),
            teste_oficial=dict(media=round(res5_p["teste_oficial"]["media"], 2), desvio=round(res5_p["teste_oficial"]["desvio"], 2)),
            novos_testes=dict(media=round(res5_p["novos_testes"]["media"], 2), desvio=round(res5_p["novos_testes"]["desvio"], 2)),
            fontes_novos_testes=dict(media=round(res5_p["fontes_novos_testes"]["media"], 2), desvio=round(res5_p["fontes_novos_testes"]["desvio"], 2)),
        ),
        diferenca_complemento_menos_principal=dict(
            novos_testes=round(diferencas["novos_testes"], 2),
            fontes_novos_testes=round(diferencas["fontes_novos_testes"], 2),
        ),
    )
    salvar_experimento(
        pasta_saida, r_p50["mlp"], r_p50["hist"], r_p50["idx_tr"], r_p50["idx_val"], idx_te_oficial,
        av_of50["saidas"], av_of50["reais"], av_of50["previstas"], av_of50["cm"],
        nomes_classes=nomes, extras=extras_principal,
    )

    titulo_princ = "MLP Principal (sigmoide_bipolar, p=60, alpha=0.05, 936 treino, seed=50)"
    salvar_graficos_e_3colunas_subconjunto(
        pasta_saida / "teste_oficial", "teste_oficial", "Teste Oficial",
        X_orig, T_orig, r_p50["idx_tr"], idx_te_oficial, None, None, nomes,
        av_of50, f"{titulo_princ} — Teste Oficial", fechar_figuras,
    )
    salvar_graficos_e_3colunas_subconjunto(
        pasta_saida / "novos_testes", "novos_testes", "Novos Testes (caracteres_completo_novos_testes.csv)",
        X_orig, T_orig, r_p50["idx_tr"], np.arange(len(X_novos)), X_novos, T_novos, nomes,
        r_p50["avaliacoes"]["novos_testes"], f"{titulo_princ} — Novos Testes", fechar_figuras,
        nome_csv_ext="caracteres_completo_novos_testes.csv",
    )
    salvar_graficos_e_3colunas_subconjunto(
        pasta_saida / "fontes_novos_testes", "fontes_novos_testes", "Novas Fontes (caracteres_fontes_novos_testes.csv)",
        X_orig, T_orig, r_p50["idx_tr"], np.arange(len(X_fontes)), X_fontes, T_fontes, nomes,
        r_p50["avaliacoes"]["fontes_novos_testes"], f"{titulo_princ} — Novas Fontes", fechar_figuras,
        nome_csv_ext="caracteres_fontes_novos_testes.csv",
    )

    # Arquivos do complemento ficam numa subpasta separada
    pasta_comp = pasta_saida / "complemento_base_completa"
    pasta_comp.mkdir(parents=True, exist_ok=True)
    extras_comp = dict(
        papel_modelo="complemento: treino com a base inteira (1144 treino / 182 validação)",
        criterio_parada=dict(tipo="parada antecipada pelo erro de validação", paciencia=PACIENCIA, min_delta=MIN_DELTA),
        epocas_executadas=len(r_c50["hist"]),
        melhor_epoca=r_c50["melhor_epoca"],
        tempo_treino_s=round(r_c50["tempo_s"], 2),
        divisao=dict(por_letra=[N_TREINO_COMP, N_VAL_COMP, N_TESTE_COMP], seed=SEED_PRINCIPAL),
        acuracia_seed50=dict(
            treino=round(r_c50["acc_tr"], 2),
            validacao=round(r_c50["acc_val"], 2),
            novos_testes=round(r_c50["avaliacoes"]["novos_testes"]["acc"], 2),
            fontes_novos_testes=round(r_c50["avaliacoes"]["fontes_novos_testes"]["acc"], 2),
        ),
        media_5_seeds=dict(
            seeds=list(SEEDS_AVALIACAO),
            novos_testes=dict(media=round(res5_c["novos_testes"]["media"], 2), desvio=round(res5_c["novos_testes"]["desvio"], 2)),
            fontes_novos_testes=dict(media=round(res5_c["fontes_novos_testes"]["media"], 2), desvio=round(res5_c["fontes_novos_testes"]["desvio"], 2)),
        ),
    )
    salvar_hiperparametros(pasta_comp, r_c50["mlp"].hiperparametros(), extras_comp)
    salvar_pesos(pasta_comp, "pesos_iniciais", r_c50["mlp"].V_inicial, r_c50["mlp"].W_inicial)
    salvar_pesos(pasta_comp, "pesos_finais", r_c50["mlp"].V, r_c50["mlp"].W)
    salvar_erros(pasta_comp, r_c50["hist"], r_c50["mlp"].hist_val, len(r_c50["idx_tr"]), len(r_c50["idx_val"]),
                 delta_V=r_c50["mlp"].hist_delta_V, delta_W=r_c50["mlp"].hist_delta_W)
    salvar_indices_divisao(pasta_comp, r_c50["idx_tr"], r_c50["idx_val"], np.empty(0, dtype=int),
                           extras=dict(por_letra=[N_TREINO_COMP, N_VAL_COMP, 0], seed=SEED_PRINCIPAL))
    plotar_curva_erro_validacao(
        r_c50["hist"], r_c50["mlp"].hist_val, len(r_c50["idx_tr"]), len(r_c50["idx_val"]),
        r_c50["mlp"].melhor_epoca, pasta_comp / "curva_erro_complemento.png", fechar=fechar_figuras,
        titulo="Curva de Erro — Complemento Base Completa (1144 treino / 182 validação, seed=50)",
    )

    titulo_comp = "MLP Complemento (sigmoide_bipolar, p=60, alpha=0.05, 1144 treino, seed=50)"
    salvar_graficos_e_3colunas_subconjunto(
        pasta_comp / "novos_testes", "novos_testes", "Complemento — Novos Testes",
        X_orig, T_orig, r_c50["idx_tr"], np.arange(len(X_novos)), X_novos, T_novos, nomes,
        r_c50["avaliacoes"]["novos_testes"], f"{titulo_comp} — Novos Testes", fechar_figuras,
        nome_csv_ext="caracteres_completo_novos_testes.csv",
    )
    salvar_graficos_e_3colunas_subconjunto(
        pasta_comp / "fontes_novos_testes", "fontes_novos_testes", "Complemento — Novas Fontes",
        X_orig, T_orig, r_c50["idx_tr"], np.arange(len(X_fontes)), X_fontes, T_fontes, nomes,
        r_c50["avaliacoes"]["fontes_novos_testes"], f"{titulo_comp} — Novas Fontes", fechar_figuras,
        nome_csv_ext="caracteres_fontes_novos_testes.csv",
    )

    # Gráficos do modelo principal e o comparativo das 5 seeds
    pasta_graf = pasta_saida / "graficos"
    plotar_curva_erro_validacao(
        r_p50["hist"], r_p50["mlp"].hist_val, len(r_p50["idx_tr"]), len(r_p50["idx_val"]),
        r_p50["mlp"].melhor_epoca, pasta_graf / "curva_erro_modelo_principal.png", fechar=fechar_figuras,
        titulo="Curva de Erro — Modelo Principal (936 treino / 182 validação, seed=50)",
    )
    plotar_convergencia_pesos(
        r_p50["mlp"].hist_delta_V, r_p50["mlp"].hist_delta_W, r_p50["mlp"].melhor_epoca,
        pasta_graf / "convergencia_pesos_modelo_principal.png", fechar=fechar_figuras,
        titulo="Convergência dos pesos — Modelo Principal (seed=50)",
    )
    plotar_amostras_caracteres_completo(
        X_novos, T_novos, nomes, pasta_graf / "amostras_novos_testes.png", fechar=fechar_figuras,
        titulo="Novos Testes (caracteres_completo_novos_testes.csv) — Amostras A–Z",
    )
    plotar_amostras_caracteres_completo(
        X_fontes, T_fontes, nomes, pasta_graf / "amostras_fontes_novos_testes.png", fechar=fechar_figuras,
        titulo="Novas Fontes (caracteres_fontes_novos_testes.csv) — Amostras A–Z",
    )
    plotar_comparativo_desempenho_final(
        rodadas_princ, rodadas_comp, nomes, pasta_graf / "comparativo_desempenho_final.png", fechar=fechar_figuras,
    )

    # Tabela com todas as rodadas (uma linha por seed e conjunto)
    linhas_5s = []
    conjuntos_princ = [("teste_oficial", "Teste Oficial (208)"), ("novos_testes", "Novos Testes (260)"),
                       ("fontes_novos_testes", "Novas Fontes (258)")]
    conjuntos_comp = conjuntos_princ[1:]
    for nome_modelo, n_tr, rodadas, conjuntos in (
        ("Principal (936/182)", 936, rodadas_princ, conjuntos_princ),
        ("Complemento (1144/182)", 1144, rodadas_comp, conjuntos_comp),
    ):
        for r in rodadas:
            for ch, nome_conjunto in conjuntos:
                av = r["avaliacoes"][ch]
                linhas_5s.append(dict(
                    modelo=nome_modelo, seed=r["seed"], n_treino=n_tr, n_val=182,
                    melhor_epoca=r["melhor_epoca"], epocas_executadas=len(r["hist"]),
                    tempo_treino_s=round(r["tempo_s"], 2),
                    conjunto=nome_conjunto, n_amostras=av["n_total"], acertos=av["n_acertos"], erros=av["n_erros"],
                    acuracia_pct=round(av["acc"], 2), acuracia_ineditas_pct=round(av["acc_ineditas"], 2),
                ))
    caminho_5s = pasta_saida / "avaliacao_5_seeds.csv"
    with open(caminho_5s, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas_5s[0].keys()))
        w.writeheader()
        w.writerows(linhas_5s)
    print(f"\n[CSV SALVO] {caminho_5s.relative_to(DIRETORIO_RAIZ).as_posix()}")

    # Resumo: uma linha por modelo e conjunto, com a seed 50 e a média das 5 seeds
    linhas_res = []
    for nome_modelo, r50, res5, conjuntos in (
        ("Principal (936/182)", r_p50, res5_p, conjuntos_princ),
        ("Complemento (1144/182)", r_c50, res5_c, conjuntos_comp),
    ):
        for ch, nome_conjunto in conjuntos:
            av50 = r50["avaliacoes"][ch]
            linhas_res.append(dict(
                modelo=nome_modelo, conjunto=nome_conjunto, n_amostras=av50["n_total"],
                acertos_seed50=av50["n_acertos"], erros_seed50=av50["n_erros"],
                acuracia_seed50_pct=round(av50["acc"], 2), erro_medio_seed50=round(av50["erro_medio"], 5),
                acuracia_ineditas_seed50_pct=round(av50["acc_ineditas"], 2),
                media_5seeds_pct=round(res5[ch]["media"], 2), desvio_5seeds_pct=round(res5[ch]["desvio"], 2),
                min_5seeds_pct=round(res5[ch]["minimo"], 2), max_5seeds_pct=round(res5[ch]["maximo"], 2),
            ))
    caminho_res = pasta_saida / "resumo_avaliacao_final.csv"
    with open(caminho_res, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas_res[0].keys()))
        w.writeheader()
        w.writerows(linhas_res)
    print(f"[CSV SALVO] {caminho_res.relative_to(DIRETORIO_RAIZ).as_posix()}")

    print(f"\n[CONCLUÍDO] Arquivos gravados em: {pasta_saida} | Tempo total: {time.perf_counter() - t_inicio:.2f} s")
    if MOSTRAR_GRAFICOS:
        plt.show()
        plt.close("all")


def main():
    PASTA_SAIDA_FINAL.mkdir(parents=True, exist_ok=True)
    with LoggerAbas(PASTA_SAIDA_FINAL / "caracteres_3_modelo_final.txt"):
        executar(pasta_saida=PASTA_SAIDA_FINAL)


if __name__ == "__main__":
    main()
