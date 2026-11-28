"""
Estudos com os caracteres da Fausett (teste de implementação, não entra no vídeo).

Foi onde testamos as ideias antes de ir para o CARACTERES COMPLETO:
  1. As 6 funções de ativação com a mesma rede (63 -> 15 -> 7)
  2. Sem camada escondida (p = 0) e com p = 3, 5, 10, 15 e 30
  3. Quantidade de saídas: 7 (uma por letra), 4 bits ou 3 bits
  4. Com e sem bias
  5. Jeitos diferentes de separar treino e teste (limpo -> ruído 20, misturado 70/30 e 60/40,
     e treinar em duas fontes e testar na terceira)
"""

from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DIRETORIO_RAIZ = Path(__file__).resolve().parent.parent
if str(DIRETORIO_RAIZ) not in sys.path:
    sys.path.insert(0, str(DIRETORIO_RAIZ))

from mlp.dados import carregar_caracteres_fausett, adicionar_bias, converter_para_binario, converter_para_bipolar
from mlp.metricas import extrair_classes_reais, prever_classes_mlp, calcular_acuracia
from mlp.mlp import MLP, CamadaUnica
from mlp.neuronio import Neuronio
from mlp.visualizacao import LoggerAbas, PASTA_RESULTADOS

ATIVACOES_INFO = [
    ("sigmoide_bipolar", "Sig. Bipolar", "#0d47a1", "-"),
    ("sigmoide_binaria", "Sig. Binária", "#e65100", "--"),
    ("tanh", "tanh", "#2e7d32", "-."),
    ("softsign", "Softsign", "#6a1b9a", ":"),
    ("relu", "ReLU + Bip", "#00838f", "-"),
    ("leaky_relu", "Leaky ReLU + Bip", "#ad1457", "--"),
]

CODIGOS_4_BIN = np.array([
    [1, 0, 0, 0],  # A
    [0, 1, 0, 0],  # B
    [1, 1, 0, 0],  # C
    [0, 0, 1, 0],  # D
    [1, 0, 1, 0],  # E
    [0, 1, 1, 0],  # J
    [1, 1, 1, 0],  # K
], dtype=float)

CODIGOS_3_BIN = np.array([
    [0, 0, 1],  # A
    [0, 1, 0],  # B
    [0, 1, 1],  # C
    [1, 0, 0],  # D
    [1, 0, 1],  # E
    [1, 1, 0],  # J
    [1, 1, 1],  # K
], dtype=float)

PASTA_ESTUDOS = PASTA_RESULTADOS / "fausett" / "estudos"


def _treinar_perceptrons(X_bias, T, alpha=0.1, epocas=500, seed=50):
    # Perceptron sem camada escondida: um Neuronio (mlp/neuronio.py) para cada letra
    # Cada saída é corrigida só pelo próprio erro, então treinar separado é o mesmo que treinar junto
    neuronios = []
    for k in range(T.shape[1]):
        neuronio = Neuronio(n_entradas=X_bias.shape[1] - 1, alpha=alpha, epocas_max=epocas, seed=seed + k)
        neuronio.treinar(X_bias, T[:, k])
        neuronios.append(neuronio)
    return neuronios


def _prever_perceptrons(neuronios, X_bias):
    # Para cada amostra, a letra escolhida é o primeiro neurônio que respondeu +1
    previsoes = []
    for x in X_bias:
        saidas = [n.saida_ativada(n.entrada_total(x)) for n in neuronios]
        previsoes.append(np.argmax(saidas))
    return np.array(previsoes)


def _carregar_dados_fausett():
    pasta = DIRETORIO_RAIZ / "data" / "caracteres_fausett"
    X_l, T_l = carregar_caracteres_fausett(pasta / "caracteres-limpo.csv")
    X_r1, T_r1 = carregar_caracteres_fausett(pasta / "caracteres-ruido.csv")
    X_r2, T_r2 = carregar_caracteres_fausett(pasta / "caracteres_ruido20.csv")
    return {
        "Limpo": (X_l, adicionar_bias(X_l), T_l),
        "Ruído": (X_r1, adicionar_bias(X_r1), T_r1),
        "Ruído 20": (X_r2, adicionar_bias(X_r2), T_r2),
    }


def _alvo_para(T_bipolar, ativacao):
    # Os alvos da Fausett vêm em -1/1; a sigmoide binária vai de 0 a 1 e precisa deles em 0/1
    if ativacao == "sigmoide_binaria":
        return converter_para_binario(T_bipolar)
    else:
        return T_bipolar


def _treinar_mlp_padrao(X_bias, T_bipolar, ativacao, p=15, alpha=0.1, epocas=500, seed=50):
    T_treino = _alvo_para(T_bipolar, ativacao)
    mlp = MLP(
        n_entradas=X_bias.shape[1] - 1,
        n_escondidos=p,
        n_saidas=T_treino.shape[1],
        ativacao=ativacao,
        alpha=alpha,
        epocas_max=epocas,
        seed=seed,
    )
    hist = mlp.treinar(X_bias, T_treino)
    return mlp, hist


def _salvar_figura(fig, nome_arquivo):
    PASTA_ESTUDOS.mkdir(parents=True, exist_ok=True)
    destino = PASTA_ESTUDOS / nome_arquivo
    fig.savefig(destino, dpi=150)
    plt.close(fig)
    print(f"[GRÁFICO SALVO] resultados/fausett/estudos/{nome_arquivo}")


def _anotar_barras(ax, barras, formato="{:.1f}", fontsize=7.5):
    for b in barras:
        h = b.get_height()
        ax.annotate(
            formato.format(h),
            xy=(b.get_x() + b.get_width() / 2.0, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fontsize,
            fontweight="bold",
        )


def estudo_1_ativacoes(dados):
    print("\n" + "=" * 80)
    print("ESTUDO 1 — TODAS AS 6 FUNÇÕES DE ATIVAÇÃO (63 -> 15 -> 7 | alpha=0.1 | 500 épocas)")
    print("=" * 80)

    _, X_l_b, T_l = dados["Limpo"]
    _, X_r1_b, T_r1 = dados["Ruído"]
    _, X_r2_b, T_r2 = dados["Ruído 20"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2), constrained_layout=True)

    nomes, acc_limpo, acc_r1, acc_r2 = [], [], [], []
    print(f"{'Ativação':<20} | {'Erro Ep.1':>9} | {'Erro Final':>10} | {'Limpo':>7} | {'Ruído':>7} | {'Ruído 20':>8}")
    print("-" * 78)

    for chave, nome_curto, cor, estilo in ATIVACOES_INFO:
        mlp, hist = _treinar_mlp_padrao(X_l_b, T_l, chave, p=15, alpha=0.1, epocas=500, seed=50)
        a_l = calcular_acuracia(extrair_classes_reais(T_l), prever_classes_mlp(mlp, X_l_b))
        a_r1 = calcular_acuracia(extrair_classes_reais(T_r1), prever_classes_mlp(mlp, X_r1_b))
        a_r2 = calcular_acuracia(extrair_classes_reais(T_r2), prever_classes_mlp(mlp, X_r2_b))

        print(f"{nome_curto:<20} | {hist[0]:9.4f} | {hist[-1]:10.4f} | {a_l:6.1f}% | {a_r1:6.1f}% | {a_r2:7.1f}%")
        epocas = list(range(1, len(hist) + 1))
        ax1.plot(epocas, np.clip(hist, 1e-6, None), color=cor, linestyle=estilo, linewidth=2.0, label=f"{nome_curto} ({hist[-1]:.4f})")

        nomes.append(nome_curto)
        acc_limpo.append(a_l)
        acc_r1.append(a_r1)
        acc_r2.append(a_r2)

    ax1.set_yscale("log")
    ax1.set_xlabel("Época", fontsize=10)
    ax1.set_ylabel("Erro Quadrático (escala log)", fontsize=10)
    ax1.set_title("Curvas de Convergência (Treino Limpo)", fontsize=11, fontweight="bold")
    ax1.grid(True, which="both", linestyle="--", alpha=0.4)
    ax1.legend(loc="upper right", fontsize=8.5)

    x_pos = np.arange(len(nomes))
    larg = 0.25
    b1 = ax2.bar(x_pos - larg, acc_limpo, larg, label="Limpo", color="#1e88e5")
    b2 = ax2.bar(x_pos, acc_r1, larg, label="Ruído", color="#43a047")
    b3 = ax2.bar(x_pos + larg, acc_r2, larg, label="Ruído 20", color="#e53935")
    _anotar_barras(ax2, b1, "{:.0f}", fontsize=7)
    _anotar_barras(ax2, b2, "{:.0f}", fontsize=7)
    _anotar_barras(ax2, b3, "{:.0f}", fontsize=7)

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(nomes, rotation=18, ha="right", fontsize=9)
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("Acurácia (%)", fontsize=10)
    ax2.set_title("Acurácia por Nível de Ruído", fontsize=11, fontweight="bold")
    ax2.legend(loc="lower left", fontsize=9)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)

    fig.suptitle("Estudo 1 — Fausett: Comparativo das 6 Funções de Ativação", fontsize=13, fontweight="bold")
    _salvar_figura(fig, "01_ativacoes_comparacao.png")


def estudo_2_camada_escondida_p(dados):
    print("\n" + "=" * 80)
    print("ESTUDO 2 — VARIAÇÃO DA CAMADA ESCONDIDA: p=0 (SEM ESCONDIDA) e p in {3, 5, 10, 15, 30}")
    print("=" * 80)

    _, X_l_b, T_l = dados["Limpo"]
    _, X_r1_b, T_r1 = dados["Ruído"]
    _, X_r2_b, T_r2 = dados["Ruído 20"]

    reais_l = extrair_classes_reais(T_l)
    reais_r1 = extrair_classes_reais(T_r1)
    reais_r2 = extrair_classes_reais(T_r2)

    lista_p = [0, 3, 5, 10, 15, 30]

    # Referência extra: Perceptron (degrau_bipolar) sem camada escondida
    perc = _treinar_perceptrons(X_l_b, T_l, alpha=0.1, epocas=500, seed=50)
    perc_r1 = calcular_acuracia(reais_r1, _prever_perceptrons(perc, X_r1_b))
    perc_r2 = calcular_acuracia(reais_r2, _prever_perceptrons(perc, X_r2_b))
    print(f"Referência p=0 (Perceptron degrau_bipolar) | Ruído={perc_r1:5.1f}% | Ruído 20={perc_r2:5.1f}%")
    print("-" * 80)
    print(f"{'Ativação':<20} | {'p=0 (Sem Esc.)':>14} | {'p=3':>7} | {'p=5':>7} | {'p=10':>7} | {'p=15':>7} | {'p=30':>7}  (Ruído 20)")
    print("-" * 80)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), constrained_layout=True)

    for chave, nome_curto, cor, estilo in ATIVACOES_INFO:
        accs_r1, accs_r2, ps_validos = [], [], []
        linha_str = []

        for p in lista_p:
            if p == 0:
                if chave in ("relu", "leaky_relu"):
                    linha_str.append("  N/A* ")
                    continue
                cu = CamadaUnica(63, 7, ativacao=chave, alpha=0.1, epocas_max=500, seed=50)
                T_cu = _alvo_para(T_l, chave)
                cu.treinar(X_l_b, T_cu, embaralhar=False)
                a1 = calcular_acuracia(reais_r1, np.array([np.argmax(cu.feedforward(x)[1]) for x in X_r1_b]))
                a2 = calcular_acuracia(reais_r2, np.array([np.argmax(cu.feedforward(x)[1]) for x in X_r2_b]))
                linha_str.append(f"{a2:6.1f}%")
            else:
                mlp, _ = _treinar_mlp_padrao(X_l_b, T_l, chave, p=p, alpha=0.1, epocas=500, seed=50)
                a1 = calcular_acuracia(reais_r1, prever_classes_mlp(mlp, X_r1_b))
                a2 = calcular_acuracia(reais_r2, prever_classes_mlp(mlp, X_r2_b))
                linha_str.append(f"{a2:6.1f}%")

            ps_validos.append(p)
            accs_r1.append(a1)
            accs_r2.append(a2)

        col_p0 = f"{linha_str[0]:>14}" if len(linha_str) == 6 else f"{'N/A*':>14}"
        cols_rest = linha_str[1:] if len(linha_str) == 6 else linha_str
        print(f"{nome_curto:<20} | {col_p0} | " + " | ".join(f"{c:>7}" for c in cols_rest))

        ax1.plot(ps_validos, accs_r1, marker="o", color=cor, linestyle=estilo, linewidth=2.0, label=nome_curto)
        ax2.plot(ps_validos, accs_r2, marker="o", color=cor, linestyle=estilo, linewidth=2.0, label=nome_curto)

    ax1.axhline(perc_r1, color="black", linestyle=":", linewidth=1.6, label=f"Perceptron p=0 ({perc_r1:.1f}%)")
    ax2.axhline(perc_r2, color="black", linestyle=":", linewidth=1.6, label=f"Perceptron p=0 ({perc_r2:.1f}%)")

    for ax, titulo in [(ax1, "Acurácia no Conjunto Ruído"), (ax2, "Acurácia no Conjunto Ruído 20")]:
        ax.set_xticks(lista_p)
        ax.set_xticklabels(["0\n(Sem Esc.)", "3", "5", "10", "15", "30"])
        ax.set_ylim(20, 108)
        ax.set_xlabel("Neurônios na Camada Escondida (p)", fontsize=10)
        ax.set_ylabel("Acurácia (%)", fontsize=10)
        ax.set_title(titulo, fontsize=11, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="lower right", fontsize=8)

    fig.suptitle("Estudo 2 — Sem Camada Escondida (p=0) vs Variação de Neurônios Escondidos (p)", fontsize=13, fontweight="bold")
    _salvar_figura(fig, "02_camada_escondida_p.png")


def _codificar_alvos_compactos(T_onehot_bipolar, tabela_bin, binario):
    indices = extrair_classes_reais(T_onehot_bipolar)
    if binario:
        tabela = tabela_bin
    else:
        tabela = converter_para_bipolar(tabela_bin)
    return tabela[indices], tabela


def _avaliar_saida_compacta(mlp, X_bias, reais, tabela_codigos, limiar):
    acertos_dist = 0
    acertos_exato = 0
    invalidos = 0
    for x_i, real in zip(X_bias, reais):
        _, _, _, y = mlp.feedforward(x_i)
        y_arr = np.asarray(y).ravel()
        # 1) Escolhe o código de letra mais próximo da saída
        dist_pred = int(np.argmin(np.linalg.norm(tabela_codigos - y_arr, axis=1)))
        if dist_pred == real:
            acertos_dist += 1
        # 2) Arredonda cada saída para um bit e vê se o código formado é exatamente o de alguma letra
        if limiar == 0.5:
            valor_baixo = 0.0
        else:
            valor_baixo = -1.0
        bits = np.where(y_arr >= limiar, 1.0, valor_baixo)
        matches = np.where(np.all(tabela_codigos == bits, axis=1))[0]
        if len(matches) == 0:
            invalidos += 1
        elif int(matches[0]) == real:
            acertos_exato += 1
    n = len(reais)
    return (acertos_dist / n) * 100.0, (acertos_exato / n) * 100.0, invalidos


def estudo_3_neuronios_saida(dados):
    print("\n" + "=" * 80)
    print("ESTUDO 3 — NEURÔNIOS NA SAÍDA: 7 (ONE-HOT) vs 4 BITS COMBINADOS vs 3 BITS COMBINADOS")
    print("=" * 80)

    _, X_l_b, T_l = dados["Limpo"]
    _, X_r2_b, T_r2 = dados["Ruído 20"]
    reais_r2 = extrair_classes_reais(T_r2)

    print(f"{'Ativação':<19} | {'7 One-Hot':>9} | {'4-bit Dist':>10} | {'4-bit Exato (Inv)':>17} | {'3-bit Dist':>10} | {'3-bit Exato (Inv)':>17}")
    print("-" * 92)

    nomes, acc_7, acc_4d, acc_3d, acc_4e, acc_3e = [], [], [], [], [], []

    for chave, nome_curto, _, _ in ATIVACOES_INFO:
        eh_bin = (chave == "sigmoide_binaria")

        # Meio do caminho entre os dois valores do alvo: 0,5 na binária (0 a 1) e 0 nas outras (-1 a 1)
        if eh_bin:
            limiar = 0.5
        else:
            limiar = 0.0

        # 7 saídas (One-Hot)
        mlp7, _ = _treinar_mlp_padrao(X_l_b, T_l, chave, p=15, alpha=0.1, epocas=500, seed=50)
        a7 = calcular_acuracia(reais_r2, prever_classes_mlp(mlp7, X_r2_b))

        # 4 saídas combinadas (A=1000, B=0100, C=1100, ...)
        T4, tab4 = _codificar_alvos_compactos(T_l, CODIGOS_4_BIN, eh_bin)
        mlp4 = MLP(63, 15, 4, ativacao=chave, alpha=0.1, epocas_max=800, seed=50)
        mlp4.treinar(X_l_b, T4)
        a4_d, a4_e, inv4 = _avaliar_saida_compacta(mlp4, X_r2_b, reais_r2, tab4, limiar)

        # 3 saídas combinadas (001 a 111)
        T3, tab3 = _codificar_alvos_compactos(T_l, CODIGOS_3_BIN, eh_bin)
        mlp3 = MLP(63, 15, 3, ativacao=chave, alpha=0.1, epocas_max=800, seed=50)
        mlp3.treinar(X_l_b, T3)
        a3_d, a3_e, inv3 = _avaliar_saida_compacta(mlp3, X_r2_b, reais_r2, tab3, limiar)

        print(
            f"{nome_curto:<19} | {a7:8.1f}% | {a4_d:9.1f}% | {a4_e:10.1f}% ({inv4:2d})  | "
            f"{a3_d:9.1f}% | {a3_e:10.1f}% ({inv3:2d})"
        )

        nomes.append(nome_curto)
        acc_7.append(a7)
        acc_4d.append(a4_d)
        acc_3d.append(a3_d)
        acc_4e.append(a4_e)
        acc_3e.append(a3_e)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), constrained_layout=True)
    x_pos = np.arange(len(nomes))
    larg = 0.25

    b1 = ax1.bar(x_pos - larg, acc_7, larg, label="7 Saídas (One-Hot)", color="#1e88e5")
    b2 = ax1.bar(x_pos, acc_4d, larg, label="4 Bits (Dist. Mais Próxima)", color="#43a047")
    b3 = ax1.bar(x_pos + larg, acc_3d, larg, label="3 Bits (Dist. Mais Próxima)", color="#fb8c00")
    _anotar_barras(ax1, b1, "{:.0f}", fontsize=7)
    _anotar_barras(ax1, b2, "{:.0f}", fontsize=7)
    _anotar_barras(ax1, b3, "{:.0f}", fontsize=7)

    c1 = ax2.bar(x_pos - larg, acc_7, larg, label="7 Saídas (argmax)", color="#1e88e5")
    c2 = ax2.bar(x_pos, acc_4e, larg, label="4 Bits (Corte Exato)", color="#2e7d32")
    c3 = ax2.bar(x_pos + larg, acc_3e, larg, label="3 Bits (Corte Exato)", color="#e65100")
    _anotar_barras(ax2, c1, "{:.0f}", fontsize=7)
    _anotar_barras(ax2, c2, "{:.0f}", fontsize=7)
    _anotar_barras(ax2, c3, "{:.0f}", fontsize=7)

    for ax, tit in [
        (ax1, "Ruído 20 — Código Válido Mais Próximo"),
        (ax2, "Ruído 20 — Corte Exato dos Bits (penaliza códigos inválidos)"),
    ]:
        ax.set_xticks(x_pos)
        ax.set_xticklabels(nomes, rotation=18, ha="right", fontsize=9)
        ax.set_ylim(0, 115)
        ax.set_ylabel("Acurácia (%)", fontsize=10)
        ax.set_title(tit, fontsize=11, fontweight="bold")
        ax.legend(loc="lower left", fontsize=8.5)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    fig.suptitle("Estudo 3 — Neurônios na Saída: 7 (One-Hot) vs 4 Bits vs 3 Bits Combinados", fontsize=13, fontweight="bold")
    _salvar_figura(fig, "03_neuronios_saida.png")


def estudo_4_com_vs_sem_bias(dados):
    print("\n" + "=" * 80)
    print("ESTUDO 4 — COM BIAS vs SEM BIAS (63 -> 15 -> 7 | alpha=0.1 | 500 épocas)")
    print("=" * 80)

    X_l, X_l_b, T_l = dados["Limpo"]
    X_r2, X_r2_b, T_r2 = dados["Ruído 20"]
    reais_l = extrair_classes_reais(T_l)
    reais_r2 = extrair_classes_reais(T_r2)

    print(f"{'Ativação':<19} | {'Limpo (Bias)':>12} | {'Limpo (S/Bias)':>14} | {'Ruído20 (Bias)':>14} | {'Ruído20 (S/Bias)':>16} | {'Erro (Bias vs S/Bias)'}")
    print("-" * 102)

    nomes, r2_com, r2_sem, err_com, err_sem = [], [], [], [], []

    for chave, nome_curto, _, _ in ATIVACOES_INFO:
        mlp_c, hist_c = _treinar_mlp_padrao(X_l_b, T_l, chave, p=15, alpha=0.1, epocas=500, seed=50)
        al_c = calcular_acuracia(reais_l, prever_classes_mlp(mlp_c, X_l_b))
        ar2_c = calcular_acuracia(reais_r2, prever_classes_mlp(mlp_c, X_r2_b))

        T_tr = _alvo_para(T_l, chave)
        mlp_s = MLP(63, 15, 7, ativacao=chave, alpha=0.1, epocas_max=500, seed=50, usar_bias=False)
        hist_s = mlp_s.treinar(X_l, T_tr, embaralhar=False)
        al_s = calcular_acuracia(reais_l, prever_classes_mlp(mlp_s, X_l))
        ar2_s = calcular_acuracia(reais_r2, prever_classes_mlp(mlp_s, X_r2))

        print(
            f"{nome_curto:<19} | {al_c:11.1f}% | {al_s:13.1f}% | "
            f"{ar2_c:13.1f}% | {ar2_s:15.1f}% | {hist_c[-1]:.4f} vs {hist_s[-1]:.4f}"
        )

        nomes.append(nome_curto)
        r2_com.append(ar2_c)
        r2_sem.append(ar2_s)
        err_com.append(max(hist_c[-1], 1e-6))
        err_sem.append(max(hist_s[-1], 1e-6))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), constrained_layout=True)
    x_pos = np.arange(len(nomes))
    larg = 0.34

    b1 = ax1.bar(x_pos - larg / 2, r2_com, larg, label="Com Bias (x0=1, z0=1)", color="#1565c0")
    b2 = ax1.bar(x_pos + larg / 2, r2_sem, larg, label="Sem Bias", color="#ef6c00")
    _anotar_barras(ax1, b1, "{:.1f}", fontsize=7.5)
    _anotar_barras(ax1, b2, "{:.1f}", fontsize=7.5)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(nomes, rotation=18, ha="right", fontsize=9)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Acurácia em Ruído 20 (%)", fontsize=10)
    ax1.set_title("Acurácia em Ruído 20: Com Bias vs Sem Bias", fontsize=11, fontweight="bold")
    ax1.legend(loc="lower left", fontsize=9)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.4)

    ax2.bar(x_pos - larg / 2, err_com, larg, label="Com Bias", color="#1565c0")
    ax2.bar(x_pos + larg / 2, err_sem, larg, label="Sem Bias", color="#ef6c00")
    ax2.set_yscale("log")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(nomes, rotation=18, ha="right", fontsize=9)
    ax2.set_ylabel("Erro Final de Treino (escala log)", fontsize=10)
    ax2.set_title("Erro Final de Treino: Com Bias vs Sem Bias", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=9)
    ax2.grid(True, which="both", linestyle="--", alpha=0.4)

    fig.suptitle("Estudo 4 — Impacto do Bias na Fausett (Com Bias vs Sem Bias)", fontsize=13, fontweight="bold")
    _salvar_figura(fig, "04_com_vs_sem_bias.png")


def _dividir_estratificado_fausett(X_all, T_all, n_treino_por_classe, seed=50):
    rng = np.random.default_rng(seed)
    reais = extrair_classes_reais(T_all)
    idx_tr, idx_te = [], []
    for c in range(7):
        inds = np.where(reais == c)[0]
        perm = rng.permutation(inds)
        idx_tr.extend(perm[:n_treino_por_classe])
        idx_te.extend(perm[n_treino_por_classe:])
    idx_tr = rng.permutation(idx_tr)
    idx_te = np.array(idx_te)
    return X_all[idx_tr], T_all[idx_tr], X_all[idx_te], T_all[idx_te]


def estudo_5_tipos_treinamento(dados):
    print("\n" + "=" * 80)
    print("ESTUDO 5 — PROTOCOLOS DE TREINAMENTO E DIVISÃO DE DADOS (p=15 | alpha=0.1 | 500 épocas)")
    print("=" * 80)

    _, X_l_b, T_l = dados["Limpo"]
    _, X_r1_b, T_r1 = dados["Ruído"]
    _, X_r2_b, T_r2 = dados["Ruído 20"]

    X_all_b = np.vstack([X_l_b, X_r1_b, X_r2_b])
    T_all = np.vstack([T_l, T_r1, T_r2])

    # Protocolos:
    # 1. Limpo -> Ruído 20 (21 treino / 21 teste)
    # 2. Mesclado ~70/30 estratificado (6 de 9 por classe = 42 treino / 21 teste)
    X70_tr, T70_tr, X70_te, T70_te = _dividir_estratificado_fausett(X_all_b, T_all, 6, seed=50)
    # 3. Mesclado ~60/40 estratificado (5 de 9 por classe = 35 treino / 28 teste)
    X60_tr, T60_tr, X60_te, T60_te = _dividir_estratificado_fausett(X_all_b, T_all, 5, seed=50)
    # 4. Por Fonte: treina só nas 14 amostras limpas das Fontes 1 e 2; testa nas 21 amostras (limpo+ruído+ruído20) da Fonte 3
    Xf_tr, Tf_tr = X_l_b[:14], T_l[:14]
    Xf_te = np.vstack([X_l_b[14:], X_r1_b[14:], X_r2_b[14:]])
    Tf_te = np.vstack([T_l[14:], T_r1[14:], T_r2[14:]])

    protocolos = [
        ("Limpo -> Ruído 20\n(21 tr / 21 te)", X_l_b, T_l, X_r2_b, T_r2),
        ("Mesclado ~70/30\n(42 tr / 21 te)", X70_tr, T70_tr, X70_te, T70_te),
        ("Mesclado ~60/40\n(35 tr / 28 te)", X60_tr, T60_tr, X60_te, T60_te),
        ("Fontes 1+2 -> Fonte 3\n(14 tr / 21 te)", Xf_tr, Tf_tr, Xf_te, Tf_te),
    ]

    print(f"{'Ativação':<19} | {'Limpo->R20':>10} | {'Mescl 70/30':>11} | {'Mescl 60/40':>11} | {'Fontes 1+2->3':>13}")
    print("-" * 76)

    matriz_accs = {p[0]: [] for p in protocolos}
    nomes = []

    for chave, nome_curto, _, _ in ATIVACOES_INFO:
        nomes.append(nome_curto)
        accs_linha = []
        for nome_p, Xtr, Ttr, Xte, Tte in protocolos:
            mlp, _ = _treinar_mlp_padrao(Xtr, Ttr, chave, p=15, alpha=0.1, epocas=500, seed=50)
            acc = calcular_acuracia(extrair_classes_reais(Tte), prever_classes_mlp(mlp, Xte))
            matriz_accs[nome_p].append(acc)
            accs_linha.append(acc)
        print(
            f"{nome_curto:<19} | {accs_linha[0]:9.1f}% | {accs_linha[1]:10.1f}% | "
            f"{accs_linha[2]:10.1f}% | {accs_linha[3]:12.1f}%"
        )

    fig, ax = plt.subplots(figsize=(14.5, 5.6), constrained_layout=True)
    x_pos = np.arange(len(nomes))
    larg = 0.19
    cores_p = ["#1565c0", "#2e7d32", "#ef6c00", "#8e24aa"]

    for i, (nome_p, _, _, _, _) in enumerate(protocolos):
        desloc = (i - 1.5) * larg
        b = ax.bar(x_pos + desloc, matriz_accs[nome_p], larg, label=nome_p.replace("\n", " "), color=cores_p[i])
        _anotar_barras(ax, b, "{:.0f}", fontsize=7)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(nomes, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 115)
    ax.set_ylabel("Acurácia no Conjunto de Teste (%)", fontsize=11)
    ax.set_title("Estudo 5 — Protocolos de Treino e Divisão de Dados (Fausett)", fontsize=13, fontweight="bold")
    ax.legend(loc="lower left", ncol=2, fontsize=9)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    _salvar_figura(fig, "05_tipos_treinamento.png")


def main():
    with LoggerAbas("fausett/estudos/resumo_completo_estudos.txt"):
        dados = _carregar_dados_fausett()
        estudo_1_ativacoes(dados)
        estudo_2_camada_escondida_p(dados)
        estudo_3_neuronios_saida(dados)
        estudo_4_com_vs_sem_bias(dados)
        estudo_5_tipos_treinamento(dados)


if __name__ == "__main__":
    main()
