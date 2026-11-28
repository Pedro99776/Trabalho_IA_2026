"""
Gráficos e utilitários visuais para o relatório, vídeo e visualização em abas no VS Code.

Este módulo concentra toda a parte visual (Matplotlib, logs em arquivo .txt e
formatação de tabelas), salvando exclusivamente na pasta `resultados/` para
manter tudo centralizado em um único lugar.
"""

import math
from pathlib import Path
import sys
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
import numpy as np

from mlp.dados import converter_para_binario

DIRETORIO_RAIZ = Path(__file__).resolve().parent.parent
PASTA_RESULTADOS = DIRETORIO_RAIZ / "resultados"


class LoggerAbas:
    """
    Espelha a saída do terminal em um arquivo .txt dentro da pasta `resultados/`,
    sobrescrevendo a execução anterior para visualização direta em abas do editor.
    """

    def __init__(self, nome_arquivo_txt):
        self.terminal = sys.stdout
        caminho = Path(nome_arquivo_txt)
        self.caminho_resultados = caminho if caminho.is_absolute() else PASTA_RESULTADOS / caminho
        self.caminho_resultados.parent.mkdir(parents=True, exist_ok=True)
        self.arquivo = open(self.caminho_resultados, "w", encoding="utf-8")

    def __enter__(self):
        sys.stdout = self
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout = self.terminal
        self.arquivo.close()

    def write(self, mensagem):
        self.terminal.write(mensagem)
        self.arquivo.write(mensagem)

    def flush(self):
        self.terminal.flush()
        self.arquivo.flush()


def _desenhar_pontos_2d(ax, X, t, binario=False):
    """Desenha os 4 pontos das portas lógicas e configura o plano cartesiano 2D."""
    limiar = 0.5 if binario else 0.0
    pos = (t > limiar)
    neg = (t <= limiar)
    lbl_pos = "Alvo: 1" if binario else "Alvo: +1"
    lbl_neg = "Alvo: 0" if binario else "Alvo: -1"

    ax.scatter(X[pos, 0], X[pos, 1], color="#1976d2", s=130, marker="o", edgecolors="black", label=lbl_pos, zorder=5)
    ax.scatter(X[neg, 0], X[neg, 1], color="#d32f2f", s=130, marker="s", edgecolors="black", label=lbl_neg, zorder=5)

    for xi, ti in zip(X, t):
        if binario:
            sinal = "1" if ti > limiar else "0"
        else:
            sinal = "+1" if ti > limiar else "-1"
        offset_x = -8 if xi[0] > 0 else 8
        alinha_h = "right" if xi[0] > 0 else "left"
        ax.annotate(
            f"({xi[0]:.0f}, {xi[1]:.0f}) -> {sinal}",
            (xi[0], xi[1]),
            textcoords="offset points",
            xytext=(offset_x, 8),
            ha=alinha_h,
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_xlabel("$x_1$", fontsize=11)
    ax.set_ylabel("$x_2$", fontsize=11)
    ax.legend(loc="lower left")
    ax.grid(True, linestyle="--", alpha=0.4)


def _avaliar_grade_mlp(mlp, xx, yy):
    """Avalia a saída da MLP em cada ponto da grade 2D para desenhar a região de decisão."""
    zz = np.zeros_like(xx)
    for i in range(xx.shape[0]):
        for j in range(xx.shape[1]):
            x_ponto = np.array([1.0, xx[i, j], yy[i, j]])
            saida = mlp.feedforward(x_ponto)
            y_val = saida[-1] if isinstance(saida, tuple) else saida
            zz[i, j] = float(np.asarray(y_val).ravel()[0])
    return zz


def _desenhar_curva_erro(ax, historico_erros, ylabel, anotar_zero=True, texto_status=None):
    """Desenha a curva de erro por época no subplot direito."""
    if historico_erros is not None and len(historico_erros) > 0:
        epocas = list(range(1, len(historico_erros) + 1))
        ax.plot(epocas, historico_erros, marker="o" if len(epocas) <= 40 else None, color="#c62828", linewidth=2.0, label="Erro por Época")
        if len(epocas) <= 25:
            ax.set_xticks(epocas)

        if anotar_zero:
            if 0 in historico_erros:
                ep_conv = historico_erros.index(0) + 1
                max_err = max(historico_erros) if max(historico_erros) > 0 else 1.0
                ax.annotate(
                    f"Convergência na Época {ep_conv}",
                    xy=(ep_conv, 0),
                    xytext=(ep_conv, max_err * 0.45),
                    arrowprops=dict(facecolor="black", shrink=0.1, width=1.5, headwidth=6),
                    fontweight="bold",
                    fontsize=9,
                    ha="center",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="green", alpha=0.9),
                )
            else:
                ax.text(
                    0.5,
                    0.7,
                    "NÃO CONVERGIU\n(Erro nunca zera)",
                    color="red",
                    fontsize=11,
                    fontweight="bold",
                    ha="center",
                    transform=ax.transAxes,
                    bbox=dict(boxstyle="round,pad=0.3", fc="#ffebee", ec="red"),
                )
        elif texto_status:
            ax.text(
                0.5,
                0.78,
                texto_status,
                color="#1b5e20",
                fontsize=10,
                fontweight="bold",
                ha="center",
                transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=0.3", fc="#e8f5e9", ec="#2e7d32"),
            )

        topo_y = max(max(historico_erros) * 1.15, 1.0) if anotar_zero else max(max(historico_erros) * 1.15, 0.2)
        ax.set_ylim(bottom=-0.15 if anotar_zero else -0.05, top=topo_y)
    else:
        ax.set_ylim(bottom=-0.05)

    ax.set_xlabel("Época", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title("Curva de Convergência", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right")


def _salvar_figura_resultados(fig, nome_arquivo_png):
    """Salva a figura exclusivamente dentro da pasta `resultados/` (aceita subpastas)."""
    if nome_arquivo_png:
        destino = PASTA_RESULTADOS / nome_arquivo_png
        destino.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destino, dpi=150)
        print(f"[IMAGEM SALVA] resultados/{nome_arquivo_png}")
    plt.close(fig)


def plotar_reta_e_convergencia(X, t, w, historico_erros, titulo="Porta Lógica", nome_arquivo_png=None):
    """
    Plota lado a lado para 1 neurônio:
      1. Reta de decisão do neurônio (w0 + w1*x1 + w2*x2 = 0) e os 4 pontos;
      2. Curva de convergência do erro ao longo das épocas.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)

    gx = np.linspace(-1.6, 1.6, 200)
    gy = np.linspace(-1.6, 1.6, 200)
    xx, yy = np.meshgrid(gx, gy)

    w0, w1, w2 = w[0], w[1], w[2]
    zz = w0 + w1 * xx + w2 * yy

    if abs(w2) > 1e-6:
        y_linha = -(w1 * gx + w0) / w2
        ax1.plot(gx, y_linha, color="#0d47a1", linewidth=2.5, label="Reta de Decisão")
        eq_str = f"$x_2 = {-w1/w2:+.2f} x_1 {-w0/w2:+.2f}$"
    elif abs(w1) > 1e-6:
        ax1.axvline(x=-w0 / w1, color="#0d47a1", linewidth=2.5, label="Reta de Decisão")
        eq_str = f"$x_1 = {-w0/w1:+.2f}$"
    else:
        eq_str = "Pesos nulos"

    ax1.contourf(xx, yy, zz >= 0, levels=[-0.5, 0.5, 1.5], colors=["#ffebee", "#e3f2fd"], alpha=0.5)
    _desenhar_pontos_2d(ax1, X, t)
    ax1.set_title(f"Reta de Decisão\nEquação: {eq_str}", fontsize=11, fontweight="bold")

    _desenhar_curva_erro(ax2, historico_erros, ylabel="Soma dos Erros Absolutos $\\sum |t - y|$", anotar_zero=True)

    fig.suptitle(titulo, fontsize=13, fontweight="bold")
    _salvar_figura_resultados(fig, nome_arquivo_png)


def plotar_superficie_mlp_e_convergencia(X, t, mlp, historico_erros, titulo="MLP — Porta Lógica", limiar=0.0, nome_arquivo_png=None):
    """
    Plota lado a lado para a MLP (com camada escondida):
      1. Superfície de decisão não-linear aprendida pela MLP no plano (x1, x2);
      2. Curva do erro quadrático ao longo das épocas.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)

    gx = np.linspace(-1.6, 1.6, 150)
    gy = np.linspace(-1.6, 1.6, 150)
    xx, yy = np.meshgrid(gx, gy)
    zz = _avaliar_grade_mlp(mlp, xx, yy)

    ax1.contourf(xx, yy, zz >= limiar, levels=[-0.5, 0.5, 1.5], colors=["#ffebee", "#e3f2fd"], alpha=0.5)
    if np.min(zz) < limiar < np.max(zz):
        ax1.contour(xx, yy, zz, levels=[limiar], colors=["#0d47a1"], linewidths=2.5)
    _desenhar_pontos_2d(ax1, X, t, binario=(limiar == 0.5))
    ax1.set_title("Região de Decisão Não-Linear (MLP)", fontsize=11, fontweight="bold")

    erro_final = historico_erros[-1] if historico_erros else None
    status = f"Erro final: {erro_final:.4f}\n({len(historico_erros)} épocas)" if erro_final is not None else None
    _desenhar_curva_erro(
        ax2,
        historico_erros,
        ylabel="Erro Quadrático na Época $\\frac{1}{2} \\sum (t - y)^2$",
        anotar_zero=False,
        texto_status=status,
    )

    fig.suptitle(titulo, fontsize=13, fontweight="bold")
    _salvar_figura_resultados(fig, nome_arquivo_png)


def _desenhar_superficie_painel(ax, xx, yy, X, t_alvo, mlp, titulo, cor_linha, binario=False):
    """Desenha a região de decisão de uma MLP em um painel específico."""
    limiar = 0.5 if binario else 0.0
    zz = _avaliar_grade_mlp(mlp, xx, yy)
    ax.contourf(xx, yy, zz >= limiar, levels=[-0.5, 0.5, 1.5], colors=["#ffebee", "#e3f2fd"], alpha=0.5)
    if np.min(zz) < limiar < np.max(zz):
        ax.contour(xx, yy, zz, levels=[limiar], colors=[cor_linha], linewidths=2.5)
    _desenhar_pontos_2d(ax, X, t_alvo, binario=binario)
    ax.set_title(titulo, fontsize=11, fontweight="bold")


def plotar_comparacao_ativacoes_porta(
    nome_porta,
    X,
    t_bipolar,
    mlp_bip,
    hist_bip,
    mlp_bin,
    hist_bin,
    res_tanh=None,
    nome_arquivo_png=None,
):
    """
    Gera um painel comparando 2 ou 3 funções de ativação na MLP:
      - Superfície de decisão para cada função (Sigmoide Bipolar, Sigmoide Binária, e opcionalmente tanh);
      - Curvas de convergência do erro quadrático sobrepostas no último painel.
    """
    t_binario = converter_para_binario(t_bipolar)
    modelos = [
        ("Sigmoide Bipolar", "Sigmoide Bipolar\nAlvos -1 / +1 (limiar 0.0)", t_bipolar, mlp_bip, hist_bip, "#0d47a1", "-", False),
        ("Sigmoide Binária", "Sigmoide Binária\nAlvos 0 / 1 (limiar 0.5)", t_binario, mlp_bin, hist_bin, "#e65100", "--", True),
    ]
    if res_tanh is not None:
        mlp_tanh, hist_tanh = res_tanh
        modelos.append(
            ("tanh", "Tangente Hiperbólica (tanh)\nAlvos -1 / +1 (limiar 0.0)", t_bipolar, mlp_tanh, hist_tanh, "#2e7d32", "-.", False)
        )

    n_paineis = len(modelos) + 1
    fig, axes = plt.subplots(1, n_paineis, figsize=(5.5 * n_paineis, 5.2), constrained_layout=True)

    gx = np.linspace(-1.6, 1.6, 140)
    gy = np.linspace(-1.6, 1.6, 140)
    xx, yy = np.meshgrid(gx, gy)

    ax_curva = axes[-1]
    nomes_titulo = []

    for idx, (nome_curto, titulo_painel, t_alvo, mlp_item, hist_item, cor, estilo, eh_binario) in enumerate(modelos):
        _desenhar_superficie_painel(axes[idx], xx, yy, X, t_alvo, mlp_item, titulo_painel, cor, binario=eh_binario)
        epocas = list(range(1, len(hist_item) + 1))
        ax_curva.plot(
            epocas,
            hist_item,
            color=cor,
            linewidth=2.1,
            linestyle=estilo,
            label=f"{nome_curto} (final: {hist_item[-1]:.4f})",
        )
        nomes_titulo.append(nome_curto)

    ax_curva.set_xlabel("Época", fontsize=11)
    ax_curva.set_ylabel("Erro Quadrático $\\frac{1}{2} \\sum (t - y)^2$", fontsize=11)
    ax_curva.set_title("Curvas de Convergência", fontsize=11, fontweight="bold")
    ax_curva.grid(True, linestyle="--", alpha=0.5)
    ax_curva.set_ylim(bottom=-0.05)
    ax_curva.legend(loc="upper right")

    fig.suptitle(f"MLP — Porta {nome_porta}: {' vs '.join(nomes_titulo)}", fontsize=13, fontweight="bold")
    _salvar_figura_resultados(fig, nome_arquivo_png)


def exibir_relatorio_porta(nome_porta, X, X_bias, t, neuronio, historico_erros, nome_arquivo_png=None):
    """
    Exibe no console (e salva no .txt em resultados/) os pesos finais, a tabela
    de previsões, a acurácia e gera a imagem PNG da reta de decisão + convergência.
    """
    erros_limpos = [round(float(e), 4) for e in historico_erros]
    print("\n" + "=" * 65)
    print(f"RESULTADO DA PORTA LÓGICA (1 NEURÔNIO): {nome_porta}")
    print("=" * 65)
    print(f"Pesos finais [w0 (bias), w1, w2]: {np.round(neuronio.w, 6)}")
    print(f"Épocas executadas: {len(erros_limpos)} | Erro por época: {erros_limpos}")

    if 0 in historico_erros:
        print(f"Status: ✔ CONVERGIU na época {historico_erros.index(0) + 1}")
    else:
        print("Status: ✘ NÃO CONVERGIU (erro não chegou a zero)")

    print(f"\n--- Teste das 4 Amostras ({nome_porta}) ---")
    acertos = 0
    for x_i, t_i in zip(X_bias, t):
        y_in = neuronio.entrada_total(x_i)
        y = neuronio.prever(x_i) if hasattr(neuronio, "prever") else neuronio.saida_ativada(y_in)
        correto = (y == t_i)
        if correto:
            acertos += 1
        status = "✔ [OK]" if correto else "✘ [ERRO]"
        print(f"Entrada: ({x_i[1]:+2.0f}, {x_i[2]:+2.0f}) | Alvo: {t_i:+2.0f} | y_in: {y_in:+.4f} | Previsto: {y:+2.0f} | {status}")

    acuracia = (acertos / len(t)) * 100
    print(f"\nAcurácia Final: {acertos}/{len(t)} ({acuracia:.1f}%)")

    nome_png = nome_arquivo_png or f"neuronio_{nome_porta.lower()}.png"
    plotar_reta_e_convergencia(
        X=X,
        t=t,
        w=neuronio.w,
        historico_erros=historico_erros,
        titulo=f"Neurônio Único — Porta {nome_porta}",
        nome_arquivo_png=nome_png,
    )
    print("=" * 65)


def _avaliar_amostras_mlp_porta(X_bias, t_alvo, mlp, binario=False):
    """Imprime a tabela de previsões da MLP para uma porta lógica e retorna a acurácia."""
    limiar = 0.5 if binario else 0.0
    acertos = 0
    for x_i, t_i in zip(X_bias, t_alvo):
        saida = mlp.feedforward(x_i)
        y_val = saida[-1] if isinstance(saida, tuple) else saida
        y_num = float(np.asarray(y_val).ravel()[0])
        if binario:
            classe_prev = 1 if y_num >= limiar else 0
        else:
            classe_prev = 1 if y_num >= limiar else -1
        correto = (classe_prev == t_i)
        if correto:
            acertos += 1
        status = "✔ [OK]" if correto else "✘ [ERRO]"
        alvo_str = f"{int(t_i):2d}" if binario else f"{t_i:+2.0f}"
        prev_str = f"{classe_prev:2d}" if binario else f"{classe_prev:+2d}"
        print(
            f"Entrada: ({x_i[1]:+2.0f}, {x_i[2]:+2.0f}) | Alvo: {alvo_str} | "
            f"Saída y: {y_num:+.4f} | Classe: {prev_str} | {status}"
        )
    return (acertos / len(t_alvo)) * 100


def exibir_relatorio_mlp_porta(nome_porta, X, X_bias, t, mlp, historico_erros, limiar=0.0, nome_arquivo_png=None):
    """
    Exibe no console (e salva no .txt em resultados/) os pesos finais da MLP (V e W),
    o erro inicial/final, a tabela de previsões contínuas vs alvos e gera o gráfico
    da superfície de decisão não-linear.
    """
    print("\n" + "=" * 65)
    print(f"RESULTADO DA PORTA LÓGICA (MLP COM CAMADA ESCONDIDA): {nome_porta}")
    print("=" * 65)
    print(f"Arquitetura: entradas={X.shape[1]} | escondidos={mlp.V.shape[0]} | saídas={mlp.W.shape[0]}")
    print(f"Épocas executadas: {len(historico_erros)}")
    if historico_erros:
        print(f"Erro na 1ª época: {historico_erros[0]:.6f} -> Erro final: {historico_erros[-1]:.6f}")

    print("\nPesos V (entrada -> escondida):")
    print(np.round(mlp.V, 4))
    print("\nPesos W (escondida -> saída):")
    print(np.round(mlp.W, 4))

    print(f"\n--- Teste das 4 Amostras ({nome_porta}) ---")
    acuracia = _avaliar_amostras_mlp_porta(X_bias, t, mlp, binario=(limiar == 0.5))
    print(f"\nAcurácia Final (MLP): {acuracia:.1f}%")

    nome_png = nome_arquivo_png or f"mlp_{nome_porta.lower()}.png"
    plotar_superficie_mlp_e_convergencia(
        X=X,
        t=t,
        mlp=mlp,
        historico_erros=historico_erros,
        titulo=f"MLP (Camada Escondida) — Porta {nome_porta}",
        limiar=limiar,
        nome_arquivo_png=nome_png,
    )
    print("=" * 65)


def exibir_comparacao_ativacoes_porta(
    nome_porta,
    X,
    X_bias,
    t_bipolar,
    res_bipolar,
    res_binaria,
    res_tanh=None,
    nome_arquivo_png=None,
):
    """
    Exibe no console (e salva no .txt em resultados/) o comparativo lado a lado
    entre Sigmoide Bipolar, Sigmoide Binária (e opcionalmente tanh) para uma porta lógica,
    além de gerar a figura correspondente em `resultados/`.
    """
    mlp_bip, hist_bip = res_bipolar
    mlp_bin, hist_bin = res_binaria
    t_binario = converter_para_binario(t_bipolar)

    modelos = [
        ("Sigmoide Bipolar", "alvos -1 / +1", t_bipolar, mlp_bip, hist_bip, False),
        ("Sigmoide Binária", "alvos 0 / 1", t_binario, mlp_bin, hist_bin, True),
    ]
    if res_tanh is not None:
        mlp_tanh, hist_tanh = res_tanh
        modelos.append(("Tangente Hiperbólica (tanh)", "alvos -1 / +1", t_bipolar, mlp_tanh, hist_tanh, False))

    nomes_header = " vs ".join([m[0] for m in modelos])
    print("\n" + "=" * 72)
    print(f"PORTA {nome_porta} — {nomes_header.upper()}")
    print("=" * 72)
    print(f"Arquitetura: n={X.shape[1]}, p={mlp_bip.V.shape[0]}, m={mlp_bip.W.shape[0]} | Épocas: {len(hist_bip)}")

    resumo = []
    for idx, (nome_func, desc_alvos, t_alvo, mlp_item, hist_item, eh_binario) in enumerate(modelos, start=1):
        print(f"\n[{idx}] {nome_func.upper()} ({desc_alvos})")
        print(f"    Erro: época 1 = {hist_item[0]:.6f} -> época final = {hist_item[-1]:.6f}")
        acc = _avaliar_amostras_mlp_porta(X_bias, t_alvo, mlp_item, binario=eh_binario)
        print(f"    Acurácia {nome_func}: {acc:.1f}%")
        resumo.append((nome_func, hist_item[-1], acc))

    print("\n--- Resumo da Comparação ---")
    for nome_func, erro_final, acc in resumo:
        print(f"  {nome_func:<28} -> Erro final: {erro_final:.6f} | Acurácia: {acc:.1f}%")

    if nome_arquivo_png is None:
        sufixo = "bip_vs_bin_vs_tanh" if res_tanh is not None else "bip_vs_bin"
        nome_png = f"mlp_{nome_porta.lower()}_{sufixo}.png"
    else:
        nome_png = nome_arquivo_png

    plotar_comparacao_ativacoes_porta(
        nome_porta=nome_porta,
        X=X,
        t_bipolar=t_bipolar,
        mlp_bip=mlp_bip,
        hist_bip=hist_bip,
        mlp_bin=mlp_bin,
        hist_bin=hist_bin,
        res_tanh=res_tanh,
        nome_arquivo_png=nome_png,
    )
    print("=" * 72)


LETRAS_FAUSETT = ["A", "B", "C", "D", "E", "J", "K"]


def plotar_amostras_fausett(X_limpo, X_ruido, X_ruido20, nome_arquivo_png="fausett_amostras_letras.png"):
    """
    Exibe uma grade 3x7 com as 7 letras da Fausett (primeira fonte, grade 9x7)
    nos três níveis: Limpo, Ruído e Ruído 20.
    """
    conjuntos = [
        ("Limpo", X_limpo),
        ("Ruído", X_ruido),
        ("Ruído 20", X_ruido20),
    ]
    fig, axes = plt.subplots(3, 7, figsize=(12, 5.5), constrained_layout=True)

    for linha, (nome_ds, X_ds) in enumerate(conjuntos):
        for col, letra in enumerate(LETRAS_FAUSETT):
            ax = axes[linha, col]
            img = X_ds[col].reshape(9, 7)
            ax.imshow(img, cmap="Greys", vmin=-1, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if linha == 0:
                ax.set_title(letra, fontsize=12, fontweight="bold")
            if col == 0:
                ax.set_ylabel(nome_ds, fontsize=11, fontweight="bold", rotation=0, labelpad=42, va="center")

    fig.suptitle("Caracteres da Fausett (9×7) — Limpo vs Ruído vs Ruído 20", fontsize=13, fontweight="bold")
    _salvar_figura_resultados(fig, nome_arquivo_png)


def _desenhar_heatmap_confusao(ax, matriz, rotulos, titulo):
    """Desenha uma matriz de confusão anotada em um eixo Matplotlib."""
    ax.imshow(matriz, cmap="Blues", interpolation="nearest")
    n = len(rotulos)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(rotulos, fontsize=9, fontweight="bold")
    ax.set_yticklabels(rotulos, fontsize=9, fontweight="bold")
    ax.set_xlabel("Classe Prevista", fontsize=10)
    ax.set_ylabel("Classe Real", fontsize=10)
    ax.set_title(titulo, fontsize=11, fontweight="bold")

    limite = matriz.max() / 2.0 if matriz.size > 0 else 0.0
    for i in range(n):
        for j in range(n):
            valor = int(matriz[i, j])
            cor_txt = "white" if valor > limite else "#1a1a1a"
            ax.text(j, i, str(valor), ha="center", va="center", color=cor_txt, fontsize=9, fontweight="bold")


_ESTILOS_ATIVACOES_FAUSETT = {
    "sigmoide_bipolar": ("Sigmoide Bipolar", "#0d47a1", "-"),
    "sigmoide_binaria": ("Sigmoide Binária", "#e65100", "--"),
    "tanh": ("tanh", "#2e7d32", "-."),
    "softsign": ("Softsign", "#6a1b9a", ":"),
    "relu": ("ReLU (esc) + Bipolar (saí)", "#00838f", "-"),
    "leaky_relu": ("Leaky ReLU (esc) + Bipolar (saí)", "#ad1457", "--"),
}


def _resolver_estilo_fausett(chave, idx_fallback=0):
    """Retorna (nome_exibicao, cor, estilo_linha) para uma chave de ativação."""
    if chave in _ESTILOS_ATIVACOES_FAUSETT:
        return _ESTILOS_ATIVACOES_FAUSETT[chave]
    cores = ["#455a64", "#795548", "#37474f"]
    return (chave, cores[idx_fallback % len(cores)], "-")


def plotar_comparacao_fausett(modelos, resultados_avaliacao, nome_arquivo_png=None):
    """
    Gera painel comparando as curvas de erro (treino limpo) e as matrizes de
    confusão 7x7 em Ruído 20 para cada função de ativação testada.
    """
    n_modelos = len(modelos)

    if n_modelos <= 3:
        fig, axes = plt.subplots(1, n_modelos + 1, figsize=(5.2 * (n_modelos + 1), 4.8), constrained_layout=True)
        ax_curva = axes[0]
        axes_matrizes = list(axes[1:])
    else:
        n_cols = 3
        n_linhas_mat = math.ceil(n_modelos / n_cols)
        fig = plt.figure(figsize=(16.5, 4.2 + 4.4 * n_linhas_mat), constrained_layout=True)
        gs = GridSpec(1 + n_linhas_mat, n_cols, figure=fig, height_ratios=[0.95] + [1.0] * n_linhas_mat)
        ax_curva = fig.add_subplot(gs[0, :])
        axes_matrizes = [fig.add_subplot(gs[1 + i // n_cols, i % n_cols]) for i in range(n_modelos)]
        for vazio in range(n_modelos, n_linhas_mat * n_cols):
            ax_vazio = fig.add_subplot(gs[1 + vazio // n_cols, vazio % n_cols])
            ax_vazio.axis("off")

    nomes_titulo = []

    for idx, (nome_func, mlp_item, hist_item, cor, estilo) in enumerate(modelos):
        epocas = list(range(1, len(hist_item) + 1))
        ax_curva.plot(
            epocas,
            hist_item,
            color=cor,
            linewidth=2.0,
            linestyle=estilo,
            label=f"{nome_func} (final: {hist_item[-1]:.4f})",
        )
        nomes_titulo.append(nome_func)

        res_r20 = resultados_avaliacao[nome_func]["Ruído 20"]
        _desenhar_heatmap_confusao(
            axes_matrizes[idx],
            res_r20["matriz"],
            LETRAS_FAUSETT,
            titulo=f"{nome_func}\nRuído 20 ({res_r20['acc']:.1f}%)",
        )

    ax_curva.set_xlabel("Época", fontsize=11)
    ax_curva.set_ylabel("Erro Quadrático (escala log)", fontsize=11)
    ax_curva.set_title("Curvas de Convergência (Treino Limpo)", fontsize=11, fontweight="bold")
    ax_curva.set_yscale("log")
    ax_curva.grid(True, which="both", linestyle="--", alpha=0.4)
    ax_curva.legend(loc="upper right", ncol=2 if n_modelos > 3 else 1)

    titulo_geral = (
        "MLP — Caracteres Fausett: Comparativo das 6 Funções de Ativação"
        if n_modelos > 3
        else f"MLP — Caracteres Fausett: {' vs '.join(nomes_titulo)}"
    )
    fig.suptitle(titulo_geral, fontsize=13, fontweight="bold")
    _salvar_figura_resultados(fig, nome_arquivo_png)


def salvar_comparacao_3colunas_fausett(dados_conjuntos, modelos, extrair_classes_reais, subpasta="fausett"):
    """
    Gera `resultados/<subpasta>/fausett_previsoes_3colunas.txt` exibindo para cada
    modelo e cada amostra de teste (Ruído 20 e Ruído) 3 colunas lado a lado:
      Coluna 1: Matriz 9x7 visual do caractere testado;
      Coluna 2: Resposta correta (letra + label bipolar + origem);
      Coluna 3: Resultado previsto pelo modelo (letra + status + ativações).
    """
    X_limpo_bias, _ = dados_conjuntos["Limpo"]
    linhas_txt = [
        "=" * 98,
        "COMPARAÇÃO DE PREVISÕES NA FAUSETT — FORMATO 3 COLUNAS (MATRIZ | CORRETA | PREVISTO)",
        "Legenda da matriz 9x7: '#' = traço (+1) | '.' = fundo (-1)",
        "=" * 98,
    ]

    conjuntos_teste = [nome for nome in ["Ruído 20", "Ruído"] if nome in dados_conjuntos]

    for nome_func, mlp_item, _, _, _ in modelos:
        linhas_txt.extend(["", "#" * 98, f"MODELO: {nome_func.upper()}", "#" * 98])

        for nome_ds in conjuntos_teste:
            X_ds_bias, T_ds = dados_conjuntos[nome_ds]
            reais = extrair_classes_reais(T_ds)
            acertos = 0
            blocos = []

            for i in range(len(X_ds_bias)):
                x_i = X_ds_bias[i]
                saida = mlp_item.feedforward(x_i)
                y = saida[-1] if isinstance(saida, tuple) else saida
                y_arr = np.asarray(y).ravel()
                prev_idx = int(np.argmax(y_arr))
                real_idx = int(reais[i])
                acertou = (prev_idx == real_idx)
                if acertou:
                    acertos += 1

                letra_real = LETRAS_FAUSETT[real_idx]
                letra_prev = LETRAS_FAUSETT[prev_idx]
                status = "✔ [OK]" if acertou else "✘ [ERRO]"
                fonte = (i // 7) + 1
                n_diff = int(np.sum(x_i[1:] != X_limpo_bias[i, 1:]))
                label_str = "[" + ",".join(f"{int(v):2d}" for v in T_ds[i]) + "]"

                top3 = np.argsort(y_arr)[::-1][:3]
                top3_str = " ".join(f"{LETRAS_FAUSETT[k]}({y_arr[k]:+.2f})" for k in top3)

                col2 = [
                    f"Letra:   {letra_real} (índice {real_idx})",
                    f"Label:   {label_str}",
                    f"Amostra: {i:2d} (Fonte {fonte})",
                    f"Ruído:   {n_diff:2d} px alterados",
                    "", "", "", "", "",
                ]
                col3 = [
                    f"Previsto: {letra_prev}   {status}",
                    f"y_prev ({letra_prev}): {y_arr[prev_idx]:+.4f}",
                    f"y_real ({letra_real}): {y_arr[real_idx]:+.4f}",
                    f"Top 3: {top3_str}",
                    "", "", "", "", "",
                ]

                mat = x_i[1:].reshape(9, 7)
                bloco_linhas = []
                for r in range(9):
                    col1_str = " ".join("#" if v > 0 else "." for v in mat[r])
                    bloco_linhas.append(f" {col1_str:<17} | {col2[r]:<34} | {col3[r]}")
                bloco_linhas.append("-" * 98)
                blocos.extend(bloco_linhas)

            acc_ds = (acertos / len(X_ds_bias)) * 100.0
            linhas_txt.append(f"\n>>> CONJUNTO DE TESTE: {nome_ds} — Acurácia: {acertos}/{len(X_ds_bias)} ({acc_ds:.1f}%)")
            linhas_txt.append(f" {'LETRA (9x7)':<17} | {'RESPOSTA CORRETA':<34} | {'RESULTADO PREVISTO'}")
            linhas_txt.append("-" * 98)
            linhas_txt.extend(blocos)

    caminho_txt = PASTA_RESULTADOS / subpasta / "fausett_previsoes_3colunas.txt"
    caminho_txt.parent.mkdir(parents=True, exist_ok=True)
    caminho_txt.write_text("\n".join(linhas_txt) + "\n", encoding="utf-8")
    print(f"[TEXTO 3 COLUNAS SALVO] resultados/{subpasta}/fausett_previsoes_3colunas.txt")


def exibir_comparacao_fausett(
    dados_conjuntos,
    res_bipolar=None,
    res_binaria=None,
    res_tanh=None,
    modelos_treinados=None,
    subpasta="fausett",
    nome_arquivo_png=None,
):
    """
    Avalia os modelos treinados nos conjuntos Limpo, Ruído e Ruído 20 usando as
    métricas de `mlp/metricas.py`, imprime o comparativo + matrizes de confusão e
    gera os gráficos e o arquivo de 3 colunas na pasta `resultados/<subpasta>/`.
    """
    from mlp.metricas import (
        extrair_classes_reais,
        prever_classes_mlp,
        calcular_acuracia,
        matriz_confusao,
    )

    if modelos_treinados is None:
        if isinstance(res_bipolar, dict):
            modelos_treinados = res_bipolar
        else:
            modelos_treinados = {}
            if res_bipolar is not None:
                modelos_treinados["sigmoide_bipolar"] = res_bipolar
            if res_binaria is not None:
                modelos_treinados["sigmoide_binaria"] = res_binaria
            if res_tanh is not None:
                modelos_treinados["tanh"] = res_tanh

    modelos = []
    for idx_m, (chave, (mlp_item, hist_item)) in enumerate(modelos_treinados.items()):
        nome_exib, cor, estilo = _resolver_estilo_fausett(chave, idx_m)
        modelos.append((nome_exib, mlp_item, hist_item, cor, estilo))

    if not modelos:
        print("[AVISO] Nenhum modelo foi passado para exibir_comparacao_fausett.")
        return

    X_limpo_bias, _ = dados_conjuntos["Limpo"]
    primeiro_mlp = modelos[0][1]

    X_ruido_bias, _ = dados_conjuntos["Ruído"]
    X_ruido20_bias, _ = dados_conjuntos["Ruído 20"]
    plotar_amostras_fausett(
        X_limpo_bias[:, 1:],
        X_ruido_bias[:, 1:],
        X_ruido20_bias[:, 1:],
        nome_arquivo_png=f"{subpasta}/dados/fausett_amostras_letras.png",
    )

    resultados_avaliacao = {}

    print("\n" + "=" * 76)
    print("CARACTERES DA FAUSETT — COMPARATIVO ENTRE FUNÇÕES DE ATIVAÇÃO (MLP)")
    print("=" * 76)
    print(f"Arquitetura: n=63 | p={primeiro_mlp.V.shape[0]} | m={primeiro_mlp.W.shape[0]} | Épocas: {len(modelos[0][2])}")

    for nome_func, mlp_item, hist_item, _, _ in modelos:
        resultados_avaliacao[nome_func] = {}
        print(f"\n[{nome_func.upper()}] Erro treino: época 1 = {hist_item[0]:.4f} -> final = {hist_item[-1]:.4f}")

        for nome_ds, (X_ds_bias, T_ds) in dados_conjuntos.items():
            reais = extrair_classes_reais(T_ds)
            prevs = prever_classes_mlp(mlp_item, X_ds_bias)
            acc = calcular_acuracia(reais, prevs)
            mat = matriz_confusao(reais, prevs, n_classes=len(LETRAS_FAUSETT))

            acertos = int(np.sum(reais == prevs))
            resultados_avaliacao[nome_func][nome_ds] = {"acc": acc, "matriz": mat}
            print(f"  - {nome_ds:<9}: {acertos:2d}/{len(reais)} ({acc:5.1f}%)")

            erros_idx = np.where(reais != prevs)[0]
            for idx_amostra in erros_idx:
                print(
                    f"      ✘ Amostra {idx_amostra:2d}: real = {LETRAS_FAUSETT[reais[idx_amostra]]} "
                    f"| previsto = {LETRAS_FAUSETT[prevs[idx_amostra]]}"
                )

        print("\n  Matriz de Confusão (Ruído 20) — linhas=Real, colunas=Previsto:")
        print("      " + " ".join(f"{l:>3}" for l in LETRAS_FAUSETT))
        mat_r20 = resultados_avaliacao[nome_func]["Ruído 20"]["matriz"]
        for i, letra in enumerate(LETRAS_FAUSETT):
            linha_str = " ".join(f"{mat_r20[i, j]:3d}" for j in range(len(LETRAS_FAUSETT)))
            print(f"   {letra}  {linha_str}")

    print("\n--- Resumo Geral (Acurácia nos 3 Conjuntos) ---")
    print(f"  {'Função':<34} | {'Erro Final':>10} | {'Limpo':>7} | {'Ruído':>7} | {'Ruído 20':>8}")
    print("  " + "-" * 78)
    for nome_func, _, hist_item, _, _ in modelos:
        av = resultados_avaliacao[nome_func]
        print(
            f"  {nome_func:<34} | {hist_item[-1]:10.4f} | "
            f"{av['Limpo']['acc']:6.1f}% | {av['Ruído']['acc']:6.1f}% | {av['Ruído 20']['acc']:7.1f}%"
        )

    if nome_arquivo_png is None:
        if len(modelos) > 3:
            nome_png = f"{subpasta}/mlp_fausett_todas_ativacoes.png"
        elif len(modelos) == 3:
            nome_png = f"{subpasta}/mlp_fausett_bip_vs_bin_vs_tanh.png"
        else:
            nome_png = f"{subpasta}/mlp_fausett_bip_vs_bin.png"
    else:
        nome_png = nome_arquivo_png

    plotar_comparacao_fausett(
        modelos=modelos,
        resultados_avaliacao=resultados_avaliacao,
        nome_arquivo_png=nome_png,
    )
    salvar_comparacao_3colunas_fausett(
        dados_conjuntos=dados_conjuntos,
        modelos=modelos,
        extrair_classes_reais=extrair_classes_reais,
        subpasta=subpasta,
    )
    print("=" * 76)


def _plotar_grade_completa_csv_fausett(nome_csv, X, T, nome_arquivo_png, X_limpo_ref=None):
    """
    Desenha todas as 21 amostras (3 fontes x 7 letras) de um CSV da Fausett,
    mostrando cada matriz 9x7 com grade de pixels e o label exato da classe.
    """
    fig, axes = plt.subplots(3, 7, figsize=(17.5, 9.2), constrained_layout=True)

    for linha in range(3):
        for col in range(7):
            idx = linha * 7 + col
            ax = axes[linha, col]
            img = X[idx].reshape(9, 7)

            ax.imshow(
                img,
                cmap="Greys",
                vmin=-1,
                vmax=1,
                interpolation="nearest",
                extent=[-0.5, 6.5, 8.5, -0.5],
            )
            ax.set_xticks(np.arange(-0.5, 7, 1), minor=True)
            ax.set_yticks(np.arange(-0.5, 9, 1), minor=True)
            ax.grid(which="minor", color="#bdbdbd", linestyle="-", linewidth=0.6)
            ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)

            if X_limpo_ref is not None:
                diff = img != X_limpo_ref[idx].reshape(9, 7)
                n_diff = int(np.sum(diff))
                for r, c in zip(*np.where(diff)):
                    ax.add_patch(
                        Rectangle(
                            (c - 0.48, r - 0.48),
                            0.96,
                            0.96,
                            fill=False,
                            edgecolor="#d32f2f",
                            linewidth=1.5,
                        )
                    )
                ax.set_xlabel(
                    f"Linha {idx} · {n_diff} px ruído",
                    fontsize=8.5,
                    color="#b71c1c" if n_diff > 0 else "#333333",
                    fontweight="bold" if n_diff > 0 else "normal",
                )
            else:
                ax.set_xlabel(f"Linha {idx}", fontsize=8.5, color="#333333")

            if linha == 0:
                bip_str = "[" + ",".join(f"{int(v)}" for v in T[idx]) + "]"
                bin_str = "".join("1" if v > 0 else "0" for v in T[idx])
                classe_idx = int(np.argmax(T[idx]))
                ax.set_title(
                    f"{LETRAS_FAUSETT[classe_idx]}\n{bip_str}\nbin: {bin_str}",
                    fontsize=8.5,
                    fontweight="bold",
                    pad=8,
                )

            if col == 0:
                ax.set_ylabel(f"Fonte {linha + 1}", fontsize=11, fontweight="bold", labelpad=8)

    if X_limpo_ref is not None:
        titulo = f"Caracteres Fausett — {nome_csv} (21 amostras 9×7 | borda vermelha = pixel alterado vs limpo)"
    else:
        titulo = f"Caracteres Fausett — {nome_csv} (21 amostras 9×7 | traço=+1, fundo=-1)"

    fig.suptitle(titulo, fontsize=13, fontweight="bold")
    _salvar_figura_resultados(fig, nome_arquivo_png)


def gerar_visualizacao_csvs_fausett():
    """
    Lê os 3 arquivos CSV de `data/caracteres_fausett/` e gera em `resultados/fausett/dados/`:
      - fausett_limpo_matrizes.png
      - fausett_ruido_matrizes.png
      - fausett_ruido20_matrizes.png
      - fausett_matrizes_e_labels.txt
    """
    pasta_fausett = DIRETORIO_RAIZ / "data" / "caracteres_fausett"
    arquivos = [
        ("caracteres-limpo.csv", "fausett/dados/fausett_limpo_matrizes.png", False),
        ("caracteres-ruido.csv", "fausett/dados/fausett_ruido_matrizes.png", True),
        ("caracteres_ruido20.csv", "fausett/dados/fausett_ruido20_matrizes.png", True),
    ]

    dados_carregados = {}
    for nome_csv, _, _ in arquivos:
        caminho = pasta_fausett / nome_csv
        d = np.loadtxt(caminho, delimiter=",", encoding="utf-8-sig")
        dados_carregados[nome_csv] = (d[:, :63], d[:, 63:])

    X_limpo_ref, _ = dados_carregados["caracteres-limpo.csv"]

    for nome_csv, nome_png, usar_ref in arquivos:
        X_ds, T_ds = dados_carregados[nome_csv]
        _plotar_grade_completa_csv_fausett(
            nome_csv=nome_csv,
            X=X_ds,
            T=T_ds,
            nome_arquivo_png=nome_png,
            X_limpo_ref=X_limpo_ref if usar_ref else None,
        )

    caminho_txt = PASTA_RESULTADOS / "fausett" / "dados" / "fausett_matrizes_e_labels.txt"
    caminho_txt.parent.mkdir(parents=True, exist_ok=True)
    linhas_txt = [
        "=" * 78,
        "MAPA EXATO DOS CARACTERES FAUSETT (21 LINHAS x 70 COLUNAS POR CSV)",
        "63 primeiras colunas = matriz 9x7 (+1 = traço, -1 = fundo)",
        "7 últimas colunas    = label one-hot bipolar de 7 posições",
        "=" * 78,
        "",
        "Tabela de Labels (7 classes):",
    ]
    for idx_l, letra in enumerate(LETRAS_FAUSETT):
        vet_bip = [1 if j == idx_l else -1 for j in range(7)]
        vet_bin = "".join("1" if j == idx_l else "0" for j in range(7))
        linhas_txt.append(f"  Índice {idx_l} | Letra {letra} | Bipolar: {vet_bip} | Binário: {vet_bin}")

    for nome_csv, _, usar_ref in arquivos:
        X_ds, T_ds = dados_carregados[nome_csv]
        linhas_txt.extend(["", "=" * 78, f"ARQUIVO: {nome_csv} (shape: {X_ds.shape[0]} amostras x {X_ds.shape[1] + T_ds.shape[1]} colunas)", "=" * 78])
        for i in range(len(X_ds)):
            classe_idx = int(np.argmax(T_ds[i]))
            letra = LETRAS_FAUSETT[classe_idx]
            fonte = (i // 7) + 1
            bip = [int(v) for v in T_ds[i]]
            bin_str = "".join("1" if v > 0 else "0" for v in T_ds[i])
            diff_str = f" | pixels alterados vs limpo: {int(np.sum(X_ds[i] != X_limpo_ref[i]))}" if usar_ref else ""
            linhas_txt.append(f"\n[Linha {i:2d} | Fonte {fonte} | Letra {letra}] Label bipolar={bip} | bin={bin_str}{diff_str}")
            linhas_txt.append("  Visual (9x7)       |  Matriz Numérica (+1 / -1)")
            mat = X_ds[i].reshape(9, 7)
            for row in mat:
                vis_str = " ".join("#" if v > 0 else "." for v in row)
                num_str = " ".join(f"{int(v):2d}" for v in row)
                linhas_txt.append(f"  {vis_str}      |  {num_str}")

    caminho_txt.write_text("\n".join(linhas_txt) + "\n", encoding="utf-8")
    print("[TEXTO SALVO] resultados/fausett/dados/fausett_matrizes_e_labels.txt")


def _salvar_figura_caminho(fig, caminho_saida, fechar=True):
    """Salva uma figura Matplotlib no caminho informado e fecha opcionalmente."""
    if caminho_saida is not None:
        destino = Path(caminho_saida)
        destino.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destino, dpi=150)
        try:
            rel = destino.relative_to(DIRETORIO_RAIZ)
            print(f"[IMAGEM SALVA] {rel.as_posix()}")
        except ValueError:
            print(f"[IMAGEM SALVA] {destino}")
    if fechar:
        plt.close(fig)
    return caminho_saida


def plotar_amostras_caracteres_completo(X, T, nomes, caminho_saida, fechar=True, titulo=None):
    """
    Exibe uma grade 2×13 com um exemplo 10×12 de cada letra (A–Z) do conjunto completo.
    Neste dataset, traço = -1 (preto) e fundo = +1 (branco), logo usa cmap="gray".
    """
    classes = np.argmax(T, axis=1)
    fig, axes = plt.subplots(2, 13, figsize=(15.5, 3.6), constrained_layout=True)

    for k, ax in enumerate(axes.ravel()):
        if k < len(nomes):
            candidatos = np.where(classes == k)[0]
            if len(candidatos) > 0:
                idx = int(candidatos[0])
                img = X[idx].reshape(10, 12)
                ax.imshow(img, cmap="gray", vmin=-1, vmax=1, interpolation="nearest")
                ax.set_title(nomes[k], fontsize=11, fontweight="bold")
            else:
                ax.axis("off")
        ax.set_xticks([])
        ax.set_yticks([])
        if k >= len(nomes):
            ax.axis("off")

    titulo_fig = titulo or "Caracteres Completo (10×12) — Um Exemplo por Letra (traço=-1, fundo=+1)"
    fig.suptitle(titulo_fig, fontsize=13, fontweight="bold")
    return _salvar_figura_caminho(fig, caminho_saida, fechar=fechar)


def plotar_curva_erro_validacao(hist_tr, hist_val, n_tr, n_val, melhor_epoca, caminho_saida, fechar=True, titulo=None):
    """
    Plota as curvas de erro quadrático médio por amostra (Treino vs Validação)
    em escala logarítmica com eixo X 1-indexado e marcação da melhor época.
    """
    epocas = np.arange(1, len(hist_tr) + 1)
    erro_tr_medio = np.maximum(np.asarray(hist_tr, dtype=float) / n_tr, 1e-12)

    fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
    ax.plot(epocas, erro_tr_medio, color="#1976d2", linewidth=2.0, label="Treino (médio/amostra)")

    if hist_val is not None and len(hist_val) > 0:
        erro_val_medio = np.maximum(np.asarray(hist_val, dtype=float) / n_val, 1e-12)
        ax.plot(epocas[:len(erro_val_medio)], erro_val_medio, color="#e65100",
                linewidth=2.0, label="Validação (médio/amostra)")

    if melhor_epoca is not None:
        ax.axvline(melhor_epoca + 1, ls="--", color="#424242", linewidth=1.4,
                   label=f"Melhor época ({melhor_epoca + 1})")

    ax.set_xlabel("Época", fontsize=11)
    ax.set_ylabel("Erro quadrático médio por amostra (escala log)", fontsize=11)
    ax.set_title(titulo or "Curva de Erro: Treino × Validação", fontsize=12, fontweight="bold")
    ax.set_yscale("log")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right")
    return _salvar_figura_caminho(fig, caminho_saida, fechar=fechar)


def plotar_convergencia_pesos(delta_V, delta_W, melhor_epoca, caminho_saida, fechar=True, titulo=None):
    """
    Convergência dos pesos: ||ΔV|| e ||ΔW|| (quanto cada matriz mudou em uma época).
    Quando a rede converge, as correções de cada época ficam cada vez menores.
    """
    epocas = np.arange(1, len(delta_W) + 1)
    fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
    if delta_V is not None and len(delta_V) > 0:
        ax.plot(epocas, delta_V, color="#1976d2", linewidth=2.0, label="||ΔV||  (entrada → escondida)")
    ax.plot(epocas, delta_W, color="#e65100", linewidth=2.0, label="||ΔW||  (escondida → saída)")
    if melhor_epoca is not None:
        ax.axvline(melhor_epoca + 1, ls="--", color="#424242", linewidth=1.4,
                   label=f"Melhor época ({melhor_epoca + 1})")
    ax.set_xlabel("Época", fontsize=11)
    ax.set_ylabel("Variação dos pesos na época (escala log)", fontsize=11)
    ax.set_title(titulo or "Convergência dos pesos", fontsize=12, fontweight="bold")
    ax.set_yscale("log")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right")
    return _salvar_figura_caminho(fig, caminho_saida, fechar=fechar)


def plotar_matrizes_lado_a_lado(lista_cm, titulos, nomes, caminho_saida, fechar=True, titulo=None):
    """Várias matrizes de confusão 26x26 lado a lado (2 colunas), para comparar condições de treino."""
    n = len(lista_cm)
    n_col = 2
    n_lin = int(math.ceil(n / n_col))
    fig, eixos = plt.subplots(n_lin, n_col, figsize=(13, 6.2 * n_lin), constrained_layout=True)
    eixos = np.atleast_1d(eixos).ravel()
    for ax, cm, tit in zip(eixos, lista_cm, titulos):
        ax.imshow(cm, cmap="Blues", interpolation="nearest", vmin=0, vmax=max(int(cm.max()), 1))
        ax.set_xticks(range(len(nomes)))
        ax.set_xticklabels(nomes, fontsize=7)
        ax.set_yticks(range(len(nomes)))
        ax.set_yticklabels(nomes, fontsize=7)
        ax.set_xlabel("Prevista", fontsize=9)
        ax.set_ylabel("Real", fontsize=9)
        ax.set_title(tit, fontsize=10.5, fontweight="bold")
        limiar = cm.max() / 2.0
        for i, j in zip(*np.nonzero(cm)):
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", fontsize=6,
                    color="white" if cm[i, j] > limiar else ("#b71c1c" if i != j else "#1a1a1a"))
    for ax in eixos[n:]:
        ax.axis("off")
    if titulo:
        fig.suptitle(titulo, fontsize=13, fontweight="bold")
    return _salvar_figura_caminho(fig, caminho_saida, fechar=fechar)


def plotar_matriz_confusao_completa(cm, nomes, acc, caminho_saida, fechar=True, titulo=None):
    """Plota a matriz de confusão 26×26 anotada nas células não-nulas."""
    fig, ax = plt.subplots(figsize=(10.5, 9.2), constrained_layout=True)
    im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
    ax.set_xticks(range(len(nomes)))
    ax.set_xticklabels(nomes, fontsize=9, fontweight="bold")
    ax.set_yticks(range(len(nomes)))
    ax.set_yticklabels(nomes, fontsize=9, fontweight="bold")
    ax.set_xlabel("Classe prevista", fontsize=11)
    ax.set_ylabel("Classe real", fontsize=11)
    titulo_fig = titulo or f"Matriz de Confusão no TESTE ({int(cm.sum())} amostras) — Acurácia {acc:.1f}%"
    ax.set_title(titulo_fig, fontsize=12, fontweight="bold")

    limiar = cm.max() / 2.0 if cm.size > 0 else 0.0
    for i, j in zip(*np.nonzero(cm)):
        ax.text(
            j, i, str(int(cm[i, j])),
            ha="center", va="center", fontsize=7.5,
            fontweight="bold" if i == j else "normal",
            color="white" if cm[i, j] > limiar else "#1a1a1a",
        )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    return _salvar_figura_caminho(fig, caminho_saida, fechar=fechar)


def plotar_acuracia_por_letra(cm, nomes, acc_geral, caminho_saida, fechar=True, titulo=None):
    """Plota gráfico de barras com a acurácia (%) de cada uma das 26 letras no teste."""
    totais = cm.sum(axis=1)
    acc_cls = np.where(totais > 0, (np.diag(cm) / np.maximum(totais, 1)) * 100.0, 0.0)
    cores = ["#2e7d32" if a >= 99.9 else ("#1976d2" if a >= acc_geral else "#d32f2f") for a in acc_cls]

    fig, ax = plt.subplots(figsize=(12.5, 4.8), constrained_layout=True)
    barras = ax.bar(range(len(nomes)), acc_cls, color=cores, edgecolor="#263238", linewidth=0.6)
    ax.axhline(acc_geral, color="#424242", linestyle="--", linewidth=1.4,
               label=f"Média geral ({acc_geral:.1f}%)")

    for barra, val in zip(barras, acc_cls):
        ax.text(barra.get_x() + barra.get_width() / 2, val + 1.5, f"{val:.0f}%",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.set_xticks(range(len(nomes)))
    ax.set_xticklabels(nomes, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.set_xlabel("Letra (Classe Real)", fontsize=11)
    ax.set_ylabel("Acurácia no Teste (%)", fontsize=11)
    ax.set_title(titulo or "Acurácia por Letra no Conjunto de Teste", fontsize=12, fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="lower right")
    return _salvar_figura_caminho(fig, caminho_saida, fechar=fechar)


def plotar_erros_teste_completo(X_teste_sem_bias, reais, previstas, saidas_te, nomes,
                                idx_teste, caminho_saida, max_amostras=25, fechar=True, titulo=None):
    """
    Exibe uma grade visual 10×12 das amostras classificadas incorretamente no teste,
    indicando letra real, prevista, índice original e valores da camada de saída.
    """
    erros_pos = np.where(reais != previstas)[0]
    if len(erros_pos) == 0:
        print("[AVISO] Nenhum erro no conjunto de teste; gráfico de erros não gerado.")
        return None

    exibidos = erros_pos[:max_amostras]
    n_exib = len(exibidos)
    n_cols = min(5, n_exib)
    n_linhas = math.ceil(n_exib / n_cols)

    fig, axes = plt.subplots(n_linhas, n_cols, figsize=(2.7 * n_cols, 2.9 * n_linhas), constrained_layout=True)
    axes_lista = np.atleast_1d(axes).ravel()

    for pos_ax, pos in enumerate(exibidos):
        ax = axes_lista[pos_ax]
        img = X_teste_sem_bias[pos].reshape(10, 12)
        real_c, prev_c = int(reais[pos]), int(previstas[pos])
        ax.imshow(img, cmap="gray", vmin=-1, vmax=1, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"Real: {nomes[real_c]} → Prev: {nomes[prev_c]}",
                     fontsize=10, fontweight="bold", color="#b71c1c")
        ax.set_xlabel(
            f"Amostra #{int(idx_teste[pos])}\ny_prev={saidas_te[pos, prev_c]:+.2f} | y_real={saidas_te[pos, real_c]:+.2f}",
            fontsize=8, color="#333333",
        )

    for ax_vazio in axes_lista[n_exib:]:
        ax_vazio.axis("off")

    sufixo = f" (mostrando {n_exib} de {len(erros_pos)})" if len(erros_pos) > max_amostras else f" ({len(erros_pos)} erro(s) em {len(reais)})"
    titulo_base = titulo or "Amostras Erradas no Conjunto de Teste"
    fig.suptitle(f"{titulo_base}{sufixo}", fontsize=13, fontweight="bold")
    return _salvar_figura_caminho(fig, caminho_saida, fechar=fechar)


def _prototipos_medoides_treino(X_sem_bias, classes, idx_treino, n_classes):
    """Retorna índice e matriz 10x12 do medoide de cada classe usando apenas X[idx_treino]."""
    X_tr = X_sem_bias[idx_treino]
    cls_tr = classes[idx_treino]
    prototipos = {}
    for k in range(n_classes):
        cand = X_tr[cls_tr == k]
        media = cand.mean(axis=0)
        melhor_pos = int(np.argmin(np.linalg.norm(cand - media, axis=1)))
        prototipos[k] = cand[melhor_pos].reshape(10, 12)
    return prototipos


def salvar_comparacao_3colunas_completo(
    X_sem_bias,
    T,
    nomes,
    idx_treino,
    idx_teste,
    saidas_teste,
    caminho_saida,
    titulo_modelo="MLP — CARACTERES COMPLETO (sigmoide_binaria, p=90, alpha=0.1)",
    X_teste_ext=None,
    T_teste_ext=None,
    nome_origem_ext=None,
):
    """
    Gera arquivo .txt no formato 3 colunas comparando lado a lado as matrizes 10x12:
      Coluna 1: Letra de entrada testada;
      Coluna 2: Protótipo (medoide do treino) da resposta correta esperada;
      Coluna 3: Protótipo (medoide do treino) da solução prevista pelo modelo.
    Inclui estatísticas globais (Top-1, Top-3, inéditas, confiança e margem) e destaca
    todos os erros antes da listagem completa das amostras.

    Quando `X_teste_ext` e `T_teste_ext` são fornecidos, os protótipos de treino e a
    checagem de duplicatas continuam vindo estritamente de `X_sem_bias[idx_treino]`,
    enquanto as amostras avaliadas vêm do conjunto externo.
    """
    classes_treino = np.argmax(T, axis=1)
    n_classes = len(nomes)
    prototipos = _prototipos_medoides_treino(X_sem_bias, classes_treino, idx_treino, n_classes)
    vistos_treino = {X_sem_bias[int(i)].tobytes() for i in idx_treino}

    modo_externo = X_teste_ext is not None
    if modo_externo:
        if T_teste_ext is None:
            raise ValueError("T_teste_ext é obrigatório quando X_teste_ext é informado.")
        X_eval = np.asarray(X_teste_ext, dtype=np.float64)
        reais = np.argmax(np.asarray(T_teste_ext, dtype=np.float64), axis=1)
        idx_eval = np.arange(len(X_eval)) if idx_teste is None else np.asarray(idx_teste)
        ineditas_mask = np.array([X_eval[j].tobytes() not in vistos_treino for j in range(len(X_eval))])
        origem_label = nome_origem_ext or "CSV externo"
    else:
        idx_eval = np.asarray(idx_teste)
        X_eval = X_sem_bias[idx_eval]
        reais = classes_treino[idx_eval]
        ineditas_mask = np.array([X_sem_bias[int(i)].tobytes() not in vistos_treino for i in idx_eval])
        origem_label = None

    saidas_arr = np.asarray(saidas_teste, dtype=np.float64)
    previstas = np.argmax(saidas_arr, axis=1)

    ordens = np.argsort(saidas_arr, axis=1)[:, ::-1]
    acertos_top1 = (reais == previstas)
    acertos_top3 = np.array([reais[j] in ordens[j, :3] for j in range(len(reais))])
    acertos_top5 = np.array([reais[j] in ordens[j, :5] for j in range(len(reais))])
    ranks_reais = np.array([int(np.where(ordens[j] == reais[j])[0][0]) + 1 for j in range(len(reais))])

    y_top1 = np.array([saidas_arr[j, ordens[j, 0]] for j in range(len(reais))])
    y_top2 = np.array([saidas_arr[j, ordens[j, 1]] for j in range(len(reais))])
    margens = y_top1 - y_top2

    erros_pos = np.where(~acertos_top1)[0]
    ok_pos = np.where(acertos_top1)[0]

    acc1 = float(np.mean(acertos_top1) * 100.0)
    acc3 = float(np.mean(acertos_top3) * 100.0)
    acc5 = float(np.mean(acertos_top5) * 100.0)
    acc1_ined = float(np.mean(acertos_top1[ineditas_mask]) * 100.0) if ineditas_mask.any() else acc1
    acc3_ined = float(np.mean(acertos_top3[ineditas_mask]) * 100.0) if ineditas_mask.any() else acc3

    conf_ok = float(np.mean(y_top1[ok_pos])) if len(ok_pos) else 0.0
    marg_ok = float(np.mean(margens[ok_pos])) if len(ok_pos) else 0.0
    conf_err = float(np.mean(y_top1[erros_pos])) if len(erros_pos) else 0.0
    marg_err = float(np.mean(margens[erros_pos])) if len(erros_pos) else 0.0
    rank_med_err = float(np.mean(ranks_reais[erros_pos])) if len(erros_pos) else 1.0

    # Quantas vezes o Top-3 acertou apenas entre os erros Top-1
    top3_nos_erros = int(np.sum(acertos_top3[erros_pos])) if len(erros_pos) else 0

    w1, w2, w3 = 31, 34, 41
    largura = w1 + w2 + w3 + 8
    sep_dupla = "=" * largura
    sep_simples = "-" * largura
    sep_corte = "-" * (w1 + 2) + "+" + "-" * (w2 + 2) + "+" + "-" * (w3 + 2)

    linhas = [
        sep_dupla,
        f"COMPARAÇÃO VISUAL DE PREVISÕES (10x12) — {titulo_modelo}",
        "Legenda da matriz 10x12: '#' = traço (-1) | '.' = fundo (+1)",
        "Nota: As colunas Esperado e Previsto exibem o protótipo (medoide do conjunto de treino) da respectiva letra.",
        sep_dupla,
        "",
        "RESUMO ESTATÍSTICO DO CONJUNTO DE TESTE:",
        f"  - Acurácia Top-1 Geral    : {int(acertos_top1.sum()):3d}/{len(reais)} ({acc1:.1f}%)   |   Apenas Inéditas: {int(acertos_top1[ineditas_mask].sum())}/{int(ineditas_mask.sum())} ({acc1_ined:.1f}%)",
        f"  - Acurácia Top-3 Esperado : {int(acertos_top3.sum()):3d}/{len(reais)} ({acc3:.1f}%)   |   Apenas Inéditas: {int(acertos_top3[ineditas_mask].sum())}/{int(ineditas_mask.sum())} ({acc3_ined:.1f}%)",
        f"  - Acurácia Top-5 Esperado : {int(acertos_top5.sum()):3d}/{len(reais)} ({acc5:.1f}%)",
        f"  - Confiança y_prev média  : nos Acertos = {conf_ok:+.4f} (margem {marg_ok:.4f})  |  nos Erros = {conf_err:+.4f} (margem {marg_err:.4f})",
        f"  - Nos {len(erros_pos)} erro(s) Top-1     : letra real ficou no Top-3 em {top3_nos_erros}/{len(erros_pos)} casos (rank médio da letra real = #{rank_med_err:.1f})",
        "",
    ]

    def _formatar_bloco(pos, tag):
        idx_orig = int(idx_eval[pos])
        real_c = int(reais[pos])
        prev_c = int(previstas[pos])
        acertou = (real_c == prev_c)

        mat_ent = X_eval[pos].reshape(10, 12)
        mat_real = prototipos[real_c]
        mat_prev = prototipos[prev_c]

        px_traco = int(np.sum(mat_ent < 0))
        diff_real = int(np.sum(mat_ent != mat_real))
        diff_prev = int(np.sum(mat_ent != mat_prev))
        eh_inedita = bool(ineditas_mask[pos])
        tipo_amostra = "Inédita (0 cópias)" if eh_inedita else "Cópia exata no treino"

        if modo_externo:
            cab_origem = f"Linha CSV #{idx_orig + 1:<4} ({origem_label})"
            meta_origem = f"CSV #{idx_orig + 1} ({origem_label[:16]})"
        else:
            fonte = (idx_orig // 26) + 1
            cab_origem = f"Amostra #{idx_orig:<4} (Fonte {fonte:>2}/51)"
            meta_origem = f"Amostra: #{idx_orig} (Fonte {fonte}/51)"

        y_vec = saidas_arr[pos]
        top3 = ordens[pos, :3]
        top3_str = " ".join(f"{nomes[k]}({y_vec[k]:+.2f})" for k in top3)
        status = "✔ [OK]" if acertou else "✘ [ERRO]"
        top3_status = "SIM (Top-3 OK)" if acertos_top3[pos] else f"NÃO (Rank #{ranks_reais[pos]})"

        bloco = [
            f">>> [{tag}] {cab_origem} | Real: {nomes[real_c]} -> Previsto: {nomes[prev_c]}  {status}",
            f" { 'ENTRADA TESTADA (10x12)':<{w1}} | { 'ESPERADO (PROTÓTIPO REAL)':<{w2}} | { 'SOLUÇÃO DO MODELO (PROTÓTIPO PREV.)'}",
            sep_simples,
        ]
        for r in range(10):
            s1 = " ".join("#" if v < 0 else "." for v in mat_ent[r])
            s2 = " ".join("#" if v < 0 else "." for v in mat_real[r])
            s3 = " ".join("#" if v < 0 else "." for v in mat_prev[r])
            bloco.append(f" {s1:<{w1}} | {s2:<{w2}} | {s3}")
        bloco.append(sep_corte)

        meta1 = [
            meta_origem,
            f"Traço:   {px_traco:2d}/120 px ({px_traco / 120 * 100:4.1f}%)",
            f"Diff -> Prot. Real: {diff_real:2d} px",
            f"Diff -> Prot. Prev: {diff_prev:2d} px",
        ]
        meta2 = [
            f"Esperado: {nomes[real_c]} (índice {real_c})",
            f"y_real:   {y_vec[real_c]:+.4f} (Rank #{ranks_reais[pos]}/26)",
            f"Origem:   {tipo_amostra}",
            f"Top-3 esp.: {top3_status}",
        ]
        meta3 = [
            f"Previsto: {nomes[prev_c]} (índice {prev_c}) {status}",
            f"y_prev:   {y_vec[prev_c]:+.4f} | Margem: {margens[pos]:.4f}",
            f"Top 3: {top3_str}",
            f"Soma saídas: {float(np.sum(y_vec)):.4f}",
        ]
        for m1, m2, m3 in zip(meta1, meta2, meta3):
            bloco.append(f" {m1:<{w1}} | {m2:<{w2}} | {m3}")
        bloco.append(sep_dupla)
        return bloco

    linhas.append(sep_dupla)
    linhas.append(f"SEÇÃO 1: ERROS DO MODELO EM DESTAQUE ({len(erros_pos)} amostra(s))")
    linhas.append(sep_dupla)
    if len(erros_pos) == 0:
        linhas.append("Nenhum erro cometido no conjunto de teste!")
    else:
        for num, pos in enumerate(erros_pos, start=1):
            linhas.extend(_formatar_bloco(int(pos), f"ERRO {num:02d}/{len(erros_pos):02d}"))

    linhas.append("")
    linhas.append(sep_dupla)
    linhas.append(f"SEÇÃO 2: TODAS AS AMOSTRAS DO CONJUNTO DE TESTE ({len(reais)} amostras)")
    linhas.append(sep_dupla)
    for num in range(len(reais)):
        linhas.extend(_formatar_bloco(num, f"TESTE {num + 1:03d}/{len(reais)}"))

    destino = Path(caminho_saida)
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    try:
        rel = destino.relative_to(DIRETORIO_RAIZ)
        print(f"[TEXTO 3 COLUNAS COMPLETO SALVO] {rel.as_posix()}")
    except ValueError:
        print(f"[TEXTO 3 COLUNAS COMPLETO SALVO] {destino}")
    return destino
