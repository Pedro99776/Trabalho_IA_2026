"""
Um neurônio (perceptron) resolvendo as portas lógicas AND e OR (teste de implementação).

O treino fica em executar_logica_porta, os gráficos e o texto de saída ficam em mlp/visualizacao.py.
"""

from pathlib import Path
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DIRETORIO_RAIZ = Path(__file__).resolve().parent.parent
if str(DIRETORIO_RAIZ) not in sys.path:
    sys.path.insert(0, str(DIRETORIO_RAIZ))

from mlp.dados import carregar_porta_logica, adicionar_bias
from mlp.neuronio import Neuronio
from mlp.visualizacao import LoggerAbas, exibir_relatorio_porta


def executar_logica_porta(nome):
    # Treina um neurônio na porta informada ("AND" ou "OR")
    caminho = DIRETORIO_RAIZ / "data" / "portas_logicas" / f"problem{nome}.csv"

    # 1. Carregar entradas X e alvos t
    X, t = carregar_porta_logica(caminho)

    # 2. Adicionar bias (coluna x0 = 1 na posição 0)
    X_bias = adicionar_bias(X)

    # 3. Instanciar o neurônio e treinar
    neuronio = Neuronio(n_entradas=2, alpha=0.1, epocas_max=30, seed=50)
    historico_erros = neuronio.treinar(X_bias, t)

    return X, X_bias, t, neuronio, historico_erros


def main():
    with LoggerAbas("portas_logicas/neuronio_and_or.txt"):
        for porta in ["AND", "OR"]:
            X, X_bias, t, neuronio, historico_erros = executar_logica_porta(porta)
            exibir_relatorio_porta(
                porta,
                X,
                X_bias,
                t,
                neuronio,
                historico_erros,
                nome_arquivo_png=f"portas_logicas/neuronio_{porta.lower()}.png",
            )


if __name__ == "__main__":
    main()
