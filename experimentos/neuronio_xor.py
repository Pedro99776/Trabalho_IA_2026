"""
Um neurônio sozinho não resolve o XOR (teste de implementação).

O erro nunca zera porque o XOR não é linearmente separável: não existe uma reta que separe
os dois grupos de pontos. É por isso que a MLP precisa da camada escondida.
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


def executar_logica_xor():
    # Mesmo treino do AND/OR, mas no XOR o erro nunca chega a zero
    caminho = DIRETORIO_RAIZ / "data" / "portas_logicas" / "problemXOR.csv"

    X, t = carregar_porta_logica(caminho)

    X_bias = adicionar_bias(X)

    neuronio = Neuronio(n_entradas=2, alpha=0.1, epocas_max=30, seed=50)

    historico_erros = neuronio.treinar(X_bias, t)

    return X, X_bias, t, neuronio, historico_erros


def main():
    with LoggerAbas("portas_logicas/neuronio_xor.txt"):
        X, X_bias, t, neuronio, historico_erros = executar_logica_xor()
        exibir_relatorio_porta("XOR", X, X_bias, t, neuronio, historico_erros, nome_arquivo_png="portas_logicas/neuronio_xor.png")


if __name__ == "__main__":
    main()
