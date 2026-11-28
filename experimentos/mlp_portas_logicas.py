"""
MLP resolvendo AND, OR e XOR (teste de implementação, não entra no vídeo).

Compara a sigmoide bipolar (alvos -1/+1), a sigmoide binária (alvos 0/1) e a tanh.
O XOR é o caso importante: um neurônio sozinho não resolve, a MLP com camada escondida resolve.
"""

from pathlib import Path
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DIRETORIO_RAIZ = Path(__file__).resolve().parent.parent
if str(DIRETORIO_RAIZ) not in sys.path:
    sys.path.insert(0, str(DIRETORIO_RAIZ))

from mlp.dados import carregar_porta_logica, adicionar_bias, converter_para_binario
from mlp.mlp import MLP
from mlp.visualizacao import LoggerAbas, exibir_comparacao_ativacoes_porta


def executar_comparacao_porta(nome_porta):
    # Treina as três MLPs (bipolar, binária e tanh) na mesma porta, com a mesma seed
    caminho = DIRETORIO_RAIZ / "data" / "portas_logicas" / f"problem{nome_porta}.csv"

    X, t = carregar_porta_logica(caminho)
    X_bias = adicionar_bias(X)

    # A sigmoide binária só vai de 0 a 1, então o alvo precisa ser convertido de -1/1 para 0/1
    t_binario = converter_para_binario(t)

    mlp_bipolar = MLP(n_entradas=2, n_escondidos=4, n_saidas=1, ativacao="sigmoide_bipolar", alpha=0.15, epocas_max=4000, seed=50)
    hist_bipolar = mlp_bipolar.treinar(X_bias, t)

    mlp_binaria = MLP(n_entradas=2, n_escondidos=4, n_saidas=1, ativacao="sigmoide_binaria", alpha=0.15, epocas_max=4000, seed=50)
    hist_binaria = mlp_binaria.treinar(X_bias, t_binario)

    mlp_tanh = MLP(n_entradas=2, n_escondidos=4, n_saidas=1, ativacao="tanh", alpha=0.15, epocas_max=4000, seed=50)
    hist_tanh = mlp_tanh.treinar(X_bias, t)

    return X, X_bias, t, (mlp_bipolar, hist_bipolar), (mlp_binaria, hist_binaria), (mlp_tanh, hist_tanh)


def main():
    with LoggerAbas("comparacoes/mlp_portas_logicas.txt"):
        for porta in ["AND", "OR", "XOR"]:
            X, X_bias, t, res_bipolar, res_binaria, res_tanh = executar_comparacao_porta(porta)
            nome_png = f"comparacoes/mlp_{porta.lower()}_bip_vs_bin_vs_tanh.png"

            exibir_comparacao_ativacoes_porta(
                nome_porta=porta,
                X=X,
                X_bias=X_bias,
                t_bipolar=t,
                res_bipolar=res_bipolar,
                res_binaria=res_binaria,
                res_tanh=res_tanh,
                nome_arquivo_png=nome_png,
            )


if __name__ == "__main__":
    main()
