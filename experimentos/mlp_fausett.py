"""
MLP nos caracteres da Fausett (teste de implementação, não entra no vídeo).

Letras de 9x7 pixels (63 entradas) e 7 classes: A, B, C, D, E, J, K.
Treina só com o conjunto limpo e testa nos conjuntos com ruído, comparando as funções de ativação.
"""

from pathlib import Path
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DIRETORIO_RAIZ = Path(__file__).resolve().parent.parent
if str(DIRETORIO_RAIZ) not in sys.path:
    sys.path.insert(0, str(DIRETORIO_RAIZ))

from mlp.dados import (
    carregar_caracteres_fausett,
    adicionar_bias,
    converter_para_binario,
)
from mlp.mlp import MLP
from mlp.visualizacao import LoggerAbas, exibir_comparacao_fausett


# Hiperparâmetros iguais para todas as redes (só a ativação muda entre elas)
N_ENTRADAS = 63      # 9 x 7 pixels
N_ESCONDIDOS = 15    # p: neurônios da camada escondida
N_SAIDAS = 7         # m: uma classe por letra (A, B, C, D, E, J, K)
ALPHA = 0.1          # taxa de aprendizado
EPOCAS_MAX = 500
SEED = 50


def executar_logica_fausett():
    # Treina uma MLP para cada ativação no conjunto limpo
    # Devolve os 3 conjuntos (limpo, ruído e ruído 20) e as redes treinadas, para a visualização avaliar
    pasta_fausett = DIRETORIO_RAIZ / "data" / "caracteres_fausett"

    # 1. Carregar os 3 conjuntos e adicionar o bias (x0 = 1) em X
    X_limpo, T_limpo = carregar_caracteres_fausett(pasta_fausett / "caracteres-limpo.csv")
    X_ruido, T_ruido = carregar_caracteres_fausett(pasta_fausett / "caracteres-ruido.csv")
    X_ruido20, T_ruido20 = carregar_caracteres_fausett(pasta_fausett / "caracteres_ruido20.csv")

    X_limpo_bias = adicionar_bias(X_limpo)
    X_ruido_bias = adicionar_bias(X_ruido)
    X_ruido20_bias = adicionar_bias(X_ruido20)

    # 2. Alvo de cada rede: a sigmoide binária vai de 0 a 1, então precisa dos alvos em 0/1
    # As outras vão de -1 a 1 e usam os alvos originais em -1/1

    configuracoes = {
        "sigmoide_bipolar": T_limpo,
        "sigmoide_binaria": converter_para_binario(T_limpo),
        "tanh": T_limpo,
        "softsign": T_limpo,
        "relu": T_limpo,
        "leaky_relu": T_limpo,
    }

    # 3. Treinar todas as redes no conjunto limpo, com a mesma arquitetura e a mesma seed
    resultados = {}
    for ativacao, T_treino in configuracoes.items():
        mlp = MLP(
            n_entradas=N_ENTRADAS,
            n_escondidos=N_ESCONDIDOS,
            n_saidas=N_SAIDAS,
            ativacao=ativacao,
            alpha=ALPHA,
            epocas_max=EPOCAS_MAX,
            seed=SEED,
        )
        hist = mlp.treinar(X_limpo_bias, T_treino)
        resultados[ativacao] = (mlp, hist)

    # 4. Agrupar os conjuntos de avaliação (com os alvos originais em -1/1, porque a letra
    # escolhida é a do maior valor, e isso não muda se o alvo estiver em 0/1 ou -1/1)
    dados_conjuntos = {
        "Limpo": (X_limpo_bias, T_limpo),
        "Ruído": (X_ruido_bias, T_ruido),
        "Ruído 20": (X_ruido20_bias, T_ruido20),
    }

    return dados_conjuntos, resultados


def main():
    with LoggerAbas("fausett/mlp_fausett.txt"):
        dados_conjuntos, modelos_treinados = executar_logica_fausett()
        exibir_comparacao_fausett(
            dados_conjuntos=dados_conjuntos,
            modelos_treinados=modelos_treinados,
            subpasta="fausett",
        )


if __name__ == "__main__":
    main()
