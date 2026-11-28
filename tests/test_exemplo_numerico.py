"""
Teste de corretude da MLP usando o PDF oficial:
docs/especificacao/exemplo_numerico_MLP.pdf.

Configuração exata do PDF:
    - Arquitetura: n=2 entradas, p=3 escondidos, m=2 saídas
    - Ativação: sigmoide_binaria
    - Taxa de aprendizado: alpha = 0.5
    - Entrada com bias: x_bias = [1, 1, 1]   (x = [1, 1] + bias x0 = 1)
    - Alvo esperado:   t = [1, 0]

Como executar:
    python -m pytest
  ou
    python tests/test_exemplo_numerico.py
"""

from pathlib import Path
import sys
import numpy as np

DIRETORIO_RAIZ = Path(__file__).resolve().parent.parent
if str(DIRETORIO_RAIZ) not in sys.path:
    sys.path.insert(0, str(DIRETORIO_RAIZ))

from mlp.mlp import MLP
from mlp.visualizacao import PASTA_RESULTADOS


def _criar_mlp_pdf():
    """Instancia a MLP com os pesos iniciais exatos da Seção 3 do PDF."""
    mlp = MLP(
        n_entradas=2,
        n_escondidos=3,
        n_saidas=2,
        ativacao="sigmoide_binaria",
        alpha=0.5,
        epocas_max=1,
        seed=50,
    )

    mlp.V = np.array([
        [-0.1,  0.1, -0.1],
        [-0.1,  0.1,  0.1],
        [ 0.1, -0.1, -0.1],
    ], dtype=float)

    mlp.W = np.array([
        [-0.1,  0.1, 0.0,  0.1],
        [ 0.1, -0.1, 0.1, -0.1],
    ], dtype=float)

    return mlp


def _salvar_resumo_validacao_pdf(z, y, W_obtido, V_obtido):
    """Salva o comparativo PDF vs Código em resultados/validacao_pdf.txt."""
    PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    caminho = PASTA_RESULTADOS / "validacao_pdf.txt"

    z_esp = np.array([0.4750, 0.5250, 0.4750])
    y_esp = np.array([0.4988, 0.5144])
    W_esp = np.array([
        [-0.0373,  0.1298, 0.0329,  0.1298],
        [ 0.0358, -0.1305, 0.0663, -0.1305],
    ])
    V_esp = np.array([
        [-0.0968,  0.1032, -0.0968],
        [-0.1016,  0.0984,  0.0984],
        [ 0.1032, -0.0968, -0.0968],
    ])

    linhas = [
        "=" * 68,
        "VALIDAÇÃO NUMÉRICA DA MLP CONTRA O PDF OFICIAL (EXEMPLO NUMÉRICO)",
        "=" * 68,
        f"z obtido (escondida) : {np.round(z, 4)}",
        f"z esperado (PDF)     : {z_esp}",
        "",
        f"y obtido (saída)     : {np.round(y, 4)}",
        f"y esperado (PDF)     : {y_esp}",
        "",
        "W após 1 passo (obtido):",
        f"{np.round(W_obtido, 4)}",
        "W esperado (PDF):",
        f"{W_esp}",
        "",
        "V após 1 passo (obtido):",
        f"{np.round(V_obtido, 4)}",
        "V esperado (PDF):",
        f"{V_esp}",
        "",
        "Status: ✔ TODOS OS VALORES BATEM COM O PDF (tolerância atol=1e-3)!",
        "=" * 68,
    ]
    caminho.write_text("\n".join(linhas) + "\n", encoding="utf-8")


def test_feedforward_pdf():
    """Valida a etapa de ida (Passos 3 a 5 da Fausett) contra a Seção 3.1 do PDF."""
    mlp = _criar_mlp_pdf()
    x_bias = np.array([1.0, 1.0, 1.0])

    z_in, z_bias, y_in, y = mlp.feedforward(x_bias)
    z = z_bias[1:]  # remove o bias z0 = 1 para comparar as 3 ativações escondidas

    np.testing.assert_allclose(z, [0.4750, 0.5250, 0.4750], atol=1e-3)
    np.testing.assert_allclose(y, [0.4988, 0.5144], atol=1e-3)


def test_backpropagation_um_passo_pdf():
    """Valida 1 passo de backpropagation (Passos 6 a 8) contra a Seção 3.4 do PDF."""
    mlp = _criar_mlp_pdf()
    x_bias = np.array([1.0, 1.0, 1.0])
    t = np.array([1.0, 0.0])

    z_in, z_bias, y_in, y = mlp.feedforward(x_bias)
    mlp.backpropagation(x_bias, t, z_in, z_bias, y_in, y)

    W_esperado = np.array([
        [-0.0373,  0.1298, 0.0329,  0.1298],
        [ 0.0358, -0.1305, 0.0663, -0.1305],
    ])
    V_esperado = np.array([
        [-0.0968,  0.1032, -0.0968],
        [-0.1016,  0.0984,  0.0984],
        [ 0.1032, -0.0968, -0.0968],
    ])

    np.testing.assert_allclose(mlp.W, W_esperado, atol=1e-3)
    np.testing.assert_allclose(mlp.V, V_esperado, atol=1e-3)

    _salvar_resumo_validacao_pdf(z_bias[1:], y, mlp.W, mlp.V)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    test_feedforward_pdf()
    test_backpropagation_um_passo_pdf()
    print((PASTA_RESULTADOS / "validacao_pdf.txt").read_text(encoding="utf-8"))
