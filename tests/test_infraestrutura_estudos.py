"""
Testes unitários da infraestrutura para os estudos comparativos em CARACTERES COMPLETO:
  1. Derivadas das ativações via diferença finita central;
  2. Gradient check analítico vs numérico na MLP (todas as ativações, bias on/off, NW, one-hot/5 bits);
  3. Gradient check analítico vs numérico na CamadaUnica (regra delta);
  4. Inicialização Nguyen-Widrow (beta, norma L2 das linhas de V, bias e pesos W);
  5. CamadaUnica (convergência linear, early stopping, hiperparâmetros);
  6. Codificação one-hot (26) e binária (5 bits) + decodificação euclidiana dos 6 códigos inválidos;
  7. Retrocompatibilidade total da MLP padrão e opção usar_bias=False.
"""

from pathlib import Path
import sys
import numpy as np
import pytest

DIRETORIO_RAIZ = Path(__file__).resolve().parent.parent
if str(DIRETORIO_RAIZ) not in sys.path:
    sys.path.insert(0, str(DIRETORIO_RAIZ))

from mlp.ativacoes import (
    tanh, derivada_tanh,
    sigmoide_binaria, derivada_sigmoide_binaria,
    sigmoide_bipolar, derivada_sigmoide_bipolar,
    softsign, derivada_softsign,
    relu, derivada_relu,
    leaky_relu, derivada_leaky_relu,
)
from mlp.codificacao import (
    tabela_codigos,
    codificar_alvos,
    decodificar_saidas,
    codigos_invalidos_binarios,
)
from mlp.dados import (
    carregar_caracteres_completo,
    carregar_novos_testes_caracteres,
    carregar_porta_logica,
    preparar_entrada,
)
from mlp.mlp import ATIVACOES, MLP, CamadaUnica
from mlp.visualizacao import salvar_comparacao_3colunas_completo


def _erro_relativo_max(a, b):
    denom = np.maximum(1.0, np.abs(a) + np.abs(b))
    return float(np.max(np.abs(a - b) / denom))


# ----------------------------------------------------------------------------
# 1. Derivadas das funções de ativação por diferença finita central
# ----------------------------------------------------------------------------
@pytest.mark.parametrize(
    "nome,func,dfunc,kwargs",
    [
        ("tanh", tanh, derivada_tanh, {}),
        ("sigmoide_binaria", sigmoide_binaria, derivada_sigmoide_binaria, {}),
        ("sigmoide_bipolar", sigmoide_bipolar, derivada_sigmoide_bipolar, {}),
        ("softsign", softsign, derivada_softsign, {}),
        ("relu", relu, derivada_relu, {}),
        ("leaky_relu_padrao", leaky_relu, derivada_leaky_relu, {}),
        ("leaky_relu_custom", leaky_relu, derivada_leaky_relu, {"alfa_neg": 0.2}),
    ],
)
def test_derivadas_ativacoes_diferenca_finita(nome, func, dfunc, kwargs):
    pontos = np.array([-3.0, -1.25, -0.35, 0.35, 1.25, 3.0], dtype=float)
    h = 1e-6

    derivada_ana = dfunc(pontos, **kwargs)
    derivada_num = (func(pontos + h, **kwargs) - func(pontos - h, **kwargs)) / (2.0 * h)

    np.testing.assert_allclose(derivada_ana, derivada_num, rtol=1e-5, atol=1e-6)


# ----------------------------------------------------------------------------
# 2. Gradient check da MLP (V e W completos)
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("ativacao", list(ATIVACOES.keys()))
@pytest.mark.parametrize("usar_bias", [True, False])
@pytest.mark.parametrize("inicializacao", ["uniforme", "nguyen_widrow"])
@pytest.mark.parametrize("codificacao", ["one_hot", "binaria"])
def test_gradient_check_mlp(ativacao, usar_bias, inicializacao, codificacao):
    n_ent, p_esc = 6, 4
    m_sai = 5 if codificacao == "binaria" else 4
    alpha = 0.25
    eps = 1e-6

    rng = np.random.default_rng(123)
    x_bruto = rng.uniform(-1.0, 1.0, size=(1, n_ent))
    x = preparar_entrada(x_bruto, usar_bias=usar_bias)[0]

    mlp = MLP(
        n_entradas=n_ent,
        n_escondidos=p_esc,
        n_saidas=m_sai,
        ativacao=ativacao,
        alpha=alpha,
        epocas_max=1,
        seed=77,
        limite_pesos=0.5,
        inicializacao=inicializacao,
        usar_bias=usar_bias,
    )

    # Garante pré-ativações afastadas de 0 para que ReLU/Leaky ReLU não cruzem o ponto angular
    z_in = mlp.V @ x
    for idx in np.where(np.abs(z_in) < 0.05)[0]:
        mlp.V[idx, -1] += 0.2 if x[-1] >= 0 else -0.2

    t = codificar_alvos(np.array([2]), n_classes=m_sai if codificacao == "one_hot" else 26,
                        tipo=codificacao, faixa=mlp.faixa_saida)[0]

    V_orig = mlp.V.copy()
    W_orig = mlp.W.copy()

    # Gradiente analítico extraído do próprio passo de backpropagation
    z_in, z_camada, y_in, y = mlp.feedforward(x)
    mlp.backpropagation(x, t, z_in, z_camada, y_in, y)
    grad_V_ana = -(mlp.V - V_orig) / alpha
    grad_W_ana = -(mlp.W - W_orig) / alpha

    mlp.V = V_orig.copy()
    mlp.W = W_orig.copy()

    def erro_atual():
        _, _, _, y_hat = mlp.feedforward(x)
        return float(0.5 * np.sum((t - y_hat) ** 2))

    # Gradiente numérico central para V
    grad_V_num = np.zeros_like(V_orig)
    for i in range(V_orig.shape[0]):
        for j in range(V_orig.shape[1]):
            mlp.V[i, j] = V_orig[i, j] + eps
            e_mais = erro_atual()
            mlp.V[i, j] = V_orig[i, j] - eps
            e_menos = erro_atual()
            mlp.V[i, j] = V_orig[i, j]
            grad_V_num[i, j] = (e_mais - e_menos) / (2.0 * eps)

    # Gradiente numérico central para W
    grad_W_num = np.zeros_like(W_orig)
    for k in range(W_orig.shape[0]):
        for j in range(W_orig.shape[1]):
            mlp.W[k, j] = W_orig[k, j] + eps
            e_mais = erro_atual()
            mlp.W[k, j] = W_orig[k, j] - eps
            e_menos = erro_atual()
            mlp.W[k, j] = W_orig[k, j]
            grad_W_num[k, j] = (e_mais - e_menos) / (2.0 * eps)

    np.testing.assert_allclose(grad_V_ana, grad_V_num, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(grad_W_ana, grad_W_num, rtol=1e-5, atol=1e-6)
    assert _erro_relativo_max(grad_V_ana, grad_V_num) < 1e-6
    assert _erro_relativo_max(grad_W_ana, grad_W_num) < 1e-6


# ----------------------------------------------------------------------------
# 3. Gradient check da CamadaUnica (regra delta)
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("ativacao", list(ATIVACOES.keys()))
@pytest.mark.parametrize("usar_bias", [True, False])
def test_gradient_check_camada_unica(ativacao, usar_bias):
    n_ent, m_sai = 6, 4
    alpha = 0.25
    eps = 1e-6

    rng = np.random.default_rng(321)
    x = preparar_entrada(rng.uniform(-1.0, 1.0, size=(1, n_ent)), usar_bias=usar_bias)[0]
    camada = CamadaUnica(
        n_entradas=n_ent, n_saidas=m_sai, ativacao=ativacao,
        alpha=alpha, epocas_max=1, seed=91, limite_pesos=0.5, usar_bias=usar_bias,
    )

    y_in = camada.W @ x
    for idx in np.where(np.abs(y_in) < 0.05)[0]:
        camada.W[idx, -1] += 0.2 if x[-1] >= 0 else -0.2

    t = np.where(np.arange(m_sai) == 1, 1.0, 0.0 if camada.faixa_saida == "binaria" else -1.0)
    W_orig = camada.W.copy()

    y_in, y = camada.feedforward(x)
    camada.regra_delta(x, t, y_in, y)
    grad_W_ana = -(camada.W - W_orig) / alpha
    camada.W = W_orig.copy()

    grad_W_num = np.zeros_like(W_orig)
    for k in range(W_orig.shape[0]):
        for j in range(W_orig.shape[1]):
            camada.W[k, j] = W_orig[k, j] + eps
            _, y_mais = camada.feedforward(x)
            e_mais = 0.5 * np.sum((t - y_mais) ** 2)

            camada.W[k, j] = W_orig[k, j] - eps
            _, y_menos = camada.feedforward(x)
            e_menos = 0.5 * np.sum((t - y_menos) ** 2)

            camada.W[k, j] = W_orig[k, j]
            grad_W_num[k, j] = (e_mais - e_menos) / (2.0 * eps)

    np.testing.assert_allclose(grad_W_ana, grad_W_num, rtol=1e-5, atol=1e-6)
    assert _erro_relativo_max(grad_W_ana, grad_W_num) < 1e-6


# ----------------------------------------------------------------------------
# 4. Inicialização Nguyen-Widrow
# ----------------------------------------------------------------------------
def test_nguyen_widrow_com_e_sem_bias():
    n, p, m = 120, 60, 26
    beta_esperado = 0.7 * (p ** (1.0 / n))

    mlp_bias = MLP(n, p, m, limite_pesos="auto", inicializacao="nguyen_widrow", usar_bias=True, seed=50)
    assert mlp_bias.V.shape == (p, n + 1)
    assert mlp_bias.W.shape == (m, p + 1)
    np.testing.assert_allclose(np.linalg.norm(mlp_bias.V[:, 1:], axis=1), beta_esperado, rtol=1e-12, atol=1e-12)
    assert np.all(mlp_bias.V[:, 0] >= -beta_esperado) and np.all(mlp_bias.V[:, 0] <= beta_esperado)
    lim_w = 1.0 / np.sqrt(p + 1)
    assert np.all(mlp_bias.W >= -lim_w) and np.all(mlp_bias.W <= lim_w)
    assert np.std(mlp_bias.W) > 0.01

    mlp_sem = MLP(n, p, m, limite_pesos=0.5, inicializacao="nguyen_widrow", usar_bias=False, seed=50)
    assert mlp_sem.V.shape == (p, n)
    assert mlp_sem.W.shape == (m, p)
    np.testing.assert_allclose(np.linalg.norm(mlp_sem.V, axis=1), beta_esperado, rtol=1e-12, atol=1e-12)
    assert np.all(mlp_sem.W >= -0.5) and np.all(mlp_sem.W <= 0.5)

    with pytest.raises(ValueError, match="Inicialização desconhecida"):
        MLP(n, p, m, inicializacao="inexistente")


# ----------------------------------------------------------------------------
# 5. CamadaUnica: convergência linear, early stopping e hiperparâmetros
# ----------------------------------------------------------------------------
def test_camada_unica_convergencia_e_early_stopping():
    X, t = carregar_porta_logica(DIRETORIO_RAIZ / "data" / "portas_logicas" / "problemAND.csv")
    X_bias = preparar_entrada(X, usar_bias=True)
    modelo = CamadaUnica(2, 1, ativacao="sigmoide_bipolar", alpha=0.2, epocas_max=200, seed=50)
    modelo.treinar(X_bias, t[:, None], embaralhar=False)
    prev = np.where(modelo.saidas(X_bias).ravel() >= 0.0, 1.0, -1.0)
    np.testing.assert_array_equal(prev, t)

    # Multiclasse linearmente separável sem bias (protótipos ortogonais)
    rng = np.random.default_rng(7)
    base = np.eye(4) * 2.0 - 0.3
    X_mc = np.vstack([base + rng.normal(0, 0.08, size=(4, 4)) for _ in range(8)])
    y_mc = np.tile(np.arange(4), 8)
    T_mc = codificar_alvos(y_mc, n_classes=4, tipo="one_hot", faixa="bipolar")
    camada_sem = CamadaUnica(4, 4, ativacao="sigmoide_bipolar", alpha=0.1, epocas_max=80, seed=50, usar_bias=False)
    camada_sem.treinar(X_mc[:24], T_mc[:24], X_mc[24:], T_mc[24:], paciencia=5, min_delta=1e-3)
    acc = np.mean(np.argmax(camada_sem.saidas(X_mc[24:]), axis=1) == y_mc[24:])
    assert acc == 1.0
    assert camada_sem.melhor_epoca is not None
    assert len(camada_sem.hist_val) > 0

    meta = camada_sem.hiperparametros()
    assert meta["tipo"] == "camada_unica"
    assert meta["n_escondidos"] == 0
    assert meta["usar_bias"] is False


# ----------------------------------------------------------------------------
# 6. Codificação one-hot (26) e binária (5 bits) + distância euclidiana
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("faixa", ["binaria", "bipolar"])
def test_codificacao_one_hot_e_binaria(faixa):
    classes = np.arange(26)

    T_oh = codificar_alvos(classes, n_classes=26, tipo="one_hot", faixa=faixa)
    assert T_oh.shape == (26, 26)
    np.testing.assert_array_equal(decodificar_saidas(T_oh, 26, tipo="one_hot", faixa=faixa), classes)

    T_bin = codificar_alvos(classes, n_classes=26, tipo="binaria", faixa=faixa)
    assert T_bin.shape == (26, 5)
    np.testing.assert_array_equal(decodificar_saidas(T_bin, 26, tipo="binaria", faixa=faixa), classes)

    # Aceita matriz one-hot 2D diretamente em codificar_alvos
    T_bin_de_oh = codificar_alvos(codificar_alvos(classes, 26, "one_hot", "binaria"),
                                  n_classes=26, tipo="binaria", faixa=faixa)
    np.testing.assert_array_equal(T_bin_de_oh, T_bin)

    # 2^5 - 26 = 6 códigos inválidos (26..31): devem decodificar pelo menor L2 válido
    invalidos = codigos_invalidos_binarios(26, faixa=faixa)
    assert invalidos.shape == (6, 5)
    codigos_validos = tabela_codigos(26, tipo="binaria", faixa=faixa)
    decod_inv = decodificar_saidas(invalidos, 26, tipo="binaria", faixa=faixa)
    assert np.all((decod_inv >= 0) & (decod_inv < 26))
    for linha, classe_prev in zip(invalidos, decod_inv):
        dists = np.linalg.norm(codigos_validos - linha, axis=1)
        assert np.isclose(dists[classe_prev], np.min(dists))

    # Saída ruidosa fora da grade binária exata
    ruido = T_bin[17] + np.array([0.12, -0.15, 0.08, -0.1, 0.05])
    assert decodificar_saidas(ruido, 26, tipo="binaria", faixa=faixa) == 17

    with pytest.raises(ValueError):
        tabela_codigos(26, tipo="binaria", n_bits=4)


# ----------------------------------------------------------------------------
# 7. Retrocompatibilidade da MLP e validação usar_bias
# ----------------------------------------------------------------------------
def test_retrocompatibilidade_mlp_e_validacao_bias():
    rng = np.random.default_rng(10)
    X_bruto = rng.uniform(-1.0, 1.0, size=(8, 4))
    X_com = preparar_entrada(X_bruto, usar_bias=True)
    X_sem = preparar_entrada(X_bruto, usar_bias=False)
    assert X_com.shape == (8, 5) and np.all(X_com[:, 0] == 1.0)
    assert X_sem.shape == (8, 4)

    T = codificar_alvos(np.arange(8) % 3, n_classes=3, tipo="one_hot", faixa="bipolar")
    mlp_antigo = MLP(4, 5, 3, ativacao="sigmoide_bipolar", alpha=0.1, epocas_max=5, seed=50, limite_pesos="auto")
    mlp_explicit = MLP(4, 5, 3, ativacao="sigmoide_bipolar", alpha=0.1, epocas_max=5, seed=50,
                       limite_pesos="auto", inicializacao="uniforme", usar_bias=True)

    np.testing.assert_array_equal(mlp_antigo.V_inicial, mlp_explicit.V_inicial)
    np.testing.assert_array_equal(mlp_antigo.W_inicial, mlp_explicit.W_inicial)

    h1 = mlp_antigo.treinar(X_com, T)
    h2 = mlp_explicit.treinar(X_com, T)
    np.testing.assert_allclose(h1, h2)
    np.testing.assert_allclose(mlp_antigo.saidas(X_com), mlp_explicit.saidas(X_com))

    mlp_sem = MLP(4, 5, 3, usar_bias=False, epocas_max=2, seed=50)
    assert mlp_sem.V.shape == (5, 4)
    assert mlp_sem.W.shape == (3, 5)
    # Entrada com número errado de colunas: o próprio numpy acusa erro de dimensão no produto matricial
    with pytest.raises(ValueError):
        mlp_sem.saidas(X_com)
    with pytest.raises(ValueError):
        mlp_antigo.saidas(X_sem)


# ----------------------------------------------------------------------------
# 8. Carregador dos novos CSVs externos e gerador 3 colunas em modo externo
# ----------------------------------------------------------------------------
def test_carregar_novos_testes_caracteres_oficiais_e_validacao(tmp_path):
    pasta = DIRETORIO_RAIZ / "data" / "caracteres_completo"
    X1, T1, L1 = carregar_novos_testes_caracteres(pasta / "caracteres_completo_novos_testes.csv")
    assert X1.shape == (260, 120) and X1.dtype == np.float64
    assert T1.shape == (260, 26)
    assert set(np.unique(X1)) == {-1.0, 1.0}
    np.testing.assert_allclose(T1.sum(axis=1), 1.0)
    assert len(set(L1)) == 26

    X2, T2, L2 = carregar_novos_testes_caracteres(pasta / "caracteres_fontes_novos_testes.csv")
    assert X2.shape == (258, 120) and T2.shape == (258, 26)
    assert set(np.unique(X2)) == {-1.0, 1.0}
    np.testing.assert_allclose(T2.sum(axis=1), 1.0)
    assert len(set(L2)) == 26

    # Rejeição de CSV malformado (pixels fora de {-1, +1} ou colunas faltantes)
    csv_val_invalido = tmp_path / "pixel_invalido.csv"
    cab = ",".join([f"p{k}" for k in range(120)] + ["letra"])
    linha_bad = ",".join(["0"] * 120 + ["A"])
    csv_val_invalido.write_text(f"{cab}\n{linha_bad}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Pixels fora de"):
        carregar_novos_testes_caracteres(csv_val_invalido)

    csv_cols_faltando = tmp_path / "cols_faltando.csv"
    csv_cols_faltando.write_text(f"{cab}\n1,-1,A\n", encoding="utf-8")
    with pytest.raises(ValueError, match="possui 3 colunas"):
        carregar_novos_testes_caracteres(csv_cols_faltando)


def test_salvar_comparacao_3colunas_modo_externo(tmp_path):
    pasta = DIRETORIO_RAIZ / "data" / "caracteres_completo"
    X_orig, T_orig, _ = carregar_caracteres_completo(pasta)
    nomes = [chr(ord("A") + k) for k in range(26)]
    X_novos, T_novos, _ = carregar_novos_testes_caracteres(
        pasta / "caracteres_completo_novos_testes.csv", nomes_classes=nomes
    )

    saidas_fake = np.full((6, 26), -0.8, dtype=np.float64)
    for j in range(6):
        cls_real = int(np.argmax(T_novos[j]))
        saidas_fake[j, cls_real if j != 1 else (cls_real + 1) % 26] = 0.9

    destino = tmp_path / "prev_ext_3colunas.txt"
    salvar_comparacao_3colunas_completo(
        X_orig,
        T_orig,
        nomes,
        np.arange(260),
        np.arange(6),
        saidas_fake,
        destino,
        titulo_modelo="Teste Externo Mock",
        X_teste_ext=X_novos[:6],
        T_teste_ext=T_novos[:6],
        nome_origem_ext="mock_novos.csv",
    )
    texto = destino.read_text(encoding="utf-8")
    assert "Teste Externo Mock" in texto
    assert "Linha CSV #1    (mock_novos.csv)" in texto
    assert "SEÇÃO 1: ERROS DO MODELO EM DESTAQUE (1 amostra(s))" in texto
