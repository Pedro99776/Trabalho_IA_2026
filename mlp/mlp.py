"""
MLP com uma camada escondida treinada por Backpropagation (gradiente descendente).
Nomenclatura: Fausett, seção 6.1.2 / algoritmo p. 294.

    V : pesos entrada -> escondida, shape (p, n+1)   (bias v_j0 na coluna 0)
    W : pesos escondida -> saída,   shape (m, p+1)   (bias w_k0 na coluna 0)
"""

import numpy as np
from mlp.ativacoes import (
    tanh, derivada_tanh,
    sigmoide_binaria, derivada_sigmoide_binaria,
    sigmoide_bipolar, derivada_sigmoide_bipolar,
    softsign, derivada_softsign,
    relu, derivada_relu,
    leaky_relu, derivada_leaky_relu,
)

# Cada ativação com a sua derivada e a faixa de valores da saída (bipolar: -1 a 1, binária: 0 a 1)
# ReLU e Leaky ReLU não têm limite (faixa=None), então só podem ser usadas na camada escondida
ATIVACOES = {
    "tanh":             dict(f=tanh,             df=derivada_tanh,             faixa="bipolar"),
    "sigmoide_bipolar": dict(f=sigmoide_bipolar, df=derivada_sigmoide_bipolar, faixa="bipolar"),
    "sigmoide_binaria": dict(f=sigmoide_binaria, df=derivada_sigmoide_binaria, faixa="binaria"),
    "softsign":         dict(f=softsign,         df=derivada_softsign,         faixa="bipolar"),
    "relu":             dict(f=relu,             df=derivada_relu,             faixa=None),
    "leaky_relu":       dict(f=leaky_relu,       df=derivada_leaky_relu,       faixa=None),
}


def erro_quadratico(t, y):
    # Erro que o treino tenta diminuir: E = 1/2 * soma de (t - y)², sobre todas as saídas
    
    return float(0.5 * np.sum((t - y) ** 2))


class ParadaAntecipada:

    def __init__(self, paciencia=30, min_delta=1e-4):

        # quantas épocas seguidas sem melhora são toleradas
        self.paciencia = paciencia

        # variação minima para contar como melhora
        self.min_delta = min_delta

        # começa no infinito, então a primeira época sempre é uma melhora
        self.melhor_erro = np.inf
        self.melhor_epoca = 0

        # contador para épocas seguidas sem melhora
        self.contador = 0
        self.melhores_pesos = None

    def atualizar(self, erro_val, epoca, V, W):
        # Chamada uma vez por época, retorna True quando é hora de parar

        # Se melhorou de verdade, guarda essa época como a melhor e zera o contador
        if erro_val < self.melhor_erro - self.min_delta:
            self.melhor_erro = erro_val
            self.melhor_epoca = epoca
            # Precisa de .copy(), senão guardaria uma referência para os pesos que continuam mudando
            if V is None:
                V_copia = None
            else:
                V_copia = V.copy()

            self.melhores_pesos = (V_copia, W.copy())

            self.contador = 0
        # Se não melhorou, conta mais uma época de "paciência"
        else:
            self.contador += 1

        return self.contador >= self.paciencia


def executar_treino(modelo, X, t, atualizar_amostra, X_val=None, t_val=None,
                     parada_antecipada=True, paciencia=30, min_delta=1e-4,
                     embaralhar=True, verbose=0):
    # Loop de treino usado pelas duas redes (MLP e camada única), apresentando uma amostra por vez
    # Sem X_val: só treina, até epocas_max
    # Com X_val: também calcula o erro de validação em cada época
    # Com X_val e parada_antecipada=True: para quando a validação não melhora e volta para os melhores pesos
    historico_erros = []
    modelo.hist_val = []
    modelo.melhor_epoca = None

    # Prepara a validação, caso X_val tenha sido passado
    validar = X_val is not None
    if validar:
        if t_val is None:
            raise ValueError("t_val deve ser fornecido quando X_val for informado.")

        # Deixa t_val no mesmo formato da saída da rede (N, m)
        t_val_2d = np.reshape(t_val, (-1, modelo.m))
    else:
        t_val_2d = None

    # A parada antecipada só existe se tiver validação e ela estiver ligada
    if validar and parada_antecipada:
        parada = ParadaAntecipada(paciencia, min_delta)
    else:
        parada = None

    # Guarda o quanto V e W mudaram em cada época, para ver a convergência dos pesos
    # (no começo mudam bastante, e conforme a rede converge a mudança vai para perto de zero)
    modelo.hist_delta_V = []
    modelo.hist_delta_W = []

    for epoca in range(modelo.epocas_max):
        erro_epoca = 0.0

        # Embaralha a ordem das amostras em cada época, para a rede não se viciar numa sequência
        if embaralhar:
            ordem = modelo.rng.permutation(len(X))
        else:
            ordem = range(len(X))

        # Cópia dos pesos antes da época, para medir o quanto mudaram no final
        if modelo.V is None:
            V_antes = None
        else:
            V_antes = modelo.V.copy()

        W_antes = modelo.W.copy()

        # Treina com cada amostra (feedforward + correção dos pesos) e soma o erro
        for i in ordem:
            erro_epoca += atualizar_amostra(X[i], t[i])

        # Salva o erro da época
        historico_erros.append(float(erro_epoca))

        # Resume a matriz de variação dos pesos (depois - antes) em um único número via norma euclidiana;
        # valores próximos de zero indicam que os pesos pararam de mudar (convergência)
        if V_antes is not None:
            mudanca_V = np.linalg.norm(modelo.V - V_antes)
            modelo.hist_delta_V.append(float(mudanca_V))

        mudanca_W = np.linalg.norm(modelo.W - W_antes)
        modelo.hist_delta_W.append(float(mudanca_W))

        # Mede o erro na validação (com os pesos fixos, então usa o saidas para fazer tudo de uma vez)
        parar = False
        if validar:
            erro_val = erro_quadratico(t_val_2d, modelo.saidas(X_val))
            modelo.hist_val.append(erro_val)
            # Se a parada antecipada estiver ligada, vê se já é hora de parar
            if parada is not None:
                parar = parada.atualizar(erro_val, epoca, modelo.V, modelo.W)

        # Mostra o progresso a cada `verbose` épocas
        if verbose and (epoca == 0 or (epoca + 1) % verbose == 0):
            msg = f"Época {epoca + 1:>4} | erro treino = {erro_epoca:10.4f} (médio: {erro_epoca / len(X):.5f})"
            if validar:
                msg += f" | erro val = {modelo.hist_val[-1]:8.4f} (médio: {modelo.hist_val[-1] / len(X_val):.5f})"
            if modelo.hist_delta_V:
                msg += f" | ||ΔV|| = {modelo.hist_delta_V[-1]:.4f}"
            msg += f" ||ΔW|| = {modelo.hist_delta_W[-1]:.4f}"
            print(msg)

        if parar:
            if verbose:
                print(f"Parada antecipada na época {epoca + 1} (melhor época: {parada.melhor_epoca + 1})")
            break

    # Com parada antecipada, volta para os pesos da melhor época
    # (quando o treino para, a rede já está `paciencia` épocas depois dela)
    if parada is not None and parada.melhores_pesos is not None:
        V_best, W_best = parada.melhores_pesos
        if V_best is not None:
            modelo.V = V_best
        modelo.W = W_best
        modelo.melhor_epoca = parada.melhor_epoca

    # Retorna o erro de treino de cada época (a validação fica salva em modelo.hist_val)
    return historico_erros


class MLP:

    def __init__(self, n_entradas, n_escondidos, n_saidas, ativacao="sigmoide_bipolar",
                 ativacao_saida=None, alpha=0.1, epocas_max=2000, seed=50,
                 limite_pesos=0.5, inicializacao="uniforme", usar_bias=True):
        # ativacao: função da camada escondida (e da saída também, se ativacao_saida não for informada)
        # limite_pesos: pesos iniciais sorteados entre -limite e +limite ("auto" ajusta pelo nº de entradas)
        # inicializacao: "uniforme" ou "nguyen_widrow"
        # usar_bias: se False, tira o bias da entrada e da camada escondida

        # Confere se as ativações e a inicialização escolhidas existem
        if ativacao not in ATIVACOES:
            raise ValueError(f"Ativação desconhecida: {ativacao}")

        # Se não escolheu a ativação da saída, usa a mesma da escondida
        # (menos para ReLU, que não chega em -1, então a saída usa sigmoide bipolar)
        if ativacao_saida is None:
            if ATIVACOES[ativacao]["faixa"] is None:
                ativacao_saida = "sigmoide_bipolar"
            else:
                ativacao_saida = ativacao

        # Na saída só entram funções limitadas, que conseguem gerar os valores do alvo
        if ativacao_saida not in ATIVACOES or ATIVACOES[ativacao_saida]["faixa"] is None:
            raise ValueError(f"'{ativacao_saida}' não pode ser usada na camada de saída")

        if inicializacao not in ("uniforme", "nguyen_widrow"):
            raise ValueError(f"Inicialização desconhecida: {inicializacao}")

        # n = entradas, p = neurônios escondidos, m = saídas
        self.n, self.p, self.m = n_entradas, n_escondidos, n_saidas
        self.alpha, self.epocas_max, self.seed = alpha, epocas_max, seed
        self.ativacao, self.ativacao_saida = ativacao, ativacao_saida
        self.limite_pesos = limite_pesos
        self.inicializacao = inicializacao
        self.usar_bias = usar_bias

        # Função de ativação e derivada de cada camada
        self.f_esc, self.f_linha_esc = ATIVACOES[ativacao]["f"], ATIVACOES[ativacao]["df"]
        self.f_sai, self.f_linha_sai = ATIVACOES[ativacao_saida]["f"], ATIVACOES[ativacao_saida]["df"]

        # Diz se os alvos devem estar em -1/1 (bipolar) ou 0/1 (binária)
        self.faixa_saida = ATIVACOES[ativacao_saida]["faixa"]

        # Nº de colunas de V e W (uma a mais quando tem bias)
        if self.usar_bias:
            col_v = self.n + 1
            col_w = self.p + 1
        else:
            col_v = self.n
            col_w = self.p

        # Gerador aleatório, usado para sortear os pesos e depois para embaralhar as amostras
        # (com a mesma seed, o experimento tem o mesmo resultado)
        self.rng = np.random.default_rng(seed)

        if inicializacao == "uniforme":
            # "auto" diminui os pesos quando o neurônio tem muitas entradas, para não saturar a ativação
            if limite_pesos == "auto":
                lim_v, lim_w = 1.0 / np.sqrt(col_v), 1.0 / np.sqrt(col_w)
            else:
                lim_v = lim_w = float(limite_pesos)
            self.V = self.rng.uniform(-lim_v, lim_v, size=(self.p, col_v))
            self.W = self.rng.uniform(-lim_w, lim_w, size=(self.m, col_w))
        else:
            # Nguyen-Widrow: espalha os neurônios escondidos para cada um cobrir uma região das entradas
            # Calcula β = 0,7 · p^(1/n).
            beta = 0.7 * (self.p ** (1 / self.n))

            # Sorteia os pesos de V entre −0,5 e 0,5, e depois ajusta cada linha (cada neurônio) para ter tamanho beta
            V_pesos = self.rng.uniform(-0.5, 0.5, size=(self.p, self.n))
            normas = np.linalg.norm(V_pesos, axis=1, keepdims=True)

            # O np.maximum(normas, 1e-12) só evita dividir por zero se, por azar, alguma linha sair toda zerada.
            V_pesos = beta * V_pesos / np.maximum(normas, 1e-12)

            # Bias de cada neurônio escondido sorteado entre -β e β
            if self.usar_bias:
                bias_v = self.rng.uniform(-beta, beta, size=(self.p, 1))
                self.V = np.hstack([bias_v, V_pesos])
            else:
                self.V = V_pesos

            # O método só vale para V, então W continua uniforme
            if limite_pesos == "auto":
                lim_w = 1.0 / np.sqrt(col_w)
            else:
                lim_w = float(limite_pesos)
            self.W = self.rng.uniform(-lim_w, lim_w, size=(self.m, col_w))

        # Guarda os pesos iniciais para salvar em arquivo
        self.V_inicial = self.V.copy()
        self.W_inicial = self.W.copy()

        # Históricos, preenchidos durante o treino
        self.hist_val = []
        self.melhor_epoca = None
        self.hist_delta_V = []
        self.hist_delta_W = []

    def hiperparametros(self):
        # Junta as configurações da rede num dicionário, para salvar em JSON junto com os resultados
        return dict(n_entradas=self.n, n_escondidos=self.p, n_saidas=self.m,
                    ativacao_escondida=self.ativacao, ativacao_saida=self.ativacao_saida,
                    alpha=self.alpha, epocas_max=self.epocas_max, seed=self.seed,
                    limite_pesos=self.limite_pesos, inicializacao=self.inicializacao,
                    usar_bias=self.usar_bias)

    def feedforward(self, x_bias):
        # Propagação direta de uma amostra

        # Camada escondida, faz a soma ponderada das entradas (incluindo o bias) usando os pesos V e depois aplica a ativação da camada escondida
        z_in = self.V @ x_bias
        z = self.f_esc(z_in)

        # Coloca o bias na frente das saídas da camada escondida (se estiver usando o bias)
        if self.usar_bias:
            z_camada = np.insert(z, 0, 1)
        else:
            z_camada = z

        # Camada de saída, mesma ideia da anterior, porém com os pesos da camada escondida até a camada de saída (e do bias)
        y_in = self.W @ z_camada
        y = self.f_sai(y_in)

        # Retorna a saída da rede (y) e também os intermediários (z_in, z_camada, y_in) para utilização no backpropagation
        return z_in, z_camada, y_in, y

    def saidas(self, X_bias):
        # Feedforward de todas as amostras de uma vez (usado na validação e no teste)

        # Camada escondida, mesma conta do feedforward, mas para todas as amostras ao mesmo tempo
        Z = self.f_esc(X_bias @ self.V.T)

        # Adiciona uma coluna de 1 (bias) no começo, uma para cada amostra (se estiver usando o bias)
        if self.usar_bias:
            Z_camada = np.insert(Z, 0, 1, axis=1)
        else:
            Z_camada = Z

        # Camada de saída, retorna a previsão da rede para cada amostra
        return self.f_sai(Z_camada @ self.W.T)

    def backpropagation(self, x_bias, t_i, z_in, z_bias, y_in, y):
        # Volta o erro de uma amostra pela rede e corrige os pesos W e V

        # Erro da camada de saída, diferença entre o esperado e o obtido, multiplicada pela derivada da ativação
        delta_k = (t_i - y) * self.f_linha_sai(y_in)

        # Correção dos pesos W (escondida -> saída)
        delta_W = self.alpha * np.outer(delta_k, z_bias)

        # Tira a coluna do bias de W, porque o bias não recebe erro
        if self.usar_bias:
            W_pesos = self.W[:, 1:]
        else:
            W_pesos = self.W

        # Leva o erro da saída de volta para a camada escondida (usando o W antigo, antes de atualizar)
        delta_in_j = W_pesos.T @ delta_k

        # Erro da camada escondida, multiplicado pela derivada da ativação
        delta_j = delta_in_j * self.f_linha_esc(z_in)

        # Correção dos pesos V (entrada -> escondida)
        delta_V = self.alpha * np.outer(delta_j, x_bias)

        # Depois de calcular todas as correções, atualiza os pesos
        self.W = self.W + delta_W
        self.V = self.V + delta_V

    def treinar_amostra(self, x_i, t_i):
        # Treina a rede com uma amostra, calcula a saída, corrige os pesos e devolve o erro dela
        z_in, z_bias, y_in, y = self.feedforward(x_i)
        self.backpropagation(x_i, t_i, z_in, z_bias, y_in, y)

        # O y é o de antes da correção, então é o erro que a rede cometeu nessa amostra
        return erro_quadratico(t_i, y)

    def treinar(self, X_bias, t, X_val=None, t_val=None, parada_antecipada=True,
                paciencia=30, min_delta=1e-4, embaralhar=True, verbose=0):
        # Treina a rede por várias épocas, passando amostra por amostra
        # parada_antecipada=True só tem efeito quando X_val/t_val são informados
        # Com False, a validação (se houver) só é registrada em hist_val e o treino vai até epocas_max

        # Loop de épocas, validação e parada antecipada ficam no executar_treino (usado também pela camada única)
        return executar_treino(
            self, X_bias, t, self.treinar_amostra,
            X_val=X_val, t_val=t_val, parada_antecipada=parada_antecipada,
            paciencia=paciencia, min_delta=min_delta,
            embaralhar=embaralhar, verbose=verbose,
        )


class CamadaUnica:
    # Rede sem camada escondida: as entradas ligam direto nas saídas pelos pesos W
    # Treinada pela regra delta, usada para comparar com a MLP

    def __init__(self, n_entradas, n_saidas, ativacao="sigmoide_bipolar",
                 alpha=0.1, epocas_max=2000, seed=50, limite_pesos=0.5, usar_bias=True):
        if ativacao not in ATIVACOES:
            raise ValueError(f"Ativação desconhecida: {ativacao}")

        # Mesmos atributos da MLP, com p = 0 (sem neurônios escondidos)
        self.n, self.p, self.m = n_entradas, 0, n_saidas
        self.alpha, self.epocas_max, self.seed = alpha, epocas_max, seed
        self.ativacao = ativacao
        self.ativacao_saida = ativacao
        self.limite_pesos = limite_pesos
        self.usar_bias = usar_bias

        # Só tem uma camada, então só uma ativação e uma derivada
        self.f_sai = ATIVACOES[ativacao]["f"]
        self.f_linha_sai = ATIVACOES[ativacao]["df"]

        # ReLU não tem faixa definida, nesse caso os alvos ficam em 0/1
        if ATIVACOES[ativacao]["faixa"] is None:
            self.faixa_saida = "binaria"
        else:
            self.faixa_saida = ATIVACOES[ativacao]["faixa"]

        # Nº de colunas de W (uma a mais quando tem bias)
        if self.usar_bias:
            col_w = self.n + 1
        else:
            col_w = self.n

        # Pesos iniciais sorteados igual na MLP
        self.rng = np.random.default_rng(seed)
        if limite_pesos == "auto":
            lim_w = 1.0 / np.sqrt(col_w)
        else:
            lim_w = float(limite_pesos)
        self.W = self.rng.uniform(-lim_w, lim_w, size=(self.m, col_w))
        self.W_inicial = self.W.copy()

        # V = None indica para o executar_treino e para a parada antecipada que não existe camada escondida
        self.V = None
        self.V_inicial = None
        self.hist_val = []
        self.melhor_epoca = None

    def hiperparametros(self):
        # Mesmo dicionário da MLP, marcando que é a camada única
        return dict(tipo="camada_unica", n_entradas=self.n, n_escondidos=0, n_saidas=self.m,
                    ativacao_escondida=None, ativacao_saida=self.ativacao_saida,
                    alpha=self.alpha, epocas_max=self.epocas_max, seed=self.seed,
                    limite_pesos=self.limite_pesos, usar_bias=self.usar_bias)

    def feedforward(self, x):
        # Saída de uma amostra: soma ponderada das entradas e ativação
        y_in = self.W @ x
        y = self.f_sai(y_in)
        return y_in, y

    def saidas(self, X):
        # Saída de todas as amostras de uma vez (validação e teste)
        saida = self.f_sai(X @ self.W.T)
        return saida

    def regra_delta(self, x, t_i, y_in, y):
        # Mesma conta do delta_k da MLP, mas como não tem camada escondida, só corrige W
        delta_k = (t_i - y) * self.f_linha_sai(y_in)
        self.W = self.W + self.alpha * np.outer(delta_k, x)

    def treinar_amostra(self, x_i, t_i):
        # Treina com uma amostra, corrige W e devolve o erro dela
        y_in, y = self.feedforward(x_i)
        self.regra_delta(x_i, t_i, y_in, y)
        return erro_quadratico(t_i, y)

    def treinar(self, X, t, X_val=None, t_val=None, parada_antecipada=True,
                paciencia=30, min_delta=1e-4, embaralhar=True, verbose=0):
        # Usa o mesmo loop de épocas da MLP, só trocando a função que treina cada amostra
        return executar_treino(
            self, X, t, self.treinar_amostra,
            X_val=X_val, t_val=t_val, parada_antecipada=parada_antecipada,
            paciencia=paciencia, min_delta=min_delta,
            embaralhar=embaralhar, verbose=verbose,
        )
