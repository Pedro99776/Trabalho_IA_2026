from mlp.ativacoes import degrau_bipolar
import numpy as np

# Neurônio único (perceptron) com função degrau bipolar, usado nas portas lógicas AND, OR e XOR
# Pesos em w, com o bias em w[0]


class Neuronio:

    def __init__(self, n_entradas, alpha=0.1, epocas_max=20, seed=50):

        rng = np.random.default_rng(seed)

        self.w = rng.uniform(-0.5, 0.5, size=(n_entradas + 1))
        self.alpha = alpha
        self.epocas_max = epocas_max

    def entrada_total(self, x):

        y_in = np.dot(self.w, x)

        return y_in

    def saida_ativada(self, y_in):

        y = degrau_bipolar(y_in)

        return y

    def treinar(self, X, t):

        historico_erros = []

        for epoca in range(self.epocas_max):

            erro_epoca = 0

            for x_i, t_i in zip(X, t):

                y_in = self.entrada_total(x_i)

                y = self.saida_ativada(y_in)

                erro = t_i - y

                self.w = self.w + self.alpha * erro * x_i

                erro_epoca += abs(erro)

            historico_erros.append(erro_epoca)

            if erro_epoca == 0:
                break

        return historico_erros
