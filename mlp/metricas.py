import numpy as np


def extrair_classes_reais(T):
    
    # Posição do maior valor de cada linha do alvo one-hot, que é o índice da classe certa
    cr = np.argmax(T, axis=1)

    return cr


def prever_classes_mlp(mlp, X_bias):
   
    # Passa cada amostra pela rede e fica com o neurônio de saída que deu o maior valor
    previsoes = []

    for x_i in X_bias:
        z_in, z_bias, y_in, y = mlp.feedforward(x_i)

        # A classe prevista é o neurônio com o maior valor
        classe = np.argmax(y)
        previsoes.append(classe)

    return np.array(previsoes)


def calcular_acuracia(classes_reais, classes_previstas):
    
    # Porcentagem de acertos, a comparação dá True (1) onde acertou, e a média disso vira a taxa
    acuracia = np.mean(classes_reais == classes_previstas) * 100.0

    return float(acuracia)


def matriz_confusao(classes_reais, classes_previstas, n_classes=7):
    
    # Linha = letra real, coluna = letra que a rede respondeu (a diagonal são os acertos)
    matriz = np.zeros((n_classes, n_classes), dtype=int)

    # Para cada amostra, soma 1 na posição [real, prevista]
    for real, prev in zip(classes_reais, classes_previstas):
        matriz[real, prev] += 1

    return matriz
