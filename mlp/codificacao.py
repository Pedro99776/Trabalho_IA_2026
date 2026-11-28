import numpy as np
from mlp.dados import ajustar_alvo

# Formas de montar o alvo t de cada letra (usado no estudo de codificação da saída)

# one_hot: um neurônio de saída por letra (26 saídas). A letra certa vale 1 e as outras -1 (ou 0)
# binaria: o número da letra escrito em binário, então bastam 5 saídas (2^5 = 32 >= 26)


def calcular_n_bits(n_classes, n_bits):
    # Se não informar, usa o menor número de bits que cabe todas as classes (26 letras -> 5 bits)
    if n_bits is None:
        n_bits = max(1, int(np.ceil(np.log2(n_classes))))

    if 2 ** n_bits < n_classes:
        raise ValueError(f"{n_bits} bits só representam {2 ** n_bits} classes, mas são {n_classes}")

    return n_bits


def numero_para_bits(numeros, n_bits):
    # Escreve cada número em binário, com o bit mais significativo primeiro (ex: 2 -> 0 0 0 1 0)
    linhas = []
    for numero in numeros:
        texto = format(int(numero), f"0{n_bits}b")
        linhas.append([float(bit) for bit in texto])

    return np.array(linhas, dtype=np.float64).reshape(len(linhas), n_bits)


def tabela_codigos(n_classes=26, tipo="one_hot", faixa="bipolar", n_bits=None):
    # Uma linha por classe, com o alvo que a rede tem que aprender a produzir para ela
    if tipo == "one_hot":
        base = np.eye(n_classes)
    elif tipo == "binaria":
        bits = calcular_n_bits(n_classes, n_bits)
        base = numero_para_bits(range(n_classes), bits)
    else:
        raise ValueError(f"Codificação desconhecida: {tipo}")

    # Os códigos são montados em 0/1, para a sigmoide bipolar viram -1/1
    return ajustar_alvo(base, faixa)


def codificar_alvos(classes, n_classes=26, tipo="one_hot", faixa="bipolar", n_bits=None):
    # Troca cada classe pelo seu alvo na tabela
    # Aceita tanto o número da classe quanto o alvo one-hot que vem do Y_classe.npy
    classes = np.asarray(classes)
    if classes.ndim == 2:
        indices = np.argmax(classes, axis=1)
    else:
        indices = classes.astype(int)

    codigos = tabela_codigos(n_classes, tipo, faixa, n_bits)
    return codigos[indices]


def decodificar_saidas(saidas, n_classes=26, tipo="one_hot", faixa="bipolar", n_bits=None):
    # Caminho inverso: transforma a saída y da rede de volta no número da letra
    Y = np.asarray(saidas, dtype=np.float64)

    # Se vier uma amostra só, trata como uma matriz de uma linha
    uma_amostra = Y.ndim == 1
    if uma_amostra:
        Y = Y.reshape(1, -1)

    if tipo == "one_hot":
        # A letra escolhida é o neurônio de saída com o maior valor
        previstas = np.argmax(Y, axis=1)
    else:
        # A saída quase nunca é exatamente um código, então escolhe o código mais próximo dela
        # (isso também resolve os códigos que não são de nenhuma letra, como 26 a 31)
        codigos = tabela_codigos(n_classes, "binaria", faixa, n_bits)
        distancias = np.linalg.norm(Y[:, None, :] - codigos[None, :, :], axis=2)
        previstas = np.argmin(distancias, axis=1)

    if uma_amostra:
        return int(previstas[0])
    else:
        return previstas.astype(int)


def codigos_invalidos_binarios(n_classes=26, faixa="binaria", n_bits=None):
    # Códigos que sobram e não são de nenhuma letra (com 5 bits: 26 a 31), usados no teste
    bits = calcular_n_bits(n_classes, n_bits)
    base = numero_para_bits(range(n_classes, 2 ** bits), bits)
    return ajustar_alvo(base, faixa)