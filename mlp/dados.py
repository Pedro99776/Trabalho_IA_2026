import csv
import numpy as np
from pathlib import Path


def carregar_porta_logica(caminho):

    data = np.loadtxt(caminho, delimiter=",", encoding="utf-8-sig")

    X = data[:, :-1]
    t = data[:, -1]

    return X, t


def adicionar_bias(X):

    return np.hstack((np.ones((X.shape[0], 1)), X))


def converter_para_binario(T):

    T = (T + 1.0) / 2.0

    return T


def converter_para_bipolar(T):

    T = (T - 0.5) * 2.0

    return T


def ajustar_alvo(T, faixa):
    # O Y_classe.npy vem em 0/1, que já serve para a sigmoide binária
    # A sigmoide bipolar e a tanh vão de -1 a 1, então o alvo precisa ser convertido
    if faixa == "binaria":
        return T
    else:
        return converter_para_bipolar(T)


def carregar_caracteres_fausett(caminho):

    data_fausett = np.loadtxt(caminho, delimiter=",", encoding="utf-8-sig")

    X_fausett = data_fausett[:, :63]
    T_fausett = data_fausett[:, 63:]

    return X_fausett, T_fausett


def carregar_caracteres_completo(caminho):

    caminho = Path(caminho)
    X = np.load(caminho / "X.npy")
    X = X.reshape(len(X), -1).astype(np.float64)            
    T = np.load(caminho / "Y_classe.npy").astype(np.float64)  
    letras = np.array((caminho / "Y_letra.txt").read_text(encoding="utf-8").split())
    return X, T, letras


def dividir_estratificado(letras, n_treino=36, n_val=7, n_teste=8, seed=50):

    # Divide as amostras em treino, validação e teste, separando letra por letra, para que cada conjunto tenha a mesma quantidade de cada letra
    
    letras = np.asarray(letras)
    rng = np.random.default_rng(seed)
    n_total = n_treino + n_val + n_teste

    tr, va, te = [], [], []
    for classe in np.unique(letras):
        # Pega as posições de todas as amostras desta letra
        idx = np.where(letras == classe)[0]

        # Embaralha as amostras da letra e corta em três "pedaços"
        idx = rng.permutation(idx)
        tr.append(idx[:n_treino])
        va.append(idx[n_treino:n_treino + n_val])
        te.append(idx[n_treino + n_val:n_total])

    # Junta os pedaços de todas as letras e embaralha
    idx_treino = rng.permutation(np.concatenate(tr))
    idx_val = rng.permutation(np.concatenate(va))
    idx_teste = rng.permutation(np.concatenate(te))

    # Confere que nenhuma amostra caiu em dois conjuntos ao mesmo tempo
    assert not (set(idx_treino) & set(idx_val)), "treino e validação se sobrepõem"
    assert not (set(idx_treino) & set(idx_teste)), "treino e teste se sobrepõem"
    assert not (set(idx_val) & set(idx_teste)), "validação e teste se sobrepõem"

    # Retorna os índices de cada conjunto (não as amostras em si)
    return idx_treino, idx_val, idx_teste


def preparar_entrada(X, usar_bias=True):
    
    # Adiciona coluna de bias 1 se usar_bias=True, senão devolve X em float64 sem bias
    X_arr = np.asarray(X, dtype=np.float64)
    return adicionar_bias(X_arr) if usar_bias else X_arr


def carregar_novos_testes_caracteres(caminho, nomes_classes=None):
    """
    Lê CSV de testes externos no formato `p0..p119,letra` (pixels -1/+1, grid 10x12).

    Retorna `(X, T, letras)` com:
      - `X`: float64 de shape `(N, 120)` em `{-1.0, +1.0}`;
      - `T`: float64 one-hot de shape `(N, m)` em `{0.0, 1.0}`;
      - `letras`: array de strings de shape `(N,)`.
    """
    caminho = Path(caminho)
    if nomes_classes is None:
        nomes_classes = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    else:
        nomes_classes = [str(c) for c in nomes_classes]
    mapa_classes = {nome: k for k, nome in enumerate(nomes_classes)}

    linhas_x = []
    letras_lista = []
    with open(caminho, "r", encoding="utf-8-sig", newline="") as f:
        leitor = csv.reader(f)
        cabecalho = next(leitor, None)
        if cabecalho is None:
            raise ValueError(f"Arquivo CSV vazio: {caminho}")
        cab_norm = [c.strip() for c in cabecalho]
        esperado_cab = [f"p{k}" for k in range(120)] + ["letra"]
        if len(cab_norm) != 121 or cab_norm != esperado_cab:
            raise ValueError(
                f"Cabeçalho inválido em {caminho.name}: esperado p0..p119,letra (121 colunas), obtido {len(cab_norm)} colunas."
            )

        for num_linha, linha in enumerate(leitor, start=2):
            if not linha or not any(cel.strip() for cel in linha):
                continue
            if len(linha) != 121:
                raise ValueError(
                    f"Linha {num_linha} em {caminho.name} possui {len(linha)} colunas (esperado 121)."
                )
            try:
                pixels = [float(v) for v in linha[:120]]
            except ValueError as exc:
                raise ValueError(
                    f"Valor de pixel não numérico na linha {num_linha} de {caminho.name}."
                ) from exc
            letra = linha[120].strip()
            if letra not in mapa_classes:
                raise ValueError(
                    f"Letra desconhecida '{letra}' na linha {num_linha} de {caminho.name}."
                )
            linhas_x.append(pixels)
            letras_lista.append(letra)

    if not linhas_x:
        raise ValueError(f"Nenhuma amostra encontrada em {caminho}")

    X = np.asarray(linhas_x, dtype=np.float64)
    if not np.all(np.isin(X, (-1.0, 1.0))):
        valores_invalidos = sorted(set(np.unique(X).tolist()) - {-1.0, 1.0})
        raise ValueError(
            f"Pixels fora de {{-1, +1}} em {caminho.name}: {valores_invalidos[:5]}"
        )

    letras = np.asarray(letras_lista)
    T = np.zeros((len(letras), len(nomes_classes)), dtype=np.float64)
    for i, letra in enumerate(letras):
        T[i, mapa_classes[letra]] = 1.0

    return X, T, letras
