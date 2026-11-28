"""
Gravação dos arquivos de saída pedidos na especificação do trabalho.

Salva em resultados/<experimento>/<subpasta>/ (ex.: resultados/caracteres_completo/modelo_final/) :
    hiperparametros.json     arquitetura (n, p, m) + inicialização + alpha, épocas, seed...
    pesos_iniciais.npz/.txt  V (p, n+1) e W (m, p+1) antes do treino
    pesos_finais.npz/.txt    V e W depois do treino
    erro_por_epoca.csv       epoca, erro_treino, erro_validacao, ..., variacao_V, variacao_W
    saidas_teste.csv         indice, real, previsto, y_1..y_m
    matriz_confusao.csv
    indices_divisao.json     índices de treino / validação / teste
    busca_hiperparametros.csv (opcional) uma linha por combinação testada
"""

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

DIRETORIO_RAIZ = Path(__file__).resolve().parent.parent


# ----------------------------------------------------------------------------
# Pasta do experimento
# ----------------------------------------------------------------------------
def criar_pasta_experimento(nome, subpasta, pasta_base=None, usar_data=False):
    """
    Cria e devolve resultados/<nome>/<subpasta>/ (ex.: 'busca_inicial').
    Se usar_data=True, usa carimbo <AAAA-MM-DD_HH-MM-SS> em vez de `subpasta`.
    """
    base = Path(pasta_base) if pasta_base else DIRETORIO_RAIZ / "resultados"
    identificador = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") if usar_data else subpasta
    pasta = base / nome / identificador
    pasta.mkdir(parents=True, exist_ok=True)
    return pasta


def _json_padrao(obj):
    """Converte tipos do NumPy/Path, que o json não serializa sozinho."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Tipo não serializável: {type(obj)}")


# ----------------------------------------------------------------------------
# Arquivos individuais
# ----------------------------------------------------------------------------
def salvar_hiperparametros(pasta, hiperparametros, extras=None):
    """hiperparametros: dict (use mlp.hiperparametros()); extras: dict opcional mesclado ao final."""
    dados = dict(hiperparametros)
    if extras:
        dados.update(extras)
    caminho = Path(pasta) / "hiperparametros.json"
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(dados, f, indent=2, ensure_ascii=False, default=_json_padrao)
    return caminho


def salvar_pesos(pasta, prefixo, V, W):
    """
    Grava <prefixo>.npz (carregável com carregar_pesos) e <prefixo>.txt (legível).
    prefixo: "pesos_iniciais" ou "pesos_finais".
    V: (p, n+1) entrada -> escondida; W: (m, p+1) escondida -> saída (bias na coluna 0).
    """
    pasta = Path(pasta)
    np.savez(pasta / f"{prefixo}.npz", V=V, W=W)
    with open(pasta / f"{prefixo}.txt", "w", encoding="utf-8") as f:
        f.write(f"# V: pesos entrada -> escondida, shape {V.shape} (coluna 0 = bias)\n")
        np.savetxt(f, V, fmt="%.8f")
        f.write(f"\n# W: pesos escondida -> saída, shape {W.shape} (coluna 0 = bias)\n")
        np.savetxt(f, W, fmt="%.8f")
    return pasta / f"{prefixo}.npz"


def carregar_pesos(caminho_npz):
    """Lê um .npz gravado por salvar_pesos e devolve (V, W)."""
    with np.load(caminho_npz) as dados:
        return dados["V"].copy(), dados["W"].copy()


def salvar_erros(pasta, erro_treino, erro_val=None, n_treino=None, n_val=None,
                 delta_V=None, delta_W=None):
    """
    erro_por_epoca.csv. Os erros são SOMAS sobre as amostras da época; informando n_treino/n_val
    o arquivo também traz o erro médio por amostra (comparável entre treino e validação).
    delta_V / delta_W (opcionais): ||ΔV|| e ||ΔW|| de cada época (convergência dos pesos).
    """
    caminho = Path(pasta) / "erro_por_epoca.csv"
    tem_val = erro_val is not None and len(erro_val) > 0
    if tem_val and len(erro_val) != len(erro_treino):
        raise ValueError(
            f"erro_val tem {len(erro_val)} épocas, mas erro_treino tem {len(erro_treino)}."
        )
    cab = ["epoca", "erro_treino"]
    if tem_val:
        cab.append("erro_validacao")
    if n_treino:
        cab.append("erro_treino_medio")
    if tem_val and n_val:
        cab.append("erro_validacao_medio")
    tem_dV = delta_V is not None and len(delta_V) == len(erro_treino)
    tem_dW = delta_W is not None and len(delta_W) == len(erro_treino)
    if tem_dV:
        cab.append("variacao_V")
    if tem_dW:
        cab.append("variacao_W")

    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cab)
        for e in range(len(erro_treino)):
            linha = [e + 1, f"{erro_treino[e]:.6f}"]
            if tem_val:
                linha.append(f"{erro_val[e]:.6f}")
            if n_treino:
                linha.append(f"{erro_treino[e] / n_treino:.6f}")
            if tem_val and n_val:
                linha.append(f"{erro_val[e] / n_val:.6f}")
            if tem_dV:
                linha.append(f"{delta_V[e]:.6f}")
            if tem_dW:
                linha.append(f"{delta_W[e]:.6f}")
            w.writerow(linha)
    return caminho


def salvar_saidas_teste(pasta, idx_teste, reais, previstas, saidas, nomes_classes=None):
    """
    saidas_teste.csv: indice, real, previsto (+ letras, se nomes_classes), acertou e a saída y_1..y_m de cada amostra.
    reais/previstas: índices de classe (0..m-1); saidas: (N, m).
    """
    caminho = Path(pasta) / "saidas_teste.csv"
    m = saidas.shape[1]
    cab = ["indice_amostra", "real", "previsto"]
    if nomes_classes is not None:
        cab += ["letra_real", "letra_prevista"]
    cab.append("acertou")
    cab += [f"y_{k + 1}" for k in range(m)]

    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cab)
        for j, i in enumerate(idx_teste):
            linha = [int(i), int(reais[j]), int(previstas[j])]
            if nomes_classes is not None:
                linha += [nomes_classes[reais[j]], nomes_classes[previstas[j]]]
            linha.append(int(reais[j] == previstas[j]))
            linha += [f"{v:.6f}" for v in saidas[j]]
            w.writerow(linha)
    return caminho


def salvar_matriz_confusao(pasta, cm, nomes_classes=None):
    """matriz_confusao.csv (linha = classe real, coluna = prevista), com rótulos se houver nomes."""
    caminho = Path(pasta) / "matriz_confusao.csv"
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nomes_classes is not None:
            w.writerow(["real\\prevista"] + list(nomes_classes))
            for nome, linha in zip(nomes_classes, cm):
                w.writerow([nome] + [int(v) for v in linha])
        else:
            for linha in cm:
                w.writerow([int(v) for v in linha])
    return caminho


def salvar_indices_divisao(pasta, idx_treino, idx_val, idx_teste, extras=None):
    """indices_divisao.json: permite reproduzir exatamente quais amostras foram para cada conjunto."""
    dados = dict(
        treino=np.asarray(idx_treino).tolist(),
        validacao=np.asarray(idx_val).tolist(),
        teste=np.asarray(idx_teste).tolist(),
        tamanhos=dict(treino=len(idx_treino), validacao=len(idx_val), teste=len(idx_teste)),
    )
    if extras:
        for k, v in extras.items():
            if k not in ("treino", "validacao", "teste", "tamanhos"):
                dados[k] = v
    caminho = Path(pasta) / "indices_divisao.json"
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(dados, f, indent=1, default=_json_padrao)
    return caminho


def salvar_busca_hiperparametros(pasta, resultados):
    """busca_hiperparametros.csv: lista de dicionários (uma combinação por linha)."""
    if not resultados:
        raise ValueError("A lista de resultados da busca está vazia.")
    caminho = Path(pasta) / "busca_hiperparametros.csv"
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(resultados[0].keys()))
        w.writeheader()
        w.writerows(resultados)
    return caminho


# ----------------------------------------------------------------------------
# Tudo de uma vez
# ----------------------------------------------------------------------------
def salvar_experimento(pasta, mlp, hist_treino, idx_treino, idx_val, idx_teste,
                       saidas_teste, reais, previstas, cm, nomes_classes=None, extras=None):
    """
    Grava os arquivos do experimento a partir de um MLP já treinado e avaliado:
      hiperparametros.json, pesos_iniciais (.npz/.txt), pesos_finais (.npz/.txt),
      erro_por_epoca.csv, saidas_teste.csv, matriz_confusao.csv e indices_divisao.json.
    mlp deve ter V_inicial/W_inicial, hist_val (pode estar vazio) e hiperparametros().
    """
    salvar_hiperparametros(pasta, mlp.hiperparametros(), extras)
    salvar_pesos(pasta, "pesos_iniciais", mlp.V_inicial, mlp.W_inicial)
    salvar_pesos(pasta, "pesos_finais", mlp.V, mlp.W)
    salvar_erros(pasta, hist_treino, mlp.hist_val, len(idx_treino), len(idx_val),
                 delta_V=getattr(mlp, "hist_delta_V", None), delta_W=getattr(mlp, "hist_delta_W", None))
    salvar_saidas_teste(pasta, idx_teste, reais, previstas, saidas_teste, nomes_classes)
    salvar_matriz_confusao(pasta, cm, nomes_classes)
    extras_divisao = extras.get("divisao") if isinstance(extras, dict) else None
    salvar_indices_divisao(pasta, idx_treino, idx_val, idx_teste, extras=extras_divisao)
    return Path(pasta)