"""
Passo 1 de 4 (CARACTERES COMPLETO): primeira busca de hiperparâmetros.

Testa todas as combinações de p, alpha e ativação com uma divisão só (seed 50) e escolhe
pela acurácia de validação. Aqui deu empate entre algumas configurações (92,9% de validação),
e por isso o passo 2 (caracteres_2_estudos.py) repete cada variação 15 vezes.
O modelo usado no vídeo é o do passo 3 (caracteres_3_modelo_final.py).

Divisão por letra: 36 treino / 7 validação / 8 teste (936 / 182 / 208).
O teste só é usado no final, para mostrar o resultado da melhor configuração.
"""

from pathlib import Path
import sys
import time
import itertools

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DIRETORIO_RAIZ = Path(__file__).resolve().parent.parent
if str(DIRETORIO_RAIZ) not in sys.path:
    sys.path.insert(0, str(DIRETORIO_RAIZ))

import numpy as np
import matplotlib.pyplot as plt

from mlp.dados import carregar_caracteres_completo, adicionar_bias, dividir_estratificado, ajustar_alvo
from mlp.mlp import MLP
from mlp.metricas import extrair_classes_reais, calcular_acuracia, matriz_confusao, prever_classes_mlp
from mlp.persistencia import (
    criar_pasta_experimento,
    salvar_experimento,
    salvar_busca_hiperparametros,
)
from mlp.visualizacao import (
    LoggerAbas,
    plotar_amostras_caracteres_completo,
    plotar_curva_erro_validacao,
    plotar_matriz_confusao_completa,
    plotar_acuracia_por_letra,
    plotar_erros_teste_completo,
)


# Configuração do experimento
SEED = 50
N_TREINO, N_VAL, N_TESTE = 36, 7, 8          # por letra (51 no total) -> 936 / 182 / 208

GRADE_P = (30, 60, 90)                        # neurônios na camada escondida
GRADE_ALPHA = (0.05, 0.1)                     # taxa de aprendizado
GRADE_ATIVACAO = ("sigmoide_bipolar", "sigmoide_binaria", "tanh")

EPOCAS_MAX = 500
PACIENCIA = 30                                # parada antecipada: épocas sem melhorar na validação
MIN_DELTA = 1e-4
LIMITE_PESOS = "auto"                         # pesos iniciais entre -1/sqrt(n+1) e +1/sqrt(n+1)
MOSTRAR_GRAFICOS = False                      # True abre as janelas dos gráficos


def contar_copias(X, idx_a, idx_b):
    # Quantas imagens de idx_b aparecem iguais, pixel a pixel, em idx_a
    # (a base tem imagens repetidas, então uma letra do teste pode já ter aparecido no treino)
    vistos = {X[i].tobytes() for i in idx_a}
    return sum(X[i].tobytes() in vistos for i in idx_b)


def busca_hiperparametros(X_tr, T_tr, X_val, T_val):
    # Treina todas as combinações da grade e compara pela acurácia de validação (o teste não entra aqui)
    classes_val = extrair_classes_reais(T_val)
    combinacoes = list(itertools.product(GRADE_P, GRADE_ALPHA, GRADE_ATIVACAO))
    resultados = []

    print(f"\n=== BUSCA DE HIPERPARÂMETROS: {len(combinacoes)} combinações (treino + validação) ===")
    for k, (p, alpha, ativ) in enumerate(combinacoes, start=1):
        mlp = MLP(n_entradas=X_tr.shape[1] - 1, n_escondidos=p, n_saidas=T_tr.shape[1],
                  ativacao=ativ, alpha=alpha, epocas_max=EPOCAS_MAX, seed=SEED,
                  limite_pesos=LIMITE_PESOS)
        t0 = time.perf_counter()
        hist = mlp.treinar(X_tr, ajustar_alvo(T_tr, mlp.faixa_saida),
                           X_val, ajustar_alvo(T_val, mlp.faixa_saida),
                           paciencia=PACIENCIA, min_delta=MIN_DELTA)
        tempo = time.perf_counter() - t0
        acc_val = calcular_acuracia(classes_val, prever_classes_mlp(mlp, X_val))
        melhor_epoca = mlp.melhor_epoca + 1

        resultados.append(dict(
            p=p,
            alpha=alpha,
            ativacao=ativ,
            acc_val=acc_val,
            erro_val_medio=min(mlp.hist_val) / len(X_val),
            epocas=len(hist),
            melhor_epoca=melhor_epoca,
            tempo_s=round(tempo, 2),
        ))
        print(f"[{k:>2}/{len(combinacoes)}] p={p:<3} alpha={alpha:<5} {ativ:<17} "
              f"acc_val={acc_val:5.1f}%  melhor={melhor_epoca:<3} parou={len(hist):<3} ({tempo:.1f}s)")

    # Fica com a maior acurácia de validação
    # Se empatar, desempata pelo menor erro de validação, e depois pelo menor p
    melhor = max(resultados, key=lambda r: (r["acc_val"], -r["erro_val_medio"], -r["p"]))
    return melhor, resultados


def executar(pasta_saida=None):
    pasta_dados = DIRETORIO_RAIZ / "data" / "caracteres_completo"
    if pasta_saida is None:
        pasta_saida = criar_pasta_experimento("caracteres_completo", subpasta="busca_inicial")
    else:
        pasta_saida = Path(pasta_saida)
        pasta_saida.mkdir(parents=True, exist_ok=True)

    # 1. Carrega os dados e divide por letra
    X, T, letras = carregar_caracteres_completo(pasta_dados)
    X_bias = adicionar_bias(X)
    n_classes = T.shape[1]
    nomes = [str(letras[np.argmax(T, axis=1) == k][0]) for k in range(n_classes)]

    idx_tr, idx_val, idx_te = dividir_estratificado(letras, N_TREINO, N_VAL, N_TESTE, SEED)
    X_tr, T_tr = X_bias[idx_tr], T[idx_tr]
    X_val, T_val = X_bias[idx_val], T[idx_val]
    X_te, T_te = X_bias[idx_te], T[idx_te]

    print("=== DIVISÃO DOS DADOS (por letra) ===")
    print(f"Total: {len(X)} amostras de {X.shape[1]} pixels, {n_classes} classes")
    print(f"Treino    : {len(idx_tr)} amostras ({N_TREINO} por letra) -> ajuste dos pesos")
    print(f"Validação : {len(idx_val)} amostras ({N_VAL} por letra) -> escolha dos hiperparâmetros e parada antecipada")
    print(f"Teste     : {len(idx_te)} amostras ({N_TESTE} por letra) -> usado só no final")
    print(f"Imagens repetidas (iguais pixel a pixel): treino->teste = {contar_copias(X, idx_tr, idx_te)}, "
          f"treino->validação = {contar_copias(X, idx_tr, idx_val)}, "
          f"validação->teste = {contar_copias(X, idx_val, idx_te)}")

    # 2. Busca de hiperparâmetros, sem usar o teste
    melhor, resultados = busca_hiperparametros(X_tr, T_tr, X_val, T_val)
    print("\n>>> Melhor configuração (pela validação): "
          f"p={melhor['p']}, alpha={melhor['alpha']}, ativação={melhor['ativacao']}, "
          f"acc_val={melhor['acc_val']:.1f}% (melhor época: {melhor['melhor_epoca']})")

    salvar_busca_hiperparametros(pasta_saida, resultados)

    # 3. Treina de novo a melhor configuração, agora mostrando o progresso no console
    # (com a mesma seed, o treino é igual ao da busca)
    mlp = MLP(n_entradas=X_tr.shape[1] - 1, n_escondidos=melhor["p"], n_saidas=n_classes,
              ativacao=melhor["ativacao"], alpha=melhor["alpha"], epocas_max=EPOCAS_MAX,
              seed=SEED, limite_pesos=LIMITE_PESOS)
    print("\n=== TREINO FINAL (acompanhamento a cada 10 épocas) ===")
    hist = mlp.treinar(X_tr, ajustar_alvo(T_tr, mlp.faixa_saida),
                       X_val, ajustar_alvo(T_val, mlp.faixa_saida),
                       paciencia=PACIENCIA, min_delta=MIN_DELTA, verbose=10)

    classes_tr = extrair_classes_reais(T_tr)
    classes_val = extrair_classes_reais(T_val)
    acc_tr = calcular_acuracia(classes_tr, prever_classes_mlp(mlp, X_tr))
    acc_val = calcular_acuracia(classes_val, prever_classes_mlp(mlp, X_val))
    melhor_epoca = mlp.melhor_epoca + 1
    print(f"\nPesos restaurados da melhor época de validação: {melhor_epoca}")
    print(f"Acurácia treino    : {acc_tr:.1f}%")
    print(f"Acurácia validação : {acc_val:.1f}%")

    # 4. Teste (a partir daqui o teste só é usado para mostrar o resultado)
    saidas_te = mlp.saidas(X_te)
    reais = extrair_classes_reais(T_te)
    previstas = np.argmax(saidas_te, axis=1)
    acc_te = calcular_acuracia(reais, previstas)
    cm = matriz_confusao(reais, previstas, n_classes=n_classes)

    # Acurácia só nas imagens de teste que não aparecem iguais no treino
    vistos_treino = {X[i].tobytes() for i in idx_tr}
    ineditas = np.array([X[i].tobytes() not in vistos_treino for i in idx_te])
    acc_te_ineditas = calcular_acuracia(reais[ineditas], previstas[ineditas])

    print("\n=== RESULTADO NO CONJUNTO DE TESTE ===")
    print(f"Acurácia no teste (todas {len(reais)}): {acc_te:.1f}% ({int((reais == previstas).sum())}/{len(reais)})")
    print(f"Acurácia nas inéditas ({int(ineditas.sum())}): {acc_te_ineditas:.1f}% "
          f"({int((reais[ineditas] == previstas[ineditas]).sum())}/{int(ineditas.sum())})")

    # Letras que a rede mais erra e os pares de letras que ela mais confunde
    acc_por_letra = np.diag(cm) / cm.sum(axis=1)
    piores = np.argsort(acc_por_letra)[:5]
    print("Letras com pior acerto: " + ", ".join(f"{nomes[k]} ({acc_por_letra[k] * 100:.0f}%)" for k in piores))
    fora = cm.copy()
    np.fill_diagonal(fora, 0)
    pares = sorted(((fora[i, j], nomes[i], nomes[j]) for i, j in zip(*np.nonzero(fora))), reverse=True)[:5]
    if pares:
        print("Confusões mais frequentes (real -> prevista): " +
              ", ".join(f"{a}->{b} ({n}x)" for n, a, b in pares))

    # 5. Arquivos de saída (persistencia.py) e gráficos (visualizacao.py)
    extras_hiper = dict(
        criterio_parada=dict(tipo="parada antecipada pelo erro de validação", paciencia=PACIENCIA, min_delta=MIN_DELTA),
        epocas_executadas=len(hist),
        melhor_epoca=melhor_epoca,
        divisao=dict(treino=len(idx_tr), validacao=len(idx_val), teste=len(idx_te),
                     por_letra=[N_TREINO, N_VAL, N_TESTE], seed=SEED),
        grade_busca=dict(p=list(GRADE_P), alpha=list(GRADE_ALPHA), ativacao=list(GRADE_ATIVACAO)),
        acuracia=dict(
            treino=acc_tr,
            validacao=acc_val,
            teste=acc_te,
            teste_ineditas=acc_te_ineditas,
            n_teste_ineditas=int(ineditas.sum()),
        ),
    )
    salvar_experimento(
        pasta_saida, mlp, hist, idx_tr, idx_val, idx_te,
        saidas_te, reais, previstas, cm, nomes_classes=nomes, extras=extras_hiper,
    )

    fechar_figuras = not MOSTRAR_GRAFICOS
    plotar_amostras_caracteres_completo(X, T, nomes, pasta_saida / "amostras_letras.png", fechar=fechar_figuras)
    plotar_curva_erro_validacao(hist, mlp.hist_val, len(idx_tr), len(idx_val),
                                mlp.melhor_epoca, pasta_saida / "curva_erro.png", fechar=fechar_figuras)
    plotar_matriz_confusao_completa(cm, nomes, acc_te, pasta_saida / "matriz_confusao.png", fechar=fechar_figuras)
    plotar_acuracia_por_letra(cm, nomes, acc_te, pasta_saida / "acuracia_por_letra.png", fechar=fechar_figuras)
    plotar_erros_teste_completo(X[idx_te], reais, previstas, saidas_te, nomes, idx_te,
                                pasta_saida / "erros_teste.png", fechar=fechar_figuras)

    print(f"\nArquivos gravados em: {pasta_saida}")
    if MOSTRAR_GRAFICOS:
        plt.show()
        plt.close("all")


def main():
    pasta_saida = criar_pasta_experimento("caracteres_completo", subpasta="busca_inicial")
    with LoggerAbas(pasta_saida / "caracteres_1_busca_inicial.txt"):
        executar(pasta_saida=pasta_saida)


if __name__ == "__main__":
    main()
