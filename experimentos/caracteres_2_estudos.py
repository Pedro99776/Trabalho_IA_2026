"""
Passo 2 de 4 (CARACTERES COMPLETO): estudos com cada variação repetida 15 vezes.

Na busca inicial (passo 1) algumas configurações empataram, e com uma divisão só não dava
para saber se a diferença era real ou sorte. Aqui cada variação é treinada 15 vezes:
3 divisões diferentes de treino/validação x 5 seeds de pesos iniciais.

- O teste (as 208 imagens do passo 1) fica de fora: os estudos usam só as outras 1118 (43 por letra),
  divididas em 36 treino / 7 validação por letra.
- A base é: sigmoide bipolar, 26 saídas, com bias, p = 60, pesos "auto", alpha = 0.05,
  parada antecipada com paciência 30. Cada estudo muda um fator por vez em relação a ela.
- Como as 15 repetições usam as mesmas seeds para todas as opções, dá para comparar par a par.
  Uma opção só conta como "melhor" ou "pior" quando a diferença média para a base é maior que
  duas vezes a incerteza dessa média (desvio das 15 diferenças dividido por raiz de 15).
  Se não passar disso, conta como "igual".

A configuração escolhida aqui é a usada em caracteres_3_modelo_final.py.
Para um teste rápido (sem rodar tudo): python experimentos/caracteres_2_estudos.py --check
"""

from dataclasses import dataclass, asdict
from pathlib import Path
import csv
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DIRETORIO_RAIZ = Path(__file__).resolve().parent.parent
if str(DIRETORIO_RAIZ) not in sys.path:
    sys.path.insert(0, str(DIRETORIO_RAIZ))

import matplotlib.pyplot as plt
import numpy as np

from mlp.codificacao import codificar_alvos, decodificar_saidas
from mlp.dados import carregar_caracteres_completo, dividir_estratificado, preparar_entrada
from mlp.metricas import calcular_acuracia, extrair_classes_reais
from mlp.mlp import MLP, CamadaUnica, erro_quadratico
from mlp.paralelo import executar_em_paralelo
from mlp.visualizacao import LoggerAbas, PASTA_RESULTADOS


SEEDS_DIV = (50, 51, 52)
SEEDS_INIT = (50, 51, 52, 53, 54)
PARES_SEEDS = [(sd, si) for sd in SEEDS_DIV for si in SEEDS_INIT]

PASTA_ESTUDOS = PASTA_RESULTADOS / "caracteres_completo" / "estudos"
PASTA_CSV = PASTA_ESTUDOS / "csv"
PASTA_GRAFICOS = PASTA_ESTUDOS / "graficos"

_CACHE_DEV = None


# Uma configuração de treino; cada estudo muda um destes campos em relação à base
# (frozen=True deixa usar a configuração como chave de dicionário, para não treinar a mesma duas vezes)
@dataclass(frozen=True)
class ConfigEstudo:
    ativacao: str = "sigmoide_bipolar"
    alpha: float = 0.05
    p: int = 60
    inicializacao: str = "uniforme"
    limite_pesos: object = "auto"   # 0.5 ou "auto" (1/sqrt(n+1))
    codificacao: str = "one_hot"    # "one_hot" ou "binaria"
    usar_bias: bool = True
    camada_unica: bool = False
    early_stopping: bool = True
    paciencia: int = 30
    epocas_max: int = 500
    fracao_treino: float = 1.0


BASELINE = ConfigEstudo()


def _subset_soma_exata(grupos, alvo):
    # Escolhe grupos inteiros de imagens repetidas para a validação, somando o mais perto possível de `alvo`
    # (um grupo nunca é dividido, assim uma imagem repetida não fica no treino e na validação ao mesmo tempo)
    # dp guarda, para cada soma possível, quais grupos chegam nela
    dp = {0: []}
    for i, (_, g_idx) in enumerate(grupos):
        tam = len(g_idx)
        for s in sorted(list(dp.keys()), reverse=True):
            ns = s + tam
            if ns <= alvo + 2 and ns not in dp:
                dp[ns] = dp[s] + [i]
    if alvo in dp:
        melhor_idx = dp[alvo]
    else:
        melhor_soma = min(dp.keys(), key=lambda s: (abs(s - alvo), -s))
        melhor_idx = dp[melhor_soma]
    escolhidos = set(melhor_idx)
    if escolhidos:
        val_idx = np.concatenate([grupos[i][1] for i in escolhidos])
    else:
        val_idx = np.empty(0, dtype=int)
    tr_idx = np.concatenate([grupos[i][1] for i in range(len(grupos)) if i not in escolhidos])
    return tr_idx, val_idx


def _construir_recortes_dev(X_dev, letras_dev, divisoes_padrao):
    # Monta 7 jeitos diferentes de separar treino e validação dentro das 1118 amostras
    # Cada um devolve 15 treinos (idx_tr, idx_val, seed_init, seed_div), como nos outros estudos
    n_dev = len(X_dev)
    classes = np.unique(letras_dev)

    # Descobre de qual bloco (fonte, 0 a 50) veio cada uma das 1118 amostras
    # (o X.npy vem em blocos de 26 letras, então o bloco é a posição original dividida por 26)
    X_all, _, letras_all = carregar_caracteres_completo(DIRETORIO_RAIZ / "data" / "caracteres_completo")
    idx_tr0, idx_val0, _ = dividir_estratificado(letras_all, 36, 7, 8, seed=50)
    idx_dev_orig = np.sort(np.concatenate([idx_tr0, idx_val0]))
    blocos_dev = idx_dev_orig // 26

    # 1. Estratificado padrão (36/7 por letra)
    rec_estrat_padrao = [
        (divisoes_padrao[sd][0], divisoes_padrao[sd][1], si, sd)
        for sd in SEEDS_DIV for si in SEEDS_INIT
    ]

    # 2. Aleatório simples (não-estratificado)
    rec_aleatorio = []
    for sd in SEEDS_DIV:
        rng = np.random.default_rng(2000 + sd)
        perm = rng.permutation(n_dev)
        i_tr, i_val = perm[:936], perm[936:]
        for si in SEEDS_INIT:
            rec_aleatorio.append((i_tr, i_val, si, sd))

    # 3. Estratificado sem duplicatas (zero cópias pixel-a-pixel entre treino e validação)
    rec_sem_dups = []
    for sd in SEEDS_DIV:
        rng = np.random.default_rng(3000 + sd)
        tr_parts, val_parts = [], []
        for cls in classes:
            idx_cls = np.where(letras_dev == cls)[0]
            por_hash = {}
            for idx in idx_cls:
                por_hash.setdefault(X_dev[idx].tobytes(), []).append(idx)
            grupos = [(k, np.array(v, dtype=int)) for k, v in por_hash.items()]
            ordem_g = rng.permutation(len(grupos))
            grupos_emb = [grupos[g] for g in ordem_g]
            tr_c, val_c = _subset_soma_exata(grupos_emb, 7)
            tr_parts.append(tr_c)
            val_parts.append(val_c)
        i_tr = rng.permutation(np.concatenate(tr_parts))
        i_val = rng.permutation(np.concatenate(val_parts))
        # Confere que não sobrou nenhuma imagem igual no treino e na validação
        vistos = {X_dev[i].tobytes() for i in i_tr}
        assert sum(X_dev[i].tobytes() in vistos for i in i_val) == 0, "Falha ao remover duplicatas!"
        for si in SEEDS_INIT:
            rec_sem_dups.append((i_tr, i_val, si, sd))

    # 4. Por fonte: blocos inteiros vão para o treino ou para a validação, nunca divididos
    # Os blocos 26 e 30 são iguais, então andam juntos (senão a mesma fonte estaria nos dois lados)
    unidades = [[26, 30]] + [[b] for b in range(51) if b not in (26, 30)]
    rec_cross_font = []
    for sd in SEEDS_DIV:
        rng = np.random.default_rng(4000 + sd)
        for tentativa in range(50):
            perm_u = rng.permutation(len(unidades))
            # Sorteia uns 8 blocos para a validação (cerca de 180 amostras), com todas as letras nos dois lados
            val_blocos = [b for u_i in perm_u[:8] for b in unidades[u_i]]
            mask_val = np.isin(blocos_dev, val_blocos)
            i_val = rng.permutation(np.where(mask_val)[0])
            i_tr = rng.permutation(np.where(~mask_val)[0])
            if len(np.unique(letras_dev[i_tr])) == 26 and len(np.unique(letras_dev[i_val])) == 26:
                break
        assert not (set(blocos_dev[i_tr].tolist()) & set(blocos_dev[i_val].tolist()))
        for si in SEEDS_INIT:
            rec_cross_font.append((i_tr, i_val, si, sd))

    # 5. Treina nas mais "típicas" e valida nas mais diferentes: para cada letra, calcula a imagem média
    # e separa pela distância até ela (as 36 mais perto no treino, as 7 mais longe na validação)
    tr_limpo, val_ruido = [], []
    for cls in classes:
        idx_cls = np.where(letras_dev == cls)[0]
        proto = X_dev[idx_cls].mean(axis=0)
        dists = np.linalg.norm(X_dev[idx_cls] - proto, axis=1)
        ordem = np.argsort(dists)
        tr_limpo.append(idx_cls[ordem[:36]])
        val_ruido.append(idx_cls[ordem[36:]])
    rng_lr = np.random.default_rng(5000)
    i_tr_limpo = rng_lr.permutation(np.concatenate(tr_limpo))
    i_val_ruido = rng_lr.permutation(np.concatenate(val_ruido))
    rec_limpo_ruido = [(i_tr_limpo, i_val_ruido, 50 + k, 50) for k in range(15)]

    # 6. Validação cruzada em 5 partes, separadas por letra (5 partes x 3 seeds = 15 treinos)
    rng_cv = np.random.default_rng(6000)
    folds_cls = [[] for _ in range(5)]
    for cls in classes:
        idx_cls = rng_cv.permutation(np.where(letras_dev == cls)[0])
        partes = np.array_split(idx_cls, 5)
        for f_i in range(5):
            folds_cls[f_i].append(partes[f_i])
    folds_val = [rng_cv.permutation(np.concatenate(folds_cls[f_i])) for f_i in range(5)]
    rec_kfold = []
    for f_i in range(5):
        i_val = folds_val[f_i]
        i_tr = rng_cv.permutation(np.concatenate([folds_val[j] for j in range(5) if j != f_i]))
        for si in (50, 51, 52):
            rec_kfold.append((i_tr, i_val, si, 50 + f_i))

    # 7. Estratificado 70/30 (30 treino / 13 validação por letra = 780 / 338)
    rec_70_30 = []
    for sd in SEEDS_DIV:
        i_tr, i_val, _ = dividir_estratificado(letras_dev, 30, 13, 0, seed=sd)
        for si in SEEDS_INIT:
            rec_70_30.append((i_tr, i_val, si, sd))

    return [
        ("Estratificado padrão (36/7)", rec_estrat_padrao),
        ("Aleatório simples (936/182)", rec_aleatorio),
        ("Sem duplicatas (0 cópias)", rec_sem_dups),
        ("Por fonte (blocos inteiros)", rec_cross_font),
        ("Limpas -> Atípicas (36/7)", rec_limpo_ruido),
        ("5-Fold estratificado (80/20)", rec_kfold),
        ("Estratificado 70/30 (30/13)", rec_70_30),
    ]


def _obter_dev_cache():
    # Carrega só as 1118 amostras de treino + validação (43 por letra); as 208 de teste ficam de fora
    # Guarda em memória para não ler o arquivo de novo a cada treino
    global _CACHE_DEV
    if _CACHE_DEV is None:
        X, T, letras = carregar_caracteres_completo(DIRETORIO_RAIZ / "data" / "caracteres_completo")
        reais = extrair_classes_reais(T)

        idx_tr0, idx_val0, idx_te0 = dividir_estratificado(letras, 36, 7, 8, seed=50)
        idx_dev = np.sort(np.concatenate([idx_tr0, idx_val0]))

        assert len(idx_dev) == 1118
        assert len(idx_te0) == 208
        assert not (set(idx_dev.tolist()) & set(idx_te0.tolist())), "o teste não pode aparecer nos estudos"

        X_dev = X[idx_dev]
        letras_dev = letras[idx_dev]
        reais_dev = reais[idx_dev]

        for cls in np.unique(letras_dev):
            assert int(np.sum(letras_dev == cls)) == 43

        divisoes = {}
        subconjuntos_tr = {}
        for sd in SEEDS_DIV:
            i_tr, i_val, i_sob = dividir_estratificado(letras_dev, 36, 7, 0, seed=sd)
            assert len(i_sob) == 0 and len(i_tr) == 936 and len(i_val) == 182
            divisoes[sd] = (i_tr, i_val)

            # Para a curva de aprendizado: o mesmo treino, mas só com 25%, 50% ou 75% das amostras de cada letra
            subconjuntos_tr[(sd, 1.0)] = i_tr
            rng_sub = np.random.default_rng(1000 + sd)
            for frac in (0.25, 0.50, 0.75):
                n_por_letra = int(round(36 * frac))
                partes = [
                    np.array([idx for idx in i_tr if letras_dev[idx] == cls][:n_por_letra], dtype=int)
                    for cls in np.unique(letras_dev)
                ]
                subconjuntos_tr[(sd, frac)] = rng_sub.permutation(np.concatenate(partes))

        _CACHE_DEV = dict(
            X_dev=X_dev,
            letras_dev=letras_dev,
            reais_dev=reais_dev,
            divisoes=divisoes,
            subconjuntos_tr=subconjuntos_tr,
        )
    return _CACHE_DEV


def _treinar_epocas_fixas(modelo, X_tr, Y_tr, X_val, Y_val, n_epocas):
    # Treino sem parada antecipada: roda uma época por vez e mede a validação no fim de cada uma
    hist_tr = []
    hist_val = []
    modelo.epocas_max = 1
    for _ in range(n_epocas):
        e_tr = modelo.treinar(X_tr, Y_tr, X_val=None, embaralhar=True)[0]
        e_val = erro_quadratico(Y_val, modelo.saidas(X_val))
        hist_tr.append(e_tr)
        hist_val.append(e_val)
    modelo.epocas_max = n_epocas
    modelo.hist_val = hist_val
    modelo.melhor_epoca = n_epocas - 1
    return hist_tr, hist_val


def _executar_treino_indices(cfg, idx_tr, idx_val, seed_init, seed_div):
    cache = _obter_dev_cache()
    X_dev = cache["X_dev"]
    reais_dev = cache["reais_dev"]
    X_ent = preparar_entrada(X_dev, usar_bias=cfg.usar_bias)

    # Uma saída por letra, ou 5 saídas no estudo da codificação binária
    n_classes = 26
    if cfg.codificacao == "binaria":
        m_saidas = 5
    else:
        m_saidas = n_classes

    if cfg.camada_unica:
        modelo = CamadaUnica(
            n_entradas=X_dev.shape[1], n_saidas=m_saidas, ativacao=cfg.ativacao,
            alpha=cfg.alpha, epocas_max=cfg.epocas_max, seed=seed_init,
            limite_pesos=cfg.limite_pesos, usar_bias=cfg.usar_bias,
        )
    else:
        modelo = MLP(
            n_entradas=X_dev.shape[1], n_escondidos=cfg.p, n_saidas=m_saidas,
            ativacao=cfg.ativacao, alpha=cfg.alpha, epocas_max=cfg.epocas_max,
            seed=seed_init, limite_pesos=cfg.limite_pesos,
            inicializacao=cfg.inicializacao, usar_bias=cfg.usar_bias,
        )

    Y_cod = codificar_alvos(reais_dev, n_classes=n_classes, tipo=cfg.codificacao, faixa=modelo.faixa_saida)
    X_tr, Y_tr = X_ent[idx_tr], Y_cod[idx_tr]
    X_val, Y_val = X_ent[idx_val], Y_cod[idx_val]

    # Quantas imagens da validação aparecem iguais no treino
    vistos_tr = {X_dev[int(i)].tobytes() for i in idx_tr}
    copias_tr_val = int(sum(X_dev[int(i)].tobytes() in vistos_tr for i in idx_val))

    t0 = time.perf_counter()
    if cfg.early_stopping:
        hist_tr = modelo.treinar(
            X_tr, Y_tr, X_val, Y_val,
            paciencia=cfg.paciencia, min_delta=1e-4, embaralhar=True,
        )
        hist_val = list(modelo.hist_val)
        melhor_ep_1 = modelo.melhor_epoca + 1
    else:
        hist_tr, hist_val = _treinar_epocas_fixas(modelo, X_tr, Y_tr, X_val, Y_val, cfg.epocas_max)
        melhor_ep_1 = cfg.epocas_max
    dt = time.perf_counter() - t0

    prev_tr = decodificar_saidas(modelo.saidas(X_tr), n_classes, cfg.codificacao, modelo.faixa_saida)
    prev_val = decodificar_saidas(modelo.saidas(X_val), n_classes, cfg.codificacao, modelo.faixa_saida)
    acc_tr = calcular_acuracia(reais_dev[idx_tr], prev_tr)
    acc_val = calcular_acuracia(reais_dev[idx_val], prev_val)

    # Erros divididos pelo número de amostras, para dar para comparar treino e validação
    hist_tr_med = np.asarray(hist_tr, dtype=np.float64) / len(idx_tr)
    hist_val_med = np.asarray(hist_val, dtype=np.float64) / len(idx_val)
    idx_ref = min(melhor_ep_1 - 1, len(hist_tr_med) - 1)

    return dict(
        seed_div=int(seed_div),
        seed_init=int(seed_init),
        n_treino=int(len(idx_tr)),
        n_val=int(len(idx_val)),
        copias_tr_val=copias_tr_val,
        acc_tr=float(acc_tr),
        acc_val=float(acc_val),
        erro_tr_final=float(hist_tr_med[idx_ref]),
        erro_val_final=float(hist_val_med[idx_ref]),
        erro_val_min=float(np.min(hist_val_med)),
        epocas_executadas=int(len(hist_tr_med)),
        melhor_epoca=int(melhor_ep_1),
        tempo_s=float(dt),
        hist_tr_medio=hist_tr_med,
        hist_val_medio=hist_val_med,
    )


# As duas funções abaixo rodam em processos separados (paralelo.py), por isso recebem tudo numa tupla
def _worker_treino(tarefa):
    cfg, seed_div, seed_init = tarefa
    cache = _obter_dev_cache()
    _, idx_val = cache["divisoes"][seed_div]
    idx_tr = cache["subconjuntos_tr"][(seed_div, float(cfg.fracao_treino))]
    return _executar_treino_indices(cfg, idx_tr, idx_val, seed_init, seed_div)


def _worker_recorte(tarefa):
    idx_tr, idx_val, seed_init, seed_div = tarefa
    return _executar_treino_indices(BASELINE, idx_tr, idx_val, seed_init, seed_div)


def executar_lote(configs_rotuladas, cache_execucao):
    # Treina as 15 repetições de cada configuração, pulando as que já foram treinadas em outro estudo
    faltantes = [
        (cfg, sd, si)
        for _, cfg in configs_rotuladas
        for (sd, si) in PARES_SEEDS
        if (cfg, sd, si) not in cache_execucao
    ]
    if faltantes:
        saidas = executar_em_paralelo(_worker_treino, faltantes)
        for chave, res in zip(faltantes, saidas):
            cache_execucao[chave] = res

    return {
        rotulo: {
            "cfg": cfg,
            "runs": [cache_execucao[(cfg, sd, si)] for (sd, si) in PARES_SEEDS],
        }
        for rotulo, cfg in configs_rotuladas
    }


def resumir_pareado(runs, runs_base, eh_baseline=False, independente=False):
    # Média e desvio das 15 repetições e a comparação com a base
    # Normalmente compara par a par (mesma seed); nos recortes as divisões são diferentes,
    # então compara as médias de forma independente
    acc = np.array([r["acc_val"] for r in runs], dtype=np.float64)
    acc_tr = np.array([r["acc_tr"] for r in runs], dtype=np.float64)
    epocas = np.array([r["epocas_executadas"] for r in runs], dtype=np.float64)
    melhor_ep = np.array([r["melhor_epoca"] for r in runs], dtype=np.float64)
    tempo = np.array([r["tempo_s"] for r in runs], dtype=np.float64)
    err_tr = np.array([r["erro_tr_final"] for r in runs], dtype=np.float64)
    err_val = np.array([r["erro_val_final"] for r in runs], dtype=np.float64)
    acc_b = np.array([r["acc_val"] for r in runs_base], dtype=np.float64)

    if independente:
        diff_media = float(np.mean(acc) - np.mean(acc_b))
        ep_diff = float(np.sqrt(np.var(acc, ddof=1) / len(acc) + np.var(acc_b, ddof=1) / len(acc_b)))
    else:
        diffs = acc - acc_b
        diff_media = float(np.mean(diffs))
        ep_diff = float(np.std(diffs, ddof=1) / np.sqrt(len(diffs)))

    # Só conta como melhor ou pior se a diferença passar de duas vezes a sua incerteza
    if eh_baseline:
        resultado = "base"
    elif diff_media > 2.0 * ep_diff:
        resultado = "melhor"
    elif diff_media < -2.0 * ep_diff:
        resultado = "pior"
    else:
        resultado = "igual"

    return dict(
        acc_val_media=float(np.mean(acc)),
        acc_val_desvio=float(np.std(acc, ddof=1)),
        acc_tr_media=float(np.mean(acc_tr)),
        acc_tr_desvio=float(np.std(acc_tr, ddof=1)),
        diff_media=diff_media,
        ep_diff=ep_diff,
        resultado=resultado,
        epocas_media=float(np.mean(epocas)),
        melhor_ep_media=float(np.mean(melhor_ep)),
        tempo_medio_s=float(np.mean(tempo)),
        tempo_total_s=float(np.sum(tempo)),
        erro_tr_final_medio=float(np.mean(err_tr)),
        erro_val_final_medio=float(np.mean(err_val)),
        copias_tr_val_media=float(np.mean([r.get("copias_tr_val", 0) for r in runs])),
    )


def salvar_csv_bruto(nome_arquivo, estudo_nome, dados_estudo, runs_base):
    # Uma linha por treino (15 por opção), com a configuração e os resultados
    PASTA_CSV.mkdir(parents=True, exist_ok=True)
    caminho = PASTA_CSV / nome_arquivo
    campos = [
        "estudo", "opcao", "ativacao", "alpha", "p", "inicializacao", "limite_pesos",
        "codificacao", "usar_bias", "camada_unica", "early_stopping", "paciencia",
        "epocas_max", "fracao_treino", "seed_div", "seed_init", "n_treino", "n_val",
        "copias_tr_val", "acc_tr", "acc_val", "diff_vs_baseline", "erro_tr_final",
        "erro_val_final", "erro_val_min", "epocas_executadas", "melhor_epoca", "tempo_s",
    ]
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        for rotulo, bloco in dados_estudo.items():
            cfg_dict = asdict(bloco["cfg"])
            for r, r_b in zip(bloco["runs"], runs_base):
                w.writerow(dict(
                    estudo=estudo_nome,
                    opcao=rotulo,
                    copias_tr_val=r.get("copias_tr_val", 0),
                    diff_vs_baseline=f"{r['acc_val'] - r_b['acc_val']:.6f}",
                    seed_div=r["seed_div"],
                    seed_init=r["seed_init"],
                    n_treino=r["n_treino"],
                    n_val=r["n_val"],
                    acc_tr=f"{r['acc_tr']:.6f}",
                    acc_val=f"{r['acc_val']:.6f}",
                    erro_tr_final=f"{r['erro_tr_final']:.8f}",
                    erro_val_final=f"{r['erro_val_final']:.8f}",
                    erro_val_min=f"{r['erro_val_min']:.8f}",
                    epocas_executadas=r["epocas_executadas"],
                    melhor_epoca=r["melhor_epoca"],
                    tempo_s=f"{r['tempo_s']:.4f}",
                    **cfg_dict,
                ))
    print(f"[CSV BRUTO SALVO] resultados/caracteres_completo/estudos/csv/{nome_arquivo}")
    return caminho


def _curva_media_ativa(runs, chave="hist_val_medio"):
    # Curva de erro média das 15 repetições (cada uma parou numa época diferente,
    # então a curva vai até a mediana do número de épocas)
    hists = [r[chave] for r in runs]
    comprimentos = sorted(len(h) for h in hists)
    max_ep = comprimentos[len(comprimentos) // 2]
    if max_ep < 1:
        max_ep = max(len(h) for h in hists)
    xs = np.arange(1, max_ep + 1)
    ys = np.array([np.mean([h[e] for h in hists if len(h) > e]) for e in range(max_ep)], dtype=np.float64)
    return xs, np.maximum(ys, 1e-12)


def _salvar_fig(fig, nome_png):
    PASTA_GRAFICOS.mkdir(parents=True, exist_ok=True)
    destino = PASTA_GRAFICOS / nome_png
    fig.savefig(destino, dpi=150)
    plt.close(fig)
    print(f"[GRÁFICO SALVO] resultados/caracteres_completo/estudos/graficos/{nome_png}")


def _imprimir_tabela_estudo(titulo, dados_estudo, stats_estudo, mostrar_copias=False):
    print("\n" + "=" * 114)
    print(titulo)
    print("=" * 114)
    if mostrar_copias:
        extra = f" | {'Cópias':>6}"
    else:
        extra = ""
    print(
        f"  {'Opção':<34} | {'Acc Val (%)':>14} | {'Dif. p/ base':>12} | "
        f"{'Resultado':<9} | {'Épocas':>6} | {'Tempo':>8}{extra}"
    )
    print("  " + "-" * 104)
    for rotulo in dados_estudo:
        st = stats_estudo[rotulo]
        val_str = f"{st['acc_val_media']:5.2f} ± {st['acc_val_desvio']:4.2f}"
        if st["resultado"] == "base":
            diff_str = "-"
        else:
            diff_str = f"{st['diff_media']:+5.2f}"
        if mostrar_copias:
            cop_str = f" | {st['copias_tr_val_media']:6.1f}"
        else:
            cop_str = ""
        print(
            f"  {rotulo:<34} | {val_str:>14} | {diff_str:>12} | "
            f"{st['resultado']:<9} | {st['epocas_media']:6.1f} | {st['tempo_medio_s']:7.2f}s{cop_str}"
        )


def _plotar_curvas_erro(ax, curvas_espec, titulo, mostrar_tr=True):
    for rot, runs, cor, ls in curvas_espec:
        x_val, y_val = _curva_media_ativa(runs, "hist_val_medio")
        ax.plot(x_val, y_val, color=cor, linestyle=ls, linewidth=2.0, label=f"{rot} (Val)")
        if mostrar_tr:
            x_tr, y_tr = _curva_media_ativa(runs, "hist_tr_medio")
            ax.plot(x_tr, y_tr, color=cor, linestyle=":", linewidth=1.2, alpha=0.75)
    ax.set_yscale("log")
    ax.set_xlabel("Época", fontsize=10)
    ax.set_ylabel("Erro quadrático médio/amostra (log)", fontsize=10)
    ax.set_title(titulo + ("\n(sólida/tracejada = Validação · pontilhada = Treino)" if mostrar_tr else ""),
                 fontsize=10.5, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8, loc="upper right")


def _plotar_barras_pareadas(ax, rotulos, stats_estudo, titulo):
    medias = [stats_estudo[r]["acc_val_media"] for r in rotulos]
    desvios = [stats_estudo[r]["acc_val_desvio"] for r in rotulos]
    cores = []
    for r in rotulos:
        v = stats_estudo[r]["resultado"]
        if v == "base":
            cores.append("#455a64")
        elif v == "melhor":
            cores.append("#2e7d32")
        elif v == "pior":
            cores.append("#c62828")
        else:
            cores.append("#1976d2")

    x = np.arange(len(rotulos))
    barras = ax.bar(x, medias, yerr=desvios, capsize=4, color=cores, edgecolor="#212121", alpha=0.92)
    for b, r in zip(barras, rotulos):
        st = stats_estudo[r]
        y_txt = st["acc_val_media"] + st["acc_val_desvio"] + 1.0
        if st["resultado"] == "base":
            sufixo = ""
        else:
            sufixo = f"\n({st['diff_media']:+.2f})"
        ax.text(b.get_x() + b.get_width() / 2, min(y_txt, 102.0), f"{st['acc_val_media']:.1f}%{sufixo}",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(rotulos, fontsize=8.3, rotation=15, ha="right")
    ax.set_ylabel("Acurácia Validação (%, média ± DP, n=15)", fontsize=10)
    ax.set_ylim(max(0.0, min(medias) - 12.0), min(110.0, max(medias) + 12.0))
    ax.set_title(titulo, fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)


def _plotar_ativacoes(dados_A, stats_A, ativs, alphas):
    nomes_ativ = {
        "sigmoide_bipolar": "Sig. Bipolar",
        "tanh": "tanh",
        "softsign": "Softsign",
        "sigmoide_binaria": "Sig. Binária",
        "leaky_relu": "Leaky ReLU + Bip",
    }
    cores_ativ = {
        "sigmoide_bipolar": "#0d47a1",
        "tanh": "#2e7d32",
        "softsign": "#6a1b9a",
        "sigmoide_binaria": "#e65100",
        "leaky_relu": "#ad1457",
    }

    mat_med = np.zeros((len(ativs), len(alphas)))
    mat_dp = np.zeros((len(ativs), len(alphas)))
    melhores_rot = []
    for i, ativ in enumerate(ativs):
        best_r = None
        for j, a in enumerate(alphas):
            rot = f"{ativ} (α={a})"
            st = stats_A[rot]
            mat_med[i, j] = st["acc_val_media"]
            mat_dp[i, j] = st["acc_val_desvio"]
            if best_r is None or st["acc_val_media"] > stats_A[best_r]["acc_val_media"]:
                best_r = rot
        melhores_rot.append((ativ, best_r))

    fig, axes = plt.subplots(1, 3, figsize=(18.2, 5.4), constrained_layout=True)

    ax_hm = axes[0]
    im = ax_hm.imshow(mat_med, cmap="YlGnBu", vmin=max(50.0, mat_med.min() - 2), vmax=min(100.0, mat_med.max() + 1))
    ax_hm.set_xticks(range(len(alphas)))
    ax_hm.set_xticklabels([f"α={a}" for a in alphas], fontsize=9.5, fontweight="bold")
    ax_hm.set_yticks(range(len(ativs)))
    ax_hm.set_yticklabels([nomes_ativ[a] for a in ativs], fontsize=9.5, fontweight="bold")
    ax_hm.set_title("Acurácia Validação (%, média ± DP)", fontsize=10.5, fontweight="bold")
    lim = (mat_med.min() + mat_med.max()) / 2.0
    for i in range(len(ativs)):
        for j in range(len(alphas)):
            cor_txt = "white" if mat_med[i, j] > lim else "#1a1a1a"
            ax_hm.text(j, i, f"{mat_med[i, j]:.1f}%\n±{mat_dp[i, j]:.1f}",
                       ha="center", va="center", fontsize=8, fontweight="bold", color=cor_txt)
    fig.colorbar(im, ax=ax_hm, fraction=0.046)

    ax_d = axes[1]
    rots_m = [r for _, r in melhores_rot]
    d_vals = [stats_A[r]["diff_media"] for r in rots_m]
    ep2_vals = [2.0 * stats_A[r]["ep_diff"] for r in rots_m]
    cores = [cores_ativ[a] for a, _ in melhores_rot]
    y_pos = np.arange(len(rots_m))
    ax_d.axvline(0.0, color="#212121", linestyle="--", linewidth=1.3, label="Baseline (Sig. Bipolar α=0.05)")
    ax_d.barh(y_pos, d_vals, xerr=ep2_vals, capsize=4, color=cores, alpha=0.88, edgecolor="#212121")
    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels([f"{nomes_ativ[a]}\n({r.split('(')[1][:-1]})" for a, r in melhores_rot], fontsize=8.5)
    for y_i, dv, r in zip(y_pos, d_vals, rots_m):
        st = stats_A[r]
        ax_d.text(dv + (0.25 if dv >= 0 else -0.25), y_i + 0.22,
                  f"{dv:+.2f}% ({st['resultado']})",
                  ha="left" if dv >= 0 else "right", va="bottom", fontsize=7.8, fontweight="bold")
    ax_d.set_xlabel("Diferença para a base (pontos de acurácia); a barra é a margem usada na regra", fontsize=9.5)
    ax_d.set_title("Melhor α de cada ativação, comparado com a base", fontsize=10.5, fontweight="bold")
    ax_d.grid(True, axis="x", linestyle="--", alpha=0.4)
    ax_d.legend(fontsize=8, loc="lower right")

    curvas = [(f"{nomes_ativ[a]} ({r.split('(')[1][:-1]})", dados_A[r]["runs"], cores_ativ[a], "-")
              for a, r in melhores_rot]
    _plotar_curvas_erro(axes[2], curvas, "Curvas de Erro (Melhor α; *Binária usa alvo {0,1})")

    fig.suptitle("Função de Ativação × Taxa de Aprendizado α (n=15 pares)", fontsize=13, fontweight="bold")
    _salvar_fig(fig, "ativacoes_e_taxa_aprendizado.png")


def _plotar_neuronios(dados_B, stats_B, ps):
    rots = [f"p={p}" for p in ps]
    meds = [stats_B[r]["acc_val_media"] for r in rots]
    dps = [stats_B[r]["acc_val_desvio"] for r in rots]
    meds_tr = [stats_B[r]["acc_tr_media"] for r in rots]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2), constrained_layout=True)
    ax1.errorbar(ps, meds, yerr=dps, fmt="-o", color="#0d47a1", linewidth=2.2, capsize=4, label="Validação (média ± DP)")
    ax1.plot(ps, meds_tr, "--s", color="#2e7d32", linewidth=1.6, alpha=0.85, label="Treino (média)")
    ax1.axhline(stats_B["p=60"]["acc_val_media"], color="gray", linestyle=":", linewidth=1.3, label="Baseline (p=60)")
    for p_val, m_val, r in zip(ps, meds, rots):
        if stats_B[r]["resultado"] == "melhor":
            tag = "*"
        else:
            tag = ""
        ax1.annotate(f"{m_val:.1f}%{tag}", (p_val, m_val), xytext=(0, 8), textcoords="offset points",
                     ha="center", fontsize=8, fontweight="bold")
    ax1.set_xlabel("Neurônios na Camada Escondida (p)", fontsize=10)
    ax1.set_ylabel("Acurácia (%)", fontsize=10)
    ax1.set_xticks(ps)
    ax1.set_title("Acurácia vs número de neurônios p (* = melhor que a base)", fontsize=10.5, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.5, loc="lower right")

    cores = ["#c62828", "#e65100", "#0d47a1", "#2e7d32", "#6a1b9a"]
    curvas = [(f"p={p}", dados_B[f"p={p}"]["runs"], c, "-") for p, c in zip([10, 30, 60, 120, 180], cores)]
    _plotar_curvas_erro(ax2, curvas, "Curvas de Erro por Quantidade de Neurônios p")

    fig.suptitle("Variação da Camada Escondida p (1 camada escondida, n=15)", fontsize=13, fontweight="bold")
    _salvar_fig(fig, "neuronios_camada_escondida.png")


def _plotar_inicializacao(dados_C, stats_C, rotulos):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.0), constrained_layout=True)
    _plotar_barras_pareadas(ax1, rotulos, stats_C, "Comparativo de Inicialização (média ± DP)")
    cores = ["#c62828", "#455a64", "#2e7d32"]
    curvas = [(r, dados_C[r]["runs"], c, ls) for r, c, ls in zip(rotulos, cores, ["--", "-", "-."])]
    _plotar_curvas_erro(ax2, curvas, "Velocidade de Convergência por Inicialização")
    fig.suptitle("Inicialização de Pesos (±0.5 vs ±1/√fan-in vs Nguyen-Widrow)", fontsize=13, fontweight="bold")
    _salvar_fig(fig, "inicializacao_pesos.png")


def _plotar_codificacao(dados_D, stats_D, rotulos):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), constrained_layout=True)
    _plotar_barras_pareadas(ax1, rotulos, stats_D, "Codificação de Saída (média ± DP)")
    cores = ["#455a64", "#e65100"]
    curvas = [(r, dados_D[r]["runs"], c, ls) for r, c, ls in zip(rotulos, cores, ["-", "--"])]
    _plotar_curvas_erro(ax2, curvas, "Curvas de Erro: 26 Neurônios vs 5 Bits")
    fig.suptitle("Codificação One-Hot (26) vs Binária 5 Bits (Distância Euclidiana)", fontsize=13, fontweight="bold")
    _salvar_fig(fig, "codificacao_saida.png")


def _plotar_bias_camada_unica(dados_E, stats_E, rotulos):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.0), constrained_layout=True)
    _plotar_barras_pareadas(ax1, rotulos, stats_E, "Sem bias e sem camada escondida")
    cores = ["#455a64", "#1976d2", "#c62828"]
    curvas = [(r, dados_E[r]["runs"], c, ls) for r, c, ls in zip(rotulos, cores, ["-", "--", "-."])]
    _plotar_curvas_erro(ax2, curvas, "Curvas de Erro: Com/Sem Bias vs Camada Única")
    fig.suptitle("Remoção de Bias e Camada Única (Regra Delta)", fontsize=13, fontweight="bold")
    _salvar_fig(fig, "bias_e_camada_unica.png")


def _plotar_treino_e_aprendizado(dados_F1, stats_F1, rots_F1, dados_F2, stats_F2, fracs):
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 9.6), constrained_layout=True)

    _plotar_barras_pareadas(axes[0, 0], rots_F1, stats_F1, "Parada antecipada vs épocas fixas")

    ax_f1_c = axes[0, 1]
    x_tr, y_tr = _curva_media_ativa(dados_F1["Fixo 500 ép."]["runs"], "hist_tr_medio")
    x_va, y_va = _curva_media_ativa(dados_F1["Fixo 500 ép."]["runs"], "hist_val_medio")
    ax_f1_c.plot(x_tr, y_tr, color="#1976d2", linewidth=2.0, label="Fixo 500 — Treino")
    ax_f1_c.plot(x_va, y_va, color="#c62828", linewidth=2.0, label="Fixo 500 — Validação")
    for rot_es, cor_es in [("ES paciência=10", "#2e7d32"), ("ES paciência=30 (Base)", "#455a64"), ("ES paciência=60", "#6a1b9a")]:
        ep_m = stats_F1[rot_es]["melhor_ep_media"]
        ax_f1_c.axvline(ep_m, color=cor_es, linestyle="--", linewidth=1.4, label=f"{rot_es}: melhor≈{ep_m:.0f}")
    ax_f1_c.set_yscale("log")
    ax_f1_c.set_xlabel("Época", fontsize=10)
    ax_f1_c.set_ylabel("Erro quadrático médio/amostra (log)", fontsize=10)
    ax_f1_c.set_title("Curva até Época 500 (Sinal de Overfitting vs Parada Antecipada)", fontsize=10.5, fontweight="bold")
    ax_f1_c.grid(True, which="both", linestyle="--", alpha=0.35)
    ax_f1_c.legend(fontsize=8, loc="center right")

    ax_f2_a = axes[1, 0]
    rots_f2 = [f"{int(f * 100)}% ({int(round(36 * f))}/letra)" for f in fracs]
    n_amostras = [int(round(36 * f)) * 26 for f in fracs]
    meds_v = [stats_F2[r]["acc_val_media"] for r in rots_f2]
    dps_v = [stats_F2[r]["acc_val_desvio"] for r in rots_f2]
    meds_t = [stats_F2[r]["acc_tr_media"] for r in rots_f2]
    ax_f2_a.errorbar(n_amostras, meds_v, yerr=dps_v, fmt="-o", color="#0d47a1", linewidth=2.2, capsize=4, label="Validação (182 fixas)")
    ax_f2_a.plot(n_amostras, meds_t, "--s", color="#2e7d32", linewidth=1.8, label="Treino")
    for nx, mv in zip(n_amostras, meds_v):
        ax_f2_a.annotate(f"{mv:.1f}%", (nx, mv), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold")
    ax_f2_a.set_xticks(n_amostras)
    ax_f2_a.set_xticklabels([f"{nx}\n({r.split(' ')[0]})" for nx, r in zip(n_amostras, rots_f2)], fontsize=8.5)
    ax_f2_a.set_xlabel("Amostras de Treino (7/letra fixas na validação)", fontsize=10)
    ax_f2_a.set_ylabel("Acurácia (%)", fontsize=10)
    ax_f2_a.set_title("Curva de Aprendizado (Mesmas 182 Amostras de Validação)", fontsize=10.5, fontweight="bold")
    ax_f2_a.grid(True, linestyle="--", alpha=0.4)
    ax_f2_a.legend(fontsize=8.5, loc="lower right")

    cores_f2 = ["#c62828", "#e65100", "#1976d2", "#2e7d32"]
    curvas_f2 = [(r, dados_F2[r]["runs"], c, "-") for r, c in zip(rots_f2, cores_f2)]
    _plotar_curvas_erro(axes[1, 1], curvas_f2, "Curvas de Erro por Fração do Treino")

    fig.suptitle("Critério de Parada Antecipada e Curva de Aprendizado (n=15)", fontsize=13, fontweight="bold")
    _salvar_fig(fig, "parada_antecipada_e_curva_aprendizado.png")


def _plotar_recortes(dados_rec, stats_rec, rotulos_rec):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 5.6), constrained_layout=True)
    _plotar_barras_pareadas(ax1, rotulos_rec, stats_rec, "Acurácia por Estratégia de Recorte dos Dados (média ± DP)")

    paleta = [
        ("Estratificado padrão (36/7)", "#455a64", "-"),
        ("Sem duplicatas (0 cópias)", "#1976d2", "--"),
        ("Por fonte (blocos inteiros)", "#e65100", "-."),
        ("Limpas -> Atípicas (36/7)", "#c62828", "-"),
        ("Estratificado 70/30 (30/13)", "#6a1b9a", ":"),
    ]
    curvas = [(rot, dados_rec[rot]["runs"], cor, ls) for rot, cor, ls in paleta]
    _plotar_curvas_erro(ax2, curvas, "Curvas de Erro por Estratégia de Recorte")

    fig.suptitle("Impacto da Estratégia de Recorte e Divisão dos Dados (1118 amostras de treino + validação)", fontsize=13, fontweight="bold")
    _salvar_fig(fig, "recortes_e_divisao_dados.png")


def _plotar_combinacao(dados_G, stats_G, rotulos_G, soma_aditiva_acc):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.4), constrained_layout=True)
    _plotar_barras_pareadas(ax1, rotulos_G, stats_G, "Combinação dos Melhores Fatores Individuais (média ± DP)")
    ax1.axhline(soma_aditiva_acc, color="#6a1b9a", linestyle="--", linewidth=1.6,
                label=f"Soma dos ganhos separados ({soma_aditiva_acc:.2f}%)")
    ax1.legend(fontsize=8.5, loc="lower right")

    paleta = ["#455a64", "#1976d2", "#2e7d32", "#e65100", "#000000"]
    chave_comb = rotulos_G[-1]
    selecionados = [rotulos_G[0], rotulos_G[1], rotulos_G[2], rotulos_G[3], chave_comb]
    curvas = [(r, dados_G[r]["runs"], paleta[i], "-") for i, r in enumerate(selecionados)]
    _plotar_curvas_erro(ax2, curvas, "Curvas de Erro: Fatores Individuais vs Combinação Completa")

    fig.suptitle("Combinação dos melhores hiperparâmetros de cada estudo", fontsize=13, fontweight="bold")
    _salvar_fig(fig, "combinacao_final_interacoes.png")


def executar_recortes(runs_base_padrao):
    # Estudo das formas de dividir os dados (a divisão padrão já foi treinada, só reaproveita)
    cache = _obter_dev_cache()
    espec_recortes = _construir_recortes_dev(cache["X_dev"], cache["letras_dev"], cache["divisoes"])

    dados_rec = {"Estratificado padrão (36/7)": {"cfg": BASELINE, "runs": runs_base_padrao}}
    for rotulo, tarefas in espec_recortes[1:]:
        runs = executar_em_paralelo(_worker_recorte, tarefas)
        dados_rec[rotulo] = {"cfg": BASELINE, "runs": runs}

    stats_rec = {
        rot: resumir_pareado(
            bl["runs"], runs_base_padrao,
            eh_baseline=(rot == "Estratificado padrão (36/7)"),
            independente=True,
        )
        for rot, bl in dados_rec.items()
    }
    _imprimir_tabela_estudo(
        "RECORTES E ESTRATÉGIAS DE DIVISÃO DOS DADOS (rede base, 1118 amostras de treino + validação)",
        dados_rec, stats_rec, mostrar_copias=True,
    )
    salvar_csv_bruto("recortes_e_divisao_dados.csv", "recortes_e_divisao_dados", dados_rec, runs_base_padrao)
    _plotar_recortes(dados_rec, stats_rec, list(dados_rec.keys()))
    return dados_rec, stats_rec


def executar_estudos():
    t_inicio_geral = time.perf_counter()
    cache = {}
    resumo_linhas = []

    # Junta o resumo de todos os estudos num CSV só, marcando a melhor opção de cada um
    def registrar_resumo(estudo_cod, dados, stats):
        melhor_rot = max(dados.keys(), key=lambda k: stats[k]["acc_val_media"])
        for rotulo in dados:
            resumo_linhas.append(dict(estudo=estudo_cod, opcao=rotulo,
                                      eh_melhor_do_estudo=(rotulo == melhor_rot), **stats[rotulo]))
        return melhor_rot

    _obter_dev_cache()
    print("=== Estudos com as 1118 amostras de treino + validação (43 por letra); o teste (208) fica de fora ===")

    ativs_A = ["sigmoide_bipolar", "tanh", "softsign", "sigmoide_binaria", "leaky_relu"]
    alphas_A = [0.01, 0.02, 0.05, 0.1]
    configs_A = [(f"{ativ} (α={a})", ConfigEstudo(ativacao=ativ, alpha=a)) for ativ in ativs_A for a in alphas_A]
    dados_A = executar_lote(configs_A, cache)
    runs_base = dados_A["sigmoide_bipolar (α=0.05)"]["runs"]
    stats_A = {rot: resumir_pareado(bl["runs"], runs_base, eh_baseline=(rot == "sigmoide_bipolar (α=0.05)"))
               for rot, bl in dados_A.items()}
    _imprimir_tabela_estudo("ATIVAÇÕES × TAXA DE APRENDIZADO (n=15 pares)", dados_A, stats_A)
    salvar_csv_bruto("ativacoes_e_taxa_aprendizado.csv", "ativacoes_e_taxa_aprendizado", dados_A, runs_base)
    _plotar_ativacoes(dados_A, stats_A, ativs_A, alphas_A)
    melhor_A_rot = registrar_resumo("ativacoes_e_taxa_aprendizado", dados_A, stats_A)
    cfg_A_star = dados_A[melhor_A_rot]["cfg"]

    ps_B = [10, 20, 30, 45, 60, 90, 120, 180]
    dados_B = executar_lote([(f"p={p}", ConfigEstudo(p=p)) for p in ps_B], cache)
    stats_B = {rot: resumir_pareado(bl["runs"], runs_base, eh_baseline=(rot == "p=60"))
               for rot, bl in dados_B.items()}
    _imprimir_tabela_estudo("NEURÔNIOS NA CAMADA ESCONDIDA p (n=15 pares)", dados_B, stats_B)
    salvar_csv_bruto("neuronios_camada_escondida.csv", "neuronios_camada_escondida", dados_B, runs_base)
    _plotar_neuronios(dados_B, stats_B, ps_B)
    melhor_B_rot = registrar_resumo("neuronios_camada_escondida", dados_B, stats_B)
    cfg_B_star = dados_B[melhor_B_rot]["cfg"]

    configs_C = [
        ("Uniforme ±0.5", ConfigEstudo(inicializacao="uniforme", limite_pesos=0.5)),
        ("Uniforme ±1/sqrt(n+1) (Base)", BASELINE),
        ("Nguyen-Widrow", ConfigEstudo(inicializacao="nguyen_widrow", limite_pesos="auto")),
    ]
    dados_C = executar_lote(configs_C, cache)
    stats_C = {rot: resumir_pareado(bl["runs"], runs_base, eh_baseline=(rot == "Uniforme ±1/sqrt(n+1) (Base)"))
               for rot, bl in dados_C.items()}
    _imprimir_tabela_estudo("INICIALIZAÇÃO DOS PESOS (n=15 pares)", dados_C, stats_C)
    salvar_csv_bruto("inicializacao_pesos.csv", "inicializacao_pesos", dados_C, runs_base)
    _plotar_inicializacao(dados_C, stats_C, [r for r, _ in configs_C])
    melhor_C_rot = registrar_resumo("inicializacao_pesos", dados_C, stats_C)
    cfg_C_star = dados_C[melhor_C_rot]["cfg"]

    configs_D = [
        ("One-Hot (26 saídas, Base)", BASELINE),
        ("Binária (5 bits, Euclidiana)", ConfigEstudo(codificacao="binaria")),
    ]
    dados_D = executar_lote(configs_D, cache)
    stats_D = {rot: resumir_pareado(bl["runs"], runs_base, eh_baseline=(rot == "One-Hot (26 saídas, Base)"))
               for rot, bl in dados_D.items()}
    _imprimir_tabela_estudo("CODIFICAÇÃO DE SAÍDA (n=15 pares)", dados_D, stats_D)
    salvar_csv_bruto("codificacao_saida.csv", "codificacao_saida", dados_D, runs_base)
    _plotar_codificacao(dados_D, stats_D, [r for r, _ in configs_D])
    registrar_resumo("codificacao_saida", dados_D, stats_D)

    configs_E = [
        ("Baseline (Com Bias + p=60)", BASELINE),
        ("Sem Bias (MLP p=60)", ConfigEstudo(usar_bias=False)),
        ("Sem Camada Escondida (CamadaÚnica)", ConfigEstudo(p=0, camada_unica=True)),
    ]
    dados_E = executar_lote(configs_E, cache)
    stats_E = {rot: resumir_pareado(bl["runs"], runs_base, eh_baseline=(rot == "Baseline (Com Bias + p=60)"))
               for rot, bl in dados_E.items()}
    _imprimir_tabela_estudo("BIAS E CAMADA ÚNICA (n=15 pares)", dados_E, stats_E)
    salvar_csv_bruto("bias_e_camada_unica.csv", "bias_e_camada_unica", dados_E, runs_base)
    _plotar_bias_camada_unica(dados_E, stats_E, [r for r, _ in configs_E])
    registrar_resumo("bias_e_camada_unica", dados_E, stats_E)

    configs_F1 = [
        ("ES paciência=10", ConfigEstudo(early_stopping=True, paciencia=10, epocas_max=500)),
        ("ES paciência=30 (Base)", BASELINE),
        ("ES paciência=60", ConfigEstudo(early_stopping=True, paciencia=60, epocas_max=500)),
        ("Fixo 50 ép.", ConfigEstudo(early_stopping=False, paciencia=0, epocas_max=50)),
        ("Fixo 150 ép.", ConfigEstudo(early_stopping=False, paciencia=0, epocas_max=150)),
        ("Fixo 500 ép.", ConfigEstudo(early_stopping=False, paciencia=0, epocas_max=500)),
    ]
    dados_F1 = executar_lote(configs_F1, cache)
    stats_F1 = {rot: resumir_pareado(bl["runs"], runs_base, eh_baseline=(rot == "ES paciência=30 (Base)"))
                for rot, bl in dados_F1.items()}
    _imprimir_tabela_estudo("PARADA ANTECIPADA vs ÉPOCAS FIXAS (n=15 pares)", dados_F1, stats_F1)
    salvar_csv_bruto("parada_antecipada_vs_epocas_fixas.csv", "parada_antecipada_vs_epocas_fixas", dados_F1, runs_base)
    registrar_resumo("parada_antecipada_vs_epocas_fixas", dados_F1, stats_F1)

    fracs_F2 = [0.25, 0.50, 0.75, 1.0]
    configs_F2 = [(f"{int(f * 100)}% ({int(round(36 * f))}/letra)", ConfigEstudo(fracao_treino=f))
                  for f in fracs_F2]
    dados_F2 = executar_lote(configs_F2, cache)
    stats_F2 = {rot: resumir_pareado(bl["runs"], runs_base, eh_baseline=(rot == "100% (36/letra)"))
                for rot, bl in dados_F2.items()}
    _imprimir_tabela_estudo("CURVA DE APRENDIZADO (mesmas 182 validação)", dados_F2, stats_F2)
    salvar_csv_bruto("curva_aprendizado.csv", "curva_aprendizado", dados_F2, runs_base)
    registrar_resumo("curva_aprendizado", dados_F2, stats_F2)
    _plotar_treino_e_aprendizado(dados_F1, stats_F1, [r for r, _ in configs_F1], dados_F2, stats_F2, fracs_F2)

    dados_rec, stats_rec = executar_recortes(runs_base)
    registrar_resumo("recortes_e_divisao_dados", dados_rec, stats_rec)

    # Último estudo: junta o melhor de cada estudo (ativação/alpha, p e inicialização) para ver se os ganhos somam
    def combinar(usar_A=False, usar_B=False, usar_C=False):
        ativacao, alpha = BASELINE.ativacao, BASELINE.alpha
        p = BASELINE.p
        inicializacao, limite_pesos = BASELINE.inicializacao, BASELINE.limite_pesos
        if usar_A:
            ativacao, alpha = cfg_A_star.ativacao, cfg_A_star.alpha
        if usar_B:
            p = cfg_B_star.p
        if usar_C:
            inicializacao, limite_pesos = cfg_C_star.inicializacao, cfg_C_star.limite_pesos
        return ConfigEstudo(ativacao=ativacao, alpha=alpha, p=p,
                            inicializacao=inicializacao, limite_pesos=limite_pesos)

    rA = f"Melhor Ativação/α (α={cfg_A_star.alpha})"
    rB = f"Melhor p (p={cfg_B_star.p})"
    if cfg_C_star == BASELINE:
        rC = "Melhor Inicialização (Base auto)"
    else:
        rC = f"Melhor Init ({melhor_C_rot})"
    configs_G = [
        ("Baseline", BASELINE),
        (rA, combinar(usar_A=True)),
        (rB, combinar(usar_B=True)),
        (rC, combinar(usar_C=True)),
        ("Melhor α + Melhor p", combinar(usar_A=True, usar_B=True)),
        ("Melhor α + Melhor Init", combinar(usar_A=True, usar_C=True)),
        ("Melhor p + Melhor Init", combinar(usar_B=True, usar_C=True)),
        ("Combinação Completa (α + p + Init)", combinar(usar_A=True, usar_B=True, usar_C=True)),
    ]
    dados_G = executar_lote(configs_G, cache)
    stats_G = {rot: resumir_pareado(bl["runs"], runs_base, eh_baseline=(rot == "Baseline"))
               for rot, bl in dados_G.items()}
    _imprimir_tabela_estudo(f"COMBINAÇÃO FINAL ({rA} + {rB} + {rC})", dados_G, stats_G)
    salvar_csv_bruto("combinacao_final_interacoes.csv", "combinacao_final_interacoes", dados_G, runs_base)
    registrar_resumo("combinacao_final_interacoes", dados_G, stats_G)

    # Se o ganho da combinação completa for parecido com a soma dos ganhos separados, os efeitos só se somam
    acc_b = np.array([r["acc_val"] for r in dados_G["Baseline"]["runs"]])
    d_a = np.array([r["acc_val"] for r in dados_G[rA]["runs"]]) - acc_b
    d_b = np.array([r["acc_val"] for r in dados_G[rB]["runs"]]) - acc_b
    d_c = np.array([r["acc_val"] for r in dados_G[rC]["runs"]]) - acc_b
    d_abc = np.array([r["acc_val"] for r in dados_G["Combinação Completa (α + p + Init)"]["runs"]]) - acc_b
    inter = d_abc - (d_a + d_b + d_c)
    inter_med = float(np.mean(inter))
    inter_ep = float(np.std(inter, ddof=1) / np.sqrt(len(inter)))
    soma_esperada = float(np.mean(acc_b + d_a + d_b + d_c))
    print(
        f"\n>>> Ganho da combinação completa = {np.mean(d_abc):+.2f} pontos | "
        f"soma dos ganhos separados = {np.mean(d_a + d_b + d_c):+.2f} pontos | "
        f"diferença = {inter_med:+.2f} ± {inter_ep:.2f}"
    )
    _plotar_combinacao(dados_G, stats_G, [r for r, _ in configs_G], soma_esperada)

    PASTA_CSV.mkdir(parents=True, exist_ok=True)
    with open(PASTA_CSV / "resumo_estatistico.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(resumo_linhas[0].keys()))
        w.writeheader()
        w.writerows(resumo_linhas)

    dt_total = time.perf_counter() - t_inicio_geral
    print(f"\n=== ESTUDOS CONCLUÍDOS EM {dt_total:.1f}s ({dt_total / 60:.2f} min) ===")


def _executar_check():
    # Teste rápido: monta as divisões e treina 5 épocas, sozinho e em paralelo, para ver se dá o mesmo resultado
    t0 = time.perf_counter()
    cache = _obter_dev_cache()
    rec = _construir_recortes_dev(cache["X_dev"], cache["letras_dev"], cache["divisoes"])
    print(f"[CHECK OK] dev={len(cache['X_dev'])} amostras | {len(rec)} estratégias de recorte construídas.")
    cfg_rapida = ConfigEstudo(epocas_max=5, paciencia=3)
    res_seq = _worker_treino((cfg_rapida, 50, 50))
    res_par = executar_em_paralelo(_worker_treino, [(cfg_rapida, 50, 50), (cfg_rapida, 50, 51)])
    assert abs(res_seq["acc_val"] - res_par[0]["acc_val"]) < 1e-9
    print(f"[CHECK OK] Treino rápido ({res_seq['acc_val']:.1f}% val em {time.perf_counter() - t0:.2f}s) + spawn OK.")


def main():
    if "--check" in sys.argv:
        _executar_check()
        return
    with LoggerAbas(PASTA_ESTUDOS / "resumo_estudos_caracteres_completo.txt"):
        executar_estudos()


if __name__ == "__main__":
    main()
