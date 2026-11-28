"""
Utilitário de execução paralela com ProcessPoolExecutor para estudos comparativos.

Requisitos no Windows (`spawn`):
  - `funcao` deve ser uma função definida no nível superior de um módulo importável;
  - A chamada deve estar protegida por `if __name__ == "__main__":`.
"""

from concurrent.futures import ProcessPoolExecutor
import os

_VARS_THREADS_BLAS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def executar_em_paralelo(funcao, tarefas, n_workers=None):
    """
    Executa `funcao(item)` sobre `tarefas`, mantendo a ordem original dos resultados.

    Se `n_workers == 1` ou houver até 1 tarefa, roda sequencialmente sem abrir pool.
    Caso contrário, define threads BLAS = 1 nos processos filhos para evitar oversubscription.
    """
    lista_tarefas = list(tarefas)
    if not lista_tarefas:
        return []
    if n_workers == 1 or len(lista_tarefas) <= 1:
        return [funcao(item) for item in lista_tarefas]

    if n_workers is None:
        nucleos = os.cpu_count() or 2
        n_workers = min(len(lista_tarefas), max(1, nucleos - 2))
    else:
        n_workers = min(len(lista_tarefas), max(1, int(n_workers)))

    if n_workers == 1:
        return [funcao(item) for item in lista_tarefas]

    env_anterior = {k: os.environ.get(k) for k in _VARS_THREADS_BLAS}
    try:
        for k in _VARS_THREADS_BLAS:
            os.environ[k] = "1"
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            return list(pool.map(funcao, lista_tarefas))
    finally:
        for k, val in env_anterior.items():
            if val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = val
