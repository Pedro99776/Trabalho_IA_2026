# Trabalho de IA 2026 – Parte 1: Multilayer Perceptron (MLP)

MLP com uma camada escondida, treinada com backpropagation (gradiente descendente,
padrão a padrão), em Python + NumPy, sem bibliotecas de redes neurais.
Notação da Fausett: `V` (entrada → escondida), `W` (escondida → saída), `δk`, `δj`, `α`,
bias na coluna 0.

**Integrante:** Pedro Henrique Marchi de Freitas Branco - 12543075

---

## Estrutura

```text
Trabalho_MLP_IA/
├── mlp/                         ← a rede
│   ├── mlp.py                   ← MLP, CamadaUnica e ParadaAntecipada
│   ├── ativacoes.py             ← funções de ativação e derivadas
│   ├── dados.py                 ← leitura dos dados e divisão treino/validação/teste
│   ├── neuronio.py              ← perceptron de um neurônio (AND/OR/XOR)
│   ├── metricas.py              ← acurácia e matriz de confusão
│   ├── codificacao.py           ← saída one-hot (26) ou binária (5 bits)
│   ├── persistencia.py          ← gravação dos pesos, erros e saídas do teste
│   ├── paralelo.py              ← roda vários treinos ao mesmo tempo
│   └── visualizacao.py          ← gráficos e log em .txt
├── experimentos/                ← scripts executáveis
│   ├── neuronio_and_or.py
│   ├── neuronio_xor.py
│   ├── mlp_portas_logicas.py
│   ├── mlp_fausett.py
│   ├── fausett_estudos_comparativos.py
│   ├── caracteres_1_busca_inicial.py   ← primeira busca em grade (1 divisão, 1 seed)
│   ├── caracteres_2_estudos.py         ← cada variação repetida 15 vezes, sem usar o teste
│   ├── caracteres_3_modelo_final.py    ← modelo final: treino, teste e arquivos de saída
│   ├── caracteres_4_variacoes.py       ← tempo de treino e matrizes de confusão em condições diferentes
│   └── caracteres_5_extras.py          ← validação cruzada em 5 partes e ambiente mais difícil
├── tests/                       ← pytest: exemplo numérico e testes da implementação
├── data/                        ← conjuntos de dados
├── resultados/                  ← saídas dos scripts
│   └── caracteres_completo/
│       ├── busca_inicial/
│       ├── estudos/
│       ├── modelo_final/
│       ├── variacoes/
│       └── extras/
└── docs/checklist/              ← checklist da entrega
```

## Como executar

```powershell
pip install -r requirements.txt
python -m pytest

# CARACTERES COMPLETO, na ordem em que o trabalho foi feito
python experimentos/caracteres_1_busca_inicial.py   # ~1,5 min
python experimentos/caracteres_2_estudos.py         # ~13 min (treinos em paralelo)
python experimentos/caracteres_3_modelo_final.py    # ~1 min
python experimentos/caracteres_4_variacoes.py       # ~2 min
python experimentos/caracteres_5_extras.py          # ~3 min

# Portas lógicas e caracteres da Fausett
python experimentos/neuronio_and_or.py
python experimentos/neuronio_xor.py
python experimentos/mlp_portas_logicas.py
python experimentos/mlp_fausett.py
python experimentos/fausett_estudos_comparativos.py
```

## Arquivos de saída do modelo final (`resultados/caracteres_completo/modelo_final/`)

| Conteúdo | Arquivo |
|---|---|
| Hiperparâmetros da arquitetura e da inicialização | `hiperparametros.json` |
| Pesos iniciais | `pesos_iniciais.txt` / `.npz` |
| Pesos finais | `pesos_finais.txt` / `.npz` |
| Erro em cada época | `erro_por_epoca.csv` (também traz a variação dos pesos por época) |
| Saídas da rede para cada dado de teste | `saidas_teste.csv` |
