# Trabalho de IA 2026 – Parte 1: Multilayer Perceptron (MLP)

MLP com **uma camada escondida**, treinada com **backpropagation (gradiente
descendente, padrão a padrão)**, em Python + NumPy, sem bibliotecas de redes neurais.
Nomenclatura da aula (Fausett): `V` (entrada → escondida), `W` (escondida → saída),
`δk`, `δj`, `α`, bias na coluna 0.

**Integrante:** Pedro Henrique Marchi de Freitas Branco - 12543075

---

## Estrutura

```text
Trabalho_MLP_IA/
├── mlp/                         ← motor da rede (a lógica fica aqui)
│   ├── mlp.py                   ← MLP, CamadaUnica e ParadaAntecipada
│   ├── ativacoes.py             ← funções de ativação e derivadas
│   ├── dados.py                 ← leitura dos datasets e divisão treino/val/teste
│   ├── neuronio.py              ← perceptron de um neurônio (AND/OR/XOR)
│   ├── metricas.py              ← acurácia e matriz de confusão
│   ├── codificacao.py           ← saída one-hot (26) ou binária (5 bits) — usado nos estudos
│   ├── persistencia.py          ← arquivos de saída pedidos na especificação
│   ├── paralelo.py              ← roda vários treinos ao mesmo tempo (estudos)
│   └── visualizacao.py          ← gráficos e log em .txt
├── experimentos/                ← scripts executáveis
│   ├── neuronio_and_or.py       ┐
│   ├── neuronio_xor.py          │ testes de implementação
│   ├── mlp_portas_logicas.py    │ (não entram no vídeo)
│   ├── mlp_fausett.py           │
│   ├── fausett_estudos_comparativos.py ┘
│   ├── caracteres_1_busca_inicial.py   ← 1ª busca em grade (1 divisão, 1 seed)
│   ├── caracteres_2_estudos.py         ← cada variação repetida 15× (sem usar o teste)
│   ├── caracteres_3_modelo_final.py    ← MODELO DO VÍDEO: treino + teste + arquivos de saída
│   ├── caracteres_4_variacoes.py       ← tempo de treino (slide 9) e matrizes em condições variadas (slide 12)
│   └── caracteres_5_extras.py          ← validação cruzada em 5 partes e ambiente mais difícil (slide 11)
├── tests/                       ← pytest: exemplo numérico do PDF + infraestrutura
├── data/                        ← datasets originais + 2 CSVs autorais (ver data/README.md)
├── resultados/                  ← gerado pelos scripts
│   └── caracteres_completo/
│       ├── busca_inicial/       ← saída do passo 1
│       ├── estudos/             ← saída do passo 2
│       ├── modelo_final/        ← saída do passo 3 (arquivos exigidos pela especificação)
│       ├── variacoes/           ← saída do passo 4
│       └── extras/              ← validação cruzada e ambiente mais difícil
└── docs/especificacao/          ← PDFs da professora e checklist
```

## Como executar

```powershell
pip install -r requirements.txt
python -m pytest                                    # confere o backprop com o exemplo numérico do PDF

# CARACTERES COMPLETO, na ordem em que o trabalho foi feito
python experimentos/caracteres_1_busca_inicial.py   # ~1,5 min
python experimentos/caracteres_2_estudos.py         # ~13 min (treinos em paralelo)
python experimentos/caracteres_3_modelo_final.py    # ~1 min  ← o que aparece no vídeo
python experimentos/caracteres_4_variacoes.py       # ~2 min
python experimentos/caracteres_5_extras.py          # ~3 min (extra: validação cruzada e ambiente difícil)

# Testes de implementação
python experimentos/neuronio_and_or.py
python experimentos/neuronio_xor.py
python experimentos/mlp_portas_logicas.py
python experimentos/mlp_fausett.py
```

## Arquivos de saída do modelo final (`resultados/caracteres_completo/modelo_final/`)

| Pedido na especificação | Arquivo |
|---|---|
| Hiperparâmetros da arquitetura e da inicialização | `hiperparametros.json` |
| Pesos iniciais | `pesos_iniciais.txt` / `.npz` |
| Pesos finais | `pesos_finais.txt` / `.npz` |
| Erro em cada iteração (época) | `erro_por_epoca.csv` (também traz a variação dos pesos por época) |
| Saídas da rede para cada dado de teste | `saidas_teste.csv` |

## Prazo
**25/11, 23h55** no e-Disciplinas (subir com pelo menos 1 dia de antecedência).
