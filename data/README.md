# Conjuntos de dados

> Arquivos originais fornecidos pela professora, **não edite**. Se precisar
> transformar algo (normalizar, dividir em treino/teste), faça isso **em código**
> (`mlp/dados.py`) e salve o resultado em `resultados/`, nunca aqui.

Todos os valores dos atributos estão em **formato bipolar (-1 / +1)**.

---

## 1. `portas_logicas/` – AND, OR, XOR

| Arquivo           | Linhas | Colunas | Formato                         |
|-------------------|:------:|:-------:|---------------------------------|
| `problemAND.csv`  | 4      | 3       | `x1, x2, t`                     |
| `problemOR.csv`   | 4      | 3       | `x1, x2, t`                     |
| `problemXOR.csv`  | 4      | 3       | `x1, x2, t`                     |

- Sem cabeçalho.
- **Última coluna = rótulo** (`t`, alvo), as demais = atributos (`x`).
- Exemplo (AND): `-1,-1,-1` / `-1,1,-1` / `1,-1,-1` / `1,1,1`.

Uso: teste rápido de corretude. AND e OR são **linearmente separáveis** (1
neurônio resolve); XOR **não é** (precisa da camada escondida).

---

## 2. `caracteres_fausett/` – letras do livro da Fausett

| Arquivo                   | Linhas | Colunas |
|---------------------------|:------:|:-------:|
| `caracteres-limpo.csv`    | 21     | 70      |
| `caracteres-ruido.csv`    | 21     | 70      |
| `caracteres_ruido20.csv`  | 21     | 70      |

- Sem cabeçalho.
- **63 primeiras colunas** = pixels de uma grade **9 linhas × 7 colunas**.
- **7 últimas colunas** = rótulo *one-hot bipolar* (7 classes: A, B, C, D, E, J, K
  — as letras da Fausett, seção 2.3/Fig. 2.20).
- 21 linhas = 7 letras × 3 fontes. A ordem se repete a cada 7 linhas.
- Sugestão de uso: **treinar em `limpo`**, **testar em `ruido` e `ruido20`**.

---

## 3. `caracteres_completo/` – CARACTERES COMPLETO (dataset principal do vídeo 1)

| Arquivo         | Conteúdo                                                    |
|-----------------|-------------------------------------------------------------|
| `X.npy`         | `float64`, shape **(1326, 10, 12, 1)** → imagens 10×12      |
| `X.txt`         | Mesmos dados em texto: 1326 linhas × 120 valores (**atenção: há uma vírgula sobrando no fim de cada linha**) |
| `X_png.zip`     | As 1326 imagens em PNG (`X_png/0.png` … `X_png/1325.png`) – útil para visualizar / colocar no relatório |
| `Y_classe.npy`  | `float32`, shape **(1326, 26)** → rótulo *one-hot* (26 letras) |
| `Y_letra.txt`   | 1326 linhas, uma letra (A–Z) por linha                      |

Observações importantes (verificadas nos arquivos):

- **1326 = 26 letras × 51 amostras por letra** → dataset **balanceado**.
- A ordem é `A, B, C, …, Z, A, B, C, …` (blocos de 26).
- Para usar na MLP: `X.reshape(1326, 120)` → **n = 120 entradas**; **m = 26 saídas**.
- Nos pixels, **fundo = +1** e **traço da letra = -1**.
- `Y_classe.npy` vem em **0/1**. Com a sigmoide bipolar na saída, o código converte
  para **-1/+1** (`ajustar_alvo` nos scripts `experimentos/caracteres_*.py`).
- Cada bloco de 26 é uma "fonte" (51 fontes). Os blocos diferem bastante entre si
  (~25 pixels de 120), por isso a divisão treino/validação/teste é sorteada **dentro
  de cada letra** (`dividir_estratificado` em `mlp/dados.py`).

---

## 4. Testes autorais (criados pelo grupo, não fazem parte da base original)

| Arquivo                                   | Amostras | Conteúdo |
|-------------------------------------------|:--------:|----------|
| `caracteres_completo_novos_testes.csv`    | 260 (10 por letra) | letras com deslocamento e ruído pontual |
| `caracteres_fontes_novos_testes.csv`      | 258 (3 a 11 por letra) | letras em fontes que não estão em `X.npy` |

- Formato: cabeçalho `p0..p119,letra`; pixels em **-1/+1** (grade 10×12, mesma convenção de `X.npy`).
- Lidos por `carregar_novos_testes_caracteres` em `mlp/dados.py`.
- Usados **só para teste** do modelo final (nunca no treino nem na escolha de hiperparâmetros).
