# Uso reproduzível no Google Colab

Não copie módulos manualmente para células do notebook e não altere `sys.path` depois
de instalar o projeto. Trate o repositório como uma dependência externa, fixe a revisão
e registre a origem.

## Instalação recomendada

Em uma célula do Colab:

```python
REPOSITORY = "https://github.com/antonioagbbernardo/arthur-interfaces-reorg.git"
COMMIT = "b8f83bb2ac3e0d9d7885af6ef963bb24e472dcb9"
PROJECT_DIR = "/content/graph-clustering-framework"

import pathlib
import subprocess

if not pathlib.Path(PROJECT_DIR, ".git").exists():
    subprocess.run(["git", "clone", REPOSITORY, PROJECT_DIR], check=True)

subprocess.run(["git", "-C", PROJECT_DIR, "fetch", "--all", "--tags"], check=True)
subprocess.run(["git", "-C", PROJECT_DIR, "checkout", "--detach", COMMIT], check=True)
subprocess.run(["git", "-C", PROJECT_DIR, "rev-parse", "HEAD"], check=True)
```

A revisão de origem usada como base foi
`a4a87058a6065f953fe0f3bfe5a37353378b4122`. Substitua `COMMIT` pelo hash do commit
publicado neste repositório para executar exatamente a versão otimizada.

Instale as dependências e o pacote em modo editável:

```python
subprocess.run(
    ["python", "-m", "pip", "install", "-r", f"{PROJECT_DIR}/requirements-colab.txt"],
    check=True,
)
subprocess.run(["python", "-m", "pip", "install", "-e", PROJECT_DIR], check=True)
```

Confirme e registre o código executado:

```python
from importlib.metadata import version

print("graph-clustering-framework", version("graph-clustering-framework"))
subprocess.run(["git", "-C", PROJECT_DIR, "rev-parse", "HEAD"], check=True)
subprocess.run(["python", "-m", "pip", "freeze"], check=True)
```

## Interface uniforme

Todos os métodos recebem a mesma matriz `X` e retornam `GraphResult`, com o grafo
`igraph`, a matriz esparsa, parâmetros, tipo de peso e tempo de construção.

```python
from sklearn.datasets import make_blobs
from graph_clustering_framework import GraphBuilder, benchmark_graphs

X, y = make_blobs(
    n_samples=300,
    n_features=3,
    centers=5,
    cluster_std=1.1,
    random_state=33,
)

methods = {
    "KNN": GraphBuilder("knn", k=10, metric="euclidean"),
    "Mutual KNN": GraphBuilder("mknn", k=10, metric="euclidean"),
    "MST": GraphBuilder("mst", metric="euclidean"),
    "C-KNN": GraphBuilder("cknn", delta=1.0, k=10, metric="euclidean"),
}

records = benchmark_graphs(X, methods, y=y)
summary = [
    {key: value for key, value in row.items() if key != "labels"}
    for row in records
]
summary
```

O benchmark aplica Fast Greedy a todos os grafos. Pesos que representam distâncias
são convertidos para similaridades antes do agrupamento; usar a distância diretamente
como força de uma aresta inverteria o seu significado.

## Código próprio no Drive

O Drive continua útil para os arquivos escritos pelo aluno:

```python
from google.colab import drive
drive.mount("/content/drive")
```

Depois de instalar esta dependência, mantenha no projeto do aluno a carga e preparação
dos dados, as métricas, a avaliação e a análise dos resultados. Um módulo próprio no
Drive pode ser recarregado durante o desenvolvimento:

```python
import importlib
import utils

importlib.reload(utils)
```

## Código C

Arquivos C independentes também podem permanecer no Drive. O fluxo recomendado é usar
um `Makefile`; para um programa pequeno:

```bash
gcc -Wall -Wextra -pedantic -std=c99 main.c conjunto.c -o programa
./programa
```

O código C deste framework, caso seja adicionado no futuro, deve ser empacotado como
extensão ou compilado pelo sistema de build; alunos não devem copiar seu conteúdo para
o notebook.

## Atribuição acadêmica

Registre no trabalho:

- URL do repositório;
- hash completo do commit;
- data de acesso;
- licença e autores indicados pelo projeto;
- alterações locais feitas sobre o código;
- arquivo de dependências ou saída de `pip freeze`.
