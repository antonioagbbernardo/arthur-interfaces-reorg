# Avaliação técnica e otimizações

Revisão de origem avaliada:
`a4a87058a6065f953fe0f3bfe5a37353378b4122`.

## Diagnóstico

1. O projeto tinha `setup.py`, porém o README mandava instalar e depois inserir
   `/content/.../src` em `sys.path`. Isso contorna o pacote instalado, dificulta saber
   qual código foi importado e torna o experimento menos reproduzível.
2. O entry point `example_script=src.example:main` referia-se a um módulo inexistente.
3. Dependências de visualização e análise eram instaladas mesmo quando o usuário queria
   apenas construir grafos.
4. Os construtores chamavam `W.todense()` para criar um grafo igraph. Para `n` amostras,
   isso reserva memória proporcional a `n²`, ainda que o grafo tenha poucas arestas.
5. `MST(X, metric)` calculava a métrica pedida, descartava o resultado e chamava
   `mst_graph(X, 'euclidean')`; portanto `metric='cosine'` não tinha efeito.
6. A avaliação Fast Greedy usava distâncias como pesos. Nesse algoritmo, peso maior
   significa ligação mais forte, enquanto em uma distância valor maior significa pontos
   menos semelhantes.
7. O arquivo de avaliação executava experimentos e gráficos durante a importação e
   dependia de nomes não importados explicitamente.
8. Não havia testes automatizados, notebook mínimo nem registro da revisão de origem.

## Alterações implementadas

- Metadados modernos em `pyproject.toml`, sem o comando inexistente.
- Dependências centrais separadas das opções de visualização e análise.
- Namespace estável `graph_clustering_framework`; os pacotes legados continuam
  incluídos para compatibilidade.
- API `GraphBuilder`/`build_graph`, com resultado uniforme em `GraphResult`.
- Registro inicial para KNN, Mutual KNN, MST, Epsilon, C-KNN e aproximação B-matching.
- Conversão direta de CSR para lista de arestas igraph, sem matriz densa intermediária.
- MST ponderada por distância e respeito à métrica solicitada na API nova.
- Validação explícita de dados, métricas e hiperparâmetros.
- Benchmark comum com tempo, tamanho, componentes, comunidades, NMI e ARI.
- Conversão de distância em similaridade `1 / (1 + distância)` antes do Fast Greedy.
- Guia e notebook Colab com repositório, commit e ambiente registrados.
- Testes de contrato, validação, métrica e benchmark.

## Limites ainda conhecidos

- Os módulos dentro de `clustering` foram preservados como camada legada e ainda podem
  conter implementações densas. Novos experimentos devem importar
  `graph_clustering_framework`.
- RMST, S-KNN e GBLP ainda não entraram no registro otimizado. Antes de comparar esses
  métodos, suas saídas e semântica de pesos devem receber o mesmo tratamento.
- O "B-matching" existente e sua versão nova são heurísticas locais; não resolvem o
  problema global de b-matching ótimo. O nome foi mantido por compatibilidade conceitual.
- Fixar apenas o commit não congela bibliotecas externas. Para reprodução estrita,
  arquive também `pip freeze` ou uma imagem de ambiente.
