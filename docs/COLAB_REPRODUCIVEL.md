# Guia Colab para a cópia otimizada

Este é o guia executável da API `graph_clustering_framework`. Antes de usar o Colab,
publique esta cópia em um repositório Git e crie um commit. Não use o commit-base
`a4a87058a6065f953fe0f3bfe5a37353378b4122` para instalar a API nova: ele registra
apenas a versão de origem, anterior às otimizações.

No notebook, defina a URL publicada e o hash completo:

```python
REPOSITORY = "https://github.com/antonioagbbernardo/arthur-interfaces-reorg.git"
COMMIT = "b8f83bb2ac3e0d9d7885af6ef963bb24e472dcb9"
```

Use o notebook [`examples/colab_quickstart.ipynb`](../examples/colab_quickstart.ipynb),
que clona, faz checkout destacado do commit, instala com `pip install -e .`, executa um
benchmark uniforme e registra `pip freeze`.

Os arquivos de autoria do aluno podem ficar no Drive; o framework deve continuar sendo
obtido por Git. Registre no trabalho a URL, os hashes da versão otimizada e da origem, a
licença, os autores, alterações locais e o ambiente Python.
