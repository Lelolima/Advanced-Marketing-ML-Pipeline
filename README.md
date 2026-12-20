# Advanced Marketing ML Pipeline | Laboratório sintético

Treina um classificador de conversão, um regressor e uma segmentação descritiva com **dados inteiramente simulados**. O resultado verifica o fluxo técnico, não prevê conversão, faturamento ou comportamento de clientes reais.

![Fluxo animado: dados sintéticos, treino estratificado e avaliação reservada](docs/synthetic-flow.svg)

<details>
<summary><strong>Executar e explorar o relatório local</strong></summary>
Rode a demonstração rápida abaixo e abra o arquivo relatorio.html informado no terminal. Os painéis expansíveis separam teste reservado, seleção interna e as variáveis da simulação. O SVG é ilustrativo; o HTML é gerado pelas métricas da execução.
</details>

## Executar

Em ambiente virtual com Python 3.11+:

```bash
pip install -r requirements-dev.txt
python enhanced-ml-pipeline.py --quick --samples 300 --output demo-local
```

O diretório de saída deve ainda não existir. Sem informar saída, o script cria um diretório de nome único no local de trabalho. A CLI usa somente SQLite local para métricas MLflow, independentemente da variável de ambiente. Não importa nem registra modelos serializados. A segmentação e o treinamento são CPU local; não há API, dashboard remoto ou uso de credenciais.

## Avaliação e limites

- A semente e a data de referência fixas tornam os dados gerados reproduzíveis.
- A divisão do classificador é estratificada. Corte IQR, escala e categorias são ajustados em cada treino/fold. O SMOTE também fica dentro do fold.
- O regressor não recebe seu próprio alvo. O escore sintético usado para gerar a conversão não entra como variável do classificador.
- O F1 de teste e o MSE usam o conjunto reservado. O F1 da busca interna é informado separadamente, sem tratá-lo como teste independente. Silhouette é descritiva, ajustada na amostra simulada.
- O modo rápido reduz a busca e serve para smoke test. Pontuações não provam qualidade em dados reais. Não há implantação, inferência para novos clientes nem modelo serializado aprovado.

## Verificar

```bash
ruff check .
pytest -q tests
```

O repositório ainda não possui um arquivo de licença.
