# Detecção de incêndio com Random Forest e Cross Validation

## Visão geral
Este projeto constrói um modelo de classificação binária para prever a ocorrência de alarme de incêndio (fire_alarm) a partir de dados de sensores e variáveis ambientais de um sistema IoT. O foco é avaliar o desempenho do modelo de forma robusta usando validação cruzada (KFold) e métricas apropriadas.

## Objetivo
• Prever fire_alarm (0 ou 1) com base nas variáveis disponíveis  
• Validar o modelo com Cross Validation para reduzir viés de uma única divisão treino teste  
• Avaliar desempenho com métricas e matriz de confusão  
• Realizar checagens rápidas para evitar conclusões por acaso (exemplo embaralhar y)

## Dados
Arquivo utilizado no notebook  
• `Cientista de dados M35 - smoke_detection_iot.csv`

A variável alvo é  
• `fire_alarm`

As variáveis explicativas são medidas numéricas de sensores (exemplo temperatura, gases, particulados e outras leituras do dispositivo). No notebook também é feita padronização de nomes de colunas e checagem de valores faltantes.

## Técnicas e decisões
• Modelagem com `RandomForestClassifier`  
• Validação cruzada com `KFold(n_splits=5, shuffle=True, random_state=42)`  
• Avaliação com `cross_val_score` usando  
  • accuracy  
  • f1_macro  
  • recall  
  • average_precision  
• Predições com `cross_val_predict` e geração de matriz de confusão  
• Visualizações com Plotly  
  • boxplots das variáveis  
  • histograma da variável alvo  
  • matriz de correlação  
  • heatmap da matriz de confusão  
• Comparação de desempenho com e sem a variável `cnt`  
• Sanity check embaralhando o vetor y para verificar queda de performance quando o padrão é destruído

## Resultados
Com 5 folds (KFold com embaralhamento) o modelo apresentou desempenho muito alto na base:

• Accuracy média ~ 0.99994  
• F1 macro média ~ 0.99992  
• Recall médio ~ 0.99996  
• Average precision média ~ 1.0

Teste de consistência  
• Ao embaralhar y, o f1_macro médio caiu para ~ 0.473, indicando que o desempenho alto não está vindo de aleatoriedade

Teste de variável  
• Remover `cnt` praticamente não alterou o f1_macro médio (variação mínima), sugerindo que o modelo mantém performance com ou sem essa coluna

## Como executar
### 1) Pré requisitos
• Python 3.10+  
• Jupyter Notebook ou JupyterLab

### 2) Instalação de dependências
Recomendação com ambiente virtual:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux ou macOS
source .venv/bin/activate

pip install pandas numpy scikit-learn plotly matplotlib
