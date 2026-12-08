# Diagnóstico de Câncer de Mama (Aprendizagem de Máquina)

Projeto acadêmico de classificação de tumores de mama como **maligno** (`1`) ou **benigno** (`0`) utilizando **KNN** e **Árvore de Decisão** em Python, com interface web em **Streamlit**.

> **Aviso:** Projeto acadêmico, não substitui diagnóstico médico.

## Origem da Base de Dados
- **Dataset:** Breast Cancer Wisconsin (Diagnostic)
- **Fonte:** Kaggle — `uciml/breast-cancer-wisconsin-data` (569 registros, 30 variáveis numéricas e coluna alvo `diagnosis`).

## Estrutura do Projeto
```text
DiagnosticoCancer/
├── data/               # Base baixada (data.csv)
├── modelos/            # Modelo KNN, scaler e colunas salvos com joblib
├── resultados/         # Gráficos gerados no treino (PNG)
├── baixar_dados.py     # Baixa a base do Kaggle para data/data.csv
├── treino.py           # Análise exploratória, treino, métricas e salvamento
├── app.py              # Interface Streamlit (apenas previsão, sem treino)
├── requirements.txt    # Bibliotecas necessárias
└── README.md
```

## Como Instalar
Certifique-se de ter o Python instalado e execute na pasta do projeto:

```bash
pip install -r requirements.txt
```

## Como Executar

1. **Baixar a base de dados:**
```bash
python baixar_dados.py
```

2. **Treinar os modelos, gerar os gráficos e salvar os arquivos em `modelos/`:**
```bash
python treino.py
```

3. **Abrir a interface web com Streamlit:**
```bash
streamlit run app.py
```
