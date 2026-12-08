# Script principal de treino e avaliacao dos modelos
# Fase 1: Analise exploratoria (EDA) e pre-processamento dos dados
# Fase 2: Treinamento e escolha dos modelos (KNN e Arvore de Decisao)
# Fase 3: Metricas de avaliacao, curva ROC e validacao cruzada
# Fase 4 (preparo): Treinamento do modelo reduzido (8 variaveis) e salvamento com joblib

import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)


def carregar_e_explorar_dados(caminho_csv):
    # Carrega o arquivo CSV para uma tabela (DataFrame) do pandas.
    dados = pd.read_csv(caminho_csv)

    print("=== 1. PRIMEIRAS 5 LINHAS DA BASE (head) ===")
    print(dados.head())

    print("\n=== 2. INFORMACOES GERAIS DAS COLUNAS (info) ===")
    dados.info()

    print("\n=== 3. QUANTIDADE DE VALORES NULOS POR COLUNA ===")
    print(dados.isnull().sum())

    print("\n=== 4. QUANTIDADE DE LINHAS DUPLICADAS ===")
    print("Linhas duplicadas:", dados.duplicated().sum())

    print("\n=== 5. CONTAGEM DAS CLASSES (M = Maligno, B = Benigno) ===")
    print(dados["diagnosis"].value_counts())

    return dados


def limpar_dados(dados):
    # Faz uma copia para nao alterar o DataFrame original por acidente.
    dados = dados.copy()

    # A coluna "id" e apenas um codigo identificador e nao ajuda a prever o cancer.
    # A coluna "Unnamed: 32" vem vazia por causa de uma virgula extra no CSV.
    colunas_para_remover = ["id", "Unnamed: 32"]

    for coluna in colunas_para_remover:
        if coluna in dados.columns:
            dados = dados.drop(columns=[coluna])
            print("Coluna removida:", coluna)

    # Converte o diagnostico de texto para numero:
    # M (maligno) = 1 (classe positiva, que queremos detectar)
    # B (benigno) = 0
    dados["diagnosis"] = dados["diagnosis"].map({"M": 1, "B": 0})

    print("\nContagem apos converter diagnosis para numero (0 = Benigno, 1 = Maligno):")
    print(dados["diagnosis"].value_counts())

    return dados


def gerar_graficos_exploratorios(dados):
    # Cria a pasta resultados/ se ela ainda nao existir.
    os.makedirs("resultados", exist_ok=True)

    # --- Grafico 1: Contagem das classes ---
    plt.figure(figsize=(6, 4))
    sns.countplot(
        x="diagnosis",
        hue="diagnosis",
        data=dados,
        palette=["#4C72B0", "#C44E52"],
        legend=False,
    )
    plt.title("Contagem das Classes de Diagnostico")
    plt.xlabel("Diagnostico")
    plt.ylabel("Quantidade de Pacientes")
    plt.xticks([0, 1], ["Benigno (0)", "Maligno (1)"])
    plt.tight_layout()
    plt.savefig("resultados/contagem_classes.png", dpi=150)
    plt.close()
    print("\nGrafico salvo em: resultados/contagem_classes.png")

    # --- Grafico 2: Mapa de calor de correlacao ---
    # Calcula a correlacao entre todas as variaveis numericas e o diagnostico.
    correlacao = dados.corr()

    plt.figure(figsize=(16, 12))
    sns.heatmap(correlacao, cmap="coolwarm", center=0, linewidths=0.2)
    plt.title("Mapa de Calor de Correlacao das Variaveis")
    plt.tight_layout()
    plt.savefig("resultados/mapa_correlacao.png", dpi=150)
    plt.close()
    print("Grafico salvo em: resultados/mapa_correlacao.png")


def preparar_treino_e_teste(dados):
    # Separa as 30 variaveis de entrada (X) da variavel alvo (y).
    X = dados.drop(columns=["diagnosis"])
    y = dados["diagnosis"]

    # Divide a base em 80% para treino e 20% para teste.
    # stratify=y garante que treino e teste tenham a mesma proporcao de malignos e benignos.
    # random_state=42 fixa a divisao para o resultado ser sempre reproduzivel.
    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    print("\n=== DIVISAO TREINO E TESTE (80/20) ===")
    print("Tamanho de X_treino:", X_treino.shape)
    print("Tamanho de X_teste:", X_teste.shape)
    print("Distribuicao de y_treino:\n", y_treino.value_counts())
    print("Distribuicao de y_teste:\n", y_teste.value_counts())

    # Padronizacao com StandardScaler (media 0 e desvio padrao 1).
    # IMPORTANTE: fazemos o fit APENAS no X_treino para o modelo nao "espiar"
    # informacoes do conjunto de teste (evita vazamento de dados / data leakage).
    scaler = StandardScaler()
    scaler.fit(X_treino)

    # Aplica a mesma transformacao (usando a media e o desvio do treino) no treino e no teste.
    X_treino_padronizado = scaler.transform(X_treino)
    X_teste_padronizado = scaler.transform(X_teste)

    print("\nPadronizacao concluida com sucesso!")

    return (
        X_treino,
        X_teste,
        y_treino,
        y_teste,
        X_treino_padronizado,
        X_teste_padronizado,
        scaler,
    )


def treinar_e_escolher_knn(
    X_treino_padronizado,
    X_teste_padronizado,
    y_treino,
    y_teste,
):
    print("\n=== FASE 2A: TESTANDO COMBINACOES DE KNN ===")

    # O KNN calcula distancias entre os pontos (pacientes).
    # Por isso, usamos os dados PADRONIZADOS para nenhuma variavel dominar o calculo.
    valores_k = [3, 5, 7]
    metricas_distancia = ["euclidean", "manhattan"]

    resultados_knn = []
    melhor_knn = None
    melhor_k = None
    melhor_metrica = None
    melhor_acuracia_teste = -1.0

    for k in valores_k:
        for metrica in metricas_distancia:
            # Cria e treina o modelo KNN com a combinacao atual de K e distancia.
            modelo_knn = KNeighborsClassifier(n_neighbors=k, metric=metrica)
            modelo_knn.fit(X_treino_padronizado, y_treino)

            # Faz previsoes no treino e no teste para comparar o desempenho.
            previsoes_treino = modelo_knn.predict(X_treino_padronizado)
            previsoes_teste = modelo_knn.predict(X_teste_padronizado)

            acuracia_treino = accuracy_score(y_treino, previsoes_treino)
            acuracia_teste = accuracy_score(y_teste, previsoes_teste)

            resultados_knn.append(
                {
                    "K": k,
                    "Distancia": metrica,
                    "Acuracia_Treino": round(acuracia_treino, 4),
                    "Acuracia_Teste": round(acuracia_teste, 4),
                }
            )

            # Guarda a combinacao com maior acuracia no conjunto de teste.
            if acuracia_teste > melhor_acuracia_teste:
                melhor_acuracia_teste = acuracia_teste
                melhor_knn = modelo_knn
                melhor_k = k
                melhor_metrica = metrica

    # Mostra a tabela comparativa das 6 combinacoes testadas.
    tabela_knn = pd.DataFrame(resultados_knn)
    print(tabela_knn.to_string(index=False))
    print(
        f"\nMelhor KNN escolhido: K = {melhor_k}, distancia = {melhor_metrica} "
        f"(Acuracia no teste = {melhor_acuracia_teste:.4f})"
    )

    return melhor_knn, melhor_k, melhor_metrica


def treinar_e_escolher_arvore(X_treino, X_teste, y_treino, y_teste):
    print("\n=== FASE 2B: TESTANDO PROFUNDIDADES DA ARVORE DE DECISAO ===")

    # A Arvore de Decisao NAO precisa de dados padronizados.
    # Por que? Porque ela funciona criando regras de corte em uma variavel de cada vez
    # (por exemplo: "radius_worst <= 16.8"), sem calcular distancias entre pontos.
    # Usar os dados originais tambem facilita ler os valores reais no grafico da arvore.
    profundidades = [2, 3, 5, 7, 10, None]

    resultados_arvore = []
    rotulos_profundidade = []
    acuracias_treino = []
    acuracias_teste = []

    melhor_arvore = None
    melhor_profundidade = None
    melhor_acuracia_teste = -1.0

    for profundidade in profundidades:
        # random_state=42 garante que a arvore gerada seja sempre a mesma.
        modelo_arvore = DecisionTreeClassifier(
            max_depth=profundidade,
            random_state=42,
        )
        modelo_arvore.fit(X_treino, y_treino)

        previsoes_treino = modelo_arvore.predict(X_treino)
        previsoes_teste = modelo_arvore.predict(X_teste)

        acuracia_treino = accuracy_score(y_treino, previsoes_treino)
        acuracia_teste = accuracy_score(y_teste, previsoes_teste)

        if profundidade is None:
            rotulo = "None"
        else:
            rotulo = str(profundidade)
        rotulos_profundidade.append(rotulo)
        acuracias_treino.append(acuracia_treino)
        acuracias_teste.append(acuracia_teste)

        resultados_arvore.append(
            {
                "max_depth": rotulo,
                "Acuracia_Treino": round(acuracia_treino, 4),
                "Acuracia_Teste": round(acuracia_teste, 4),
            }
        )

        # Usar ">" estrito faz com que, em caso de empate na acuracia de teste,
        # fique escolhida a arvore mais rasa (mais simples e com menor risco de overfitting).
        if acuracia_teste > melhor_acuracia_teste:
            melhor_acuracia_teste = acuracia_teste
            melhor_arvore = modelo_arvore
            melhor_profundidade = profundidade

    tabela_arvore = pd.DataFrame(resultados_arvore)
    print(tabela_arvore.to_string(index=False))
    print(
        f"\nMelhor Arvore escolhida: max_depth = {melhor_profundidade} "
        f"(Acuracia no teste = {melhor_acuracia_teste:.4f})"
    )

    # --- Grafico de Acuracia de Treino x Teste por profundidade (Overfitting) ---
    # Quando a arvore fica muito profunda, a acuracia no treino chega perto de 100%,
    # mas no teste pode cair ou estagnar: isso ilustra o overfitting.
    os.makedirs("resultados", exist_ok=True)
    posicoes_x = list(range(len(rotulos_profundidade)))

    plt.figure(figsize=(8, 5))
    plt.plot(
        posicoes_x,
        acuracias_treino,
        marker="o",
        label="Acuracia no Treino",
        color="#4C72B0",
    )
    plt.plot(
        posicoes_x,
        acuracias_teste,
        marker="o",
        label="Acuracia no Teste",
        color="#C44E52",
    )
    plt.xticks(posicoes_x, rotulos_profundidade)
    plt.title("Arvore de Decisao: Acuracia de Treino x Teste por Profundidade")
    plt.xlabel("Profundidade Maxima (max_depth)")
    plt.ylabel("Acuracia")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig("resultados/arvore_overfitting.png", dpi=150)
    plt.close()
    print("Grafico salvo em: resultados/arvore_overfitting.png")

    # --- Imagem da Arvore de Decisao escolhida ---
    # Limitamos max_depth=3 na exibicao para a imagem ficar legivel.
    plt.figure(figsize=(20, 10))
    plot_tree(
        melhor_arvore,
        max_depth=3,
        feature_names=list(X_treino.columns),
        class_names=["Benigno", "Maligno"],
        filled=True,
        rounded=True,
        fontsize=10,
    )
    plt.title(f"Arvore de Decisao Escolhida (max_depth={melhor_profundidade}, exibindo ate nivel 3)")
    plt.tight_layout()
    plt.savefig("resultados/arvore_decisao.png", dpi=150)
    plt.close()
    print("Imagem da arvore salva em: resultados/arvore_decisao.png")

    return melhor_arvore, melhor_profundidade


def avaliar_modelo(nome_modelo, modelo, X_avaliacao, y_teste, caminho_matriz):
    # Faz a previsao da classe (0 = Benigno, 1 = Maligno).
    previsoes = modelo.predict(X_avaliacao)

    # Pega a probabilidade prevista para a classe 1 (Maligno).
    # O predict_proba retorna duas colunas: coluna 0 (Benigno) e coluna 1 (Maligno).
    probabilidades_maligno = modelo.predict_proba(X_avaliacao)[:, 1]

    # Calcula as principais metricas de classificacao considerando Maligno (1) como classe positiva.
    acuracia = accuracy_score(y_teste, previsoes)
    precisao = precision_score(y_teste, previsoes, pos_label=1)
    recall = recall_score(y_teste, previsoes, pos_label=1)
    f1 = f1_score(y_teste, previsoes, pos_label=1)
    auc_roc = roc_auc_score(y_teste, probabilidades_maligno)

    # Gera e salva a imagem da matriz de confusao.
    matriz = confusion_matrix(y_teste, previsoes)
    os.makedirs("resultados", exist_ok=True)

    plt.figure(figsize=(5, 4))
    sns.heatmap(
        matriz,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Benigno (0)", "Maligno (1)"],
        yticklabels=["Benigno (0)", "Maligno (1)"],
    )
    plt.title(f"Matriz de Confusao - {nome_modelo}")
    plt.xlabel("Valor Previsto")
    plt.ylabel("Valor Real")
    plt.tight_layout()
    plt.savefig(caminho_matriz, dpi=150)
    plt.close()
    print(f"Matriz de confusao salva em: {caminho_matriz}")

    metricas = {
        "Modelo": nome_modelo,
        "Acuracia": round(acuracia, 4),
        "Precisao": round(precisao, 4),
        "Recall": round(recall, 4),
        "F1": round(f1, 4),
        "AUC_ROC": round(auc_roc, 4),
    }

    return metricas, probabilidades_maligno, auc_roc


def salvar_curva_roc_comparativa(
    y_teste,
    prob_knn,
    auc_knn,
    prob_arvore,
    auc_arvore,
):
    # Calcula a taxa de falsos positivos (fpr) e verdadeiros positivos (tpr)
    # para varios limiares de probabilidade.
    fpr_knn, tpr_knn, _ = roc_curve(y_teste, prob_knn)
    fpr_arvore, tpr_arvore, _ = roc_curve(y_teste, prob_arvore)

    os.makedirs("resultados", exist_ok=True)

    plt.figure(figsize=(7, 5))
    plt.plot(
        fpr_knn,
        tpr_knn,
        label=f"KNN (AUC = {auc_knn:.4f})",
        color="#4C72B0",
        linewidth=2,
    )
    plt.plot(
        fpr_arvore,
        tpr_arvore,
        label=f"Arvore de Decisao (AUC = {auc_arvore:.4f})",
        color="#C44E52",
        linewidth=2,
    )
    # Linha diagonal tracejada representa um classificador aleatorio (AUC = 0.50).
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Aleatorio (AUC = 0.50)")

    plt.title("Curva ROC Comparativa - KNN x Arvore de Decisao")
    plt.xlabel("Taxa de Falsos Positivos (FPR)")
    plt.ylabel("Taxa de Verdadeiros Positivos (TPR / Recall)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("resultados/curva_roc_comparativa.png", dpi=150)
    plt.close()
    print("Curva ROC comparativa salva em: resultados/curva_roc_comparativa.png")


def executar_validacao_cruzada(dados, melhor_k, melhor_metrica, melhor_profundidade):
    print("\n=== FASE 3B: VALIDACAO CRUZADA (5 FOLDS) ===")
    # Como a base e pequena (569 pacientes), avaliar em apenas uma divisao 80/20
    # pode depender da sorte de quais exemplos cairam no teste.
    # Na validacao cruzada de 5 folds, dividimos a base em 5 partes:
    # cada parte vira teste uma vez, e calculamos a media e o desvio padrao.

    X = dados.drop(columns=["diagnosis"])
    y = dados["diagnosis"]

    kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    acuracias_knn = []
    acuracias_arvore = []

    for indice_treino, indice_validacao in kfold.split(X, y):
        X_fold_treino = X.iloc[indice_treino]
        X_fold_val = X.iloc[indice_validacao]
        y_fold_treino = y.iloc[indice_treino]
        y_fold_val = y.iloc[indice_validacao]

        # Para o KNN, fazemos o fit do StandardScaler APENAS no treino de cada fold
        # (sem usar Pipeline, para deixar cada etapa clara e sem vazamento de dados).
        scaler_fold = StandardScaler()
        scaler_fold.fit(X_fold_treino)
        X_fold_treino_pad = scaler_fold.transform(X_fold_treino)
        X_fold_val_pad = scaler_fold.transform(X_fold_val)

        knn_fold = KNeighborsClassifier(n_neighbors=melhor_k, metric=melhor_metrica)
        knn_fold.fit(X_fold_treino_pad, y_fold_treino)
        prev_knn = knn_fold.predict(X_fold_val_pad)
        acuracias_knn.append(accuracy_score(y_fold_val, prev_knn))

        # Para a Arvore de Decisao, usamos os dados originais (sem padronizar).
        arvore_fold = DecisionTreeClassifier(
            max_depth=melhor_profundidade,
            random_state=42,
        )
        arvore_fold.fit(X_fold_treino, y_fold_treino)
        prev_arvore = arvore_fold.predict(X_fold_val)
        acuracias_arvore.append(accuracy_score(y_fold_val, prev_arvore))

    serie_knn = pd.Series(acuracias_knn)
    serie_arvore = pd.Series(acuracias_arvore)

    print(
        f"KNN (K={melhor_k}, {melhor_metrica}) - "
        f"Media da Acuracia: {serie_knn.mean():.4f} | Desvio Padrao: {serie_knn.std():.4f}"
    )
    print(
        f"Arvore (max_depth={melhor_profundidade}) - "
        f"Media da Acuracia: {serie_arvore.mean():.4f} | Desvio Padrao: {serie_arvore.std():.4f}"
    )


def treinar_e_salvar_modelo_interface(
    melhor_arvore,
    X_treino,
    X_teste,
    y_treino,
    y_teste,
    melhor_k,
    melhor_metrica,
):
    print("\n=== FASE 4: PREPARANDO E SALVANDO MODELO PARA A INTERFACE ===")
    # IMPORTANTE:
    # Todas as metricas oficiais apresentadas na Fase 3 foram calculadas usando
    # os modelos completos com todas as 30 variaveis.
    # Aqui, treinamos um modelo KNN reduzido com apenas as 8 variaveis mais
    # importantes APENAS para a interface Streamlit, para o usuario nao precisar
    # preencher 30 campos no formulario.

    # Pega a importancia de cada uma das 30 variaveis segundo a Arvore de Decisao.
    importancias = pd.Series(
        melhor_arvore.feature_importances_,
        index=X_treino.columns,
    )
    importancias_ordenadas = importancias.sort_values(ascending=False)

    # Seleciona os nomes das 8 variaveis mais importantes.
    colunas_top_8 = list(importancias_ordenadas.head(8).index)

    print("8 variaveis mais importantes escolhidas pela Arvore de Decisao:")
    for coluna in colunas_top_8:
        print(f"  - {coluna}: importancia = {importancias_ordenadas[coluna]:.4f}")

    # Filtra treino e teste para manter apenas essas 8 colunas.
    X_treino_8 = X_treino[colunas_top_8]
    X_teste_8 = X_teste[colunas_top_8]

    # Cria um novo StandardScaler so para essas 8 variaveis (fit apenas no treino).
    scaler_interface = StandardScaler()
    scaler_interface.fit(X_treino_8)

    X_treino_8_pad = scaler_interface.transform(X_treino_8)
    X_teste_8_pad = scaler_interface.transform(X_teste_8)

    # Treina o KNN escolhido na Fase 2 usando apenas as 8 variaveis padronizadas.
    modelo_interface = KNeighborsClassifier(
        n_neighbors=melhor_k,
        metric=melhor_metrica,
    )
    modelo_interface.fit(X_treino_8_pad, y_treino)

    # Mostra a acuracia desse modelo reduzido apenas para conferencia.
    previsoes_8 = modelo_interface.predict(X_teste_8_pad)
    acuracia_8 = accuracy_score(y_teste, previsoes_8)
    print(f"Acuracia no teste do modelo reduzido (8 variaveis): {acuracia_8:.4f}")

    # Salva o modelo, o scaler e a lista das 8 colunas na pasta modelos/ usando joblib.
    os.makedirs("modelos", exist_ok=True)
    joblib.dump(modelo_interface, os.path.join("modelos", "modelo_knn.joblib"))
    joblib.dump(scaler_interface, os.path.join("modelos", "scaler.joblib"))
    joblib.dump(colunas_top_8, os.path.join("modelos", "colunas.joblib"))

    print("Arquivos salvos em modelos/: modelo_knn.joblib, scaler.joblib e colunas.joblib")


def imprimir_interpretacao():
    print("\n=== INTERPRETACAO DAS METRICAS ===")
    print(
        "Neste problema medico, o RECALL da classe maligno (classe 1) e a metrica "
        "mais importante.\n"
        "Isso acontece porque um FALSO NEGATIVO (classificar um tumor maligno como "
        "benigno) e o erro mais grave: o paciente deixaria de receber o tratamento "
        "necessario para um cancer real.\n"
        "Quanto maior o recall, menos casos malignos passam despercebidos pelo modelo."
    )


def main():
    # --- FASE 1: Analise exploratoria e pre-processamento ---
    caminho_csv = os.path.join("data", "data.csv")

    dados = carregar_e_explorar_dados(caminho_csv)
    dados = limpar_dados(dados)
    gerar_graficos_exploratorios(dados)

    (
        X_treino,
        X_teste,
        y_treino,
        y_teste,
        X_treino_padronizado,
        X_teste_padronizado,
        scaler,
    ) = preparar_treino_e_teste(dados)

    # --- FASE 2: Treinamento e escolha dos modelos ---
    melhor_knn, melhor_k, melhor_metrica = treinar_e_escolher_knn(
        X_treino_padronizado,
        X_teste_padronizado,
        y_treino,
        y_teste,
    )

    melhor_arvore, melhor_profundidade = treinar_e_escolher_arvore(
        X_treino,
        X_teste,
        y_treino,
        y_teste,
    )

    # --- FASE 3: Metricas, curva ROC e validacao cruzada ---
    print("\n=== FASE 3A: METRICAS NO CONJUNTO DE TESTE (30 VARIAVEIS) ===")
    metricas_knn, prob_knn, auc_knn = avaliar_modelo(
        f"KNN (K={melhor_k}, {melhor_metrica})",
        melhor_knn,
        X_teste_padronizado,
        y_teste,
        "resultados/matriz_confusao_knn.png",
    )

    metricas_arvore, prob_arvore, auc_arvore = avaliar_modelo(
        f"Arvore de Decisao (max_depth={melhor_profundidade})",
        melhor_arvore,
        X_teste,
        y_teste,
        "resultados/matriz_confusao_arvore.png",
    )

    tabela_comparativa = pd.DataFrame([metricas_knn, metricas_arvore])
    print("\nTabela Comparativa de Metricas (Conjunto de Teste):")
    print(tabela_comparativa.to_string(index=False))

    salvar_curva_roc_comparativa(
        y_teste,
        prob_knn,
        auc_knn,
        prob_arvore,
        auc_arvore,
    )

    executar_validacao_cruzada(
        dados,
        melhor_k,
        melhor_metrica,
        melhor_profundidade,
    )

    # --- FASE 4 (preparo): Modelo reduzido (8 variaveis) salvo para a interface ---
    treinar_e_salvar_modelo_interface(
        melhor_arvore,
        X_treino,
        X_teste,
        y_treino,
        y_teste,
        melhor_k,
        melhor_metrica,
    )

    imprimir_interpretacao()

    print("\nTreino e salvamento finalizados com sucesso!")


if __name__ == "__main__":
    main()
