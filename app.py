# Fase 4: Interface web com Streamlit para previsao de tumor de mama
# IMPORTANTE: Este arquivo NAO treina nenhum modelo.
# Ele apenas carrega o modelo KNN reduzido (8 variaveis), o scaler e a lista
# de colunas que foram salvos pelo treino.py na pasta modelos/.
# Lembrando: o modelo com 8 variaveis e usado apenas aqui na interface para
# facilitar o preenchimento; as metricas oficiais da Fase 3 sao dos modelos
# treinados com todas as 30 variaveis.

import os
import joblib
import pandas as pd
import streamlit as st


def carregar_arquivos_modelo():
    # Define os caminhos dos arquivos salvos pelo treino.py.
    caminho_modelo = os.path.join("modelos", "modelo_knn.joblib")
    caminho_scaler = os.path.join("modelos", "scaler.joblib")
    caminho_colunas = os.path.join("modelos", "colunas.joblib")

    # Verifica se os arquivos existem antes de tentar carregar.
    if (
        not os.path.exists(caminho_modelo)
        or not os.path.exists(caminho_scaler)
        or not os.path.exists(caminho_colunas)
    ):
        st.error(
            "Os arquivos do modelo nao foram encontrados na pasta 'modelos/'. "
            "Execute 'python treino.py' antes de abrir a interface."
        )
        st.stop()

    # Carrega o modelo KNN, o padronizador (StandardScaler) e os nomes das 8 colunas.
    modelo = joblib.load(caminho_modelo)
    scaler = joblib.load(caminho_scaler)
    colunas = joblib.load(caminho_colunas)

    return modelo, scaler, colunas


def preencher_com_exemplo_real(colunas):
    # Le a base original apenas para sortear uma linha real e preencher o formulario.
    caminho_csv = os.path.join("data", "data.csv")
    if not os.path.exists(caminho_csv):
        st.error("Arquivo 'data/data.csv' nao encontrado. Execute 'python baixar_dados.py'.")
        return

    dados = pd.read_csv(caminho_csv)
    exemplo = dados.sample(1).iloc[0]

    # Salva os valores das 8 variaveis do exemplo no session_state do Streamlit
    # para que os campos do formulario sejam preenchidos automaticamente.
    for coluna in colunas:
        st.session_state[coluna] = float(exemplo[coluna])

    # Guarda o diagnostico real do exemplo sorteado apenas para mostrar na tela.
    if exemplo["diagnosis"] == "M":
        st.session_state["exemplo_real_info"] = "Maligno (M)"
    else:
        st.session_state["exemplo_real_info"] = "Benigno (B)"


def traduzir_nome_coluna(coluna):
    caracteristicas = {
        "radius": "Raio",
        "texture": "Textura",
        "perimeter": "Perímetro",
        "area": "Área",
        "smoothness": "Suavidade",
        "compactness": "Compacidade",
        "concavity": "Concavidade",
        "concave points": "Pontos côncavos",
        "symmetry": "Simetria",
        "fractal_dimension": "Dimensão fractal",
    }
    estatisticas = {
        "mean": "média",
        "se": "erro padrão",
        "worst": "maior valor",
    }

    nome, separador, estatistica = coluna.rpartition("_")
    if not separador or nome not in caracteristicas or estatistica not in estatisticas:
        return coluna

    return f"{caracteristicas[nome]} ({estatisticas[estatistica]})"


def main():
    st.title("Classificador de Tumores de Mama")
    st.write(
        "Preencha as 8 variaveis mais importantes selecionadas pela Arvore de Decisao "
        "ou clique no botao abaixo para carregar um exemplo real da base."
    )

    # Aviso obrigatorio na tela.
    st.warning("Projeto acadêmico, não substitui diagnóstico médico.")

    # Carrega o modelo, o scaler e as 8 colunas salvas com joblib.
    modelo, scaler, colunas = carregar_arquivos_modelo()

    # Botao para preencher o formulario com um exemplo real da base.
    # Ele fica ANTES dos campos de entrada para atualizar o session_state
    # antes de o Streamlit desenhar os campos na tela.
    if st.button("Preencher com exemplo real da base"):
        preencher_com_exemplo_real(colunas)

    if "exemplo_real_info" in st.session_state:
        st.info(
            "Exemplo real carregado da base. Diagnostico real deste registro: "
            + st.session_state["exemplo_real_info"]
        )

    st.subheader("Dados do exame (8 variaveis principais)")

    # Inicializa cada campo no session_state caso seja a primeira vez que a pagina abre.
    for coluna in colunas:
        if coluna not in st.session_state:
            st.session_state[coluna] = 0.0

    # Organiza os 8 campos em 2 colunas lado a lado para facilitar a visualizacao.
    col_esquerda, col_direita = st.columns(2)
    valores_digitados = []

    for indice, coluna in enumerate(colunas):
        if indice % 2 == 0:
            valor = col_esquerda.number_input(
                label=traduzir_nome_coluna(coluna),
                key=coluna,
                format="%.4f",
            )
        else:
            valor = col_direita.number_input(
                label=traduzir_nome_coluna(coluna),
                key=coluna,
                format="%.4f",
            )
        valores_digitados.append(valor)

    # Botao principal que faz a previsao usando o modelo carregado.
    if st.button("Prever", type="primary"):
        # Monta uma tabela de 1 linha na mesma ordem de colunas usada no treino.
        entrada_usuario = pd.DataFrame([valores_digitados], columns=colunas)

        # Aplica a mesma padronizacao (transform) aprendida no treino do modelo.
        entrada_padronizada = scaler.transform(entrada_usuario)

        # Faz a previsao da classe (0 = Benigno, 1 = Maligno) e das probabilidades.
        classe_prevista = modelo.predict(entrada_padronizada)[0]
        probabilidades = modelo.predict_proba(entrada_padronizada)[0]

        prob_benigno = probabilidades[0] * 100
        prob_maligno = probabilidades[1] * 100

        st.subheader("Resultado da Previsao")
        if classe_prevista == 1:
            st.error(f"Provável maligno (Probabilidade: {prob_maligno:.1f}%)")
        else:
            st.success(f"Provável benigno (Probabilidade: {prob_benigno:.1f}%)")

        st.write(
            f"Probabilidades estimadas — Benigno: {prob_benigno:.1f}% | "
            f"Maligno: {prob_maligno:.1f}%"
        )


if __name__ == "__main__":
    main()
