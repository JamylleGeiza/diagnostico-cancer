# Etapa 0: Download da base de dados Breast Cancer Wisconsin (Diagnostic)
# Este script baixa o arquivo do Kaggle e copia para a pasta data/ do projeto.

import os
import shutil
import kagglehub


def baixar_dados():
    # Baixa a base de dados diretamente do Kaggle usando o kagglehub.
    # A funcao retorna o caminho da pasta local onde os arquivos foram salvos.
    caminho_download = kagglehub.dataset_download("uciml/breast-cancer-wisconsin-data")
    print("Caminho dos arquivos baixados:", caminho_download)

    # Monta o caminho completo do arquivo data.csv dentro da pasta baixada.
    arquivo_origem = os.path.join(caminho_download, "data.csv")

    # Define a pasta de destino no nosso projeto e cria a pasta se ela nao existir.
    pasta_destino = "data"
    os.makedirs(pasta_destino, exist_ok=True)

    # Monta o caminho final onde queremos salvar o arquivo no projeto.
    arquivo_destino = os.path.join(pasta_destino, "data.csv")

    # Copia o arquivo data.csv da pasta do kagglehub para data/data.csv.
    shutil.copy(arquivo_origem, arquivo_destino)
    print("Arquivo copiado com sucesso para:", arquivo_destino)


# Executa a funcao apenas quando este arquivo for rodado diretamente.
if __name__ == "__main__":
    baixar_dados()
