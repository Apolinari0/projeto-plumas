# Projeto: detecção e análise de uma pluma de fumaça em vídeo

Trabalho de Modelagem Computacional (UNIFESP, Profa. Raquel Lobosco).

Gravamos com o celular a pluma de uma chaminé. O projeto tem **dois notebooks**:

| Notebook | O que faz | GPU | Tempo |
|:---:|---|---|---|
| [`1_treino_yolo.ipynb`](1_treino_yolo.ipynb)<br><br>[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Apolinari0/projeto-plumas/blob/main/1_treino_yolo.ipynb) | treina o YOLO para achar fumaça com a base pública D-Fire e avalia num teste separado | **sim** (T4) | ~30 min |
| [`2_analise_video.ipynb`](2_analise_video.ipynb)<br><br>[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Apolinari0/projeto-plumas/blob/main/2_analise_video.ipynb) | usa o YOLO no **nosso vídeo**, recorta a pluma com o SAM, mede, analisa no tempo, testa super-resolução e compara com o vento do ERA5 | opcional | ~10 min |

## Como rodar no Colab

1. Abra o **notebook 1** pelo link acima → *Ambiente de execução → Alterar o tipo → T4 GPU* → *Executar tudo*.
   Ele pede para conectar o Google Drive e salva o modelo em `MyDrive/projeto_plumas/`.
2. Abra o **notebook 2**, preencha o **Passo 1** (data, hora, latitude, longitude, direção da câmera) → *Executar tudo*.
   O vídeo (`dados/pluma.mp4`) é baixado automaticamente do GitHub.

## O que cada seção do roteiro usa

| Roteiro | Onde |
|---|---|
| 1. Objetivo / o que é pluma | notebook 2, Passo 1 |
| 2. Perguntas P1 a P5 | notebook 2, Passos 4 a 8 |
| 3. Dados e metadados (UTC, local, incerteza) | notebook 2, Passos 1 e 2 |
| 4. Divisão treino/validação/teste | notebook 1 (D-Fire) + nosso vídeo só como teste |
| 5. Super-resolução | notebook 2, Passo 7 |
| 6. Treino do YOLO | notebook 1 |
| 7. SAM e atributos | notebook 2, Passo 5 |
| 8. Análise temporal e Δc | notebook 2, Passo 6 |
| 9. ERA5 | notebook 2, Passo 8 |
| 10. Reprodutibilidade | `registro_treino.json` e `registro_analise.json` no Drive |

O vídeo está em `dados/pluma.mp4`. A primeira versão do projeto, maior, está na branch `versao-completa`.
