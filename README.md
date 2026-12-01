# Detecção e análise de plumas de fumaça em imagens

Projeto final de Modelagem Computacional (UNIFESP, Profa. Raquel Lobosco).

**Pergunta central:** dá para detectar uma pluma de fumaça em imagens de câmera, medir a forma dela ao longo do tempo e
verificar se o movimento é compatível com o vento e com a qualidade do ar da região?

```
imagens (FIgLib) ─► YOLO (onde está) ─► SAM (forma exata) ─► atributos ─► tracking (como muda)
                                                                                │
                              vento ERA5 + qualidade do ar CAMS (Open-Meteo) ◄──┘ comparação
```

O código fica no GitHub, a execução no **Google Colab** e os dados e pesos no **Google Drive**.
Nenhuma etapa exige criar conta em serviço externo.

## Dados (todos públicos)

| Papel | Fonte | O que tem |
|---|---|---|
| **Teste** | [HPWREN FIgLib](https://hpwren.ucsd.edu/FIgLib/) (UC San Diego) | Câmeras fixas na Califórnia, 1 imagem/min, 40 min antes e 40 min depois do surgimento de uma pluma. O nome do arquivo traz o horário UTC e o *offset* em relação ao surgimento. |
| **Treino** | [Pyro-SDIS](https://huggingface.co/datasets/pyronear/pyro-sdis) (Pyronear, França, Apache-2.0) | Cerca de 12 mil imagens de câmeras de incêndio com caixas de fumaça no formato YOLO, incluindo falsos positivos (nuvem, névoa). |
| **Detector pronto** | [Pyronear YOLO11s](https://huggingface.co/pyronear/yolo11s_rapid-raccoon_v8.1.0) | Linha de base (variante A). |
| **Vento** | ERA5 via [Open-Meteo](https://open-meteo.com/) | Vento a 10 m e 100 m, temperatura e umidade, por hora. |
| **Qualidade do ar** | CAMS via Open-Meteo | PM2.5, PM10 e CO, por hora (a partir de ago/2022). |

Crédito obrigatório nas figuras: *"Imagens: HPWREN, https://hpwren.ucsd.edu/"*.

## Estrutura

```
config.yaml              parâmetros, sementes, sequências (único lugar para ajustar)
src/plumas/              código compartilhado e testado
  sources.py               FIgLib: download, horário UTC, metadados das câmeras
  air.py                   Open-Meteo: ERA5 e qualidade do ar
  wind.py                  convenções de vento (u, v, direção, componente lateral)
  features.py              atributos da máscara (área, centroide, orientação...)
  tracking.py              associação entre quadros e lacunas
  evaluation.py            métricas por quadro e atraso de detecção
  split.py, video.py       divisão por grupo; extração de quadros de vídeo próprio (opcional)
tests/                   testes (python -m pytest -q tests)
01_dados/                baixa as sequências e registra metadados                CPU
02_dataset/              monta o dataset de treino (Pyro-SDIS) e a divisão        CPU
03_yolo_treino/          YOLO: variante A (pronta) e B (treinada), avaliação      GPU
04_sam_atributos/        SAM com a caixa do YOLO -> máscara -> atributos          GPU
05_tracking/             trilhas, deslocamento aparente, fluxo óptico            CPU
06_dados_ar/             vento ERA5 + qualidade do ar e comparação               CPU
07_super_resolucao/      (OPCIONAL) Real-ESRGAN vs. bicúbica                     GPU
08_avaliacao/            tabelas, figuras e limites para o relatório             CPU
docs/                    guia do trabalho e checklist do escopo
```

## Como executar

Veja o passo a passo completo em **[docs/GUIA.md](docs/GUIA.md)**. Em resumo:

1. No Colab: *Arquivo → Abrir notebook → GitHub* → `Apolinari0/projeto-plumas` → `01_dados/01_dados.ipynb`.
2. Se o repositório for privado, crie o secret `GITHUB_TOKEN` no Colab (ícone de chave). Veja o guia.
3. Rode os notebooks **em ordem**: `01 → 02 → 03 → 04 → 05 → 06 → 08` (o `07` é opcional).
   Para 03, 04 e 07 ative a GPU: *Ambiente de execução → Alterar o tipo → T4 GPU*.
4. Cada notebook diz o que **lê** e o que **grava**. Tudo vai para `MyDrive/projeto_plumas/<etapa>/`.

## Trabalho em dupla

- Cada pessoa mexe em **notebooks diferentes** para evitar conflito de merge em `.ipynb`.
- Antes de salvar no GitHub: *Editar → Limpar todas as saídas*.
- Salvar do Colab: *Arquivo → Salvar uma cópia no GitHub*.
- Cada etapa grava uma linha em `runs.jsonl` no Drive (data, commit, parâmetros, decisões).

## Testes

```bash
pip install -r requirements.txt pytest
python -m pytest -q tests
```

## Cuidados metodológicos

- Medidas na imagem são **aparentes** (pixels ou proporções); sem calibração da câmera não há metros nem m/s.
- Deslocamento aparente, vento do ERA5 e trajetória prevista por modelo físico são coisas **diferentes**.
- Compatibilidade entre direção na imagem e vento é evidência de associação possível, não de causa.
- ERA5 (~25 km) e CAMS (~45 km) têm grade grossa e não descrevem o microambiente local.
- Treino e teste vêm de países e câmeras diferentes: não há quadros parecidos dos dois lados.
