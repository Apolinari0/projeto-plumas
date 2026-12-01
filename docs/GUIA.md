# Guia do trabalho: como executar e como funciona

## Parte 1: passo a passo para executar

### Antes de começar (uma vez)
1. Tenha uma conta Google com cerca de **3 GB livres no Drive** (imagens, dataset de treino e pesos).
2. O repositório `Apolinari0/projeto-plumas` é público, então o Colab clona sem senha.
   Se ele virar **privado**: GitHub → *Settings → Developer settings → Fine-grained tokens* → token só de leitura do repositório →
   no Colab, ícone de chave (Secrets) → nome `GITHUB_TOKEN` → ative "Acesso ao notebook".
3. Nenhuma outra conta é necessária: FIgLib, Hugging Face e Open-Meteo são abertos.

### Abrindo um notebook
No Colab: *Arquivo → Abrir notebook → aba GitHub* → digite `Apolinari0/projeto-plumas` → escolha o notebook.
A primeira célula (**Preparo**) monta o Drive (aceite a permissão), clona o repositório, instala as dependências e lê o `config.yaml`.
**Sempre rode a primeira célula antes das outras.**

### Ordem e tempo estimado

| # | Notebook | GPU? | Tempo aprox. | O que fazer além de rodar |
|---|---|---|---|---|
| 1 | `01_dados` | não | 5 min | Conferir as imagens e, se quiser, ajustar `CONDICOES` |
| 2 | `02_dataset` | não | 5–10 min | Nada (baixa cerca de 550 MB) |
| 3 | `03_yolo_treino` | **sim** | 30–40 min | Olhar acertos e erros e preencher "Observações dos erros" |
| 4 | `04_sam_atributos` | **sim** | 5–10 min | Revisar as máscaras e preencher `REJEITADAS` |
| 5 | `05_tracking` | não | 2 min | Olhar a linha do tempo e as trajetórias |
| 6 | `06_dados_ar` | não | 1 min | Preencher a "Interpretação" |
| 7 | `07_super_resolucao` | sim | 15 min | **Opcional**, só se sobrar tempo |
| 8 | `08_avaliacao` | não | 1 min | Preencher as respostas das perguntas e os limites |

Para ligar a GPU: *Ambiente de execução → Alterar o tipo de ambiente de execução → T4 GPU*. A GPU grátis do Colab tem limite diário,
então rode 03 e 04 no mesmo dia e de uma vez.

### Se der problema
- **Sessão caiu no meio do treino (03):** rode de novo. O treino recomeça, mas o download e o dataset já estão no Drive.
  Se o `best.pt` já existe, ele **não** treina de novo (`RETREINAR = False`).
- **Treino muito lento:** diminua `pyro_sdis.n_train` (ex.: 1500) ou `yolo.epochs` (ex.: 20) no `config.yaml`, faça commit e rode de novo.
- **Detector perdeu quase tudo:** baixe `yolo.conf` (ex.: 0.15) no `config.yaml` e rode 03 a 08 de novo.
- **Erro de import no 07:** é a etapa opcional; pode pular.
- **Quer trocar ou acrescentar sequências:** edite `sequences` no `config.yaml` (lista em
  https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data/index.html, prefira câmeras `-c` (coloridas), de dia, a partir de ago/2022) e rode tudo de novo.

### Para salvar o que mudou
*Editar → Limpar todas as saídas* → *Arquivo → Salvar uma cópia no GitHub* → escolha a branch `main` e escreva uma mensagem curta.
As tabelas e figuras finais (`08_avaliacao/tabelas` e `figuras`) são gravadas dentro do repositório clonado no Colab. Para guardá-las,
baixe pelo painel de arquivos ou copie para o Drive.

---

## Parte 2: como o trabalho funciona

### A ideia em uma frase
Usamos câmeras fixas reais que filmaram o **nascimento** de plumas de incêndio, detectamos e segmentamos a pluma com redes neurais,
medimos como ela muda no tempo e comparamos com o **vento** e a **qualidade do ar** daquele local e horário.

### Por que esses dados
Não tínhamos vídeo próprio. O **FIgLib** (HPWREN/UCSD) resolve três exigências do escopo ao mesmo tempo:
1. **Horário exato em UTC** em cada imagem, no nome do arquivo. É o que permite cruzar com o ERA5 e o CAMS.
2. **Câmera fixa com local e direção conhecidos.** O `sites.js` do HPWREN dá latitude, longitude e **azimute**. Sem o azimute não dá para comparar
   "a pluma foi para a direita na imagem" com "o vento sopra para o sul".
3. **Uma referência de quando a pluma aparece** (`offset_s`). Os quadros antes do surgimento não têm pluma. Assim medimos acertos e falsos alarmes
   **sem anotar nada à mão**, e ainda medimos o **atraso de detecção**.

As 3 sequências foram escolhidas para variar as condições (pergunta P1):

| Sequência | Câmera aponta | Cena | Vento no momento (ERA5) |
|---|---|---|---|
| Palisades (07/01/2025) | Leste (90°) | Pluma média, nuvens grandes no fundo (parecem fumaça) | Forte, de NNE (Santa Ana), lateral à câmera |
| Bridge (09/09/2024) | Leste (90°) | Pluma enorme (pirocúmulo), céu claro | Fraco, de oeste, **ao longo** da visada |
| Scissors (02/11/2025) | Sul (180°) | Pluma pequena e distante, cirros | Fraco, de leste, lateral à câmera |

### Etapa por etapa

**01 — Dados.** Baixa as imagens e monta `frames.csv`: uma linha por quadro com sequência, horário UTC, segundos desde o início, `offset_s` e
`has_plume_ref` (verdadeiro se offset ≥ 0). Monta `metadados.json` com tudo que o escopo pede (fonte, UTC, fuso, local, incerteza, câmera, resolução, azimute, condições).

**02 — Dataset e divisão.** O YOLO precisa aprender o que é fumaça. Treinamos com o **Pyro-SDIS** (França) e testamos no **FIgLib** (Califórnia).
Como são países, câmeras e anos diferentes, **não existe vazamento** entre treino e teste. O escopo proíbe quadros quase iguais dos dois lados,
e aqui isso é impossível por construção. O Pyro-SDIS também traz cerca de 1.600 imagens de "não é fumaça" (nuvem, névoa), que são os exemplos negativos.

**03 — YOLO (detecção).** O YOLO desenha **caixas** onde acha que há fumaça, cada uma com uma confiança (0 a 1). Comparamos duas variantes:
- **A:** detector pronto da Pyronear (*zero-shot*: nunca viu as nossas câmeras);
- **B:** `yolo11n` que **nós** ajustamos (*fine-tuning*: parte de pesos genéricos do COCO e aprende fumaça com o Pyro-SDIS).

Métricas:
- por **caixa** (mAP, precisão, recall) na validação do Pyro-SDIS;
- por **quadro** no teste: *recall* (das imagens com pluma, quantas detectou), *taxa de falso alarme* (das imagens sem pluma, em quantas disparou)
  e **atraso** (quantos minutos depois do surgimento veio a primeira detecção).

**04 — SAM (segmentação).** A caixa é grosseira. O **SAM** (Segment Anything) recebe a caixa como "dica" (*prompt*) e devolve a **máscara**
pixel a pixel da pluma. Na aula usamos o SAM com **pontos** clicados à mão. Aqui a dica é a caixa do YOLO, o que permite processar centenas de quadros
automaticamente. Da máscara saem os **atributos aparentes**: área (px e % da imagem), largura, altura, orientação do eixo principal e centroide.
As máscaras são **revisadas** visualmente antes de usar (exigência do escopo).

> Correção em relação à atividade da aula: passar vários pontos como `points=[[x,y],[x,y],...]` faz o SAM tratar **cada ponto como um objeto**
> (por isso saíram 12 máscaras e só a primeira foi usada). Para um único objeto com vários pontos: `points=[[[x,y],[x,y]]]`, `labels=[[1,0]]`.

**05 — Tracking.** Liga a pluma de um quadro à do quadro seguinte pela sobreposição das caixas (IoU). Depois calcula:
- **Δc**: quanto o centroide andou (px) a cada minuto;
- **Δárea** e **Δorientação**;
- **fluxo óptico**: movimento dos pixels dentro da máscara, que separa "a pluma andou" de "a pluma cresceu".

Quadros com pluma e sem detecção viram **lacunas**, que nunca são interpoladas.

**06 — Dados do ar.** Para cada sequência, no local da câmera e em uma janela de ±6 h:
- **ERA5:** vento a 10 m e 100 m. A direção indica **de onde** o vento vem. Convertemos em componentes **u** (para leste) e **v** (para norte).
- **CAMS:** PM2.5, PM10 e CO, na câmera e num ponto **15 km a favor do vento**, porque a fumaça vai para onde o vento sopra.

A comparação com a imagem usa a **componente lateral** do vento: a projeção na direção "direita da câmera", com
`lateral = u·cos(az) − v·sin(az)`. Se a pluma anda para a direita (Δu > 0) e o vento lateral é positivo, os sinais **concordam**.
Vento ao longo da linha de visada (caso Bridge) não aparece como movimento lateral, e isso é um limite físico da observação, não um erro.

**07 — Super-resolução (opcional).** Simula uma câmera ruim (imagem reduzida 4×) e testa se o Real-ESRGAN recupera a detecção melhor que uma
simples ampliação bicúbica (o **controle**).

**08 — Avaliação.** Junta tudo em 5 tabelas (uma por pergunta) e nas figuras do relatório, e lista os limites.

### Perguntas de pesquisa (sugestão de escolha)
- **P1** detecção em condições diferentes → Tabela 1b (3 cenas diferentes, variantes A e B)
- **P3** variação de área, orientação e centroide → Tabela 3
- **P4** compatibilidade com o vento, mais a qualidade do ar → Tabela 4
- P2 (segmentação) aparece de forma leve na revisão das máscaras. P5 só se fizerem o 07.

### O que dizer quando perguntarem
- *"Por que não anotaram as imagens?"* Porque o FIgLib já fornece o instante de surgimento da pluma, o que dá uma referência por quadro.
  Para caixas, usamos um dataset público já anotado. Isso economiza tempo e evita viés de anotação nossa.
- *"Isso prova que o vento move a pluma?"* Não. Mostra **compatibilidade de direção**. O ERA5 é uma média de ~25 km, a câmera vê só a
  componente lateral e o centroide também muda quando a pluma cresce.
- *"Por que PM2.5 a favor do vento?"* No caso Palisades, o vento offshore leva a fumaça para o mar, e no ponto da câmera (contra o vento) o PM2.5 até cai.
- *"Por que medidas em pixels?"* Sem calibração da câmera (distância até a pluma, parâmetros da lente), pixels não viram metros.

### Divisão sugerida da dupla
- **Pessoa 1:** 01, 02, 03 (dados e detecção) e as seções de método e resultados de detecção do relatório.
- **Pessoa 2:** 04, 05, 06 (segmentação, tracking e ar) e as seções de análise temporal, vento e limites.
- **Juntos:** 08, conclusões e apresentação.
