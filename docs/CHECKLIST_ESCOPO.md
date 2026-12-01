# Checklist do escopo → onde cada item é atendido

Baseado no escopo da Profa. Raquel Lobosco (Modelagem Computacional).
Marque `[x]` conforme for concluindo **e conferindo a saída** do notebook.

## Objetivos (seção 1)
- [ ] Detectar a região ocupada pela pluma → `03_yolo_treino`
- [ ] Segmentar a forma e estimar atributos (área, largura, altura, orientação, centroide) → `04_sam_atributos`
- [ ] Acompanhar posição e forma em sequências → `05_tracking`
- [ ] Associar observações a coordenadas, horários e variáveis meteorológicas → `01_dados` (UTC, local, azimute), `06_dados_ar`
- [ ] Comparar evolução visual com o vento → `06_dados_ar`
- [ ] Avaliar desempenho e limites em diferentes cenários → `08_avaliacao`

## Perguntas de pesquisa (seção 2): escolher e justificar
- [ ] P1 Detecção em diferentes luz/distância/contraste/fundo → Tabela 1b (3 cenas)
- [ ] P2 Consistência da segmentação com a forma visível → Tabela 2 + revisão das máscaras (+ comparação pontos vs. caixa, opcional)
- [ ] P3 Variação de área, orientação e centroide entre imagens consecutivas → Tabela 3
- [ ] P4 Direção do deslocamento compatível com o vento do local/horário → Tabela 4 (+ qualidade do ar)
- [ ] P5 Super-resolução melhora detecção/segmentação sem introduzir erros? → `07` (opcional)

Perguntas escolhidas pela dupla: **P1, P3 e P4** (P2 de forma leve; P5 se sobrar tempo)

## Dados e metadados (seção 3)
- [ ] Imagens com fonte, data/hora, local, câmera, resolução e condições documentados (`01_dados/metadados.json`)
- [ ] Exemplos de pluma **e** de estruturas parecidas que não são pluma (falsos positivos do Pyro-SDIS; nuvens na cena Palisades)
- [ ] Modelo validado com as imagens do projeto (teste FIgLib, nunca usado no treino)
- [ ] Horários em UTC, fuso original registrado, incerteza da localização registrada

## Divisão dos dados (seção 4)
- [ ] Treino/val/teste definidos **antes** de ajustar o modelo (`02_dataset`)
- [ ] Sem quadros quase idênticos dos dois lados: treino na França, teste na Califórnia, sem câmeras em comum (checagem automática no 02)

## Pré-processamento e super-resolução (seção 5)
- [ ] Originais mantidos sem alteração (`01_dados/frames/`)
- [ ] (07, opcional) Original e versões ampliadas vinculadas pelo mesmo nome; comparação com/sem SR nos mesmos quadros; bicúbica como controle
- [ ] (07, opcional) Inspeção de artefatos

## YOLO (seção 6)
- [ ] Versão do modelo e do código, resolução, épocas, sementes e augmentations registradas (`config.yaml` + `runs.jsonl`)
- [ ] Predições examinadas: acertos, falsos alarmes e plumas perdidas (`03`, seção 6)

## Segmentação (seção 7)
- [ ] Máscaras do SAM revisadas (bordas difusas / baixo contraste), com `fill_ratio` como apoio
- [ ] Atributos extraídos só de máscaras aprovadas (`atributos.csv`)
- [ ] Sem calibração: resultados em pixels ou proporções da imagem

## Análise temporal (seção 8)
- [ ] Associação entre quadros por IoU com interrupção em lacunas longas
- [ ] Períodos sem detecção registrados, sem interpolação (`sem_deteccao.csv`, linha do tempo)
- [ ] Distinção explícita: (i) deslocamento aparente na imagem, (ii) vento do ERA5, (iii) trajetória por modelo físico (não feita)

## ERA5 (seção 9)
- [ ] Produto, variáveis, unidades, nível (10 m e 100 m), resolução, período e método de extração registrados (`06`, seção 1)
- [ ] Horários em UTC; interpolação temporal de u e v; ponto de grade mais próximo da câmera
- [ ] Convenções e sinais de u e v conferidos (testes em `tests/`)
- [ ] Limites discutidos: grade grossa, perspectiva, vento de superfície vs. altura da pluma, associação ≠ causa

## Reprodutibilidade (seção 10)
- [ ] Registro dos experimentos (`runs.jsonl`): dados, split, configuração, métricas, decisões, commit do código
- [ ] Pesos identificados pelo nome da execução (`runs/B_yolo11n_img640_ep30`)
- [ ] Mesmos parâmetros em todas as etapas (`config.yaml`, semente 42)
