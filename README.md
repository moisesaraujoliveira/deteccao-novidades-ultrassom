# Detecção de Novidades para Inspeção Não Destrutiva por Ultrassom

Implementação de referência dos métodos da tese de doutorado *"Detecção de Novidades para Inspeção Não Destrutiva por Ultrassom"* (PPGEE/UFBA).

O objetivo é sinalizar sinais ultrassônicos (A-scans) cujo comportamento diverge do padrão de normalidade, **treinando apenas com sinais sem defeito**. Nenhuma amostra defeituosa é usada no ajuste de qualquer etapa.

## Visão geral

```
.txt LabVIEW ──► fs lido do Delta_X
     │
     ▼
normalização component-wise (μ, σ por instante — só normais de treino)
     │
     ▼
filtragem DWT (db3, 3 níveis, limiar universal de Donoho–Johnstone)
     │
     ▼
características: FFT/Hann na banda de interesse · envoltória de Hilbert ·
                estatísticas de ordem superior · energias de pacotes wavelet
     │
     ▼
padronização + PCA (95 % da variância) + resíduo de reconstrução
     │
     ▼
detectores: K-means · SVDD · VNN (proposto) · LOF · Fuzzy
     │
     ▼
ensemble: escores calibrados ─► fusão ─► validação temporal (LSTM)
     │
     ▼
limiar = percentil 95 dos escores normais de treino (FAR nominal de 5 %)
```

| Módulo | Conteúdo | Tese |
|---|---|---|
| `ndt_novelty/io_labview.py` | leitura dos `.txt`, `fs = 1/Delta_X`, carga por pastas de classe | Cap. 4 |
| `ndt_novelty/preprocessing.py` | normalização component-wise, DWT com limiar universal | Cap. 2 e 4 |
| `ndt_novelty/features.py` | FFT/Hann, envoltória de Hilbert, EOS, pacotes wavelet, PCA | Cap. 2 e 4 |
| `ndt_novelty/detectors/kmeans.py` | distância ao centróide; K pelo cotovelo; k-means++ com 50 inicializações | Cap. 3 |
| `ndt_novelty/detectors/svdd.py` | SVDD com núcleo RBF (dual resolvido via equivalência com a OC-SVM) | Cap. 3 |
| `ndt_novelty/detectors/vnn.py` | **VNN** — vizinhança variável com critério de parada δ | Cap. 3 e 4 |
| `ndt_novelty/detectors/lof.py` | LOF (base conceitual do VNN) | Cap. 3 |
| `ndt_novelty/detectors/fuzzy.py` | fusão linguística em 5 termos, defuzzificação por centróide | Cap. 3 |
| `ndt_novelty/ensemble.py`, `temporal.py` | ensemble com validação temporal LSTM | Cap. 4 |
| `ndt_novelty/evaluation.py` | CV estratificada 10 folds, ROC/AUC, Wilcoxon, Jaccard, regiões temporais | Cap. 4 |

Detalhes de cada decisão de implementação estão em [`docs/metodologia.md`](docs/metodologia.md).

## Instalação

```bash
git clone https://github.com/<usuario>/deteccao-novidades-ultrassom.git
cd deteccao-novidades-ultrassom
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

O PyTorch só é necessário para o validador LSTM. Sem ele, use `"validador": "media_movel"` no ensemble. Para instalar a versão CPU:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Organização dos dados

Os dados experimentais **não** fazem parte do repositório. A estrutura esperada é uma pasta por classe, com um `.txt` por A-scan:

```
dados/
├── exp1/                 # TOFD em junta soldada
│   ├── SD/   sinal_000.txt ...
│   ├── FF/
│   ├── FPTC/
│   ├── IC/
│   └── PO/
└── exp2/                 # pulso-eco por imersão em pá de aerogerador
    ├── SEM_DEFEITO/
    ├── DEFEITO1/
    ├── DEFEITO2/
    └── DEFEITO3/
```

- A **taxa de amostragem é lida do campo `Delta_X`** de cada arquivo. Se faltar, o carregamento falha (não há valor fixo no código). Arquivos com taxas diferentes no mesmo conjunto também geram erro — separe-os por configuração de aquisição.
- Os arquivos são ordenados em ordem natural (`sinal_2` antes de `sinal_10`). Essa ordem é tomada como **posição de varredura**, usada pela validação temporal e pelo índice de Jaccard.
- Linhas com mais de uma coluna usam a última como amplitude (`coluna=-1`). Vírgula decimal é aceita.

## Uso

### 1. Testar com dados sintéticos

```bash
python scripts/gerar_dados_sinteticos.py --experimento exp1 --saida dados_sinteticos/exp1
python scripts/run_experiment.py --dados dados_sinteticos/exp1 \
       --config configs/exp1_tofd_solda.json --saida resultados/sintetico_exp1
```

Os sinais sintéticos (pulsos gaussianos modulados com ruído) servem apenas para verificar a instalação. Os números obtidos com eles **não** têm relação com os resultados da tese.

### 2. Rodar com os dados experimentais

```bash
python scripts/run_experiment.py --dados dados/exp1 --config configs/exp1_tofd_solda.json --saida resultados/exp1
python scripts/run_experiment.py --dados dados/exp2 --config configs/exp2_imersao_aerogerador.json --saida resultados/exp2
```

Saídas em `--saida`:

| Arquivo | Conteúdo |
|---|---|
| `metricas_por_fold.csv` | acurácia, TPR, FPR, precisão, F1, AUC, Jaccard e k* por método e fold |
| `resumo.json` | média ± desvio por método e AUC global (escores fora-do-fold) |
| `wilcoxon.csv` | teste de Wilcoxon pareado entre todos os pares de métodos (α = 0,05) |
| `acuracia_por_classe.json` | desempenho separado por tipo de defeito |
| `info_folds.json` | nº de componentes PCA, pico espectral e banda de cada fold |
| `escores_oof.csv` | escores de cada sinal (para refazer ROC ou testar outros limiares) |
| `roc.png`, `acuracia_folds.png`, `vnn_curva_k.png` | figuras de apoio |

Opções úteis: `--metodos VNN Ensemble` (subconjunto), `--folds 5`, `--semente 1`, `--sem-figuras`.

### 3. Figuras exploratórias do Capítulo 5

```bash
python scripts/figuras_exploratorias.py --exp1 dados/exp1 --exp2 dados/exp2 --saida figuras
```

Gera os arquivos `01_sinais_tofd_individuais.png` … `17_histograma_amplitude_aerog.png` com os mesmos nomes usados no LaTeX da tese.

### 4. Uso como biblioteca

```python
from ndt_novelty import carregar_conjunto, CadeiaProcessamento, ConfigCadeia, criar_detector

dados = carregar_conjunto("dados/exp1", ["SD", "FF", "FPTC", "IC", "PO"], "SD")
normais = dados.X[dados.novidade == 0]

cadeia = CadeiaProcessamento(dados.fs, ConfigCadeia()).fit(normais)
vnn = criar_detector("VNN", {"delta": 0.015}).fit(cadeia.transform(normais))

escores = vnn.score_samples(cadeia.transform(dados.X))
novidade = escores > vnn.limiar_
print("k* =", vnn.k_estrela_)
```

Um exemplo completo sem arquivos está em `examples/demo_sintetico.py`.

## Configuração

Os arquivos em `configs/` controlam classes, cadeia de processamento, protocolo e hiperparâmetros. Principais chaves:

| Chave | Padrão | Significado |
|---|---|---|
| `cadeia.caracteristicas.banda_hz` | `[2e6, 8e6]` (Exp1), `[0.2e6, 1.5e6]` (Exp2) | banda espectral analisada |
| `cadeia.caracteristicas.banda_relativa` | — | alternativa: banda como múltiplos do pico estimado nos normais |
| `cadeia.variancia_pca` | `0.95` | fração de variância retida |
| `validacao.percentil_limiar` | `95` | percentil dos escores normais usado como limiar |
| `validacao.cv_referencia` | `0` | `k>1` estima os escores de referência por CV interna (ver docs) |
| `metodos.VNN.delta` | `0.015` | tolerância do critério de parada de k* |
| `metodos.VNN.modo` | `global` | `global`, `local` (k* por amostra) ou `dispersao` |
| `metodos.Ensemble.validador` | `lstm` | `lstm`, `media_movel` ou `null` |
| `metodos.Ensemble.beta` | `0.5` | peso do componente temporal no escore final |

## Reprodutibilidade

- Todas as etapas com parâmetros estimados são reajustadas **dentro de cada fold**, usando só os normais de treino.
- Sementes fixas (`validacao.semente`, `random_state` do K-means, `semente` da LSTM).
- Os valores numéricos da tese dependem dos dados originais e das versões de bibliotecas. Execuções com outras versões ou sementes podem diferir nas casas decimais; diferenças maiores indicam mudança de configuração.

## Testes

```bash
pip install -r requirements-dev.txt
pytest -q
```

## Citação

Se usar este código, cite a tese (ver `CITATION.cff`).

## Licença

MIT — ver `LICENSE`.
