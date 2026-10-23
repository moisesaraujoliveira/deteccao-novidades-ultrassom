# Notas de implementação

Este documento registra como cada etapa da metodologia foi traduzida em código e quais decisões não estão explícitas no texto da tese.

## 1. Leitura dos sinais

- `fs = 1 / Delta_X`, lido arquivo a arquivo. Não existe taxa de amostragem padrão no código.
- Exp1 (TOFD, transdutor de 5 MHz) e Exp2 (imersão, 1 MHz) usam taxas diferentes. No Exp2 podem existir arquivos adquiridos a 250 MS/s e a 100 MS/s; `carregar_conjunto` recusa misturar taxas, porque a mesma posição de amostra passaria a representar instantes diferentes e a normalização component-wise perderia o sentido.

## 2. Normalização component-wise

Para cada índice temporal *n*: `x'[n] = (x[n] − μ[n]) / σ[n]`, com μ e σ estimados **apenas** nos sinais normais de treino do fold. Aplicar esses parâmetros a um sinal defeituoso evidencia exatamente os instantes em que ele foge do padrão normal.

## 3. Filtragem por DWT

`wavedec` com db3 em 3 níveis; σ do ruído estimado pelo MAD dos detalhes do nível 1 (`σ = mediana(|d1|)/0,6745`); limiar universal `λ = σ·√(2 ln N)`; limiarização suave dos detalhes; aproximação preservada.

## 4. Características

| Bloco | Descritores |
|---|---|
| Espectro (Hann, 2048 pontos ou o comprimento do sinal, se maior) | médias em até 32 sub-bandas da banda de interesse, centróide, largura espectral, frequência de pico, energia na banda |
| Envoltória de Hilbert | pico, instante do pico (µs), média, desvio, energia, largura a meia altura (µs), assimetria, curtose |
| Ordem superior (tempo) | RMS, fator de crista, fator de forma, assimetria, curtose, pico a pico |
| Pacotes wavelet (db3, nível 3) | 8 energias relativas em ordem de frequência |

Se a banda tiver menos raias do que 32 (resolução espectral grosseira), o número de sub-bandas é reduzido automaticamente para o número de raias.

## 5. PCA

Padronização + PCA retendo 95 % da variância, ambos ajustados nos normais de treino. É acrescentado o **erro de reconstrução** (norma do resíduo no subespaço descartado), pois padrões ausentes do treino tendem a cair fora do subespaço principal.

## 6. Detectores

Convenção: escore maior ⇒ mais novo. Limiar = percentil 95 dos escores normais de treino.

- **K-means**: K escolhido pelo cotovelo (ponto de maior distância à reta entre os extremos da curva de inércia, K = 1…10); modelo final com k-means++ e 50 inicializações.
- **SVDD**: com núcleo RBF, o dual do SVDD coincide com o da OC-SVM para ν = 1/(nC). O problema é resolvido pelo libsvm, os multiplicadores são renormalizados e a distância ao centro é calculada explicitamente: `d²(x) = 1 − 2 Σ αᵢ K(xᵢ,x) + Σ αᵢαⱼ K(xᵢ,xⱼ)`. Escore = `d²(x) − R²`. σ padrão: mediana das distâncias entre pares de normais.
- **VNN**: `s_k(x)` = média das distâncias aos k vizinhos normais mais próximos (kd-tree). Para os normais de treino, o próprio ponto é excluído (deixe-um-fora). k* é o menor k ≥ k_min em que `|s_{k+1} − s_k| / s_k < δ`:
  - `global`: critério aplicado à média de `s_k` sobre os normais de treino (um k* para o conjunto);
  - `local`: critério aplicado a cada amostra avaliada (k* varia ponto a ponto);
  - `dispersao`: critério aplicado ao desvio padrão de `s_k` nos normais.
- **LOF**: `LocalOutlierFactor(novelty=True)`; incluído como referência.
- **Fuzzy**: cada detector-base gera um escore calibrado p ∈ [0,1]; cinco termos (Baixa, Moderada-baixa, Média, Moderada-alta, Alta) com pertinências triangulares de vértices 0; 0,25; 0,5; 0,75; 1; agregação por máximo (Mamdani) ou média; defuzzificação pelo centróide. Os vértices extremos ficam nas bordas do universo: com vértices em 0,1 e 0,9 o centróide satura em 0,9, e o limiar do percentil 95 passa a coincidir com o valor saturado, impedindo qualquer detecção. O rótulo linguístico final segue as faixas de 0,2 (Alta = 0,8–1,0).

## 7. Calibração dos escores

Para combinar detectores com escalas distintas, cada escore é convertido pela FDA empírica dos escores normais de treino (`posição/(n+1)`). Acima do maior escore normal, a fração restante é preenchida por uma cauda exponencial com escala igual ao desvio padrão da referência; assim, amostras muito anômalas não empatam todas no mesmo valor.

## 8. Ensemble e validação temporal

1. Escores calibrados dos detectores-base (padrão: K-means, SVDD, VNN, Fuzzy) → fusão por média.
2. As sequências de vetores de escores, ordenadas pela posição de varredura, alimentam uma LSTM (16 unidades, janela de 5 posições) treinada só com sequências normais para prever o vetor seguinte. Os 25 % finais de cada sequência normal não entram no treino da rede e servem para estimar a distribuição de referência do erro de previsão.
3. Escore temporal = máximo entre o erro de previsão calibrado e a média móvel causal calibrada do escore fundido. A segunda parcela existe porque um previsor de um passo, diante de uma região defeituosa longa (escores persistentemente altos, nunca vistos no treino), pode extrapolar por persistência e devolver erro baixo — o que enfraqueceria justamente as indicações mais consistentes.
4. Escore final = `(1 − β)·fusão + β·temporal`, com β = 0,5.

Na validação cruzada, cada pasta de classe é tratada como uma varredura distinta (`grupos`), e a posição é o índice do arquivo dentro da pasta. Em operação, `grupos` deve identificar a varredura física, nunca o rótulo.

## 9. Protocolo de avaliação

- `StratifiedKFold(10, shuffle=True, random_state=semente)` sobre todas as amostras.
- Em cada fold: amostras defeituosas das partições de treino são descartadas; normalizador, extrator, PCA e detectores são ajustados nos normais de treino; o fold de teste contém todas as classes.
- Métricas por fold: acurácia, TPR, FPR, precisão, F1, acurácia balanceada, AUC, Jaccard (`|A∩B|/|A∪B|`, A = posições sinalizadas, B = posições com defeito).
- AUC global com os escores fora-do-fold concatenados.
- Wilcoxon pareado (bilateral, `zero_method="zsplit"`) sobre as acurácias por fold, α = 0,05.
- `metricas_por_regiao` separa posições normais, de transição (até `margem` posições de uma fronteira normal/defeito) e defeituosas, para varreduras contínuas que contenham as duas condições.

## 10. Opção `cv_referencia`

Por padrão (`0`), o limiar usa os escores do próprio ajuste, como na tese; para K-means e SVDD esses escores são otimistas, e a taxa de falso alarme observada tende a superar os 5 % nominais quando há poucos normais por fold. Com `cv_referencia = k > 1`, os escores de referência são obtidos por validação cruzada interna sobre os normais de treino, o que aproxima a FAR observada da nominal. É uma opção de robustez, não parte do protocolo original.
