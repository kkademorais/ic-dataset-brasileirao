# Pipeline de Feature Engineering — Previsão de Resultados do Brasileirão (MLP)

Documentação de tudo que foi planejado, decidido e implementado no diretório `ml/`, para treinar um MLP que prevê o resultado de uma partida (mandante vence / empate / mandante perde).

Diretório:
```
ml/
  build_features.py              # script do pipeline (única fonte de verdade do código)
  DOCUMENTATION.md                # este arquivo
  output/
    features_dataset.parquet      # dataset final de features (9.528 linhas x 66 colunas)
    features_dataset_preview.csv  # amostra das 200 primeiras linhas, pra inspeção rápida
```

---

## 1. Objetivo

Gerar, a partir de `datalake/silver/partidas.parquet`, um dataset com uma linha por partida contendo apenas features calculáveis **estritamente antes** da partida acontecer (sem vazamento temporal), prontas para alimentar um MLP de classificação (`resultado` ∈ {V, E, D}, do ponto de vista do mandante).

## 2. Fonte de dados e decisão de escopo

Única fonte: `datalake/silver/partidas.parquet` (2003–2026, 9.573 linhas). Não usamos `estatisticas.parquet`, `gols.parquet`, `cartoes.parquet` nem `escalacoes.parquet` — essa foi uma decisão explícita do usuário (remover features de estatísticas de jogo e disciplina), que teve um efeito colateral bom: como `estatisticas.parquet` só cobre 2003–2023 e `escalacoes.parquet` só cobre 2024–2026, removê-las eliminou o problema de cobertura assimétrica identificado antes — agora **todas as features são computáveis uniformemente para 2003–2026**.

Filtragem: foram removidas 45 partidas sem placar (`gols_mandante`/`gols_visitante` nulos — jogos adiados, não iniciados, ou a temporada 2026 em andamento). Dataset final: **9.528 partidas**.

## 3. Conjunto de features implementado

Todas as features de "time" são calculadas duas vezes por partida (prefixo `mandante_` e `visitante_`), sempre com o corte "antes desta partida". H2H é calculado uma vez por partida (é do par de times, não de um time isolado).

| Grupo | Colunas | Fórmula / definição |
|---|---|---|
| Forma recente | `forma_pontos_{5,10}`, `forma_saldo_gols_{5,10}`, `forma_pct_vitorias_{5,10}` | Média móvel dos últimos 5/10 jogos do time (qualquer mando), excluindo o jogo atual |
| Contagem na temporada | `vitorias_temporada`, `empates_temporada`, `derrotas_temporada`, `jogos_temporada` | Contagem acumulada na temporada corrente, antes da partida |
| % como mandante | `pct_v_casa`, `pct_e_casa`, `pct_d_casa` | % de V/E/D **só nos jogos em casa** da temporada, antes da partida |
| % como visitante | `pct_v_fora`, `pct_e_fora`, `pct_d_fora` | % de V/E/D **só nos jogos fora** da temporada, antes da partida |
| Sequências | `sequencia_vitorias_casa`, `sequencia_sem_vencer_casa`, `sequencia_vitorias_fora`, `sequencia_sem_vencer_fora` | Tamanho da sequência atual (ver seção 5) |
| Contexto da tabela | `pontos_tabela`, `posicao_tabela` | Pontos acumulados na temporada (com `AJUSTES_PONTOS` da Justiça Desportiva) e posição real entre os ~20 times da temporada, na data da partida |
| Descanso | `dias_descanso` | Dias corridos desde o jogo anterior do time (qualquer mando) |
| Confronto direto (H2H) | `h2h_pct_vitorias_mandante`, `h2h_pct_empates`, `h2h_pct_vitorias_visitante`, `h2h_saldo_gols_mandante`, `h2h_num_jogos`, `h2h_sem_historico` | Últimos até 5 confrontos entre os dois times, normalizados pra perspectiva do mandante atual |
| Flags de transparência | `cold_start_casa`, `cold_start_fora`, `h2h_sem_historico` | Marcam onde o valor neutro (33,3/33,3/33,3) foi aplicado por falta de amostra |

Total: **66 colunas** (9 identificadoras + 24 features × 2 times + 6 de H2H + `resultado`).

## 4. Features retiradas (decisão do usuário)

Estatísticas de jogo (chutes, posse de bola, escanteios, passes) e disciplina (cartões, faltas) foram explicitamente removidas do escopo — não entram no dataset.

## 5. Como as sequências foram implementadas (ponto tecnicamente mais delicado)

"Sequência de vitórias em casa" não é uma média móvel simples — é um contador que reseta a cada resultado diferente de vitória. Implementação:

1. Para cada jogo em casa de um time, calcula-se o tamanho do bloco de vitórias/não-vitórias consecutivas **incluindo esse próprio jogo** (`_current_streak`, via a técnica `(serie != serie.shift()).cumsum()` do pandas).
2. Esse valor "pós-jogo" é então propagado para a linha de **qualquer jogo seguinte do time** (seja em casa ou fora) via *as-of merge* (`pd.merge_asof`, direção `backward`, `allow_exact_matches=False`) — ou seja, cada partida recebe o valor da sequência de casa mais recente conhecida **antes** da sua data, não importa se o jogo atual é em casa ou fora.
3. Se o jogo em casa mais recente encontrado for de uma temporada com mais de 1 ano de diferença (gap de rebaixamento/acesso), a sequência é zerada em vez de carregar histórico antigo.

**Bug encontrado e corrigido durante a implementação:** a primeira versão juntava a sequência de casa só nas linhas em que o time jogava em casa naquela partida específica (join por `partida_id`+`time`), deixando a sequência de casa sempre zerada nas partidas em que o time jogava fora (e vice-versa). Foi corrigido com o as-of merge descrito acima. Validado manualmente linha a linha contra o histórico real do Flamengo em 2003 (ver seção 7).

## 6. Decisões de limpeza confirmadas com o usuário

1. **Cold start de temporada** (zero jogos em casa ou fora ainda na temporada): `pct_v_casa`/`pct_e_casa`/`pct_d_casa` (e o par "fora") recebem **33,33 / 33,33 / 33,33** (valor neutro). Marcado por `cold_start_casa`/`cold_start_fora`.
2. **Sem confronto direto prévio** entre os dois times: todas as % de H2H recebem **33,33 / 33,33 / 33,33**, saldo de gols = 0. Marcado por `h2h_sem_historico`.
3. **Gap de temporada > 1** (rebaixamento seguido de acesso anos depois): forma recente e sequências são reiniciadas (tratadas como sem dado anterior), em vez de conectar com histórico de anos atrás.
4. **Pontos oficiais vs. calculados**: `pontos_tabela` soma as punições de `config.AJUSTES_PONTOS` (Paysandu 2003, São Caetano 2004, Grêmio Prudente 2010, Flamengo/Portuguesa 2013, Sport 2018), aplicadas como deslocamento constante ao longo de toda a temporada do time afetado — validado manualmente para a Portuguesa 2013 (seção 7).
5. **`posicao_tabela`** é recalculada comparando os ~20 times da temporada pela pontuação acumulada *mais recente conhecida até a data da partida* (via as-of merge por temporada) — não é uma simples comparação entre os dois times da partida.
6. **Estreia do time no dataset** (sem jogo anterior pra calcular forma recente ou descanso — mesmo caso do gap de temporada > 1): valores neutros fixos, iguais em espírito ao item 1, mas com escala própria por coluna:
   - `forma_pontos_5/10` → **1,0** (ponto médio entre 0 e 3)
   - `forma_saldo_gols_5/10` → **0,0** (nem saldo positivo nem negativo)
   - `forma_pct_vitorias_5/10` → **33,33** (mesma convenção do item 1)
   - `dias_descanso` → **4** (valor escolhido pelo usuário)

## 7. Validação realizada (não foi só "rodou sem erro")

Validações manuais feitas linha a linha, conferindo contra o resultado real das partidas:

- **Sequências casa/fora do Flamengo em 2003** (12 primeiros jogos, casa e fora intercalados): todos os valores de `sequencia_vitorias_casa/fora` e `sequencia_sem_vencer_casa/fora` conferidos um a um contra o histórico real — bateu em 100% dos casos, incluindo a correção do bug da seção 5.
- **Contagem de V/E/D na temporada**: conferida contra a sequência real de resultados (casa + fora intercalados) do Flamengo em 2003 — bateu.
- **H2H Flamengo x Vasco**: conferido manualmente para os 4 primeiros confrontos do dataset (2003–2004), incluindo a normalização de perspectiva (quem era mandante em cada jogo passado) e o valor neutro no primeiro confronto — bateu.
- **`AJUSTES_PONTOS`**: confirmado que a Portuguesa 2013 aparece com -4 pontos em relação ao que seria o cálculo puro de V/E/D.
- **`posicao_tabela`**: confirmado intervalo 1–24 (consistente com times por temporada, incluindo 2003/2004 com 24 times) e variação suave ao longo de cada temporada.
- **Sanidade geral**: 0 `partida_id` duplicados no resultado final; todas as colunas percentuais em [0,100]; sem valores infinitos ou negativos onde não deveriam existir.

## 8. Resultado final

- **9.528 partidas** (2003–2026), **66 colunas**.
- Arquivo: `ml/output/features_dataset.parquet`.
- Distribuição do alvo: **V = 49,6% · E = 26,4% · D = 24,0%** — classes moderadamente desbalanceadas (esperado: vantagem de mando de campo no Brasileirão), considerar isso no treino (ex. `class_weight` ou F1 macro como métrica, não accuracy pura).

### Decisão resolvida: estreia do time sem histórico

As features de "forma recente" (`forma_pontos_5/10` etc.) e `dias_descanso` ficavam `NaN` na primeira aparição de cada time no dataset — 62 casos do lado mandante, 49 do lado visitante. Resolvido com valores neutros fixos (opção 3 apresentada ao usuário, com `dias_descanso = 4` escolhido pelo usuário) — ver seção 6, item 6. **Não há mais nenhum `NaN` no dataset final.**

## 9. O que ficou de fora (por decisão já tomada antes, não nesta etapa)

PCA foi avaliado (relatório de viabilidade entregue antes desta implementação) e **não foi aplicado** — segue a decisão do usuário de alimentar o MLP com as features diretas.

## 10. Como reproduzir

```bash
cd ml
python build_features.py
```

Regenera `output/features_dataset.parquet` do zero, lendo sempre o estado atual de `datalake/silver/partidas.parquet` (então reflete automaticamente novas rodadas ingeridas).
