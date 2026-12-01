"""
Pipeline de feature engineering para previsão de resultados do Brasileirão
(mandante vence / empate / mandante perde) via MLP.

Lê silver/partidas.parquet (2003-2026) e gera um dataset de features, uma
linha por partida, com todas as features calculadas estritamente com dados
anteriores à data da partida (sem vazamento temporal).

Grupos de features (ver ml/DOCUMENTATION.md para a especificação completa):
  - Forma recente (médias móveis de 5 e 10 jogos, todos os mandos)
  - Contagem de V/E/D na temporada (acumulado, antes da partida)
  - % de V/E/D como mandante e como visitante, na temporada
  - Sequências atuais de vitórias / não-vitórias, em casa e fora
  - Contexto da tabela (posição e pontos acumulados, com AJUSTES_PONTOS)
  - Descanso (dias desde o último jogo do time)
  - Confronto direto (H2H) entre os dois times

Decisões de limpeza/imputação (confirmadas com o usuário):
  - Cold start de temporada (zero jogos no mando relevante): percentuais
    recebem valor neutro 33.3/33.3/33.3.
  - Times sem confronto direto prévio: H2H recebe valor neutro 33.3/33.3/33.3
    e saldo de gols = 0.
  - Gap de temporada > 1 (ex.: rebaixamento e acesso anos depois): forma
    recente e sequências são reiniciadas (tratadas como "sem dado"), em vez
    de conectar com o histórico antigo.

Uso:
    python build_features.py
"""
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "datalake" / "pipelines"))
from config import AJUSTES_PONTOS, SILVER_DIR  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)

OUT_DIR = Path(__file__).parent / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ROLLING_WINDOWS = [5, 10]
H2H_LAST_N = 5            # últimos N confrontos diretos considerados
MAX_SEASON_GAP = 1        # diferença de temporada > 1 => reinicia memória do time
NEUTRO = 100.0 / 3.0       # 33.33... — valor neutro para % sem amostra suficiente

# Valores neutros para "forma recente" e "descanso" na estreia de um time no
# dataset (sem jogo anterior pra calcular) — decisão confirmada com o usuário.
NEUTRO_FORMA_PONTOS = 1.0   # ponto médio entre 0 (derrota) e 3 (vitória)
NEUTRO_FORMA_SALDO  = 0.0   # nem saldo positivo nem negativo
NEUTRO_FORMA_PCT    = NEUTRO  # mesma convenção de 33,3% usada em cold start e H2H
NEUTRO_DESCANSO     = 4     # dias — valor neutro escolhido pelo usuário


# ── 1. Carga e limpeza base ───────────────────────────────────────────────────

def load_matches() -> pd.DataFrame:
    df = pd.read_parquet(SILVER_DIR / "partidas.parquet")
    before = len(df)
    df = df[df["gols_mandante"].notna() & df["gols_visitante"].notna()].copy()
    log.info("partidas.parquet: %d linhas totais, %d com placar (removidas %d sem resultado)",
             before, len(df), before - len(df))

    df["data"] = pd.to_datetime(df["data"])
    df = df.sort_values(["data", "partida_id"]).reset_index(drop=True)

    dup = df["partida_id"].duplicated().sum()
    if dup:
        log.warning("%d partida_id duplicados encontrados — mantendo a última ocorrência", dup)
        df = df.drop_duplicates(subset="partida_id", keep="last")

    return df


def _ajuste(temporada: int, clube: str) -> int:
    return AJUSTES_PONTOS.get((temporada, clube), 0)


# ── 2. Tabela "time-jogo" (uma linha por time por partida) ───────────────────

def build_team_game(matches: pd.DataFrame) -> pd.DataFrame:
    home = matches.rename(columns={
        "mandante": "time", "visitante": "adversario",
        "gols_mandante": "gols_pro", "gols_visitante": "gols_contra",
    })[["partida_id", "temporada", "rodada", "data", "time", "adversario", "gols_pro", "gols_contra"]].copy()
    home["mando"] = "casa"

    away = matches.rename(columns={
        "visitante": "time", "mandante": "adversario",
        "gols_visitante": "gols_pro", "gols_mandante": "gols_contra",
    })[["partida_id", "temporada", "rodada", "data", "time", "adversario", "gols_pro", "gols_contra"]].copy()
    away["mando"] = "fora"

    tg = pd.concat([home, away], ignore_index=True)
    tg["resultado"] = np.select(
        [tg.gols_pro > tg.gols_contra, tg.gols_pro == tg.gols_contra],
        ["V", "E"], default="D",
    )
    tg["pontos"] = tg["resultado"].map({"V": 3, "E": 1, "D": 0})
    tg["ajuste_pontos"] = [_ajuste(t, c) for t, c in zip(tg["temporada"], tg["time"])]
    tg["is_casa"] = (tg["mando"] == "casa").astype(int)
    tg["is_fora"] = (tg["mando"] == "fora").astype(int)
    for r in ("V", "E", "D"):
        tg[f"is_{r}"] = (tg["resultado"] == r).astype(int)
    tg["isV_casa"] = tg["is_V"] * tg["is_casa"]
    tg["isE_casa"] = tg["is_E"] * tg["is_casa"]
    tg["isD_casa"] = tg["is_D"] * tg["is_casa"]
    tg["isV_fora"] = tg["is_V"] * tg["is_fora"]
    tg["isE_fora"] = tg["is_E"] * tg["is_fora"]
    tg["isD_fora"] = tg["is_D"] * tg["is_fora"]

    tg = tg.sort_values(["time", "data", "partida_id"]).reset_index(drop=True)
    return tg


# ── 3. Features "antes do jogo" na tabela time-jogo ───────────────────────────

def _shifted_rolling_mean(group: pd.Series, window: int) -> pd.Series:
    """Média móvel das últimas `window` observações, EXCLUINDO a linha atual."""
    roll = group.rolling(window, min_periods=1).mean()
    return roll.shift(1)


def _current_streak(is_hit: pd.Series) -> np.ndarray:
    """Tamanho da sequência atual (nº de linhas consecutivas com is_hit==True
    terminando na linha atual). Linhas is_hit==False recebem 0."""
    is_hit = is_hit.reset_index(drop=True)
    block = (is_hit != is_hit.shift()).cumsum()
    run_len = is_hit.groupby(block).cumcount() + 1
    return np.where(is_hit, run_len, 0)


def add_team_features(tg: pd.DataFrame) -> pd.DataFrame:
    tg = tg.copy()

    # Gap de temporada: compara com a temporada do jogo anterior do mesmo time
    # (qualquer mando). Gap > MAX_SEASON_GAP => reinicia memória do time.
    prev_temporada = tg.groupby("time")["temporada"].shift(1)
    gap_temporada = (tg["temporada"] - prev_temporada) > MAX_SEASON_GAP
    tg["gap_temporada"] = gap_temporada.fillna(True)  # 1º jogo do time no dataset = sem histórico

    # Descanso. Estreia do time no dataset (sem jogo anterior) => valor neutro.
    prev_data_time = tg.groupby("time")["data"].shift(1)
    tg["dias_descanso"] = (tg["data"] - prev_data_time).dt.days
    tg["dias_descanso"] = tg["dias_descanso"].fillna(NEUTRO_DESCANSO)

    # Forma recente (médias móveis, antes do jogo), anulada se gap de temporada
    for w in ROLLING_WINDOWS:
        tg[f"forma_pontos_{w}"] = tg.groupby("time")["pontos"].transform(
            lambda s: _shifted_rolling_mean(s, w))
        saldo = tg["gols_pro"] - tg["gols_contra"]
        tg[f"forma_saldo_gols_{w}"] = saldo.groupby(tg["time"]).transform(
            lambda s: _shifted_rolling_mean(s, w))
        tg[f"forma_pct_vitorias_{w}"] = tg.groupby("time")["is_V"].transform(
            lambda s: _shifted_rolling_mean(s, w)) * 100
        mask = tg["gap_temporada"]
        tg.loc[mask, [f"forma_pontos_{w}", f"forma_saldo_gols_{w}", f"forma_pct_vitorias_{w}"]] = np.nan
        # Sem jogo anterior (estreia do time no dataset, ou gap de temporada) => valor neutro
        tg[f"forma_pontos_{w}"] = tg[f"forma_pontos_{w}"].fillna(NEUTRO_FORMA_PONTOS)
        tg[f"forma_saldo_gols_{w}"] = tg[f"forma_saldo_gols_{w}"].fillna(NEUTRO_FORMA_SALDO)
        tg[f"forma_pct_vitorias_{w}"] = tg[f"forma_pct_vitorias_{w}"].fillna(NEUTRO_FORMA_PCT)

    # Contagem de V/E/D na temporada (acumulado, antes do jogo) + pontos acumulados
    grp_ts = tg.groupby(["time", "temporada"])
    tg["vitorias_temporada"] = grp_ts["is_V"].cumsum() - tg["is_V"]
    tg["empates_temporada"]  = grp_ts["is_E"].cumsum() - tg["is_E"]
    tg["derrotas_temporada"] = grp_ts["is_D"].cumsum() - tg["is_D"]
    tg["jogos_temporada"]    = tg["vitorias_temporada"] + tg["empates_temporada"] + tg["derrotas_temporada"]
    tg["pontos_tabela"]      = grp_ts["pontos"].cumsum() - tg["pontos"] + tg["ajuste_pontos"]

    # % V/E/D como mandante e visitante, na temporada (acumulado, antes do jogo)
    tg["jogos_casa_temporada"] = grp_ts["is_casa"].cumsum() - tg["is_casa"]
    tg["jogos_fora_temporada"] = grp_ts["is_fora"].cumsum() - tg["is_fora"]
    for r in ("V", "E", "D"):
        casa_acum = grp_ts[f"is{r}_casa"].cumsum() - tg[f"is{r}_casa"]
        fora_acum = grp_ts[f"is{r}_fora"].cumsum() - tg[f"is{r}_fora"]
        tg[f"pct_{r.lower()}_casa"] = np.where(
            tg["jogos_casa_temporada"] > 0, casa_acum / tg["jogos_casa_temporada"] * 100, NEUTRO)
        tg[f"pct_{r.lower()}_fora"] = np.where(
            tg["jogos_fora_temporada"] > 0, fora_acum / tg["jogos_fora_temporada"] * 100, NEUTRO)
    tg["cold_start_casa"] = tg["jogos_casa_temporada"] == 0
    tg["cold_start_fora"] = tg["jogos_fora_temporada"] == 0

    # Sequências (casa e fora separadas).
    #
    # IMPORTANTE: a sequência de "vitórias/sem vencer em casa" de um time
    # precisa estar disponível em TODOS os jogos desse time (inclusive quando
    # ele joga fora), refletindo sempre o status do seu último jogo em casa
    # anterior à data atual — não só nos jogos em que ele joga em casa.
    # Por isso, calculamos a sequência "pós-jogo" em cada jogo do mando
    # relevante e propagamos via as-of merge (valor mais recente com
    # data < data da partida) para a linha de QUALQUER jogo do time.
    for mando_val in ("casa", "fora"):
        sub = tg[tg["mando"] == mando_val].sort_values(["time", "data"]).copy()
        is_V = sub["is_V"].astype(bool)
        sub["_win_post"] = _current_streak(is_V)
        sub["_winless_post"] = _current_streak(~is_V)

        win_col = f"sequencia_vitorias_{mando_val}"
        winless_col = f"sequencia_sem_vencer_{mando_val}"
        tg[win_col] = 0.0
        tg[winless_col] = 0.0

        for time_, idx in tg.groupby("time").groups.items():
            eventos = sub[sub["time"] == time_][["data", "temporada", "_win_post", "_winless_post"]] \
                .sort_values("data")
            if eventos.empty:
                continue
            consulta = (tg.loc[idx, ["data", "temporada"]]
                        .sort_values("data")
                        .reset_index()
                        .rename(columns={"index": "_orig_idx"}))
            merged = pd.merge_asof(
                consulta, eventos, on="data", direction="backward", allow_exact_matches=False,
                suffixes=("", "_evt"),
            )
            gap = (merged["temporada"] - merged["temporada_evt"]) > MAX_SEASON_GAP
            win_vals = merged["_win_post"].where(~gap, 0).fillna(0)
            winless_vals = merged["_winless_post"].where(~gap, 0).fillna(0)
            tg.loc[merged["_orig_idx"].values, win_col] = win_vals.values
            tg.loc[merged["_orig_idx"].values, winless_col] = winless_vals.values

    return tg


# ── 4. Confronto direto (H2H) ──────────────────────────────────────────────────

def build_h2h(matches: pd.DataFrame) -> pd.DataFrame:
    m = matches.sort_values(["data", "partida_id"]).copy()
    m["par"] = m.apply(lambda r: tuple(sorted([r["mandante"], r["visitante"]])), axis=1)

    rows = []
    historico: dict[tuple, list[dict]] = {}

    for row in m.itertuples(index=False):
        par = row.par
        passado = historico.get(par, [])
        ultimos = passado[-H2H_LAST_N:]

        if not ultimos:
            rows.append({
                "partida_id": row.partida_id,
                "h2h_pct_vitorias_mandante": NEUTRO,
                "h2h_pct_empates": NEUTRO,
                "h2h_pct_vitorias_visitante": NEUTRO,
                "h2h_saldo_gols_mandante": 0.0,
                "h2h_num_jogos": 0,
                "h2h_sem_historico": True,
            })
        else:
            v_mand = v_vis = e = 0
            saldo = 0.0
            for jogo in ultimos:
                if jogo["mandante"] == row.mandante:
                    gp, gc = jogo["gols_mandante"], jogo["gols_visitante"]
                else:
                    gp, gc = jogo["gols_visitante"], jogo["gols_mandante"]
                saldo += gp - gc
                if gp > gc:
                    v_mand += 1
                elif gp == gc:
                    e += 1
                else:
                    v_vis += 1
            n = len(ultimos)
            rows.append({
                "partida_id": row.partida_id,
                "h2h_pct_vitorias_mandante": v_mand / n * 100,
                "h2h_pct_empates": e / n * 100,
                "h2h_pct_vitorias_visitante": v_vis / n * 100,
                "h2h_saldo_gols_mandante": saldo / n,
                "h2h_num_jogos": n,
                "h2h_sem_historico": False,
            })

        historico.setdefault(par, []).append({
            "mandante": row.mandante, "visitante": row.visitante,
            "gols_mandante": row.gols_mandante, "gols_visitante": row.gols_visitante,
        })

    return pd.DataFrame(rows)


# ── 5. Posição na tabela (ranking entre todos os times da temporada) ─────────

def add_posicao_tabela(dataset: pd.DataFrame, tg: pd.DataFrame) -> pd.DataFrame:
    """Posição de cada time na tabela da sua temporada, na data da partida,
    comparando TODOS os times da temporada (via as-of merge vetorizado)."""
    tg = tg.copy()
    tg["pontos_pos_jogo"] = tg["pontos_tabela"] + tg["pontos"]

    rank_long_parts = []
    for temporada, group in tg.groupby("temporada"):
        events = group[["time", "data", "pontos_pos_jogo"]].sort_values("data")
        query = (group[["partida_id", "data"]]
                 .drop_duplicates(subset="partida_id")
                 .sort_values("data")
                 .reset_index(drop=True))
        teams = group["time"].unique()

        snap = pd.DataFrame({"data": query["data"].values, "partida_id": query["partida_id"].values})
        for t in teams:
            te = events[events["time"] == t][["data", "pontos_pos_jogo"]].sort_values("data")
            merged = pd.merge_asof(
                snap[["data"]].sort_values("data"), te, on="data",
                direction="backward", allow_exact_matches=False,
            )
            snap[t] = merged["pontos_pos_jogo"].fillna(0).values

        ranks = snap[list(teams)].rank(axis=1, method="min", ascending=False)
        ranks["partida_id"] = snap["partida_id"].values
        long = ranks.melt(id_vars="partida_id", var_name="time", value_name="posicao_tabela")
        rank_long_parts.append(long)

    rank_long = pd.concat(rank_long_parts, ignore_index=True)

    dataset = dataset.merge(
        rank_long.rename(columns={"time": "mandante", "posicao_tabela": "mandante_posicao_tabela"}),
        on=["partida_id", "mandante"], how="left",
    )
    dataset = dataset.merge(
        rank_long.rename(columns={"time": "visitante", "posicao_tabela": "visitante_posicao_tabela"}),
        on=["partida_id", "visitante"], how="left",
    )
    return dataset


# ── 6. Montagem final ──────────────────────────────────────────────────────────

FEATURE_COLS = [
    "forma_pontos_5", "forma_pontos_10", "forma_saldo_gols_5", "forma_saldo_gols_10",
    "forma_pct_vitorias_5", "forma_pct_vitorias_10",
    "vitorias_temporada", "empates_temporada", "derrotas_temporada", "jogos_temporada",
    "pct_v_casa", "pct_e_casa", "pct_d_casa",
    "pct_v_fora", "pct_e_fora", "pct_d_fora",
    "sequencia_vitorias_casa", "sequencia_sem_vencer_casa",
    "sequencia_vitorias_fora", "sequencia_sem_vencer_fora",
    "pontos_tabela", "dias_descanso",
    "cold_start_casa", "cold_start_fora",
]


def assemble_dataset(matches: pd.DataFrame, tg: pd.DataFrame, h2h: pd.DataFrame) -> pd.DataFrame:
    cols = ["partida_id", "time"] + FEATURE_COLS
    home_feats = tg[tg["mando"] == "casa"][cols].rename(columns={"time": "_time_home"})
    home_feats = home_feats.rename(columns={c: f"mandante_{c}" for c in FEATURE_COLS}).drop(columns="_time_home")

    away_feats = tg[tg["mando"] == "fora"][cols].rename(columns={"time": "_time_away"})
    away_feats = away_feats.rename(columns={c: f"visitante_{c}" for c in FEATURE_COLS}).drop(columns="_time_away")

    out = matches[["partida_id", "temporada", "rodada", "data", "mandante", "visitante",
                   "gols_mandante", "gols_visitante", "fonte"]].copy()
    out = out.merge(home_feats, on="partida_id", how="left")
    out = out.merge(away_feats, on="partida_id", how="left")
    out = out.merge(h2h, on="partida_id", how="left")

    out["resultado"] = np.select(
        [out.gols_mandante > out.gols_visitante, out.gols_mandante == out.gols_visitante],
        ["V", "E"], default="D",
    )
    return out


def main() -> None:
    log.info("=== Pipeline de feature engineering — início ===")

    matches = load_matches()
    tg = build_team_game(matches)
    log.info("Tabela time-jogo: %d linhas (2x %d partidas)", len(tg), len(matches))

    tg = add_team_features(tg)
    log.info("Features por time calculadas")

    h2h = build_h2h(matches)
    n_pares = matches.apply(lambda r: tuple(sorted([r["mandante"], r["visitante"]])), axis=1).nunique()
    log.info("Features H2H calculadas (%d pares únicos de times)", n_pares)

    dataset = assemble_dataset(matches, tg, h2h)
    dataset = add_posicao_tabela(dataset, tg)
    log.info("Dataset final montado: %d linhas, %d colunas", *dataset.shape)

    out_path = OUT_DIR / "features_dataset.parquet"
    dataset.to_parquet(out_path, index=False)
    log.info("Salvo em %s", out_path)

    dataset.head(200).to_csv(OUT_DIR / "features_dataset_preview.csv", index=False, encoding="utf-8-sig")
    log.info("Preview (200 linhas) salvo em features_dataset_preview.csv")

    log.info("=== Pipeline de feature engineering — concluído ===")


if __name__ == "__main__":
    main()
