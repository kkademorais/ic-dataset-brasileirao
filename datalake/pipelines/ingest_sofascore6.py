"""
Ingestão fixtures-only do Brasileirão via RapidAPI "sofascore6" — fonte
alternativa usada só quando a API pública do Sofascore (api.sofascore.com,
ver ingest_sofascore.py) está bloqueada no ambiente e o fallback sportapi7
também não está disponível.

Cota do plano Free: 250 requisições/MÊS (limite rígido, não diário). Por isso:
  - só busca resultados (sem estatísticas/escalações/incidentes);
  - usa paginação (poucas chamadas por temporada) em vez de uma chamada por
    rodada;
  - para automaticamente antes de estourar a cota (ver api_sofascore6.py).

IMPORTANTE: rode com --inspect na primeira vez (antes de confiar nos dados)
para conferir se os nomes de campo em api_sofascore6.parse_match batem com a
resposta real do provedor — eles foram escritos sem uma assinatura ativa pra
testar, então podem precisar de ajuste.

Uso:
    python ingest_sofascore6.py --inspect --seasons 2026   # só imprime o JSON cru da 1a página; não grava nada
    python ingest_sofascore6.py --seasons 2026              # 1 temporada
    python ingest_sofascore6.py --seasons 2024 2025 2026
"""
import argparse
import json
import logging
from pathlib import Path

import pandas as pd

import api_sofascore6 as sf6
from config import SILVER_DIR, NEW_SEASONS

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)
SILVER_DIR.mkdir(parents=True, exist_ok=True)

MAX_PAGES = 15  # segurança: cobre uma temporada cheia (~380 partidas / 30 por página) sem paginar indefinidamente


def _upsert(path: Path, new_df: pd.DataFrame, keys: list[str]) -> None:
    if path.exists():
        existing = pd.read_parquet(path)
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df
    combined = combined.drop_duplicates(subset=keys, keep="last")
    combined.to_parquet(path, index=False, engine="pyarrow")
    log.info("  %-30s  total=%d  (novos=%d)", path.name, len(combined), len(new_df))


def _fetch_all_pages(fetch_fn, season: int) -> list[dict]:
    items = []
    for page in range(MAX_PAGES):
        data = fetch_fn(season, page=page)
        batch = sf6._extract_items(data)
        items.extend(batch)
        if not batch or not sf6.has_next_page(data):
            break
    return items


def ingest_season(season: int, inspect: bool = False) -> None:
    if season not in sf6.SEASON_IDS:
        log.error("Temporada %d sem season_id mapeado no Sofascore", season)
        return

    log.info("Temporada %d — buscando partidas finalizadas (sofascore6)", season)

    if inspect:
        finished_raw = sf6.get_finished_matches(season, page=0)
        print(json.dumps(finished_raw, ensure_ascii=False, indent=2)[:4000])
        log.info("Modo --inspect: nada foi gravado. Confira os nomes de campo acima "
                 "contra api_sofascore6.parse_match / _extract_items antes de rodar sem --inspect.")
        return

    finished  = _fetch_all_pages(sf6.get_finished_matches, season)
    upcoming  = _fetch_all_pages(sf6.get_upcoming_matches, season)
    log.info("  %d finalizadas / %d futuras", len(finished), len(upcoming))

    rows = [sf6.parse_match(ev, season) for ev in finished + upcoming]
    rows = [r for r in rows if r.get("partida_id") is not None]
    if not rows:
        log.warning("Nenhuma partida extraída — rode com --inspect pra conferir o parser")
        return

    df = pd.DataFrame(rows)
    df["data"] = pd.to_datetime(df["data"], errors="coerce")
    df["partida_id"] = pd.to_numeric(df["partida_id"], errors="coerce").astype("Int64")
    for col in ("gols_mandante", "gols_visitante"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")

    _upsert(SILVER_DIR / "partidas.parquet", df, keys=["partida_id"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingere resultados do Brasileirão via RapidAPI sofascore6")
    parser.add_argument("--seasons", nargs="+", type=int, default=NEW_SEASONS,
                        help="Temporadas a buscar (padrão: 2024 2025 2026)")
    parser.add_argument("--inspect", action="store_true",
                        help="Só imprime o JSON cru da 1a página de cada temporada (não grava parquet) — "
                             "use antes de confiar no parser")
    args = parser.parse_args()

    log.info("=== Ingestão sofascore6 iniciada — uso mensal atual: %d/%d ===",
             sf6.used_this_month(), sf6.MONTHLY_LIMIT)

    for season in args.seasons:
        ingest_season(season, inspect=args.inspect)

    log.info("=== Ingestão sofascore6 concluída — uso mensal: %d/%d ===",
             sf6.used_this_month(), sf6.MONTHLY_LIMIT)


if __name__ == "__main__":
    main()
