"""
Cliente RapidAPI "SofaScore" (sofascore6.p.rapidapi.com) — fonte alternativa de
resultados do Brasileirão, usada só quando a API pública do Sofascore
(api.sofascore.com, ver api_sofascore.py) está bloqueada (Cloudflare) no
ambiente e o fallback sportapi7 também não está disponível.

Plano gratuito (BASIC): 250 requisições/MÊS — limite RÍGIDO (não é por dia) —
e 1000 req/hora. Por isso este cliente só busca resultados (fixtures-only):
estatísticas/escalações/incidentes por partida consumiriam a cota em poucos
jogos. Usa os endpoints paginados "season matches finished/upcoming" (poucas
chamadas por temporada) em vez de uma chamada por rodada, e mantém um contador
de uso mensal em disco pra nunca estourar o limite.

IMPORTANTE — parser não validado: os nomes de campo usados em `parse_match`
são uma estimativa (baseada no padrão do Sofascore público), já que não há
assinatura ativa pra testar uma resposta real no momento em que este módulo
foi escrito. Rode `ingest_sofascore6.py --inspect` antes de confiar nos dados
e ajuste `parse_match`/`_extract_items` conforme o JSON real do provedor.
"""
import json
import time
import logging
import datetime
from pathlib import Path
from datetime import date

import truststore; truststore.inject_into_ssl()
import requests

from config import API_FOOTBALL_KEY, API_CACHE_DIR, CURRENT_SEASON
from api_sofascore import SEASON_IDS, _norm

log = logging.getLogger(__name__)

HOST = "sofascore6.p.rapidapi.com"
BASE = f"https://{HOST}/api/sofascore/v1"
HEADERS = {"x-rapidapi-key": API_FOOTBALL_KEY, "x-rapidapi-host": HOST}

TOURNAMENT_ID = 325  # Brasileirão Série A — mesmo id do Sofascore público

_INTERVAL = 2.0  # seg entre chamadas (free tier permite 1000 req/hora)

MONTHLY_LIMIT  = 250
SAFETY_MARGIN  = 20   # para de chamar a rede esta quantidade de requisições antes do limite oficial
_USAGE_FILE    = API_CACHE_DIR / "sofascore6_usage.json"


# ── controle de cota mensal ──────────────────────────────────────────────────

def _usage_key() -> str:
    return date.today().strftime("%Y-%m")


def _load_usage() -> dict:
    if _USAGE_FILE.exists():
        return json.loads(_USAGE_FILE.read_text(encoding="utf-8"))
    return {}


def _bump_usage() -> int:
    usage = _load_usage()
    key = _usage_key()
    usage[key] = usage.get(key, 0) + 1
    _USAGE_FILE.write_text(json.dumps(usage, indent=2), encoding="utf-8")
    return usage[key]


def used_this_month() -> int:
    return _load_usage().get(_usage_key(), 0)


# ── cache + requisição ───────────────────────────────────────────────────────

def _cache_path(slug: str, **params) -> Path:
    pstr = "_".join(f"{k}{v}" for k, v in sorted(params.items()))
    return API_CACHE_DIR / f"sofascore6__{slug}__{pstr}.json"


def _get(path: str, no_cache: bool = False, **params) -> dict:
    if not API_FOOTBALL_KEY:
        raise RuntimeError(
            "API_FOOTBALL_KEY não definida (é a mesma chave de conta RapidAPI "
            "usada pelo sofascore6). Adicione ao .env:\n"
            "  API_FOOTBALL_KEY=sua_chave_rapidapi_aqui"
        )

    slug  = path.strip("/").replace("/", "_")
    cache = _cache_path(slug, **params)
    if cache.exists() and not no_cache:
        log.debug("cache hit: %s", cache.name)
        return json.loads(cache.read_text(encoding="utf-8"))

    used = used_this_month()
    if used >= MONTHLY_LIMIT - SAFETY_MARGIN:
        raise RuntimeError(
            f"Cota mensal do sofascore6 quase esgotada ({used}/{MONTHLY_LIMIT}, "
            f"margem de segurança de {SAFETY_MARGIN}). Nenhuma chamada de rede foi "
            f"feita. Aguarde o próximo mês ou mude de plano."
        )

    url = f"{BASE}/{path.lstrip('/')}"
    log.info("sofascore6 GET %s params=%s (uso mensal: %d/%d)", path, params, used + 1, MONTHLY_LIMIT)
    time.sleep(_INTERVAL)

    r = requests.get(url, headers=HEADERS, params=params, timeout=30)
    r.raise_for_status()
    data = r.json()
    _bump_usage()
    cache.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


# ── endpoints ─────────────────────────────────────────────────────────────────

def get_finished_matches(season: int, page: int = 0) -> dict:
    """Temporada em andamento (CURRENT_SEASON) nunca usa cache: os resultados
    mudam a cada rodada. Temporadas encerradas ficam em cache (dados imutáveis)."""
    sid = SEASON_IDS[season]
    return _get("unique-tournament/season/matches/finished",
                no_cache=(season == CURRENT_SEASON),
                unique_tournament_id=TOURNAMENT_ID, season_id=sid, page=page)


def get_upcoming_matches(season: int, page: int = 0) -> dict:
    sid = SEASON_IDS[season]
    return _get("unique-tournament/season/matches/upcoming",
                no_cache=(season == CURRENT_SEASON),
                unique_tournament_id=TOURNAMENT_ID, season_id=sid, page=page)


def get_standings(season: int, type_: str = "total") -> dict:
    sid = SEASON_IDS[season]
    return _get("unique-tournament/season/standings",
                season_id=sid, unique_tournament_id=TOURNAMENT_ID, type=type_)


def _extract_items(data) -> list[dict]:
    """Extrai a lista de partidas da resposta: confirmado contra uma resposta
    real em 2026-11-28 — normalmente vem na chave "matches" de um dict, com
    "hasNextPage" (bool) indicando se há mais páginas. Quando não há nenhuma
    partida (ex.: "upcoming" de uma temporada já encerrada), o provedor
    retorna uma lista vazia "[]" na raiz em vez do dict — tratado abaixo.
    Mantém chaves alternativas como fallback defensivo caso o formato mude."""
    if isinstance(data, list):
        return data
    for key in ("matches", "data", "events", "results", "items"):
        value = data.get(key)
        if isinstance(value, list):
            return value
    return []


def has_next_page(data) -> bool:
    if isinstance(data, list):
        return False
    return bool(data.get("hasNextPage"))


# ── parser ────────────────────────────────────────────────────────────────────
# Campos confirmados contra uma resposta real do endpoint "season matches
# finished" em 2026-11-28 (ver api_cache/sofascore6__*.json).

def parse_match(ev: dict, season: int) -> dict:
    def g(*keys):
        cur = ev
        for k in keys:
            if not isinstance(cur, dict):
                return None
            cur = cur.get(k)
        return cur

    home = g("homeTeam") or {}
    away = g("awayTeam") or {}
    hs   = g("homeScore")
    as_  = g("awayScore")
    ts   = g("timestamp")
    status = g("status", "type")
    round_ = g("round", "number")

    data_str = hora_str = None
    if isinstance(ts, (int, float)):
        dt = datetime.datetime.utcfromtimestamp(ts)
        data_str, hora_str = dt.strftime("%Y-%m-%d"), dt.strftime("%H:%M")

    gh = hs.get("current") if isinstance(hs, dict) else hs
    ga = as_.get("current") if isinstance(as_, dict) else as_

    return {
        "partida_id":     g("id"),
        "temporada":      season,
        "rodada":         round_,
        "data":           data_str,
        "hora":           hora_str,
        "mandante":       _norm(home.get("name") if isinstance(home, dict) else None),
        "visitante":      _norm(away.get("name") if isinstance(away, dict) else None),
        "mandante_id":    home.get("id") if isinstance(home, dict) else None,
        "visitante_id":   away.get("id") if isinstance(away, dict) else None,
        "gols_mandante":  gh,
        "gols_visitante": ga,
        "status":         status,
        "fonte":          "sofascore6",
    }
