"""
Datensammler für das Research-Terminal.

Zwei Modi (Umgebungsvariable MODE):
  fast     alle 30 Minuten: Indizes, Märkte, Watchlist-Details, Kurse des ganzen Universums, News
  nightly  einmal pro Nacht: Indexlisten aktualisieren, Kennzahlen + Detailseiten für einen Teil
           des Universums (rotierend), Makrodaten, Kalender – danach zusätzlich alles aus "fast"

Ausgabe nach $DATA_DIR (Standard ./data). Ist TERMINAL_PASSWORD gesetzt, wird jede Datei verschlüsselt.
Jede Quelle ist einzeln abgesichert: fällt eine aus, laufen die anderen weiter.
"""
from __future__ import annotations

import base64
import csv
import io
import json
import math
import os
import re
import sys
import time
import traceback
from datetime import datetime, timezone, timedelta
from pathlib import Path
from urllib.parse import quote_plus

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("DATA_DIR") or ROOT / "data").resolve()
TICK = DATA / "tickers"
CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
MODE = (os.environ.get("MODE") or "fast").strip().lower()
NOW = datetime.now(timezone.utc)
T0 = time.time()

HTTP = requests.Session()
HTTP.headers["User-Agent"] = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"


# ----------------------------------------------------------------- helpers
def log(*a):
    print(f"[{datetime.now():%H:%M:%S}]", *a, flush=True)


def clean(x):
    """NaN/inf -> None, numpy -> python, rekursiv."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if hasattr(x, "item") and not isinstance(x, (str, bytes)):
        try:
            x = x.item()
        except Exception:
            pass
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    return x


WARNINGS: list[dict] = []


def safe(fn, default=None, label=""):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        log(f"WARNUNG {label}: {str(e)[:200]}")
        WARNINGS.append({"bereich": label, "fehler": str(e)[:200]})
        return default


def rnd(v, n=4):
    try:
        if v is None:
            return None
        f = float(v)
        return None if math.isnan(f) or math.isinf(f) else round(f, n)
    except Exception:
        return None


def file_safe(sym: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", sym)


def iso_date(ts):
    """Unix-Zeitstempel / Datum -> 'YYYY-MM-DD'."""
    try:
        if ts is None:
            return None
        if isinstance(ts, (int, float)):
            return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
        return str(ts)[:10]
    except Exception:
        return None


# ----------------------------------------------------------------- Verschlüsselung
# Ist das GitHub-Secret TERMINAL_PASSWORD gesetzt, werden alle Daten-Dateien mit
# AES-256-GCM verschlüsselt (Schlüssel per PBKDF2-SHA256 aus dem Passwort).
PASSWORD = os.environ.get("TERMINAL_PASSWORD", "").strip()
KDF_ITER = 250_000
_KEYS: dict[str, bytes] = {}
if PASSWORD:
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

_SALT = os.urandom(16)


def _key(salt: bytes, it: int = KDF_ITER) -> bytes:
    k = base64.b64encode(salt).decode() + str(it)
    if k not in _KEYS:
        _KEYS[k] = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=it).derive(PASSWORD.encode())
    return _KEYS[k]


def encode(obj) -> str:
    raw = json.dumps(clean(obj), ensure_ascii=False, separators=(",", ":"))
    if not PASSWORD:
        return raw
    iv = os.urandom(12)
    ct = AESGCM(_key(_SALT)).encrypt(iv, raw.encode("utf-8"), None)
    b = lambda x: base64.b64encode(x).decode()  # noqa: E731
    return json.dumps({"enc": 1, "iter": KDF_ITER, "salt": b(_SALT), "iv": b(iv), "data": b(ct)})


def save(path: Path, obj, quiet=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(encode(obj), encoding="utf-8")
    if not quiet:
        log("geschrieben:", path.relative_to(DATA))


def load(path: Path, default=None):
    """Liest eine (ggf. verschlüsselte) Datei aus einem früheren Lauf."""
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default
    if isinstance(obj, dict) and obj.get("enc"):
        if not PASSWORD:
            return default
        try:
            key = _key(base64.b64decode(obj["salt"]), int(obj.get("iter", KDF_ITER)))
            raw = AESGCM(key).decrypt(base64.b64decode(obj["iv"]), base64.b64decode(obj["data"]), None)
            return json.loads(raw)
        except Exception:
            log("Hinweis: alte Datei mit anderem Passwort, wird neu erstellt:", path.name)
            return default
    return obj


# ----------------------------------------------------------------- Stimmung
HALF_LIFE_DAYS = 3.0
WINDOW_DAYS = 14


class Sentiment:
    """FinBERT (ProsusAI/finbert): Wahrscheinlichkeit positiv/neutral/negativ je Schlagzeile."""

    def __init__(self):
        self.pipe = None
        try:
            from transformers import pipeline

            self.pipe = pipeline("text-classification", model=CFG.get("sentiment_model", "ProsusAI/finbert"),
                                 truncation=True, max_length=128, top_k=None)
            log("FinBERT geladen")
        except Exception as e:  # noqa: BLE001
            log("FinBERT nicht verfügbar – Stimmung wird übersprungen:", e)

    def score(self, texts: list[str]) -> list[dict]:
        if not self.pipe or not texts:
            return [{"label": "n/a", "score": None, "value": 0.0} for _ in texts]
        out = []
        for i in range(0, len(texts), 32):
            for r in self.pipe(texts[i:i + 32]):
                p = {d["label"].lower(): d["score"] for d in (r if isinstance(r, list) else [r])}
                pos, neg, neu = p.get("positive", 0.0), p.get("negative", 0.0), p.get("neutral", 0.0)
                lab = max(("positive", pos), ("negative", neg), ("neutral", neu), key=lambda t: t[1])[0]
                out.append({"label": lab, "score": round(max(pos, neg, neu), 3), "value": round(pos - neg, 3),
                            "p": [round(pos, 3), round(neu, 3), round(neg, 3)]})
        return out


def aggregate_sentiment(items: list[dict]) -> dict:
    """Zeitgewichteter Durchschnitt: Halbwertszeit 3 Tage, nur die letzten 14 Tage."""
    num = den = 0.0
    pos = neg = neu = n = 0
    for it in items:
        s = it.get("sentiment") or {}
        if s.get("score") is None:
            continue
        age = 0.0
        try:
            age = max(0.0, (NOW - datetime.fromisoformat(str(it.get("published")).replace("Z", "+00:00"))).total_seconds() / 86400)
        except Exception:
            age = WINDOW_DAYS / 2
        if age > WINDOW_DAYS:
            continue
        w = 0.5 ** (age / HALF_LIFE_DAYS)
        num += w * s["value"]
        den += w
        n += 1
        pos += s["label"] == "positive"
        neg += s["label"] == "negative"
        neu += s["label"] == "neutral"
    return {"score": rnd(num / den, 3) if den else None, "n": n, "pos": pos, "neg": neg, "neu": neu}


# ----------------------------------------------------------------- yfinance
import yfinance as yf  # noqa: E402


def history_block(syms: list[str], period="1y", interval="1d", chunk=150) -> dict[str, pd.Series]:
    """Lädt Schlusskurse für viele Ticker, in Paketen."""
    out = {}
    syms = list(dict.fromkeys(syms))
    for i in range(0, len(syms), chunk):
        part = syms[i:i + chunk]
        try:
            df = yf.download(part, period=period, interval=interval, auto_adjust=False, progress=False,
                             group_by="ticker", threads=True, timeout=30)
        except Exception as e:  # noqa: BLE001
            log("WARNUNG Download:", str(e)[:150])
            continue
        for s in part:
            try:
                col = df[s]["Close"] if len(part) > 1 else df["Close"]
                if isinstance(col, pd.DataFrame):
                    col = col.iloc[:, 0]
                col = col.dropna()
                if len(col):
                    out[s] = col
            except Exception:
                pass
        if len(syms) > chunk:
            log(f"  Kurse {min(i + chunk, len(syms))}/{len(syms)}")
            time.sleep(1.5)
    return out


def quote_row(sym, name, closes: pd.Series | None, extra=None):
    row = {"sym": sym, "name": name, "price": None, "chg": None, "chgPct": None,
           "ytd": None, "y1": None, "spark": []}
    if closes is not None and len(closes) >= 2:
        last, prev = float(closes.iloc[-1]), float(closes.iloc[-2])
        row.update(price=rnd(last), chg=rnd(last - prev), chgPct=rnd((last / prev - 1) * 100, 3))
        ytd_base = closes[closes.index.year < NOW.year]
        if len(ytd_base):
            row["ytd"] = rnd((last / float(ytd_base.iloc[-1]) - 1) * 100, 2)
        row["y1"] = rnd((last / float(closes.iloc[0]) - 1) * 100, 2)
        row["spark"] = [rnd(v, 3) for v in closes.iloc[-60:].tolist()]
        row["date"] = closes.index[-1].strftime("%Y-%m-%d")
        row["hi52"], row["lo52"] = rnd(closes.max()), rnd(closes.min())
    if extra:
        row.update(extra)
    return row


def long_pairs(w: pd.Series | None, n=4) -> list:
    """Gesamte Historie für lange Charts: letzte 5 Jahre wöchentlich, davor Monatsende – nur wenn es mehr als 5 Jahre gibt."""
    if w is None or not len(w.dropna()):
        return []
    w = w.dropna()
    cut = w.index[-1] - pd.DateOffset(years=5)
    if w.index[0] > cut - pd.DateOffset(days=60):
        return []
    old = w[w.index < cut]
    old = old.groupby([old.index.year, old.index.month]).tail(1)
    return series_pairs(pd.concat([old, w[w.index >= cut]]), n)


def series_pairs(s: pd.Series | None, n=4):
    if s is None:
        return []
    return [[d.strftime("%Y-%m-%d"), rnd(v, n)] for d, v in s.dropna().items()]


# ----------------------------------------------------------------- SEC EDGAR
SEC_TAGS = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet"],
    "grossProfit": ["GrossProfit"],
    "operatingIncome": ["OperatingIncomeLoss"],
    "netIncome": ["NetIncomeLoss", "ProfitLoss"],
    "eps": ["EarningsPerShareDiluted", "EarningsPerShareBasic"],
    "totalAssets": ["Assets"],
    "totalLiabilities": ["Liabilities"],
    "equity": ["StockholdersEquity",
               "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue"],
    "longTermDebt": ["LongTermDebtNoncurrent", "LongTermDebt"],
    "operatingCashflow": ["NetCashProvidedByUsedInOperatingActivities"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment"],
    "dividendsPaid": ["PaymentsOfDividends", "PaymentsOfDividendsCommonStock"],
}
INSTANT = {"totalAssets", "totalLiabilities", "equity", "cash", "longTermDebt"}


class Edgar:
    def __init__(self):
        self.h = {"User-Agent": CFG.get("sec_user_agent", "research terminal contact@example.com")}
        self.map = safe(self._load_map, {}, "SEC Tickerliste")

    def _load_map(self):
        r = requests.get("https://www.sec.gov/files/company_tickers.json", headers=self.h, timeout=30)
        r.raise_for_status()
        return {v["ticker"].upper(): str(v["cik_str"]).zfill(10) for v in r.json().values()}

    def financials(self, sym: str):
        cik = self.map.get(sym.upper().replace("-", "."), self.map.get(sym.upper()))
        if not cik:
            return None
        time.sleep(0.15)  # SEC erlaubt max. 10 Anfragen/Sekunde
        r = requests.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json", headers=self.h, timeout=60)
        r.raise_for_status()
        facts = r.json().get("facts", {})
        gaap = facts.get("us-gaap", {})
        self.last_gaap = (sym, gaap)
        res: dict[str, dict[int, float]] = {}
        eps_filed: dict[int, str] = {}
        for key, tags in SEC_TAGS.items():
            for tag in tags:
                node = gaap.get(tag)
                if not node:
                    continue
                units = node.get("units", {})
                vals = units.get("USD") or units.get("USD/shares") or next(iter(units.values()), [])
                series: dict[int, tuple[str, float]] = {}
                for f in vals:
                    if f.get("form") not in ("10-K", "10-K/A", "20-F", "40-F"):
                        continue
                    end = f.get("end")
                    if not end:
                        continue
                    if key not in INSTANT:
                        st = f.get("start")
                        if not st:
                            continue
                        days = (datetime.fromisoformat(end) - datetime.fromisoformat(st)).days
                        if not 340 <= days <= 380:
                            continue
                    yr = int(end[:4])
                    filed = f.get("filed", "")
                    if yr not in series or filed > series[yr][0]:
                        series[yr] = (filed, f["val"])
                if series:
                    merged = res.setdefault(key, {})
                    for yr, (fd, v) in series.items():
                        if yr not in merged and key == "eps":
                            eps_filed[yr] = fd
                        merged.setdefault(yr, v)  # erster passender Tag hat Vorrang
            # nächstes Feld
        if not res:
            return None
        years = sorted({y for s in res.values() for y in s})[-10:]
        out = {"source": "SEC EDGAR (10-K)", "currency": "USD", "years": years}
        for key, s in res.items():
            out[key] = [s.get(y) for y in years]
        if eps_filed:
            out["epsFiled"] = [eps_filed.get(y) for y in years]
        if "operatingCashflow" in out and "capex" in out:
            out["freeCashflow"] = [None if a is None or b is None else a - b
                                   for a, b in zip(out["operatingCashflow"], out["capex"])]
        return out


Q_TAGS = {"revenue": SEC_TAGS["revenue"], "netIncome": SEC_TAGS["netIncome"],
          "operatingIncome": SEC_TAGS["operatingIncome"], "eps": SEC_TAGS["eps"]}


def edgar_quarterly(gaap: dict, n=16):
    """Quartalswerte aus 10-Q/10-K; viertes Quartal = Geschäftsjahr minus Q1–Q3."""
    out: dict[str, dict[str, float]] = {}
    for key, tags in Q_TAGS.items():
        for tag in tags:
            node = gaap.get(tag)
            if not node:
                continue
            units = node.get("units", {})
            vals = units.get("USD") or units.get("USD/shares") or next(iter(units.values()), [])
            q, fy = {}, []
            for f in vals:
                if f.get("form") not in ("10-Q", "10-K", "10-Q/A", "10-K/A") or not f.get("start") or not f.get("end"):
                    continue
                st, en = datetime.fromisoformat(f["start"]), datetime.fromisoformat(f["end"])
                days = (en - st).days
                if 80 <= days <= 100:
                    k = en.strftime("%Y-%m-%d")
                    if k not in q or f.get("filed", "") > q[k][0]:
                        q[k] = (f.get("filed", ""), float(f["val"]), st)
                elif 340 <= days <= 380:
                    fy.append((st, en, float(f["val"])))
            for st, en, v in fy:  # Q4 ableiten
                k = en.strftime("%Y-%m-%d")
                if k in q:
                    continue
                inside = [x for kk, x in q.items() if x[2] >= st - timedelta(days=5) and datetime.fromisoformat(kk) <= en]
                if len(inside) == 3:
                    q[k] = ("derived", v - sum(x[1] for x in inside), en - timedelta(days=91))
            if q:
                for k, (_, v, _) in q.items():
                    out.setdefault(k, {}).setdefault(key, v)
                break
    if not out:
        return None
    ends = sorted(out)[-n:]
    lab = lambda e: f"{e[:4]}-Q{(int(e[5:7]) - 1) // 3 + 1}"  # noqa: E731
    return {"source": "SEC EDGAR (10-Q/10-K)", "currency": "USD", "periods": [lab(e) for e in ends], "ends": ends,
            **{k: [out[e].get(k) for e in ends] for k in Q_TAGS}}


def yahoo_quarterly(t: yf.Ticker):
    q = t.quarterly_income_stmt
    if q is None or q.empty:
        return None
    cols = sorted(q.columns)[-8:]

    def pick(names):
        for n in names:
            if n in q.index:
                return [rnd(q.at[n, c], 4) if c in q.columns else None for c in cols]
        return [None] * len(cols)
    return {"source": "Yahoo Finance", "currency": safe(lambda: t.fast_info["currency"], None, "Währung"),
            "periods": [f"{c.year}-Q{(c.month - 1) // 3 + 1}" for c in cols], "ends": [c.strftime("%Y-%m-%d") for c in cols],
            "revenue": pick(["Total Revenue", "Operating Revenue"]), "netIncome": pick(["Net Income", "Net Income Common Stockholders"]),
            "operatingIncome": pick(["Operating Income", "EBIT"]), "eps": pick(["Diluted EPS", "Basic EPS"])}


def earnings_surprises(t: yf.Ticker, n=12):
    df = t.get_earnings_dates(limit=n + 4)
    if df is None or df.empty:
        return []
    out = []
    for d, r in df.iterrows():
        est, rep = r.get("EPS Estimate"), r.get("Reported EPS")
        sur = r.get("Surprise(%)")
        out.append({"d": pd.Timestamp(d).strftime("%Y-%m-%d"), "est": rnd(est, 3), "rep": rnd(rep, 3),
                    "sur": rnd(sur, 2) if sur is not None and not (isinstance(sur, float) and math.isnan(sur)) else None})
    return sorted(out, key=lambda x: x["d"])[-n:]


def yahoo_financials(t: yf.Ticker):
    """Fallback (und für Nicht-US-Titel): Jahresabschlüsse aus Yahoo."""
    inc, bal, cf = t.financials, t.balance_sheet, t.cashflow
    if inc is None or inc.empty:
        return None
    cols = sorted(set(inc.columns) | set(bal.columns if bal is not None else []))[-6:]
    years = [c.year for c in cols]

    def pick(df, names):
        if df is None or df.empty:
            return [None] * len(cols)
        for n in names:
            if n in df.index:
                return [rnd(df.at[n, c], 2) if c in df.columns else None for c in cols]
        return [None] * len(cols)

    out = {
        "source": "Yahoo Finance", "currency": safe(lambda: t.fast_info["currency"], None, "Währung"),
        "years": years,
        "revenue": pick(inc, ["Total Revenue", "Operating Revenue"]),
        "grossProfit": pick(inc, ["Gross Profit"]),
        "operatingIncome": pick(inc, ["Operating Income", "EBIT"]),
        "netIncome": pick(inc, ["Net Income", "Net Income Common Stockholders"]),
        "eps": pick(inc, ["Diluted EPS", "Basic EPS"]),
        "totalAssets": pick(bal, ["Total Assets"]),
        "totalLiabilities": pick(bal, ["Total Liabilities Net Minority Interest"]),
        "equity": pick(bal, ["Stockholders Equity", "Common Stock Equity"]),
        "cash": pick(bal, ["Cash And Cash Equivalents"]),
        "longTermDebt": pick(bal, ["Long Term Debt"]),
        "operatingCashflow": pick(cf, ["Operating Cash Flow"]),
        "capex": pick(cf, ["Capital Expenditure"]),
        "freeCashflow": pick(cf, ["Free Cash Flow"]),
        "dividendsPaid": pick(cf, ["Cash Dividends Paid", "Common Stock Dividend Paid"]),
    }
    # Yahoo liefert Capex/Dividenden negativ -> als positive Auszahlung zeigen
    for k in ("capex", "dividendsPaid"):
        out[k] = [None if v is None else abs(v) for v in out[k]]
    return out




# ----------------------------------------------------------------- News
def yahoo_news(t: yf.Ticker, sym: str, n: int):
    items = []
    for it in (t.news or [])[:n]:
        c = it.get("content", it)
        title = c.get("title")
        if not title:
            continue
        link = (c.get("canonicalUrl") or {}).get("url") or c.get("link") or (c.get("clickThroughUrl") or {}).get("url")
        prov = (c.get("provider") or {}).get("displayName") or c.get("publisher") or "Yahoo Finance"
        pub = c.get("pubDate") or c.get("displayTime")
        if not pub and it.get("providerPublishTime"):
            pub = datetime.fromtimestamp(it["providerPublishTime"], tz=timezone.utc).isoformat()
        items.append({"title": title, "link": link, "source": prov, "published": pub, "ticker": sym, "via": "Yahoo"})
    return items


def briefing_rates() -> list[dict]:
    """Tagesaktuelle Zinsen fürs Morgen-Briefing (Monatsreihen taugen dafür nicht):
    FRED (täglich), EZB (€STR, AAA-Zinskurve täglich, Einlagensatz) und Österreich ~10J aus den Bundesanleihen der Wiener Börse.
    Nur Werte der letzten 7 Tage; Vortag = vorherige Notierung."""
    start = (NOW - timedelta(days=400)).strftime("%Y-%m-%d")
    lim = pd.Timestamp((NOW - timedelta(days=7)).date())
    out = []

    def add(name, s, unit="%", note=None, fresh=True):
        s = s.dropna()
        if s.empty or (fresh and s.index[-1] < lim):
            return
        ya = s[s.index <= s.index[-1] - pd.DateOffset(years=1)]
        out.append({"name": name, "last": rnd(float(s.iloc[-1]), 3), "prev": rnd(float(s.iloc[-2]), 3) if len(s) > 1 else None,
                    "yearAgo": rnd(float(ya.iloc[-1]), 3) if len(ya) else None, "unit": unit,
                    "date": s.index[-1].strftime("%Y-%m-%d") if fresh else NOW.date().isoformat(), "note": note})
    ecb = lambda k: ecb_series(k, start[:10])  # noqa: E731
    dfr = safe(lambda: ecb("FM/D.U2.EUR.4F.KR.DFR.LEV"), None, "Briefing EZB-Einlagensatz")
    if dfr is not None and len(dfr):
        dfr = dfr[dfr.index <= pd.Timestamp(NOW.date())]
        add("EZB-Einlagensatz (gültig)", pd.concat([dfr, pd.Series([dfr.iloc[-1]], index=[pd.Timestamp(NOW.date())])]), fresh=False)
    for k, n in (("EST/B.EU000A2X2A25.WT", "€STR (Tagesgeld Euro)"), ("YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_2Y", "Euro-Staatsanleihen AAA 2J"),
                 ("YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y", "Euro-Staatsanleihen AAA 10J (Bund-nah)")):
        s_ = safe(lambda: ecb(k), None, f"Briefing {n}")
        if s_ is not None:
            add(n, s_)
    # Österreich ~10J: Bundesanleihe mit Restlaufzeit am nächsten an 10 Jahren (Wiener Börse, eigene Renditeberechnung)
    bd = [b for b in (load(DATA / "bonds.json") or {}).get("rows", []) if b.get("rendite") is not None and 8 <= (b.get("rlz") or 0) <= 12]
    if bd:
        b = min(bd, key=lambda b_: abs(b_["rlz"] - 10))
        hist = load(DATA / "briefing_at10.json") or {}
        hist[NOW.date().isoformat()] = b["rendite"]
        hist = dict(sorted(hist.items())[-400:])
        save(DATA / "briefing_at10.json", hist, quiet=True)
        s_ = pd.Series({pd.Timestamp(k): v for k, v in hist.items()})
        add(f"Österreich ~10J (Bundesanleihe {(b.get('faellig') or '')[:7]})", s_)
        aaa = next((o for o in out if o["name"].startswith("Euro-Staatsanleihen AAA 10J")), None)
        if aaa:
            out.append({"name": "Aufschlag Österreich ggü. Euro-AAA 10J", "last": rnd((b["rendite"] - aaa["last"]) * 100, 1), "prev": None,
                        "yearAgo": None, "unit": "Bp.", "date": NOW.date().isoformat()})
    tnx = safe(lambda: yf.Ticker("^TNX").history(period="13mo")["Close"], None, "Briefing ^TNX")  # Yahoo: tagesaktueller als FRED
    if tnx is not None and len(tnx):
        tnx.index = pd.DatetimeIndex([pd.Timestamp(d.date()) for d in tnx.index])
        add("US-Staatsanleihe 10J", tnx)
    for sid, n, u in (("DFF", "Fed Funds (effektiv)", "%"), ("DGS2", "US-Staatsanleihe 2J", "%"),
                      *((("DGS10", "US-Staatsanleihe 10J", "%"),) if not any(o["name"] == "US-Staatsanleihe 10J" for o in out) else ()),
                      ("BAMLC0A0CM", "Aufschlag Unternehmensanleihen USA (IG)", "%-Pkt."),
                      ("BAMLH0A0HYM2", "Aufschlag Hochzinsanleihen USA", "%-Pkt."), ("BAMLHE00EHYIOAS", "Aufschlag Hochzinsanleihen Euro", "%-Pkt.")):
        s_ = safe(lambda: fred_series(sid, start), None, f"Briefing {sid}")
        if s_ is not None:
            add(n, s_, u)
    log(f"  Briefing-Zinsen: {len(out)} tagesaktuelle Werte")
    return out


def write_briefing(market: dict, movers: list, calendar: dict, rows: list[dict], general: list | None = None):
    """Kompakte Datei fürs Morgen-Briefing: ausschließlich öffentliche Marktdaten (keine Kunden-, keine RR-Inhalte).
    Liegt unverschlüsselt unter data/public/briefing.json, damit die geplante Claude-Aufgabe sie lesen kann."""
    today = NOW.astimezone(timezone(timedelta(hours=1))).date()
    days = {today.isoformat(), (today + timedelta(days=1)).isoformat()}
    by = {r["s"]: r for r in rows}
    ev = [e for e in (calendar or {}).get("events", []) if e.get("d") in days and
          (e.get("t") in ("cb", "mkt") or (e.get("t") == "earn" and (e.get("mcap") or 0) >= 2e10))]
    ra = (load(DATA / "analyst_recent.json", {}) or {}).get("items", [])
    cut = (today - timedelta(days=3)).isoformat()
    big = []
    for a in ra:
        r = by.get(a["s"]) or {}
        ch = (a["pt"] / a["ppt"] - 1) * 100 if a.get("pt") and a.get("ppt") else None
        if a.get("d", "") >= cut and (r.get("mcap") or 0) >= 2e10 and (a.get("act") in ("up", "down") or (ch is not None and abs(ch) >= 10)):
            big.append({**a, "n": a.get("n") or r.get("n"), "chgPt": rnd(ch, 1), "mcapEUR": r.get("mcap")})
    big.sort(key=lambda a: (a.get("d", ""), abs(a.get("chgPt") or 0)), reverse=True)
    # Allgemeine Nachrichten der letzten 36 Stunden mit FinBERT-Einschätzung (englische Schlagzeilen, Google News)
    lim = (NOW - timedelta(hours=36)).isoformat()
    gen = [g for g in (general or []) if (g.get("published") or "") >= lim] or (general or [])[:20]
    gen = sorted(gen, key=lambda g: g.get("published") or "", reverse=True)
    def mood(items):
        sc = [i["sentiment"] for i in items if (i.get("sentiment") or {}).get("score") is not None]
        if not sc:
            return None
        cnt = {k: sum(1 for x in sc if x["label"] == k) for k in ("positive", "neutral", "negative")}
        avg = sum(x["value"] for x in sc) / len(sc)
        return {"n": len(sc), "positiv": cnt["positive"], "neutral": cnt["neutral"], "negativ": cnt["negative"], "schnitt": rnd(avg, 3),
                "tendenz": "positiv" if avg > 0.15 else "negativ" if avg < -0.15 else "gemischt/neutral"}
    topics = {}
    for g in gen:
        topics.setdefault(g.get("topic") or "allgemein", []).append(g)
    hist = aggregate_sentiment(general or []) if general else None
    # Marktbreite und Sektoren heute (Universum, ab 2 Mrd. € Marktwert)
    live = [r for r in rows if r.get("chg") is not None and (r.get("mcap") or 0) >= 2e9]
    breite = None
    if live:
        up = sum(1 for r in live if r["chg"] > 0)
        breite = {"titel": len(live), "steigend": up, "fallend": sum(1 for r in live if r["chg"] < 0),
                  "median": rnd(float(pd.Series([r["chg"] for r in live]).median()), 2)}
    sek = {}
    for r in live:
        if r.get("sec"):
            sek.setdefault(r["sec"], []).append(r["chg"])
    sektoren = sorted([{"sektor": k, "median": rnd(float(pd.Series(v).median()), 2), "n": len(v)} for k, v in sek.items() if len(v) >= 10],
                      key=lambda x: x["median"], reverse=True)
    zinsen = safe(briefing_rates, [], "Briefing-Zinsen")
    out = {
        "updated": NOW.isoformat(), "hinweis": "Öffentliche Marktdaten aus dem Research-Terminal (Yahoo Finance u. a.), verzögert.",
        "zinsen": zinsen,
        "watchlist": [{k: q.get(k) for k in ("sym", "name", "price", "chgPct", "ytd", "date")} for q in market.get("watchlist", [])],
        "news": [{"title": g["title"], "source": g.get("source"), "link": g.get("link"), "published": g.get("published"),
                  "thema": g.get("topic"), "finbert": (g.get("sentiment") or {}).get("label"), "wert": (g.get("sentiment") or {}).get("value")}
                 for g in gen[:25]],
        "stimmung": {"heute": mood(gen), "themen": {k: mood(v) for k, v in topics.items()},
                     "14_tage": hist, "modell": "FinBERT (ProsusAI/finbert) auf englischen Schlagzeilen; Wert = P(positiv) − P(negativ)"},
        "breite": breite, "sektoren": sektoren,
        "indices": [{k: q.get(k) for k in ("sym", "name", "price", "chgPct", "ytd", "date")} for q in market.get("indices", [])],
        "markets": [{k: q.get(k) for k in ("sym", "name", "price", "chgPct", "ytd", "date")} for q in market.get("markets", [])],
        "movers": [{"s": m["s"], "n": m.get("n"), "chg": m.get("chg"), "dir": m.get("dir"),
                    "news": [{"title": x["title"], "source": x.get("source"), "link": x.get("link"),
                              "finbert": (x.get("sentiment") or {}).get("label")} for x in (m.get("news") or [])[:3]]}
                   for m in movers or []],
        "termine": ev[:25],
        "analysten": big[:15],
    }
    path = DATA / "public" / "briefing.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"  Briefing: {len(out['termine'])} Termine, {len(out['analysten'])} Analystenmeldungen")


def mover_news(rows: list[dict], sent: "Sentiment", k=3, min_mcap=5e9) -> list[dict]:
    """Die je 3 stärksten Gewinner und Verlierer des Tages (ab 5 Mrd. € Marktwert) mit ihren Schlagzeilen."""
    cand = [r for r in rows if r.get("chg") is not None and (r.get("mcap") or 0) >= min_mcap]
    cand.sort(key=lambda r: r["chg"])
    pick = [("up", r) for r in reversed(cand[-k:]) if r["chg"] > 0] + [("down", r) for r in cand[:k] if r["chg"] < 0]
    out = []
    for d, r in pick:
        items = safe(lambda: yahoo_news(yf.Ticker(r["s"]), r["s"], 6), [], f"Mover-News {r['s']}")
        if not items:
            items = safe(lambda: google_news(f'"{r.get("n") or r["s"]}" stock', 5, r["s"]), [], f"Mover-Google {r['s']}")
            for it in items:
                it["ticker"] = r["s"]
        items = dedupe(items)[:6]
        for it, sc in zip(items, sent.score([it["title"] for it in items]) if items else []):
            it["sentiment"] = sc
        out.append({"s": r["s"], "n": r.get("n"), "chg": r["chg"], "px": r.get("px"), "cur": r.get("cur"),
                    "dir": d, "news": sorted(items, key=lambda n: n.get("published") or "", reverse=True)})
    log(f"  Top-Mover-News: {len(out)} Titel")
    return out


def google_news(query: str, n: int, tag: str | None = None):
    import feedparser

    url = f"https://news.google.com/rss/search?q={quote_plus(query)}+when:7d&hl=en-US&gl=US&ceid=US:en"
    feed = feedparser.parse(HTTP.get(url, timeout=30).content)
    items = []
    for e in feed.entries[:n]:
        title = re.sub(r"\s+-\s+[^-]+$", "", e.title)  # " - Quelle" abschneiden
        src = getattr(getattr(e, "source", None), "title", None) or e.title.rsplit(" - ", 1)[-1]
        pub = None
        if getattr(e, "published_parsed", None):
            pub = datetime(*e.published_parsed[:6], tzinfo=timezone.utc).isoformat()
        items.append({"title": title, "link": e.link, "source": src, "published": pub,
                      "ticker": tag, "topic": None if tag else query, "via": "Google News"})
    return items


def dedupe(items):
    seen, out = set(), []
    for it in items:
        k = re.sub(r"\W+", "", it["title"].lower())[:80]
        if k in seen:
            continue
        seen.add(k)
        out.append(it)
    return out




# ----------------------------------------------------------------- Universum (Indexlisten)
EXCHANGE_SUFFIX = [
    ("amsterdam", ".AS"), ("paris", ".PA"), ("brussels", ".BR"), ("lisbon", ".LS"), ("dublin", ".IR"), ("irish", ".IR"),
    ("xetra", ".DE"), ("deutsche b", ".DE"), ("frankfurt", ".F"), ("borsa italiana", ".MI"), ("milan", ".MI"),
    ("madrid", ".MC"), ("mercado continuo", ".MC"), ("london", ".L"), ("swiss", ".SW"), ("six ", ".SW"),
    ("stockholm", ".ST"), ("copenhagen", ".CO"), ("helsinki", ".HE"), ("oslo", ".OL"), ("vienna", ".VI"), ("wiener", ".VI"),
    ("tokyo", ".T"), ("hong kong", ".HK"), ("toronto", ".TO"), ("asx", ".AX"), ("australian", ".AX"),
    ("korea", ".KS"), ("taiwan", ".TW"), ("singapore", ".SI"), ("shanghai", ".SS"), ("shenzhen", ".SZ"),
    ("national stock exchange of india", ".NS"), ("india", ".NS"), ("johannesburg", ".JO"), ("b3", ".SA"), ("bovespa", ".SA"),
    ("mexic", ".MX"), ("saudi", ".SR"), ("tel aviv", ".TA"), ("warsaw", ".WA"), ("new zealand", ".NZ"), ("indonesia", ".JK"),
    ("thailand", ".BK"), ("malaysia", ".KL"), ("bursa", ".KL"), ("istanbul", ".IS"), ("santiago", ".SN"), ("qatar", ".QA"),
    ("athens", ".AT"), ("prague", ".PR"), ("budapest", ".BD"), ("philippine", ".PS"),
    ("kosdaq", ".KQ"), ("taipei exchange", ".TWO"), ("sao paulo", ".SA"),
    ("nasdaq", ""), ("new york", ""), ("nyse", ""), ("cboe", ""), ("bats", ""),
]
US_FIX = {"BRKB": "BRK-B", "BFB": "BF-B", "LENB": "LEN-B", "HEIA": "HEI-A", "MOGA": "MOG-A", "UHALB": "UHAL-B"}
SECTOR_DE = {"information technology": "Technologie", "technology": "Technologie", "financials": "Finanzen",
             "financial services": "Finanzen", "health care": "Gesundheit", "healthcare": "Gesundheit",
             "consumer discretionary": "Zyklischer Konsum", "consumer cyclical": "Zyklischer Konsum",
             "consumer staples": "Basiskonsum", "consumer defensive": "Basiskonsum", "industrials": "Industrie",
             "communication": "Kommunikation", "communication services": "Kommunikation", "energy": "Energie",
             "materials": "Rohstoffe", "basic materials": "Rohstoffe", "utilities": "Versorger", "real estate": "Immobilien",
             "informationstechnologie": "Technologie", "finanzen": "Finanzen", "gesundheitsversorgung": "Gesundheit",
             "zyklische konsumgüter": "Zyklischer Konsum", "nichtzyklische konsumgüter": "Basiskonsum",
             "industrie": "Industrie", "kommunikation": "Kommunikation", "energie": "Energie", "materialien": "Rohstoffe",
             "versorger": "Versorger", "immobilien": "Immobilien"}


def sector_de(s):
    return SECTOR_DE.get(str(s or "").strip().lower(), s or None)


def yahoo_symbol(ticker: str, exchange: str) -> str | None:
    t = str(ticker or "").strip().upper()
    ex = str(exchange or "").strip().lower()
    if not t or t in ("-", "NAN") or not ex:
        return None
    suf = next((s for k, s in EXCHANGE_SUFFIX if k in ex), None)
    if suf is None:
        return None
    if suf == "":
        return US_FIX.get(t, t.replace(".", "-").replace(" ", "-").replace("/", "-"))
    t = t.rstrip(".").replace(" ", "-").replace("/", "-")
    if suf == ".L":
        t = t.replace(".", "-")
    elif suf != "":
        t = t.replace(".", "-")
    if suf == ".HK" and t.isdigit():
        t = t.zfill(4)
    if suf in (".SS", ".SZ", ".KS") and t.isdigit():
        t = t.zfill(6)
    return t + suf


def ishares_holdings(url: str, label: str) -> list[dict]:
    r = HTTP.get(url, timeout=60, headers={"Accept": "text/csv,application/octet-stream,*/*",
                                           "Referer": url.split(".ajax")[0].rsplit("/", 1)[0] + "/"})
    txt = r.text
    lines = txt.splitlines()
    idx = next((i for i, ln in enumerate(lines[:40]) if re.match(r'^\ufeff?"?(Ticker|Emittententicker)"?[,;]', ln)), None)
    if idx is None:
        snippet = re.sub(r"\s+", " ", txt[:160])
        raise ValueError(f"keine Positionsliste (HTTP {r.status_code}, Antwort beginnt mit: {snippet!r})")
    body = "\n".join(lines[idx:])
    sep = ";" if lines[idx].count(";") > lines[idx].count(",") else ","
    df = pd.read_csv(io.StringIO(body), sep=sep, dtype=str, on_bad_lines="skip")
    df.columns = [c.strip().strip('"').lstrip("﻿") for c in df.columns]
    col = lambda *names: next((c for c in df.columns if c in names), None)  # noqa: E731
    ct, cn = col("Ticker", "Emittententicker"), col("Name")
    cs, ca = col("Sector", "Sektor"), col("Asset Class", "Anlageklasse")
    cl, ce = col("Location", "Standort"), col("Exchange", "Börse")
    out = []
    for _, r in df.iterrows():
        if ca and str(r.get(ca, "")).strip().lower() not in ("equity", "aktien"):
            continue
        sym = yahoo_symbol(r.get(ct), r.get(ce))
        if sym:
            out.append({"s": sym, "n": str(r.get(cn) or sym).strip().title() if str(r.get(cn) or "").isupper() else str(r.get(cn) or sym).strip(),
                        "sec": sector_de(r.get(cs)), "c": (str(r.get(cl)).strip() if cl and r.get(cl) else None), "src": [label]})
    log(f"  {label}: {len(out)} Titel")
    return out


YAHOO_SUFFIXES = tuple(sorted({s for _, s in EXCHANGE_SUFFIX if s}))


def wiki_list(url: str, label: str, suffix: str = "", country: str | None = None, min_rows: int = 15) -> list[dict]:
    """Indexmitglieder aus einer Wikipedia-Tabelle (Spalte Ticker/Symbol)."""
    clean_h = lambda c: re.sub(r"\[.*?\]", "", str(c)).strip()  # noqa: E731
    tables = None
    for attempt, u in enumerate([url, url + ("&" if "?" in url else "?") + "action=render"]):
        try:
            tables = pd.read_html(io.StringIO(HTTP.get(u, timeout=60).text))
            break
        except ValueError:  # Wikipedia liefert bei Last gelegentlich eine Seite ohne Tabellen
            if attempt == 0:
                time.sleep(6)
    if tables is None:
        raise ValueError("No tables found")
    for t in tables:
        if isinstance(t.columns, pd.MultiIndex):
            t.columns = [" ".join(str(x) for x in c if "Unnamed" not in str(x)) for c in t.columns]
        cols = [str(c) for c in t.columns]
        sc = next((c for c in cols if clean_h(c) in ("Symbol", "Ticker", "Ticker symbol", "EPIC", "Code", "Stock code")), None)
        if not sc or len(t) < min_rows:
            continue
        nc = next((c for c in cols if clean_h(c) in ("Security", "Company", "Name", "Company name")), None)
        sec = next((c for c in cols if "ector" in c or "Industry" in c), None)
        out = []
        for _, r in t.iterrows():
            raw = re.sub(r"\[.*?\]", "", str(r[sc])).strip().upper()
            if ":" in raw:  # z. B. "SEHK: 5"
                raw = raw.split(":")[-1].strip()
            if not raw or raw == "NAN":
                continue
            if suffix == ".HK" and raw.isdigit():
                raw = raw.zfill(4)
            if raw.endswith(YAHOO_SUFFIXES):
                sym = raw
            elif suffix:
                sym = raw.rstrip(".").replace(".", "-").replace(" ", "-") + suffix
            else:
                sym = raw.replace(".", "-")
            out.append({"s": sym, "n": str(r[nc]).strip() if nc else sym, "sec": sector_de(r[sec]) if sec else None,
                        "c": country, "src": [label]})
        log(f"  {label}: {len(out)} Titel")
        return out
    raise ValueError("Tabelle nicht gefunden")


_REGIONAL = (".F", ".DU", ".MU", ".BE", ".SG", ".HM", ".HA", ".VI", ".MX", ".BA", ".SN", ".NE", ".CN", ".TI", ".IL")


def isin_to_yahoo(isin: str, ex: str = "") -> str | None:
    """Yahoo-Symbol zu einer ISIN über die Yahoo-Suche; bevorzugt den Heimatbörsenplatz."""
    try:
        q = [x for x in (yf.Search(isin, max_results=8).quotes or []) if x.get("quoteType") in ("EQUITY", "ETF", "MUTUALFUND")]
    except Exception:
        return None
    if not q:
        return None
    syms = [x["symbol"] for x in q]
    want = next((suf for k, suf in EXCHANGE_SUFFIX if k in (ex or "").lower()), None)
    if want is not None:
        hit = next((s_ for s_ in syms if (s_.endswith(want) if want else "." not in s_)), None)
        if hit:
            return hit
    if isin.startswith("US"):
        hit = next((s_ for s_ in syms if "." not in s_), None)
        if hit:
            return hit
    return next((s_ for s_ in syms if not s_.endswith(_REGIONAL)), syms[0])


_UNI_SEARCH = [0]


def xtrackers_universe(src: dict, have: set[str], have_isin: set[str]) -> list[dict]:
    """Zusätzliche Titel aus einer Xtrackers-Positionsliste (z. B. MSCI World), Symbol per ISIN-Suche (Cache)."""
    rows = read_holdings_full({"isin": src["isin"], "ticker": "", "holdings": {"anbieter": "xtrackers"}})
    cache = load(DATA / "isin_yahoo.json") or {}
    out, new = [], 0
    for r in sorted(rows, key=lambda x: -x["w"]):
        isin = (r.get("isin") or "").upper()
        if r["w"] < src.get("min_w", 0) or not isin_ok(isin) or isin in have_isin:
            continue
        c = cache.get(isin)
        if c is None or (not c[0] and (NOW - datetime.fromisoformat(c[1])).days > 60):
            if _UNI_SEARCH[0] <= 0:
                continue
            _UNI_SEARCH[0] -= 1
            c = [isin_to_yahoo(isin, r.get("ex")) or "", NOW.isoformat()]
            cache[isin] = c
            new += 1
            time.sleep(0.2)
        if c[0] and c[0] not in have:
            out.append({"s": c[0], "n": nice_name(r["name"]), "sec": None, "c": None, "src": [src["name"]], "i": isin})
    save(DATA / "isin_yahoo.json", cache, quiet=True)
    log(f"  {src['name']} (Xtrackers): {len(out)} zusätzliche Titel ({new} ISINs neu gesucht)")
    return out


_INV_ISIN: dict[str, str] = {}


def build_universe_list(old: list[dict]) -> list[dict]:
    uc = CFG.get("universe", {})
    found: dict[str, dict] = {}

    def add(items):
        for it in items:
            cur = found.get(it["s"])
            if cur:
                cur["src"] = sorted(set(cur["src"]) | set(it["src"]))
                for k in ("n", "sec", "c", "i"):
                    cur[k] = cur.get(k) or it.get(k)
            else:
                found[it["s"]] = dict(it)

    for src in uc.get("ishares", []):
        add(safe(lambda: ishares_holdings(src["url"], src["name"]), [], f"Indexliste {src['name']}"))
    def with_fallback(fn, label):
        """Zweiter Versuch nach kurzer Pause; schlägt beides fehl, gilt die Liste vom letzten Lauf."""
        res = safe(fn, None, f"Indexliste {label}")
        if not res:
            time.sleep(4)
            res = safe(fn, None, f"Indexliste {label} (2. Versuch)")
        if not res:
            res = [dict(r, src=[label]) for r in old if label in (r.get("src") or [])]
            if res:
                log(f"  {label}: {len(res)} Titel aus dem letzten Lauf übernommen")
        return res or []

    for src in uc.get("wikipedia", []):
        add(with_fallback(lambda: wiki_list(src["url"], src["name"], src.get("suffix", ""), src.get("country")),
                          src["name"]))
    if uc.get("em_korea_taiwan", True):
        add(with_fallback(em_korea_taiwan, "MSCI EM (Korea/Taiwan)"))
    _UNI_SEARCH[0] = int(uc.get("isin_search_per_night", 700))
    have_isin = set((load(DATA / "holdings.json") or {}).get("isin", {}).keys())
    for src in uc.get("xtrackers", []):
        add(with_fallback(lambda: xtrackers_universe(src, set(found), have_isin), src["name"]))
    add([{"s": s, "n": None, "sec": None, "c": None, "src": ["ATX"]} for s in uc.get("extra", [])])
    add([{"s": s, "n": None, "sec": None, "c": None, "src": ["Watchlist"]} for s in CFG.get("watchlist", [])])
    # Aktien aus Themen-ETFs ohne frei abrufbare Positionsliste (Top-Positionen laut Yahoo, aus dem letzten Lauf)
    add([{"s": s, "n": None, "sec": None, "c": None, "src": ["Themen-ETF"]} for s in (load(DATA / "holdings.json") or {}).get("uni_add", [])])
    if len(found) < 100 and old:  # noqa: SIM102
        log("Indexlisten lieferten zu wenig Titel – vorherige Liste wird weiterverwendet")
        add(old)
    return sorted(found.values(), key=lambda x: x["s"])


# ----------------------------------------------------------------- Makro
FRED = [
    # id, Name, Einheit, Transformation, Gruppe, Referenzlinie  – bewusst schlank gehalten
    ("FEDFUNDS", "Fed Funds Rate", "%", None, "Zinsen USA", None),
    ("DGS10", "US-Staatsanleihe 10J", "%", None, "Zinsen USA", None),
    ("CPIAUCSL", "US-Inflation (VPI)", "% J/J", "yoy", "Inflation", 2),
    ("PCEPILFE", "US-Kerninflation (PCE, Fed-Zielgröße)", "% J/J", "yoy", "Inflation", 2),
    ("UNRATE", "US-Arbeitslosenquote", "%", None, "Arbeitsmarkt", None),
    ("A191RL1Q225SBEA", "US-Wirtschaftswachstum (BIP, annualisiert)", "% Q/Q", None, "Wachstum", 0),
    # Risikoaufschläge ggü. Staatsanleihen (ICE BofA, optionsbereinigt)
    ("BAMLC0A0CM", "Aufschlag Unternehmensanleihen USA (Investment Grade)", "%-Pkt.", None, "Kreditaufschläge", None),
    ("BAMLH0A0HYM2", "Aufschlag Hochzinsanleihen USA (High Yield)", "%-Pkt.", None, "Kreditaufschläge", None),
    ("BAMLHE00EHYIOAS", "Aufschlag Hochzinsanleihen Euro (High Yield)", "%-Pkt.", None, "Kreditaufschläge", None),
]
ECB = [
    ("FM/D.U2.EUR.4F.KR.DFR.LEV", "EZB-Einlagensatz", "%", "Zinsen Euroraum"),
    ("FM/M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA", "3M-Euribor", "%", "Zinsen Euroraum"),
    ("IRS/M.AT.L.L40.CI.0000.EUR.N.Z", "Österreich Staatsanleihe 10J", "%", "Staatsanleihen"),
    ("IRS/M.DE.L.L40.CI.0000.EUR.N.Z", "Deutschland Bund 10J", "%", "Staatsanleihen"),
    ("ICP/M.U2.N.000000.4.ANR", "Euroraum-Inflation (HVPI)", "% J/J", "Inflation"),
    ("ICP/M.AT.N.000000.4.ANR", "Österreich-Inflation (HVPI)", "% J/J", "Inflation"),
    ("LFSI/M.I9.S.UNEHRT.TOTAL0.15_74.T", "Euroraum-Arbeitslosenquote", "%", "Arbeitsmarkt"),
]
# EU-Kommission (Eurostat, Datensatz ei_bssi_m_r2): Wirtschaftsstimmung als Ergänzung zu den PMIs
EUROSTAT = [
    ("BS-ESI-I", "Wirtschaftsstimmung ESI", "Index", 100),
]
EUROSTAT_GEO = [("EA20", "Euroraum"), ("AT", "Österreich")]


FRED_STATE = {"fails": 0}


def fred_series(sid: str, start="2000-01-01") -> pd.Series:
    key = os.environ.get("FRED_API_KEY", "").strip()
    if key:
        url = (f"https://api.stlouisfed.org/fred/series/observations?series_id={sid}&api_key={key}"
               f"&file_type=json&observation_start={start}")
        obs = HTTP.get(url, timeout=40).json()["observations"]
        s = pd.Series({pd.Timestamp(o["date"]): pd.to_numeric(o["value"], errors="coerce") for o in obs}).dropna()
        return s.sort_index()
    if FRED_STATE["fails"] >= 2:
        raise RuntimeError("übersprungen (FRED antwortet nicht – Secret FRED_API_KEY anlegen)")
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={start}"
    try:
        txt = HTTP.get(url, timeout=20).text
    except Exception:
        FRED_STATE["fails"] += 1
        raise
    df = pd.read_csv(io.StringIO(txt))
    df.columns = ["date", "v"]
    df["v"] = pd.to_numeric(df["v"], errors="coerce")
    df = df.dropna()
    return pd.Series(df["v"].values, index=pd.to_datetime(df["date"]))


_ECB_CACHE: dict | None = None


def ecb_series(key: str, start="2000-01") -> pd.Series:
    """EZB-Datenportal mit bis zu 3 Versuchen; fällt das Portal aus (z. B. HTTP 503), wird die zuletzt geladene Reihe verwendet."""
    global _ECB_CACHE
    if _ECB_CACHE is None:
        _ECB_CACHE = load(DATA / "ecb_cache.json") or {}
    flow, k = key.split("/", 1)
    url = f"https://data-api.ecb.europa.eu/service/data/{flow}/{k}?format=csvdata&startPeriod={start}"
    err = None
    for i in range(3):
        try:
            r = HTTP.get(url, timeout=30)
            if r.status_code == 200 and "OBS_VALUE" in r.text[:2000]:
                df = pd.read_csv(io.StringIO(r.text))
                s = pd.Series(pd.to_numeric(df["OBS_VALUE"], errors="coerce").values,
                              index=pd.to_datetime(df["TIME_PERIOD"].astype(str), errors="coerce")).dropna()
                s = s[s.index.notna()].sort_index()
                _ECB_CACHE[f"{key}|{start}"] = {"d": [x.strftime("%Y-%m-%d") for x in s.index], "v": [float(x) for x in s.values], "t": NOW.isoformat()}
                save(DATA / "ecb_cache.json", _ECB_CACHE, quiet=True)
                return s
            err = f"HTTP {r.status_code}"
        except Exception as ex:
            err = str(ex)
        time.sleep(3 * (i + 1))
    c = _ECB_CACHE.get(f"{key}|{start}")
    if c and c.get("d"):
        log(f"  EZB {key}: Portal nicht erreichbar ({err}) – letzte Daten vom {c['t'][:10]} verwendet")
        return pd.Series(c["v"], index=pd.to_datetime(c["d"]))
    raise RuntimeError(f"EZB-Portal nicht erreichbar ({err})")


def eurostat_series(indic: str, geo: str) -> pd.Series:
    url = ("https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/ei_bssi_m_r2"
           f"?format=JSON&lang=EN&geo={geo}&indic={indic}&s_adj=SA&sinceTimePeriod=2005-01")
    j = HTTP.get(url, timeout=40).json()
    tidx = j["dimension"]["time"]["category"]["index"]
    vals = j.get("value", {})
    pts = {}
    for lab, pos in tidx.items():
        v = vals.get(str(pos)) if isinstance(vals, dict) else (vals[pos] if pos < len(vals) else None)
        if v is not None:
            pts[pd.Timestamp(lab.replace("M", "-") + "-01" if len(lab) <= 7 else lab)] = float(v)
    if not pts:
        raise ValueError("leer")
    return pd.Series(pts).sort_index()


def manual_series(editions: list[dict] | None = None) -> list[dict]:
    """PMI-Werte aus den Marktupdates und aus manual/pmi.csv."""
    data: dict[str, dict] = {}
    for ed in reversed(editions or []):  # ältere zuerst, neuere überschreiben
        for pt in ed.get("pmi", []) or []:
            try:
                data.setdefault(str(pt["reihe"]).strip(), {})[pd.Timestamp(str(pt["monat"])[:7] + "-01")] = float(pt["wert"])
            except Exception:
                continue
    p = ROOT / "manual" / "pmi.csv"
    rows = [ln for ln in p.read_text(encoding="utf-8-sig").splitlines() if ln.strip() and not ln.lstrip().startswith("#")] \
        if p.exists() else []
    for r in csv.reader(rows[1:] if rows and rows[0].lower().startswith("monat") else rows, delimiter=";"):
        if len(r) < 3:
            continue
        try:
            d = pd.Timestamp(r[0].strip()[:7] + "-01")
            v = float(r[2].strip().replace(",", "."))
        except Exception:
            continue
        data.setdefault(r[1].strip(), {})[d] = v
    out = []
    for name, pts in data.items():
        s = pd.Series(pts).sort_index()
        region = "Euroraum" if "euro" in name.lower() else "USA" if any(k in name.lower() for k in ("usa", "us ", "ism")) \
            else "Österreich" if "österr" in name.lower() else "Deutschland" if "deutsch" in name.lower() else "Global"
        out.append(series_block(s, {"id": "manual:" + name, "name": name, "unit": "Index", "group": "Einkaufsmanager (Marktupdate)",
                                    "region": region, "source": "Marktupdate / eigene Eingabe", "ref": 50}, min_len=1))
    return out


def series_block(s: pd.Series, meta: dict, min_len=2) -> dict:
    s = s.dropna()
    if len(s) < min_len:
        raise ValueError("zu wenig Werte")
    if len(s) > 1500:
        s = s.resample("W").last().dropna()
    s = s[s.index >= pd.Timestamp(NOW.year - 15, 1, 1)]
    last = float(s.iloc[-1])
    prev = float(s.iloc[-2]) if len(s) > 1 else None
    y_ago = s[s.index <= s.index[-1] - pd.DateOffset(years=1)]
    return {**meta, "last": rnd(last, 3), "prev": rnd(prev, 3),
            "yearAgo": rnd(float(y_ago.iloc[-1]), 3) if len(y_ago) else None,
            "date": s.index[-1].strftime("%Y-%m-%d"), "history": series_pairs(s, 3)}


def build_macro():
    out = []
    raw: dict[str, pd.Series] = {}
    for sid, name, unit, tr, grp, ref in FRED:
        def f():
            s = fred_series(sid)
            if tr == "yoy":
                s = (s / s.shift(12) - 1) * 100
            elif tr == "diff":
                s = s.diff()
            return series_block(s, {"id": sid, "name": name, "unit": unit, "group": grp,
                                    "region": ("Euroraum" if "Euro " in name else "USA"), "source": "FRED", "ref": ref})
        r = safe(f, None, f"FRED {sid}")
        if r:
            out.append(r)
    for key, name, unit, grp in ECB:
        region = next((lab for code, lab in ((".AT.", "Österreich"), (".DE.", "Deutschland"), (".IT.", "Italien"),
                                              (".FR.", "Frankreich")) if code in key), "Euroraum")

        def f():
            s = ecb_series(key)
            raw[key] = s
            return series_block(s, {"id": key, "name": name, "unit": unit, "group": grp, "region": region,
                                    "source": "EZB", "ref": 2 if "ICP" in key else None})
        r = safe(f, None, f"EZB {key}")
        if r:
            out.append(r)
    at, de = raw.get("IRS/M.AT.L.L40.CI.0000.EUR.N.Z"), raw.get("IRS/M.DE.L.L40.CI.0000.EUR.N.Z")
    if at is not None and de is not None:
        sp = (at - de).dropna() * 100
        r = safe(lambda: series_block(sp, {"id": "SPREAD_AT_DE", "name": "Renditeaufschlag Österreich ggü. Deutschland",
                                           "unit": "Bp.", "group": "Staatsanleihen", "region": "Österreich",
                                           "source": "EZB (berechnet)", "ref": 0}), None, "Spread AT-DE")
        if r:
            out.append(r)
    for geo, region in EUROSTAT_GEO:
        for indic, name, unit, ref in EUROSTAT:
            def f():
                try:
                    s = eurostat_series(indic, geo)
                except Exception:
                    if geo != "EA20":
                        raise
                    s = eurostat_series(indic, "EA")
                return series_block(s, {"id": f"ESTAT:{indic}:{geo}", "name": f"{name} ({region})", "unit": unit,
                                        "group": "Stimmung", "region": region, "source": "EU-Kommission", "ref": ref})
            r = safe(f, None, f"Eurostat {indic} {geo}")
            if r:
                out.append(r)
    old = (load(DATA / "macro.json", {}) or {}).get("series", [])
    have = {s["id"] for s in out}
    allowed = ({f[0] for f in FRED} | {e[0] for e in ECB} | {"SPREAD_AT_DE"}
               | {f"ESTAT:{i[0]}:{g}" for i in EUROSTAT for g, _ in EUROSTAT_GEO})
    kept = [s for s in old if s.get("id") in allowed and s.get("id") not in have]
    if kept:
        log(f"Makro: {len(kept)} Reihen aus dem letzten erfolgreichen Abruf übernommen")
    save(DATA / "macro.json", {"updated": NOW.isoformat(), "series": out + kept})


def merge_manual_macro(editions: list[dict]):
    """PMI-Reihen aus Marktupdate + pmi.csv in macro.json einsetzen (bei jedem Lauf)."""
    m = load(DATA / "macro.json", None)
    if not m:
        return
    m["series"] = [s for s in m.get("series", []) if not str(s.get("id", "")).startswith("manual:")]
    m["series"] += safe(lambda: manual_series(editions), [], "PMI aus Marktupdate")
    save(DATA / "macro.json", m)


# ----------------------------------------------------------------- Österreichische Bundesanleihen
OEKB_STRIP = "https://www.oekb.at/en/capital-market-services/government-bond-and-atb-auctions/stripping-of-government-bonds-of-the-republic-of-austria.html"
WB_GOV = "https://www.wienerborse.at/en/trading/market-segmentation/bond-market/government-bonds/"


def bond_master() -> list[dict]:
    """Alle umlaufenden Bundesanleihen (OeKB-Liste): ISIN, Kupon, Laufzeitjahre, Volumen."""
    tables = pd.read_html(io.StringIO(HTTP.get(OEKB_STRIP, timeout=40).text))
    t = next(t for t in tables if any("ISIN" in str(c) for c in t.columns))
    t.columns = [str(c) for c in t.columns]
    ci = next(c for c in t.columns if "ISIN" in c)
    cn = next(c for c in t.columns if "Issue" in c or "Emission" in c or "Bezeichnung" in c)
    cv = next((c for c in t.columns if "Outstanding" in c or "Aushaftend" in c), None)
    out = []
    for _, r in t.iterrows():
        isin, name = str(r[ci]).strip(), str(r[cn]).strip()
        if not isin.startswith("AT"):
            continue
        m = re.search(r"(\d+[.,]\d+)\s*%", name)
        y = re.search(r"(\d{4})-(\d{4})", name)
        vol = pd.to_numeric(str(r[cv]).replace(",", ""), errors="coerce") if cv else None
        out.append({"isin": isin, "name": name, "kupon": float(m.group(1).replace(",", ".")) if m else None,
                    "von": int(y.group(1)) if y else None, "bis": int(y.group(2)) if y else None,
                    "volumen": rnd(vol, 2), "gruen": "(G)" in name})
    return out


def wb_prices() -> dict[str, dict]:
    """Kurse der Bundesanleihen von der Wiener Börse (15 Min. verzögert)."""
    page = HTTP.get(WB_GOV, timeout=40).text
    m = re.search(r'href="([^"]*?/en/bonds/\?[^"]*?XVIE_8164[^"]*)"', page)
    if not m:
        raise ValueError("Link zur Kursliste nicht gefunden")
    url = m.group(1).replace("&amp;", "&")
    if url.startswith("/"):
        url = "https://www.wienerborse.at" + url
    prices = {}
    for pg in range(1, 2):  # nur die erste Seite: robots.txt der Wiener Börse sperrt "-page="-Parameter (alle ~35 Bundesanleihen passen darauf)
        html = HTTP.get(url, timeout=40).text
        found = 0
        for t in pd.read_html(io.StringIO(html)):
            cols = [str(c) for c in t.columns]
            if not any("ISIN" in c for c in cols):
                continue
            ci = next(c for c in cols if "ISIN" in c)
            cl = next((c for c in cols if c.startswith("Last") or c.startswith("Letzt")), None)
            cm = next((c for c in cols if "Maturity" in c or "Fälligkeit" in c), None)
            cd = next((c for c in cols if "Date" in c or "Datum" in c), None)
            for _, r in t.iterrows():
                isin = str(r[ci]).strip()
                if not isin.startswith("AT"):
                    continue
                px = pd.to_numeric(str(r[cl]).replace(",", ""), errors="coerce") if cl else None
                mat = pd.to_datetime(str(r[cm]), format="%m/%d/%Y", errors="coerce") if cm else None
                prices[isin] = {"kurs": rnd(px, 3), "faellig": mat.strftime("%Y-%m-%d") if mat is not None and not pd.isna(mat) else None,
                                "zeit": str(r[cd]) if cd else None}
                found += 1
        if found < 50:
            break
    if not prices:
        raise ValueError("keine Kurse in der Liste")
    return prices


# ----------------------------------------------------------------- Raiffeisen Zertifikate (Anlageprodukte)
RZ_BASE = "https://www.raiffeisenzertifikate.at"
RZ_LABELS = ["Basiswert", "Kapitalschutzbetrag", "Partizipationsfaktor", "Cap", "Fixer Zinssatz jährlich", "Zinssatz Gesamtlaufzeit",
             "Startwert", "Basispreis", "Barriere", "Abstand zur Barriere", "Barriere verletzt", "Beobachtung Barriere", "Bonuslevel",
             "Bonusbetrag", "Erster Bewertungstag", "Emissionstag", "Letzter Bewertungstag", "Rückzahlungstermin", "Produkt-Klassifikation",
             "Wertpapier-Typ (Eusipa-Nr.)", "Land / Region Basiswert", "Geeignete Markterwartung", "Währung Produkt", "Rückzahlungsart",
             "Max. Rendite p.a.", "Max. Rendite p.a. bis zum nächsten Bewertungstag", "Emissionspreis", "Max. Rendite Restlaufzeit (%)",
             "Max. Rendite bis zum nächsten Bewertungstag", "Discount (%)", "Nachhaltigkeitspräferenz", "Abstand zum Basispreis",
             "Abstand zum nächsten Auszahlungslevel", "Bonusrendite p.a.", "Bonusrendite Restlaufzeit", "Höchstbetrag", "Bonus-Zertifikat Typ"]


def _html_lines(page: str) -> list[str]:
    import html as _h
    t = re.sub(r"<script.*?</script>|<style.*?</style>", "", page, flags=re.S)
    return [x.strip() for x in _h.unescape(re.sub(r"<[^>]+>", "\n", t)).split("\n") if x.strip()]


def rz_detail(isin: str) -> dict:
    """Eckdaten einer Produktseite (/zertifikat/{ISIN} leitet auf die Detailseite weiter)."""
    L = _html_lines(HTTP.get(f"{RZ_BASE}/zertifikat/{isin}", timeout=60).text)
    i = L.index("Eckdaten") if "Eckdaten" in L else 0
    L = L[i:i + 600]
    out = {}
    for k, ln in enumerate(L):
        if ln in RZ_LABELS and ln not in out:
            for v in L[k + 1:k + 6]:
                if v == ln or v == "Schliessen" or (len(v) > 45 and v.endswith(".")):
                    continue
                out[ln] = v
                break
    return out


def rz_page_row(isin: str) -> dict | None:
    """Listenzeile für ein Zertifikat, das nicht in der öffentlichen Übersicht steht (z. B. regionale Raiffeisen-Produkte):
    Name, Typ, Fälligkeit, Geld/Brief und Datenblatt direkt von der Produktseite."""
    import html as _h
    r = HTTP.get(f"{RZ_BASE}/zertifikat/{isin}", timeout=60)
    page = r.text
    L = _html_lines(page)
    val = lambda k: next((L[i + 1] for i, x in enumerate(L[:-1]) if x == k), None)  # noqa: E731
    pct = lambda v: float(re.sub(r"[^\d,]", "", v).replace(",", ".")) if v and re.search(r"\d", v) else None  # noqa: E731
    name = (val("Name") or "").replace("\xa0", " ")
    if not name:
        return None
    mp = re.search(r'href="(/pdf/[^"]+)"', page)
    typ = re.sub(r"\s*\(\d+\)\s*$", "", val("Wertpapier-Typ (Eusipa-Nr.)") or "")
    return {"isin": isin, "url": r.url, "n": name, "pdf": RZ_BASE + _h.unescape(mp.group(1)) if mp else None, "typ": typ,
            "faellig": val("Rückzahlungstermin") or "", "geld": pct(val("Geld")), "brief": pct(val("Brief")),
            "cur": val("Währung Produkt") or "EUR", "extra": True}


def build_certificates():
    """Alle Anlageprodukte von Raiffeisen Zertifikate (EUR): Liste nachts vollständig, Eckdaten je ISIN rotierend (Cache 30 Tage)."""
    import html as _h
    old = load(DATA / "zertifikate.json") or {}
    det = load(DATA / "rz_details.json") or {}
    rows: dict[str, dict] = {}
    if MODE == "nightly" or not old.get("rows"):
        start = HTTP.get(f"{RZ_BASE}/unsere-zertifikate/anlageprodukte", timeout=60).text
        links: dict[int, str] = {}
        harvest = lambda pg: [links.setdefault(int(n), _h.unescape(u)) for u, n in re.findall(r'href="([^"]*c5081-page=(\d+)[^"]*)"', pg)]  # noqa: E731
        harvest(start)
        seen: set[int] = set()
        while len(seen) < 120:
            todo = [n for n in sorted(links) if n not in seen]
            if not todo:
                break
            n = todo[0]
            seen.add(n)
            try:
                pg = HTTP.get(RZ_BASE + links[n], timeout=60).text
            except Exception as ex:
                log(f"  Zertifikate Seite {n}: {ex}")
                continue
            harvest(pg)
            for tr in pg.split('<tr data-key')[1:]:
                mi = re.search(r'class="sxp-no-ajax anchor isin-link" href="([^"]+)">([A-Z0-9]{12})<', tr)
                if not mi:
                    continue
                tds = [re.sub(r"\s+", " ", _h.unescape(re.sub(r"<[^>]+>", " ", x))).strip() for x in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)]
                pct = re.findall(r"(\d[\d\.]*,\d+)\s*%", tds[4] if len(tds) > 4 else "")
                mpdf = re.search(r'href="(/pdf/[^"]+)"', tr)
                rows[mi.group(2)] = {"isin": mi.group(2), "url": RZ_BASE + mi.group(1), "n": tds[1] if len(tds) > 1 else "",
                                     "pdf": RZ_BASE + _h.unescape(mpdf.group(1)) if mpdf else None,
                                     "typ": tds[2] if len(tds) > 2 else "", "faellig": tds[3] if len(tds) > 3 else "",
                                     "geld": float(pct[0].replace(".", "").replace(",", ".")) if pct else None,
                                     "brief": float(pct[1].replace(".", "").replace(",", ".")) if len(pct) > 1 else None,
                                     "cur": tds[5] if len(tds) > 5 else ""}
            time.sleep(0.4)
        log(f"  Zertifikate: {len(rows)} Anlageprodukte aus {len(seen)} Listenseiten")
    if not rows:
        rows = {r["isin"]: r for r in old.get("rows", []) if not r.get("extra")}
    # Zusätzliche Zertifikate (nicht in der öffentlichen Übersicht, z. B. regionale Produkte) – jedes Mal mit aktuellem Kurs
    nach = safe(nachladen_isins, [], "Nachladen") or []
    for isin in list(dict.fromkeys(CFG.get("zertifikate_extra", []) + nach)):
        if isin not in rows:
            r_ = safe(lambda: rz_page_row(isin), None, f"Zertifikat {isin}")
            if r_:
                rows[isin] = r_
                log(f"  Zusatz-Zertifikat {isin}: {r_['n']} ({r_['typ']}, Brief {r_['brief']})")
                if isin in nach:
                    nachladen_erledigt(isin, f"Als Zertifikat im Terminal: {r_['n']} ({r_['typ']}). Wird ab jetzt täglich mit Kurs geladen.")
    # Fällige Produkte entfernen (falls die Liste sie noch kurz führt); Eckdaten nicht mehr gelisteter Produkte verwerfen
    def _matured(r):
        m = re.match(r"(\d\d)\.(\d\d)\.(\d{4})$", r.get("faellig") or "")
        return bool(m) and datetime(int(m[3]), int(m[2]), int(m[1]), tzinfo=NOW.tzinfo) < NOW.replace(hour=0, minute=0, second=0, microsecond=0)
    n0 = len(rows)
    rows = {k: r for k, r in rows.items() if not _matured(r)}
    det = {k: v for k, v in det.items() if k in rows}
    first = {r["isin"]: r.get("seit") for r in old.get("rows", [])}
    for k, r in rows.items():
        r["seit"] = first[k] if k in first else (NOW.date().isoformat() if old.get("rows") else None)  # None = schon vor Einführung gelistet
    if n0 != len(rows):
        log(f"  Zertifikate: {n0 - len(rows)} fällige entfernt")
    left = 300 if MODE == "nightly" else 25
    for isin in sorted(rows, key=lambda x: det.get(x, {}).get("_d", "")):
        d = det.get(isin) or {}
        stale_bonus = "Bonus" in (rows[isin].get("typ") or "") and d and d.get("_v") != 2  # neue Felder (Bonusrendite) nachladen
        if d.get("_d") and (NOW - datetime.fromisoformat(d["_d"])).days < 7 and not stale_bonus:  # Renditen ändern sich mit dem Kurs: wöchentlich auffrischen
            continue
        if left <= 0:
            break
        left -= 1
        try:
            det[isin] = {**rz_detail(isin), "_d": NOW.isoformat(), "_v": 2}
        except Exception as ex:
            log(f"  Zertifikat {isin}: {ex}")
        time.sleep(0.6)
    num = lambda v: float(re.sub(r"[^\d,\-]", "", v).replace(",", ".")) if v and re.search(r"\d", v) else None  # noqa: E731
    def bonus_calc(r, d):
        """Bonus-Zertifikat ohne Cap (z. B. „Bonus&Wachstum“): Bonusrendite aus Bonusbetrag (% vom Nominale), Briefkurs und Restlaufzeit –
        Mindestrendite, solange die Barriere hält (darüber unbegrenzte Teilnahme)."""
        bb, px = d.get("Bonusbetrag") or "", r.get("brief")
        m = re.match(r"(\d[\d\.]*,\d+)\s*%$", bb.strip())
        rt = re.match(r"(\d\d)\.(\d\d)\.(\d{4})$", d.get("Rückzahlungstermin") or r.get("faellig") or "")
        if not (m and px and rt) or (d.get("Barriere verletzt") or "").lower().startswith("ja"):
            return None, None
        t = (datetime(int(rt[3]), int(rt[2]), int(rt[1]), tzinfo=NOW.tzinfo) - NOW).days / 365.25
        if t < 0.05:
            return None, None
        g = float(m[1].replace(".", "").replace(",", ".")) / px
        return rnd((g ** (1 / t) - 1) * 100, 2), rnd((g - 1) * 100, 2)

    out = []
    for isin, r in rows.items():
        d = det.get(isin) or {}
        kl = d.get("Produkt-Klassifikation", "")
        first_num = lambda *ks: next((num(d.get(k)) for k in ks if num(d.get(k)) is not None), None)  # noqa: E731  („-“ = leer)
        maxp = first_num("Max. Rendite p.a.", "Max. Rendite p.a. bis zum nächsten Bewertungstag", "Bonusrendite p.a.")
        maxr = first_num("Max. Rendite Restlaufzeit (%)", "Max. Rendite bis zum nächsten Bewertungstag", "Bonusrendite Restlaufzeit")
        bonus_min = False
        if maxp is None and "Bonus" in (r.get("typ") or "") and "ohne Cap" in (d.get("Bonus-Zertifikat Typ") or "ohne Cap"):
            bp, br = bonus_calc(r, d)
            if bp is not None:
                maxp, maxr, bonus_min = bp, br, True
        # Kapitalschutz mit Cap (z. B. „Winner 118 %“): Rückzahlung höchstens Schutzbetrag + Partizipation × (Cap − Basispreis) / Startwert
        if maxp is None and r.get("brief"):
            sch, cap_, st_ = num(d.get("Kapitalschutzbetrag")), num(d.get("Cap")), num(d.get("Startwert"))
            bp_, pf_ = num(d.get("Basispreis")) or st_, num(d.get("Partizipationsfaktor"))
            rt_ = re.match(r"(\d\d)\.(\d\d)\.(\d{4})$", d.get("Rückzahlungstermin") or r.get("faellig") or "")
            if sch and cap_ and st_ and bp_ and pf_ and rt_ and cap_ > bp_:
                t_ = (datetime(int(rt_[3]), int(rt_[2]), int(rt_[1]), tzinfo=NOW.tzinfo) - NOW).days / 365.25
                pay = sch + pf_ / 100 * (cap_ - bp_) / st_ * 100
                if t_ > 0.05 and 50 < pay < 400:
                    g_ = pay / r["brief"]
                    maxp, maxr = rnd((g_ ** (1 / t_) - 1) * 100, 2), rnd((g_ - 1) * 100, 2)
        # Discount: max. Rendite gilt nur, wenn der Basiswert bis zum Cap steigt – realistischer ist die Seitwärtsrendite
        # (Basiswert unverändert): Discount ÷ (100 − Discount), höchstens die max. Rendite, auf die Restlaufzeit annualisiert
        seitw = None
        dsc, rt = num(d.get("Discount (%)")), re.match(r"(\d\d)\.(\d\d)\.(\d{4})$", d.get("Rückzahlungstermin") or r.get("faellig") or "")
        if "Discount" in (r.get("typ") or "") and dsc is not None and 0 <= dsc < 90 and rt:
            t = (datetime(int(rt[3]), int(rt[2]), int(rt[1]), tzinfo=NOW.tzinfo) - NOW).days / 365.25
            g = dsc / (100 - dsc) * 100
            if maxr is not None:
                g = min(g, maxr)
            if t > 0.05:
                seitw = rnd(((1 + g / 100) ** (1 / max(t, 0.25)) - 1) * 100, 2)
        out.append({**r, "basis": d.get("Basiswert"), "seitw": seitw, "land": d.get("Land / Region Basiswert"), "klasse": kl,
                    "schutz": num(d.get("Kapitalschutzbetrag")), "kupon": num(d.get("Fixer Zinssatz jährlich")),
                    "barriere": d.get("Barriere"), "abst": num(d.get("Abstand zur Barriere")), "abst_bp": num(d.get("Abstand zum Basispreis")), "verletzt": d.get("Barriere verletzt"),
                    "cap": d.get("Cap"), "beob": d.get("Beobachtung Barriere"), "rueck": d.get("Rückzahlungsart"),
                    "eusipa": d.get("Wertpapier-Typ (Eusipa-Nr.)"), "markt": d.get("Geeignete Markterwartung"),
                    "maxp": maxp, "maxr": maxr, "bonusmin": bonus_min,
                    "maxnext": bool(d.get("Max. Rendite bis zum nächsten Bewertungstag") and not d.get("Max. Rendite Restlaufzeit (%)")),
                    "disc": num(d.get("Discount (%)")), "pai": bool(d.get("Nachhaltigkeitspräferenz")),
                    "dstand": (d.get("_d") or "")[:10] or None,
                    "emission": d.get("Emissionstag"), "detail": bool(d)})
    save(DATA / "rz_details.json", det, quiet=True)
    save(DATA / "zertifikate.json", {"updated": NOW.isoformat(), "quelle": "raiffeisenzertifikate.at", "rows": out})
    log(f"Zertifikate: {len(out)}, mit Eckdaten {sum(1 for r in out if r['detail'])}")


# ----------------------------------------------------------------- Bank- & Wohnbauanleihen (Stammdaten über OpenFIGI)
def openfigi(isins: list[str], cache: dict) -> dict:
    """Stammdaten je ISIN über die öffentliche OpenFIGI-API (Emittent, Kupon, Fälligkeit); Cache 60 Tage."""
    todo = [i for i in isins if not (cache.get(i) and (NOW - datetime.fromisoformat(cache[i]["_d"])).days < 60)]
    for k in range(0, len(todo), 10):
        chunk = todo[k:k + 10]
        try:
            r = HTTP.post("https://api.openfigi.com/v3/mapping", json=[{"idType": "ID_ISIN", "idValue": i} for i in chunk], timeout=40)
            if r.status_code == 429:
                time.sleep(30)
                r = HTTP.post("https://api.openfigi.com/v3/mapping", json=[{"idType": "ID_ISIN", "idValue": i} for i in chunk], timeout=40)
            res = r.json()
        except Exception as ex:
            log(f"  OpenFIGI: {ex}")
            break
        for i, x in zip(chunk, res):
            d = (x.get("data") or [{}])[0] if isinstance(x, dict) else {}
            cache[i] = {"name": d.get("name"), "ticker": d.get("ticker"), "sektor": d.get("marketSector"), "typ": d.get("securityType2"),
                        "boerse": d.get("exchCode"), "_d": NOW.isoformat()}
        time.sleep(2.6)  # ohne API-Schlüssel max. 25 Anfragen pro Minute
    return cache


def parse_bond_ticker(t: str | None) -> tuple[float | None, str | None]:
    """'RFLBTI 2.9 09/07/32' -> (2.9, '2032-09-07')"""
    if not t:
        return None, None
    m = re.search(r"\s(\d+(?:\.\d+)?|\d+ \d/\d+|0)\s+(\d\d)/(\d\d)/(\d\d)\b", t)
    if not m:
        return None, None
    c = m.group(1)
    if " " in c:
        w, fr = c.split(" ")
        a, b = fr.split("/")
        c = float(w) + float(a) / float(b)
    yy = int(m.group(4))
    return float(c), f"{2000 + yy if yy < 70 else 1900 + yy}-{m.group(2)}-{m.group(3)}"


# Anlageklassen für den Asset-Allocation-Baukasten: Gesamtertrags-Indizes in EUR aus ETF-Kursen (Yahoo, monatlich),
# frühe Jahre über ein Ersatz-Papier verkettet (USD-Papiere in EUR umgerechnet)
ALLOC_CLASSES = {
    "geld":  ("Geldmarkt/Liquidität", ["XEON.DE"]),
    "staat": ("Staatsanleihen €", ["EUNH.DE", "EXHF.DE"]),
    "corp":  ("Unternehmens-/Bankanleihen €", ["EUN5.DE", "EXHE.DE"]),
    "hy":    ("Hochzins & Schwellenländer-Anleihen", ["EUNW.DE", "HYG$"]),
    "eu":    ("Aktien Europa", ["EXSA.DE"]),
    "na":    ("Aktien Nordamerika & Pazifik", ["EUNL.DE", "ACWI$"]),
    "em":    ("Aktien Schwellenländer", ["IQQE.DE", "EEM$"]),
    "gold":  ("Gold/Rohstoffe", ["4GLD.DE", "GC=F$"]),
    "sonst": ("Immobilien/Sonstiges", ["IPRP.AS"]),
}


# Verlängerung nach hinten (vor den ETF-Daten): Indexfonds mit langer Historie (Yahoo, inkl. Ausschüttungen) und
# Zinsreihen der OECD über FRED. USD-Anleihefonds werden auf EUR abgesichert gerechnet (+ Zinsdifferenz EUR–USD),
# USD-Aktienfonds ungesichert in EUR umgerechnet. Staatsanleihen: synthetisch aus der deutschen 10J-Rendite (Duration 7).
ALLOC_BACK = {
    "geld":  {"rate": "IR3TIB01DEM156N"},
    "staat": {"yield": "IRLTLT01DEM156N", "dur": 7.0},
    "corp":  {"fund": [("VFICX", 1.0)], "hedge": True},
    "hy":    {"fund": [("VWEHX", 1.0)], "hedge": True},
    "na":    {"msci": True},  # MSCI World: Monatsverlauf des Kursindex, je Kalenderjahr auf die offizielle Gross-Return-Jahresrendite skaliert
    "eu":    {"fund": [("VEURX", 1.0)]},
    "em":    {"fund": [("VEIEX", 1.0)]},
    "gold":  {"gold": True},
}
ALLOC_V = 7
_FRED_M = {}


def _fred_m(sid: str) -> pd.Series:
    """FRED-Reihe als Monatswerte (Monatsanfang), je Lauf nur einmal geladen."""
    if sid not in _FRED_M:
        s_ = fred_series(sid, "1970-01-01")
        _FRED_M[sid] = s_.groupby(s_.index.to_period("M")).last().to_timestamp()
    return _FRED_M[sid]


def _usd_per_eur_lang() -> pd.Series:
    """USD je EUR seit 1971 – vor 1999 als „synthetischer Euro“ (wie MSCI/KAGs): ECU (1979–1998, 1:1 in den Euro getauscht),
    davor der ECU-Währungskorb von 1979 aus den Einzelwährungen, an den ECU-Kurs Ende 1978 angeschlossen."""
    eur = _fred_m("EXUSEU")
    ecu = _fred_m("EXUSEC")
    korb = {"EXGEUS": 0.828, "EXFRUS": 1.15, "EXITUS": 109.0, "EXNEUS": 0.286, "EXBEUS": 3.80, "EXDNUS": 0.217}  # Einheiten je ECU (je USD notiert)
    k = sum(amt / _fred_m(sid) for sid, amt in korb.items()) + 0.0885 * _fred_m("EXUSUK")  # GBP: USD je GBP
    k = k.dropna()
    t0 = ecu.index[0]
    k = k[k.index <= t0] * float(ecu.iloc[0]) / float(k.loc[t0])
    out = eur.combine_first(ecu[ecu.index < eur.index[0]])
    return out.combine_first(k[k.index < t0]).sort_index()


def _alloc_back(df: pd.DataFrame, fx: pd.Series, k: str) -> pd.Series | None:
    """Monatsrenditen in EUR vor Beginn der ETF-Reihen (Index = Monatsanfang wie bei Yahoo)."""
    b = ALLOC_BACK.get(k)
    if not b:
        return None
    if "rate" in b:
        y = _fred_m(b["rate"])
        return (y.shift(1) / 1200).dropna()
    if "yield" in b:
        y = _fred_m(b["yield"])
        return (y.shift(1) / 1200 - b["dur"] * (y - y.shift(1)) / 100).dropna()
    if b.get("gold"):
        g = df["GC=F"].dropna() if "GC=F" in df else None
        try:
            c = pd.read_csv(io.StringIO(HTTP.get("https://raw.githubusercontent.com/datasets/gold-prices/main/data/monthly.csv", timeout=60).text))
            c = pd.Series(c.iloc[:, 1].astype(float).values, index=pd.to_datetime(c.iloc[:, 0].astype(str) + "-01"))
            g = c if g is None or g.empty else c.combine_first(g[g.index > c.index[-1]])  # durchgehende CSV-Reihe (Yahoo hat Monatslücken), Yahoo nur danach
        except Exception as ex:
            log(f"  Allokation Gold-CSV: {ex}")
        return None if g is None else (g / fx).pct_change(fill_method=None).dropna()
    if b.get("msci"):
        jahre = (load(ROOT / "manual" / "msci_world_gross_usd.json") or {}).get("jahre") or {}
        path = None
        for sym in ("^990100-USD-STRD", "^GSPC"):  # Monatsverlauf: MSCI-World-Kursindex, wo nicht vorhanden S&P 500
            if sym in df and df[sym].notna().sum() > 24:
                p_ = df[sym].pct_change(fill_method=None)
                path = p_ if path is None else path.where(path.notna(), p_)
        try:  # vor den Yahoo-Daten: S&P-500-Monatsreihe (Shiller-Daten, seit 1871) als Verlaufsform
            c = pd.read_csv(io.StringIO(HTTP.get("https://raw.githubusercontent.com/datasets/s-and-p-500/main/data/data.csv", timeout=60).text))
            sp = pd.Series(pd.to_numeric(c["SP500"], errors="coerce").values, index=pd.to_datetime(c["Date"])).dropna()
            sp = sp[sp.index >= "1969-01-01"].pct_change(fill_method=None)
            path = sp if path is None else path.combine_first(sp[sp.index < path.dropna().index[0]])
        except Exception as ex:
            log(f"  Allokation S&P-CSV: {ex}")
        if path is None or not jahre:
            return None
        path = path.dropna()
        adj = []
        for y, grp in path.groupby(path.index.year):
            tr = jahre.get(str(y))
            if tr is not None and len(grp) == 12:
                k = ((1 + tr / 100) / float((1 + grp).prod())) ** (1 / 12)  # Dividenden und Abweichungen gleichmäßig auf die Monate verteilen
                adj.append((1 + grp) * k - 1)
        if not adj:
            return None
        r = pd.concat(adj).sort_index()
        usd_eur = (1 / fx).pct_change(fill_method=None)
        return ((1 + r) * (1 + usd_eur.reindex(r.index)) - 1).dropna()
    parts = []
    for sym, w in b["fund"]:
        if sym not in df:
            return None
        parts.append(df[sym].pct_change(fill_method=None) * w)
    r = pd.concat(parts, axis=1).dropna().sum(axis=1)  # nur Monate, in denen alle Bausteine Kurse haben
    usd_eur = (1 / fx).pct_change(fill_method=None)
    if b.get("hedge"):
        eu = _fred_m("IR3TIB01DEM156N").shift(1) / 1200
        us = _fred_m("TB3MS").shift(1) / 1200
        return (r + eu - us).dropna()
    return ((1 + r) * (1 + usd_eur) - 1).dropna()


def build_allocation():
    old = load(DATA / "allokation.json") or {}
    if old.get("updated") and old.get("v") == ALLOC_V and (NOW - datetime.fromisoformat(old["updated"])).days < 7 and MODE != "nightly":
        return
    back_syms = {s for b in ALLOC_BACK.values() for s, _ in b.get("fund", [])} | {"^990100-USD-STRD", "^GSPC"}
    syms = sorted({x.rstrip("$") for _, L in ALLOC_CLASSES.values() for x in L} | {"EURUSD=X"} | back_syms)
    df = yf.download(syms, start="1970-01-01", interval="1mo", auto_adjust=True, progress=False, threads=True, timeout=90)["Close"]
    df = df[df.index <= pd.Timestamp(NOW.date())]
    # EUR/USD: Yahoo, davor FRED (ab 1999 USD je EUR, davor synthetischer Euro: ECU bzw. ECU-Korb)
    fx = df["EURUSD=X"].copy()
    try:
        fl = _usd_per_eur_lang()
        fx = fx.combine_first(fl).sort_index()
    except Exception as ex:
        log(f"  Allokation EUR/USD lang: {ex}")
    fx = fx.ffill().bfill()  # vor 1971: erste Notiz rückwärts
    out = {}
    for k, (lab, L) in ALLOC_CLASSES.items():
        rets = None
        for x in L:  # erstes Papier hat Vorrang, weitere füllen nur frühere Monate
            s_ = df[x.rstrip("$")].copy()
            if x.endswith("$"):
                s_ = s_ / fx.reindex(s_.index)
            r_ = s_.pct_change(fill_method=None)
            rets = r_ if rets is None else rets.where(rets.notna(), r_)
        rets = rets.dropna()
        back = safe(lambda: _alloc_back(df, fx, k), None, f"Allokation Verlängerung {k}")
        src = list(L)
        if back is not None and len(back):
            first = rets.index[0] if len(rets) else back.index[-1] + pd.offsets.MonthBegin(1)
            early = back[back.index < first]
            rets = rets.combine_first(back).sort_index()  # füllt frühere Monate und einzelne Datenlücken der ETF-Reihe
            if len(early):
                src.append("lang:" + ",".join(s for s, _ in ALLOC_BACK[k].get("fund", [])) if ALLOC_BACK[k].get("fund")
                           else "lang:" + (ALLOC_BACK[k].get("rate") or ALLOC_BACK[k].get("yield") or ("MSCI World Gross (Jahre) + Kursverlauf" if ALLOC_BACK[k].get("msci") else "Gold-CSV")))
        # Lücken zwischen Verlängerung und ETF-Reihe nicht überbrücken: nur die zusammenhängende jüngste Strecke
        idx = rets.index
        gaps = [i for i in range(1, len(idx)) if (idx[i].to_period("M") - idx[i - 1].to_period("M")).n > 1]
        if gaps:
            rets = rets.iloc[gaps[-1]:]
        if rets.empty:
            continue
        lvl, v = [], 100.0
        start = rets.index[0] - pd.offsets.MonthBegin(1)
        lvl.append([start.strftime("%Y-%m"), 100.0])
        for d, r in rets.items():
            v *= 1 + float(r)
            lvl.append([d.strftime("%Y-%m"), round(v, 3)])
        out[k] = {"label": lab, "proxy": src, "s": lvl}
        log(f"  Allokation {k}: ab {lvl[0][0]} ({', '.join(src)})")
    if out:
        save(DATA / "allokation.json", {"updated": NOW.isoformat(), "v": ALLOC_V, "klassen": out})
        log(f"Asset-Allokation: {len(out)} Anlageklassen, ab {min(v['s'][0][0] for v in out.values())}")


def nachladen_isins() -> list[str]:
    """ISINs, die Andi aus der Depotanalyse zum Nachladen vorgemerkt hat: offene GitHub-Issues mit dem Label „nachladen“,
    nur vom Repository-Eigentümer. Gemerkt in data/nachladen.json, damit sie nach dem Schließen des Issues bleiben."""
    store = load(DATA / "nachladen.json") or {"isins": {}}
    repo, tok = os.environ.get("GITHUB_REPOSITORY", ""), os.environ.get("GH_TOKEN", "")
    if repo:
        owner = repo.split("/")[0].lower()
        try:
            h = {"Accept": "application/vnd.github+json", **({"Authorization": f"Bearer {tok}"} if tok else {})}
            r = HTTP.get(f"https://api.github.com/repos/{repo}/issues", params={"labels": "nachladen", "state": "open", "per_page": 50}, headers=h, timeout=30)
            for iss in (r.json() if r.status_code == 200 else []):
                if (iss.get("user") or {}).get("login", "").lower() != owner:
                    continue
                for isin in re.findall(r"\b([A-Z]{2}[A-Z0-9]{9}\d)\b", f"{iss.get('title', '')} {iss.get('body') or ''}"):
                    if isin_ok(isin):
                        store["isins"].setdefault(isin, {"seit": NOW.isoformat(), "issue": iss["number"]})
        except Exception as ex:
            log(f"  Nachladen (GitHub-Issues): {ex}")
    save(DATA / "nachladen.json", store, quiet=True)
    return sorted(store["isins"])


def nachladen_erledigt(isin: str, txt: str):
    """Issue zum vorgemerkten Papier mit einer kurzen Notiz schließen."""
    store = load(DATA / "nachladen.json") or {"isins": {}}
    e = store["isins"].get(isin) or {}
    repo, tok = os.environ.get("GITHUB_REPOSITORY", ""), os.environ.get("GH_TOKEN", "")
    if not e.get("issue") or e.get("closed") or not (repo and tok):
        return
    h = {"Accept": "application/vnd.github+json", "Authorization": f"Bearer {tok}"}
    try:
        HTTP.post(f"https://api.github.com/repos/{repo}/issues/{e['issue']}/comments", json={"body": txt}, headers=h, timeout=30)
        HTTP.patch(f"https://api.github.com/repos/{repo}/issues/{e['issue']}", json={"state": "closed"}, headers=h, timeout=30)
        e["closed"] = NOW.isoformat()
        save(DATA / "nachladen.json", store, quiet=True)
    except Exception as ex:
        log(f"  Nachladen {isin}: Issue nicht geschlossen ({ex})")


def build_bank_bonds():
    """Raiffeisen-, Bank- und Wohnbauanleihen: ISINs von den öffentlichen Emissionsseiten der Emittenten, Stammdaten über OpenFIGI."""
    srcs = CFG.get("anleihen_quellen", [])
    man = ROOT / "manual" / "anleihen.json"
    extra = json.loads(man.read_text(encoding="utf-8")).get("anleihen", []) if man.exists() else []
    old = {r["isin"]: r for r in (load(DATA / "anleihen.json") or {}).get("rows", [])}
    found: dict[str, dict] = {}
    for src in srcs:
        try:
            page = HTTP.get(src["url"], timeout=60).text
        except Exception as ex:
            log(f"  Anleihen-Quelle {src.get('emittent')}: {ex}")
            for i, r in old.items():
                if r.get("quelle") == src["url"]:
                    found.setdefault(i, r)
            continue
        lines = _html_lines(page)
        for k, ln in enumerate(lines):
            for isin in re.findall(r"\b([A-Z]{2}[A-Z0-9]{9}[0-9])\b", ln):
                if isin_ok(isin) and isin not in found:
                    txt = " ".join(lines[k:k + 2]) if len(ln) < 20 else ln
                    if src.get("bez_davor"):  # Wiener-Börse-Prospektliste: Bezeichnung steht vor der ISIN, dazwischen „(pdf-file …)“
                        txt = next((x for x in reversed(lines[max(0, k - 10):k]) if len(x) > 25 and not x.startswith("(pdf")
                                    and not re.search(r"[A-Z]{2}[A-Z0-9]{9}\d", x)), "")
                    found[isin] = {"isin": isin, "emittent": src.get("emittent"), "art": src.get("art", "Bankanleihe"),
                                   "bez": re.sub(r"\s+", " ", txt)[:160], "quelle": src["url"]}
    for e in extra:
        found.setdefault(e["isin"], {"isin": e["isin"], "emittent": e.get("emittent"), "art": e.get("art", "Anleihe"),
                                     "bez": e.get("bez", ""), "quelle": "manual/anleihen.json"})
    zert = {r.get("isin") for r in (load(DATA / "zertifikate.json") or {}).get("rows", [])}
    for isin in (load(DATA / "nachladen.json") or {}).get("isins", {}):
        if isin not in zert:
            found.setdefault(isin, {"isin": isin, "emittent": None, "art": "Anleihe", "bez": "", "quelle": "nachgeladen"})
    cache = openfigi(sorted(found), load(DATA / "openfigi.json") or {})
    save(DATA / "openfigi.json", cache, quiet=True)
    rows = []
    for isin, r in found.items():
        f = cache.get(isin) or {}
        if f.get("sektor") and f["sektor"] not in ("Corp", "Govt", "Muni", "Mtge"):
            continue  # z. B. Fonds oder Aktien auf derselben Seite
        kup, fae = parse_bond_ticker(f.get("ticker"))
        if kup is None:
            m = re.search(r"(\d{1,2}(?:[,.]\d{1,3})?)\s?(?:%|per cent)", r.get("bez", ""))
            kup = float(m.group(1).replace(",", ".")) if m else None
        stufen = bool(re.search(r"Stufenzins|Step-Up|\d\s?%\s?-\s?\d", r.get("bez", "")))
        var = bool(re.search(r"[Vv]ario|[Vv]ariabel", r.get("bez", "")))
        if fae and fae < NOW.strftime("%Y-%m-%d"):
            continue  # bereits getilgt
        rows.append({**r, "name": f.get("name") or r.get("emittent"), "ticker": f.get("ticker"), "kupon": kup, "faellig": fae,
                     "stufen": stufen, "variabel": var, "boerse": f.get("boerse"),
                     "wohnbau": "Wohnbau" in (r.get("art") or "") or "WOHNBAU" in (f.get("name") or "").upper()})
    for r in rows:
        if r.get("quelle") == "nachgeladen":
            nachladen_erledigt(r["isin"], f"Als Anleihe im Terminal: {r.get('ticker') or r.get('name')} (Kupon {r.get('kupon')} %, fällig {r.get('faellig')}).")
    save(DATA / "anleihen.json", {"updated": NOW.isoformat(), "quellen": [q["url"] for q in srcs], "rows": sorted(rows, key=lambda x: (x.get("emittent") or "", x.get("faellig") or ""))})
    log(f"Anleihen (Bank/Wohnbau): {len(rows)} aus {len(srcs)} Quellen, {sum(1 for r in rows if r['faellig'])} mit Fälligkeit")


def bond_yield(price: float, coupon: float, maturity: datetime, today: datetime):
    """Rendite auf Verfall (jährlicher Kupon, ACT/ACT), modifizierte Duration. Kurs = Clean-Preis."""
    if not price or not maturity or maturity <= today:
        return None, None
    cfs, d = [], maturity
    while d > today:
        cfs.append(d)
        d = d.replace(year=d.year - 1)
    prev = d
    cfs.reverse()
    accrued = coupon * (today - prev).days / max(1, (cfs[0] - prev).days)
    dirty = price + accrued
    t = [(c - today).days / 365.25 for c in cfs]
    amt = [coupon] * len(cfs)
    amt[-1] += 100

    def pv(y):
        return sum(a / (1 + y) ** ti for a, ti in zip(amt, t))
    lo, hi = -0.05, 0.5
    for _ in range(200):
        mid = (lo + hi) / 2
        if pv(mid) > dirty:
            lo = mid
        else:
            hi = mid
    y = (lo + hi) / 2
    mac = sum(ti * a / (1 + y) ** ti for a, ti in zip(amt, t)) / pv(y)
    return round(y * 100, 3), round(mac / (1 + y), 2)


def build_bonds():
    master = bond_master()
    prices = safe(wb_prices, {}, "Kurse Wiener Börse")
    today = datetime(NOW.year, NOW.month, NOW.day)
    rows = []
    for b in master:
        p = prices.get(b["isin"], {})
        mat = None
        if p.get("faellig"):
            mat = datetime.fromisoformat(p["faellig"])
        y, dur = bond_yield(p.get("kurs"), b["kupon"] or 0.0, mat, today) if mat else (None, None)
        rows.append({**b, **p, "rendite": y, "duration": dur,
                     "rlz": round((mat - today).days / 365.25, 2) if mat else (b["bis"] - NOW.year if b["bis"] else None)})
    rows.sort(key=lambda r: (r["rlz"] is None, r["rlz"] or 0))
    save(DATA / "bonds.json", {"updated": NOW.isoformat(), "rows": rows,
                               "quellen": {"liste": "OeKB (Stripping-Übersicht)", "kurse": "Wiener Börse, 15 Min. verzögert"},
                               "mitKurs": sum(1 for r in rows if r.get("kurs"))})
    log(f"Bundesanleihen: {len(rows)} Titel, {sum(1 for r in rows if r.get('kurs'))} mit Kurs")


# ----------------------------------------------------------------- ETFs
ETF_INDEX = {"IE00B5BMR087": "S&P 500", "IE00BLNMYC90": "S&P 500", "DE0005933931": "DAX", "IE00B53L3W79": "Euro Stoxx 50",
             "IE00BYVQ9F29": "Nasdaq 100", "LU0659579063": "ATX"}


def resolve_etf_tickers(etfs: list[dict]):
    """Fehlende Yahoo-Ticker über die ISIN suchen (Xetra bevorzugt) und merken."""
    cache = load(DATA / "etf_tickers.json", {}) or {}
    for e in etfs:
        if e.get("ticker"):
            continue
        if cache.get(e["isin"]) and (not e.get("try") or cache[e["isin"]] in e["try"]):
            e["ticker"] = cache[e["isin"]]
            continue
        def find():
            syms = list(e.get("try") or [])
            try:
                syms += [q["symbol"] for q in (yf.Search(e["isin"], max_results=10).quotes or []) if q.get("symbol")]
            except Exception:
                pass
            for sym in dict.fromkeys(syms):  # Reihenfolge der Kandidaten aus etfs.json zuerst
                try:
                    h = yf.Ticker(sym).history(period="1mo")["Close"].dropna()
                except Exception:
                    continue
                if len(h) > 5:
                    return sym
            return None
        sym = safe(find, None, f"Tickersuche {e['isin']}")
        log(f"  ETF-Ticker {e['isin']}: {sym or 'nicht gefunden'}")
        if sym:
            e["ticker"] = cache[e["isin"]] = sym
    save(DATA / "etf_tickers.json", cache, quiet=True)


def perf_fields(c: pd.Series | None, w: pd.Series | None) -> dict:
    """Kurs, Tages-/Monats-/YTD-/1J-Performance, Vola, Max. Drawdown, 3J/5J p. a. und Verläufe (für ETFs und Fonds)."""
    row = {}
    if c is not None and len(c) > 2:
        px = float(c.iloc[-1])
        yb = c[c.index.year < NOW.year]
        ret = c.pct_change().dropna()
        peak = c.cummax()
        row.update(px=rnd(px), chg=rnd((px / float(c.iloc[-2]) - 1) * 100, 2),
                   m1=rnd((px / float(c.iloc[-22]) - 1) * 100, 1) if len(c) > 22 else None,
                   ytd=rnd((px / float(yb.iloc[-1]) - 1) * 100, 1) if len(yb) else None,
                   y1=rnd((px / float(c.iloc[0]) - 1) * 100, 1),
                   vola=rnd(float(ret.std()) * (252 ** 0.5) * 100, 1),
                   mdd=rnd(float((c / peak - 1).min()) * 100, 1), hist1y=series_pairs(c),
                   pxd=iso_date(c.index[-1]))
    if w is not None and len(w) > 60:
        pxw = float(w.iloc[-1])
        for yrs, key in ((3, "y3"), (5, "y5")):
            target = w.index[-1] - pd.DateOffset(years=yrs)
            base = w[w.index <= target]
            if not len(base) and (w.index[0] - target).days <= 14:  # Reihe beginnt knapp nach dem Stichtag
                base = w.iloc[:1]
            if len(base):
                row[key] = rnd(((pxw / float(base.iloc[-1])) ** (1 / yrs) - 1) * 100, 1)
        row["hist5y"] = series_pairs(w[w.index >= w.index[-1] - pd.DateOffset(years=5)])
        row["histMax"] = long_pairs(w)
        # Max. Drawdown über die gesamte verfügbare Historie (Wochenkurse) – mit Zeitraum und Erholung
        pk = w.cummax()
        dd = w / pk - 1
        if len(dd) and float(dd.min()) < 0:
            t_lo = dd.idxmin()
            t_hi = w[:t_lo].idxmax()
            after = w[t_lo:]
            rec = after[after >= float(w[t_hi])]
            row.update(mddAll=rnd(float(dd.min()) * 100, 1), mddFrom=iso_date(t_hi), mddTo=iso_date(t_lo),
                       mddRec=iso_date(rec.index[0]) if len(rec) else None, mddSince=iso_date(w.index[0]))
    return row


def _thes_rank(lab: str | None, name: str = "") -> int:
    """Rang für die NAV-Reihe – Vorgabe: Privatkunden-Tranche (R) thesaurierend (T) zuerst.
    0 = (R) T bzw. T ohne Klasse, 1 = (R) VTA/VT, 2 = andere Klasse thesaurierend (RZ, RD, I …), 3 = unbekannt, 4 = Ausschütter."""
    lab = (lab or "").upper().strip()
    if lab:
        parts = lab.split()
        typ, cls = parts[-1], parts[:-1]
        retail = not cls or cls == ["R"]
        if typ == "T":
            return 0 if retail else 2
        if typ in ("VT", "VTA", "VTI"):
            return 1 if retail else 2
        if typ == "A":
            return 4
    n = f" {(name or '').upper()} "
    inst = re.search(r"\((?:I|RZ|RD|S)\)|\bINST", n)
    if re.search(r"\((?:R\) \()?T\)|\bTHES|\bACC\b", n) and not re.search(r"\bVTA?\b", n):
        return 2 if inst else 0
    if re.search(r"\bVTA?\b", n):
        return 2 if inst else 1
    if re.search(r"\(A\)|\bAUSSCH|\bDIS\b|\bINC\b", n):
        return 4
    return 3


def fund_symbols(fonds: list[dict], reps: dict | None = None) -> dict[str, dict]:
    """Yahoo-Symbol (NAV-Reihe „0P…") je Fonds über die Tranchen-ISINs – bevorzugt die thesaurierende Tranche,
    damit Chart und Performance die Gesamtentwicklung zeigen (Ausschütter fallen am Ex-Tag optisch ab).
    Cache; Fehltreffer bzw. nur Ausschütter gefunden -> nach 30 Tagen erneut nach einer T-Tranche suchen."""
    cache = load(DATA / "fund_yahoo.json", {}) or {}
    reps = reps or {}
    left = 240 if MODE == "nightly" else 30
    for f in fonds:
        isins = [i for i in (f.get("isins") or []) if isin_ok(i)]
        if not isins:
            continue
        tlab = {**((reps.get(f["name"]) or {}).get("tlab") or {}), **(f.get("tranchen") or {})}  # Tranchen laut fonds.json haben Vorrang
        order = sorted(isins, key=lambda i: (_thes_rank(tlab.get(i)), isins.index(i)))
        c = cache.get(f["name"]) or {}
        recent = c.get("d") and (NOW - datetime.fromisoformat(c["d"])).days < 30
        if c.get("sym") and c.get("isin") in isins:
            rk = _thes_rank(tlab.get(c["isin"]), c.get("qn", ""))
            # schon thesaurierend, oder bessere Tranche erst kürzlich vergeblich gesucht
            if rk == 0 or (c.get("v") == 3 and recent):  # (R)(T) gefunden bzw. kürzlich vergeblich danach gesucht
                continue
        elif recent and not c.get("sym"):
            continue
        if left <= 0:
            break
        found, best = None, None
        for isin in order[:6]:
            left -= 1
            try:
                qs = yf.Search(isin, max_results=10).quotes or []
            except Exception:
                qs = []
            cands = [q for q in qs if q.get("symbol") and (q["symbol"].startswith("0P") or q.get("quoteType") == "MUTUALFUND")]
            for q in cands:
                try:
                    h = yf.Ticker(q["symbol"]).history(period="1y")["Close"].dropna()
                except Exception:
                    continue
                if len(h) > 150:
                    qn = q.get("longname") or q.get("shortname") or ""
                    found = {"sym": q["symbol"], "isin": isin, "qn": qn, "rk": _thes_rank(tlab.get(isin), qn)}
                    break
            if found and (best is None or found["rk"] < best["rk"]):
                best = found
            if best and best["rk"] == 0:
                break
            found = None
            time.sleep(0.5)
        if not best and c.get("sym") and c.get("isin") in isins:
            best = {k: c[k] for k in ("sym", "isin", "qn") if k in c}
        if best:
            best.pop("rk", None)
            best["lab"] = tlab.get(best["isin"])
        cache[f["name"]] = {**(best or {}), "d": NOW.isoformat(), "v": 3}
        log(f"  Fonds-Kurs {f['name']}: {best['sym'] + ' (' + best['isin'] + ' ' + (best.get('lab') or '') + ')' if best else 'kein NAV bei Yahoo'}")
    save(DATA / "fund_yahoo.json", cache, quiet=True)
    return cache


KEP_SHEET = "https://services.kepler.at/public/services/download/productSheet/{isin}"


def parse_kepler_sheet(pdf: bytes) -> dict:
    """KEPLER-Produktblatt: Fondskennzahlen (Duration, Restlaufzeit, Rendite im Portfolio, Volatilität, Drawdown, Sharpe),
    Kurzporträt (Volumen, Verwaltungsgebühr), Top-5-Positionen – jeweils mit Stichtag."""
    import subprocess
    import tempfile
    txt = ""
    try:  # pdftotext hält die Zeilen zusammen (pypdf zerlegt dieses Layout in Einzelzeichen)
        with tempfile.NamedTemporaryFile(suffix=".pdf") as tf:
            tf.write(pdf)
            tf.flush()
            txt = subprocess.run(["pdftotext", "-layout", tf.name, "-"], capture_output=True, timeout=60, text=True).stdout
    except Exception:
        txt = ""
    if not txt.strip():
        import pypdf
        txt = "\n".join((p.extract_text(extraction_mode="layout") or "") for p in pypdf.PdfReader(io.BytesIO(pdf)).pages)
    t = re.sub(r"[ \t]+", " ", txt)
    num = lambda x: float(x.replace(".", "").replace(",", "."))  # noqa: E731

    def grab(rx):
        m = re.search(rx, t, re.I)
        return num(m.group(1)) if m else None
    out = {"duration": grab(r"Duration\s+(-?\d+,\d+)\s*Jahre"), "rlz": grab(r"Durchschnittliche Restlaufzeit\s+(\d+,\d+)\s*Jahre"),
           "rendite": grab(r"Rendite\s*1?\)?\s*im Portfolio\s+(-?\d+,\d+)\s*%"), "vola5": grab(r"Volatilität \(5 Jahre p\.a\.\)\s+(\d+,\d+)\s*%"),
           "mdd5": grab(r"Maximum Drawdown \(5 Jahre\)\s+(\d+,\d+)\s*%"), "mddall": grab(r"Maximum Drawdown \(seit Auflage\)\s+(\d+,\d+)\s*%"),
           "sharpe5": grab(r"Sharpe-Ratio \(5 Jahre\)\s+(-?\d+,\d+)"), "volumen": grab(r"Fondsvolumen \(in Mio\. EUR\)\s+([\d\.]+,\d+)"),
           "gebuehr": grab(r"Verwaltungsgebühr\s+(\d+,\d+)\s*%"), "aga": grab(r"Ausgabeaufschlag \(AGA\)\s+(\d+,\d+)\s*%")}
    m = re.search(r"FONDSKENNZAHLEN\s+(\d\d\.\d\d\.\d{4})", t)
    out["stand"] = m.group(1) if m else None
    # Fondspreise (tagesaktuell, je Tranche): „AT0000722558 (T)  EUR  208,49“
    m = re.search(r"FONDSPREISE\s+(\d\d\.\d\d\.\d{4})(.*?)(?:LETZTE AUSSCHÜTTUNG|$)", t, re.S)
    if m:
        pr = {i: (lab, num(v)) for i, lab, v in re.findall(r"\b([A-Z]{2}[A-Z0-9]{9}\d)\s*\(([A-Z]{1,3})\)\s+[A-Z]{3}\s+([\d\.]+,\d+)", m.group(2))}
        if pr:
            out["preise"] = {i: v for i, (_, v) in pr.items()}
            out["preis_lab"] = {i: lab for i, (lab, _) in pr.items()}
            out["preis_stand"] = m.group(1)
    m = re.search(r"TOP 5 POSITIONEN\s+(\d\d\.\d\d\.\d{4})(.*?)(?:FONDSPREISE|LETZTE AUSSCHÜTTUNG|$)", t, re.S)
    if m:
        out["top5"] = [[n.strip(), num(w)] for n, w in re.findall(r"\n\s*([^\n]*?[A-Za-z][^\n]*?)\s+(\d{1,2},\d{2})\s*%", m.group(2))][:5]
        out["top5_stand"] = m.group(1)
    return {k: v for k, v in out.items() if v is not None}


def kepler_sheets(fonds: list[dict], reps: dict | None = None) -> dict:
    """Produktblätter aller KEPLER-Fonds (öffentlicher Download der KAG), wöchentlich aktualisiert."""
    cache = load(DATA / "kepler_sheets.json") or {}
    reps = reps or {}
    left = 60 if MODE == "nightly" else 12
    for f in sorted(fonds, key=lambda f_: (cache.get(f_["name"]) or {}).get("checked", "")):
        if f.get("kag") != "KEPLER-FONDS KAG" or not f.get("isins"):
            continue
        c = cache.get(f["name"]) or {}
        if c.get("checked") and (NOW - datetime.fromisoformat(c["checked"])).total_seconds() < 20 * 3600:  # täglich: Fondspreise
            continue
        if left <= 0:
            break
        got = None
        tl = (reps.get(f["name"]) or {}).get("tlab") or {}
        order = sorted(f["isins"], key=lambda i: 0 if tl.get(i) in ("T", "A") else 1 if not tl.get(i) else 2)  # Privatkunden-Tranche zuerst
        for isin in order[:4]:
            left -= 1
            try:
                r = HTTP.get(KEP_SHEET.format(isin=isin), timeout=60)
            except Exception as ex:
                log(f"  Produktblatt {f['name']}: {ex}")
                continue
            if r.status_code == 200 and r.content.startswith(b"%PDF"):
                try:
                    got = {**parse_kepler_sheet(r.content), "url": KEP_SHEET.format(isin=isin)}
                except Exception as ex:
                    log(f"  Produktblatt {f['name']}: nicht lesbar ({ex})")
                break
            time.sleep(0.3)
        cache[f["name"]] = {**(got or {k: v for k, v in c.items() if k != "checked"}), "checked": NOW.isoformat()}
    save(DATA / "kepler_sheets.json", cache, quiet=True)
    log(f"  KEPLER-Produktblätter: {sum(1 for v in cache.values() if v.get('stand'))} Fonds, davon mit Duration {sum(1 for v in cache.values() if v.get('duration') is not None)}")
    return cache


FS_COPY = "https://assets.finanzfluss.de/{sub}/documents/{isin}-factsheet.pdf"


def parse_rcm_factsheet(pdf: bytes) -> dict:
    """Monats-Factsheet der Raiffeisen KAG: Kennzahlen des Anleihenteils (Ø Rendite auf next Call, Duration, Kupon, Restlaufzeit) + Stichtag."""
    import subprocess
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".pdf") as tf:
        tf.write(pdf)
        tf.flush()
        t = subprocess.run(["pdftotext", "-layout", tf.name, "-"], capture_output=True, timeout=60, text=True).stdout
    t = re.sub(r"[ \t]+", " ", t)
    num = lambda x: float(x.replace(".", "").replace(",", "."))  # noqa: E731

    def g(*rx):
        for r in rx:
            m = re.search(r, t, re.I)
            if m:
                return num(m.group(1))
        return None
    st = re.search(r"Stichtag\s+(\d\d\.\d\d\.\d{4})", t)
    top, top_art = [], None
    m = re.search(r"10 größte (Aktien|Anleihe|Fonds)\w*positionen[^\n]*\n(.*?)(?:\n\s*\n\s*\n|Tranchendaten|Struktur nach|$)", t, re.S)
    if m:
        top_art = {"Aktien": "aktie", "Anleihe": "anleihe", "Fonds": "fonds"}[m.group(1)]
        for ln in m.group(2).split("\n"):
            mm = re.match(r"\s*(\S.*?\S)\s{2,}(\d{1,2},\d{2})\s*$", ln) or re.match(r"\s*(\S.*?[A-Za-z].*?)\s+(\d{1,2},\d{2})\s*$", ln)
            if mm and len(top) < 10:
                top.append([mm.group(1).strip(), num(mm.group(2))])
    return {k: v for k, v in {
        "top10": top or None, "top_art": top_art if top else None,
        "y": g(r"Ø\s*Rendite[^\n\d]{0,60}?\(%\)\s*(-?\d+,\d+)"),
        "d": g(r"Ø\s*(?:modifizierte\s*)?Duration[^\n\d]{0,40}?\(Jahre\)\s*(-?\d+,\d+)"),
        "kupon": g(r"Ø\s*Kupon\s*\(%\)\s*(-?\d+,\d+)"),
        "rlz": g(r"Ø\s*Restlaufzeit[^\n\d]{0,40}?\(Jahre\)\s*(\d+,\d+)"),
        "stand": st.group(1) if st else None}.items() if v is not None}


AMUNDI_FS = "https://www.amundi.com/dl/inline/monthly-factsheet/{isin}/DEU/AUT/RETAIL/AMUNDI"


def parse_amundi_factsheet(pdf: bytes) -> dict:
    """Monats-Factsheet der Amundi Austria: Stichtag, Aufteilung (Aktien/Anleihen/Geldmarkt), Duration, Rendite, Ø Rating.
    Duration und Rendite beziehen sich dort auf das Gesamtportfolio – für den Anleihenteil durch dessen Anteil geteilt."""
    import pypdf
    txt = "\n".join((p.extract_text() or "") for p in pypdf.PdfReader(io.BytesIO(pdf)).pages[:4])
    num = lambda x: float(x.replace(".", "").replace(",", "."))
    o = {}
    m = re.search(r"Anzeige\s*\n?\s*(\d\d)/(\d\d)/(20\d\d)", txt)
    if m:
        o["stand"] = f"{m.group(1)}.{m.group(2)}.{m.group(3)}"
    m = re.search(r"(?<!Modifizierte )Duration\s*¹?\s+(-?\d+,\d+)", txt); dur = num(m.group(1)) if m else None
    m = re.search(r"Rendite\s+(-?\d+,\d+)\s?%", txt); ytm = num(m.group(1)) if m else None
    m = re.search(r"Durchschnittsrating\s+([A-D]{1,3}[+-]?)", txt)
    if m:
        o["rating"] = m.group(1)
    # Aufteilung: Prozentwerte stehen vor den Beschriftungen („78,00 % 22,61 % -0,60 % Aktienanteil Anleihenanteil Geldmarkt …“)
    m = re.search(r"((?:-?\d+,\d+ %\s*){2,4})\s*Aktienanteil\s*Anleihenanteil", txt)
    if m:
        v = [num(x) for x in re.findall(r"-?\d+,\d+", m.group(1))]
        o["aktien"], o["anleihen"] = v[0], v[1]
    else:
        for k, lab in (("aktien", "Aktienanteil"), ("anleihen", "Anleihenanteil")):
            m = re.search(lab + r"\s+(-?\d+,\d+)\s?%", txt)
            if m:
                o[k] = num(m.group(1))
    anl = (o.get("anleihen") or 0) / 100
    if dur is not None:
        o["d_fonds"] = dur
    if ytm is not None:
        o["y_fonds"] = ytm
    if anl > 0.9 or not o.get("aktien"):  # reiner Anleihenfonds: Kennzahlen gelten direkt
        o["d"], o["y"] = dur, ytm
    elif anl >= 0.1 and dur is not None:
        o["d"] = round(dur / anl, 2)
        o["y"] = round(ytm / anl, 2) if ytm is not None else None
    return o


def amundi_factsheets(fonds: list[dict]) -> dict:
    cache = load(DATA / "amundi_factsheets.json") or {}
    for f in fonds:
        if "Amundi" not in (f.get("kag") or "") or not f.get("isins"):
            continue
        c = cache.get(f["name"]) or {}
        age = (NOW - datetime.fromisoformat(c["checked"])).total_seconds() / 3600 if c.get("checked") else 1e9
        if age < (168 if c.get("stand") else 1):  # mit Daten wöchentlich, ohne Daten (Fehler) nach einer Stunde erneut
            continue
        isin = f["isins"][0]
        try:
            r = HTTP.get(AMUNDI_FS.format(isin=isin), timeout=60)
            if r.status_code == 200 and r.content[:4] == b"%PDF":
                o = parse_amundi_factsheet(r.content)
                if o.get("stand"):
                    c = {**o, "url": AMUNDI_FS.format(isin=isin), "src": "Factsheet Amundi" + (" (auf den Anleihenteil umgerechnet)" if o.get("aktien") else "")}
        except Exception as ex:
            log(f"  Amundi-Factsheet {f['name']}: {ex}")
        cache[f["name"]] = {**c, "checked": NOW.isoformat()}
    save(DATA / "amundi_factsheets.json", cache, quiet=True)
    log(f"  Amundi-Factsheets: {sum(1 for v in cache.values() if v.get('stand'))} mit Kennzahlen")
    return cache


def rcm_factsheets(fonds: list[dict]) -> dict:
    """Kennzahlen der Raiffeisen-Anleihen- und Mischfonds aus den öffentlichen Factsheet-Kopien (finanzfluss.de, Original der KAG):
    je Fonds die Tranche mit dem jüngsten Stichtag; wöchentlich geprüft."""
    cache = load(DATA / "rcm_factsheets.json") or {}
    reps_ = load(DATA / "fund_reports.json") or {}
    left = 220 if MODE == "nightly" else 90
    for f in fonds:
        if "Raiffeisen" not in (f.get("kag") or "") or not f.get("isins"):
            continue
        if f.get("kat") not in ("Anleihen", "Misch", "Geldmarkt") and (reps_.get(f["name"]) or {}).get("items"):
            continue  # Aktienfonds mit Bericht brauchen das Factsheet nicht (nur Top 10 als Ersatz für fehlende Berichte)
        c = cache.get(f["name"]) or {}
        if c.get("checked") and c.get("fv") == 2 and (NOW - datetime.fromisoformat(c["checked"])).days < 7:
            continue
        if left <= 0:
            break
        best = None
        order = ([c["isin"]] if c.get("isin") in f["isins"] else []) + [i for i in f["isins"][:6] if i != c.get("isin")]
        for isin in order:
            if left <= 0:
                break
            left -= 1
            try:
                r = HTTP.get(FS_COPY.format(sub="hippoverse", isin=isin), timeout=40)
            except Exception:
                continue
            if r.status_code != 200 or not r.content.startswith(b"%PDF"):
                continue
            try:
                kz = parse_rcm_factsheet(r.content)
            except Exception:
                continue
            if kz.get("stand") and (kz.get("y") is not None or kz.get("d") is not None or kz.get("top10")):
                key = lambda k: datetime.strptime(k["stand"], "%d.%m.%Y")  # noqa: E731
                if not best or key(kz) > key(best):
                    best = {**kz, "isin": isin, "url": FS_COPY.format(sub="hippoverse", isin=isin)}
                if (NOW.replace(tzinfo=None) - key(kz)).days < 45:
                    break  # aktuell genug
            time.sleep(0.3)
        cache[f["name"]] = {**(best or {k: v for k, v in c.items() if k != "checked"}), "checked": NOW.isoformat(), "fv": 2}  # fv 2: mit Top 10
    save(DATA / "rcm_factsheets.json", cache, quiet=True)
    log(f"  Raiffeisen-Factsheets: {sum(1 for v in cache.values() if v.get('stand'))} Fonds mit Kennzahlen")
    return cache


VOEIG_LIST = "https://www.voeig.at/voeig/internet_4.nsf/syspages/A4D15CA178A6723BC12575450038A2E0/$file/{ym}_Performanceliste%20Publikum.pdf"
_VOEIG_RE = re.compile(r"^(?P<name>.+?)\s+\((?P<cls>[A-Z]{1,3})\)\s+(?P<typ>A|T|VTA|VTI)\s+EUR\s+RAI\s+(?P<start>\d\d\.\d\d\.\d{4})\s+(?P<aga>\d+,\d{2})(?:\s+(?P<fee>\d+,\d{2}))?.*?\b(?P<isin>AT[A-Z0-9]{9}\d)\s*$")


_VOEIG_ROW = re.compile(r"^(?P<name>.+?)\s+(?P<cur>EUR|USD|CHF|JPY|GBP)\s+(?P<kag>[A-Z0-9]{3})\s+(?P<start>\d\d\.\d\d\.\d{4})\s+(?P<aga>\d+,\d{2})(?:\s+(?P<fee>\d+,\d{2}))?.*?\s(?P<typ2>A|T|VTA|VTI)\s.*?\b(?P<isin>[A-Z]{2}[A-Z0-9]{9}\d)\s*$")
_CLS_RE = re.compile(r"\((?P<cls>[A-Z]{1,3})\)\s*(?P<typ>VTA|VTI|A|T)?(?:\s+(?:EUR|USD|CHF))?\s*$")


def _voeig_rows(txt: str):
    """Zeilen der VÖIG-Performanceliste; lange Namen brechen um – Tranche „(R) A“ steht dann in der Folgezeile."""
    L = txt.splitlines()
    for i, ln in enumerate(L):
        m = _VOEIG_ROW.match(ln.strip())
        if not m:
            continue
        name, nxt = re.sub(r"\s+", " ", m["name"]).strip(), (L[i + 1].strip() if i + 1 < len(L) else "")
        c = _CLS_RE.search(name)
        if not c and nxt and not _VOEIG_ROW.match(nxt) and len(nxt) < 60:
            name = re.sub(r"\s+", " ", f"{name} {nxt}" if not nxt.startswith("(") else f"{name} {nxt}").strip()
            c = _CLS_RE.search(name)
        c2 = re.search(r"\((?P<cls>[A-Z]{1,3})\)\s*\((?P<typ>VTA|VTI|A|T)\)\s*$", name)  # „(R) (T)“
        if c2:
            c = c2
        cls, typ = (c["cls"], c["typ"] or m["typ2"]) if c else ("", m["typ2"])
        base = (name[:c.start()] if c else name).strip()
        yield {"name": base, "cls": cls, "typ": typ, "kag": m["kag"], "start": m["start"], "aga": m["aga"], "fee": m["fee"], "isin": m["isin"]}


def _voeig_kat(nm: str) -> str:
    if re.search(r"Aktien|Equity|Commodities|Energie", nm, re.I):
        return "Aktien"
    if re.search(r"Rent\b|Rent-|Rendite|Bond|Anleihen|Corporates|HighYield|Laufzeitfonds|Mehrwert|Reserve|ShortTerm|Government|Inflation|Yield|Fundamental", nm, re.I):
        return "Anleihen"
    return "Misch"


def auto_rcm_laufzeitfonds() -> list[dict]:
    """Neue Laufzeitfonds der Raiffeisen KAG automatisch erkennen: monatliche Performanceliste der VÖIG (öffentlich, alle österreichischen
    Publikumsfonds mit ISIN, KAG, Tranche, Ausgabeaufschlag, Verwaltungsgebühr). Erfasst „Raiffeisen Laufzeitfonds …“ und „Raiffeisen-Mehrwert …“."""
    old = load(DATA / "auto_fonds.json") or {}
    if old.get("v") == 2 and old.get("checked") and (NOW - datetime.fromisoformat(old["checked"])).days < 7 and MODE != "nightly":
        return old.get("fonds", [])
    txt, ym_ok = None, None
    for back in range(0, 4):
        y, m = NOW.year, NOW.month - back
        while m <= 0:
            y, m = y - 1, m + 12
        ym = f"{y}{m:02d}"
        try:
            r = HTTP.get(VOEIG_LIST.format(ym=ym), timeout=90)
        except Exception:
            continue
        if r.status_code == 200 and r.content.startswith(b"%PDF"):
            import subprocess
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".pdf") as tf:
                tf.write(r.content)
                tf.flush()
                txt = subprocess.run(["pdftotext", "-layout", tf.name, "-"], capture_output=True, timeout=180, text=True).stdout
            ym_ok = ym
            break
    if not txt:
        return old.get("fonds", [])
    funds: dict[str, dict] = {}
    for mm in _voeig_rows(txt):
        if mm["kag"] != "RAI" or not isin_ok(mm["isin"]) or re.search(r"\bABW\b|Abwicklung", mm["name"]):
            continue
        nm = mm["name"]
        lz = bool(re.search(r"Laufzeitfonds|Mehrwert|Defined Outcome|Step Invest", nm))
        yr = re.search(r"\b(20\d\d)\b", nm)
        if lz and yr and int(yr.group(1)) < NOW.year:
            continue  # Laufzeit bereits zu Ende
        kat = _voeig_kat(nm)
        f = funds.setdefault(nm, {"name": nm, "kag": "Raiffeisen KAG", "kat": kat, "aktien": 0 if kat == "Anleihen" else None, "isins": [], "region": None,
                                  "match": nm, "tranchen": {}, "auto": "VÖIG-Performanceliste", "start": mm["start"]})
        if lz:
            f["laufzeit"] = True
            f["laufzeit_bis"] = int(yr.group(1)) if yr else None
        lab = f"{mm['cls']} {mm['typ']}".strip()
        f["tranchen"][mm["isin"]] = lab
        if lab == "R T" or (lab.startswith("R ") and "aga" not in f):
            f["aga"] = float(mm["aga"].replace(",", "."))
            if mm["fee"]:
                f["gebuehr_voeig"] = float(mm["fee"].replace(",", "."))
    for f in funds.values():  # Reihenfolge: (R)(T), (R)(A), dann übrige Klassen
        f["isins"] = sorted(f["tranchen"], key=lambda i: (_thes_rank(f["tranchen"][i]), f["tranchen"][i]))
    out = sorted(funds.values(), key=lambda f: f["name"])
    save(DATA / "auto_fonds.json", {"v": 2, "checked": NOW.isoformat(), "liste": ym_ok, "fonds": out}, quiet=True)
    log(f"  Raiffeisen-Fonds laut VÖIG-Liste {ym_ok}: {len(out)} ({sum(1 for f in out if f.get('laufzeit'))} Laufzeitfonds)")
    return out


def tt_nav(isin: str) -> dict | None:
    """Rücknahmepreis und Wertentwicklung (lfd. Jahr, 1 J., 3 J., OeKB-Methode) von der öffentlichen Fonds-Detailseite (Gewinn/TeleTrader)."""
    import html as _h
    r = HTTP.get(TT_FUND.format(isin=isin), timeout=30)
    if r.status_code != 200:
        return None
    t = re.sub(r"\s+", " ", _h.unescape(re.sub(r"<[^>]+>", " ", r.content.decode("latin-1", "ignore"))))
    if isin not in t:
        return None
    num = lambda x: float(x.replace(".", "").replace(",", "."))  # noqa: E731
    m = re.search(r"Aktuell:\s*([\d\.]+,\d+)", t)
    d = re.search(r"Kurszeit:\s*(\d\d)\.(\d\d)\.(\d{4})", t)
    if not m or not d:
        return None
    out = {"px": num(m.group(1)), "pxd": f"{d.group(3)}-{d.group(2)}-{d.group(1)}"}
    p = re.search(r"Wertentwicklung ytd 1 jahr 3 jahre .*?(-?\d+,\d+|-) (-?\d+,\d+|-) (-?\d+,\d+|-) ISIN:", t)
    if p:
        for k, v in zip(("ytd", "y1", "y3c"), p.groups()):
            if v != "-":
                out[k] = num(v)
    return out


def fonds_catalog() -> tuple[dict, list[dict]]:
    """Fondskatalog = manual/fonds.json + automatisch erkannte RCM-Laufzeitfonds (ohne Doppelte)."""
    cat = json.loads((ROOT / "manual" / "fonds.json").read_text(encoding="utf-8"))
    fonds = cat.get("fonds", [])
    known = {i for f in fonds for i in (f.get("isins") or [])} | {f["name"].lower() for f in fonds}
    auto = safe(auto_rcm_laufzeitfonds, [], "Raiffeisen-Fonds (VÖIG)") or []
    for f in auto:
        m = next((x for x in fonds if x["name"].lower() == f["name"].lower() or set(x.get("isins") or []) & set(f["isins"])), None)
        if m:  # bekannter Fonds: fehlende Tranchen samt Bezeichnung ergänzen (manuelle Angaben haben Vorrang)
            tr = m.setdefault("tranchen", {})
            for i, lab in f["tranchen"].items():
                tr.setdefault(i, lab)
                if i not in m["isins"]:
                    m["isins"].append(i)
            for k in ("aga", "gebuehr_voeig"):
                if f.get(k) is not None and m.get(k) is None:
                    m[k] = f[k]
            continue
        fonds.append(f)
    cat["fonds"] = fonds
    return cat, fonds


def build_funds():
    """Fondskatalog mit NAV-Performance (Yahoo „0P…") und Verwaltungsgebühr aus dem letzten Bericht anreichern."""
    if not (ROOT / "manual" / "fonds.json").exists():
        return
    cat, fonds = fonds_catalog()
    reps = load(DATA / "fund_reports.json", {}) or {}
    syms = safe(lambda: fund_symbols(fonds, reps), {}, "Fonds-Symbole") or {}
    tick = sorted({v["sym"] for v in syms.values() if v.get("sym")})
    d1 = history_block(tick, period="1y") if tick else {}
    w5 = history_block(tick, period="max", interval="1wk") if tick else {}  # gesamte Historie (Drawdown), Chart auf 5 J. gekürzt
    sheets = safe(lambda: kepler_sheets(fonds, reps), {}, "KEPLER-Produktblätter") or {}
    rfs = safe(lambda: rcm_factsheets(fonds), {}, "Raiffeisen-Factsheets") or {}
    rfs.update({k: v for k, v in (safe(lambda: amundi_factsheets(fonds), {}, "Amundi-Factsheets") or {}).items() if v.get("stand")})
    # KEPLER-Rechenwerte aus den Produktblättern sammeln (tagesaktuell) – ergänzen Yahoo, wo dort Kurse fehlen oder hängen
    kn = load(DATA / "kepler_nav.json") or {}
    for ps in sheets.values():
        if ps.get("preise") and ps.get("preis_stand"):
            dd = datetime.strptime(ps["preis_stand"], "%d.%m.%Y").date().isoformat()
            for i, v in ps["preise"].items():
                kn.setdefault(i, {})[dd] = v
    save(DATA / "kepler_nav.json", kn, quiet=True)
    n_px = n_fee = n_kep = n_tt = 0
    ttn, tt_left = load(DATA / "tt_nav.json") or {}, [40]
    for f in fonds:
        ps = sheets.get(f["name"])
        if ps and ps.get("stand"):
            f["ps"] = {k: v for k, v in ps.items() if k != "checked"}
        fs_ = rfs.get(f["name"])
        if fs_ and fs_.get("stand"):
            f["fs"] = {k: v for k, v in fs_.items() if k != "checked"}
            if fs_.get("aktien") is not None and f.get("aktien") is None:  # Aktienquote laut Factsheet, solange kein Bericht da ist
                f["aktien"] = round(fs_["aktien"])
        y = syms.get(f["name"]) or {}
        c, w, src = (d1.get(y["sym"]), w5.get(y["sym"]), "Yahoo") if y.get("sym") else (None, None, None)
        if f.get("kag") == "KEPLER-FONDS KAG" and ps and ps.get("preise"):
            labs = ps.get("preis_lab") or {}
            ki = y.get("isin") if y.get("isin") in kn else next((i for i in ps["preise"] if labs.get(i) == "T"), None) or next(iter(ps["preise"]), None)
            pts = pd.Series({pd.Timestamp(d): v for d, v in (kn.get(ki) or {}).items()}).sort_index() if ki else pd.Series(dtype=float)
            if len(pts):
                if c is not None and len(c) and getattr(c.index, "tz", None) is not None:
                    c = c.tz_localize(None) if hasattr(c, "tz_localize") else c
                if c is not None and len(c) and ki == y.get("isin"):
                    new_ = pts[pts.index > c.index[-1]]
                    if len(new_):
                        c = pd.concat([c, new_]).sort_index()
                        w = pd.concat([w, new_.iloc[-1:]]).sort_index() if w is not None and len(w) else w
                        src = "Yahoo + KEPLER-Produktblatt"
                elif c is None or not len(c) or (NOW.replace(tzinfo=None) - c.index[-1].to_pydatetime().replace(tzinfo=None)).days > 30:
                    # Yahoo fehlt oder hängt seit über einem Monat: aktuellen Rechenwert laut Produktblatt verwenden (Verlauf baut sich auf)
                    c, w, src = pts, None, "KEPLER-Produktblatt"
                    y = {**y, "isin": ki, "lab": labs.get(ki), "sym": None}
                if src and "KEPLER" in src:
                    n_kep += 1
        if c is not None and 0 < len(c) <= 2 and src == "KEPLER-Produktblatt":  # erst wenige Tage gesammelt: nur aktueller Rechenwert
            f.update(px=rnd(float(c.iloc[-1])), pxd=iso_date(c.index[-1]), nav_isin=y.get("isin"), nav_lab=y.get("lab"), nav_src=src)
        if c is not None and len(c) > 2:
            perf = perf_fields(c, w)
            if perf.get("px"):
                lab = (f.get("tranchen") or {}).get(y.get("isin")) or ((reps.get(f["name"]) or {}).get("tlab") or {}).get(y.get("isin")) or y.get("lab")
                rk_ = _thes_rank(lab, y.get("qn", ""))
                f.update(perf, nav_sym=y.get("sym"), nav_isin=y.get("isin"), nav_lab=lab, nav_src=src,
                         nav_thes=rk_ <= 2, nav_rt=rk_ == 0)
                n_px += 1
        # kein (aktueller) Kurs bei Yahoo bzw. im Produktblatt: Rücknahmepreis und Wertentwicklung von der öffentlichen Gewinn/TeleTrader-Seite
        if (not f.get("px") or (f.get("pxd") and (NOW.date() - datetime.fromisoformat(f["pxd"]).date()).days > 7)) and f.get("isins") and tt_left[0] > 0:
            tr = f.get("tranchen") or {}
            for isin_ in sorted(f["isins"], key=lambda i: (_thes_rank(tr.get(i)), f["isins"].index(i)))[:2]:
                tt_left[0] -= 1
                tv = safe(lambda: tt_nav(isin_), None, f"TT-Kurs {f['name']}")
                if tv:
                    ttn.setdefault(isin_, {})[tv["pxd"]] = tv["px"]
                    pts = sorted((ttn.get(isin_) or {}).items())
                    f.update(px=rnd(tv["px"]), pxd=tv["pxd"], ytd=tv.get("ytd"), y1=tv.get("y1"),
                             y3=rnd(((1 + tv["y3c"] / 100) ** (1 / 3) - 1) * 100, 1) if tv.get("y3c") is not None else None,
                             nav_isin=isin_, nav_lab=tr.get(isin_), nav_src="Gewinn/TeleTrader", nav_thes=_thes_rank(tr.get(isin_)) <= 2,
                             nav_rt=_thes_rank(tr.get(isin_)) == 0)
                    if len(pts) >= 3:
                        f["hist1y"] = [[d_, v_] for d_, v_ in pts[-260:]]
                    n_tt += 1
                    break
        g = (reps.get(f["name"]) or {}).get("gebuehr") or ({"R": f["gebuehr_voeig"]} if f.get("gebuehr_voeig") is not None else None)
        if g:
            f["gebuehr"] = g
            f["gebuehr_quelle"] = (reps.get(f["name"]) or {}).get("typ")
            n_fee += 1
    save(DATA / "tt_nav.json", ttn, quiet=True)
    cat["updated"] = NOW.isoformat()
    for f in fonds:  # seit über 60 Tagen kein Rücknahmepreis: wohl fällig bzw. geschlossen – in Listen ausblenden
        f["inaktiv"] = bool(f.get("pxd") and (NOW.date() - datetime.fromisoformat(f["pxd"]).date()).days > 60)
    save(DATA / "fonds.json", cat)
    log(f"Fonds: {len(fonds)}, mit NAV {n_px} (davon mit KEPLER-Produktblatt {n_kep}), über Gewinn/TeleTrader {n_tt}, mit Verwaltungsgebühr {n_fee}")


def build_etfs():
    cfg = json.loads((ROOT / "manual" / "etfs.json").read_text(encoding="utf-8"))
    etfs = cfg.get("etfs", [])
    resolve_etf_tickers(etfs)
    tick = [e["ticker"] for e in etfs if e.get("ticker")]
    d1 = history_block(tick, period="1y")
    w5 = history_block(tick, period="max", interval="1wk")  # gesamte Historie (Drawdown), Chart auf 5 J. gekürzt
    old = {e["isin"]: e for e in (load(DATA / "etfs.json", {}) or {}).get("etfs", [])}
    out = []
    for e in etfs:
        t = e.get("ticker")
        c, w = d1.get(t), w5.get(t)
        row = {**e, "index": ETF_INDEX.get(e["isin"])}
        if MODE == "nightly" or e["isin"] not in old or old[e["isin"]].get("ter") is None:
            info = safe(lambda: yf.Ticker(t).info or {}, {}, f"ETF {t}") if t else {}
            ter = info.get("netExpenseRatio") or info.get("annualReportExpenseRatio")
            if ter is not None and ter < 0.05:  # Bruchteil (0,002) -> Prozent (0,2)
                ter = ter * 100
            row.update(ter=rnd(ter, 3) if ter else None,
                       aum=info.get("totalAssets"), cur=info.get("currency"), ydiv=rnd((info.get("yield") or 0) * 100, 2) if info.get("yield") else None)
        else:
            row.update({k: old[e["isin"]].get(k) for k in ("ter", "aum", "cur", "ydiv")})
        row.update(perf_fields(c, w))
        out.append(row)
    save(DATA / "etfs.json", {"updated": NOW.isoformat(), "geprueft": cfg.get("geprueft"), "hinweis": cfg.get("_hinweis"), "etfs": out})
    safe(build_funds, None, "Fonds")
    safe(build_allocation, None, "Asset-Allokation")
    log(f"ETFs: {len(out)}, mit Kurs {sum(1 for r in out if r.get('px'))}")



# ----------------------------------------------------------------- ETF-Positionen
NAME_STOP = {"INC", "INCORPORATED", "CORP", "CORPORATION", "CO", "COMPANY", "LTD", "LIMITED", "PLC", "AG", "SE", "SA", "NV",
             "AB", "ASA", "OYJ", "SPA", "HOLDINGS", "HOLDING", "GROUP", "GRUPPE", "CLASS", "A", "B", "C", "THE", "REG", "REGISTERED",
             "SHS", "ORD", "ADR", "COM", "KGAA", "AKTIENGESELLSCHAFT", "PREF", "VZ", "ST", "N", "V", "S", "P", "DE", "LA", "PLC.",
             "CL", "SHARES", "NPV", "BHD", "TBK", "PCL", "AS", "A/S", "SAB", "CV", "OY", "BV", "LP", "ETF"}


def merge_dual_listings(rows: list[dict]):
    """Doppelt gelistete Aktien (Heimatbörse + US-ADR, z. B. NOKIA.HE / NOK): die Heimatnotierung ist die Hauptzeile,
    Kurspotenzial und Empfehlung werden über beide Analystengruppen gewichtet (nach Anzahl der Analysten);
    das ADR bekommt `alias` und erscheint nicht mehr doppelt in Listen. Potenziale je Notierung in Prozent – damit
    spielen Währung und ADR-Verhältnis keine Rolle."""
    by = {}
    for r in rows:
        k = name_key(r.get("n"))
        if k and len(k) >= 3:  # auch kurze Namen (ABB), abgesichert über den Marktwert
            by.setdefault(k, []).append(r)
    n_pairs = 0
    for k, grp in by.items():
        grp = [r for r in grp if not r["s"].startswith("^") and not r.get("alias")]
        us = [r for r in grp if "." not in r["s"]]
        if len(grp) < 2 or len(us) > 1:
            continue  # mehrere US-Kürzel = Aktiengattungen (GOOG/GOOGL) – nicht zusammenlegen
        ref = max((r.get("mcap") or 0) for r in grp)
        if ref and any(r.get("mcap") and not 0.7 < ref / r["mcap"] < 1.4 for r in grp):
            continue  # Marktwert passt nicht – wohl verschiedene Unternehmen
        # Hauptzeile: Notierung mit den meisten Analysten (meist die Heimatbörse), bei Gleichstand eine Nicht-US-Notierung
        grp.sort(key=lambda r: (-(r.get("nan") or 0), "." not in r["s"]))
        h, others = grp[0], grp[1:]
        nh = h.get("nan") or 0
        parts = [(x.get("up"), x.get("nan") or 0) for x in grp if x.get("up") is not None and (x.get("nan") or 0) > 0]
        h["dual"] = {"s": others[0]["s"], "up": others[0].get("up"), "nan": others[0].get("nan") or 0, "rating": others[0].get("rating"),
                     "up_heim": h.get("up"), "nan_heim": nh, "alle": [[x["s"], x.get("up"), x.get("nan") or 0, x.get("rating")] for x in others]}
        if parts and sum(n for _, n in parts):
            h["up"] = rnd(sum(u * n for u, n in parts) / sum(n for _, n in parts), 1)
        rm = [(x.get("rmean"), x.get("nan") or 0) for x in grp if x.get("rmean") and (x.get("nan") or 0) > 0]
        if rm:
            h["rmean"] = rnd(sum(m * n for m, n in rm) / sum(n for _, n in rm), 2)
            h["rating"] = "strong_buy" if h["rmean"] <= 1.5 else "buy" if h["rmean"] <= 2.5 else "hold" if h["rmean"] <= 3.5 else "underperform" if h["rmean"] <= 4.5 else "sell"
        tot_n = sum((x.get("nan") or 0) for x in grp)
        h["nan"] = tot_n or None
        h["upsrc"] = f"{h.get('upsrc') or 'Y'}+" + "+".join(x["s"] for x in others)
        for x in others:
            x["alias"] = h["s"]
        n_pairs += 1
    if n_pairs:
        log(f"  Doppelnotierungen zusammengefasst: {n_pairs}")


def name_key(n: str) -> str:
    import unicodedata
    n = unicodedata.normalize("NFKD", str(n or "")).encode("ascii", "ignore").decode()
    w = re.sub(r"[^A-Z0-9 ]", " ", n.upper().replace("&", " AND "))
    return " ".join(t for t in w.split() if t not in NAME_STOP)


_HOLD_CACHE: dict[str, bytes] = {}  # Anbieterdateien je Lauf nur einmal laden


def read_holdings_full(e: dict) -> list[dict]:
    """Alle Positionen mit Name, ISIN, Börse und Gewicht in %."""
    import openpyxl
    src = e.get("holdings") or {}
    # Bei Näherungen ("isin"/"ticker" in holdings) die Positionsliste eines Fonds auf denselben/ähnlichen Index lesen
    if src.get("anbieter") == "xtrackers":
        url = f"https://etf.dws.com/etfdata/export/DEU/DEU/excel/product/constituent/{src.get('isin') or e['isin']}/"
    elif src.get("anbieter") == "spdr":
        url = f"https://www.ssga.com/library-content/products/fund-data/etfs/emea/holdings-daily-emea-en-{(src.get('ticker') or e['ticker']).split('.')[0].lower()}-gy.xlsx"
    else:
        return []
    if url not in _HOLD_CACHE:
        _HOLD_CACHE[url] = HTTP.get(url, timeout=60).content
    wb = openpyxl.load_workbook(io.BytesIO(_HOLD_CACHE[url]), read_only=True, data_only=True)
    ws = wb.worksheets[0]
    head, out = None, []
    for row in ws.iter_rows(values_only=True):
        cells = [str(c).strip() if c is not None else "" for c in row]
        if head is None:
            if "ISIN" in cells and any(c in cells for c in ("Name", "Security Name")):
                head = {c: i for i, c in enumerate(cells)}
            continue
        ni = head.get("Name", head.get("Security Name"))
        wi = head.get("Weighting", head.get("Percent of Fund"))
        if ni is None or wi is None or ni >= len(row) or not row[ni]:
            continue
        try:
            w = float(row[wi])
        except Exception:
            continue
        gi = head.get("ISIN")
        xi = head.get("Exchange", head.get("Trade Country Name"))
        out.append({"name": str(row[ni]), "w": w * 100 if src.get("anbieter") == "xtrackers" else w,
                    "isin": str(row[gi]) if gi is not None and gi < len(row) and row[gi] else "",
                    "ex": str(row[xi]) if xi is not None and xi < len(row) and row[xi] else ""})
    return out


def em_korea_taiwan(min_weight=0.02) -> list[dict]:
    """Korea- und Taiwan-Titel aus der MSCI-EM-Positionsliste (Börsencode steckt in der ISIN)."""
    e = {"isin": "IE00BTJRMP35", "ticker": "XMME.DE", "holdings": {"anbieter": "xtrackers"}}
    out = []
    for r in read_holdings_full(e):
        isin, ex = r["isin"].upper(), r["ex"].upper()
        if r["w"] < min_weight:
            continue
        if isin.startswith("KR7") and len(isin) == 12:
            sym = isin[3:9] + (".KQ" if "KOSDAQ" in ex else ".KS")
            c = "South Korea"
        elif isin.startswith("TW000") and len(isin) == 12 and isin[5:9].isdigit():
            sym = isin[5:9] + (".TWO" if ("GRETAI" in ex or "TAIPEI EXCHANGE" in ex or "TPEX" in ex) else ".TW")
            c = "Taiwan"
        elif isin.startswith("BR") and len(isin) == 12 and isin[2:6].isalpha():
            # B3-Kürzel aus der ISIN: BRPETRACNPR6 → PETR4 (ON=3, PN=4, PNA=5, PNB=6, Units=11)
            cls_ = {"ACNOR": "3", "ACNPR": "4", "ACNPA": "5", "ACNPB": "6", "CDAM1": "11", "UNT00": "11"}.get(isin[6:11])
            if not cls_ and isin[6:10] == "CDAM":
                cls_ = "11"
            if not cls_:
                continue
            sym = isin[2:6] + cls_ + ".SA"
            c = "Brazil"
        else:
            continue
        out.append({"s": sym, "n": r["name"].title(), "sec": None, "c": c,
                    "src": ["MSCI EM (Brasilien)" if c == "Brazil" else "MSCI EM (Korea/Taiwan)"]})
    # Börsenplatz prüfen: Taipei Exchange (.TWO) bzw. KOSDAQ (.KQ) sind in der Positionsliste nicht immer erkennbar
    alt = {".TW": ".TWO", ".TWO": ".TW", ".KS": ".KQ", ".KQ": ".KS", ".SA": ".SA"}
    have = history_block([r["s"] for r in out], period="5d", interval="1d")
    miss = [r for r in out if have.get(r["s"]) is None or not len(have[r["s"]])]
    if miss:
        swap = {r["s"]: r["s"].rsplit(".", 1)[0] + alt["." + r["s"].rsplit(".", 1)[1]] for r in miss}
        have2 = history_block(list(swap.values()), period="5d", interval="1d")
        for r in miss:
            n = swap[r["s"]]
            r["s"] = n if (have2.get(n) is not None and len(have2[n])) else None
    dropped = sum(1 for r in out if not r["s"])
    out = [r for r in out if r["s"]]
    log(f"  MSCI EM (Korea/Taiwan/Brasilien): {len(out)} Titel, davon Brasilien {sum(1 for r in out if r['c'] == 'Brazil')} ({len(miss)} Börsenplatz geprüft, {dropped} ohne Kurse verworfen)")
    return out


EUROPE = {"Germany", "France", "United Kingdom", "Switzerland", "Netherlands", "Spain", "Italy", "Sweden", "Denmark", "Finland",
          "Norway", "Belgium", "Ireland", "Austria", "Portugal", "Luxembourg", "Poland"}
RENEW_RE = re.compile(r"\b(vestas|[oø]rsted|nordex|siemens energy|edp renov|verbund|enphase|first solar|solaredge|sma solar|nextera|"
                      r"acciona energ|neoen|scatec|brookfield renew|plug power|array tech|nextracker|iberdrola|encavis|grenergy|"
                      r"solaria|voltalia|china longyuan|xinyi solar|sungrow|longi|adani green|suzlon|ormat|clearway|bloom energy)", re.I)


def filter_holdings(f: dict, uni_rows: list[dict], fund: dict) -> list[tuple[str, float]]:
    """Index-Näherung aus dem Universum: Auswahl und Gewichtung nach den Grundregeln des Index."""
    rows = []
    for r in uni_rows:
        d = {**r, **(fund.get(r["s"]) or {})}
        cap = d.get("mcapEUR")
        if not cap or cap < f.get("min_mcap", 0):
            continue
        if f.get("region") == "Europa" and d.get("c") not in EUROPE:
            continue
        if f.get("sector") and d.get("sec") != f["sector"]:
            continue
        if f.get("exclude_sec") and d.get("sec") in f["exclude_sec"]:
            continue
        if f.get("industry_re") and not re.search(f["industry_re"], str(d.get("ind") or ""), re.I):
            continue
        if f.get("us_listed") and "." in r["s"]:  # nur US-Notierungen (inkl. ADRs wie TSM, ASML) – Yahoo-Symbole ohne Börsenkürzel
            continue
        if f.get("theme") == "renew" and not (re.search(r"renewable|solar|wind", str(d.get("ind") or ""), re.I)
                                              or RENEW_RE.search(str(d.get("n") or ""))):
            continue
        if f.get("sort") == "dy" or f.get("weight") == "dy" or f.get("dy_above_median"):
            if not d.get("dy"):
                continue
        rows.append(d)
    if f.get("dy_above_median") and rows:
        med = sorted(r["dy"] for r in rows)[len(rows) // 2]
        rows = [r for r in rows if r["dy"] > med]
    key = "dy" if f.get("sort") == "dy" else "mcapEUR"
    rows.sort(key=lambda r: -(r.get(key) or 0))
    if f.get("top"):
        rows = rows[: f["top"]]
    wkey = "dy" if f.get("weight") == "dy" else "mcapEUR"
    tot = sum(r.get(wkey) or 0 for r in rows)
    if not tot:
        return []
    w = {r["s"]: (r.get(wkey) or 0) / tot * 100 for r in rows}
    cap = f.get("max_w")
    for _ in range(20 if cap else 0):  # Obergrenze je Titel, Überschuss anteilig verteilen
        over = {k: v for k, v in w.items() if v > cap}
        if not over:
            break
        excess = sum(v - cap for v in over.values())
        free = {k: v for k, v in w.items() if v < cap}
        fs = sum(free.values()) or 1
        for k in over:
            w[k] = cap
        for k, v in free.items():
            w[k] = v + excess * v / fs
    if f.get("cap_rule") == "mvis":
        w = mvis_cap(w, cap or 10)
    return sorted(w.items(), key=lambda x: -x[1])


def mvis_cap(w: dict, cap: float = 10, mid: float = 4.5, agg: float = 50) -> dict:
    """MarketVector-Kappung (z. B. MVIS US Listed Semiconductor 10% Capped): höchstens 10 % je Titel und alle Titel
    über 4,5 % zusammen höchstens 50 % – die übrigen werden auf 4,5 % gedeckelt, Überschüsse anteilig verteilt."""
    w = dict(w)
    for _ in range(30):
        order = sorted(w, key=lambda k: -w[k])
        big, s_ = [], 0.0
        for k in order:
            if w[k] <= mid:
                break
            if s_ + min(w[k], cap) <= agg + 1e-9:
                big.append(k)
                s_ += min(w[k], cap)
            else:
                break
        lim = {k: (cap if k in big else mid) for k in w}
        over = {k: v - lim[k] for k, v in w.items() if v > lim[k] + 1e-9}
        if not over:
            break
        excess = sum(over.values())
        for k in over:
            w[k] = lim[k]
        free = {k: v for k, v in w.items() if v < lim[k] - 1e-9}
        fs = sum(free.values()) or 1
        for k, v in free.items():
            w[k] = v + excess * v / fs
    return w


_SYMC: dict = {}
_SEARCH_LEFT = [0]
_EXTRA: set = set()


def build_holdings(uni_rows: list[dict], fund: dict):
    _SYMC.clear()
    _SYMC.update(load(DATA / "fund_symbols.json") or {})
    _SEARCH_LEFT[0] = 250 if MODE == "nightly" else 120
    _RES_LEFT[0] = 700 if MODE == "nightly" else 200
    _EXTRA.clear()
    cfg = json.loads((ROOT / "manual" / "etfs.json").read_text(encoding="utf-8"))
    keys: dict[str, str] = {}
    first: dict[str, list[str]] = {}
    for r in uni_rows:
        n = (fund.get(r["s"]) or {}).get("n") or r.get("n")
        k = name_key(n)
        if k:
            keys.setdefault(k, r["s"])
            first.setdefault(k.split()[0], []).append(r["s"])
    by_sym: dict[str, list] = {}
    tops = {}
    meta: dict[str, dict] = {}
    isin_map: dict[str, str] = {}
    reps = safe(load_fund_reports, {}, "Fondsberichte") or {}
    auto = safe(lambda: auto_etfs(reps, cfg), [], "ETFs aus Dachfonds") or []
    cfg["etfs"] = cfg.get("etfs", []) + auto
    for e in cfg.get("etfs", []):
        src = e.get("holdings") or {}
        if src.get("index"):
            n = 0
            for r in uni_rows:
                sec = (fund.get(r["s"]) or {}).get("sec") or r.get("sec")
                if (src["index"] in (r.get("src") or []) or (src["index"] == "ATX" and "Zusatz" in (r.get("src") or []))) and (not src.get("sektor") or sec == src["sektor"]):
                    by_sym.setdefault(r["s"], []).append([e["isin"], None])
                    n += 1
            meta[e["isin"]] = {"art": "index", "quelle": src["index"] + (f" · {src['sektor']}" if src.get("sektor") else ""),
                               "naeherung": bool(src.get("naeherung")), "n": n}
            continue
        if src.get("filter"):
            fh = safe(lambda: filter_holdings(src["filter"], uni_rows, fund), [], f"Index-Näherung {e.get('ticker')}")
            if not fh:
                continue
            for sym, w in fh:
                by_sym.setdefault(sym, []).append([e["isin"], rnd(w, 3)])
            OV[e["isin"]] = [(sym, w, sym) for sym, w in fh]
            names = {r["s"]: (fund.get(r["s"]) or {}).get("n") or r.get("n") or r["s"] for r in uni_rows}
            tops[e["isin"]] = [[names.get(sym, sym), rnd(w, 2)] for sym, w in fh[:10]]
            meta[e["isin"]] = {"art": "liste", "quelle": src.get("quelle") or "Index-Näherung aus dem Universum", "naeherung": True,
                               "n": len(fh), "hit": len(fh), "wsum": 100.0, "wall": 100.0}
            log(f"  Index-Näherung {e.get('ticker')}: {len(fh)} Titel")
            continue
        man, man_stand = safe(lambda: manual_holdings(e["isin"]), ([], None), f"Bestandsliste {e['isin']}") if src.get("yahoo") else ([], None)
        if man:
            # vollständige Liste (beim Anbieter heruntergeladen): Symbol über Ticker, ISIN, Name bzw. Yahoo-Suche
            symc = load(DATA / "fund_symbols.json") or {}
            lst = []
            for it in man:
                sym = isin_map.get(it["isin"]) or bbg_to_yahoo(it["tick"]) or keys.get(name_key(it["name"])) or search_symbol(it["name"], symc)
                lst.append((sym, it["name"], it["w"]))
                if sym:
                    by_sym.setdefault(sym, []).append([e["isin"], rnd(it["w"], 3)])
                    _EXTRA.add(sym)
                    _YH_SYMS.add(sym)
                    if len(it["isin"]) == 12:
                        isin_map.setdefault(it["isin"], sym)
            save(DATA / "fund_symbols.json", symc, quiet=True)
            tops[e["isin"]] = [[n, rnd(w, 2)] for _, n, w in sorted(lst, key=lambda x: -x[2])[:10]]
            OV[e["isin"]] = [(n, w, sym) for sym, n, w in lst]
            meta[e["isin"]] = {"art": "liste", "quelle": f"Positionsliste des Anbieters (heruntergeladen, Stand {man_stand})", "stichtag": man_stand,
                               "n": len(lst), "hit": sum(1 for x in lst if x[0]), "wsum": rnd(sum(w for s_, _, w in lst if s_), 1),
                               "wall": rnd(sum(w for *_, w in lst), 1)}
            log(f"  Bestandsliste {e.get('ticker')}: {len(lst)} Titel, {sum(1 for x in lst if x[0])} zugeordnet (Stand {man_stand})")
            continue
        if src.get("yahoo"):
            # Anbieterliste nicht frei abrufbar: größte Positionen laut Yahoo Finance (wöchentlich aktualisiert)
            th = safe(lambda: yf.Ticker(e["ticker"]).funds_data.top_holdings, None, f"Yahoo-Positionen {e.get('ticker')}")
            if th is None or th.empty:
                continue
            top = [(str(sym), str(r.get("Name") or sym), float(r.get("Holding Percent") or 0) * 100) for sym, r in th.iterrows()]
            top = [t for t in top if t[2] > 0]
            for sym, n, w in top:
                by_sym.setdefault(sym, []).append([e["isin"], rnd(w, 3)])
                _EXTRA.add(sym)
                _YH_SYMS.add(sym)
            tops[e["isin"]] = [[n, rnd(w, 2)] for _, n, w in top]
            OV[e["isin"]] = [(n, w, sym) for sym, n, w in top]
            meta[e["isin"]] = {"art": "top10", "quelle": src.get("quelle") or "Top-Positionen laut Yahoo Finance", "n": len(top), "hit": len(top),
                               "wsum": rnd(sum(w for *_, w in top), 1), "wall": 100.0, "stichtag": NOW.strftime("%d.%m.%Y")}
            log(f"  Yahoo-Positionen {e.get('ticker')}: Top {len(top)} ({sum(w for *_, w in top):.1f} %)")
            continue
        if not src.get("anbieter"):
            continue
        full = safe(lambda: read_holdings_full(e), [], f"Positionen {e.get('ticker') or e['isin']}")
        rows = [(r["name"], r["w"]) for r in full]
        if not rows:
            continue
        tops[e["isin"]] = [[n, rnd(w, 2)] for n, w in sorted(rows, key=lambda x: -x[1])[:10]]
        agg: dict[str, float] = {}
        hit = 0
        for (n, w), fr in zip(rows, full):
            k = name_key(n)
            fis = (fr.get("isin") or "").strip().upper()
            sym = isin_map.get(fis) or keys.get(k)  # gleiche ISIN -> immer dasselbe Symbol (keine Doppelzählung über mehrere ETFs)
            if not sym and k:
                cand = first.get(k.split()[0], [])
                sym = cand[0] if len(cand) == 1 else None
            fisin = (fr.get("isin") or "").strip().upper()
            if not sym and fisin and w >= 0.15 and not src.get("subset"):
                # Titel außerhalb des Universums: Yahoo-Symbol über ISIN-Cache bzw. Namenssuche (begrenzt je Lauf)
                c = _SYMC.get(fisin)
                if c and (c[0] or (NOW - datetime.fromisoformat(c[1])).days < 30):
                    sym = c[0] or None
                elif _SEARCH_LEFT[0] > 0:
                    _SEARCH_LEFT[0] -= 1
                    sym = search_symbol(n, {})
                    _SYMC[fisin] = [sym or "", NOW.isoformat(), 1]
                if sym:
                    _EXTRA.add(sym)
            if sym:
                agg[sym] = agg.get(sym, 0) + w
                hit += 1
                isin = (fr.get("isin") or "").strip().upper()
                if len(isin) == 12:
                    isin_map.setdefault(isin, sym)
        sub = src.get("subset")
        if sub:
            # Sektor-/Branchenindex = Teilmenge des Mutterindex: Liste des Mutter-ETFs filtern und neu gewichten
            rowmap = {r["s"]: {**r, **(fund.get(r["s"]) or {})} for r in uni_rows}
            ok = lambda d: d and (not sub.get("sector") or d.get("sec") == sub["sector"]) and (  # noqa: E731
                not sub.get("industry_re") or re.search(sub["industry_re"], str(d.get("ind") or ""), re.I))
            agg = {s_: w for s_, w in agg.items() if ok(rowmap.get(s_))}
            tot = sum(agg.values()) or 1
            agg = {s_: w / tot * 100 for s_, w in agg.items()}
            hit = len(agg)
            tops[e["isin"]] = [[rowmap[s_].get("n") or s_, rnd(w, 2)] for s_, w in sorted(agg.items(), key=lambda x: -x[1])[:10]]
            rows = [(s_, w) for s_, w in agg.items()]
        for sym, w in agg.items():
            by_sym.setdefault(sym, []).append([e["isin"], rnd(w, 3)])
        if sub:
            OV[e["isin"]] = [(s_, w, s_) for s_, w in agg.items()]
        else:
            _ov = []
            for (n, w), fr in zip(rows, full):
                k = name_key(n)
                _ov.append((n, w, isin_map.get((fr.get("isin") or "").strip().upper()) or keys.get(k)))
            OV[e["isin"]] = _ov
        meta[e["isin"]] = {"art": "liste", "quelle": src.get("quelle") or "Positionsliste des Anbieters",
                           "naeherung": bool(src.get("isin") or src.get("ticker")), "n": len(rows), "hit": hit,
                           "wsum": rnd(sum(agg.values()), 1), "wall": rnd(sum(w for _, w in rows), 1)}
        log(f"  Positionen {e.get('ticker') or e['isin']}: {len(rows)} Titel, {hit} im Universum zugeordnet")
    save(DATA / "fund_symbols.json", _SYMC, quiet=True)
    extra: set[str] = set(_EXTRA)
    safe(lambda: add_factsheets(cfg, keys, by_sym, tops, meta, extra, uni_rows, fund), None, "Factsheets")
    safe(lambda: add_ish_reports(cfg, keys, first, by_sym, tops, meta, isin_map, extra), None, "iShares-Berichte")
    safe(lambda: add_report_holdings(cfg, keys, first, by_sym, tops, meta, isin_map, extra, uni_rows, fund, reps), None, "Fondsberichte")
    xrows = safe(lambda: extra_rows(extra, {r["s"] for r in uni_rows}), [], "Zusatztitel") or []
    log(f"  ISIN-Zuordnung Aktien: {len(isin_map)}")
    save(DATA / "holdings.json", {"updated": NOW.isoformat(), "bySymbol": by_sym, "top": tops, "meta": meta, "isin": isin_map,
                                  "extra": xrows, "ov": safe(ov_maps, {}, "Überschneidungs-Bestände") or {}, "uni_add": sorted(_YH_SYMS), "v": 14, "berichte": sum(1 for k in meta if k.startswith("F:"))})


# ----------------------------------------------------------------- Fondsberichte & Factsheets (echte Bestände)
REPORT_URL = "https://dl.avl-investmentfonds.de/fds/{isin}-{typ}-DE-{d}.pdf"
REPORT_TYP = {"HALBJAHRBER": "Halbjahresbericht", "RECHENSCHAFT": "Rechenschaftsbericht"}
_ISIN_RE = re.compile(r"\b([A-Z]{2}[A-Z0-9]{9}[0-9])\b")
_POS_RE = re.compile(r"^(?P<grp>.*?)\s*(?P<isin>[A-Z]{2}[A-Z0-9]{9}[0-9])\s+(?P<rest>.+?)\s+(?P<cur>[A-Z]{3})\s+"
                     r"(?P<nums>[\d\.,\s\-]+?)\s+(?P<pct>-?\d{1,3},\d{2,3})\s*%\s*$")
CUR_SUFFIX = {"USD": "", "CAD": ".TO", "CHF": ".SW", "DKK": ".CO", "GBP": ".L", "NOK": ".OL", "SEK": ".ST", "AUD": ".AX",
              "INR": ".NS", "BRL": ".SA", "PLN": ".WA", "CZK": ".PR", "HUF": ".BD", "SGD": ".SI", "ZAR": ".JO", "MXN": ".MX",
              "ILS": ".TA", "NZD": ".NZ", "IDR": ".JK", "THB": ".BK", "MYR": ".KL", "TRY": ".IS", "SAR": ".SR", "AED": ".AE"}
EUR_SUFFIX = {"DE": ".DE", "FR": ".PA", "IT": ".MI", "ES": ".MC", "NL": ".AS", "BE": ".BR", "FI": ".HE", "AT": ".VI",
              "PT": ".LS", "IE": ".IR", "GR": ".AT", "LU": ".AS"}


def isin_ok(s: str) -> bool:
    if not re.fullmatch(r"[A-Z]{2}[A-Z0-9]{9}[0-9]", s or ""):
        return False
    d = "".join(str(int(c, 36)) for c in s[:11])
    t = 0
    for i, ch in enumerate(reversed(d)):
        n = int(ch) * (2 if i % 2 == 0 else 1)
        t += n // 10 + n % 10
    return (10 - t % 10) % 10 == int(s[11])


def month_ends(n: int) -> list[str]:
    out, y, m = [], NOW.year, NOW.month
    for _ in range(n + 1):
        nxt = datetime(y + (m == 12), m % 12 + 1, 1)
        last = nxt - timedelta(days=1)
        if last.date() < NOW.date():
            out.append(last.strftime("%Y%m%d"))
        y, m = (y, m - 1) if m > 1 else (y - 1, 12)
    return out


_POS_EN = re.compile(r"^(?P<grp>.*?)\s*(?P<isin>[A-Z]{2}[A-Z0-9]{9}[0-9])\s+(?P<rest>.+?)\s+(?P<cur>[A-Z]{3})\s+"
                     r"(?P<nums>[\d\.,\s\-]+?)\s+(?P<pct>-?\d{1,3}\.\d{2,3})\s*%\s*$")
_MON_EN = {m: i + 1 for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}


def parse_fund_report(pdf: bytes) -> dict:
    """Vermögensaufstellung eines Raiffeisen-KAG-Berichts (deutsche oder englische Fassung): alle Wertpapiere mit Anteil am Fondsvermögen."""
    import pypdf
    r = pypdf.PdfReader(io.BytesIO(pdf))
    txt = "\n".join((p.extract_text() or "") for p in r.pages)
    m = re.search(r"Vermögensaufstellung in \w+ per (\d\d\.\d\d\.\d{4})", txt)
    en = None
    if not m:
        me = re.search(r"Portfolio of investments in \w+ as of ([A-Z][a-z]{2})[a-z]* (\d{1,2}), (\d{4})", txt)
        if me and me.group(1).lower() in _MON_EN:
            en = f"{int(me.group(2)):02d}.{_MON_EN[me.group(1).lower()]:02d}.{me.group(3)}"
    rx = _POS_EN if en else _POS_RE
    items, grp, tranchen = [], "", []
    for ln in txt.splitlines():
        ln = ln.strip()
        mt = re.match(r"^([A-Z]{2}[A-Z0-9]{9}[0-9])\s+.+\((?:I|R|RZ|RD|S|SZ)\)\s", ln)
        if mt and isin_ok(mt.group(1)) and mt.group(1) not in tranchen:
            tranchen.append(mt.group(1))
        mm = rx.match(ln)
        if not mm or not isin_ok(mm["isin"]):
            continue
        g = mm["grp"].strip() or grp
        grp = g
        rest = mm["rest"].split()
        tick, code = "", ""
        if en:
            pass  # englische Fassung: keine Ticker-/Kennnummer-Spalte
        elif len(rest) > 1 and re.fullmatch(r"\d{3,6}", rest[-1]):
            code, rest = rest[-1], rest[:-1]
        elif len(rest) > 1 and re.fullmatch(r"[A-Z0-9][A-Z0-9\./\-]{0,7}", rest[-1]):
            tick, rest = rest[-1], rest[:-1]
        toks = mm["nums"].split()
        px = None
        if len(toks) >= 2:  # vorletzte Zahl = Kurs (letzte = Kurswert)
            try:
                px = float(toks[-2].replace(",", "")) if en else float(toks[-2].replace(".", "").replace(",", "."))
            except ValueError:
                px = None
        items.append({"isin": mm["isin"], "name": " ".join(rest), "tick": tick, "code": code, "cur": mm["cur"],
                      "w": float(mm["pct"] if en else mm["pct"].replace(",", ".")), "grp": g, "px": px})
    return {"stichtag": m.group(1) if m else en, "items": items, "tranchen": tranchen, "gebuehr": parse_fees(txt), "tlab": tranche_labels(txt)}


_TR_RAI = re.compile(r"^([A-Z]{2}[A-Z0-9]{9}\d)\s+.+?\((I|R|RZ|RD|S|SZ)\)\s+(A1?|T1?|VTA|VTI|VT)\b", re.M)
_TR_KEP = re.compile(r"(Ausschüttungs|Vollthesaurierungs|Thesaurierungs)anteil\s*((?:IT)(?:\s+(?:\d|VV))?)?\s+([A-Z]{2}[A-Z0-9]{9}\d)")


def tranche_labels(txt: str) -> dict:
    """ISIN -> Tranche, z. B. Raiffeisen „R A", „RZ T", „I VTA"; KEPLER „A", „T", „IT 1 T"."""
    out = {}
    for isin, cls, typ in _TR_RAI.findall(txt):
        if isin_ok(isin):
            out.setdefault(isin, f"{cls} {typ}")
    for art, inst, isin in _TR_KEP.findall(txt):
        if isin_ok(isin):
            t = {"Ausschüttungs": "A", "Thesaurierungs": "T", "Vollthesaurierungs": "VT"}[art]
            out.setdefault(isin, (re.sub(r"\s+", " ", inst).strip() + " " + t).strip())
    return out


def parse_fees(txt: str) -> dict:
    """„effektive Verwaltungsgebühr des Fonds  I-Tranche (EUR): 1,000 % R-Tranche (EUR): 2,000 % …" -> {"I": 1.0, "R": 2.0}"""
    i = txt.find("effektive Verwaltungsgebühr")
    en = i < 0
    if en:
        i = txt.find("Effective management fee")
    if i < 0:
        return {}
    seg = txt[i:i + 600]
    for stop in ("Depotbank", "Custodian bank", "Max. management fee"):
        seg = seg[:seg.find(stop)] if stop in seg else seg
    dec = r"\d{1,2}\.\d{1,3}" if en else r"\d{1,2},\d{1,3}"
    out = {}
    for t, v in re.findall(r"\b([A-Z]{1,3})-Tranche \(\w{3}\):\s*(" + dec + r")\s*%", seg):
        out.setdefault(t, float(v.replace(",", ".")))
    if not out:
        mm = re.search(r"(?:effektive Verwaltungsgebühr|Effective management fee)[^\d]{0,40}(" + dec + r")\s*%", seg)
        if mm:
            out["alle"] = float(mm.group(1).replace(",", "."))
    return out


def fund_kind_by_name(nm: str) -> str | None:
    """Art eines Zielfonds aus dem Namen: 'aktie', 'anleihe', 'sonst' (Rohstoffe) oder None (unklar)."""
    n = nm.upper()
    if re.search(r"COMMODIT|ROHSTOFF|CMCI|ENERGY & METALS|PRECIOUS|GOLD\b|EDELMETALL", n):
        return "sonst"
    if re.search(r"BOND|GOVT|GOVERNMENT|TREASUR|\bCORP|AGGREGATE|ANLEIHE|RENTEN|\bRENT\b|HIGH YIELD|CREDIT|DEBT|MONEY|GELDMARKT|INFLATION|FIXED INCOME|SHORT DURATION", n):
        return "anleihe"
    if re.search(r"BALANCED|MULTI.?ASSET|\bMIX\b|ALLOCATION|ABSOLUTE RETURN|FLEXIB|TOTAL RETURN|\bINCOME\b|DEFENSIV|AUSGEWOGEN|DYNAMISCH|OPPORTUNIT(Y|IES) (FUND|II)", n):
        return None  # Misch- und Absolute-Return-Fonds: Aufteilung unbekannt
    if re.search(r"EQUIT|AKTIE|MSCI|S&P|STOXX|NASDAQ|\bDAX\b|NIKKEI|TOPIX|LARGE CAP|SMALL CAP|MID CAP|BEST STYLES|GLOBAL STARS|STRATEGIC VALUE|QEP GLOBAL CORE|RESEARCH ENHANCED|"
                 r"EMERGING MARKETS|JAPAN|PACIFIC|EUROPE|\bUSA?\b|WORLD|VALUE FACTOR|DIVIDEND", n):
        return "aktie"
    return None


def pos_kind(it: dict) -> str:
    g = it.get("grp") or ""
    if re.search(r"-WT\b|\bWARRANT|\bCW \d|Optionsschein", it.get("name") or "", re.I):
        return "sonst"  # Optionsscheine (z. B. aus Kapitalmaßnahmen) – weder Aktie noch Anleihe
    if re.search(r"commodit|Rohstoff|Edelmetall", g, re.I):
        return "sonst"  # ETCs (z. B. „Exchange-traded-commodities“) – keine Anleihen
    if re.search(r"Future|Termingesch|Devisentermin|Swap|Optionen|Derivat", g, re.I):
        return "sonst"  # Derivate: kein Bestand im eigentlichen Sinn
    if re.search(r"zertifikat|fonds|ETF|Investmentanteil|fund|investment certificate", g, re.I):
        return "fonds"
    if re.search(r"Aktie|ADR|GDR|REIT|Partizipation|Participation|P-Note|Genuss|Equit|Share", g, re.I):  # Participation notes = aktiengebundene Papiere (z. B. Indien) – keine Anleihen
        return "aktie"
    return "anleihe"


def find_report(isins: list[str], since: str | None) -> tuple[str, str, str] | None:
    """Neuester Halbjahres- bzw. Rechenschaftsbericht (URL, Typ, Datum); prüft nur Stichtage nach `since`."""
    for d in month_ends(16):
        if since and d <= since:
            break
        for typ in REPORT_TYP:
            for isin in isins[:2]:
                url = REPORT_URL.format(isin=isin, typ=typ, d=d)
                try:
                    if HTTP.head(url, timeout=15, allow_redirects=True).status_code == 200:
                        return url, typ, d
                except Exception:
                    pass
    return None


_KEP_END = re.compile(r"\s(-?\d{1,3},\d{2})([A-Z]{2}[A-Z0-9]{9}[0-9])$")
_KEP_NEW = re.compile(r"^([A-Z]{2}[A-Z0-9]{9}[0-9])\s+(.+?)\s+[\d\.,\s\-]+?\s(-?\d{1,3},\d{2})$")
def _kep_px(seg: str) -> float | None:
    """Kurs = vorletzte Zahl vor dem Anteil (letzte = Kurswert); Kupon „0,0100 %" am Anfang wird übersprungen."""
    seg = re.sub(r"^\s*\d+,\d+\s*%", "", seg)
    nums = re.findall(r"(?<![\w/\-])\d{1,3}(?:\.\d{3})*(?:,\d+)?(?![\w/\-])", seg)
    if len(nums) < 2:
        return None
    try:
        return float(nums[-2].replace(".", "").replace(",", "."))
    except ValueError:
        return None


def parse_kepler_text(txt: str) -> dict:
    """Vermögensaufstellung eines KEPLER-Berichts (Prozent und ISIN stehen am Zeilenende)."""
    m = re.search(r"Vermögensaufstellung zum (\d\d)\s?\.(\d\d)\s?\.\s?(\d{4})", txt)
    if not m:
        mo = {"jänner": 1, "januar": 1, "februar": 2, "märz": 3, "april": 4, "mai": 5, "juni": 6, "juli": 7, "august": 8,
              "september": 9, "oktober": 10, "november": 11, "dezember": 12}
        m2 = re.search(r"Vermögensaufstellung zum (\d{1,2})\. ?([A-Za-zäÄ]+) (\d{4})", txt)
        if not m2 or m2.group(2).lower() not in mo:
            return {}
        m = re.search(re.escape(m2.group(0)), txt)
        dd, mm_, yy = f"{int(m2.group(1)):02d}", f"{mo[m2.group(2).lower()]:02d}", m2.group(3)
    else:
        dd, mm_, yy = m.group(1), m.group(2), m.group(3)
    body = txt[m.start():]
    cut = min([i for i in (body.find("Zusammensetzung des Fondsvermögens"), body.find("Devisenkurse"), body.find("Während des Berichtszeitraumes"),
                           body.find("Summe Wertpapiervermögen"))
               if i > 0] or [len(body)])
    body = body[:cut]
    items, buf, grp = [], "", "Aktien"
    tranchen = []
    for mt in re.finditer(r"\b(AT[A-Z0-9]{9}[0-9])\b", txt[:m.start()]):
        if isin_ok(mt.group(1)) and mt.group(1) not in tranchen:
            tranchen.append(mt.group(1))
    for ln in body.splitlines():
        s = ln.rstrip()
        st = s.strip()
        if not st:
            continue
        if not _KEP_END.search(st) and len(st) < 90 and not re.search(r"\d{2,}", st):
            if re.search(r"Investmentzertifikat|OGAW|Investmentfonds|Investmentanteil", st):
                grp, buf = "Investmentzertifikate", ""
                continue
            if re.search(r"Anleihe|Schuldverschreibung|Pfandbrief|Obligation", st):
                grp, buf = "Anleihen", ""
                continue
            if re.match(r"^(Aktien|Genussscheine|Partizipationsscheine|REITs?)\b", st):
                grp, buf = "Aktien", ""
                continue
        if st.startswith(("Summe", "lautend auf", "Bankguthaben", "Sonstiges", "Fondsvermögen", "Wertpapiervermögen", "Zum amtlichen", "Seite ", "KEPLER-FONDS", "Kapitalanlagegesellschaft")):
            buf = ""
            continue
        cand = (buf + ("" if buf and buf[-1].isdigit() and st[:1].isdigit() else " ") + st).strip() if buf else st
        me = _KEP_END.search(cand)
        if me and isin_ok(me.group(2)):
            pre = cand[:me.start()].rstrip()
            name = re.split(r"\s{2,}\d|\s+\d[\d\.]*\s", pre)[0]
            name = re.sub(r"\s+(DL|EO|SF|LS|NK|DK|SK|YN|HD|CD|AD|O\.N\.|-,|,\d)[^A-Za-z]*$", "", name).strip()
            items.append({"isin": me.group(2), "name": re.sub(r"\s{2,}", " ", name), "tick": "", "code": "", "cur": "",
                          "w": float(me.group(1).replace(",", ".")), "grp": grp, "px": _kep_px(pre[len(name):] if pre.startswith(name) else pre)})
            buf = ""
        else:
            buf = cand if len(cand) < 200 else ""
    if len(items) < 5:  # neues Layout (ab 2026): ISIN am Zeilenanfang, Anteil am Zeilenende
        items, grp = [], "Aktien"
        for ln in txt.splitlines():
            st = ln.strip()
            if not _KEP_NEW.match(st) and len(st) < 90 and not re.search(r"\d{2,}", st):
                if re.search(r"Investmentzertifikat|OGAW|Investmentfonds", st):
                    grp = "Investmentzertifikate"
                elif re.search(r"Anleihe|Schuldverschreibung|Pfandbrief", st):
                    grp = "Anleihen"
                elif re.match(r"^(Aktien|Genussscheine|Partizipationsscheine|REITs?)\b", st):
                    grp = "Aktien"
                elif re.search(r"Zertifikat", st):
                    grp = "Zertifikate"
                continue
            mn = _KEP_NEW.match(st)
            if mn and isin_ok(mn.group(1)):
                name = re.split(r"\s+\d[\d\.]*\s", mn.group(2) + " ")[0].strip()
                items.append({"isin": mn.group(1), "name": name, "tick": "", "code": "", "cur": "",
                              "w": float(mn.group(3).replace(",", ".")), "grp": grp, "px": _kep_px(st[:mn.start(3)][len(mn.group(1)) + 1 + len(name):])})
    return {"stichtag": f"{dd}.{mm_}.{yy}", "items": items, "tranchen": tranchen}


_POS_KVG = re.compile(r"^(?P<isin>[A-Z]{2}[A-Z0-9]{9}\d)\s+(?P<rest>.+?)\s+(?P<unit>STK|ANT|Stück|Anteile|%|EUR|USD)\s+(?P<nums>[\d\.,\s]+?)\s+"
                      r"(?P<cur>[A-Z]{3}|%)\s+(?P<px>[\d\.,]+)\s+(?P<mv>[\d\.,]+)\s+(?P<pct>-?\d{1,3},\d{2})\s*$")
_MON_DE = {"januar": 1, "februar": 2, "märz": 3, "april": 4, "mai": 5, "juni": 6, "juli": 7, "august": 8, "september": 9,
           "oktober": 10, "november": 11, "dezember": 12}


def parse_kvg_text(txt: str) -> dict:
    """Vermögensaufstellung im Format deutscher Kapitalverwaltungsgesellschaften (Union Investment, DWS, Deka u. a.):
    „ISIN Gattungsbezeichnung STK Bestand Käufe Verkäufe Whg Kurs Kurswert %-Anteil“."""
    st = None
    m = re.search(r"(?:zum|per)\s+(\d{1,2})\.\s*([A-Za-zäÄ]+)\s+(\d{4})", txt[:4000])
    if m and m.group(2).lower() in _MON_DE:
        st = f"{int(m.group(1)):02d}.{_MON_DE[m.group(2).lower()]:02d}.{m.group(3)}"
    if not st:
        m = re.search(r"\d\d\.\d\d\.\d{4}\s*-\s*(\d\d\.\d\d\.\d{4})", txt[:6000])
        st = m.group(1) if m else None
    items, grp = [], ""
    for ln in txt.splitlines():
        ln = ln.strip()
        if re.match(r"^(Aktien|Verzinsliche Wertpapiere|Investmentanteile|Zertifikate|Genussscheine|Anleihen)\b", ln) and not _ISIN_RE.search(ln):
            grp = ln.split("  ")[0][:40]
        mm = _POS_KVG.match(ln)
        if not mm or not isin_ok(mm["isin"]):
            continue
        unit = mm["unit"]
        g = grp or {"STK": "Aktien", "Stück": "Aktien", "ANT": "Investmentanteile", "Anteile": "Investmentanteile"}.get(unit, "Anleihen")
        if unit in ("STK", "Stück") and not re.search(r"Aktie|Investment|Zertifikat|Genuss", g):
            g = "Aktien"
        try:
            px = float(mm["px"].replace(".", "").replace(",", "."))
        except ValueError:
            px = None
        items.append({"isin": mm["isin"], "name": re.sub(r"\s+", " ", mm["rest"]).strip(), "tick": "", "code": "", "cur": mm["cur"],
                      "w": float(mm["pct"].replace(",", ".")), "grp": g, "px": px})
    return {"stichtag": st, "items": items, "tranchen": [], "gebuehr": {}, "tlab": {}}


FVS_DOC = "https://www.fvs.com/de/de/{isin}/document/{typ}"
_POS_FVS = re.compile(r"^(?P<isin>[A-Z]{2}[A-Z0-9]{9}\d)\s+(?P<name>.+?)\s+(?:(?P<cur>EUR|USD|GBP|GBp|CHF|JPY|HKD|DKK|SEK|NOK|CAD|AUD|CNY|KRW|TWD|SGD|INR|BRL|MXN|ZAR|PLN|CZK|HUF)\s+)?(?P<qty>[\d\.]+)\s+(?P<px>[\d\.]+,\d+)\s+(?P<val>[\d\.]+,\d{2})\s+(?P<pct>\d{1,3},\d{2})\s*$")


def parse_fvs_report(pdf: bytes, sub: str) -> dict:
    """Halbjahres-/Jahresbericht von Flossbach von Storch (Luxemburger Umbrella): Vermögensaufstellung des Teilfonds `sub`
    – „ISIN Wertpapiere Whg Bestand Kurs Kurswert %-Anteil“, gegliedert in Aktien, Anleihen, Zertifikate (z. B. Gold-ETC)."""
    import subprocess
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".pdf") as tf:
        tf.write(pdf)
        tf.flush()
        txt = subprocess.run(["pdftotext", "-layout", tf.name, "-"], capture_output=True, timeout=180, text=True).stdout
    head = txt[:3000]
    typ = "Halbjahresbericht" if "Halbjahresbericht" in head else "Jahresbericht"
    m = re.search(r"(?:Halbjahresbericht|Jahresbericht) zum (\d{1,2})\.\s*([A-Za-zäÄ]+)\s+(\d{4})", head)
    st = f"{int(m.group(1)):02d}.{_MON_DE[m.group(2).lower()]:02d}.{m.group(3)}" if m and m.group(2).lower() in _MON_DE else None
    SUB = "FLOSSBACH VON STORCH - " + sub.upper()
    lines = txt.splitlines()
    items, grp, inside, seen, lastcur = [], "", False, set(), "EUR"
    for i, ln in enumerate(lines):
        t = ln.strip()
        if t.startswith("FLOSSBACH VON STORCH - ") and not re.search(r"\s{3,}\d+$", t):  # Seitenkopf eines Teilfonds (nicht das Inhaltsverzeichnis)
            inside = t == SUB
            continue
        if not inside:
            continue
        if t.startswith("Vermögensaufstellung zum"):
            continue
        h = re.match(r"^(Aktien|Anleihen|Verzinsliche Wertpapiere|Zertifikate|Investmentfondsanteile|Wandelanleihen)\b", t)
        if h and not _ISIN_RE.search(t):
            grp = {"Verzinsliche Wertpapiere": "Anleihen", "Wandelanleihen": "Anleihen", "Investmentfondsanteile": "Investmentanteile"}.get(h.group(1), h.group(1))
        if re.fullmatch(r"EUR|USD|GBP|CHF|JPY|HKD|DKK|SEK|NOK|CAD|AUD|CNY", t):  # Währungszwischenüberschrift (Anleihen)
            lastcur = t
            continue
        mm = _POS_FVS.match(t)
        if not mm or not isin_ok(mm["isin"]) or mm["isin"] in seen:
            continue
        seen.add(mm["isin"])
        g = grp or "Aktien"
        if g == "Zertifikate" and re.search(r"GOLD|SILVER|SILBER|PHYSICAL", mm["name"], re.I):
            g = "Zertifikate (Gold/Rohstoff)"  # zählt nicht als Anleihe
        items.append({"isin": mm["isin"], "name": re.sub(r"\s+", " ", mm["name"]).strip(), "tick": "", "code": "", "cur": mm["cur"] or lastcur,
                      "w": float(mm["pct"].replace(",", ".")), "grp": g, "px": float(mm["px"].replace(".", "").replace(",", "."))})
    return {"stichtag": st, "items": items, "tranchen": [], "gebuehr": {}, "tlab": {}, "typ": typ}


def parse_any_report(pdf: bytes) -> dict:
    """Raiffeisen- oder KEPLER-Format erkennen und die Vermögensaufstellung lesen."""
    import pypdf
    r = pypdf.PdfReader(io.BytesIO(pdf))
    txt = "\n".join((p.extract_text() or "") for p in r.pages)
    if "KEPLER-FONDS" in txt[:6000]:
        # Nur die Vermögensaufstellung: die Liste der Käufe/Verkäufe im Berichtszeitraum (Stückzahlen) danach nicht als Bestand lesen
        cut = re.search(r"Während des Berichtszeitraum\w* getätigte Käufe", txt)
        rep = parse_kepler_text(txt[:cut.start()] if cut and cut.start() > 3000 else txt)
        rep["tlab"] = tranche_labels(txt)
        if rep.get("items"):
            rep["typ"] = "Halbjahresbericht" if "Halbjahresbericht" in txt[:3000] else "Rechenschaftsbericht"
            return rep
    rep = parse_fund_report(pdf)
    if not rep.get("items") and "Gattungsbezeichnung" in txt:  # deutsches KVG-Format (z. B. Union Investment)
        kv = parse_kvg_text(txt)
        if kv.get("items"):
            rep = kv
    rep["typ"] = "Halbjahresbericht" if re.search(r"Halbjahresbericht|semi-annual", txt[:3000], re.I) else ("Jahresbericht" if re.search(r"Jahresbericht", txt[:3000]) else "Rechenschaftsbericht")
    return rep


TT_FUND = "https://gewinn2.ttweb.net/funds/fundDetails.asp?WPKNR={isin}"
TT_DOC = "https://markets.easybank.at/markets/dokumente/{doc}"


def tt_report_links(fonds: list[dict]) -> dict[str, list[str]]:
    """Aktuelle Halbjahres-/Rechenschaftsberichte je Fonds über die öffentliche Fonds-Detailseite (Gewinn/TeleTrader).
    Die Dokumentnamen (HB-/RS-<uuid>.pdf) sind dieselben wie im öffentlichen Dokumentenbereich von easybank markets.
    Wöchentlich je Fonds geprüft; nur die Links werden gemerkt, gelesen wird über den PDF-Cache."""
    cache = load(DATA / "report_tt.json") or {}
    left = 160 if MODE == "nightly" or not cache else 15
    for f in sorted(fonds, key=lambda f_: (cache.get(f_["name"]) or {}).get("checked", "")):
        isins = f.get("isins") or []
        if not isins:
            continue
        c = cache.get(f["name"]) or {}
        if c.get("checked") and (NOW - datetime.fromisoformat(c["checked"])).days < 7 and (c.get("docs") or c.get("v") == 2):
            continue
        if left <= 0:
            break
        docs: list[str] = []
        for isin in isins[:8]:  # nicht jede Tranche hat Dokumente hinterlegt -> bis zum ersten Treffer alle prüfen
            left -= 1
            try:
                html = HTTP.get(TT_FUND.format(isin=isin), timeout=30).text
            except Exception as ex:
                log(f"  Berichtslinks {f['name']}: {ex}")
                continue
            docs = sorted(set(re.findall(r"funddocuments/((?:HB|RS)-[0-9a-f\-]{36}\.pdf)", html)))
            if docs:
                break
            time.sleep(0.5)
        cache[f["name"]] = {"checked": NOW.isoformat(), "docs": docs or c.get("docs") or [], "v": 2}
    save(DATA / "report_tt.json", cache, quiet=True)
    out = {n: [TT_DOC.format(doc=d) for d in v.get("docs") or []] for n, v in cache.items()}
    log(f"  Berichtslinks (Fonds-Detailseiten): {sum(1 for v in out.values() if v)} Fonds")
    return out


KEP_DOC = "https://services.kepler.at/public/services/download/{typ}/{isin}/{d}"


def kepler_report_links(fonds: list[dict], reps: dict) -> dict[str, list[str]]:
    """KEPLER-Fonds ohne aktuellen Bericht (älter als 7 Monate): öffentliche Download-Links der KAG
    ({midYearReports|accountabilityReports}/{ISIN}/{TTMMJJJJ}) für die letzten Monatsenden prüfen.
    Fehlende Berichte liefern eine leere Antwort; je Lauf begrenzt, Treffer werden gemerkt."""
    cache = load(DATA / "report_kepler.json") or {}
    left = [400 if MODE == "nightly" else 30]
    start = left[0]
    d_ = lambda x: datetime.strptime(x, "%d.%m.%Y") if x else datetime(1900, 1, 1)  # noqa: E731

    def probe(url: str) -> bool:
        left[0] -= 1
        try:
            with HTTP.get(url, timeout=40, stream=True) as r:
                if r.status_code != 200:
                    return False
                buf = b""
                for ch in r.iter_content(64):
                    buf += ch
                    if len(buf) >= 4:
                        break
                return buf.startswith(b"%PDF")
        except Exception:
            return False

    for f in fonds:
        if f.get("kag") != "KEPLER-FONDS KAG" or not f.get("isins"):
            continue
        cur = reps.get(f["name"]) or {}
        c = cache.get(f["name"]) or {}
        if cur.get("stichtag") and (NOW.replace(tzinfo=None) - d_(cur["stichtag"])).days < 213:
            continue
        if cur.get("items") and c.get("checked") and (NOW - datetime.fromisoformat(c["checked"])).total_seconds() < 20 * 3600:
            continue
        if left[0] <= 0:
            break
        since = (c.get("d") or "") if cur.get("items") else ""  # ohne gültigen Bestand alle Monatsenden neu prüfen
        hit = None
        for d in month_ends(14):  # JJJJMMTT, neueste zuerst -> erster Treffer ist der aktuellste Bericht
            if d <= since or left[0] <= 0:
                break
            for typ in ("midYearReports", "accountabilityReports"):
                for isin in f["isins"][:6]:  # nicht für jede Tranche hinterlegt
                    url = KEP_DOC.format(typ=typ, isin=isin, d=d[6:] + d[4:6] + d[:4])
                    if probe(url):
                        hit = (url, d)
                        break
                    time.sleep(0.1)
                if hit:
                    break
            if hit:
                break
        if hit:
            cache[f["name"]] = {"url": hit[0], "d": hit[1], "checked": NOW.isoformat()}
        elif left[0] > 0:
            cache[f["name"]] = {**c, "checked": NOW.isoformat()}
    save(DATA / "report_kepler.json", cache, quiet=True)
    out = {n: [v["url"]] for n, v in cache.items() if v.get("url")}
    log(f"  KEPLER-Berichtslinks: {len(out)} Fonds ({start - left[0]} Abfragen)")
    return out


def load_fund_reports() -> dict:
    """Berichte aller Fonds mit ISIN laden (Cache: nur neue Berichte werden geladen und gelesen)."""
    from concurrent.futures import ThreadPoolExecutor
    fonds = fonds_catalog()[1]
    cache = load(DATA / "fund_reports.json") or {}
    for n_, v_ in list(cache.items()):  # unplausible Bestände (Summe weit über 100 %, z. B. alte Käufe/Verkäufe-Liste) verwerfen und neu lesen
        sw = sum(float(it.get("w") or 0) for it in v_.get("items") or [])
        if sw > 130:
            log(f"  Bericht {n_}: Summe der Gewichte {sw:.0f} % – wird neu gelesen")
            pc_ = load(DATA / "report_pdfs.json") or {}
            if v_.get("url") in pc_:
                del pc_[v_["url"]]
                save(DATA / "report_pdfs.json", pc_, quiet=True)
            del cache[n_]
    todo = [f for f in fonds if f.get("isins") and f.get("kag") not in ("KEPLER-FONDS KAG", "Flossbach von Storch")]  # Raiffeisen KAG und andere deutsche/österr. KAGs (avl)

    def one(f):
        old = cache.get(f["name"]) or {}
        if old.get("url", "").startswith("https://dl.avl") and old.get("pv") != 2:  # Gebühren/Tranchen/Kurse nachtragen (einmalig)
            try:
                rp_ = parse_any_report(HTTP.get(old["url"], timeout=90).content)
                if rp_.get("items"):
                    old = {**old, "items": rp_["items"], "gebuehr": rp_.get("gebuehr") or {}, "tlab": rp_.get("tlab") or {}, "pv": 2}
            except Exception:
                pass
        if old.get("checked") and (NOW - datetime.fromisoformat(old["checked"])).days < 6 and old.get("items") is not None:
            return f["name"], old
        hit = find_report(f["isins"], old.get("d"))
        if not hit:
            return f["name"], {**old, "checked": NOW.isoformat()}
        url, typ, d = hit
        try:
            rep = parse_any_report(HTTP.get(url, timeout=90).content)
        except Exception as ex:
            log(f"  Bericht {f['name']}: nicht lesbar ({ex})")
            return f["name"], {**old, "checked": NOW.isoformat()}
        if not rep["items"]:
            return f["name"], {**old, "checked": NOW.isoformat()}
        return f["name"], {"url": url, "typ": REPORT_TYP[typ], "d": d, "stichtag": rep["stichtag"] or f"{d[6:]}.{d[4:6]}.{d[:4]}",
                           "items": rep["items"], "tranchen": rep["tranchen"], "gebuehr": rep.get("gebuehr") or {}, "tlab": rep.get("tlab") or {}, "pv": 2,
                           "checked": NOW.isoformat()}

    with ThreadPoolExecutor(6) as ex:
        for name, val in ex.map(one, todo):
            if val:
                cache[name] = val
    # Fonds mit hinterlegten Bericht-Links (z. B. KEPLER) und PDFs in manual/berichte/
    pcache = load(DATA / "report_pdfs.json") or {}
    cand: dict[str, list[dict]] = {}
    srcs = [(f["name"], u) for f in fonds for u in (f.get("berichte") or [])]
    for f in fonds:  # Flossbach von Storch: aktueller Jahres- und Halbjahresbericht (feste Adresse, monatlich neu gelesen)
        if f.get("kag") == "Flossbach von Storch" and f.get("isins"):
            srcs += [(f["name"], FVS_DOC.format(isin=f["isins"][0], typ=t) + f"#m{NOW:%Y%m}") for t in ("sar", "ar")]
    srcs += [(n, u) for n, us in tt_report_links(fonds).items() for u in us]
    srcs += [(n, u) for n, us in kepler_report_links(fonds, cache).items() for u in us]
    for p_ in sorted((ROOT / "manual" / "berichte").glob("*.pdf")) if (ROOT / "manual" / "berichte").exists() else []:
        srcs.append((None, "file:" + p_.name))
    for fname, u in srcs:
        pv_ = 3 if "kepler" in u else 2  # v3: KEPLER-Berichte ohne die Käufe/Verkäufe-Liste neu lesen
        if u in pcache and pcache[u].get("items") and pcache[u].get("pv") != pv_:
            del pcache[u]  # einmalig neu lesen
        if u not in pcache:
            try:
                if u.startswith("file:"):
                    raw = (ROOT / "manual" / "berichte" / u[5:]).read_bytes()
                else:
                    resp = None
                    alts = [u] + ([u.replace("https://markets.easybank.at/", h) for h in ("https://www.easybank.at/", "https://easybank.at/")]
                                  if u.startswith("https://markets.easybank.at/") else [])
                    for au in alts:  # derselbe Dokumentenbereich ist unter mehreren Adressen erreichbar
                        try:
                            resp = HTTP.get(au, timeout=90)
                        except Exception:
                            continue
                        if resp.status_code == 200 and resp.content.startswith(b"%PDF"):
                            break
                    if resp is None or resp.status_code != 200 or not resp.content.startswith(b"%PDF"):
                        log(f"  Bericht {u.rsplit('/', 1)[-1]}: nicht abrufbar (HTTP {resp.status_code if resp is not None else '-'})")
                        continue  # später erneut versuchen
                    raw = resp.content
                ff = next((x for x in fonds if x["name"] == fname), None) if fname else None
                rp = parse_fvs_report(raw, (ff.get("match") or ff["name"]).replace("Flossbach von Storch - ", "")) if "fvs.com" in u and ff else parse_any_report(raw)
                pcache[u] = {**{k: rp.get(k) for k in ("stichtag", "items", "tranchen", "typ", "gebuehr", "tlab")}, "pv": pv_}
            except Exception as ex:
                log(f"  Bericht {u.rsplit('/', 1)[-1]}: nicht lesbar ({ex})")
                if "Timeout" in type(ex).__name__ or "Connection" in type(ex).__name__:
                    continue  # Netzwerkfehler: im nächsten Lauf erneut versuchen
                pcache[u] = {"items": []}
        rp = pcache[u]
        if not rp.get("items"):
            continue
        if not fname:  # PDF aus dem Ordner: Fonds über Tranchen-ISINs zuordnen
            tr = set(rp.get("tranchen") or [])
            fname = next((f["name"] for f in fonds if tr & set(f.get("isins") or [])), None)
        if fname:
            cand.setdefault(fname, []).append({**rp, "url": u if not u.startswith("file:") else "manual/berichte/" + u[5:]})
    d_ = lambda x: datetime.strptime(x, "%d.%m.%Y") if x else datetime(1900, 1, 1)  # noqa: E731
    for fname, lst in cand.items():
        best = max(lst, key=lambda r_: d_(r_.get("stichtag")))
        cur = cache.get(fname) or {}
        if not cur.get("items") or d_(best["stichtag"]) >= d_(cur.get("stichtag")):
            f = next(x for x in fonds if x["name"] == fname)
            cache[fname] = {"url": best["url"], "typ": best.get("typ") or "Bericht", "stichtag": best["stichtag"], "items": best["items"],
                            "tranchen": sorted(set((best.get("tranchen") or []) + (f.get("isins") or []))),
                            "gebuehr": best.get("gebuehr") or {}, "tlab": best.get("tlab") or {}, "checked": NOW.isoformat()}
    save(DATA / "report_pdfs.json", pcache, quiet=True)
    save(DATA / "fund_reports.json", cache, quiet=True)
    n = sum(1 for v in cache.values() if v.get("items"))
    log(f"  Fondsberichte: {n} Fonds mit Vermögensaufstellung (Raiffeisen automatisch, {len(cand)} über Links/Ordner)")
    return cache


def guess_symbols(it: dict) -> list[str]:
    cur, t, code, isin = it.get("cur"), (it.get("tick") or "").strip("/"), it.get("code") or "", it["isin"]
    if code:
        if cur == "HKD":
            return [code.zfill(4) + ".HK"]
        if cur == "JPY":
            return [code + ".T"]
        if cur == "KRW":
            return [code.zfill(6) + ".KS", code.zfill(6) + ".KQ"]
        if cur == "TWD":
            return [code + ".TW", code + ".TWO"]
        if cur == "CNY":
            return [code.zfill(6) + (".SS" if code.startswith("6") else ".SZ")]
        if cur == "INR":
            return []
    if not t:
        return []
    t = t.replace("/", "-").replace(".", "-")
    if cur == "EUR":
        first = EUR_SUFFIX.get(isin[:2])
        sufs = ([first] if first else []) + [s for s in (".DE", ".PA", ".MI", ".AS", ".MC") if s != first]
        return [t + s for s in sufs]
    suf = CUR_SUFFIX.get(cur)
    if suf is None:
        return []
    out = [t + suf]
    if cur in ("SEK", "DKK", "NOK") and len(t) > 3 and t[-1] in "AB" and "-" not in t:
        out.append(t[:-1] + "-" + t[-1] + suf)
    if cur == "GBP" and not t.endswith("-"):
        out.append(t.rstrip("-") + ".L")
    return list(dict.fromkeys(out))


_RES_LEFT = [0]


def resolve_positions(items: list[dict], keys: dict, first: dict, isin_map: dict, min_w: float = 0.0) -> dict[str, str]:
    """ISIN → Yahoo-Symbol für Aktienpositionen: ETF-Listen, Firmenname, Börsenkürzel, zuletzt Yahoo-Suche."""
    cache = load(DATA / "fund_symbols.json") or {}
    out: dict[str, str] = {}
    pending: dict[str, dict] = {}
    for it in items:
        isin = it["isin"]
        if isin in out or isin in pending:
            continue
        if isin in isin_map:
            out[isin] = isin_map[isin]
            continue
        k = name_key(it["name"])
        if k and k in keys:
            out[isin] = keys[k]
            continue
        c = cache.get(isin)
        if c and (c[0] or (len(c) > 2 and (NOW - datetime.fromisoformat(c[1])).days < 30)):
            if c[0]:
                out[isin] = c[0]
            continue
        if it.get("w", 1) >= min_w:
            pending[isin] = it
    if pending:
        cands = {isin: guess_symbols(it) for isin, it in pending.items()}
        allc = sorted({s for v in cands.values() for s in v})
        have = history_block(allc, period="5d", interval="1d") if allc else {}
        ok = {s for s, v in have.items() if v is not None and len(v)}
        searched = 0
        for isin, it in sorted(pending.items(), key=lambda x: -(x[1].get("w") or 0)):
            sym = next((s for s in cands[isin] if s in ok), None)
            tried = bool(cands[isin])
            if not sym and _RES_LEFT[0] > 0:
                _RES_LEFT[0] -= 1
                tried = True
                searched += 1
                try:
                    q = [x for x in (yf.Search(it["name"][:40], max_results=5).quotes or []) if x.get("quoteType") == "EQUITY"]
                    sym = q[0]["symbol"] if q else None
                except Exception:
                    sym = None
            if sym or tried:
                cache[isin] = [sym or "", NOW.isoformat(), 1]
            if sym:
                out[isin] = sym
        save(DATA / "fund_symbols.json", cache, quiet=True)
        log(f"  Fondspositionen: {len(pending)} neue ISINs geprüft, {sum(1 for i in pending if i in out)} zugeordnet ({searched} per Suche)")
    return out


def extra_rows(syms: set[str], have: set[str], limit=None) -> list[dict]:
    """Kennzahlen für Fondstitel außerhalb des Universums (Cache, Auffrischung alle 14 Tage)."""
    limit = limit or (400 if MODE == "nightly" else 150)
    cache = load(DATA / "fund_extra3.json") or {}
    need = [s for s in sorted(syms - have) if s not in cache or (NOW - datetime.fromisoformat(cache[s]["upd"])).days >= 14][:limit]
    got, fail = {}, 0
    for sym in need:
        if elapsed_min() > (95 if MODE == "nightly" else 25):
            break
        try:
            inf = yf.Ticker(sym).info or {}
        except Exception:
            inf = {}
        if inf.get("marketCap") or inf.get("trailingPE") or inf.get("sector"):
            got[sym] = inf
        else:
            fail += 1
        time.sleep(0.15)
    fx = fx_to_eur({(i.get("currency") or "") for i in got.values()} | {"USD"})
    for sym, g in got.items():
        px = g.get("currentPrice") or g.get("regularMarketPrice")
        fx_ = fix_fundamentals(g, px)
        dy = fx_["dy"]
        pct_ = lambda v: rnd(v * 100, 1) if v is not None else None  # noqa: E731
        cache[sym] = {"upd": NOW.isoformat(), "row": {
            "s": sym, "n": g.get("longName") or g.get("shortName") or sym, "sec": sector_de(g.get("sector")), "c": g.get("country"),
            "cur": g.get("currency"), "mcap": rnd(to_eur(g.get("marketCap"), g.get("currency"), fx), 0) if g.get("marketCap") else None,
            "pe": rnd(fx_["tpe"], 1), "fpe": rnd(fx_["fpe"], 1), "dy": rnd(dy, 2), "roe": pct_(g.get("returnOnEquity")),
            "eg": pct_(g.get("earningsGrowth", g.get("earningsQuarterlyGrowth"))),
            "feg": rnd(fx_["feg"] * 100, 1) if fx_["feg"] is not None else None,
            "up": rnd(fx_["up"] * 100, 1) if fx_["up"] is not None else None,
            "ni": ni_eur(g.get("netIncomeToCommon"), fx_["ni_cur"], fx), "x": 1}}
    save(DATA / "fund_extra3.json", cache, quiet=True)
    log(f"  Zusatztitel für Fonds: {len(syms - have)} außerhalb des Universums, {len(got)} neu geladen, {fail} ohne Daten, {sum(1 for s in syms - have if s in cache)} verfügbar")
    return [cache[s]["row"] for s in sorted(syms - have) if s in cache]


_UP = {"AG", "SE", "SA", "NV", "PLC", "ASA", "AB", "SPA", "INC", "ADR", "LP", "CO", "KGAA", "A/S", "OYJ", "BV", "ESG", "ETF", "USA", "UK"}


def nice_name(n: str) -> str:
    return " ".join(w if w.upper() in _UP and len(w) <= 4 else w.capitalize() if not any(c.isdigit() for c in w) else w
                    for w in str(n).split()).replace(" Co ", " Co. ")


def factsheet_top10(url: str) -> tuple[str | None, list[tuple[str, float]]]:
    import pypdf
    r = pypdf.PdfReader(io.BytesIO(HTTP.get(url, timeout=60).content))
    txt = "\n".join((p.extract_text() or "") for p in r.pages)
    m = re.search(r"(?:as at|Stand)[:\s]+(\d{1,2}[-\./][A-Za-z0-9]{2,3}[-\./]\d{4})", txt)
    if not m:
        mg = re.search(r"zum (\d{1,2})\. ?([A-Za-zä]{3,4})\.? (\d{4})", txt)
        mon = {"jan": 1, "feb": 2, "mär": 3, "mrz": 3, "apr": 4, "mai": 5, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9, "okt": 10, "nov": 11, "dez": 12}
        if mg and mg.group(2).lower() in mon:
            return_stand = f"{int(mg.group(1)):02d}.{mon[mg.group(2).lower()]:02d}.{mg.group(3)}"
            m = re.match(r"(.*)", return_stand)
    i = max(txt.find("Top 10 Holdings"), txt.find("Top-10-Positionen"), txt.find("Top 10 Positionen"))
    out = []
    for ln in (txt[i:].splitlines()[1:16] if i >= 0 else []):
        if re.match(r"^(Total|Summe|Gesamt|Portfolio insgesamt)", ln.strip()):
            break
        mm = re.match(r"^(.+?)\s+(\d{1,2}[\.,]\d{2})\s?%\s*$", ln.strip())
        if mm:
            out.append((mm.group(1).strip(), float(mm.group(2).replace(",", "."))))
    stand = m.group(1) if m else None
    if stand:
        for fmt_ in ("%d-%b-%Y", "%d.%m.%Y", "%d/%m/%Y"):
            try:
                stand = datetime.strptime(stand, fmt_).strftime("%d.%m.%Y")
                break
            except ValueError:
                pass
    return stand, out


def search_symbol(name: str, cache: dict) -> str | None:
    k = "N:" + name_key(name)
    if k in cache:
        return cache[k][0] or None
    try:
        q = [x for x in (yf.Search(name, max_results=5).quotes or []) if x.get("quoteType") == "EQUITY"]
        sym = q[0]["symbol"] if q else None
    except Exception:
        sym = None
    cache[k] = [sym or "", NOW.isoformat(), 1]
    return sym


# Index-Gleichheit: (Muster im ETF-Namen, Kandidaten [(ETF mit bekanntem Bestand, Ausschnitt)], Beschriftung) – erste passende Regel
# gilt; innerhalb der Regel der erste Kandidat mit Daten (zuerst ETFs mit genau diesem Index, zuletzt Ausschnitt aus dem MSCI World)
_W = "IE00B4L5Y983"  # iShares Core MSCI World
_WS = lambda sec, x: [(x, None), (_W, {"sec": sec})]  # noqa: E731
ETF_PROXY = [
    (r"MSCI WORLD.*QUALITY", [("IE00BP3QZ601", None), ("IE00BL25JL35", None)], ""),
    (r"MSCI WORLD.*VALUE", [("IE00BP3QZB59", None)], ""),
    (r"MSCI WORLD.*MOMENTUM", [("IE00BP3QZ825", None)], ""), (r"MSCI WORLD.*MIN.*VOL", [("IE00B8FHGS14", None)], ""),
    (r"MSCI WORLD.*(INFORMATION TECH|\bIT\b)", _WS("Technologie", "IE00BM67HT60"), "Sektor Technologie"),
    (r"MSCI WORLD.*FINANCIAL", _WS("Finanzen", "IE00BM67HL84"), "Sektor Finanzen"),
    (r"MSCI WORLD.*HEALTH", _WS("Gesundheit", "IE00BM67HK77"), "Sektor Gesundheit"),
    (r"MSCI WORLD.*CONSUMER DISCR", _WS("Zyklischer Konsum", "IE00BM67HP23"), "Sektor zyklischer Konsum"),
    (r"MSCI WORLD.*CONSUMER STAP", _WS("Basiskonsum", "IE00BM67HN09"), "Sektor Basiskonsum"),
    (r"MSCI WORLD.*UTILIT", _WS("Versorger", "IE00BM67HQ30"), "Sektor Versorger"),
    (r"MSCI WORLD.*ENERGY", _WS("Energie", "IE00BM67HM91"), "Sektor Energie"),
    (r"MSCI WORLD.*INDUSTRIAL", _WS("Industrie", "IE00BM67HV82"), "Sektor Industrie"),
    (r"MSCI WORLD.*MATERIAL", _WS("Rohstoffe", "IE00BM67HS53"), "Sektor Rohstoffe"),
    (r"MSCI WORLD.*COMMUNICATION", _WS("Kommunikation", "IE00BM67HR47"), "Sektor Kommunikation"),
    (r"MSCI WORLD.*REAL ESTATE", [(_W, {"sec": "Immobilien"})], "Sektor Immobilien"),
    (r"MSCI ACWI|MSCI ALL COUNTRY|MSCI AC WORLD", [("IE00B6R52259", None), ("IE00B44Z5B48", None)], ""),
    (r"MSCI WORLD", [(_W, None), ("IE00BJ0KDQ92", None), ("IE00BFY0GT14", None)], ""),
    (r"MSCI USA|MSCI US\b|MSCI NORTH AMERICA", [("IE00B52SFT06", None), ("IE00BJ0KDR00", None), (_W, {"c": {"United States"}})], ""),
    (r"S&P 500", [("IE00B5BMR087", None)], ""),
    (r"MSCI EUROPE|MSCI EUR\b", [("IE00B4K48X80", None), ("IE00B1YZSC51", None)], ""),
    (r"STOXX EUROPE 600", [("DE0002635307", None)], ""), (r"EURO STOXX 50", [("IE00B53L3W79", None)], ""),
    (r"MSCI EM\b|MSCI EMERGING|EMERGING MARKETS", [("IE00B0M63177", None), ("IE00BTJRMP35", None)], ""),
    (r"MSCI JAPAN", [("LU0274209740", None), (_W, {"c": {"Japan"}})], ""),
    (r"MSCI CANADA", [(_W, {"c": {"Canada"}})], "Kanada-Anteil"),
    (r"PACIFIC EX.?JAPAN", [("IE00B52MJY50", None), (_W, {"c": {"Australia", "Hong Kong", "Singapore", "New Zealand"}})], ""),
]
_SUF_C = {".TO": "Canada", ".T": "Japan", ".AX": "Australia", ".HK": "Hong Kong", ".SI": "Singapore", ".NZ": "New Zealand",
          ".L": "United Kingdom", ".SW": "Switzerland", ".DE": "Germany", ".PA": "France", ".AS": "Netherlands"}
_C_ALIAS = {"USA": "United States", "US": "United States", "Vereinigte Staaten": "United States", "Japan": "Japan",
            "Kanada": "Canada", "Australien": "Australia", "Singapur": "Singapore", "Neuseeland": "New Zealand", "Hongkong": "Hong Kong"}


_BOND_RX = re.compile(r"BOND|GOVT|GOVERNMENT|TREASUR|CORP|AGGREGATE|ANLEIHE|RENTEN|HIGH YIELD|MONEY|GELDMARKT|INFLATION|\bOVERNIGHT|\bSOVEREIGN", re.I)
_ROMAN = {"II", "III", "IV", "V", "VI", "VII", "VIII"}
# iShares-ETFs ohne Umbrella im Namen: wahrscheinliche Umbrellas (werden der Reihe nach geprüft)
ISH_PLC_TRY = ["iv", "ii", "iii", "i"]


def auto_etfs(reps: dict, cfg: dict) -> list[dict]:
    """Aktien-ETFs aus den Vermögensaufstellungen der Fonds, die nicht selbst konfiguriert sind, mit eigener Bestandsquelle
    (Xtrackers- und SPDR-Positionslisten, iShares-Sammelberichte). Nur für den Fonds-Durchblick, nicht in der ETF-Liste."""
    have = {e["isin"] for e in cfg.get("etfs", [])}
    tr = {i for r in reps.values() for i in (r.get("tranchen") or [])}
    cand: dict[str, str] = {}
    for r in reps.values():
        for it in r.get("items") or []:
            i = it["isin"]
            if pos_kind(it) != "fonds" or i in have or i in tr or i in cand or not i.startswith(("IE", "LU", "DE")):
                continue
            nm = f"{it.get('name') or ''} {it.get('tick') or ''}".upper()
            if not re.search(r"\bETF\b|UCITS|XTRACKERS|ISHARES|SPDR", nm) or _BOND_RX.search(nm):
                continue
            cand[i] = nm
    figi = load(DATA / "etf_figi.json") or {}
    spdr = [i for i, nm in cand.items() if re.search(r"SPDR|SSGA", nm) and not (figi.get(i) and (NOW - datetime.fromisoformat(figi[i]["_d"])).days < 90)]
    for k in range(0, len(spdr), 10):
        chunk = spdr[k:k + 10]
        try:
            res = HTTP.post("https://api.openfigi.com/v3/mapping", json=[{"idType": "ID_ISIN", "idValue": i} for i in chunk], timeout=40).json()
        except Exception as ex:
            log(f"  OpenFIGI ETF: {ex}")
            break
        for i, x in zip(chunk, res):
            de = [d for d in (x.get("data") or []) if d.get("exchCode") in ("GR", "GY", "GS", "GT", "GF", "GD", "GH", "GM", "GI")]
            figi[i] = {"ticker": de[0]["ticker"] if de else None, "_d": NOW.isoformat()}
        time.sleep(2.6)
    save(DATA / "etf_figi.json", figi, quiet=True)
    out = []
    for i, nm in cand.items():
        e = {"isin": i, "name": etf_name(nm.split(" ETF ")[0] + (" ETF" if " ETF" in nm else "")), "ticker": None, "auto": True}
        if re.search(r"XTRACKERS|X-TRACKERS", nm):
            e["holdings"] = {"anbieter": "xtrackers", "quelle": "Positionsliste Xtrackers"}
        elif re.search(r"SPDR|SSGA", nm):
            t = (figi.get(i) or {}).get("ticker")
            if not t:
                continue
            e["holdings"] = {"anbieter": "spdr", "ticker": t, "quelle": "Positionsliste SPDR"}
        elif re.search(r"I?SHARES", nm):
            m = re.match(r"^I?SHARES(?:\s+([IVX]+))?\s+PLC\s+-\s+(.+)$", nm.strip())
            rest = m.group(2) if m else nm.strip()
            plc = (m.group(1) or "i").lower() if m and (not m.group(1) or m.group(1) in _ROMAN) else None
            ucits = rest.find("UCITS")
            fonds = (rest[:ucits] if ucits > 0 else rest).strip() + " UCITS ETF"
            fonds = re.sub(r"^I?SHARES\s+", "", fonds)
            fonds = "iShares " + fonds
            e["holdings"] = {"bericht": {"plc": plc, "fonds": fonds} if plc else {"plc_try": ISH_PLC_TRY, "fonds": fonds},
                             "quelle": "iShares-Sammelbericht"}
        else:
            continue
        out.append(e)
    if out:
        log(f"  ETFs aus Dachfonds automatisch ergänzt: {len(out)} (" + ", ".join(sorted({(e['holdings'].get('anbieter') or 'ishares') for e in out})) + ")")
    return out


def sym_match(sym: str, d: dict, flt: dict) -> bool:
    if flt.get("sec"):
        return d.get("sec") == flt["sec"]
    if flt.get("c"):
        c = _C_ALIAS.get(d.get("c") or "", d.get("c"))
        if not c:
            suf = "." + sym.rsplit(".", 1)[1] if "." in sym else ""
            c = _SUF_C.get(suf) or ("United States" if not suf else None)
        return c in flt["c"]
    return True


def etf_name(n: str) -> str:
    """Lesbarer ETF-Name ohne Umbrella-Präfix, z. B. „ISHARES III PLC - ISHARES CORE MSCI WORLD …" -> „iShares Core MSCI World …"."""
    n = re.sub(r"^.*?\b(?:PLC|ICAV|SICAV|FUND|SOLUTIONS|EASY|ETFS EUROPE I PLC)\s+-\s+", "", n or "", flags=re.I)
    n = re.sub(r"^XTRACKERS\s+-\s+", "", n, flags=re.I)
    n = re.sub(r"^SHARES\b", "ISHARES", n)
    n = re.sub(r"\(AC?$", "(Acc)", n.strip())
    out = []
    for w in n.split():
        up = w.upper()
        if up in ("MSCI", "ETF", "UCITS", "USD", "EUR", "ACWI", "EM", "USA", "UK", "SPDR", "S&P", "ESG", "SRI", "IMI", "ECPI", "BNP", "UBS", "IE", "DIST", "ACC", "II", "III", "IV", "V", "VI", "VII", "1C"):
            out.append({"DIST": "Dist", "ACC": "Acc"}.get(up, up))
        elif up.startswith("ISHARES"):
            out.append("iShares" + w[7:].lower())
        else:
            out.append(w[:1].upper() + w[1:].lower())
    return " ".join(out).replace("(dist)", "(Dist)").replace("(acc)", "(Acc)").replace("Wisdomtree", "WisdomTree")


def bond_stats(its: list[dict], stichtag: str | None) -> dict | None:
    """Anleihenteil eines Fonds laut Bericht: Rendite auf Verfall und mod. Duration je Anleihe (Kurs zum Stichtag,
    Kupon und Fälligkeit aus der Bezeichnung), daraus gewichtete Durchschnitte und Laufzeitenprofil."""
    bonds = [it for it in its if pos_kind(it) == "anleihe"]
    if not bonds:
        return None
    try:
        today = datetime.strptime(stichtag, "%d.%m.%Y") if stichtag else datetime(NOW.year, NOW.month, NOW.day)
    except ValueError:
        today = datetime(NOW.year, NOW.month, NOW.day)
    tot = sum(b["w"] for b in bonds) or 1
    rows, wy, wd, wk, wr, wsum, dsum = [], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    ladder = {"< 1 J.": 0.0, "1–3 J.": 0.0, "3–5 J.": 0.0, "5–7 J.": 0.0, "7–10 J.": 0.0, "10–20 J.": 0.0, "> 20 J.": 0.0}
    var = re.compile(r"variabel|floating|FRN|float", re.I)
    for b in bonds:
        cpn, mat = parse_bond_ticker(" " + (b.get("name") or "") + " " + (b.get("tick") or "") + " ")
        approx = False
        if not mat:  # Flossbach von Storch: „3,625% NOVO NORDISK FIN 3.625% 25-27/05/2037“ = Emissionsjahr-TT/MM/JJJJ
            mf = re.search(r"\b\d{2}-(\d{2})/(\d{2})/(\d{4})\b", b.get("name") or "")
            if mf:
                mat = f"{mf.group(3)}-{mf.group(2)}-{mf.group(1)}"
                if cpn is None:
                    mc = re.match(r"^\s*(\d+[,.]\d+)\s*%", b.get("name") or "")
                    cpn = float(mc.group(1).replace(",", ".")) if mc else None
        if not mat:  # KEPLER: „2,7500 % OESTERREICH 24/34 MTN" -> Kupon, Fälligkeitsjahr (Tag unbekannt: Jahresmitte)
            mk = re.match(r"^\s*(\d+,\d+)\s*%\s+.*?\b(\d{2})\s?[/-]\s?(\d{2})\b", b.get("name") or "")
            if mk:
                yy = int(mk.group(3))
                cpn, mat, approx = float(mk.group(1).replace(",", ".")), f"{2000 + yy if yy < 70 else 1900 + yy}-06-30", True
        flo = bool(var.search(b.get("grp") or "") or var.search(b.get("name") or ""))
        y = d = rl = None
        if mat:
            try:
                md = datetime.strptime(mat, "%Y-%m-%d")
            except ValueError:
                md = None
            if md and md > today:
                rl = (md - today).days / 365.25
                if flo:
                    d = 0.25
                elif cpn is not None and b.get("px") and 20 < b["px"] < 250:
                    y, d = bond_yield(b["px"], cpn, md, today)
        if rl is not None:
            k = "< 1 J." if rl < 1 else "1–3 J." if rl < 3 else "3–5 J." if rl < 5 else "5–7 J." if rl < 7 else "7–10 J." if rl < 10 else "10–20 J." if rl < 20 else "> 20 J."
            ladder[k] += b["w"]
        if d is not None:
            wd += d * b["w"]
            dsum += b["w"]
        if y is not None and -5 < y < 40:
            wy += y * b["w"]
            wk += (cpn or 0) * b["w"]
            wr += (rl or 0) * b["w"]
            wsum += b["w"]
        lfd = rnd(cpn / b["px"] * 100, 2) if flo and cpn and b.get("px") and 20 < b["px"] < 250 else None  # variabel/Hybrid: laufende Verzinsung (Kupon / Kurs)
        rows.append([(b["name"] + (" " + b["tick"] if b.get("tick") and "/" in b["tick"] else ""))[:60], rnd(b["w"], 2), cpn, mat, rnd(b.get("px"), 2), y, d, b.get("cur"), "var" if flo else ("~" if approx else ""), lfd])
    if not dsum:
        return {"n": len(bonds), "w": rnd(tot, 1), "cov": 0, "ladder": [[k, rnd(v, 1)] for k, v in ladder.items() if v]}
    return {"n": len(bonds), "w": rnd(tot, 1), "y": rnd(wy / wsum, 2) if wsum else None, "d": rnd(wd / dsum, 2),
            "kupon": rnd(wk / wsum, 2) if wsum else None, "rlz": rnd(wr / wsum, 1) if wsum else None,
            "cov": rnd(dsum / tot * 100, 0), "covy": rnd(wsum / tot * 100, 0), "stichtag": stichtag,
            "ladder": [[k, rnd(v / tot * 100, 1)] for k, v in ladder.items() if v],
            "top": sorted(rows, key=lambda r: -(r[1] or 0))[:30]}


# Vollständige Aktienbestände je Fonds/ETF für die Überschneidungsrechnung – auch Titel, die keinem Symbol im Universum
# zugeordnet werden konnten (Schlüssel dann über den Namen). Halter -> [(Name, Gewicht in %, Symbol oder None)]
OV: dict[str, list] = {}
_YH_SYMS: set[str] = set()  # Titel aus Yahoo-Top-Positionen (z. B. Themen-ETFs) – kommen beim nächsten Lauf ins Aktien-Universum


def ov_maps() -> dict[str, dict[str, float]]:
    """Halter -> {Schlüssel: Gewicht}; Schlüssel = Symbol, sonst über den Namen auf ein bekanntes Symbol gemappt, sonst „N:Name“."""
    k2 = lambda n: " ".join((name_key(n) or "").split()[:2])  # noqa: E731
    alias: dict[str, str] = {}
    for lst in OV.values():
        for n, _, s in lst:
            if s and k2(n):
                alias.setdefault(k2(n), s)
    out = {}
    for h, lst in OV.items():
        m: dict[str, float] = {}
        for n, w, s in lst:
            if not w or w <= 0:
                continue
            k = s or alias.get(k2(n)) or ("N:" + k2(n) if k2(n) else None)
            if k:
                m[k] = m.get(k, 0) + w
        if m:
            out[h] = {k: rnd(v, 3) for k, v in m.items() if v >= 0.01}
    return out


# Bloomberg-Börsenkürzel (z. B. „6701 JP“ in Anbieterlisten) -> Yahoo-Endung
BBG_SUFFIX = {"US": "", "UN": "", "UW": "", "UQ": "", "JP": ".T", "JT": ".T", "GY": ".DE", "GR": ".DE", "GF": ".F", "FH": ".HE",
              "KS": ".KS", "KQ": ".KQ", "LN": ".L", "CN": ".TO", "CT": ".TO", "CV": ".V", "PW": ".WA", "SP": ".SI", "FP": ".PA",
              "NA": ".AS", "SM": ".MC", "IM": ".MI", "SW": ".SW", "SE": ".SW", "SS": ".ST", "DC": ".CO", "NO": ".OL", "AU": ".AX",
              "AT": ".AX", "HK": ".HK", "TT": ".TW", "IN": ".NS", "AV": ".VI", "BB": ".BR", "ID": ".IR", "IT": ".TA", "LI": ".L"}


def manual_holdings(isin: str) -> tuple[list[dict], str | None]:
    """Vollständige Positionsliste, die Andi beim Anbieter heruntergeladen und unter manual/bestaende/{ISIN}.(csv|xlsx) abgelegt hat
    (für ETFs, deren Liste nicht frei abrufbar ist). -> [{name, w, isin, tick}], Stand (Dateidatum bzw. Angabe in der Datei)"""
    base = ROOT / "manual" / "bestaende"
    fp = next((base / f"{isin}{ext}" for ext in (".xlsx", ".csv", ".xls") if (base / f"{isin}{ext}").exists()), None)
    if not fp:
        return [], None
    if fp.suffix == ".csv":
        raw = fp.read_bytes().decode("utf-8-sig", errors="replace")
        sep = ";" if raw.count(";") > raw.count(",") else ","
        import csv
        rows = list(csv.reader(io.StringIO(raw), delimiter=sep))
    else:
        rows = [[("" if c is None else c) for c in r] for r in pd.read_excel(fp, header=None).itertuples(index=False)]
    stand = None
    for r in rows[:15]:
        m = re.search(r"(\d{1,2})[./](\d{1,2})[./](\d{4})|(\d{4})-(\d\d)-(\d\d)|(\d{1,2}) (\w{3})\w* (\d{4})", " ".join(str(c) for c in r))
        if m:
            stand = m.group(0)
            if m.group(1) and "/" in stand:  # US-Format m/d/yyyy (VanEck)
                stand = f"{int(m.group(2)):02d}.{int(m.group(1)):02d}.{m.group(3)}"
            elif m.group(4):
                stand = f"{m.group(6)}.{m.group(5)}.{m.group(4)}"
            break
    hi = next((i for i, r in enumerate(rows[:30]) if any(re.search(r"(?i)^(name|holding|security|wertpapier|bezeichnung)", str(c).strip()) for c in r)
               and any(re.search(r"(?i)weight|gewicht|% of|anteil|net assets|%", str(c)) for c in r)), None)
    if hi is None:
        return [], stand
    head = [str(c).strip() for c in rows[hi]]
    col = lambda rx: next((i for i, h in enumerate(head) if re.search(rx, h, re.I)), None)  # noqa: E731
    ni = col(r"^(holding name|security name|name|holding|wertpapier|bezeichnung)")
    wi = col(r"% of net|weight|gewicht|anteil|% net|^%")
    ii, ti = col(r"isin"), col(r"ticker|symbol|kürzel")
    out = []
    for r in rows[hi + 1:]:
        if ni is None or wi is None or ni >= len(r) or wi >= len(r) or not str(r[ni]).strip():
            continue
        try:
            w = float(str(r[wi]).replace("%", "").replace(",", ".").strip())
        except ValueError:
            continue
        if w <= 0 or re.search(r"(?i)cash|other|total|summe|subtotal", str(r[ni])):
            continue
        out.append({"name": str(r[ni]).strip(), "w": w, "isin": str(r[ii]).strip().upper() if ii is not None and ii < len(r) else "",
                    "tick": str(r[ti]).strip() if ti is not None and ti < len(r) else ""})
    tot = sum(o["w"] for o in out)
    if out and tot < 2:  # Anteile als Bruch (0,07) statt Prozent
        for o in out:
            o["w"] *= 100
    if not stand:
        stand = datetime.fromtimestamp(fp.stat().st_mtime).strftime("%d.%m.%Y")
    return out, stand


def bbg_to_yahoo(t: str) -> str | None:
    m = re.match(r"^([A-Z0-9\.\-/]+)\s+([A-Z]{2})(?:\s+EQUITY)?$", (t or "").strip().upper())
    if not m or m.group(2) not in BBG_SUFFIX:
        return None
    base = m.group(1).replace("/", "-")
    suf = BBG_SUFFIX[m.group(2)]
    if suf == ".HK":
        base = base.zfill(4)
    return base + suf


def npos_f(its: list[dict]) -> int:
    return sum(1 for it in its if pos_kind(it) == "fonds")


def add_factsheets(cfg: dict, keys: dict, by_sym: dict, tops: dict, meta: dict, extra: set,
                   uni_rows: list | None = None, fund: dict | None = None):
    """Factsheet-Top-10 (iShares), Rest ggf. über Index-Näherung."""
    symc = load(DATA / "fund_symbols.json") or {}
    for e in cfg.get("etfs", []):
        src = e.get("holdings") or {}
        if not src.get("factsheet"):
            continue
        try:
            stand, top = factsheet_top10(src["factsheet"])
        except Exception as ex:
            log(f"  Factsheet {e.get('ticker')}: {ex}")
            continue
        if not top:
            continue
        hit, got, fs_ov = 0, set(), []
        for n, w in top:
            k = name_key(n)
            sym = keys.get(k) or search_symbol(n, symc)
            fs_ov.append((n, w, sym))
            if sym and sym not in got:
                by_sym.setdefault(sym, []).append([e["isin"], w])
                hit += 1
                got.add(sym)
                extra.add(sym)
        ts = sum(w for _, w in top)
        rest = []
        if src.get("filter") and uni_rows is not None:
            fh = [(s_, w) for s_, w in (filter_holdings(src["filter"], uni_rows, fund or {}) or []) if s_ not in got]
            tot = sum(w for _, w in fh) or 1
            rest = [(s_, w / tot * (100 - ts)) for s_, w in fh]
            for s_, w in rest:
                by_sym.setdefault(s_, []).append([e["isin"], rnd(w, 3)])
        tops[e["isin"]] = [[nice_name(n), w] for n, w in top]
        OV[e["isin"]] = fs_ov + [(s_, w, s_) for s_, w in rest]
        meta[e["isin"]] = {"art": "factsheet", "quelle": "Factsheet des Anbieters", "stichtag": stand, "n": len(top), "hit": hit,
                           "wsum": rnd(ts, 1), "wall": 100.0 if not rest else rnd(ts + sum(w for _, w in rest), 1), "url": src["factsheet"],
                           "rest": len(rest)}
        log(f"  Factsheet {e.get('ticker')}: Top {len(top)} ({sum(w for _, w in top):.1f} %), Stand {stand}")
    save(DATA / "fund_symbols.json", symc, quiet=True)


def add_report_holdings(cfg: dict, keys: dict, first: dict, by_sym: dict, tops: dict, meta: dict, isin_map: dict, extra: set,
                        uni_rows: list | None = None, fund: dict | None = None, reps: dict | None = None):
    """Echte Bestände der Fonds aus den Vermögensaufstellungen der Halbjahres-/Rechenschaftsberichte (inkl. Durchblick durch Subfonds/ETFs)."""
    reps = reps if reps is not None else load_fund_reports()
    by_isin = {}  # Tranchen-ISIN → Fondsname (für Dachfonds)
    for name, r in reps.items():
        for i in r.get("tranchen") or []:
            by_isin[i] = name
    allitems = [it for r in reps.values() for it in (r.get("items") or []) if pos_kind(it) == "aktie"]
    symmap = resolve_positions(allitems, keys, first, isin_map)
    for isin, sym in symmap.items():
        isin_map.setdefault(isin, sym)
    etf_w: dict[str, dict[str, float]] = {}
    for sym, lst in by_sym.items():
        for i, w in lst:
            if w is not None:
                etf_w.setdefault(i, {})[sym] = w
    # ETFs in Dachfonds, die nicht selbst im Universum sind: über ein ETF mit gleichem Index (ggf. Länder-/Sektor-Ausschnitt) zerlegen
    info = {r["s"]: {**r, **(fund.get(r["s"]) or {})} for r in (uni_rows or [])}
    etf_names = {e["isin"]: e.get("name") or e.get("ticker") or e["isin"] for e in cfg.get("etfs", [])}
    proxy_cache: dict[str, tuple] = {}

    def proxy(it: dict):
        """(Gewichte {Symbol: % des ETF}, Beschreibung) oder None"""
        if it["isin"] in proxy_cache:
            return proxy_cache[it["isin"]]
        nm = (it.get("name") or "").upper()
        res = None
        if re.search(r"BOND|GOVT|GOVERNMENT|TREASUR|CORP|AGGREGATE|ANLEIHE|RENTEN|HIGH YIELD|MONEY|GELDMARKT|INFLATION|\bEUR HEDG.*\bBD\b", nm):
            proxy_cache[it["isin"]] = None
            return None
        for rx, cands, lab in ETF_PROXY:
            if not re.search(rx, nm):
                continue
            for base, flt in cands:  # erste passende Regel entscheidet – kein Rückfall auf eine allgemeinere
                if base == it["isin"]:
                    continue
                bw = etf_w.get(base)
                if bw and flt:
                    sel = {s_: w for s_, w in bw.items() if sym_match(s_, info.get(s_) or {}, flt)}
                    tot = sum(sel.values())
                    bw = {s_: w / tot * 100 for s_, w in sel.items()} if tot > 0 else None
                if bw:
                    cut = lab or ("Länder-/Sektorausschnitt" if flt else "")
                    res = (bw, f"≈ {etf_names.get(base, base)}" + (f" · {cut}" if cut else ""))
                    break
            break
        proxy_cache[it["isin"]] = res
        return res
    durch: dict[str, dict[str, float]] = {}

    def equity(name, depth=0):
        """(Aktienpositionen als {Schlüssel: [Name, Gewicht %, Symbol]}, Anteile je Art)"""
        r = reps.get(name) or {}
        pos, art = {}, {"aktie": 0.0, "anleihe": 0.0, "fonds": 0.0, "sonst": 0.0}
        for it in r.get("items") or []:
            kd = pos_kind(it)
            art[kd] += it["w"]
            if kd == "aktie":
                sm = symmap.get(it["isin"])
                p = pos.setdefault(sm or it["isin"], [nice_name(it["name"]), 0.0, sm])  # gleicher Schlüssel wie Titel aus ETFs
                p[1] += it["w"]
            elif kd == "fonds" and depth < 2:
                sub = by_isin.get(it["isin"])
                if sub and sub != name:
                    sp, sa = equity(sub, depth + 1)
                    tot = sum(sa.values()) or 100
                    for k, (n, w, s) in sp.items():
                        p = pos.setdefault(k, [n, 0.0, s])
                        p[1] += w * it["w"] / tot
                    for k_ in ("aktie", "anleihe", "sonst"):  # Aktien-, Anleihen- und sonstigen Anteil des Subfonds übernehmen
                        art[k_] += sa[k_] * it["w"] / tot
                    art["fonds"] -= it["w"] * ((sa["aktie"] + sa["anleihe"] + sa["sonst"]) / tot)
                else:
                    ew = etf_w.get(it["isin"])
                    px = None if ew else proxy(it)
                    if px:
                        ew = px[0]
                    if depth == 0:
                        d_ = durch.setdefault(name, {"exakt": 0.0, "naeherung": 0.0, "offen": 0.0})
                        d_["exakt" if it["isin"] in etf_w else "naeherung" if px else "offen"] += it["w"]
                    if ew:
                        tot = sum(ew.values()) or 100
                        sc = 100 / tot if tot > 100.5 else 1  # Summe > 100 % (Rundung) auf 100 normieren
                        for s, w in ew.items():
                            p = pos.setdefault(s, [(info.get(s) or {}).get("n") or s, 0.0, s])
                            p[1] += w * sc * it["w"] / 100
                        art["aktie"] += it["w"]
                        art["fonds"] -= it["w"]
                    else:  # Fonds ohne bekannte Positionen: Art aus dem Namen (Aktienquote stimmt, Einzeltitel bleiben offen)
                        fk = fund_kind_by_name(it.get("name") or "")
                        if fk:
                            art[fk] += it["w"]
                            art["fonds"] -= it["w"]
        return pos, art

    nf = 0
    for name, r in reps.items():
        if not r.get("items"):
            continue
        key = "F:" + name
        pos, art = equity(name)
        agg: dict[str, float] = {}
        hit = 0
        for n, w, s in pos.values():
            if s:
                agg[s] = agg.get(s, 0) + w
                hit += 1
                extra.add(s)
        for s, w in agg.items():
            by_sym.setdefault(s, []).append([key, rnd(w, 3)])
        OV[key] = [(n, w, s or None) for n, w, s in pos.values()]
        grp: dict[str, list] = {}
        for k_, (n, w, s) in pos.items():
            nk = " ".join((name_key(n) or "").split()[:2])
            if nk:
                grp.setdefault(nk, []).append((s or k_, w))
        dups = {k_: v for k_, v in grp.items() if len(v) > 1}
        if dups:
            log(f"  {name}: {len(pos)} Titel, {len(dups)} Namensgruppen mit mehreren Symbolen, z. B. "
                + "; ".join(f"{k_}: " + ", ".join(f"{s_} {w_:.2f}" for s_, w_ in v[:3]) for k_, v in list(sorted(dups.items(), key=lambda x: -sum(w for _, w in x[1])))[:6]))
        tops[key] = [[n, rnd(w, 2)] for n, w, _ in sorted(pos.values(), key=lambda x: -x[1])[:10]]
        its = r.get("items") or []
        def plab(it):
            if pos_kind(it) != "fonds" or by_isin.get(it["isin"]):
                return None
            if it["isin"] in etf_w:
                m_ = meta.get(it["isin"]) or {}
                q_ = m_.get("quelle") or ""
                q_ = "Positionsliste des Anbieters" if q_.startswith("Positionsliste") and "gleicher Index" not in q_ else q_
                st = m_.get("stichtag") or m_.get("rest_stichtag")
                return "Bestand: " + (q_ or "Anbieter") + (f" per {st}" if st else "")
            px = proxy(it)
            return px[1] if px else None
        allpos = [[etf_name(it["name"]) if pos_kind(it) == "fonds" else nice_name(it["name"]), pos_kind(it), rnd(it["w"], 2), by_isin.get(it["isin"]) if pos_kind(it) == "fonds" else None, plab(it), it["isin"]]
                  for it in sorted(its, key=lambda x: -x["w"])[:40 if npos_f(its) > 10 else 15]]
        curs: dict[str, float] = {}
        for it in its:
            curs[it.get("cur") or "?"] = curs.get(it.get("cur") or "?", 0) + it["w"]
        npos = {k_: sum(1 for it in its if pos_kind(it) == k_) for k_ in ("aktie", "anleihe", "fonds")}
        n_direct = sum(1 for it in its if pos_kind(it) == "aktie")
        meta[key] = {"art": "bericht", "quelle": r["typ"], "stichtag": r["stichtag"], "url": r["url"], "n": len(pos), "hit": hit,
                     "ndirekt": n_direct,
                     "pos": allpos, "cur": [[c, rnd(w, 1)] for c, w in sorted(curs.items(), key=lambda x: -x[1])[:6]], "npos": npos,
                     "wsum": rnd(sum(agg.values()), 1), "wall": rnd(art["aktie"], 1), "aktien": rnd(art["aktie"], 1),
                     "anleihen": rnd(art["anleihe"], 1), "fonds": rnd(max(art["fonds"], 0), 1), "tranchen": r.get("tranchen") or [],
                     "tlab": r.get("tlab") or {}, "bond": bond_stats(its, r.get("stichtag")), "durch": {k_: rnd(v_, 1) for k_, v_ in durch.get(name, {}).items()} or None}
        nf += 1
    # Dachfonds: Anleihenteil inkl. Subfonds (Rendite/Duration der Subfonds, gewichtet mit deren Anleihenanteil)
    for name, r in reps.items():
        m_ = meta.get("F:" + name)
        if not m_:
            continue
        own = m_.get("bond") or {}
        parts = []  # (Gewicht am Fonds in %, Rendite, Duration)
        if own.get("d") is not None:
            parts.append((own["w"] * own.get("cov", 100) / 100, own.get("y"), own["d"]))
        via = 0.0
        for it in r.get("items") or []:
            sub = by_isin.get(it["isin"]) if pos_kind(it) == "fonds" else None
            sb = sub and sub != name and (meta.get("F:" + sub) or {}).get("bond")
            if sb and sb.get("d") is not None:
                w_ = it["w"] * (sb.get("w") or 0) / 100 * (sb.get("cov", 100) / 100)
                parts.append((w_, sb.get("y"), sb["d"]))
                via += w_
        if via > 0.5 and parts:
            wd = sum(w for w, _, _ in parts)
            wy = [(w, y) for w, y, _ in parts if y is not None]
            m_["bond"] = {**own, "d": rnd(sum(w * d for w, _, d in parts) / wd, 2),
                          "y": rnd(sum(w * y for w, y in wy) / sum(w for w, _ in wy), 2) if wy else own.get("y"),
                          "wall": rnd(wd, 1), "via": rnd(via, 1), "n": own.get("n", 0)}
    log(f"  Fondsbestände aus Berichten: {nf} Fonds, Anleihenkennzahlen für {sum(1 for k, v in meta.items() if k.startswith('F:') and (v.get('bond') or {}).get('d') is not None)}")


# ----------------------------------------------------------------- iShares (DE): Halbjahres-/Jahresberichte
ISH_BASE = "https://www.ishares.com/gls-download/literature/"
_ISH_POS = re.compile(r"^(?P<pre>.*?)\s*(?P<isin>[A-Z]{2}[A-Z0-9]{9}[0-9])\s+(?:STK|Units|ANT|Shares)\s+[\d\.,\s\-]+?\s(?P<cur>[A-Z]{3})\s+"
                      r"[\d\.,]+\s+[\d\.,]+\s+(?P<pct>-?\d{1,3}[\.,]\d{2})\s*$")
_ISH_CUT = re.compile(r"\s(Registered|Reg\.|Namens-|Inhaber-|Aandelen|Actions|Act\.|Bearer|Shares|Navne|Nam\.-|Inh\.|Vorzugs|Rg\.|Shs|Ordinary|Class|Cl\.|Acções|Azioni|Aktier|Akt\.|Bonus|Port\.|Nom\.|Acciones|Accions|Bons|Andeler|Unit|Partizipationsscheine|Genussscheine|Namn-Aktier|Acç\.)(?=[\s,]|$).*$")


# Geschäftsjahresende (Monat) der irischen iShares-Umbrellas: Berichte heißen
# "{umbrella}-{annual|interim}-report-en-{tt}-{mon}-{jj}.pdf" (Jahresbericht am GJ-Ende, Halbjahresbericht 6 Monate später)
ISH_FY = {"i": 2, "ii": 10, "iii": 6, "iv": 5, "v": 11, "vi": 3}
_MON_ABBR = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def ish_dated(plc: str) -> list[str]:
    fy = ISH_FY.get(plc)
    n = f"ishares-{plc}-plc" if plc != "i" else "ishares-plc"
    out = []
    if not fy:  # Geschäftsjahr unbekannt: alle Monatsenden der letzten 15 Monate prüfen
        for k in range(15):
            end = (pd.Timestamp(NOW.replace(tzinfo=None)) - pd.offsets.MonthEnd(k + 1)).to_pydatetime()
            for kind in ("annual", "interim"):
                out.append((end, f"{ISH_BASE}{kind}-report/{n}-{kind}-report-en-{end.day:02d}-{_MON_ABBR[end.month - 1]}-{end.year % 100:02d}.pdf"))
        return [u for _, u in sorted(out, reverse=True)]
    for y in (NOW.year, NOW.year - 1, NOW.year - 2):
        for kind, mon in (("annual", fy), ("interim", (fy + 5) % 12 + 1)):
            yy = y if kind == "annual" or mon > fy else y + 1
            end = (pd.Timestamp(year=yy, month=mon, day=1) + pd.offsets.MonthEnd(0)).to_pydatetime()
            if end > NOW.replace(tzinfo=None):
                continue
            out.append((end, f"{ISH_BASE}{kind}-report/{n}-{kind}-report-en-{end.day:02d}-{_MON_ABBR[mon - 1]}-{end.year % 100:02d}.pdf"))
    return [u for _, u in sorted(out, reverse=True)]


def ish_candidates(src: dict) -> list[str]:
    out = ish_dated(src["plc"]) if src.get("plc") else []
    for y in (NOW.year, NOW.year - 1):
        if src.get("plc"):
            n = f"ishares-{src['plc']}-plc" if src["plc"] != "i" else "ishares-plc"
            out += [f"{ISH_BASE}interim-report/{n}-interim-report-{y}.pdf", f"{ISH_BASE}interim-report/{n}-en-interim-report-{y}.pdf",
                    f"{ISH_BASE}annual-report/{n}-en-annual-report-{y}.pdf", f"{ISH_BASE}annual-report/{n}-annual-report-{y}.pdf"]
        elif src.get("slug"):
            sl = src["slug"]
            out += [f"{ISH_BASE}interim-report/{sl}-en-interim-report-{y}.pdf", f"{ISH_BASE}annual-report/{sl}-jahresbericht-{y}.pdf",
                    f"{ISH_BASE}annual-report/{sl}-pc-annual-report-{y}.pdf"]
        else:
            out += [f"{ISH_BASE}interim-report/ishares-invag-de-en-interim-report-{y}.pdf",
                    f"{ISH_BASE}annual-report/ishares-invag-de-en-annual-report-{y}.pdf"]
    return out


_ISH_DOC: dict[str, list[str]] = {}


def ish_pages(url: str) -> list[str]:
    if url not in _ISH_DOC:
        import pypdf
        r = pypdf.PdfReader(io.BytesIO(HTTP.get(url, timeout=180).content))
        _ISH_DOC[url] = [(p.extract_text() or "") for p in r.pages]
    return _ISH_DOC[url]


def parse_ish_report(pages: list[str], fonds: str | None) -> dict:
    start_re = re.compile(r"(Statement of Net Assets as at (\d\d)/(\d\d)/(\d{4})|Vermögensaufstellung zum (\d\d)\.(\d\d)\.(\d{4}))")
    starts = [i for i, t in enumerate(pages) if start_re.search(t)]
    sel = []
    for k, i in enumerate(starts):
        head = pages[i][:400].upper()
        if fonds and fonds.upper() not in head.replace("\n", " "):
            continue
        end = starts[k + 1] if k + 1 < len(starts) else len(pages)
        sel = pages[i:end]
        break
    if not sel:
        return {}
    m = start_re.search(sel[0])
    stichtag = f"{m.group(2)}.{m.group(3)}.{m.group(4)}" if m.group(2) else f"{m.group(5)}.{m.group(6)}.{m.group(7)}"
    items, buf = [], []
    for ln in "\n".join(sel).splitlines():
        ln = ln.strip()
        mm = _ISH_POS.match(ln)
        if mm and isin_ok(mm["isin"]):
            name = " ".join(buf + [mm["pre"]]).strip()
            name = _ISH_CUT.sub("", name).strip(" ,") or name
            items.append({"isin": mm["isin"], "name": name, "tick": "", "code": "", "cur": mm["cur"],
                          "w": float(mm["pct"].replace(".", "").replace(",", ".")) if "," in mm["pct"] else float(mm["pct"]), "grp": "Aktien"})
            buf = []
        elif re.match(r"^(Aktien|Shares|Wertpapiervermögen|Securities|Börsengehandelte Wertpapiere|Exchange-traded securities|Summe|Total)\s*[\d\.,\s]*$", ln) or re.match(r"^(Gattungsbezeichnung|Designation)", ln) or re.search(r"\d[\d,\.]{5,}\s+-?\d{1,3}[\.,]\d{2}$", ln):
            buf = []
        elif len(ln) < 80 and not re.match(r"^\d", ln):
            buf = (buf + [ln])[-2:]
    return {"stichtag": stichtag, "items": items}


_MON_EN = {m: i + 1 for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august", "september",
                                            "october", "november", "december"])}
_IRL_POS = re.compile(r"^([A-Z]{3})\s+([\d,]+)\s+(.+)$")
_IRL_END = re.compile(r"^(.*?)\s+\(?[\d,]+\)?\s+(-?\d{1,3}\.\d{2})$")


def parse_irl_report(pages: list[str], fonds: str) -> dict:
    """Schedule of Investments eines irischen iShares-Sammelberichts (Aktienteil eines Teilfonds)."""
    norm = lambda x: re.sub(r"[^A-Z0-9&$€%]", "", x.upper().replace("(CONTINUED)", ""))  # noqa: E731
    want = norm(fonds)
    sel, stichtag = [], None
    heads = {}
    for t in pages:
        m = re.search(r"SCHEDULE OF INVESTMENTS(?: \(UNAUDITED\))?(?: \(continued\))?\n(.+?)\nAs at (\d{1,2}) (\w+) (\d{4})", t)
        if m:
            heads.setdefault(norm(m.group(1)), 0)
    if want not in heads:  # Name leicht abweichend (gekürzt/umbenannt): eindeutigen Teilfonds mit gleichem Namensanfang nehmen
        near = [h for h in heads if len(want) >= 18 and (h.startswith(want) or want.startswith(h))]
        if len(near) == 1:
            want = near[0]
    for t in pages:
        m = re.search(r"SCHEDULE OF INVESTMENTS(?: \(UNAUDITED\))?(?: \(continued\))?\n(.+?)\nAs at (\d{1,2}) (\w+) (\d{4})", t)
        if m and norm(m.group(1)) == want:
            sel.append(t)
            if not stichtag and m.group(3).lower() in _MON_EN:
                stichtag = f"{int(m.group(2)):02d}.{_MON_EN[m.group(3).lower()]:02d}.{m.group(4)}"
    items, eq, cur_item, country = [], False, None, None
    for ln in "\n".join(sel).splitlines():
        ln = ln.strip()
        if re.match(r"^Equities\b", ln):
            eq = True
            continue
        if re.match(r"^(Total equities|Financial derivative|Corporate debt|Government debt|Collective investment|Rights\b|Warrants\b|"
                    r"Total transferable|Total value of investments|Futures|Forward currency|Bonds\b|Supranational)", ln):
            eq = False
            cur_item = None
            continue
        if not eq:
            continue
        mc = re.match(r"^(.+?) \(\d{1,2} \w+ \d{4}: -?[\d\.]+%\)$", ln)
        if mc and not mc.group(1).startswith("Total"):
            country = mc.group(1).replace(" (continued)", "")
            continue
        mp = _IRL_POS.match(ln)
        if mp and not ln.startswith("Total"):
            cur_item = {"cur": mp.group(1), "txt": mp.group(3)}
        elif cur_item is not None and not ln.startswith("Total"):
            cur_item["txt"] += " " + ln
        else:
            continue
        me = _IRL_END.match(cur_item["txt"])
        if me:
            name = re.sub(r"\s*[\^~∞±*†]+\s*$", "", me.group(1)).strip()
            items.append({"isin": "N:" + name_key(name), "name": name, "tick": "", "code": "", "cur": cur_item["cur"],
                          "w": float(me.group(2)), "grp": "Aktien", "land": country})
            cur_item = None
        elif len(cur_item["txt"]) > 200:
            cur_item = None
    return {"stichtag": stichtag, "items": [i for i in items if i["isin"] != "N:"]} if items else {}


VG_BASE = "https://fund-docs.vanguard.com/"
_VG_POS = re.compile(r"^(.*?\D)\s+([\d,]{1,15})\s+\(?[\d,]+\)?\s+(-?\d{1,3}\.\d{2})%$")


def parse_vg_report(pages: list[str], fonds: str) -> dict:
    """Statement of Investments eines Vanguard-Funds-plc-Berichts (Aktienpositionen eines Teilfonds)."""
    sel, stichtag = [], None
    for t in pages:
        head = t[:300].split("\n")
        hs = [h.strip() for h in head[:7]]
        if fonds not in hs or not ("Statement of Investments" in t[:120] or ".." in hs[:4]):
            continue
        sel.append(t)
        if not stichtag:
            m = re.search(r"Statement of Investments\n(\d{1,2}) (\w+) (\d{4})", t)
            if m and m.group(2).lower() in _MON_EN:
                stichtag = f"{int(m.group(1)):02d}.{_MON_EN[m.group(2).lower()]:02d}.{m.group(3)}"
    items, buf, eq, country = [], "", False, None
    for ln in "\n".join(sel).splitlines():
        ln = ln.strip()
        if not ln or ln in ("..", fonds) or ln.startswith(("Financial Statements", "Statement of Investments", "Number of", "Shares", "Fair Value",
                                                            "% of Total", "Net Assets", "US Dollars", "Euro (", "Pound")):
            continue
        if re.match(r"^Equities \d", ln):
            eq = True
            buf = ""
            continue
        if re.match(r"^(Total Equities|Total Transferable|Total Investments|Total Net Assets)", ln) or (
                re.match(r"^(Financial Derivative|Futures|Forward|Investment Funds|Collective Investment|Rights|Warrants|Cash|Other Assets)", ln)
                and re.search(r"\(\d{1,2} \w+ \d{4}:", ln)):
            eq = False
            buf = ""
            continue
        if not eq:
            continue
        mc = re.match(r"^(.+?) \d{1,3}\.\d{2}% \(\d{1,2} \w+ \d{4}: -?[\d\.]+%\)$", ln)
        if mc:
            country, buf = mc.group(1), ""
            continue
        mp = _VG_POS.match((buf + " " + ln).strip() if buf else ln)
        if mp:
            name = re.sub(r"\s+", " ", mp.group(1)).strip()
            items.append({"isin": "N:" + name_key(name), "name": name, "tick": "", "code": "", "cur": "",
                          "w": float(mp.group(3)), "grp": "Aktien", "land": country})
            buf = ""
        elif re.match(r"^\d{1,3}$", ln):
            continue
        else:
            buf = (buf + " " + ln).strip()[-160:]
    return {"stichtag": stichtag, "items": [i for i in items if i["isin"] != "N:"]} if items else {}


def vg_report(src: dict, cache: dict) -> dict | None:
    """Vanguard-ETFs: Jahres- und Halbjahresbericht unter festen Adressen; der neuere Stichtag gewinnt (wöchentlich geprüft)."""
    key = "vg:" + src["fonds"]
    old = cache.get(key) or {}
    if old.get("checked") and (NOW - datetime.fromisoformat(old["checked"])).days < 6 and old.get("items"):
        return old
    best = old if old.get("items") else None
    d = lambda s_: datetime.strptime(s_, "%d.%m.%Y")  # noqa: E731
    for url in (VG_BASE + "etf-annual-report.pdf", VG_BASE + "etf-semiannual-report.pdf"):
        try:
            rep = parse_vg_report(ish_pages(url), src["fonds"])
        except Exception as ex:
            log(f"  Vanguard-Bericht {url.rsplit('/', 1)[-1]}: {ex}")
            continue
        if not rep.get("items") or sum(i["w"] for i in rep["items"]) < 50 or not rep.get("stichtag"):
            continue
        if not best or d(rep["stichtag"]) > d(best["stichtag"]) or best.get("url") == url:
            if not best or d(rep["stichtag"]) >= d(best["stichtag"]):
                best = {**rep, "url": url, "typ": "Halbjahresbericht" if "semiannual" in url else "Jahresbericht"}
    if best:
        best["checked"] = NOW.isoformat()
        cache[key] = best
    return best


def ish_report(src: dict, cache: dict) -> dict | None:
    key = src.get("slug") or (f"{src.get('plc') or 'invag'}:" + src.get("fonds", ""))
    old = cache.get(key) or {}
    if old.get("rv") == 4 and old.get("checked") and (NOW - datetime.fromisoformat(old["checked"])).days < 6 and old.get("items"):
        return old
    if old.get("miss") and (NOW - datetime.fromisoformat(old["checked"])).days < 6:
        return None  # Teilfonds in diesem Umbrella zuletzt nicht gefunden
    best = old if old.get("items") else None
    seen = set(old.get("seen") or []) if old.get("rv") == 4 else set()  # v4: fehlgeschlagene Downloads wurden früher dauerhaft übersprungen
    n_dated = 0
    for url in ish_candidates(src):
        try:
            if url in seen or (best and best.get("url") == url):
                continue
            if HTTP.head(url, timeout=20, allow_redirects=False).status_code != 200:
                continue
            seen.add(url)
            rep = parse_irl_report(ish_pages(url), src["fonds"]) if src.get("plc") else parse_ish_report(ish_pages(url), src.get("fonds"))
        except Exception as ex:
            log(f"  iShares-Bericht {url.rsplit('/', 1)[-1]}: {ex}")
            seen.discard(url)  # beim nächsten Lauf erneut versuchen
            continue
        if "-report-en-" in url and not rep.get("items"):
            n_dated += 1  # lesbar, Teilfonds aber nicht enthalten
            if n_dated >= 2:
                break
        if not rep.get("items") or sum(i["w"] for i in rep["items"]) < 50:
            continue
        d = lambda s: datetime.strptime(s, "%d.%m.%Y")  # noqa: E731
        if not best or d(rep["stichtag"]) > d(best["stichtag"]):
            best = {**rep, "url": url, "typ": "Halbjahresbericht" if "interim" in url else "Jahresbericht"}
        if "-report-en-" in url:  # datierte Namen: das Datum im Namen stimmt nicht immer mit dem Stichtag überein -> zwei lesbare prüfen
            n_dated += 1
            if n_dated >= 2:
                break
    if best:
        best["checked"] = NOW.isoformat()
        best["rv"] = 4  # datierte Umbrella-Berichte berücksichtigt
        best["seen"] = sorted(seen)
        cache[key] = best
    else:
        cache[key] = {"rv": 4, "miss": True, "checked": NOW.isoformat(), "seen": sorted(seen)}
    return best


def add_ish_reports(cfg: dict, keys: dict, first: dict, by_sym: dict, tops: dict, meta: dict, isin_map: dict, extra: set):
    cache = load(DATA / "ish_reports.json") or {}
    for e in cfg.get("etfs", []):
        src = (e.get("holdings") or {}).get("bericht")
        if not src:
            continue
        if src.get("plc_try"):
            hint = (cache.get("plc:" + e["isin"]) or {}).get("plc")
            rep = None
            for p_ in ([hint] if hint else []) + [x for x in src["plc_try"] if x != hint]:
                rep = safe(lambda: ish_report({**src, "plc": p_}, cache), None, f"Bericht {e['isin']}")
                if rep:
                    cache["plc:" + e["isin"]] = {"plc": p_}
                    break
        else:
            rep = safe(lambda: vg_report(src, cache) if src.get("vanguard") else ish_report(src, cache), None, f"Bericht {e.get('ticker') or e['isin']}")
        if not rep:
            continue
        symmap = resolve_positions(rep["items"], keys, first, isin_map, min_w=0.04)
        agg, names = {}, {}
        for it in rep["items"]:
            s_ = symmap.get(it["isin"])
            if s_:
                agg[s_] = agg.get(s_, 0) + it["w"]
                if not it["isin"].startswith("N:"):
                    isin_map.setdefault(it["isin"], s_)
                extra.add(s_)
        keep = {}
        fsm = meta.get(e["isin"]) or {}
        if src.get("rest") and fsm.get("art") == "factsheet":
            # aktuelle Top 10 aus dem Factsheet behalten, nur den Rest aus dem (älteren) Bericht
            keep = {s_: w for s_, lst in by_sym.items() for i, w in lst if i == e["isin"] and w is not None}
            k2 = lambda n: " ".join((name_key(n) or "").split()[:2])  # noqa: E731
            topk = {k2(n) for n, _, _ in OV.get(e["isin"], [])[:10]}
            restit = [it for it in rep["items"] if symmap.get(it["isin"]) not in keep and k2(it["name"]) not in topk]
            rt = sum(it["w"] for it in restit) or 1  # alle Rest-Titel (auch nicht zugeordnete) -> keine Umverteilung auf die zugeordneten
            target = max(0.0, 100 - fsm.get("wsum", sum(keep.values())))
            restw = {}
            for it in restit:
                s_ = symmap.get(it["isin"])
                if s_:
                    restw[s_] = restw.get(s_, 0) + it["w"]
            agg = {**keep, **{s_: w / rt * target for s_, w in restw.items()}}
            OV[e["isin"]] = OV.get(e["isin"], [])[:10] + [(it["name"], it["w"] / rt * target, symmap.get(it["isin"])) for it in restit]
        else:
            OV[e["isin"]] = [(it["name"], it["w"], symmap.get(it["isin"])) for it in rep["items"]]
        # bisherige Näherung für diesen ETF ersetzen
        for s_ in list(by_sym):
            by_sym[s_] = [x for x in by_sym[s_] if x[0] != e["isin"]]
            if not by_sym[s_]:
                del by_sym[s_]
        for s_, w in agg.items():
            by_sym.setdefault(s_, []).append([e["isin"], rnd(w, 3)])
        wall = sum(i["w"] for i in rep["items"])
        if keep:
            meta[e["isin"]] = {**fsm, "art": "factsheet+bericht", "rest": len(agg) - len(keep), "rest_stichtag": rep["stichtag"],
                               "n": len(keep) + len(restit), "quelle": f"Factsheet (Top 10) + {rep['typ']} iShares",
                               "rest_url": rep["url"], "wall": rnd(sum(agg.values()), 1), "hit": len(agg)}
            log(f"  iShares-Bericht {e.get('ticker') or e.get('name') or e['isin']}: Top 10 laut Factsheet, Rest {len(agg) - len(keep)} Titel laut Bericht per {rep['stichtag']}")
            continue
        top = sorted(rep["items"], key=lambda x: -x["w"])[:10]
        tops[e["isin"]] = [[nice_name(t["name"]), rnd(t["w"], 2)] for t in top]
        meta[e["isin"]] = {"art": "bericht", "quelle": f"{rep['typ']} iShares", "stichtag": rep["stichtag"], "url": rep["url"],
                           "n": len(rep["items"]), "hit": len(agg), "wsum": rnd(sum(agg.values()), 1), "wall": rnd(wall, 1),
                           "aktien": rnd(wall, 1), "anleihen": 0}
        log(f"  iShares-Bericht {e.get('ticker') or e.get('name') or e['isin']}: {len(rep['items'])} Positionen per {rep['stichtag']} ({wall:.1f} %), {len(agg)} zugeordnet")
    save(DATA / "ish_reports.json", cache, quiet=True)


# ----------------------------------------------------------------- Langfrist-Historie (Beratung)
def build_long_history():
    idx = CFG.get("long_indices", {})
    # Eintrag: "SYMBOL": "Name"  oder  "SCHLÜSSEL": {"name": …, "try": [Kandidaten]} – genommen wird die längste Reihe
    cand = {k: (v.get("try") if isinstance(v, dict) else [k]) for k, v in idx.items() if not (isinstance(v, dict) and v.get("csv"))}
    data = history_block([s for c in cand.values() for s in c], period="max", interval="1mo", chunk=20)
    out = {}
    for key, v in idx.items():
        if key not in cand:
            continue
        name = v["name"] if isinstance(v, dict) else v
        best = max((data.get(s) for s in cand[key] if data.get(s) is not None), key=len, default=None)
        if best is None or len(best) < 24:
            log(f"  Langfrist: {name} ohne Daten")
            continue
        src = next(s for s in cand[key] if data.get(s) is best)
        log(f"  Langfrist: {name} aus {src} ab {best.index[0].date()}")
        out[key] = {"name": name, "src": src, "m": series_pairs(best, 2)}
    # Reihen aus einer CSV-Datei (z. B. Gold seit 1970), am aktuellen Rand mit Yahoo-Monatsschlüssen verlängert
    for key, v in idx.items():
        if not (isinstance(v, dict) and v.get("csv")):
            continue
        try:
            df = pd.read_csv(io.StringIO(HTTP.get(v["csv"], timeout=60).text))
            ser = pd.Series(df.iloc[:, 1].astype(float).values, index=pd.to_datetime(df.iloc[:, 0].astype(str) + "-01"))
            ser = ser[ser.index >= pd.Timestamp(v.get("from", "1970-01") + "-01")]
            ext = None
            if v.get("extend"):
                ext = safe(lambda: yf.Ticker(v["extend"]).history(period="2y", interval="1mo", auto_adjust=False)["Close"].dropna(),
                           None, f"Verlängerung {v['extend']}")
                log(f"  Langfrist: Verlängerung {v['extend']}: {0 if ext is None else len(ext)} Monate")
            if ext is not None and len(ext):
                ext.index = pd.to_datetime(ext.index).tz_localize(None).to_period("M").to_timestamp()
                ser = pd.concat([ser, ext[ext.index > ser.index[-1]]])
            out[key] = {"name": v["name"], "src": "csv", "m": series_pairs(ser, 2)}
            log(f"  Langfrist: {v['name']} aus CSV ab {ser.index[0].date()} bis {ser.index[-1].date()}")
        except Exception as ex:
            log(f"WARNUNG Langfrist {v['name']}: {ex}")
    save(DATA / "long.json", {"updated": NOW.isoformat(), "series": out})
    log(f"Langfrist-Historie: {len(out)} Reihen")

# ----------------------------------------------------------------- Marktupdate
def build_marktupdate() -> list[dict]:
    """Entschlüsselt manual/marktupdate/*.enc (Secret MKT_PRIVATE_KEY) und veröffentlicht sie verschlüsselt."""
    files = sorted((ROOT / "manual" / "marktupdate").glob("*.enc"))
    if not files:
        return []
    pem = os.environ.get("MKT_PRIVATE_KEY", "").strip()
    if not pem:
        log("Marktupdate-Dateien vorhanden, aber das Secret MKT_PRIVATE_KEY fehlt – werden übersprungen")
        return []
    from cryptography.hazmat.primitives import hashes as _h, serialization as _ser
    from cryptography.hazmat.primitives.asymmetric import padding as _pad
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM as _AES

    priv = _ser.load_pem_private_key(pem.encode(), None)
    eds = []
    for f in files:
        try:
            j = json.loads(f.read_text(encoding="utf-8"))
            key = priv.decrypt(base64.b64decode(j["ek"]),
                               _pad.OAEP(mgf=_pad.MGF1(_h.SHA256()), algorithm=_h.SHA256(), label=None))
            eds.append(json.loads(_AES(key).decrypt(base64.b64decode(j["iv"]), base64.b64decode(j["data"]), None)))
        except Exception as e:  # noqa: BLE001
            log(f"WARNUNG Marktupdate {f.name}: {e}")
    eds.sort(key=lambda e: str(e.get("datum", "")), reverse=True)
    save(DATA / "marktupdate.json", {"updated": NOW.isoformat(), "editions": eds})
    log(f"Marktupdate: {len(eds)} Ausgaben")
    return eds


# ----------------------------------------------------------------- Ticker-Details
CUR_FIX = {"GBp": ("GBP", 100), "ZAc": ("ZAR", 100), "ILA": ("ILS", 100)}
_FXC: dict[str, float] = {"EUR": 1.0}


def cur_factor(frm: str | None, to: str | None) -> float | None:
    """Umrechnungsfaktor von Währung `frm` (z. B. Bilanzwährung EGP) in `to` (Kurswährung, z. B. USD oder GBp)."""
    if not frm or not to or frm == to:
        return 1.0
    fb, fd = CUR_FIX.get(frm, (frm, 1))
    tb, td = CUR_FIX.get(to, (to, 1))
    miss = {c for c in (fb, tb) if c not in _FXC}
    if miss:
        try:  # mehrere Paare gemeinsam laden (Einzelabfrage liefert ein anderes Format)
            _FXC.update(fx_to_eur(miss | {"USD", "GBP"}))
        except Exception:
            pass
    if fb not in _FXC or tb not in _FXC:
        return None
    return (_FXC[tb] / _FXC[fb]) * td / fd


def ni_eur(v, cur, fx):
    """Gewinn (in Bilanzwährung) in EUR; fehlende Kurse werden nachgeladen."""
    if v is None or not cur:
        return None
    base = CUR_FIX.get(cur, (cur, 1))[0]
    if base not in fx and base not in _FXC:
        cur_factor(base, "EUR")
    r = to_eur(v, cur, {**_FXC, **fx})
    return rnd(r, 0) if r is not None else None


def fix_fundamentals(g: dict, price: float | None) -> dict:
    """Yahoo mischt bei Auslandsnotierungen (GDR/ADR, z. B. CBKD.IL in USD, Bilanz in EGP) Kurs- und Bilanzwährung:
    Gewinn je Aktie (erw.), Kursziele, Dividende und Gewinn kommen teils in der Bilanzwährung. Hier umrechnen und
    unplausible Werte verwerfen, statt falsche Kennzahlen (z. B. Kursziel +6.000 %, KGV 0,1) anzuzeigen."""
    cur, fcur = g.get("currency"), g.get("financialCurrency")
    k = cur_factor(fcur, cur) if fcur and cur and CUR_FIX.get(fcur, (fcur,))[0] != CUR_FIX.get(cur, (cur,))[0] else 1.0
    out = {"k": k, "mixed": k not in (1.0, None)}
    tpe, fpe, teps, feps = g.get("trailingPE"), g.get("forwardPE"), g.get("trailingEps"), g.get("forwardEps")
    ok_pe = lambda v: v is not None and 0.5 < v < 400  # noqa: E731
    # erwartetes KGV: Yahoo-Wert, wenn zum ttm-KGV plausibel; sonst aus umgerechnetem Gewinn je Aktie
    cand = []
    if ok_pe(fpe):
        cand.append(fpe)
    if feps and price and k:
        cand.append(price / (feps * k))
    out["fpe"] = next((c for c in cand if ok_pe(c) and (not ok_pe(tpe) or 0.15 < c / tpe < 6)), None)
    out["feps"] = feps * k if (feps and k and out["mixed"]) else feps
    out["tpe"] = tpe if ok_pe(tpe) else None
    tg = g.get("targetMeanPrice")
    up = None
    for t in ([tg, tg * k] if (tg and k and out["mixed"]) else [tg]):
        if t and price and -0.9 < t / price - 1 < 3:
            up = t / price - 1
            out["tgt"], out["tgt_hi"], out["tgt_lo"] = t, (g.get("targetHighPrice") or 0) * (t / tg) or None, (g.get("targetLowPrice") or 0) * (t / tg) or None
            break
    out["up"] = up
    dy = None
    dr, dyY = g.get("dividendRate"), g.get("dividendYield")
    if dyY is not None:  # Yahoo-Dividendenrendite (neuere Versionen in %, ältere als Anteil)
        own = dr / price * 100 if (dr and price and not out["mixed"]) else None
        v = dyY * 100 if (own is not None and abs(own - dyY * 100) < abs(own - dyY)) else dyY
        if 0 <= v < 25:
            dy = v
    if dy is None:
        for d in ([dr * k, dr] if (dr and k and out["mixed"]) else [dr]):
            if d and price and 0 < d / price * 100 < 25:
                dy = d / price * 100
                break
    out["dy"] = dy
    feg = None
    if feps and teps and teps > 0:
        for f_ in ([feps, out["feps"]] if out["mixed"] else [feps]):
            r = f_ / teps - 1 if f_ else None
            if r is not None and -0.9 < r < 3:
                feg = r
                break
    out["feg"] = feg
    ni = g.get("netIncomeToCommon")
    out["ni_cur"] = fcur or cur  # Gewinn in Bilanzwährung
    out["ni"] = ni
    return out


def build_ticker(sym: str, edgar: "Edgar", closes_1y: pd.Series | None, sent: "Sentiment", google=True):
    """Detailseite + Kurzprofil (für Screener/Kalender) eines Titels."""
    t = yf.Ticker(sym)
    info = t.info or {}
    if not info or (info.get("regularMarketPrice") is None and info.get("currentPrice") is None and not info.get("longName")):
        raise ValueError("keine Daten bei Yahoo")
    histw = safe(lambda: t.history(period="max", interval="1wk", auto_adjust=False)["Close"].dropna(), None, f"max {sym}")
    hist5 = histw[histw.index >= histw.index[-1] - pd.DateOffset(years=5)] if histw is not None and len(histw) else histw
    hist1 = closes_1y if closes_1y is not None and len(closes_1y) > 5 else \
        safe(lambda: t.history(period="1y", auto_adjust=False)["Close"].dropna(), None, f"1y {sym}")

    is_us = "." not in sym and info.get("country") in (None, "United States")
    edgar.last_gaap = None
    fin = safe(lambda: edgar.financials(sym), None, f"SEC {sym}") if is_us else None
    quarterly = None
    if fin and getattr(edgar, "last_gaap", None) and edgar.last_gaap[0] == sym:
        quarterly = safe(lambda: edgar_quarterly(edgar.last_gaap[1]), None, f"SEC-Quartale {sym}")
    if not fin:
        fin = safe(lambda: yahoo_financials(t), None, f"Yahoo-Bilanz {sym}")
    if not quarterly:
        quarterly = safe(lambda: yahoo_quarterly(t), None, f"Yahoo-Quartale {sym}")
    surprises = safe(lambda: earnings_surprises(t), [], f"Gewinnüberraschungen {sym}")

    def g(*keys):
        for k in keys:
            if info.get(k) is not None:
                return info[k]
        return None

    price = float(hist1.iloc[-1]) if hist1 is not None and len(hist1) else g("currentPrice", "regularMarketPrice")
    prev = float(hist1.iloc[-2]) if hist1 is not None and len(hist1) > 1 else g("previousClose")
    fx_ = fix_fundamentals(info, price)
    dy = fx_["dy"]
    stats = {
        "Marktkap.": g("marketCap"), "Unternehmenswert": g("enterpriseValue"),
        "KGV (ttm)": fx_["tpe"], "KGV (erw.)": fx_["fpe"], "KBV": g("priceToBook") if fx_["k"] == 1.0 else None,
        "KUV": g("priceToSalesTrailing12Months"), "EV/EBITDA": g("enterpriseToEbitda"),
        "PEG": g("trailingPegRatio", "pegRatio"),
        "Div.-Rendite %": rnd(dy, 2), "Ausschüttungsquote": g("payoutRatio"),
        "Beta": g("beta"), "EPS (ttm)": g("trailingEps"), "EPS (erw.)": fx_["feps"],
        "Bruttomarge": g("grossMargins"), "Op. Marge": g("operatingMargins"), "Nettomarge": g("profitMargins"),
        "EK-Rendite": g("returnOnEquity"), "Verschuldung/EK": g("debtToEquity"),
        "52W Hoch": g("fiftyTwoWeekHigh"), "52W Tief": g("fiftyTwoWeekLow"),
        "Ø Volumen": g("averageVolume"), "Aktien ausst.": g("sharesOutstanding"),
    }
    analyst = {"rating": g("recommendationKey"), "n": g("numberOfAnalystOpinions"),
               "target": fx_.get("tgt"), "high": fx_.get("tgt_hi"), "low": fx_.get("tgt_lo"),
               "hinweis": "Bilanzwährung %s ≠ Kurswährung %s – Kennzahlen umgerechnet bzw. unplausible verworfen" % (info.get("financialCurrency"), info.get("currency")) if fx_["mixed"] else None}
    actions = safe(lambda: analyst_actions(t, limit=60), [], f"Analystenmeinungen {sym}")
    analyst["recent"] = recent_target(actions, price)
    name = g("longName", "shortName") or sym
    news = safe(lambda: yahoo_news(t, sym, CFG.get("news_per_ticker", 8)), [], f"Yahoo-News {sym}")
    if google:
        news += safe(lambda: google_news(f'"{name.split(",")[0]}" stock', 6, sym), [], f"Google-News {sym}")
    news = dedupe(news)
    for n, sc in zip(news, sent.score([n["title"] for n in news])):
        n["sentiment"] = sc
    agg = aggregate_sentiment(news)
    earn = g("earningsTimestampStart", "earningsTimestamp")

    detail = {
        "symbol": sym, "name": name, "currency": g("currency"), "exchange": g("fullExchangeName", "exchange"),
        "sector": sector_de(g("sector")), "industry": g("industry"), "country": g("country"),
        "website": g("website"), "employees": g("fullTimeEmployees"), "description": g("longBusinessSummary"),
        "price": rnd(price), "chg": rnd(price - prev) if price and prev else None,
        "chgPct": rnd((price / prev - 1) * 100, 3) if price and prev else None,
        "stats": stats, "analyst": analyst, "actions": actions,
        "dates": {"earnings": iso_date(earn), "exDividend": iso_date(g("exDividendDate")),
                  "dividendPay": iso_date(g("dividendDate"))},
        "history1y": series_pairs(hist1), "history5y": series_pairs(hist5), "historyMax": long_pairs(histw),
        "financials": fin, "quarterly": quarterly, "surprises": surprises,
        "news": news, "sentiment": agg, "updated": NOW.isoformat(),
    }
    prof = {"n": name, "sec": detail["sector"], "ind": g("industry"), "c": g("country"), "cur": g("currency"),
            "mcap": g("marketCap"), "pe": fx_["tpe"], "fpe": fx_["fpe"], "pb": g("priceToBook") if fx_["k"] == 1.0 else None,
            "dy": rnd(dy, 2), "roe": g("returnOnEquity"), "pm": g("profitMargins"), "beta": g("beta"),
            "er": iso_date(earn), "exd": iso_date(g("exDividendDate")), "divd": iso_date(g("dividendDate")),
            "rating": g("recommendationKey"), "tgt": fx_.get("tgt"),
            "tgt_r": (analyst["recent"] or {}).get("t"), "tgt_rm": (analyst["recent"] or {}).get("m"), "tgt_rn": (analyst["recent"] or {}).get("n"),
            "ni": g("netIncomeToCommon"), "nicur": fx_["ni_cur"], "eg": g("earningsGrowth", "earningsQuarterlyGrowth"), "rg": g("revenueGrowth"),
            "feg": fx_["feg"],
            "rmean": g("recommendationMean"), "nan": g("numberOfAnalystOpinions"),
            "up": fx_["up"],
            "sent": agg["score"], "f": file_safe(sym), "upd": NOW.isoformat()}
    return detail, prof


def recent_target(actions: list[dict], price: float | None) -> dict | None:
    """Kursziel nur aus jüngeren Analystenmeldungen: je Haus das letzte Kursziel, bevorzugt der letzten 6 Monate (mind. 3 Häuser),
    sonst der letzten 12 Monate. Ältere Ziele zählen nicht. Plausibilität: Ziel zwischen 10 % und 400 % des Kurses."""
    if not actions or not price:
        return None
    for months in (6, 12):
        cut = (NOW - pd.DateOffset(months=months)).strftime("%Y-%m-%d")
        latest = {}
        for a in actions:  # neueste zuerst
            if a.get("firm") and a.get("d", "") >= cut and a["firm"] not in latest:
                latest[a["firm"]] = a
        pts = [a["pt"] for a in latest.values() if a.get("pt") and 0.1 < a["pt"] / price < 4]
        if len(pts) >= 3:
            pts.sort()
            med = pts[len(pts) // 2] if len(pts) % 2 else (pts[len(pts) // 2 - 1] + pts[len(pts) // 2]) / 2
            return {"t": rnd(med, 2), "n": len(pts), "m": months, "hi": rnd(pts[-1], 2), "lo": rnd(pts[0], 2)}
    return None


def analyst_actions(t: yf.Ticker, months=18, limit=40) -> list[dict]:
    """Einzelne Analystenmeinungen: Haus, Datum, Einstufung und Kursziel (soweit Yahoo sie führt)."""
    df = t.upgrades_downgrades
    if df is None or df.empty:
        return []
    df = df.copy()
    idx = pd.to_datetime(df.index)
    idx = idx.tz_localize(None) if getattr(idx, "tz", None) is not None else idx
    df.index = idx
    df = df[df.index >= pd.Timestamp(NOW.replace(tzinfo=None)) - pd.DateOffset(months=months)].sort_index(ascending=False)
    col = lambda r, *names: next((r[n] for n in names if n in r and pd.notna(r[n]) and r[n] != ""), None)  # noqa: E731
    out = []
    for d, r in df.head(limit).iterrows():
        pt, ppt = col(r, "currentPriceTarget"), col(r, "priorPriceTarget")
        out.append({"d": d.strftime("%Y-%m-%d"), "firm": str(col(r, "Firm") or ""), "to": col(r, "ToGrade"), "from": col(r, "FromGrade"),
                    "act": col(r, "Action"), "pt": rnd(float(pt), 2) if pt not in (None, 0) else None,
                    "ppt": rnd(float(ppt), 2) if ppt not in (None, 0) else None, "pta": col(r, "priceTargetAction")})
    return out


def fx_to_eur(currencies: set[str]) -> dict[str, float]:
    """Wie viele Einheiten der Währung entsprechen 1 EUR."""
    need = {CUR_FIX.get(c, (c, 1))[0] for c in currencies if c} - {"EUR"}
    pairs = {f"EUR{c}=X": c for c in need}
    fx = {"EUR": 1.0}
    for sym, s in history_block(list(pairs), period="5d").items():
        fx[pairs[sym]] = float(s.iloc[-1])
    return fx


def to_eur(v, cur, fx):
    if v is None or not cur:
        return None
    base, div = CUR_FIX.get(cur, (cur, 1))
    rate = fx.get(base)
    return v / div / rate if rate else None


def build_calendar(fund: dict, watch: set[str], editions: list[dict] | None = None) -> dict:
    today = NOW.date()
    lo, hi = today - timedelta(days=3), today + timedelta(days=90)
    ev = []
    for c in CFG.get("central_banks", []):
        try:
            d = datetime.fromisoformat(c["date"]).date()
        except Exception:
            continue
        if lo <= d <= hi:
            ev.append({"d": c["date"], "t": "cb", "title": f'{c["bank"]}: {c.get("note", "Zinsentscheid")}', "bank": c["bank"]})
    for t in ((editions or [{}])[0].get("termine") or []) if editions else []:
        try:
            d = datetime.fromisoformat(str(t.get("d"))[:10]).date()
        except Exception:
            continue
        if lo <= d <= hi:
            ev.append({"d": d.isoformat(), "t": "mkt", "title": str(t.get("title") or "")})
    for s, f in fund.items():
        for key, typ in (("er", "earn"), ("exd", "exdiv"), ("divd", "div")):
            dv = f.get(key)
            if not dv:
                continue
            try:
                d = datetime.fromisoformat(dv).date()
            except Exception:
                continue
            if lo <= d <= hi:
                ev.append({"d": dv, "t": typ, "sym": s, "name": f.get("n") or s, "mcap": f.get("mcapEUR"),
                           "dy": f.get("dy"), "wl": s in watch})
    ev.sort(key=lambda e: (e["d"], e["t"] != "cb", -(e.get("mcap") or 0)))
    return {"updated": NOW.isoformat(), "events": ev}


# ----------------------------------------------------------------- main
def elapsed_min():
    return (time.time() - T0) / 60


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    TICK.mkdir(exist_ok=True)
    log(f"Modus: {MODE} · Verschlüsselung: {'AN' if PASSWORD else 'AUS (Secret TERMINAL_PASSWORD fehlt)'} · Ziel: {DATA}")
    wl, idx, mkt = CFG["watchlist"], CFG["indices"], CFG["markets"]
    watch = set(wl)
    sent = Sentiment()
    edgar = Edgar()

    # --- gespeicherter Zustand aus dem letzten Lauf
    uni_list = (load(DATA / "universe_list.json", {}) or {}).get("rows", [])
    fund: dict = load(DATA / "fundamentals.json", {}) or {}
    refs: dict = load(DATA / "refs.json", {}) or {}

    # --- Nachtlauf: Indexlisten, Jahreskurse, rotierende Detailseiten
    closes_uni: dict[str, pd.Series] = {}
    if MODE == "nightly" or not uni_list:
        log("Indexlisten laden …")
        uni_list = build_universe_list(uni_list)
        save(DATA / "universe_list.json", {"updated": NOW.isoformat(), "rows": uni_list})
    uni_syms = [r["s"] for r in uni_list]
    log(f"Universum: {len(uni_syms)} Titel")
    _INV_ISIN.clear()
    for _i, _s in ((load(DATA / "holdings.json") or {}).get("isin") or {}).items():
        if not _i.startswith("N:"):
            _INV_ISIN.setdefault(_s, _i)

    if MODE == "nightly" or not refs:
        log("Jahreskurse des Universums …")
        closes_uni = history_block(uni_syms, period="1y")
        refs = {}
        for s, c in closes_uni.items():
            yb = c[c.index.year < NOW.year]
            refs[s] = {"yb": rnd(float(yb.iloc[-1])) if len(yb) else None, "y1b": rnd(float(c.iloc[0])),
                       "hi": rnd(float(c.max())), "lo": rnd(float(c.min())),
                       "m1b": rnd(float(c.iloc[-22])) if len(c) > 22 else None}
        save(DATA / "refs.json", refs)

    if MODE == "nightly":
        budget = float(CFG.get("nightly_minutes", 90))
        batch = int(CFG.get("nightly_batch", 600))
        known = [s for s in uni_syms if s in refs and s not in watch]
        todo = [s for s in known if s not in fund] + sorted([s for s in known if s in fund],
                                                           key=lambda s: fund[s].get("upd") or "")
        log(f"Detailseiten: bis zu {batch} von {len(todo)} offenen Titeln (Zeitbudget {budget:.0f} Min.)")
        done = fails = na = npt = 0
        recent_actions: list[dict] = []
        for s in todo[:batch]:
            if elapsed_min() > budget:
                log("Zeitbudget erreicht – Rest folgt in der nächsten Nacht")
                break
            try:
                d, p = build_ticker(s, edgar, closes_uni.get(s), sent, google=False)
                save(TICK / f"{file_safe(s)}.json", d, quiet=True)
                fund[s] = p
                done += 1
                na += bool(d.get("actions"))
                npt += any(a.get("pt") for a in d.get("actions") or [])
                cut = (NOW - timedelta(days=10)).strftime("%Y-%m-%d")
                for a in d.get("actions") or []:
                    if a.get("d", "") >= cut:
                        recent_actions.append({**a, "s": s, "n": p.get("n"), "cur": p.get("cur")})
                fails = 0
            except Exception as e:  # noqa: BLE001
                fails += 1
                fund.setdefault(s, {})["upd"] = NOW.isoformat()  # nicht sofort erneut versuchen
                if fails >= 25:
                    log("Viele Fehler hintereinander (Yahoo-Sperre?) – Abbruch für heute:", str(e)[:120])
                    break
            if done and done % 50 == 0:
                log(f"  {done} Detailseiten fertig ({elapsed_min():.0f} Min.)")
                save(DATA / "fundamentals.json", fund, quiet=True)
            time.sleep(0.4)
        log(f"Detailseiten erstellt: {done}")
        log(f"  Analystenmeinungen: {na} Titel mit Einzelmeldungen, davon {npt} mit Kurszielen")
        old_ra = [a for a in (load(DATA / "analyst_recent.json", {}) or {}).get("items", [])
                  if a.get("d", "") >= (NOW - timedelta(days=10)).strftime("%Y-%m-%d")]
        seen = {(a["s"], a["d"], a.get("firm")) for a in recent_actions}
        save(DATA / "analyst_recent.json", {"updated": NOW.isoformat(),
             "items": recent_actions + [a for a in old_ra if (a["s"], a["d"], a.get("firm")) not in seen]})

    # --- Indizes, Märkte, Watchlist
    log("Kurse Indizes/Märkte/Watchlist …")
    closes = history_block(list(idx) + list(mkt) + wl, period="1y")
    wmax = history_block(list(idx) + list(mkt), period="max", interval="1wk")
    w5 = {k: v[v.index >= v.index[-1] - pd.DateOffset(years=5)] for k, v in wmax.items() if v is not None and len(v)}
    details = {}
    for s in wl:
        log("Watchlist:", s)
        r = safe(lambda: build_ticker(s, edgar, closes.get(s), sent, google=True), None, f"Ticker {s}")
        if r:
            details[s], fund[s] = r
            save(TICK / f"{file_safe(s)}.json", r[0], quiet=True)

    market = {
        "updated": NOW.isoformat(),
        "indices": [quote_row(s, n, closes.get(s)) for s, n in idx.items()],
        "markets": [quote_row(s, n, closes.get(s)) for s, n in mkt.items()],
        "watchlist": [quote_row(s, (details.get(s) or {}).get("name") or (fund.get(s) or {}).get("n") or s, closes.get(s), {
            "currency": (fund.get(s) or {}).get("cur"), "sector": (fund.get(s) or {}).get("sec"),
            "pe": (fund.get(s) or {}).get("pe"), "mcap": (fund.get(s) or {}).get("mcap"),
            "sentiment": (fund.get(s) or {}).get("sent")}) for s in wl],
    }
    save(DATA / "market.json", market)
    save(DATA / "history.json", {"updated": NOW.isoformat(), "series": {
        s: {"name": n, "d": series_pairs(closes.get(s)), "w": series_pairs(w5.get(s)), "m": long_pairs(wmax.get(s))}
        for s, n in {**idx, **mkt}.items()}})

    # --- Kurse des gesamten Universums
    log("Tageskurse Universum …")
    last = closes_uni if closes_uni else history_block(uni_syms, period="5d")
    fx = safe(lambda: fx_to_eur({(fund.get(s) or {}).get("cur") for s in uni_syms} | {"USD", "GBP", "CHF", "JPY"}),
              {"EUR": 1.0}, "Devisenkurse")
    rows = []
    meta_map = {}
    for u in uni_list:
        s = u["s"]
        c = last.get(s)
        f = fund.get(s) or {}
        rf = refs.get(s) or {}
        if c is None or len(c) < 1:
            continue
        px = float(c.iloc[-1])
        prev = float(c.iloc[-2]) if len(c) > 1 else None
        if f.get("mcap"):
            f["mcapEUR"] = rnd(to_eur(f["mcap"], f.get("cur"), fx), 0)
        # Plausibilität (auch für ältere, noch nicht neu geladene Profile): unmögliche Werte verwerfen
        f = dict(f)
        if f.get("fpe") is not None and not (0.5 < f["fpe"] < 400):
            f["fpe"] = None
        if f.get("pe") is not None and not (0.5 < f["pe"] < 400):
            f["pe"] = None
        if f.get("tgt") and px and not (-0.9 < f["tgt"] / px - 1 < 3):
            f["tgt"] = None
        if f.get("dy") is not None and not (0 <= f["dy"] < 25):
            f["dy"] = None
        if f.get("feg") is not None and not (-0.9 < f["feg"] < 3):
            f["feg"] = None
        det = (TICK / f"{f.get('f') or file_safe(s)}.json").exists()
        if det:
            meta_map[s] = f.get("f") or file_safe(s)
        rows.append({
            "s": s, "n": f.get("n") or u.get("n") or s, "sec": f.get("sec") or u.get("sec"), "c": f.get("c") or u.get("c"),
            "cur": f.get("cur"), "px": rnd(px), "chg": rnd((px / prev - 1) * 100, 2) if prev else None,
            "m1": rnd((px / rf["m1b"] - 1) * 100, 1) if rf.get("m1b") else None,
            "ytd": rnd((px / rf["yb"] - 1) * 100, 1) if rf.get("yb") else None,
            "y1": rnd((px / rf["y1b"] - 1) * 100, 1) if rf.get("y1b") else None,
            "hi": rf.get("hi"), "mcap": f.get("mcapEUR"), "pe": rnd(f.get("pe"), 1), "fpe": rnd(f.get("fpe"), 1),
            "pb": rnd(f.get("pb"), 2), "dy": f.get("dy"), "roe": rnd((f.get("roe") or 0) * 100, 1) if f.get("roe") is not None else None,
            "beta": rnd(f.get("beta"), 2), "sent": f.get("sent"), "rating": f.get("rating"),
            "ind": f.get("ind"), "ni": ni_eur(f.get("ni"), f.get("nicur") or f.get("cur"), fx),
            "eg": rnd((f.get("eg") or 0) * 100, 1) if f.get("eg") is not None else None,
            "rg": rnd((f.get("rg") or 0) * 100, 1) if f.get("rg") is not None else None,
            "feg": rnd((f.get("feg") or 0) * 100, 1) if f.get("feg") is not None else None,
            # Kurspotenzial: Kursziel aus Analystenmeldungen der letzten 6 (bzw. 12) Monate, sonst Yahoo-Konsens
            "up": rnd(((f.get("tgt_r") or f["tgt"]) / px - 1) * 100, 1) if (f.get("tgt_r") or f.get("tgt")) and px else None,
            "upsrc": (f"{f['tgt_rm']}M/{f.get('tgt_rn')}" if f.get("tgt_r") else ("Y" if f.get("tgt") else None)),
            "rmean": rnd(f.get("rmean"), 2), "nan": f.get("nan"),
            "pm": rnd((f.get("pm") or 0) * 100, 1) if f.get("pm") is not None else None,
            "er": f.get("er"), "src": u.get("src", []), "det": det, "wl": s in watch, "i": u.get("i") or _INV_ISIN.get(s),
        })
    for s in wl:
        if (TICK / f"{file_safe(s)}.json").exists():
            meta_map[s] = file_safe(s)
    merge_dual_listings(rows)
    save(DATA / "universe.json", {"updated": NOW.isoformat(), "n": len(rows), "rows": rows,
                                  "sources": sorted({x for r in rows for x in r["src"]})})
    save(DATA / "fundamentals.json", fund, quiet=True)
    editions = safe(build_marktupdate, [], "Marktupdate") or []
    calendar = build_calendar(fund, watch, editions)
    save(DATA / "calendar.json", calendar)

    # --- Makro (nachts oder wenn noch nicht vorhanden)
    macro_old = load(DATA / "macro.json", None)
    fred_missing = bool(os.environ.get("FRED_API_KEY")) and macro_old is not None and \
        not any(x.get("source") == "FRED" for x in macro_old.get("series", []))
    ids_old = {x.get("id") for x in (macro_old or {}).get("series", [])}
    new_series = bool(os.environ.get("FRED_API_KEY")) and any(f[0] not in ids_old for f in FRED)
    if MODE == "nightly" or macro_old is None or fred_missing or new_series:
        log("Makro laden …")
        safe(build_macro, None, "Makro")
    safe(lambda: merge_manual_macro(editions), None, "PMI-Zusammenführung")

    safe(build_bonds, None, "Bundesanleihen")
    if MODE == "nightly" or not (DATA / "zertifikate.json").exists():
        safe(build_certificates, None, "Zertifikate")
    new_src = {q["url"] for q in CFG.get("anleihen_quellen", [])} - set((load(DATA / "anleihen.json") or {}).get("quellen") or [r.get("quelle") for r in (load(DATA / "anleihen.json") or {}).get("rows", [])])
    nach_new = set((load(DATA / "nachladen.json") or {}).get("isins", {})) - {r["isin"] for r in (load(DATA / "anleihen.json") or {}).get("rows", [])} - {r.get("isin") for r in (load(DATA / "zertifikate.json") or {}).get("rows", [])}
    if MODE == "nightly" or not (DATA / "anleihen.json").exists() or new_src or nach_new:  # neue Emittenten-Quelle bzw. vorgemerkte ISIN sofort laden
        safe(build_bank_bonds, None, "Bank-/Wohnbauanleihen")
    safe(build_etfs, None, "ETFs")
    if MODE == "nightly" or not set(CFG.get("long_indices", {})) <= set((load(DATA / "long.json") or {}).get("series", {})):
        safe(build_long_history, None, "Langfrist-Historie")
    _h = load(DATA / "holdings.json") or {}
    _need = {e["isin"] for e in json.loads((ROOT / "manual" / "etfs.json").read_text(encoding="utf-8")).get("etfs", []) if e.get("holdings")}
    _manual = {f.stem for f in (ROOT / "manual" / "bestaende").glob("*.*") if not f.name.startswith(".")} if (ROOT / "manual" / "bestaende").exists() else set()
    _man_new = any((_h.get("meta", {}).get(i) or {}).get("art") != "liste" for i in _manual)  # neue heruntergeladene Bestandsliste
    if MODE == "nightly" or "meta" not in _h or "isin" not in _h or _h.get("v") != 14 or not _need <= set(_h.get("meta", {})) or _man_new:
        safe(lambda: build_holdings(uni_list, fund), None, "ETF-Positionen")
        safe(build_funds, None, "Fonds (Gebühren aus neuen Berichten)")

    # --- News + Stimmung
    log("News + Stimmung …")
    general = []
    for q in CFG.get("news_queries", []):
        general += safe(lambda: google_news(q, 15), [], f"Google-News {q}")
    general = dedupe(general)
    for n, sc in zip(general, sent.score([n["title"] for n in general])):
        n["sentiment"] = sc
    by_date = lambda n: n.get("published") or ""  # noqa: E731
    summary = {s: d["sentiment"] for s, d in details.items()}
    movers = safe(lambda: mover_news(rows, sent, k=5), [], "News der Top-Mover")
    save(DATA / "news.json", {
        "updated": NOW.isoformat(), "model": CFG.get("sentiment_model") if sent.pipe else None,
        "method": {"halfLifeDays": HALF_LIFE_DAYS, "windowDays": WINDOW_DAYS},
        "general": sorted(general, key=by_date, reverse=True),
        "tickers": sorted([n for d in details.values() for n in d["news"]], key=by_date, reverse=True)[:250],
        "summary": summary, "movers": movers,
    })
    safe(lambda: write_briefing(market, movers, calendar, rows, general), None, "Briefing-Datei")
    save(DATA / "meta.json", {"updated": NOW.isoformat(), "mode": MODE, "tickers": meta_map,
                              "universe": len(rows), "details": len(meta_map), "marktupdate": len(editions)})
    safe(lambda: build_status(len(rows), len(meta_map)), None, "Datenstatus")
    log(f"Fertig nach {elapsed_min():.1f} Min. · Universum {len(rows)} · Detailseiten {len(meta_map)}")


def quality_check() -> dict:
    """Plausibilitätsprüfung über alle Datenarten – Ergebnis in der Ansicht STATUS und als Zusammenfassung im Lauf-Protokoll
    (nur öffentliche Marktdaten: Ticker, Fonds- und Produktnamen)."""
    iss: list[dict] = []
    add = lambda kat, obj, txt, lvl="warn": iss.append({"k": kat, "o": obj, "t": txt, "l": lvl})  # noqa: E731
    def age_days(d):
        try:
            if re.match(r"\d\d\.\d\d\.\d{4}", str(d)):
                d = datetime.strptime(str(d)[:10], "%d.%m.%Y").replace(tzinfo=NOW.tzinfo)
            else:
                d = datetime.fromisoformat(str(d)[:19]).replace(tzinfo=NOW.tzinfo)
            return (NOW - d).days
        except Exception:
            return None
    # Aktien (Universum)
    uni = (load(DATA / "universe.json") or {}).get("rows", [])
    fund = load(DATA / "fundamentals.json") or {}
    n_old = 0
    for r in uni:
        s_ = r.get("s")
        if r.get("px") is None:
            add("Aktie", s_, "kein Kurs", "info"); continue
        if r.get("chg") is not None and abs(r["chg"]) > 40:
            add("Aktie", s_, f"Tagesveränderung {r['chg']:+.1f} % – Kursfehler oder Kapitalmaßnahme?")
        if r.get("pe") is not None and not (0.5 < r["pe"] < 400):
            add("Aktie", s_, f"KGV {r['pe']} unplausibel")
        if r.get("up") is not None and not (-80 < r["up"] < 250):
            add("Aktie", s_, f"Kurspotenzial {r['up']:+.0f} % unplausibel")
        if r.get("dy") is not None and r["dy"] > 20:
            add("Aktie", s_, f"Dividendenrendite {r['dy']} % unplausibel")
        if r.get("hi") and r["px"] > r["hi"] * 1.6:
            add("Aktie", s_, f"Kurs {r['px']} weit über dem 52-Wochen-Hoch {r['hi']} – Währung/Split?")
        f_ = fund.get(s_) or {}
        a_ = age_days(f_.get("upd")) if f_.get("upd") else None
        if a_ is not None and a_ > 21:
            n_old += 1
    if n_old:
        add("Aktie", f"{n_old} Titel", "Kennzahlen älter als 21 Tage (Nachtlauf schafft sie nicht rechtzeitig)", "info")
    # ETFs
    meta = (load(DATA / "holdings.json") or {}).get("meta") or {}
    for e in (load(DATA / "etfs.json") or {}).get("etfs", []):
        n_ = e.get("name") or e["isin"]
        if not e.get("px"):
            add("ETF", n_, "kein Kurs")
        if e.get("ter") is None:
            add("ETF", n_, "keine TER", "info")
        if e.get("y1") is not None and abs(e["y1"]) > 150:
            add("ETF", n_, f"1-Jahres-Performance {e['y1']:+.0f} % unplausibel")
        m_ = meta.get(e["isin"]) or {}
        if not m_:
            add("ETF", n_, "kein Bestand für den Durchblick", "info")
        else:
            st_ = m_.get("rest_stichtag") or m_.get("stichtag")
            a_ = age_days(st_) if st_ and m_.get("art") in ("bericht", "factsheet+bericht") else None
            if a_ is not None and a_ > 300:
                add("ETF", n_, f"Bestand laut Bericht per {st_} – älter als 10 Monate")
            if m_.get("n") and m_.get("hit") is not None and m_["n"] >= 20 and m_["hit"] / m_["n"] < 0.6:
                add("ETF", n_, f"nur {m_['hit']} von {m_['n']} Positionen zugeordnet", "info")
        if e.get("meldefonds") is None:
            add("ETF", n_, "Meldefonds-Status ungeprüft", "info")
    # Fonds
    for f in (load(DATA / "fonds.json") or {}).get("fonds", []):
        n_ = f["name"]
        m_ = meta.get("F:" + n_) or {}
        if f.get("isins") and not f.get("px"):
            add("Fonds", n_, "kein Rücknahmepreis (weder Yahoo noch Produktblatt)")
        a_ = age_days(f.get("pxd")) if f.get("pxd") else None
        if f.get("inaktiv"):
            add("Fonds", n_, f"seit {f['pxd']} kein Rücknahmepreis – wohl fällig bzw. geschlossen, in Listen ausgeblendet", "info")
            continue
        if a_ is not None and a_ > 7:
            add("Fonds", n_, f"letzter Rücknahmepreis vom {f['pxd']} – älter als eine Woche")
        if f.get("nav_isin") and f.get("nav_rt") is False and f.get("kag") != "KEPLER-FONDS KAG":
            add("Fonds", n_, f"Kursreihe nicht aus der Tranche (R)(T), sondern {f.get('nav_lab') or 'unbekannt'} ({f['nav_isin']})", "info")
        if f.get("nav_thes") is False:
            add("Fonds", n_, "Kursreihe einer ausschüttenden Tranche (keine thesaurierende bei Yahoo)", "info")
        if not m_:
            if (f.get("fs") or {}).get("top10"):
                add("Fonds", n_, f"kein Halbjahres-/Rechenschaftsbericht – Top 10 laut Factsheet per {f['fs'].get('stand')}", "info")
            else:
                add("Fonds", n_, "kein Halbjahres-/Rechenschaftsbericht", "info" if not f.get("isins") else "warn")
        else:
            a_ = age_days(m_.get("stichtag"))
            if a_ is not None and a_ > 300:
                add("Fonds", n_, f"Bericht per {m_.get('stichtag')} – älter als 10 Monate")
            aq = m_.get("aktien")
            if aq is not None and f.get("kat") == "Aktien" and aq < 60:
                add("Fonds", n_, f"Aktienfonds mit nur {aq:.0f} % Aktien laut Bericht – Bestand unvollständig?")
            if aq is not None and f.get("kat") in ("Anleihen", "Geldmarkt") and aq > 15:
                add("Fonds", n_, f"{f.get('kat')}fonds mit {aq:.0f} % Aktien laut Bericht")
            b_ = m_.get("bond") or {}
            if b_.get("y") is not None and not (-1 < b_["y"] < 12):
                add("Fonds", n_, f"berechnete Anleihenrendite {b_['y']} % unplausibel")
            if b_.get("d") is not None and not (0 <= b_["d"] < 20):
                add("Fonds", n_, f"berechnete Duration {b_['d']} unplausibel")
        ps = f.get("ps") or {}
        if ps.get("duration") is not None and not (0 <= ps["duration"] < 20):
            add("Fonds", n_, f"Produktblatt-Duration {ps['duration']} unplausibel")
    # Zertifikate
    zr = (load(DATA / "zertifikate.json") or {}).get("rows", [])
    for z in zr:
        if z.get("maxp") is not None and not (-60 < z["maxp"] < 60):
            n_ = (z.get("n") or z["isin"]) + f" ({z['isin']})"
            if z.get("maxnext") or "Express" in (z.get("typ") or "") + (z.get("n") or ""):  # Express: Emittent annualisiert bis zum nächsten Bewertungstag (wenige Wochen) → Extremwerte
                add("Zertifikat", n_, f"max. Rendite p.a. {z['maxp']} % – auf wenige Wochen bis zum nächsten Bewertungstag hochgerechnet", "info")
            elif z.get("seitw") is not None:
                add("Zertifikat", n_, f"max. Rendite p.a. {z['maxp']} % nur bei Anstieg bis zum Cap – Seitwärtsrendite {z['seitw']} % p.a.", "info")
            elif str(z.get("verletzt") or "").lower().startswith("ja") or (z.get("brief") or 100) < 75 or (z.get("abst") is not None and z["abst"] < 0) or (z.get("abst_bp") is not None and z["abst_bp"] < 0):
                add("Zertifikat", n_, f"max. Rendite p.a. {z['maxp']} % – Kurs {z.get('brief')} %, Basiswert unter Basispreis bzw. Barriere ({z.get('abst_bp') if z.get('abst_bp') is not None else z.get('abst')} %); nur bei Erholung erreichbar", "info")
            elif z["maxp"] < 0:
                add("Zertifikat", n_, f"max. Rendite p.a. {z['maxp']} % – Kurs über dem maximalen Rückzahlungsbetrag", "info")
            else:
                add("Zertifikat", n_, f"max. Rendite p.a. {z['maxp']} % unplausibel")
    nz = sum(1 for z in zr if not z.get("detail"))
    if nz:
        add("Zertifikat", f"{nz} Produkte", "noch ohne Eckdaten (werden rotierend nachgeladen)", "info")
    w_ = [i for i in iss if i["l"] == "warn"]
    log(f"Datenqualität: {len(w_)} Auffälligkeiten, {len(iss) - len(w_)} Hinweise")
    for i in w_[:60]:
        log(f"  QS {i['k']}: {i['o']} – {i['t']}")
    return {"updated": NOW.isoformat(), "warn": len(w_), "info": len(iss) - len(w_), "items": iss[:600]}


def build_status(uni_n: int, details_n: int):
    """Datenstatus für die Ansicht STATUS: Stand je Datei, Abdeckung der Positionen, Fonds-Kurse/-Kosten, Warnungen dieses Laufs."""
    files = {}
    for k in ("market", "universe", "news", "calendar", "macro", "bonds", "etfs", "fonds", "holdings", "history", "long", "marktupdate",
              "zertifikate", "anleihen"):
        d = load(DATA / f"{k}.json")
        if isinstance(d, dict):
            files[k] = d.get("updated") or d.get("stand")
    h = load(DATA / "holdings.json") or {}
    meta = h.get("meta") or {}
    etfs = (load(DATA / "etfs.json") or {}).get("etfs", [])
    fonds = (load(DATA / "fonds.json") or {}).get("fonds", [])
    old = load(DATA / "status.json") or {}
    runs = [r for r in (old.get("runs") or []) if r.get("mode")][-29:]
    runs.append({"t": NOW.isoformat(), "mode": MODE, "min": rnd(elapsed_min(), 1), "warn": len(WARNINGS)})
    last_n = old.get("nightly") or {}
    if MODE == "nightly":
        last_n = {"t": NOW.isoformat(), "min": rnd(elapsed_min(), 1), "warn": WARNINGS[:40]}
    et = [{"isin": e["isin"], "t": e.get("ticker"), "n": e.get("name"), "px": bool(e.get("px")), "ter": e.get("ter"),
           "melde": e.get("meldefonds"), "art": (meta.get(e["isin"]) or {}).get("art"), "quelle": (meta.get(e["isin"]) or {}).get("quelle"),
           "stichtag": (meta.get(e["isin"]) or {}).get("stichtag") or (meta.get(e["isin"]) or {}).get("rest_stichtag"),
           "pos": (meta.get(e["isin"]) or {}).get("n"), "hit": (meta.get(e["isin"]) or {}).get("hit")} for e in etfs]
    fo = [{"n": f["name"], "kag": f.get("kag"), "nav": f.get("nav_sym"), "pxd": f.get("pxd"), "geb": bool(f.get("gebuehr")),
           "stichtag": (meta.get("F:" + f["name"]) or {}).get("stichtag"), "quelle": (meta.get("F:" + f["name"]) or {}).get("quelle"),
           "isins": len(f.get("isins") or [])} for f in fonds]
    save(DATA / "status.json", {"updated": NOW.isoformat(), "mode": MODE, "min": rnd(elapsed_min(), 1), "files": files,
                                "universe": uni_n, "details": details_n, "extra": len(h.get("extra") or []), "warn": WARNINGS[:40],
                                "nightly": last_n, "runs": runs, "etfs": et, "fonds": fo,
                                "qs": safe(quality_check, None, "Datenqualität")}, quiet=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)

