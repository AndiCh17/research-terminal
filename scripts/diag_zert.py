"""Diagnose Zertifikat-Durchblick: nur Zählwerte öffentlicher Marktdaten (keine Kunden-/Depotdaten)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import fetch_data as F
d = Path(sys.argv[1])
H = F.load(d / "holdings.json") or {}
U = F.load(d / "universe.json") or {}
bs = H.get("bySymbol") or {}
rows = U.get("rows") or []
syms = {r.get("s") for r in rows}
extra = {r.get("s") for r in (H.get("extra") or [])}
print("universe rows", len(rows), "mit mcap", sum(1 for r in rows if r.get("mcap")), "keys", sorted(rows[0].keys()) if rows else None)
for isin in ["IE00B53L3W79", "IE00B5BMR087", "DE0005933931", "LU0659579063", "DE0002635307", "IE00B4L5Y983", "IE00BLNMYC90", "AT00X300EWT3"]:
    s = [sym for sym, l in bs.items() if any(x[0] == isin for x in l)]
    print(isin, "bySymbol", len(s), "im Universum", sum(1 for x in s if x in syms), "extra", sum(1 for x in s if x in extra), "meta", (H.get("meta") or {}).get(isin))
for n in ["Euro Stoxx 50", "S&P 500", "DAX", "ATX"]:
    rs = [r for r in rows if n in (r.get("src") or [])]
    print(n, "Mitglieder", len(rs), "mit mcap", sum(1 for r in rs if r.get("mcap")))
