"""Seitentest Zertifikat-Durchblick mit den echten (verschlüsselten) Daten – gibt nur Zählwerte aus, keine Kundendaten."""
import asyncio, os, sys
from playwright.async_api import async_playwright
PW = os.environ["TERMINAL_PASSWORD"]
JS = """async ()=>{
  await Promise.all(["etfs","holdings","universe","fonds","zertifikate","anleihen","bonds","allokation"].map(k=>lazy(k)));
  const out={};
  for(const i of ["AT0000A3TYG1","AT0000A3XQ62"]){ const R=depResolve({isin:i,name:i,amt:20000}); out[i]={typ:R.typ, mix:R.mix, z:R.zert&&{abst:R.zert.abst,verl:R.zert.verletzt}}; }
  for(const px of ["IE00B53L3W79","IE00B5BMR087"]){ const L=etfLook(px); out["etf_"+px]=L?L.n:null; const Z=zertLook(px); out["z_"+px]=Z?Z.items.length:null; }
  out.idx=idxLook("Euro Stoxx 50")?idxLook("Euro Stoxx 50").items.length:null;
  const A=depAnalyse([{isin:"AT0000A3TYG1",name:"x",amt:20000},{isin:"AT0000A3XQ62",name:"y",amt:20000}]);
  out.A={eqTot:A.eqTot,eqLook:A.eqLook,zEq:A.zEq,g:A.guete};
  const rows=[{isin:"AT0000A3TYG1",name:"x",amt:20000},{isin:"AT0000A3XQ62",name:"y",amt:20000}]; const AA=depAnalyse(rows); out.S=(depStress(rows,D.allokation)||[]).map(s=>[s.l, s.v!=null?+(s.v*100).toFixed(1):null, (s.certs||[]).map(c=>[c.und!=null?+c.und.toFixed(1):null, +(c.c).toFixed(1), c.ab])]);
  out.H=!!D.holdings, out.U=!!D.universe, out.bs=D.holdings&&D.holdings.bySymbol?Object.keys(D.holdings.bySymbol).length:null;
  return JSON.stringify(out);
}"""
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(); pg = await b.new_page()
        errs = []; pg.on("pageerror", lambda e: errs.append(str(e)))
        await pg.goto("http://localhost:8765/index.html")
        await pg.evaluate("pw=>{sessionStorage.setItem('rt_pw',pw)}", PW)
        await pg.reload(); await pg.wait_for_timeout(4000)
        print(await pg.evaluate(JS)); print("Fehler:", errs[:5])
        await b.close()
asyncio.run(main())
