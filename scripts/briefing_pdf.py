"""Morgen-Briefing als PDF im Terminal-Design „Glacier“.

Aufruf:  python3 scripts/briefing_pdf.py briefing.json texte.json Morgen-Briefing_JJJJ-MM-TT.pdf

briefing.json = data/public/briefing.json (öffentliche Marktdaten aus dem Terminal)
texte.json    = die formulierten Texte der geplanten Aufgabe:
  {"warnung": "…" | null,            # z. B. Datenstand älter als 18 Stunden
   "blick": "3–4 Sätze",
   "einordnung": "1–2 Sätze zu Märkten, Breite, Sektoren",
   "zinsen": "1 Satz zu Zinsen/Aufschlägen" | null,
   "news": [{"thema": "Notenbanken", "text": "deutscher Satz", "quelle": "Reuters", "finbert": "positive|neutral|negative"}],
   "stimmung": "Absatz zur FinBERT-Stimmung",
   "mover": {"SYMBOL": "deutscher Satz zur Schlagzeile"},
   "achten": ["Punkt 1", "Punkt 2", "Punkt 3"]}
Zahlen, Tabellen und Grafiken kommen direkt aus briefing.json – die Texte nur aus texte.json.
"""
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib.colors import HexColor, white
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, PageTemplate, Paragraph, Spacer, Table,
                                TableStyle)

ROOT = Path(__file__).resolve().parent.parent
F = ROOT / "fonts" / "pdf"
for n in ("Inter-Regular", "Inter-SemiBold", "SpaceGrotesk-Bold", "JetBrainsMono-Medium"):
    pdfmetrics.registerFont(TTFont(n, str(F / f"{n}.ttf")))
pdfmetrics.registerFontFamily("Inter-Regular", normal="Inter-Regular", bold="Inter-SemiBold", italic="Inter-Regular", boldItalic="Inter-SemiBold")

# Glacier-Palette (wie :root in index.html)
BG, PANEL2, LINE, LINE2 = HexColor("#EDF1F4"), HexColor("#F3F6F8"), HexColor("#D9E1E7"), HexColor("#EAEFF2")
ACC, ACC2, TXT, TXT2, DIM = HexColor("#0E7C86"), HexColor("#0A6770"), HexColor("#17242E"), HexColor("#2C3B46"), HexColor("#4F5F6B")
UP, DN, NEU = HexColor("#0F7B5F"), HexColor("#C0352B"), HexColor("#8A98A3")
UPBG, DNBG, NEUBG, ACCBG = HexColor("#E2F0EC"), HexColor("#F7E3E1"), HexColor("#E7EBEE"), HexColor("#E2F0F1")

VIE = timezone(timedelta(hours=1))
WT = ["Mo.", "Di.", "Mi.", "Do.", "Fr.", "Sa.", "So."]

S = {
    "body": ParagraphStyle("body", fontName="Inter-Regular", fontSize=9.2, leading=13.4, textColor=TXT2),
    "small": ParagraphStyle("small", fontName="Inter-Regular", fontSize=7.6, leading=10, textColor=DIM),
    "cell": ParagraphStyle("cell", fontName="Inter-Regular", fontSize=8.2, leading=10.6, textColor=TXT2),
    "h": ParagraphStyle("h", fontName="SpaceGrotesk-Bold", fontSize=12.5, leading=15, textColor=TXT, spaceBefore=1, spaceAfter=5, keepWithNext=1),
    "kick": ParagraphStyle("kick", fontName="Inter-SemiBold", fontSize=7, leading=9, textColor=ACC),
    "kickh": ParagraphStyle("kickh", fontName="Inter-SemiBold", fontSize=7, leading=9, textColor=ACC, spaceBefore=13, keepWithNext=1),
    "big": ParagraphStyle("big", fontName="Inter-Regular", fontSize=9, leading=20, textColor=DIM),
    "blick": ParagraphStyle("blick", fontName="Inter-Regular", fontSize=10, leading=14.6, textColor=TXT),
    "warn": ParagraphStyle("warn", fontName="Inter-SemiBold", fontSize=9, leading=12, textColor=DN),
}


def de(x, d=2):
    if x is None:
        return "–"
    s = f"{x:,.{d}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".").replace("-", "−")


def pct(x, d=2):
    if x is None:
        return "–"
    return ("+" if x > 0 else "") + de(x, d) + " %"


def col(x):
    return NEU if x is None or abs(x) < 0.005 else UP if x > 0 else DN


def px_fmt(v):
    if v is None:
        return "–"
    return de(v, 4 if v < 10 else 2 if v < 100000 else 0)


def esc(t):
    return (t or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("→", "»")


def P(t, st="cell"):
    return Paragraph(esc(t), S[st])


def stamp(date, today):
    """Kennzeichnung, wenn ein Kurs nicht von heute ist (z. B. „Fr.“)."""
    if not date or date >= today.isoformat():
        return ""
    try:
        d = datetime.fromisoformat(date).date()
        return WT[d.weekday()] if (today - d).days < 7 else d.strftime("%d.%m.")
    except ValueError:
        return ""


def heading(kicker, title):
    return [Paragraph(kicker.upper(), S["kickh"]), Paragraph(esc(title), S["h"])]


def grid(rows, widths, num_cols=(), color_cols=(), head=True, zebra=True):
    """Tabelle im Terminal-Stil: feine Linien, Zahlen in Mono, farbige Veränderungen."""
    t = Table(rows, colWidths=widths, repeatRows=1 if head else 0)
    st = [("FONT", (0, 0), (-1, -1), "Inter-Regular", 8.2), ("TEXTCOLOR", (0, 0), (-1, -1), TXT2),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 3.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
          ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
          ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE2)]
    if head:
        st += [("FONT", (0, 0), (-1, 0), "Inter-SemiBold", 7), ("TEXTCOLOR", (0, 0), (-1, 0), DIM),
               ("LINEBELOW", (0, 0), (-1, 0), 0.8, LINE), ("BOTTOMPADDING", (0, 0), (-1, 0), 4)]
    for c in num_cols:
        st += [("ALIGN", (c, 0), (c, -1), "RIGHT"), ("FONT", (c, 1 if head else 0), (c, -1), "JetBrainsMono-Medium", 7.8)]
    if zebra:
        for r in range(1 if head else 0, len(rows)):
            if (r - (1 if head else 0)) % 2:
                st.append(("BACKGROUND", (0, r), (-1, r), PANEL2))
    t.setStyle(TableStyle(st))
    for c, vals in color_cols:
        for r, v in enumerate(vals, start=1 if head else 0):
            t.setStyle(TableStyle([("TEXTCOLOR", (c, r), (c, r), col(v))]))
    return t


def chip(label):
    lab = {"positive": ("positiv", UP, UPBG), "negative": ("negativ", DN, DNBG)}.get(label or "", ("neutral", DIM, NEUBG))
    t = Table([[lab[0]]], colWidths=[13 * mm], rowHeights=[4.2 * mm])
    t.setStyle(TableStyle([("FONT", (0, 0), (-1, -1), "Inter-SemiBold", 6.4), ("TEXTCOLOR", (0, 0), (-1, -1), lab[1]),
                           ("BACKGROUND", (0, 0), (-1, -1), lab[2]), ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0.6),
                           ("ROUNDEDCORNERS", [2.5, 2.5, 2.5, 2.5])]))
    return t


def callout(flow, bg=ACCBG, bar=ACC):
    t = Table([[flow]], colWidths=[None])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("LINEBEFORE", (0, 0), (0, -1), 2.4, bar),
                           ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                           ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    return t


def sector_chart(sek, w):
    """Horizontale Balken: Median-Tagesveränderung je Sektor."""
    if not sek:
        return None
    rowh, lab_w, val_w = 11, 82, 42
    h = rowh * len(sek) + 6
    d = Drawing(w, h)
    mx = max(0.5, max(abs(s["median"] or 0) for s in sek))
    half = (w - lab_w - val_w - 6) / 2
    zero = lab_w + half
    d.add(Line(zero, 0, zero, h, strokeColor=LINE, strokeWidth=0.6))
    for i, s in enumerate(sek):
        y = h - (i + 1) * rowh
        v = s["median"] or 0
        bw = abs(v) / mx * half
        d.add(String(0, y + 2.5, s["sektor"], fontName="Inter-Regular", fontSize=7.4, fillColor=TXT2))
        d.add(Rect(zero if v >= 0 else zero - bw, y + 1.5, max(bw, 0.6), rowh - 4, fillColor=UP if v >= 0 else DN, strokeColor=None))
        d.add(String(w, y + 2.5, pct(v), fontName="JetBrainsMono-Medium", fontSize=6.8, fillColor=col(v), textAnchor="end"))
    return d


def mood_bar(m, w, label):
    """Gestapelter Balken positiv/neutral/negativ."""
    d = Drawing(w, 16)
    if not m:
        return d
    pos, neu, neg = m.get("positiv", m.get("pos", 0)), m.get("neutral", m.get("neu", 0)), m.get("negativ", m.get("neg", 0))
    n = max(1, pos + neu + neg)
    x, bar_x, bw = 0, 62, w - 62 - 46
    d.add(String(0, 4, label, fontName="Inter-SemiBold", fontSize=7.4, fillColor=TXT2))
    x = bar_x
    for v, c in ((pos, UP), (neu, NEU), (neg, DN)):
        ww = v / n * bw
        if ww > 0:
            d.add(Rect(x, 2, ww, 9, fillColor=c, strokeColor=white, strokeWidth=0.6))
            if ww > 18:
                d.add(String(x + ww / 2, 4.2, f"{round(v / n * 100)} %", fontName="Inter-SemiBold", fontSize=6.2, fillColor=white, textAnchor="middle"))
        x += ww
    sc = m.get("schnitt", m.get("score"))
    d.add(String(w, 4, ("+" if (sc or 0) > 0 else "") + de(sc, 2), fontName="JetBrainsMono-Medium", fontSize=7.4, fillColor=col(sc), textAnchor="end"))
    return d


def build(b, tx, out):
    upd = datetime.fromisoformat(b["updated"]).astimezone(VIE)
    today = datetime.now(VIE).date()
    W = A4[0] - 30 * mm

    def on_page(c, doc):
        c.saveState()
        c.setFillColor(BG)
        c.rect(0, A4[1] - 24 * mm, A4[0], 24 * mm, stroke=0, fill=1)
        c.setStrokeColor(LINE)
        c.setLineWidth(0.6)
        c.line(0, A4[1] - 24 * mm, A4[0], A4[1] - 24 * mm)
        logo = ROOT / "assets" / "icon-192.png"
        if logo.exists():
            c.drawImage(str(logo), 15 * mm, A4[1] - 18.5 * mm, 11 * mm, 11 * mm, mask="auto")
        c.setFillColor(TXT)
        c.setFont("SpaceGrotesk-Bold", 15)
        c.drawString(29 * mm, A4[1] - 12.6 * mm, "Morgen-Briefing")
        c.setFont("Inter-Regular", 8)
        c.setFillColor(DIM)
        c.drawString(29 * mm, A4[1] - 17 * mm, "RESEARCH TERMINAL  ·  Märkte, Nachrichten, Termine")
        c.setFont("SpaceGrotesk-Bold", 11)
        c.setFillColor(ACC)
        c.drawRightString(A4[0] - 15 * mm, A4[1] - 12.6 * mm, f"{WT[today.weekday()].rstrip('.')}, {today.strftime('%d.%m.%Y')}")
        c.setFont("Inter-Regular", 7.6)
        c.setFillColor(DIM)
        c.drawRightString(A4[0] - 15 * mm, A4[1] - 17 * mm, f"Datenstand {upd.strftime('%d.%m.%Y, %H:%M')} MEZ")
        c.setStrokeColor(LINE)
        c.line(15 * mm, 13 * mm, A4[0] - 15 * mm, 13 * mm)
        c.setFont("Inter-Regular", 6.8)
        c.drawString(15 * mm, 9 * mm, "Reine Marktinformation, keine Anlageempfehlung. Öffentliche Marktdaten (Yahoo Finance, FRED, EZB, Google News), verzögert.")
        c.drawRightString(A4[0] - 15 * mm, 9 * mm, f"Seite {doc.page}")
        c.restoreState()

    doc = BaseDocTemplate(out, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=29 * mm, bottomMargin=17 * mm,
                          title=f"Morgen-Briefing {today.strftime('%d.%m.%Y')}", author="Research Terminal")
    doc.addPageTemplates([PageTemplate("p", [Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f",
                                                   leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)], onPage=on_page)])
    st = []
    if tx.get("warnung"):
        st += [callout(Paragraph(esc(tx["warnung"]), S["warn"]), DNBG, DN), Spacer(1, 6)]

    # 1 Auf einen Blick
    st += [Paragraph("AUF EINEN BLICK", S["kick"]), Spacer(1, 3), callout(Paragraph(esc(tx.get("blick")), S["blick"])), Spacer(1, 4)]

    # Kennzahlen-Leiste: S&P 500 · DAX · ATX · EUR/USD · Gold · VIX
    pick = {q["name"]: q for q in b.get("indices", []) + b.get("markets", [])}
    tiles = []
    for n in ("S&P 500", "DAX", "ATX", "EUR/USD", "Gold", "VIX"):
        q = pick.get(n)
        if q:
            tiles.append([Paragraph(n.upper(), S["kick"]),
                          Paragraph(f'<font name="JetBrainsMono-Medium" size="9" color="#17242E">{px_fmt(q["price"])}</font>', S["cell"]),
                          Paragraph(f'<font name="JetBrainsMono-Medium" size="7.6" color="{col(q.get("chgPct")).hexval().replace("0x", "#")}">'
                                    f'{pct(q.get("chgPct"))}</font>', S["cell"])])
    if tiles:
        tw = W / len(tiles)
        t = Table([[Table([[x] for x in tl], colWidths=[tw - 6]) for tl in tiles]], colWidths=[tw] * len(tiles))
        t.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, LINE), ("LINEAFTER", (0, 0), (-2, -1), 0.4, LINE2),
                               ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4), ("LEFTPADDING", (0, 0), (-1, -1), 3)]))
        for tl in t._cellvalues[0]:
            tl.setStyle(TableStyle([("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0.5), ("LEFTPADDING", (0, 0), (-1, -1), 2)]))
        st += [Spacer(1, 4), t]

    # 2 Märkte
    st += heading("Märkte", "Indizes, Devisen und Rohstoffe")
    reg = {"S&P 500": "USA", "Nasdaq 100": "USA", "Dow Jones": "USA", "Euro Stoxx 50": "Europa", "DAX": "Europa", "ATX": "Europa",
           "SMI": "Europa", "FTSE 100": "Europa", "Nikkei 225": "Asien", "Hang Seng": "Asien", "VIX": "Volatilität"}
    idx = b.get("indices", [])
    r1 = [["Index", "Stand", "Tag", "lfd. Jahr"]]
    for q in idx:
        s_ = stamp(q.get("date"), today)
        r1.append([Paragraph(f'{esc(q["name"])} <font color="#8A98A3" size="6.6">{reg.get(q["name"], "")}{" · " + s_ if s_ else ""}</font>', S["cell"]),
                   px_fmt(q["price"]), pct(q.get("chgPct")), pct(q.get("ytd"), 1)])
    mk = b.get("markets", [])
    r2 = [["Devisen / Rohstoffe", "Stand", "Tag", "lfd. Jahr"]]
    for q in mk:
        s_ = stamp(q.get("date"), today)
        r2.append([Paragraph(f'{esc(q["name"])}{" <font color=\"#8A98A3\" size=\"6.6\">" + s_ + "</font>" if s_ else ""}', S["cell"]),
                   px_fmt(q["price"]), pct(q.get("chgPct")), pct(q.get("ytd"), 1)])
    hw = (W - 6 * mm) / 2
    cw = [hw * .44, hw * .2, hw * .17, hw * .19]
    t1 = grid(r1, cw, (1, 2, 3), [(2, [q.get("chgPct") for q in idx]), (3, [q.get("ytd") for q in idx])])
    t2 = grid(r2, cw, (1, 2, 3), [(2, [q.get("chgPct") for q in mk]), (3, [q.get("ytd") for q in mk])])
    two = Table([[t1, "", t2]], colWidths=[hw, 6 * mm, hw])
    two.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
    st.append(two)
    if tx.get("einordnung"):
        st += [Spacer(1, 6), P(tx["einordnung"], "body")]

    # Breite + Sektoren
    br, sek = b.get("breite"), b.get("sektoren") or []
    if br or sek:
        left = []
        if br:
            n = max(1, br["titel"])
            left = [Paragraph("MARKTBREITE", S["kick"]), Spacer(1, 3),
                    Paragraph(f'<font name="SpaceGrotesk-Bold" size="17" color="#0F7B5F">{br["steigend"]}</font>'
                              f'<font size="9" color="#4F5F6B">  steigend</font>', S["big"]),
                    Paragraph(f'<font name="SpaceGrotesk-Bold" size="17" color="#C0352B">{br["fallend"]}</font>'
                              f'<font size="9" color="#4F5F6B">  fallend</font>', S["big"]), Spacer(1, 4),
                    Paragraph(f'von {br["titel"]} Titeln ab 2 Mrd. € Marktwert · Median {pct(br.get("median"))} · '
                              f'{round(br["steigend"] / n * 100)} % im Plus', S["small"])]
        ch = sector_chart(sek, W * .62)
        box = Table([[left, [Paragraph("SEKTOREN · MEDIAN-TAGESVERÄNDERUNG", S["kick"]), Spacer(1, 4), ch] if ch else ""]],
                    colWidths=[W * .34, W * .66])
        box.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("BOX", (0, 0), (-1, -1), 0.6, LINE),
                                 ("LINEAFTER", (0, 0), (0, -1), 0.4, LINE2), ("TOPPADDING", (0, 0), (-1, -1), 7),
                                 ("BOTTOMPADDING", (0, 0), (-1, -1), 7), ("LEFTPADDING", (0, 0), (-1, -1), 8)]))
        st += [Spacer(1, 8), KeepTogether(box)]

    # Zinsen & Risikoaufschläge
    zi = b.get("zinsen") or []
    if zi:
        rz = [["Zinsen & Aufschläge", "aktuell", "Vorwert", "Veränd.", "vor 1 Jahr", "Stand"]]
        dv = []
        for z in zi:
            d_ = (z["last"] - z["prev"]) * (1 if (z.get("unit") or "").startswith("Bp") else 100) if z.get("last") is not None and z.get("prev") is not None else None
            dv.append(d_)
            u_ = " %" if (z.get("unit") or "%") == "%" else ""
            rz.append([P(z["name"] + ("" if u_ else f' ({z.get("unit")})')), de(z.get("last"), 2) + u_, de(z.get("prev"), 2) + u_,
                       ("+" if (d_ or 0) > 0 else "") + de(d_, 0) + " Bp" if d_ is not None else "–",
                       de(z.get("yearAgo"), 2) + u_ if z.get("yearAgo") is not None else "–",
                       datetime.fromisoformat(z["date"]).strftime("%d.%m.") if z.get("date") else "–"])
        tz = grid(rz, [W * .4, W * .12, W * .12, W * .11, W * .13, W * .12], (1, 2, 3, 4, 5), [(3, [-x if x is not None else None for x in dv])])
        st += heading("Zinsen", "Leitzinsen, Staatsanleihen, Risikoaufschläge") + [KeepTogether(tz)]
        if tx.get("zinsen"):
            st += [Spacer(1, 5), P(tx["zinsen"], "body")]

    # 3 Nachrichtenlage
    news = tx.get("news") or []
    if news:
        st += heading("Nachrichtenlage", "Die wichtigsten Schlagzeilen")
        rows, last = [], None
        for nw in news:
            th = nw.get("thema") or ""
            rows.append([Paragraph(f'<font name="Inter-SemiBold" color="#0E7C86">{esc(th) if th != last else ""}</font>', S["cell"]),
                         Paragraph(f'{esc(nw.get("text"))} <font color="#8A98A3" size="7">· {esc(nw.get("quelle"))}</font>', S["cell"]),
                         chip(nw.get("finbert"))])
            last = th
        tn = grid(rows, [W * .19, W * .69, W * .12], (), (), head=False, zebra=False)
        tn.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("ALIGN", (2, 0), (2, -1), "RIGHT"), ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5)]))
        st.append(tn)

    # Stimmung
    sm = b.get("stimmung") or {}
    if sm.get("heute") or tx.get("stimmung"):
        blk = [Paragraph("STIMMUNG LAUT FINBERT", S["kick"]), Spacer(1, 4)]
        bw = W - 20
        blk += [mood_bar(sm.get("heute"), bw, "Heute"), Spacer(1, 2), mood_bar(sm.get("14_tage"), bw, "14 Tage")]
        th = sorted([(k, v) for k, v in (sm.get("themen") or {}).items() if v and v.get("n", 0) >= 3], key=lambda kv: -kv[1]["n"])[:6]
        if th:
            cells = [Paragraph(f'{esc(k)} <font name="JetBrainsMono-Medium" color="{col(v["schnitt"]).hexval().replace("0x", "#")}">'
                               f'{("+" if v["schnitt"] > 0 else "") + de(v["schnitt"], 2)}</font> <font color="#8A98A3" size="6.6">({v["n"]})</font>',
                               S["small"]) for k, v in th]
            cells += [""] * (-len(cells) % 3)
            tt = Table([cells[i:i + 3] for i in range(0, len(cells), 3)], colWidths=[bw / 3] * 3)
            tt.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
            blk += [Spacer(1, 5), Paragraph("JE THEMA · WERT ZWISCHEN −1 UND +1 (ANZAHL SCHLAGZEILEN)", S["kick"]), Spacer(1, 2), tt]
        if tx.get("stimmung"):
            blk += [Spacer(1, 5), P(tx["stimmung"], "body")]
        box = Table([[blk]], colWidths=[W])
        box.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, LINE), ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                                 ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 9)]))
        st += [Spacer(1, 8), KeepTogether(box)]

    # 4 Top-Mover
    mv = b.get("movers") or []
    if mv:
        st += heading("Top-Mover", "Größte Gewinner und Verlierer (ab 5 Mrd. € Marktwert)")
        mt = tx.get("mover") or {}
        for dir_, lab in (("up", "GEWINNER"), ("down", "VERLIERER")):
            sel = [m for m in mv if m.get("dir") == dir_]
            if not sel:
                continue
            rows = [[lab, "", "Tag", ""]]
            for m in sel:
                nw = (m.get("news") or [{}])[0]
                txt = mt.get(m["s"]) or nw.get("title") or ""
                rows.append([Paragraph(f'<font name="Inter-SemiBold" color="#17242E">{esc(m.get("n") or m["s"])}</font><br/>'
                                       f'<font name="JetBrainsMono-Medium" size="6.6" color="#8A98A3">{esc(m["s"])}</font>', S["cell"]),
                             Paragraph(f'{esc(txt)}{" <font color=\"#8A98A3\" size=\"7\">· " + esc(nw.get("source")) + "</font>" if nw.get("source") else ""}',
                                       S["cell"]),
                             pct(m.get("chg"), 1), chip(nw.get("finbert")) if nw else ""])
            tm = grid(rows, [W * .23, W * .53, W * .11, W * .13], (2,), [(2, [m.get("chg") for m in sel])], zebra=False)
            tm.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("ALIGN", (3, 0), (3, -1), "RIGHT"),
                                    ("TEXTCOLOR", (0, 0), (0, 0), UP if dir_ == "up" else DN)]))
            st += [tm, Spacer(1, 6)]

    # Watchlist
    wl = [q for q in b.get("watchlist") or [] if q.get("price") is not None]
    if wl:
        wl.sort(key=lambda q: -(q.get("chgPct") or 0))
        st += heading("Watchlist", "Deine beobachteten Titel")
        half = (len(wl) + 1) // 2
        hw2 = (W - 6 * mm) / 2
        cw2 = [hw2 * .46, hw2 * .2, hw2 * .16, hw2 * .18]

        def wt(part):
            rows = [["Titel", "Kurs", "Tag", "lfd. Jahr"]] + [[P(q.get("name") or q["sym"]), px_fmt(q["price"]), pct(q.get("chgPct"), 1), pct(q.get("ytd"), 1)]
                                                             for q in part]
            return grid(rows, cw2, (1, 2, 3), [(2, [q.get("chgPct") for q in part]), (3, [q.get("ytd") for q in part])])
        two = Table([[wt(wl[:half]), "", wt(wl[half:])]], colWidths=[hw2, 6 * mm, hw2])
        two.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
        st.append(two)

    # 5 Termine
    te = b.get("termine") or []
    if te:
        st += heading("Termine", "Heute und morgen")
        art = {"cb": "Notenbank", "mkt": "Konjunktur", "earn": "Zahlen"}
        rows = [["Tag", "Art", "Termin", "Info"]]
        for e in te:
            d = datetime.fromisoformat(e["d"]).date()
            info = ""
            if e.get("t") == "earn" and e.get("mcap"):
                info = f'{de(e["mcap"] / 1e9, 0)} Mrd. Marktwert'
            elif e.get("time"):
                info = e["time"]
            rows.append(["heute" if d == today else "morgen" if d == today + timedelta(days=1) else d.strftime("%d.%m."),
                         art.get(e.get("t"), e.get("t") or ""),
                         P(f'{e.get("name") or e.get("title") or ""}{" (" + e["sym"] + ")" if e.get("sym") else ""}{" · Watchlist" if e.get("wl") else ""}'),
                         P(info, "small")])
        st.append(grid(rows, [W * .1, W * .14, W * .54, W * .22]))

    # 6 Analysten
    an = b.get("analysten") or []
    if an:
        st += heading("Analysten", "Größere Kursziel-Änderungen und Einstufungen")
        rows = [["Haus", "Titel", "Kursziel alt", "neu", "Veränd.", "Einstufung"]]
        for a in an:
            rows.append([P(a.get("firm") or ""), P(f'{a.get("n") or ""} ({a.get("s")})'), de(a.get("ppt"), 0), de(a.get("pt"), 0),
                         pct(a.get("chgPt"), 0), P(a.get("grade") or a.get("to") or "")])
        st.append(grid(rows, [W * .2, W * .3, W * .11, W * .1, W * .1, W * .19], (2, 3, 4), [(4, [a.get("chgPt") for a in an])]))

    # 7 Worauf heute achten
    ac = tx.get("achten") or []
    if ac:
        items = [Paragraph("WORAUF HEUTE ACHTEN", S["kick"]), Spacer(1, 4)]
        for i, a in enumerate(ac, 1):
            items.append(Paragraph(f'<font name="SpaceGrotesk-Bold" color="#0E7C86">{i}</font>&nbsp;&nbsp;{esc(a)}', S["body"]))
            items.append(Spacer(1, 3))
        st += [Spacer(1, 10), KeepTogether(callout(items))]

    doc.build(st)


if __name__ == "__main__":
    b = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    tx = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    build(b, tx, sys.argv[3])
    print("PDF:", sys.argv[3])
