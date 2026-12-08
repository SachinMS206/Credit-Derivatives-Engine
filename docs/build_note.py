import pathlib

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

C = str(pathlib.Path(__file__).resolve().parents[1] / "charts") + "/"
NAVY = colors.HexColor("#1f3b73"); GREY = colors.HexColor("#555555")
base = ParagraphStyle("b", fontName="Helvetica", fontSize=10, leading=13.2, spaceAfter=4, alignment=TA_LEFT)
small = ParagraphStyle("s", parent=base, fontSize=8.6, leading=11, textColor=GREY)
h1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=16, leading=19, textColor=NAVY, spaceAfter=2)
h2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=11.2, leading=14, textColor=NAVY, spaceBefore=7, spaceAfter=3)
bul = ParagraphStyle("bul", parent=base, leftIndent=11, bulletIndent=2, spaceAfter=2.5)

def P(t, s=base): return Paragraph(t, s)
def B(t): return Paragraph(t, bul, bulletText="•")

story = [
 P("Credit Derivatives Engine: from ISDA-exact pricing to a live relative-value trade", h1),
 P("Sachin Misra-Sharp &middot; University of Nottingham &middot; research note, December 2026 &middot; "
   "<link href='https://github.com/SachinMS206/Credit-Derivatives-Engine' color='#1f63b8'>github.com/SachinMS206/Credit-Derivatives-Engine</link> &middot; "
   "<link href='https://sachinms206.github.io/Credit-Derivatives-Engine/' color='#1f63b8'>live dashboard</link>", small),
 Spacer(1, 5),
 P("<b>Summary.</b> A credit derivatives library written from scratch in Python (NumPy/SciPy): ISDA Standard Model CDS, "
   "CDX indices and index options, single-name CDS options, synthetic CDO tranches, structural (equity-implied) credit, "
   "CVA with wrong-way risk, and adjoint (AAD) risk in JAX. It reconciles to Markit and QuantLib, runs daily on real "
   "Treasury, ICE spread and DTCC-reported CDX trade data through GitHub Actions, and is used to size a pre-registered CDX HY vs IG trade that is "
   "tracked live. A year of the DTCC tape adds a SOFR curve from reported swaps, liquidity and roll statistics from 196,000 CDX trades, "
   "implied vols from 3,493 option trades and single-name curves for 25 names from 24,400 trades, and CDX levels intraday from the 20-second slice reports. 185 automated tests; every number below comes from the repository's scripts and tests."),
 P("1. Validation: does it price like the market?", h2),
]
t = Table([
  ["Reference", "Cases", "Result"],
  ["Markit upfront grid (2009 USD curve)", "20", "max error $0.00035 on $10m"],
  ["ISDA accrual-rebate test cases", "10", "exact to the cent"],
  ["Markit EUR reconciliation, negative rates", "1", "-16,070.73 vs -16,070.7"],
  ["QuantLib IsdaCdsEngine, random curves and trades", "300", "max upfront difference 1.1e-15"],
  ["QuantLib BlackCdsOptionEngine (CDS options)", "18", "forward within 0.5bp, premium within 2%"],
  ["Real CDX IG trades, DTCC tape, SOFR curve from reported swaps", "200", "settlement cash within 0.009bp of notional"],
], colWidths=[85*mm, 18*mm, 67*mm])
t.setStyle(TableStyle([("FONT", (0,0), (-1,-1), "Helvetica", 9), ("FONT", (0,0), (-1,0), "Helvetica-Bold", 9),
  ("TEXTCOLOR", (0,0), (-1,0), NAVY), ("LINEBELOW", (0,0), (-1,0), 0.6, NAVY), ("LINEBELOW", (0,1), (-1,-1), 0.25, colors.HexColor("#dddddd")),
  ("ALIGN", (1,0), (1,-1), "CENTER"), ("TOPPADDING", (0,0), (-1,-1), 2.2), ("BOTTOMPADDING", (0,0), (-1,-1), 2.2)]))
story += [t, Spacer(1, 3),
 P("The build also found a last-period convention on which QuantLib and the ISDA C code disagree; Markit sides with the C code."),
 P("2. What three credit-timing studies found", h2),
 P("Three pre-registered studies (the rules were committed to git before the data was downloaded) tested 81 credit-timing "
   "strategies across 13 credit ETFs against holding duration-hedged credit. <b>None beat the benchmark after "
   "correcting for the number of trials</b>; the two most robust are tracked live rather than claimed."),
 P("3. Equity-implied credit (capital-structure view)", h2),
 P("CreditGrades (uncertain default barrier) is validated against numerical integration (1e-7) and Monte Carlo, and bridged into "
   "ISDA hazard curves. Applied to the S&amp;P 500 and VIX, fitted on 2003-14 and then frozen, the model tracks the Gilchrist-Zakrajsek "
   "corporate bond spread out of sample (2015-26, 142 months) with a <b>monthly-change correlation of 0.89</b> (level 0.55, RMSE 53bp). "
   "In October 2026 bonds traded about 47bp tighter than equity implied, within the normal range (z = -0.6). A first design that held "
   "debt fixed for 23 years failed and is reported alongside the fix."),
 Image(C + "10_equity_credit.png", width=122*mm, height=122*mm*960/1500),
]
story += [
 P("4. Counterparty risk: CVA and wrong-way risk", h2),
 P("Buying protection from a dealer who can default: the reference curve is re-marked at the dealer's default under a Gaussian "
   "copula and the CDS revalued on it (semi-analytic, matched by Monte Carlo). On a 200bp name with a 150bp dealer, CVA rises from "
   "<b>3bp running with independent defaults to 16bp at 50% correlation and 29bp at 90%</b>. With a strong dealer CVA peaks near "
   "70% and then falls, because the riskier reference name almost always defaults first."),
 Image(C + "11_cva_wrong_way.png", width=108*mm, height=108*mm*720/1350),
 P("5. Risk technology: adjoint Greeks", h2),
 P("The ISDA legs are rewritten as a JAX function of the hazard rates (PV matches the engine to 1e-16). One reverse pass plus the "
   "implicit-function theorem through the bootstrap gives exact bucketed CS01 for every tenor. On a 1,000-trade book, a warm AAD pass "
   "takes 0.8s against 2.4s for bump-and-reprice, with derivatives matching central differences to 1e-6."),
 P("6. Trade 1: from a view to a sized, rule-based position", h2),
 B("<b>View.</b> After the late-November 2026 risk-off move, the beta-adjusted residual X = HY OAS - 3.67 x IG OAS sat at the 92nd "
   "percentile of its 3-year range: HY had widened too far relative to IG."),
 B("<b>Position.</b> Sell $10m CDX HY 5y protection; buy CDX IG 5y protection sized so IG CS01 = 3.67 x HY CS01 (both from the engine); positive carry."),
 B("<b>Rules, frozen and SHA-256 hashed before entry.</b> Enter at the first close on or after 7 Dec 2026; target X at or below -13.6bp; "
   "stop one standard deviation (14.5bp) against; 60-trading-day time stop. Repriced daily through the ISDA engine."),
 B("<b>Status at writing.</b> Entered at the 7 Dec 2026 close at X = +10.7bp (target -13.6bp, stop +25.2bp), marked daily on the proxies and at real CDX levels. The result will be written up automatically when an exit rule fires, whichever way it goes."),
 Spacer(1, 4),
 P("Limitations: Trade 1's rules run on ICE bond-spread proxies registered before the real CDX feed was added (shadow marks at real "
   "CDX levels are tracked alongside); the tranche and simulation examples run on a labelled synthetic market; one trade is not "
   "evidence of skill. Not investment advice.", small),
]

def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 7.5); c.setFillColor(GREY)
    c.drawRightString(A4[0] - 18*mm, 10*mm, f"Credit Derivatives Engine research note | page {d.page}")
    c.restoreState()

doc = SimpleDocTemplate(str(pathlib.Path(__file__).resolve().parent / "research_note.pdf"), pagesize=A4,
    leftMargin=18*mm, rightMargin=18*mm, topMargin=15*mm, bottomMargin=16*mm,
    title="Credit Derivatives Engine: research note", author="Sachin Misra-Sharp")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
