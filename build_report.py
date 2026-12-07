from pathlib import Path
import csv, json
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                Image, PageBreak, KeepTogether)

ROOT=Path(__file__).resolve().parent
FIG=ROOT/"figures"; RES=ROOT/"results"
OUT=ROOT/"CE3_P2_OFDM_AI_Report.pdf"
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name="TitleCE",parent=styles["Title"],fontName="Helvetica-Bold",fontSize=18,leading=21,alignment=TA_CENTER,textColor=colors.HexColor("#143E59"),spaceAfter=8))
styles.add(ParagraphStyle(name="SubCE",parent=styles["Normal"],fontSize=9,leading=12,alignment=TA_CENTER,textColor=colors.HexColor("#405464"),spaceAfter=5))
styles.add(ParagraphStyle(name="BodyCE",parent=styles["BodyText"],fontName="Times-Roman",fontSize=8.5,leading=11.1,spaceAfter=5,alignment=TA_LEFT))
styles.add(ParagraphStyle(name="HeadCE",parent=styles["Heading2"],fontName="Helvetica-Bold",fontSize=11,leading=13,textColor=colors.HexColor("#143E59"),spaceBefore=6,spaceAfter=4,keepWithNext=True))
styles.add(ParagraphStyle(name="SmallCE",parent=styles["BodyText"],fontName="Times-Roman",fontSize=7.5,leading=9,spaceAfter=3))
styles.add(ParagraphStyle(name="CaptionCE",parent=styles["BodyText"],fontName="Times-Italic",fontSize=7.5,leading=9,alignment=TA_CENTER,spaceBefore=2,spaceAfter=4))

def p(text,style="BodyCE"): return Paragraph(text,styles[style])
def table(data,widths=None,font=7.4):
    t=Table(data,colWidths=widths,repeatRows=1,hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#174A66")),
        ("TEXTCOLOR",(0,0),(-1,0),colors.white),
        ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
        ("FONTNAME",(0,1),(-1,-1),"Helvetica"),
        ("FONTSIZE",(0,0),(-1,-1),font),
        ("LEADING",(0,0),(-1,-1),font+1.5),
        ("GRID",(0,0),(-1,-1),0.35,colors.HexColor("#9FB1BC")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#EEF4F7")]),
        ("VALIGN",(0,0),(-1,-1),"MIDDLE"),
        ("LEFTPADDING",(0,0),(-1,-1),5),("RIGHTPADDING",(0,0),(-1,-1),5),
        ("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),4),
    ]))
    return t
def fig(name,width=7.05*inch):
    path=FIG/name
    iw,ih=PILImage.open(path).size
    im=Image(str(path),width=width,height=width*ih/iw)
    im.hAlign="CENTER"
    return im
def read_json(name): return json.loads((RES/name).read_text())
def read_csv(name):
    with open(RES/name,newline="") as f:return list(csv.DictReader(f))
def footer(canvas,doc):
    canvas.saveState(); canvas.setFont("Helvetica",7); canvas.setFillColor(colors.HexColor("#657681"))
    canvas.drawString(0.55*inch,0.35*inch,"ECE402 / ECE502 · Communications Engineering 3 · Fall 2026")
    canvas.drawRightString(7.95*inch,0.35*inch,str(doc.page)); canvas.restoreState()

doc=SimpleDocTemplate(str(OUT),pagesize=letter,rightMargin=.55*inch,leftMargin=.55*inch,topMargin=.5*inch,bottomMargin=.55*inch,title="5G-NR-Style OFDM Link with AI Channel Estimation")
story=[]
story += [Spacer(1,5),p("5G-NR-Style OFDM Link with AI Channel Estimation","TitleCE"),
          p("ECE402 / ECE502 · Communications Engineering 3 · Course Project 2 · Fall 2026","SubCE"),
          Spacer(1,5)]
authors=[
 [p("Team member","SmallCE"),p("Student ID","SmallCE")],
 [p("Mohammed Khaled Hussien","SmallCE"),"52210107"],
 [p("Ammar Ahmed Mohammed","SmallCE"),"52210090"],
 [p("Seif Mahmoud Abdelmegid","SmallCE"),"52210074"],
 [p("Mahmoud Abdelhamid","SmallCE"),"52210122"],
]
story += [table(authors,[4.8*inch,1.5*inch]),Spacer(1,7),p("Abstract","HeadCE"),
 p("This project builds a reproducible single-link OFDM simulator with QPSK, 16-QAM and 64-QAM. It evaluates pilot-aided LS and LMMSE channel estimation over frequency-selective TDL channels, compares BER and channel MSE, and studies cyclic-prefix length, PAPR, carrier-frequency offset, and an AI-native 2-D CNN estimator. The selected innovation is D3: a numerology study at 28 GHz under an explicitly stated Wiener phase-noise assumption. All reported results are simulation outputs; no over-the-air SDR measurements are claimed."),
 p("1. System configuration","HeadCE"),
 table([["Parameter","Value"],["FFT / active subcarriers","128 / 72"],["Modulation","QPSK, 16-QAM, 64-QAM"],["Pilot pattern","Comb pilots every 4 active subcarriers"],["SNR sweep","0–25 dB in 5 dB steps"],["Delay spreads / speeds","100 and 300 ns; 3 and 120 km/h"],["Channel profiles","3GPP TR 38.901 TDL-A/B/C/D normalized tap tables"],["D3 carrier / phase noise","28 GHz / 1 kHz Wiener linewidth; 20 dB SNR"]],[2.0*inch,4.8*inch]),
 p("2. Method","HeadCE"),
 p("The transmitter maps random bits to square QAM symbols, places them on 72 active subcarriers, and appends a cyclic prefix. The receiver removes the prefix, applies the FFT, estimates the channel from known pilots, equalizes the data subcarriers, and counts bit errors. The channel frequency response is formed from the 3GPP normalized tap delays and powers scaled to the selected delay spread. The LS estimate interpolates pilot observations across frequency. LMMSE uses the channel covariance derived from the tap profile and the simulated noise variance."),
 PageBreak()]

rows=read_csv("estimation_sweep.csv")
pick=next(r for r in rows if int(r["snr_db"])==20 and int(r["ds_ns"])==100 and int(r["speed_kmh"])==3 and int(r["mod_order"])==4)
story += [p("3. Baseline link and channel estimation","HeadCE"),
 p(f"At 20 dB, 100 ns, 3 km/h and QPSK, the measured simulated BER was {float(pick['ber_perfect']):.4g} with perfect channel knowledge, {float(pick['ber_ls']):.4g} with LS, and {float(pick['ber_lmmse']):.4g} with LMMSE. LMMSE improved channel MSE relative to linear LS interpolation in this setup. Results vary with the random channel realization, so the included fixed seed and CSV files should be used when reproducing the figures."),
 fig("01_ber_mse.png",7.05*inch),p("Fig. 1. BER and channel-estimation MSE versus SNR; BER sweeps include all three QAM orders and both speeds.","CaptionCE"),
 PageBreak()]

ai=read_json("ai_summary.json")
story += [p("4. Cyclic-prefix stress experiment","HeadCE"),
 p("The short-CP test uses a separate two-path stress channel with an echo delayed by 12 samples. At 18 dB, BER decreased from about 0.0216 at a 2-sample CP to about 0.0048 at 16 samples. The experiment isolates the ISI effect; it is not presented as a TDL-C result."),
 fig("06_cp_isi.png",4.9*inch),p("Fig. 2. Short cyclic prefixes increase BER when the echo delay exceeds the CP.","CaptionCE"),
 p("5. AI-native channel estimator","HeadCE"),
 p("A compact 2-D convolutional neural network receives a time-frequency input containing interpolated pilot-based LS estimates and a pilot mask, then predicts the real and imaginary parts of the full channel grid. The network was trained on 1,000 generated windows from TDL-A and TDL-C and evaluated on 320 held-out windows from TDL-B and TDL-D. The model has 19,458 trainable parameters and was trained for 12 epochs."),
 table([["Held-out mean","LS interpolation","LMMSE","CNN"],
        ["Channel MSE",f"{ai['mean_mse_ls']:.4f}",f"{ai['mean_mse_lmmse']:.4f}",f"{ai['mean_mse_cnn']:.4f}"],
        ["BER",f"{ai['mean_ber_ls']:.4f}",f"{ai['mean_ber_lmmse']:.4f}",f"{ai['mean_ber_cnn']:.4f}"]],
       [1.6*inch,1.55*inch,1.55*inch,1.55*inch]),
 Spacer(1,5),fig("05_ai_estimator.png",6.5*inch),p("Fig. 3. CNN training loss and held-out channel-estimation MSE comparison.","CaptionCE"),
 p("On these simulated held-out windows, CNN modestly improved over LS interpolation in mean MSE and BER, while LMMSE remained the strongest reference. This does not establish generalization to measured channels. TDL-D includes the LOS tap approximation; the project uses the listed normalized delay/power entries and a simplified single-link channel generator."),
 PageBreak(),
 p("6. Waveform analysis","HeadCE"),
 fig("02_papr_ccdf.png",5.3*inch),p("Fig. 4. PAPR CCDF for CP-OFDM and DFT-s-OFDM; the 99th-percentile PAPR was approximately 9.52 dB and 6.74 dB, respectively.","CaptionCE"),
 p("The 99th-percentile PAPR was about 9.52 dB for CP-OFDM and 6.74 dB for DFT-s-OFDM. This lower PAPR can benefit power-amplifier efficiency in uplink transmission, subject to the chosen mapping and implementation assumptions.","BodyCE"),
 p("7. CFO results","HeadCE"),
 p("The CFO experiment applies offsets of 0, 0.05 and 0.1 times the subcarrier spacing at 20 dB. Residual frequency error disrupts subcarrier orthogonality and spreads constellation points.","BodyCE"),
 fig("03_cfo_constellation.png",6.9*inch),p("Fig. 5. QPSK constellation degradation as normalized CFO increases.","CaptionCE"),
 PageBreak()]

story += [p("8. D3 numerology study","HeadCE"),
 p("The D3 simulation evaluates 15, 30, 60 and 120 kHz spacing at 28 GHz, using a 300 ns TDL-C profile, an assumed 1 kHz Wiener phase-noise linewidth, 20 dB SNR, residual Doppler CFO, and pilot-based common-phase correction."),
 fig("04_d3_numerology.png",7.05*inch),p("Fig. 6. D3 comparison of channel coherence, normal CP duration, and BER across numerologies.","CaptionCE"),
 p("At 120 km/h, the simulated BER was lowest at 120 kHz spacing (about 8.4×10⁻⁵), while 15 kHz produced about 2.82×10⁻². The wider spacing shortened the OFDM symbol and reduced the normalized residual Doppler, but also shortened the normal CP. The selected D3 recommendation is therefore 120 kHz for this particular high-mobility, high-frequency simulation; a channel with stronger late echoes may require a different CP or a different spacing."),
 p("9. Conclusion and limitations","HeadCE"),
 p("The baseline results demonstrate the expected roles of pilots, channel estimation, CP length, modulation order, and subcarrier spacing. The AI comparison shows that a small CNN can approach the LS baseline on simulated held-out profiles, although LMMSE performed better here. The principal limitations are the simplified single-link time variation, the assumed phase-noise linewidth, discrete delay sampling, and the absence of measured SDR data. These results should be described as a reproducible simulation, not as a field validation."),
 p("References","HeadCE"),
 p("[1] 3GPP TR 38.901, v14.2.0, “Study on channel model for frequencies from 0.5 to 100 GHz,” clauses 7.7.2–7.7.3. [2] ECE402/502 Communications Engineering 3, Course Projects Handbook, Fall 2026, Project 2 brief.","SmallCE"),
 p("AI tools statement: an AI assistant was used to draft and debug simulation code and organize report text. The team should verify all settings and results and be prepared to explain the submitted code and assumptions.","SmallCE")]

doc.build(story,onFirstPage=footer,onLaterPages=footer)
print(OUT)
