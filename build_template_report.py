from pathlib import Path
import csv, json, math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_ROW_HEIGHT_RULE
from docx.oxml import OxmlElement
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parent
TEMPLATE = Path('/workspace/scratch/75119c43c56b/templates/CE3_Project_Report_Template-1.docx')
OUT = ROOT / 'CE3_P2_TeamXX_Report.docx'
FIG = ROOT / 'figures'
RES = ROOT / 'results'
FIG.mkdir(exist_ok=True)

# Results-backed waveform summary, using the exact generated project metrics.
summary=json.loads((RES/'summary.json').read_text())
cfo=list(csv.DictReader((RES/'cfo.csv').open()))
cp=list(csv.DictReader((RES/'cp_isi.csv').open()))
papr=summary['papr_99th_percentile_db']
fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.1), dpi=180)
fig.patch.set_facecolor('white')
colors=['#1769AA','#E98932','#00A6A6']
axes[0].bar(['CP-OFDM','DFT-s-OFDM'],[papr['CP-OFDM'],papr['DFT-s-OFDM']],color=['#1769AA','#E98932'],width=.62)
axes[0].set_ylabel('99th-percentile PAPR (dB)')
axes[0].set_title('Waveform PAPR',fontweight='bold')
axes[0].set_ylim(0,12); axes[0].grid(axis='y',alpha=.22); axes[0].set_axisbelow(True)
for i,v in enumerate([papr['CP-OFDM'],papr['DFT-s-OFDM']]): axes[0].text(i,v+.25,f'{v:.2f} dB',ha='center',fontsize=9)
axes[1].plot([float(x['cfo_fraction']) for x in cfo],[100*float(x['constellation_evm']) for x in cfo],marker='o',lw=2.5,color='#00A6A6')
axes[1].set_xlabel('Residual CFO / subcarrier spacing')
axes[1].set_ylabel('EVM (%)')
axes[1].set_title('CFO sensitivity',fontweight='bold')
axes[1].set_xticks([0,.05,.1],['0','0.05','0.10']); axes[1].set_ylim(0,50); axes[1].grid(alpha=.22)
for x,y in zip([float(r['cfo_fraction']) for r in cfo],[100*float(r['constellation_evm']) for r in cfo]): axes[1].annotate(f'{y:.1f}%',(x,y),textcoords='offset points',xytext=(0,7),ha='center',fontsize=9)
fig.tight_layout(pad=1.5)
fig.savefig(FIG/'07_waveform_impairments.png',bbox_inches='tight',facecolor='white')
plt.close(fig)

# Editable-in-source vector-style block diagram rendered as a high-resolution report figure.
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
fig, ax = plt.subplots(figsize=(12,2.7), dpi=200)
fig.patch.set_facecolor('white'); ax.set_facecolor('white'); ax.set_xlim(0,12); ax.set_ylim(0,2.7); ax.axis('off')
labels=[('Bits','data source'),('QAM + pilots','map symbols'),('IFFT + CP','time waveform'),('Channel','TDL / AWGN\nCFO / phase noise'),('FFT + estimate','LS / LMMSE / CNN'),('Detect','equalize / BER')]
xs=[.15,2.15,4.15,6.15,8.15,10.15]
for i,(head,sub) in enumerate(labels):
    face=['#EAF1F7','#EAF1F7','#EAF1F7','#10233F','#00A6A6','#EAF1F7'][i]
    edge=['#1769AA','#1769AA','#1769AA','#10233F','#00A6A6','#1769AA'][i]
    patch=FancyBboxPatch((xs[i],.73),1.62,1.18,boxstyle='round,pad=0.04,rounding_size=.08',facecolor=face,edgecolor=edge,linewidth=1.4)
    ax.add_patch(patch)
    fg='white' if i in [3,4] else '#10233F'
    ax.text(xs[i]+.81,1.47,head,ha='center',va='center',fontsize=10,fontweight='bold',color=fg)
    ax.text(xs[i]+.81,1.02,sub,ha='center',va='center',fontsize=8.2,color=fg,linespacing=1.15)
    if i<5:
        ax.add_patch(FancyArrowPatch((xs[i]+1.66,1.32),(xs[i+1]-.06,1.32),arrowstyle='-|>',mutation_scale=12,linewidth=1.6,color='#E98932'))
ax.text(6,.26,'Main BER sweeps use frequency-domain channel snapshots; PAPR and CP stress tests include separate time-domain branches.',ha='center',va='center',fontsize=8.4,color='#5C6B7A')
fig.tight_layout(pad=.3)
fig.savefig(FIG/'00_system_block_diagram.png',bbox_inches='tight',facecolor='white')
plt.close(fig)

# Helpers preserve the template paragraph/table geometry and the existing paragraph styles.
def set_para(p, text, size=11, color='1B2B3A', italic=False, bold=False, alignment=None, font='Calibri'):
    p.clear()
    r=p.add_run(text)
    r.font.name=font; r.font.size=Pt(size); r.font.italic=italic; r.font.bold=bold
    r.font.color.rgb=RGBColor.from_string(color)
    if alignment is not None: p.alignment=alignment
    return p

def clear_para(p):
    p.clear()

def insert_after(p, text='', size=11, color='1B2B3A', italic=False, bold=False, alignment=None, style=None):
    new_el=OxmlElement('w:p')
    p._p.addnext(new_el)
    q=Paragraph(new_el,p._parent)
    if style and style in [s.name for s in p.part.document.styles]:
        q.style=style
    if text: set_para(q,text,size,color,italic,bold,alignment)
    return q

def add_picture_after(p, path, width=6.0):
    q=insert_after(p,alignment=WD_ALIGN_PARAGRAPH.CENTER)
    q.paragraph_format.space_before=Pt(2); q.paragraph_format.space_after=Pt(1)
    q.add_run().add_picture(str(path),width=Inches(width))
    return q

def set_cell(cell,text,size=10,color='1B2B3A',bold=False,center=False):
    p=cell.paragraphs[0]
    set_para(p,text,size,color,False,bold,WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.LEFT)
    for extra in cell.paragraphs[1:]:
        extra.clear()
    cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER

def set_cell_image(cell,path,width=6.15):
    p=cell.paragraphs[0]; p.clear(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before=Pt(2); p.paragraph_format.space_after=Pt(2)
    p.add_run().add_picture(str(path),width=Inches(width))
    for extra in cell.paragraphs[1:]: extra.clear()
    cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER

def remove_paragraph(p):
    el=p._element; el.getparent().remove(el); p._p=p._element=None

def add_caption_after(p,text):
    q=insert_after(p,text,size=9.5,color='374151',italic=True,alignment=WD_ALIGN_PARAGRAPH.CENTER,style='Caption')
    q.paragraph_format.keep_with_next=False
    return q

def set_run_text_in_cell(cell,text):
    p=cell.paragraphs[0]
    set_para(p,text,size=9.5,color='1B2B3A')

# Build from the instructor template.
doc=Document(TEMPLATE)
paras=list(doc.paragraphs)
# Cover title and course metadata.
set_para(paras[2],'5G-NR-Style OFDM Link with AI Channel Estimation',size=23,color='087E7B',italic=True,bold=True)
cover=doc.tables[0]
cover_values=['P2 5G-Style OFDM & AI','D3: Numerology study','Not provided','Assoc. Prof. Dr. Bassem Sheta','Eng. Fatma Ahmed','07/12/2026','CE3_P2_TeamXX_Report.pdf and CE3_P2_OFDM_AI.zip']
for row,value in zip(cover.rows,cover_values): set_cell(row.cells[1],value,size=10.5,color='087E7B' if value=='Not provided' else '1B2B3A')

members=[
 ('Mohammed Khaled Hussien','52210107','Theory and channel model'),
 ('Ammar Ahmed Mohammed','52210090','OFDM simulation code and reproducibility'),
 ('Seif Mahmoud Abdelmegid','52210074','Experiments, validation and results'),
 ('Mahmoud Abdelhamid','52210122','AI estimator and numerology analysis'),
]
tm=doc.tables[1]
for i,(name,sid,role) in enumerate(members,1):
    row=tm.rows[i]
    set_cell(row.cells[1],name,size=9.5)
    set_cell(row.cells[2],sid,size=9.5,center=True)
    set_cell(row.cells[3],role+' (proposed)',size=9.2)
    set_cell(row.cells[4],'',size=9.5)

# Declaration table, preserving its three-paragraph layout.
decl=doc.tables[2].cell(0,0)
if len(decl.paragraphs)>1:
    set_para(decl.paragraphs[1],'We declare that this report and the accompanying code are our team’s work, that sources are cited, and that every team member can explain the submitted work during the oral discussion.',size=10.5,color='1B2B3A')
if len(decl.paragraphs)>2:
    set_para(decl.paragraphs[2],'AI tools used: ChatGPT was used as a code assistant to help draft and debug the Python scripts and as a writing assistant to organize and edit report text. The team must verify the code, calculations, results and assumptions and be prepared to explain them.',size=10,color='1B2B3A')

# Abstract and keywords.
clear_para(paras[8])
abstract=('Orthogonal frequency-division multiplexing (OFDM) is widely used in broadband wireless systems, but multipath fading, mobility and receiver frequency error can increase bit errors. This project implements a reproducible Python OFDM link and evaluates pilot-based channel estimation, cyclic-prefix length, peak-to-average power ratio (PAPR), carrier-frequency offset (CFO), and subcarrier spacing. The baseline uses a 128-point FFT, 72 active subcarriers, pilots every four active carriers, QPSK/16-QAM/64-QAM, and simplified 3GPP TDL channel profiles. For QPSK over TDL-C with 300 ns delay spread at 120 km/h and 20 dB SNR, BER was 0.00309 with LS estimation and 0.00185 with LMMSE, a 40% reduction; perfect CSI gave 0.00108. A small CNN trained on TDL-A/C and tested on TDL-B/D achieved mean MSE 0.1310 versus 0.1324 for LS interpolation, while LMMSE achieved 0.0332. In the D3 study at 28 GHz and 120 km/h, 120 kHz spacing produced the lowest tested BER (8.42×10⁻⁵). These results support controlled comparisons, while the model remains a simulation rather than an over-the-air validation.')
set_para(paras[9],abstract,size=10.5,color='1B2B3A')
set_para(paras[10],'Keywords: OFDM, TDL channel, channel estimation, CNN, numerology, BER',size=10.5,color='1B2B3A')

# Introduction.
set_para(paras[12],'OFDM divides a high-rate data stream among many closely spaced orthogonal subcarriers. This structure is used in cellular and wireless-LAN systems because it handles frequency-selective channels efficiently and supports flexible resource allocation. Reflections create different gains and delays across subcarriers; movement adds Doppler, while oscillator mismatch creates carrier-frequency offset. A receiver must estimate the channel and preserve subcarrier orthogonality to recover the transmitted bits [2].',size=10.5)
set_para(paras[13],'This project asks how estimation quality, synchronization errors, cyclic-prefix length and numerology affect a simulated OFDM link. The work has three objectives:',size=10.5)
set_para(paras[14],'Build a repeatable OFDM simulation with QAM modulation, pilot insertion, TDL/AWGN channels and an ideal-CSI reference.',size=10.5)
set_para(paras[15],'Compare LS, LMMSE and a small CNN using BER and channel-estimation MSE, and measure PAPR, CFO and cyclic-prefix sensitivity.',size=10.5)
set_para(paras[16],'Evaluate D3 numerology settings at high mobility and state which setting performs best under the stated simulation assumptions.',size=10.5)
set_para(paras[17],'Section 2 summarizes OFDM and channel-estimation theory; Sections 3–5 describe the model, implementation and validation; Section 6 presents the AI and D3 extensions; Sections 7–8 discuss limitations and conclusions.',size=10.5)

# Background and theory.
set_para(paras[19],'For N subcarriers, an OFDM symbol is formed by an inverse discrete Fourier transform. After removing a cyclic prefix that covers the effective channel memory, the frequency-domain received signal is approximated by Y[k] = H[k]X[k] + W[k], where X[k] is the transmitted symbol, H[k] is the channel response and W[k] is additive noise. The cyclic prefix converts the channel convolution to a circular convolution over the useful symbol interval, enabling one-tap equalization when the prefix is sufficient [2].',size=10.5)
set_para(paras[20],'Known pilot symbols allow an LS estimate at pilot locations, ĤLS[kp] = Y[kp]/X[kp]; interpolation supplies estimates on data subcarriers. LMMSE uses channel covariance and noise variance to reduce estimation error. The BER is the fraction of incorrectly detected bits, while channel MSE is the average squared difference between the estimated and true channel. PAPR is max |x[n]|² divided by the average |x[n]|². Larger CFO disrupts subcarrier orthogonality and raises error-vector magnitude (EVM). Pilot placement and interpolation are standard OFDM estimation choices [3].',size=10.5)
set_para(paras[21],'In 5G NR, the subcarrier spacing follows Δf = 15 × 2^μ kHz, where μ is the numerology index; the tested values are 15, 30, 60 and 120 kHz [2]. A larger spacing shortens the useful symbol duration and can help a receiver track a rapidly changing channel, but it also shortens the normal cyclic prefix. The TDL-A/B/C/D tap profiles follow 3GPP TR 38.901 [1].',size=10.5)

# System model and methodology.
set_para(paras[23],'The simulation has a QAM mapper, pilot insertion, OFDM modulation, a fading/noise impairment stage, receiver channel estimation, equalization and demapping. The main BER sweep applies per-symbol frequency-domain channel snapshots; separate time-domain branches measure PAPR and a two-path cyclic-prefix stress case. The CNN receives interpolated LS real/imaginary channel estimates plus a pilot mask. This division is important when interpreting the results: the project is a simplified link emulator, not a full standards-compliant NR waveform implementation.',size=10.5)
set_para(paras[24],'Fig. 1. Simulated link chain and separate impairment-evaluation branches.',size=9.5,color='374151',italic=True,alignment=WD_ALIGN_PARAGRAPH.CENTER)
set_para(paras[25],'TABLE I. BASELINE SIMULATION PARAMETERS',size=9.5,color='374151',italic=True,alignment=WD_ALIGN_PARAGRAPH.CENTER)
set_cell_image(doc.tables[3].cell(0,0),FIG/'00_system_block_diagram.png',width=6.0)
doc.tables[3].rows[0].height=Inches(1.65); doc.tables[3].rows[0].height_rule=WD_ROW_HEIGHT_RULE.AT_LEAST

params=[
 ('Carrier frequency','f_c','3.5 GHz baseline; 28 GHz in D3','Separates baseline link from the high-frequency numerology stress case.'),
 ('FFT / active carriers / SCS','N, N_used, Δf','128 / 72 / 30 kHz baseline','Fixed grid for main estimation sweeps; D3 varies Δf.'),
 ('Modulation','—','QPSK, 16-QAM, 64-QAM','Tests increasing constellation density.'),
 ('Channel model','—','AWGN and TDL-A/B/C/D; DS 100/300 ns','Main BER uses TDL-C; TDL-D LOS tap uses an approximate K=13.3 dB component.'),
 ('Pilots / cyclic prefix','N_p, N_CP','Every 4 active carriers; CP=16 samples','18 pilots and 54 data carriers; separate CP stress uses 2/8/16/40 samples.'),
 ('SNR / speed / trials','—','0–25 dB; 3/120 km/h; fixed seed 20261207','60 OFDM frames per main BER point; 400 CP frames; 220 D3 frames.'),
]
pt=doc.tables[4]
for i,rowdata in enumerate(params,1):
    for j,val in enumerate(rowdata): set_cell(pt.rows[i].cells[j],val,size=8.4 if j in [0,3] else 8.7)

# Implementation.
set_para(paras[28],'The code is written in Python with NumPy and Matplotlib for signal generation, calculations and plots; PyTorch trains the CNN. The requirements file lists the packages. run_project.py generates the baseline BER/MSE, PAPR, CFO, CP and D3 outputs. train_ai_estimator.py builds 1,000 training windows from TDL-A/C, trains for 12 epochs, and evaluates 320 held-out windows from TDL-B/D. A fixed seed (20261207) makes the runs reproducible. Run the scripts from the project directory with python run_project.py and python train_ai_estimator.py.',size=10.5)
clear_para(paras[29])

# Results and validation.
set_para(paras[31],'Figure 2 summarizes the baseline sweeps. At 20 dB, QPSK, TDL-C, 300 ns and 120 km/h, LS BER is 0.00309, LMMSE BER is 0.00185, and the perfect-CSI reference is 0.00108. LMMSE reduces BER by about 40% relative to LS. At a fixed SNR, the higher-order QAM cases show greater BER because their decision regions are closer together. The measured PAPR, CFO and short-CP results are shown in Figs. 3–4.',size=10.5)
set_cell_image(doc.tables[5].cell(0,0),FIG/'01_ber_mse.png',width=6.05)
doc.tables[5].rows[0].height=Inches(3.2); doc.tables[5].rows[0].height_rule=WD_ROW_HEIGHT_RULE.AT_LEAST
set_para(paras[32],'Fig. 2. Baseline BER and channel-estimation MSE versus SNR for the simulated OFDM link.',size=9.5,color='374151',italic=True,alignment=WD_ALIGN_PARAGRAPH.CENTER)
set_para(paras[33],'At the 99th percentile, DFT-s-OFDM PAPR is 6.74 dB versus 9.52 dB for CP-OFDM. Increasing normalized CFO from 0 to 0.10 raises QPSK EVM from 9.84% to 40.26%. In a separate two-path test with a 12-sample echo and 18 dB SNR, BER falls from 2.16% at a 2-sample CP to 0.48% at 16 samples; increasing CP to 40 samples gives only a small further reduction to 0.44%.',size=10.5)
img3=add_picture_after(paras[33],FIG/'07_waveform_impairments.png',width=5.9)
cap3=add_caption_after(img3,'Fig. 3. PAPR comparison and EVM growth under normalized carrier-frequency offset.')
img4=add_picture_after(cap3,FIG/'06_cp_isi.png',width=5.5)
cap4=add_caption_after(img4,'Fig. 4. Cyclic-prefix stress test; the late echo is not covered by the shortest prefixes.')
set_para(paras[34],'Validation used the perfect-CSI BER as a lower-error benchmark, checked that BER generally falls as SNR increases, and confirmed the expected penalty from sparse pilot-only LS estimation and a CP shorter than channel memory. The measured trends are consistent with the OFDM model and pilot-estimation literature [2], [3]. No closed-form BER curve is claimed for the complete frequency-selective TDL/CFO/phase-noise setup; these results are simulation comparisons and limiting-case checks.',size=10.5)
for p in paras[35:38]: clear_para(p)

# Technology extension: AI and D3.
set_para(paras[39],'The AI extension uses a compact three-layer 2-D CNN with 19,458 trainable parameters. Its three input channels are the real part of the interpolated LS estimate, the imaginary part, and a pilot-position mask; its two output channels represent the estimated real and imaginary channel. Training used 1,000 synthetic windows from TDL-A/C and 12 epochs; evaluation used 320 held-out windows from TDL-B/D. Mean MSE was 0.13099 for the CNN, 0.13240 for LS interpolation, and 0.03322 for LMMSE. Mean BER was 0.001850, 0.002104 and 0.001534, respectively. Thus the CNN slightly improves over LS in this run but does not outperform LMMSE. This is a simulated generalization check, not evidence of field performance [4].',size=10.5)
img5=add_picture_after(paras[39],FIG/'05_ai_estimator.png',width=5.9)
cap5=add_caption_after(img5,'Fig. 5. CNN training loss and mean channel-estimation error on held-out TDL-B/D windows.')
set_para(paras[40],'The selected innovation is D3, a numerology study at 28 GHz using TDL-C with 300 ns delay spread, 20 dB SNR, residual Doppler and an assumed 1 kHz Wiener phase-noise linewidth. At 120 km/h, tested BER decreases from 2.82% at 15 kHz spacing to 0.84% at 60 kHz and 0.0084% at 120 kHz. The 120 kHz setting is best among the four tested values in this model. The D3 channel is evaluated using frequency-domain fading with CP duration tracked separately; explicit time-domain ISI is not simulated in that D3 branch, so the result does not prove that 120 kHz is optimal when long delay tails dominate [1], [2].',size=10.5)
img6=add_picture_after(paras[40],FIG/'04_d3_numerology.png',width=5.9)
cap6=add_caption_after(img6,'Fig. 6. D3 results at 28 GHz: coherence-time context, normal-CP duration and BER by subcarrier spacing.')

# Discussion and conclusion.
set_para(paras[42],'The baseline results follow the expected pattern: better channel knowledge reduces detection errors, LMMSE improves on pilot-only LS, and higher-order QAM is more sensitive to noise and channel-estimation error. Longer CP protects the separate time-domain echo test, while DFT spreading lowers the simulated PAPR. In the high-mobility D3 scenario, shorter OFDM symbols reduce the simulated Doppler penalty. The CNN result is modest: it improves slightly over LS on held-out synthetic profiles, but the covariance-based LMMSE estimator remains better. The principal limitations are the single-link simplified channel snapshots, discrete tap sampling, approximate TDL-D LOS treatment, assumed phase-noise linewidth, limited Monte-Carlo trials, and the absence of over-the-air/SDR measurements. The D3 result should be read only within its stated assumptions.',size=10.5)
clear_para(paras[43])
set_para(paras[45],'The project implements and reproduces a QAM OFDM link with pilot-aided LS/LMMSE estimation and evaluates BER, MSE, PAPR, CFO, CP sensitivity, a CNN estimator and D3 numerology. In the selected QPSK case, LMMSE lowers BER from 0.00309 to 0.00185 versus LS; the CNN reaches mean BER 0.001850 on held-out TDL profiles but LMMSE remains lower at 0.001534. Future work should use a standards-conformant time-domain TDL implementation, add analytical AWGN/reference curves and broader Monte-Carlo confidence intervals, and validate the receiver with SDR measurements.',size=10.5)
clear_para(paras[46])

# References: six references in IEEE-style order.
clear_para(paras[48])
refs=[
 '[1] 3GPP, “Study on channel model for frequencies from 0.5 to 100 GHz,” TR 38.901, version 14.2.0, 2017.',
 '[2] 3GPP, “NR; Physical channels and modulation,” TS 38.211, version 17.9.0, Release 17, Oct. 2024.',
 '[3] S. Coleri, M. Ergen, A. Puri, and A. Bahai, “Channel estimation techniques based on pilot arrangement in OFDM systems,” IEEE Trans. Broadcasting, vol. 48, no. 3, pp. 223–229, Sep. 2002, doi: 10.1109/TBC.2002.804034.',
 '[4] T. O’Shea and J. Hoydis, “An introduction to deep learning for the physical layer,” IEEE Trans. Cognitive Communications and Networking, vol. 3, no. 4, pp. 563–575, Dec. 2017, doi: 10.1109/TCCN.2017.2758370.',
 '[5] ECE402/ECE502 Communications Engineering 3, Course Projects Handbook, Project 2 brief, Ahram Canadian University, Fall 2026.',
 '[6] B. Sheta, Communications Engineering 3 lecture notes, Ahram Canadian University, Fall 2026.'
]
for p,r in zip(paras[49:53],refs[:4]): set_para(p,r,size=9.5,color='1B2B3A')
# Insert the last two references before Appendix A.
q=paras[52]
for r in refs[4:]:
    q=insert_after(q,r,size=9.5,color='1B2B3A',style='List Paragraph')
# The template's reference placeholders carry automatic list numbering. The
# references already include IEEE labels, so remove that extra numbering.
for p in list(doc.paragraphs):
    if p.text.startswith(tuple(f'[{i}]' for i in range(1,7))):
        for run in p.runs:
            run.font.size=Pt(8.5)
        p.paragraph_format.space_before=Pt(0)
        p.paragraph_format.space_after=Pt(0)
        p.paragraph_format.line_spacing=1.0
        pPr=p._p.pPr
        if pPr is not None:
            numPr=pPr.find('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}numPr')
            if numPr is not None: pPr.remove(numPr)

# Appendix A: equal shares are a transparent draft proposal, not an assertion of signed agreement.
set_para(paras[54],'The table below uses a proposed equal allocation of 25% per member in each contribution category. All members must confirm or revise these values and add signatures before submission; the instructor may adjust individual marks after the oral discussion.',size=10,color='52677B',italic=True)
contrib=doc.tables[6]
for i,(name,_,_) in enumerate(members,1):
    set_cell(contrib.rows[i].cells[0],name,size=8.8)
    for j in range(1,6): set_cell(contrib.rows[i].cells[j],'25%',size=9,center=True)

# Appendix B.
set_para(paras[56],'The companion project ZIP contains the simulation code and data; this report PDF is supplied separately. Main files: run_project.py (BER/MSE, PAPR, CFO, CP and D3 runs); train_ai_estimator.py (CNN training and held-out evaluation); requirements.txt (Python packages); README.md (setup and commands); Demo_Guide_AR.md (Arabic demo guide); results/ (metrics and CSV tables); figures/ (generated plots).',size=10,color='1B2B3A')
clear_para(paras[57])

# Appendix C rubric locations and self-scores remain for the team to set honestly.
rub=doc.tables[7]
where=['Sections 2–5','Section 4 and code archive','Section 5','Section 6','Report and demo guide']
for i,w in enumerate(where,1):
    set_cell(rub.rows[i].cells[2],w,size=8.8)
    set_cell(rub.rows[i].cells[3],'Team review',size=8.8,center=True)
clear_para(paras[60])

# Remove now-empty placeholder/list paragraphs that served only as instructions.
for p in [paras[29],paras[35],paras[36],paras[37],paras[43],paras[46],paras[57],paras[60]]:
    try: remove_paragraph(p)
    except Exception: pass

# Captions and table text should stay with the associated figure/table.
for t in doc.tables:
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.widow_control=True
# Keep figure captions with preceding figures when possible.
for p in doc.paragraphs:
    if p.style and p.style.name=='Caption': p.paragraph_format.keep_with_next=False

# Core properties.
doc.core_properties.title='5G-NR-Style OFDM Link with AI Channel Estimation'
doc.core_properties.subject='CE3 Project 2, D3 numerology study'
doc.core_properties.author='CE3 Project Team'
doc.save(OUT)
print(OUT)
print('figures', sorted(x.name for x in FIG.glob('*.png')))
print('body paragraphs',len(doc.paragraphs),'tables',len(doc.tables))
