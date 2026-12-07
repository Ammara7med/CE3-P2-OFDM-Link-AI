"""Baseline OFDM simulations and figures for CE3 P2 (seed 20261207)."""
from pathlib import Path
import csv, json
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
RES = ROOT / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
RNG = np.random.default_rng(20261207)

NFFT = 128
N_USED = 72
CP = 16
PILOT_SPACING = 4
SC_SPACING_HZ = 30e3


def qam_mod(bits, order=4):
    """Gray-coded square QAM, unit average power; order is 4/16/64."""
    m = int(np.sqrt(order))
    if m * m != order or bits.size % int(np.log2(order)):
        raise ValueError("Use square QAM and a whole number of symbols")
    bps = int(np.log2(order)); b = bits.reshape(-1, bps)
    half = bps // 2
    def gray_to_int(x):
        g = np.zeros(len(x), dtype=int)
        for k in range(x.shape[1]): g = (g << 1) | x[:, k]
        v = g.copy()
        while g.any():
            g >>= 1; v ^= g
        return v
    i = gray_to_int(b[:, :half]); q = gray_to_int(b[:, half:])
    levels = 2*np.arange(m) - (m-1)
    # Gray labels map to binary level indices; normalize Es to one.
    return (levels[i] + 1j*levels[q]) / np.sqrt(2*(m*m-1)/3)


def qam_demap(z, order=4):
    m = int(np.sqrt(order)); bps = int(np.log2(order)); half = bps//2
    scale = np.sqrt(2*(m*m-1)/3)
    def axis_bits(x):
        idx = np.clip(np.rint((x*scale + (m-1))/2).astype(int), 0, m-1)
        gray = idx ^ (idx >> 1)
        return ((gray[:, None] >> np.arange(half-1, -1, -1)) & 1).astype(np.uint8)
    return np.concatenate([axis_bits(z.real), axis_bits(z.imag)], axis=1).reshape(-1)


def profile(model, ds_ns):
    """Normalized tap delays and powers from the 3GPP TDL tables.

    The LOS component listed for TDL-D is treated as an additional tap at zero delay;
    its prescribed Ricean K factor is represented in channel_freq().
    """
    table = {
        "A": ([0,.3819,.4025,.5868,.4610,.5375,.6708,.5750,.7618,1.5375,1.8978,2.2242,2.1718,2.4942,2.5119,3.0582,4.0810,4.4579,4.5695,4.7966,5.0066,5.3043,9.6586], [-13.4,0,-2.2,-4,-6,-8.2,-9.9,-10.5,-7.5,-15.9,-6.6,-16.7,-12.4,-15.2,-10.8,-11.3,-12.7,-16.2,-18.3,-18.9,-16.6,-19.9,-29.7]),
        "B": ([0,.1072,.2155,.2095,.2870,.2986,.3752,.5055,.3681,.3697,.5700,.5283,1.1021,1.2756,1.5474,1.7842,2.0169,2.8294,3.0219,3.6187,4.1067,4.2790,4.7834], [0,-2.2,-4,-3.2,-9.8,-1.2,-3.4,-5.2,-7.6,-3,-8.9,-9,-4.8,-5.7,-7.5,-1.9,-7.6,-12.2,-9.8,-11.4,-14.9,-9.2,-11.3]),
        "C": ([0,.2099,.2219,.2329,.2176,.6366,.6448,.6560,.6584,.7935,.8213,.9336,1.2285,1.3083,2.1704,2.7105,4.2589,4.6003,5.4902,5.6077,6.3065,6.6374,7.0427,8.6523], [-4.4,-1.2,-3.5,-5.2,-2.5,0,-2.2,-3.9,-7.4,-7.1,-10.7,-11.1,-5.1,-6.8,-8.7,-13.2,-13.9,-13.9,-15.8,-17.1,-16,-15.7,-21.6,-22.8]),
        "D": ([0,0,.035,.612,1.363,1.405,1.804,2.596,1.775,4.042,7.937,9.424,9.708,12.525], [-.2,-13.5,-18.8,-21,-22.8,-17.9,-20.1,-21.9,-22.9,-27.8,-23.6,-24.8,-30,-27.7]),
    }
    d, p = table[model]
    delays = np.asarray(d) * ds_ns * 1e-9
    power = 10**(np.asarray(p)/10); power /= power.sum()
    return delays, power


def channel_freq(model="C", ds_ns=100, nfft=NFFT, spacing=SC_SPACING_HZ,
                 speed_kmh=3, time_s=0.0, fc_hz=3.5e9):
    delays, power = profile(model, ds_ns)
    f = np.fft.fftshift(np.fft.fftfreq(nfft, d=1/(nfft*spacing)))
    taps = np.sqrt(power/2) * (RNG.standard_normal(len(power)) + 1j*RNG.standard_normal(len(power)))
    if model == "D":
        # First listed path is the 3GPP LOS component (K1 = 13.3 dB).
        k = 10**(13.3/10)
        taps[0] = np.sqrt(power[0]*k/(k+1)) + np.sqrt(power[0]/(2*(k+1))) * (RNG.standard_normal()+1j*RNG.standard_normal())
    fd=(speed_kmh/3.6)*fc_hz/299792458
    angles=RNG.uniform(0,2*np.pi,len(taps))
    taps*=np.exp(1j*2*np.pi*fd*np.cos(angles)*time_s)
    h = np.exp(-2j*np.pi*f[:, None]*delays[None, :]) @ taps
    h /= np.sqrt(np.mean(np.abs(h)**2))
    return h


def indices():
    active = np.arange(NFFT//2-N_USED//2, NFFT//2+N_USED//2)
    pilots = active[::PILOT_SPACING]
    data = np.setdiff1d(active, pilots)
    return active, pilots, data


def estimate_ls(y, pilots):
    x = np.arange(NFFT)
    return np.interp(x, pilots, y[pilots].real) + 1j*np.interp(x, pilots, y[pilots].imag)


def estimate_lmmse(y, pilots, noise_var, delays, power):
    f = np.fft.fftshift(np.fft.fftfreq(NFFT, d=1/(NFFT*SC_SPACING_HZ)))
    a = np.exp(-2j*np.pi*f[:, None]*delays[None, :])
    cov = (a * power[None, :]) @ a.conj().T
    rpp = cov[np.ix_(pilots, pilots)]
    rkp = cov[:, pilots]
    return rkp @ np.linalg.solve(rpp + noise_var*np.eye(len(pilots)), y[pilots])


def sim_estimation(snr_db, ds_ns=100, speed_kmh=3, mod_order=4, nframes=120):
    active, pilots, data = indices()
    delays, power = profile("C", ds_ns)
    bits_per_sym = int(np.log2(mod_order))
    errors = {"perfect": 0, "LS": 0, "LMMSE": 0}; total = 0
    mse = {"LS": [], "LMMSE": []}
    for _ in range(nframes):
        h = channel_freq("C", ds_ns, speed_kmh=speed_kmh, time_s=_*14/SC_SPACING_HZ)
        bits = RNG.integers(0, 2, len(data)*bits_per_sym, dtype=np.uint8)
        X = np.zeros(NFFT, complex)
        X[data] = qam_mod(bits, mod_order)
        X[pilots] = 1+0j
        noise_var = 10**(-snr_db/10)
        Y = h*X + np.sqrt(noise_var/2)*(RNG.standard_normal(NFFT)+1j*RNG.standard_normal(NFFT))
        Xhat_p = Y[data]/h[data]
        for name, hh in [("LS", estimate_ls(Y, pilots)),
                         ("LMMSE", estimate_lmmse(Y, pilots, noise_var, delays, power))]:
            est = hh[data]
            z = Y[data]*np.conj(est)/(np.abs(est)**2 + 1e-12)
            bhat = qam_demap(z, mod_order)
            errors[name] += int(np.count_nonzero(bhat != bits))
            mse[name].append(float(np.mean(np.abs(hh[active]-h[active])**2)))
        errors["perfect"] += int(np.count_nonzero(qam_demap(Xhat_p, mod_order) != bits))
        total += len(bits)
    return {"snr_db": snr_db, "ds_ns": ds_ns, "speed_kmh": speed_kmh, "mod_order":mod_order,
            "ber_perfect": errors["perfect"]/total, "ber_ls": errors["LS"]/total,
            "ber_lmmse": errors["LMMSE"]/total,
            "mse_ls": float(np.mean(mse["LS"])), "mse_lmmse": float(np.mean(mse["LMMSE"]))}


def plot_estimation():
    rows=[]
    for speed in (3,120):
        for mod_order in (4,16,64):
            for ds in (100, 300):
                for snr in (0, 5, 10, 15, 20, 25):
                    rows.append(sim_estimation(snr, ds_ns=ds, speed_kmh=speed, mod_order=mod_order, nframes=60))
    with open(RES/"estimation_sweep.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    fig, axes=plt.subplots(2,2,figsize=(10,7))
    ax=axes.ravel()
    for ds in (100,300):
        rr=[r for r in rows if r["ds_ns"]==ds and r["mod_order"]==4 and r["speed_kmh"]==3]
        for key,label in [("ber_perfect","Perfect CSI"),("ber_ls","LS"),("ber_lmmse","LMMSE")]:
            ax[0].semilogy([r["snr_db"] for r in rr],[max(r[key],1e-5) for r in rr],"o-",label=f"{label}, {ds} ns")
        ax[2].semilogy([r["snr_db"] for r in rr],[r["mse_ls"] for r in rr],"o--",label=f"LS, {ds} ns")
        ax[2].semilogy([r["snr_db"] for r in rr],[r["mse_lmmse"] for r in rr],"s-",label=f"LMMSE, {ds} ns")
    for order in (4,16,64):
        rr=[r for r in rows if r["ds_ns"]==100 and r["mod_order"]==order and r["speed_kmh"]==3]
        ax[1].semilogy([r["snr_db"] for r in rr],[max(r["ber_lmmse"],1e-5) for r in rr],"o-",label=f"{order}-QAM")
    for speed in (3,120):
        rr=[r for r in rows if r["ds_ns"]==300 and r["mod_order"]==4 and r["speed_kmh"]==speed]
        ax[3].semilogy([r["snr_db"] for r in rr],[max(r["ber_lmmse"],1e-5) for r in rr],"o-",label=f"{speed} km/h")
    ax[0].set(xlabel="SNR (dB)",ylabel="BER",title="BER: perfect CSI, LS, LMMSE")
    ax[1].set(xlabel="SNR (dB)",ylabel="BER",title="Modulation order (100 ns)")
    ax[2].set(xlabel="SNR (dB)",ylabel="Channel MSE",title="Channel-estimation MSE")
    ax[3].set(xlabel="SNR (dB)",ylabel="BER",title="Speed effect, 300 ns, QPSK LMMSE")
    for a in ax: a.grid(True,which="both",alpha=.3); a.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG/"01_ber_mse.png",dpi=180); plt.close(fig)
    return rows


def cp_isi_sweep(nframes=400, snr_db=18):
    """Time-domain test: undersized CP creates inter-symbol interference."""
    active,_,data=indices()
    # Deliberate two-path stress channel: a strong echo arrives after 12 samples.
    # This isolates the CP-length effect from the small tail powers of TDL-C.
    taps=np.zeros(13,complex); taps[0]=1.0; taps[12]=0.8*np.exp(1j*.7)
    taps/=np.sqrt(np.sum(np.abs(taps)**2))
    rows=[]
    for cp in (2,8,16,40):
        blocks=[]; tx_bits=[]
        for _ in range(nframes):
            bits=RNG.integers(0,2,len(data)*2,dtype=np.uint8); X=np.zeros(NFFT,complex)
            X[data]=qam_mod(bits,4)
            x=np.fft.ifft(np.fft.ifftshift(X))*np.sqrt(NFFT)
            prefix=x[-cp:] if cp else x[:0]
            blocks.append(np.r_[prefix,x]); tx_bits.append(bits)
        stream=np.concatenate(blocks); rx=np.convolve(stream,taps)[:len(stream)]
        nv=10**(-snr_db/10)
        rx+=np.sqrt(nv/2)*(RNG.standard_normal(len(rx))+1j*RNG.standard_normal(len(rx)))
        H=np.fft.fftshift(np.fft.fft(taps,NFFT))
        errs=tot=0; cursor=0
        for bits in tx_bits:
            y=rx[cursor+cp:cursor+cp+NFFT]
            Y=np.fft.fftshift(np.fft.fft(y))/np.sqrt(NFFT)
            z=Y[data]/(H[data]+1e-12)
            errs+=int(np.count_nonzero(qam_demap(z,4)!=bits)); tot+=len(bits)
            cursor+=cp+NFFT
        rows.append({"cp_samples":cp,"channel_memory_samples":len(taps)-1,"echo_delay_samples":12,"snr_db":snr_db,"ber":errs/tot})
    with open(RES/"cp_isi.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    fig,ax=plt.subplots(figsize=(5.5,3.6)); ax.semilogy([r["cp_samples"] for r in rows],[max(r["ber"],1e-5) for r in rows],"o-")
    ax.axvline(len(taps)-1,color="r",ls="--",label=f"CP ≥ {len(taps)-1} covers channel memory")
    ax.set(xlabel="Cyclic-prefix length (samples)",ylabel="BER",title="Short-CP ISI error floor"); ax.grid(True,which="both",alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(FIG/"06_cp_isi.png",dpi=180); plt.close(fig)
    return rows


def papr_db(x): return 10*np.log10(np.max(np.abs(x)**2)/(np.mean(np.abs(x)**2)+1e-15))


def plot_papr():
    active,_,data=indices(); vals={"CP-OFDM":[],"DFT-s-OFDM":[]}
    for _ in range(1200):
        s=qam_mod(RNG.integers(0,2,N_USED*2,dtype=np.uint8),4)
        X=np.zeros(NFFT,complex); X[active]=s
        x=np.fft.ifft(np.fft.ifftshift(X))*np.sqrt(NFFT)
        vals["CP-OFDM"].append(papr_db(np.r_[x[-CP:],x]))
        d=np.fft.fft(s)/np.sqrt(N_USED); Y=np.zeros(NFFT,complex); Y[active]=d
        y=np.fft.ifft(np.fft.ifftshift(Y))*np.sqrt(NFFT)
        vals["DFT-s-OFDM"].append(papr_db(np.r_[y[-CP:],y]))
    thresholds=np.arange(2,13,.25)
    fig,ax=plt.subplots(figsize=(6,4))
    for name,v in vals.items(): ax.semilogy(thresholds,[np.mean(np.array(v)>t) for t in thresholds],label=name)
    ax.set(xlabel="PAPR threshold (dB)",ylabel="CCDF = P(PAPR > threshold)",title="PAPR CCDF")
    ax.grid(True,which="both",alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(FIG/"02_papr_ccdf.png",dpi=180); plt.close(fig)
    return {k:float(np.percentile(v,99)) for k,v in vals.items()}


def plot_cfo():
    active,_,data=indices(); snr_db=20
    X=np.zeros(NFFT,complex); bits=RNG.integers(0,2,len(data)*2,dtype=np.uint8); X[data]=qam_mod(bits,4); X[active[::4]]=1
    x=np.fft.ifft(np.fft.ifftshift(X))*np.sqrt(NFFT); cp=np.r_[x[-CP:],x]
    fig,ax=plt.subplots(1,3,figsize=(10,3.4)); rows=[]
    for j,eps in enumerate([0,.05,.1]):
        n=np.arange(len(cp)); r=cp*np.exp(2j*np.pi*eps*n/NFFT)
        r+=np.sqrt(10**(-snr_db/10)/2)*(RNG.standard_normal(len(r))+1j*RNG.standard_normal(len(r)))
        Y=np.fft.fftshift(np.fft.fft(r[CP:CP+NFFT]))/np.sqrt(NFFT)
        ax[j].scatter(Y[data].real,Y[data].imag,s=7,alpha=.45); ax[j].set_title(f"CFO={eps:.2f} Δf")
        ax[j].grid(True,alpha=.3); ax[j].set_aspect("equal",adjustable="datalim")
        rows.append({"cfo_fraction":eps,"constellation_evm":float(np.sqrt(np.mean(np.abs(Y[data]-X[data])**2))),
                     "ber":float(np.mean(qam_demap(Y[data],4)!=bits))})
    fig.suptitle("CFO impact on QPSK constellation, SNR=20 dB"); fig.tight_layout(); fig.savefig(FIG/"03_cfo_constellation.png",dpi=180); plt.close(fig)
    with open(RES/"cfo.csv","w",newline="") as f: w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    return rows


def numerology_ber(mu,speed_kmh,nframes=220,snr_db=20,phase_noise_linewidth_hz=1000):
    """D3 stress simulation: TDL-C 300 ns, residual Doppler CFO and Wiener phase noise."""
    scs=15e3*2**mu; fs=NFFT*scs; cp=max(1,int(round(4.7e-6/(2**mu)*fs)))
    delays,power=profile("C",300); tap_idx=np.rint(delays*fs).astype(int)
    taps=np.zeros(max(tap_idx)+1,complex)
    gains=np.sqrt(power/2)*(RNG.standard_normal(len(power))+1j*RNG.standard_normal(len(power)))
    for i,k in enumerate(tap_idx): taps[k]+=gains[i]
    taps/=np.sqrt(np.sum(np.abs(taps)**2))
    active,pilots,data=indices(); tx_blocks=[]; tx_bits=[]
    for _ in range(nframes):
        b=RNG.integers(0,2,len(data)*2,dtype=np.uint8); X=np.zeros(NFFT,complex); X[data]=qam_mod(b,4); X[pilots]=1
        x=np.fft.ifft(np.fft.ifftshift(X))*np.sqrt(NFFT)
        tx_blocks.append(np.r_[x[-cp:],x]); tx_bits.append(b)
    tx=np.concatenate(tx_blocks); channel_out=np.convolve(tx,taps)[:len(tx)]
    fd=(speed_kmh/3.6)*28e9/299792458
    n=np.arange(len(channel_out)); cfo=np.exp(1j*2*np.pi*fd*n/fs)
    phase=np.cumsum(RNG.normal(0,np.sqrt(2*np.pi*phase_noise_linewidth_hz/fs),len(n)))
    rx=channel_out*cfo*np.exp(1j*phase)
    nv=10**(-snr_db/10); rx+=np.sqrt(nv/2)*(RNG.standard_normal(len(rx))+1j*RNG.standard_normal(len(rx)))
    H=np.fft.fftshift(np.fft.fft(taps,NFFT)); cursor=0; errors=0; total=0
    for bits in tx_bits:
        y=rx[cursor+cp:cursor+cp+NFFT]; Y=np.fft.fftshift(np.fft.fft(y))/np.sqrt(NFFT)
        equalized=Y/(H+1e-12)
        cpe=np.angle(np.mean(equalized[pilots]))
        z=equalized[data]*np.exp(-1j*cpe)
        errors+=np.count_nonzero(qam_demap(z,4)!=bits); total+=len(bits)
        cursor+=cp+NFFT
    return float(errors/total),cp,len(taps)-1


def numerology_study():
    c=299792458; fc=28e9; speed=np.array([3,120])/3.6; tau=300e-9
    results=[]
    for mu in (0,1,2,3):
        scs=15e3*2**mu; t_sym=1/scs; bw_coh=1/(5*tau)
        for v in speed:
            fd=v*fc/c; tc=.423/fd; cp_us=4.7e-6/(2**mu)
            ber,cp_samp,mem=numerology_ber(mu,v*3.6)
            results.append({"mu":mu,"scs_khz":scs/1e3,"speed_kmh":v*3.6,"fd_hz":fd,
                            "coherence_time_ms":tc*1e3,"symbol_time_us":t_sym*1e6,
                            "coherence_bandwidth_khz":bw_coh/1e3,"illustrative_cp_us":cp_us*1e6,
                            "cp_samples":cp_samp,"channel_memory_samples":mem,
                            "phase_noise_linewidth_hz":1000,"snr_db":20,"ber":ber,
                            "symbols_per_coherence_time":tc/t_sym})
    with open(RES/"d3_numerology.csv","w",newline="") as f: w=csv.DictWriter(f,fieldnames=results[0].keys()); w.writeheader(); w.writerows(results)
    fig,ax=plt.subplots(1,3,figsize=(13,3.8))
    for v in (3,120):
        rr=[r for r in results if r["speed_kmh"]==v]
        ax[0].plot([r["scs_khz"] for r in rr],[r["symbols_per_coherence_time"] for r in rr],"o-",label=f"{v} km/h")
    ax[0].set(xlabel="Subcarrier spacing (kHz)",ylabel="Symbols per coherence time",title="Time variation at 28 GHz"); ax[0].legend(); ax[0].grid(True,alpha=.3)
    mus=np.arange(4); ax[1].plot(15*2**mus,[4.7/2**m for m in mus],"s-"); ax[1].axhline(300e-3,color="r",ls="--",label="300 ns delay spread")
    ax[1].set(xlabel="Subcarrier spacing (kHz)",ylabel="CP duration (µs)",title="Normal CP vs delay spread"); ax[1].legend(); ax[1].grid(True,alpha=.3)
    for v in (3,120):
        rr=[r for r in results if r["speed_kmh"]==v]
        ax[2].semilogy([r["scs_khz"] for r in rr],[max(r["ber"],1e-5) for r in rr],"o-",label=f"{v} km/h")
    ax[2].set(xlabel="Subcarrier spacing (kHz)",ylabel="BER",title="D3 stress link, 28 GHz + phase noise"); ax[2].legend(); ax[2].grid(True,which="both",alpha=.3)
    fig.tight_layout(); fig.savefig(FIG/"04_d3_numerology.png",dpi=180); plt.close(fig)
    return results


def main():
    rows=plot_estimation(); papr=plot_papr(); cfo=plot_cfo(); cp=cp_isi_sweep(); d3=numerology_study()
    summary={"seed":20261207,"nfft":NFFT,"active_subcarriers":N_USED,"cp_samples":CP,
             "papr_99th_percentile_db":papr,"d3_low_speed_example":d3[0],
             "d3_high_speed_mu3_example":next(x for x in d3 if x["speed_kmh"]>100 and x["mu"]==3),
             "d3_recommended_scs_at_120_kmh_khz":min((x for x in d3 if x["speed_kmh"]>100),key=lambda x:x["ber"])["scs_khz"],
             "cp_isi":cp,"channel_profile_note":"TDL normalized delays and powers follow 3GPP TR 38.901 tables"}
    (RES/"summary.json").write_text(json.dumps(summary,indent=2))
    print("Baseline results created in results/ and figures/.")
    print(json.dumps(summary,indent=2))

if __name__=="__main__": main()
