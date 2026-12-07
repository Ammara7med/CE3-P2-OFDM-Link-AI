"""Small 2-D CNN channel estimator for the P2 AI-native receiver track."""
from pathlib import Path
import csv, json
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from run_project import NFFT, N_USED, profile, RNG, qam_mod, qam_demap, SC_SPACING_HZ

ROOT=Path(__file__).resolve().parent; FIG=ROOT/"figures"; RES=ROOT/"results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
torch.manual_seed(20261207); np.random.seed(20261207)
DEVICE="cuda" if torch.cuda.is_available() else "cpu"
PILOTS=np.arange(NFFT//2-N_USED//2,NFFT//2+N_USED//2,4)
ACTIVE=np.arange(NFFT//2-N_USED//2,NFFT//2+N_USED//2)
DATA=np.setdiff1d(ACTIVE,PILOTS)


def channel_grid(model, ds_ns, n_symbols=14):
    delays,power=profile(model,ds_ns)
    f=np.fft.fftshift(np.fft.fftfreq(NFFT,d=1/(NFFT*30e3)))
    taps=np.sqrt(power/2)*(RNG.standard_normal(len(power))+1j*RNG.standard_normal(len(power)))
    if model=="D":
        k=10**(13.3/10)
        taps[0]=np.sqrt(power[0]*k/(k+1))+np.sqrt(power[0]/(2*(k+1)))*(RNG.standard_normal()+1j*RNG.standard_normal())
    speed=120/3.6; fc=3.5e9; fd=speed*fc/299792458; angles=RNG.uniform(0,2*np.pi,len(taps))
    ts=np.arange(n_symbols)*((1/30e3)*1.07)
    grid=np.empty((n_symbols,NFFT),complex)
    for s,t in enumerate(ts):
        hs=taps*np.exp(1j*2*np.pi*fd*np.cos(angles)*t)
        grid[s]=np.exp(-2j*np.pi*f[:,None]*delays[None,:])@hs
    grid/=np.sqrt(np.mean(np.abs(grid)**2)+1e-12)
    return grid


def make_example(model,ds_ns):
    h=channel_grid(model,ds_ns)
    snr_db=20; noise_var=10**(-snr_db/10)
    bits=RNG.integers(0,2,(h.shape[0],len(DATA)*2),dtype=np.uint8)
    X=np.zeros_like(h); X[:,DATA]=np.stack([qam_mod(row,4) for row in bits]); X[:,PILOTS]=1
    noise=np.sqrt(noise_var/2)*(RNG.standard_normal(h.shape)+1j*RNG.standard_normal(h.shape))
    y=h*X+noise
    x=np.arange(NFFT)
    ls=np.empty_like(y)
    for s in range(y.shape[0]):
        ls[s]=np.interp(x,PILOTS,y[s,PILOTS].real)+1j*np.interp(x,PILOTS,y[s,PILOTS].imag)
    mask=np.zeros(NFFT); mask[PILOTS]=1
    inp=np.stack([ls.real,ls.imag,np.tile(mask,(h.shape[0],1))],axis=0).astype(np.float32)
    target=np.stack([h.real,h.imag],axis=0).astype(np.float32)
    return inp,target,ls,h,y,X,bits


def lmmse_grid(y,profile_name,ds_ns,noise_var=0.01):
    delays,power=profile(profile_name,ds_ns)
    f=np.fft.fftshift(np.fft.fftfreq(NFFT,d=1/(NFFT*SC_SPACING_HZ)))
    a=np.exp(-2j*np.pi*f[:,None]*delays[None,:])
    cov=(a*power[None,:])@a.conj().T
    rpp=cov[np.ix_(PILOTS,PILOTS)]; rkp=cov[:,PILOTS]
    out=np.empty_like(y)
    for s in range(y.shape[0]):
        out[s]=rkp@np.linalg.solve(rpp+noise_var*np.eye(len(PILOTS)),y[s,PILOTS])
    return out


class ChannelCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(3,32,3,padding=1),nn.ReLU(),
             nn.Conv2d(32,32,3,padding=1),nn.ReLU(),
             nn.Conv2d(32,32,3,padding=1),nn.ReLU(),
             nn.Conv2d(32,2,1))
    def forward(self,x): return self.net(x)


def main():
    train=[]
    for profile_name in ("A","C"):
        for ds in (100,300):
            for _ in range(250): train.append(make_example(profile_name,ds)[:2])
    xin=torch.tensor(np.stack([x for x,_ in train]),device=DEVICE)
    yin=torch.tensor(np.stack([y for _,y in train]),device=DEVICE)
    xin=torch.nan_to_num(xin); yin=torch.nan_to_num(yin)
    loader=DataLoader(TensorDataset(xin,yin),batch_size=32,shuffle=True)
    model=ChannelCNN().to(DEVICE); opt=torch.optim.Adam(model.parameters(),lr=1e-3); lossfn=nn.MSELoss()
    history=[]
    for epoch in range(12):
        model.train(); losses=[]
        for xb,yb in loader:
            opt.zero_grad(); pred=model(xb); loss=lossfn(pred,yb); loss.backward(); opt.step(); losses.append(loss.item())
        history.append(float(np.mean(losses)))
    model.eval(); rows=[]
    with torch.no_grad():
        for profile_name in ("B","D"):
            for ds in (100,300):
                for _ in range(80):
                    x,y,ls,h,rx,X,bits=make_example(profile_name,ds)
                    pred=model(torch.tensor(x[None],device=DEVICE)).cpu().numpy()[0]
                    hcnn=pred[0]+1j*pred[1]
                    hlmmse=lmmse_grid(rx,profile_name,ds)
                    mse_cnn=float(np.mean(np.abs(hcnn-h)**2)); mse_ls=float(np.mean(np.abs(ls-h)**2)); mse_mmse=float(np.mean(np.abs(hlmmse-h)**2))
                    def ber(est):
                        z=rx[:,DATA]*np.conj(est[:,DATA])/(np.abs(est[:,DATA])**2+1e-12)
                        return float(np.mean(np.stack([qam_demap(row,4) for row in z])!=bits))
                    rows.append({"test_profile":profile_name,"delay_spread_ns":ds,"mse_cnn":mse_cnn,"mse_ls_interp":mse_ls,"mse_lmmse":mse_mmse,
                                 "ber_cnn":ber(np.tile(hcnn,(1,1))),"ber_ls":ber(ls),"ber_lmmse":ber(hlmmse)})
    with open(RES/"ai_generalization.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    summary={"network":"3-layer 2D CNN, 3 input channels -> 2 output channels","parameters":sum(p.numel() for p in model.parameters()),
             "train_profiles":["TDL-A","TDL-C"],"test_profiles":["TDL-B","TDL-D"],"epochs":12,
             "train_count":len(train),"test_count":len(rows),"device":DEVICE,
             "mean_mse_cnn":float(np.mean([r["mse_cnn"] for r in rows])),"mean_mse_ls":float(np.mean([r["mse_ls_interp"] for r in rows])),
             "mean_mse_lmmse":float(np.mean([r["mse_lmmse"] for r in rows])),
             "mean_ber_cnn":float(np.mean([r["ber_cnn"] for r in rows])),"mean_ber_ls":float(np.mean([r["ber_ls"] for r in rows])),
             "mean_ber_lmmse":float(np.mean([r["ber_lmmse"] for r in rows])),
             "training_loss_last":history[-1]}
    (RES/"ai_summary.json").write_text(json.dumps(summary,indent=2))
    fig,ax=plt.subplots(1,2,figsize=(9,3.5)); ax[0].plot(np.arange(1,len(history)+1),history,"o-")
    ax[0].set(xlabel="Epoch",ylabel="MSE loss",title="CNN training loss"); ax[0].grid(True,alpha=.3)
    means=[np.mean([r[k] for r in rows]) for k in ("mse_ls_interp","mse_lmmse","mse_cnn")]
    ax[1].bar([0,1,2],means,tick_label=["LS","LMMSE","CNN"])
    ax[1].set(ylabel="Mean channel MSE",title="Held-out TDL-B/D windows"); ax[1].grid(axis="y",alpha=.3)
    fig.tight_layout(); fig.savefig(FIG/"05_ai_estimator.png",dpi=180); plt.close(fig)
    print(json.dumps(summary,indent=2))

if __name__=="__main__": main()
