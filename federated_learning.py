# -*- coding: utf-8 -*-
import os, sys, time, pickle, json
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from mpi4py import MPI

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

comm=MPI.COMM_WORLD; rank=comm.Get_rank(); size=comm.Get_size()
if size<3:
    if rank==0: print("Run: mpiexec -n 5 python federated_learning.py",flush=True)
    sys.exit(1)

NC=size-1; ROUNDS=3; LEPOCHS=1; BS=64; LR=0.01; DP=0.001
BASE=os.path.dirname(os.path.abspath(__file__))
RD=os.path.join(BASE,"results"); DD=os.path.join(BASE,"data")
os.makedirs(RD,exist_ok=True); os.makedirs(DD,exist_ok=True)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(
            nn.Conv2d(1,32,3,padding=1),nn.ReLU(),
            nn.Conv2d(32,64,3,padding=1),nn.ReLU(),
            nn.MaxPool2d(2),nn.Dropout(0.25),nn.Flatten(),
            nn.Linear(64*14*14,128),nn.ReLU(),nn.Dropout(0.5),nn.Linear(128,10))
    def forward(self,x): return self.net(x)

def gw(m): return [p.data.cpu().numpy().copy() for p in m.parameters()]
def sw(m,W):
    with torch.no_grad():
        for p,w in zip(m.parameters(),W): p.data.copy_(torch.tensor(w))
def noise(W): return [w+np.random.normal(0,DP,w.shape).astype(w.dtype) for w in W]
def avg(Ws,ns):
    t=sum(ns); a=[np.zeros_like(w) for w in Ws[0]]
    for W,n in zip(Ws,ns):
        for i,w in enumerate(W): a[i]+=w*(n/t)
    return a
def niid(ds,nc,spc=2):
    lb=np.array(ds.targets,dtype=np.int64); idx=np.argsort(lb)
    ns=nc*spc; sz=len(idx)//ns
    sh=[idx[i*sz:(i+1)*sz] for i in range(ns)]; np.random.shuffle(sh)
    return [np.concatenate(sh[c*spc:(c+1)*spc]).tolist() for c in range(nc)]
def train(m,ld,dv):
    m.train(); opt=optim.SGD(m.parameters(),lr=LR,momentum=0.9); cr=nn.CrossEntropyLoss(); ls=0
    for _ in range(LEPOCHS):
        for x,y in ld:
            x,y=x.to(dv),y.to(dv); opt.zero_grad(); l=cr(m(x),y); l.backward(); opt.step(); ls+=l.item()
    return ls/(LEPOCHS*len(ld))
def evl(m,ld,dv):
    m.eval(); c=t=0; ls=0; cr=nn.CrossEntropyLoss()
    with torch.no_grad():
        for x,y in ld:
            x,y=x.to(dv),y.to(dv); o=m(x); ls+=cr(o,y).item(); c+=(o.argmax(1)==y).sum().item(); t+=y.size(0)
    return c/t, ls/len(ld)

TF=transforms.Compose([transforms.ToTensor(),transforms.Normalize((0.1307,),(0.3081,))])

if rank==0:
    print("="*50,flush=True)
    print("  FEDERATED LEARNING via MPI",flush=True)
    print(f"  Clients:{NC} Rounds:{ROUNDS} FedAvg+DP+NonIID",flush=True)
    print("="*50,flush=True)
    dv=torch.device("cpu")
    tds=datasets.MNIST(DD,train=False,download=True,transform=TF)
    tld=DataLoader(tds,batch_size=256)
    gm=CNN().to(dv); gW=gw(gm)
    GA=[]; GL=[]; CA={c:[] for c in range(1,NC+1)}; RT=[]; CS=[]
    for rnd in range(1,ROUNDS+1):
        t0=time.time(); print(f"\n--- Round {rnd}/{ROUNDS} ---",flush=True)
        comm.bcast(gW,root=0)
        Ws=[]; ns=[]
        for c in range(1,NC+1):
            p=comm.recv(source=c,tag=rnd); Ws.append(p["w"]); ns.append(p["n"]); CA[c].append(p["acc"])
            print(f"  Client {c}: acc={p['acc']:.4f} loss={p['loss']:.4f}",flush=True)
        gW=avg(Ws,ns); sw(gm,gW); ga,gl=evl(gm,tld,dv)
        GA.append(ga); GL.append(gl); t1=time.time(); RT.append(t1-t0)
        CS.append(sum(w.nbytes for w in gW)*NC/1024)
        print(f"  >>> Global acc={ga:.4f} loss={gl:.4f} time={t1-t0:.1f}s",flush=True)
    comm.bcast(None,root=0)
    print(f"\n  Done! Best={max(GA):.4f} Round {GA.index(max(GA))+1}",flush=True)
    with open(os.path.join(RD,"metrics.pkl"),"wb") as f:
        pickle.dump({"GA":GA,"GL":GL,"CA":CA,"RT":RT,"CS":CS,"NC":NC,"R":ROUNDS},f)
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt, seaborn as sns
    sns.set_theme(style="whitegrid"); rx=list(range(1,ROUNDS+1)); co=sns.color_palette("tab10",NC)
    # Plot 1
    fig,ax=plt.subplots(1,2,figsize=(12,5)); fig.suptitle("Global Model",fontweight="bold")
    ax[0].plot(rx,[a*100 for a in GA],marker="o",lw=2.5,color="#2196F3"); ax[0].fill_between(rx,[a*100 for a in GA],alpha=0.15,color="#2196F3")
    ax[0].set(xlabel="Round",ylabel="Accuracy (%)",title="Global Accuracy",ylim=(0,100)); ax[0].set_xticks(rx)
    ax[1].plot(rx,GL,marker="s",lw=2.5,color="#F44336"); ax[1].fill_between(rx,GL,alpha=0.15,color="#F44336")
    ax[1].set(xlabel="Round",ylabel="Loss",title="Global Loss"); ax[1].set_xticks(rx)
    plt.tight_layout(); plt.savefig(os.path.join(RD,"01_global.png"),dpi=150); plt.close(); print("  01_global.png",flush=True)
    # Plot 2
    fig,ax=plt.subplots(figsize=(11,5))
    for c in range(1,NC+1): ax.plot(rx,[a*100 for a in CA[c]],marker="o",lw=2,color=co[c-1],label=f"Client {c}")
    ax.plot(rx,[a*100 for a in GA],marker="*",lw=3,ls="--",color="black",label="Global",zorder=5)
    ax.set(xlabel="Round",ylabel="Accuracy (%)",title="Per-Client vs Global",ylim=(0,100)); ax.set_xticks(rx); ax.legend()
    plt.tight_layout(); plt.savefig(os.path.join(RD,"02_clients.png"),dpi=150); plt.close(); print("  02_clients.png",flush=True)
    # Plot 3
    hm=np.array([[CA[c][r]*100 for r in range(ROUNDS)] for c in range(1,NC+1)])
    fig,ax=plt.subplots(figsize=(10,max(3,NC)))
    sns.heatmap(hm,annot=True,fmt=".1f",cmap="YlOrRd",xticklabels=[f"R{r}" for r in rx],yticklabels=[f"Client {c}" for c in range(1,NC+1)],ax=ax,linewidths=0.5)
    ax.set(title="Client Heatmap",xlabel="Round",ylabel="Client"); plt.tight_layout(); plt.savefig(os.path.join(RD,"03_heatmap.png"),dpi=150); plt.close(); print("  03_heatmap.png",flush=True)
    # Plot 4
    fig,ax=plt.subplots(figsize=(9,4)); ax.bar(rx,CS,color=sns.color_palette("Blues_d",ROUNDS),edgecolor="white")
    ax.set(xlabel="Round",ylabel="KB",title="Communication Overhead"); ax.set_xticks(rx)
    plt.tight_layout(); plt.savefig(os.path.join(RD,"04_comm.png"),dpi=150); plt.close(); print("  04_comm.png",flush=True)
    # Plot 5
    fig,ax=plt.subplots(figsize=(9,4)); ax.plot(rx,RT,marker="D",lw=2.5,color="#9C27B0"); ax.fill_between(rx,RT,alpha=0.15,color="#9C27B0")
    ax.axhline(np.mean(RT),color="red",ls="--",label=f"Avg {np.mean(RT):.1f}s"); ax.set(xlabel="Round",ylabel="Seconds",title="Round Duration"); ax.set_xticks(rx); ax.legend()
    plt.tight_layout(); plt.savefig(os.path.join(RD,"05_times.png"),dpi=150); plt.close(); print("  05_times.png",flush=True)
    # Plot 6
    dsv=datasets.MNIST(DD,train=True,download=False,transform=transforms.ToTensor()); sp=niid(dsv,NC); lb=np.array(dsv.targets,dtype=np.int64)
    fig,axes=plt.subplots(1,NC,figsize=(4*NC,4),sharey=True)
    if NC==1: axes=[axes]
    for i,(ax,s) in enumerate(zip(axes,sp)):
        cnt=np.bincount(lb[s],minlength=10); ax.bar(range(10),cnt,color=co[i],edgecolor="white")
        ax.set(title=f"Client {i+1}",xlabel="Digit"); ax.set_xticks(range(10))
        if i==0: ax.set_ylabel("Samples")
    fig.suptitle("Non-IID Distribution",fontweight="bold"); plt.tight_layout(); plt.savefig(os.path.join(RD,"06_dist.png"),dpi=150); plt.close(); print("  06_dist.png",flush=True)
    with open(os.path.join(RD,"metrics.json"),"w",encoding="utf-8") as f:
        json.dump({"GA":GA,"GL":GL,"CA":CA,"RT":RT,"CS":CS,"NC":NC,"R":ROUNDS},f)
    print(f"  All plots saved: {RD}",flush=True)
else:
    dv=torch.device("cpu")
    tds=datasets.MNIST(DD,train=True,download=True,transform=TF)
    sp=niid(tds,NC); mi=sp[rank-1]; ld=DataLoader(Subset(tds,mi),batch_size=BS,shuffle=True)
    m=CNN().to(dv); print(f"  [Client {rank}] Ready - {len(mi)} samples",flush=True)
    for rnd in range(1,ROUNDS+1):
        W=comm.bcast(None,root=0)
        if W is None: break
        sw(m,W); loss=train(m,ld,dv); nw=noise(gw(m)); acc,_=evl(m,ld,dv)
        comm.send({"w":nw,"n":len(mi),"acc":acc,"loss":loss},dest=0,tag=rnd)
        print(f"  [Client {rank}] Round {rnd} - acc={acc:.4f}",flush=True)
