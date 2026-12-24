"""Draw figures 2, 4 and 5 from the kernel definition and archived experiment outputs."""
import json
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
root = here.parent
out = (root.parent if (root.parent/"排版源文件").exists() else root) / "插图"
out.mkdir(exist_ok=True)
available = {f.name for f in fm.fontManager.ttflist}
font = next((n for n in ("Microsoft YaHei","Noto Sans CJK SC","Noto Sans SC","SimHei","WenQuanYi Zen Hei") if n in available), "DejaVu Sans")
ink, teal, blue, orange, purple, gray = "#192f42","#0c8178","#4275a0","#c35a32","#7762a3","#586a7d"
mpl.rcParams.update({"pdf.fonttype":42, "font.family":font, "font.size":8.3,"axes.titlesize":9.3,
    "axes.titleweight":"bold","axes.titlecolor":ink,"axes.labelcolor":ink,"text.color":ink,
    "xtick.color":gray,"ytick.color":gray,"axes.edgecolor":"#8fa1af","axes.linewidth":.65,
    "axes.spines.right":False,"axes.spines.top":False,"axes.unicode_minus":False,
    "xtick.major.size":2.5,"ytick.major.size":2.5,"legend.frameon":False,"legend.fontsize":7.65})

def layout(height=2.32):
    fig, axes = plt.subplots(1,2,figsize=(7.1,height))
    fig.subplots_adjust(left=.084,right=.98,bottom=.22,top=.85,wspace=.34)
    for ax in axes:
        ax.grid(axis="y",color="#dce4e9",lw=.6)
        ax.set_axisbelow(True)
        ax.tick_params(pad=3)
    return fig,*axes

def save(fig,name):
    fig.savefig(out/(name+".pdf"),bbox_inches="tight",pad_inches=.05,metadata={"CreationDate":None})
    plt.close(fig)

def fig2():
    f,a,b=layout(2.26)
    for i,L in enumerate((16,24,32,40,50)):
        k=np.arange(7)/L
        a.hlines(4-i,0,k[-1],lw=1.7,color=teal,alpha=.55)
        a.plot(k,[4-i]*7,"o",color=teal,ms=3.9)
        a.text(k[-1]+.014,4-i,f"{k[-1]:.3f}",va="center",fontsize=7.8)
    a.set_yticks(range(5),["L = 50","L = 40","L = 32","L = 24","L = 16"])
    a.set(xlim=(-.004,.474),ylim=(-.5,4.55),xticks=[0,.1,.2,.3,.4],xlabel="频率（周期 / 交互步）")
    a.set_title("（a）不同输入宽度下保留的 7 个频点",pad=7)
    hard=np.fft.irfft(np.arange(26)<7,n=50)
    grid=np.arange(51)/50
    smooth=np.fft.irfft(1/(1+np.exp(12*(grid-.26))),n=100)
    for y,c,m,n in [(hard,orange,"o","原版，50 点"),(smooth,teal,"s","平滑滤波，100 点")]:
        b.plot(np.arange(50),y[:50],color=c,lw=1.35,label=n,marker=m,markevery=[0,49],ms=3.6)
    b.set(xlim=(-1,50),ylim=(-.085,.295),yticks=[-.05,0,.1,.2],xticks=[0,10,20,30,40,49],
          xlabel="位置间隔（交互步）",ylabel="低通滤波权重")
    b.legend(loc="upper center",handlelength=1.55)
    b.set_title("（b）低通滤波权重随位置间隔的变化",pad=7)
    save(f,"图2_频率响应")

def fig4():
    frame=pd.concat([pd.read_csv(here/"paired"/f"width_{d}.csv") for d in ("grocery","ml1m")])
    f,a,b=layout(2.38)
    for code,n,c,m in [("base","原版 SAFA",orange,"o"),("relative","固定截止频率",blue,"s"),("kernel","参考滤波核",teal,"^")]:
        s=frame.query("dataset=='grocery' and method==@code and width>0").groupby("width").flip_pct
        a.errorbar(s.mean().index,s.mean(),yerr=s.std(),marker=m,color=c,capsize=2,ms=4,lw=1.55,label=n)
    a.set(xticks=[16,24,32,40],ylim=(-1.7,35),yticks=[0,10,20,30],xlim=(14,42),xlabel="输入宽度 L",ylabel="首位变化率（%）")
    a.legend(loc="upper right",handlelength=1.45,fontsize=7.3,borderaxespad=.12,labelspacing=.3)
    a.set_title("（a）Grocery 上的首位变化率",pad=7)
    order=["base","both","kernel","plus_nocsl","plus"]
    x=np.arange(len(order))
    for ds,offset,name,c in [("grocery",-.175,"Grocery",teal),("ml1m",.175,"ML-1M",blue)]:
        g=frame.query("dataset==@ds and width==0").groupby("method").replacements
        b.bar(x+offset,g.mean().loc[order],width=.325,color=c,label=name)
        v=np.concatenate([g.get_group(k).values for k in order])
        b.scatter(np.repeat(x+offset,3),v,s=8,facecolor="white",edgecolor=c,lw=.65,zorder=5)
    b.set(xticks=x,xticklabels=["原版\nSAFA","去均值\n与平滑","参考核","SAFA+\n变长 FFT","SAFA+\n固定 FFT"],
          ylabel="前十平均替换数（个）",ylim=(-.1,4.3),yticks=[0,1,2,3])
    b.tick_params(axis="x",labelsize=7.6)
    b.legend(loc="upper center",ncol=2,columnspacing=1,handlelength=1.3)
    b.set_title("（b）按实际长度输入时的前十列表变化",pad=7)
    save(f,"图4_宽度实验")

def fig5():
    f,a,b=layout(2.42)
    df=pd.read_csv(here/"paired/operator_bench.csv").query("regime=='scaling_L_eq_N'")
    for op,n,c,m in [("local_fft","FFT",orange,"o"),("kernel_full","参考核（全部位置）",blue,"s"),("kernel_last_row","参考核（末位）",teal,"^")]:
        u=df[df.op==op].sort_values("N")
        a.plot(u.N,u.gpu_ms,marker=m,ms=4,lw=1.55,color=c,label=n)
    a.set(yscale="log",xlim=(26,540),ylim=(.009,24),xticks=[50,128,256,512],
          xlabel="序列宽度 L = N",ylabel="单次滤波耗时（ms）")
    a.set_yticks([.01,.1,1,10],["0.01","0.1","1","10"])
    a.minorticks_off()
    a.set_title("（a）不同宽度下的滤波耗时",pad=7)
    a.legend(loc="upper left",fontsize=7.35,handlelength=1.4,labelspacing=.2,borderaxespad=.25)
    for code,n,c,ls in [("SAFA","原版 SAFA",orange,"--"),("BSARec_focal","BSARec (Focal)",blue,":"),("SAFAPlus","SAFA+",teal,"-")]:
        best=[]
        for seed in (2024,2025,2026):
            meta=json.loads((root/"results"/"runs"/f"ml1m_{code}_s{seed}.json").read_text(encoding="utf8"))
            y=np.maximum.accumulate([i["dev_NDCG@10"] for i in meta["history"]])
            best.append(np.pad(y,(0,max(0,48-len(y))),mode="edge")[:48])
        b.plot(np.arange(1,49),np.mean(best,axis=0),lw=1.55,ls=ls,color=c,label=n)
    b.set(xlim=(1,48),xticks=[1,10,20,30,40,48],ylim=(.135,.218),yticks=[.14,.16,.18,.20],xlabel="训练轮次",ylabel="最优验证 NDCG@10")
    b.set_title("（b）ML-1M 验证集上的模型表现",pad=7)
    b.legend(loc="lower right",handlelength=1.6)
    save(f,"图5_算子微基准与收敛")

if __name__=="__main__":
    fig2()
    fig4()
    fig5()
    print("Saved plots to",out)
