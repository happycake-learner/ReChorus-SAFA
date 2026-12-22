"""Generate vector plots directly from frequency equations and paired recommendations."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import font_manager as fm
import numpy as np
import pandas as pd
here=Path(__file__).resolve().parent
root=here.parent
out=(root.parent if (root.parent/'排版源文件').exists() else root)/'插图'
out.mkdir(exist_ok=True)
font=next((n for n in ('Microsoft YaHei','Noto Sans CJK SC','SimHei','WenQuanYi Zen Hei') if any(f.name==n for f in fm.fontManager.ttflist)), 'DejaVu Sans')
ink='#192f42';green='#0c8178';blue='#4275a0';orange='#c35a32';purple='#815199';gray='#586a7d'
mpl.rcParams.update({'pdf.fonttype':42,'font.family':font,'font.size':8.3,'axes.titlesize':9.3,'axes.titleweight':'bold','axes.titlecolor':ink,'axes.labelcolor':ink,'text.color':ink,'xtick.color':gray,'ytick.color':gray,'axes.edgecolor':'#8fa1af','axes.linewidth':.65,'axes.spines.right':False,'axes.spines.top':False,'axes.unicode_minus':False,'xtick.major.size':2.5,'ytick.major.size':2.5,'legend.frameon':False,'legend.fontsize':7.7})
def layout(height=2.3):
    f,aa=plt.subplots(1,2,figsize=(7.1,height))
    f.subplots_adjust(left=.083,right=.981,bottom=.215,top=.855,wspace=.32)
    for ax in aa:
        ax.grid(axis='y',color='#dce4e9',lw=.6);ax.set_axisbelow(True)
    return f,*aa
def save(f,n):
    f.savefig(out/(n+'.pdf'),bbox_inches='tight',pad_inches=.045)
    plt.close(f)
f,a,b=layout(2.15)
for i,L in enumerate((16,24,32,40,50)):
    k=np.arange(7)/L
    a.hlines(4-i,0,k[-1],lw=2,color=green,alpha=.55)
    a.plot(k,[4-i]*7,'o',color=green,ms=4)
    a.text(k[-1]+.012,4-i,f'{k[-1]:.3f}',va='center',fontsize=7.7)
a.set_yticks(range(5),['L = 50','L = 40','L = 32','L = 24','L = 16'])
a.set(xlim=(-.003,.475),ylim=(-.5,4.6),xticks=[0,.1,.2,.3,.4],xlabel='频率（周期 / 交互步）')
a.set_title('（a）同样保留 7 个频点，频带随宽度改变',pad=7)
for L,c,s in [(16,orange,'o'),(50,blue,'s')]:
    mask=np.zeros(L//2+1);mask[:7]=1
    b.plot(range(11),np.fft.irfft(mask,n=L)[:11],marker=s,lw=1.55,color=c,label='L = '+str(L),ms=3.4)
b.set(xlim=(-.3,10.3),ylim=(-.23,.94),xticks=np.arange(0,11,2),xlabel='位置间隔（交互步）',ylabel='低通滤波权重')
b.axhline(0,color='#8fa1af',lw=.7);b.legend(loc='upper right',ncol=2,handlelength=1.4,columnspacing=.9)
b.set_title('（b）同一位置上的权重由 0.8125 降至 0.26',pad=7)
save(f,'图2_频率响应')


frame = pd.concat([pd.read_csv(here/'paired'/('width_'+d+'.csv')) for d in ['grocery','ml1m']])
f,a,b=layout(2.35)
for label,name,color,marker in [('base','固定频点',orange,'o'),('relative','相对截止',blue,'s'),('both','去均值与平滑',green,'^')]:
    sub=frame[(frame.dataset=='grocery')&(frame.method==label)&(frame.width>0)].groupby('width').flip_pct
    a.errorbar(sub.mean().index,sub.mean(),yerr=sub.std(),marker=marker,ms=4,lw=1.65,color=color,capsize=2,label=name)
a.set(xticks=[16,24,32,40],ylim=(-1.4,35),yticks=[0,10,20,30],xlim=(14,42),xlabel='输入宽度 L（与本方法宽度 50 比较）',ylabel='首位变化率（%）')
a.legend(loc='upper right',handlelength=1.4,fontsize=7.5)
a.set_title('（a）Grocery 不同补零宽度下的首位变化',pad=7)
order=['base','relative','both','kernel']
top=0
for key,c,n,offset in [('grocery',green,'Grocery',-.175),('ml1m',blue,'ML-1M',.175)]:
    x=np.arange(len(order))+offset
    m=frame[(frame.dataset==key)&(frame.width==0)].groupby('method').vs_base_replacements
    vals=m.mean().loc[order].values
    b.bar(x,vals,width=.33,color=c,label=n)
    dots=np.concatenate([m.get_group(k).values for k in order])
    top=max(top,dots.max())
    b.scatter(np.repeat(x,3),dots,s=8,facecolor='white',edgecolor=c,lw=.75,zorder=5)
b.set(xticks=np.arange(4),xticklabels=['固定频点','相对截止','去均值与平滑','参考核'],ylabel='前十平均替换数（件）',xlabel='按实际长度输入（与原版 SAFA 宽度 50 比较）',ylim=(-.035*top,1.24*top))
b.tick_params(axis='x',labelsize=7.65)
b.legend(loc='upper right',handlelength=1.2,ncol=2,columnspacing=.9)
b.set_title('（b）不同滤波方法对前十集合的影响',pad=7)
save(f,'图4_宽度实验')
