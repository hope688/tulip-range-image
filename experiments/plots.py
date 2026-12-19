"""Regenerate the graphical abstract and figures 2, 4 and 5 from aggregate results."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
data = root / 'results/e21-e30'
out = root / 'output'
out.mkdir(exist_ok=True)
audit = pd.read_csv(data/'audit.csv').set_index(['E','condition']).sort_index()


def overlap(e, k, s, p=''):
    return audit.loc[(e, f'{k}/{p}{s}'), 'iou10']


plt.rcParams.update({'font.size':8,'font.family':['Arial', 'DejaVu Sans'],'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
models={24:'TULIP',25:'ILN'}
def save(name):
 plt.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.035)
 plt.close()
fig,axs=plt.subplots(1,2,figsize=(3.4,1.26),sharey=True)
for ax,(e,title) in zip(axs,models.items()):
 for matched,c,m in [(False,'#aa451c','s--'),(True,'#006b76','o-')]:
  ax.plot(range(4),[overlap(e,k,k if matched else 0) for k in range(4)],m,color=c,ms=4,label='Matched' if matched else 'Unshifted')
 ax.set(xticks=range(4),ylim=(0,.3),xlabel='Row offset $k$',title=title)
 ax.grid(axis='y',alpha=.22)
axs[0].set_ylabel('IoU (10 cm)')
axs[1].legend(loc='upper center',bbox_to_anchor=(-.14,1.62),ncol=2,frameon=False)
save('abstract')
fig,axs=plt.subplots(1,3,figsize=(7,1.58),layout='constrained')
for ax,(e,p,title) in zip(axs,[(24,'','(a) TULIP, 58 rows'),(25,'','(b) ILN, 58 rows'),(25,'inner','(c) ILN, 52 rows')]):
 z=np.array([[overlap(e,k,s,p) for s in range(-3,4)] for k in range(4)])
 ax.imshow(z,vmin=0,vmax=.27,cmap='Blues',aspect='auto')
 ax.set(xticks=range(7),xticklabels=range(-3,4),yticks=range(4),title=title,xlabel='Output shift $s$',ylabel='Offset $k$')
 for (i,j),u in np.ndenumerate(z):ax.text(j,i,('%.2f'%u)[1:],ha='center',va='center',color='white' if u>.15 else 'black',fontsize=7.5,weight='bold' if j==i+3 else 'normal')
save('sweep')
z=pd.read_csv(data/'bands.csv')
a=z.query('k>0 and s==0').set_index(['model','seq','k','lo'])
b=z.query('k>0 and s==k').set_index(['model','seq','k','lo'])
d=(a-b).sort_index()
assert (d.hit<0).sum()==48 and (d.nn>0).sum()==46

plt.rcParams.update({'font.size':8,'font.family':['Times New Roman', 'DejaVu Serif'],'pdf.fonttype':42})
fig,axs=plt.subplots(2,2,figsize=(3.5,2.82),sharex=True,sharey=True)
for ax,(m,q) in zip(axs.flat,[('TULIP','ref'),('TULIP','seq00'),('ILN','ref'),('ILN','seq00')]):
 ax.axhline(0,color='0.35',lw=.6)
 for k,c,marker in zip([1,2,3],['#b24212','#086873','#393276'],['o','s','^']):
  ax.plot(range(4),100*d.nn.loc[m,q,k].sort_index(),marker=marker,color=c,ms=3,lw=1,label=f'$k={k}$')
 ax.set(xticks=range(4),xticklabels=['0–10','10–20','20–40','≥40'],yticks=[-10,0,10,20,30],ylim=(-12,32),xlim=(-.27,3.27))
 ax.tick_params(length=2,pad=2);ax.grid(axis='y',lw=.3,alpha=.3)
 ax.set_title(m+' / '+('08' if q=='ref' else '00'),pad=2,fontsize=8.5)
fig.subplots_adjust(left=.17,top=.83,bottom=.175,hspace=.35,wspace=.13)
fig.text(.02,.51,'Mean distance reduction (cm)',rotation=90,va='center')
fig.text(.56,.025,'Reference range (m)',ha='center')
fig.legend(*axs[0,0].get_legend_handles_labels(),ncol=3,loc='upper center',frameon=False)
fig.savefig(out/'range28.pdf',bbox_inches='tight',pad_inches=.03)
plt.close()
b=pd.read_csv(data/'blocks.csv')
names=['NSH first','NSH last','KITTI bins']
plt.rcParams.update({'font.family':['Times New Roman', 'DejaVu Serif'],'pdf.fonttype':42,'font.size':8})
fig,axs=plt.subplots(1,3,figsize=(3.51,1.76),sharey=True)
fig.subplots_adjust(left=.14,right=.99,bottom=.27,top=.70,wspace=.13)
for ax,n,z in zip(axs,names,['early','late','kitti']):
 g=b[b.seq==z]
 ax.axhline(0,color='.25',lw=.7)
 for c,m,col,label in [('#006a73','o','edge-linear','Gated minus Linear'),('#af4218','s','edge-plane','Gated minus Plane')]:
  ax.plot(g.block+1,g[col]*100,marker=m,ms=2.3,lw=.85,color=c,label=label)
 ax.set(xticks=[1,4,7,10],yticks=[-2,0,4,8,12,16],ylim=(-2.6,16),xlim=(.5,10.5))
 ax.grid(axis='y',lw=.32,alpha=.4);ax.set_title(n,pad=2,fontsize=8.2)
 ax.tick_params(length=2,pad=1.5)
axs[0].set_ylabel('Gain (percentage points)',labelpad=1)
fig.text(.56,.035,'Consecutive 20-scan block',ha='center')
fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False,columnspacing=1,handletextpad=.4)
fig.savefig(out/'gain.pdf',bbox_inches='tight',pad_inches=.025)
