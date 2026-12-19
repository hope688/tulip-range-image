import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from score import load, unproject, iou_voxel, chamfer

parser = argparse.ArgumentParser(description="Side views for a phase-2 prediction")
parser.add_argument("prediction", type=Path)
parser.add_argument("reference", type=Path)
args = parser.parse_args()
out = Path(__file__).resolve().parents[1] / 'output'
out.mkdir(exist_ok=True)
g = load(args.reference)
p = load(args.prediction)
p[(p<2)|(p>80)]=0
inp=np.zeros_like(g);inp[2::4]=g[2::4]
b=np.zeros_like(g);b[3:61]=g[3:61]
clouds=[unproject(inp),unproject(g)]
titles=['(a) Input, 16 rows','(b) Reference, 64 rows']
for s,l in [(0,'(c) Unshifted'),(2,'(d) Registered')]:
 a=np.zeros_like(p);a[3:61]=p[3-s:61-s]
 x,y=map(unproject,[a,b])
 z=[iou_voxel(x,y,w)[0] for w in [.05,.1,.2]]+[float(abs(a-b).sum())/(58*1024),chamfer(x,y)]

 print(s,z)
 clouds.append(x);titles.append(l+f', IoU {z[1]:.3f}')
plt.rcParams.update({'font.family':['Times New Roman','DejaVu Serif'],'font.size':8,'pdf.fonttype':42})

from matplotlib.patches import Rectangle
fig,axs=plt.subplots(3,2,figsize=(3.53,3.14),gridspec_kw={'height_ratios':[1,1,.77]})
fig.subplots_adjust(left=.143,right=.975,bottom=.14,top=.935,hspace=.51,wspace=.16)
for j,ax in enumerate(axs.flat):
 i=j if j<4 else j-2
 x,y,z=clouds[i][:,:3].T;x=-x
 a,b,l,h=(3,20,-3.5,3) if j<4 else (12,18,-2.7,-1.25)
 m=(abs(y)<5)&(x>=a)&(x<=b)&(z>=l)&(z<=h)
 ax.scatter(x[m],z[m],s=.16 if j<4 else .7,linewidths=0,color=['#686868','#334966','#b43a25','#00785d'][i])
 ax.set(xlim=(a,b),ylim=(l,h),xticks=[5,10,15,20] if j<4 else [12,14,16,18],yticks=[-2,0,2] if j<4 else [-2.5,-2,-1.5])
 ax.tick_params(length=2,pad=1,width=.5,labelleft=j%2==0,labelsize=7)
 ax.set_axisbelow(True);ax.grid(color='#dce2e6',lw=.32)
 if j<4:ax.set_title(titles[i],fontsize=7.6,pad=3)
 if j in [2,3]:ax.add_patch(Rectangle((12,-2.7),6,1.45,ec='#28374b',fill=False,lw=.8))
 if j>=4:ax.set_xlabel('$-x$ (m)',labelpad=1)
 if j%2==0:ax.set_ylabel('$z$ (m)',labelpad=1)
 for sp in ax.spines.values():sp.set_linewidth(.55)
fig.savefig(out/'quad.pdf',bbox_inches='tight',pad_inches=.03)
fig.savefig(out/'quad.png',bbox_inches='tight',pad_inches=.03,dpi=180)
