"""Publication-exportable plots from saved analysis JSON, no model/data loading."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COLORS={'coupled':'#555555','i3d':'#d47a16','openface':'#277fa8','average':'#9b3b78'}


def plot(output):
    result=json.loads((output/'stability.json').read_bytes());curves=json.loads((output/'pr_curves.json').read_bytes())
    seeds=result['seeds'];fig,axes=plt.subplots(1,len(seeds),figsize=(5*len(seeds),4.4),squeeze=False,constrained_layout=True)
    for ax,seed in zip(axes[0],seeds):
        for model,c in curves[str(seed)].items():
            ap=next(r['ap'] for r in result['main'] if r['seed']==seed and r['model']==model)
            ax.step(c['recall'],c['precision'],where='post',color=COLORS[model],label=f'{model}: AP={ap:.3f}',linewidth=1.6)
        for p in (.7,.8):ax.axhline(p,color='#aaaaaa',lw=.6,ls='--')
        ax.axvline(.5,color='#aaaaaa',lw=.6,ls=':');ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='Low-engagement recall',ylabel='Precision',title=f'Seed {seed} | best AP')
        ax.legend(fontsize=8,loc='lower left');ax.grid(alpha=.15)
    for ext in ('png','svg'):fig.savefig(output/f'pr_best.{ext}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,len(seeds),figsize=(5*len(seeds),4),squeeze=False,constrained_layout=True)
    for ax,seed in zip(axes[0],seeds):
        for model,history in result['training_curves'][str(seed)].items():
            ax.plot([r['epoch'] for r in history],[r['ap'] for r in history],label=model,color=COLORS[model],linewidth=1.4)
        ax.set(xlabel='Completed epoch',ylabel='Validation low AP',title=f'Seed {seed} | all epochs');ax.legend(fontsize=8);ax.grid(alpha=.2)
    for ext in ('png','svg'):fig.savefig(output/f'ap_history.{ext}',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();plot(a.output)
