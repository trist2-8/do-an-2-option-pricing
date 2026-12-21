"""Prepare fixed-domain result tables and figures for the 15-30 page report."""
from pathlib import Path
import argparse
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'report_doan2_2026'
SOURCE=ROOT/'results/full'

def number(x,digits=6):return f'{float(x):.{digits}f}'.replace('.','{,}')
def write_table(path,alignment,header,rows):
    bs=chr(92)
    lines=[bs+'begin{tabular}{'+alignment+'}',bs+'toprule',header+bs*2,bs+'midrule']
    lines += [' & '.join(row)+bs*2 for row in rows]
    lines += [bs+'bottomrule',bs+'end{tabular}']
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')

def main():
    global DEST
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-dir',type=Path,default=DEST)
    args=parser.parse_args()
    DEST=args.report_dir.resolve()
    scope_path=DEST/'scope_statistics.json'
    if not scope_path.is_file():scope_path=ROOT/'submission_report/scope_statistics.json'
    tables=DEST/'tables';figures=DEST/'figures'
    tables.mkdir(parents=True,exist_ok=True);figures.mkdir(parents=True,exist_ok=True)
    evaluation=pd.read_csv(SOURCE/'evaluation.csv')
    evaluation=evaluation.loc[evaluation.dataset.eq('in_domain_test')].set_index('method')
    names={'mlp':'MLP','hist_gradient_boosting':'HGB'}
    rows=[]
    for method in ['mlp','hist_gradient_boosting']:
        r=evaluation.loc[method]
        rows.append([names[method],number(r.mae),number(r.rmse),number(r.normalized_rmse)])
    write_table(tables/'res_accuracy.tex','lrrr','Mô hình & MAE & RMSE & RMSE của $C/K$',rows)
    comparison=pd.read_csv(SOURCE/'comparison.csv').set_index('method')
    methods=['black_scholes','mlp','hist_gradient_boosting','crr_1000','mc_plain_100000','mc_antithetic_100000']
    labels={'black_scholes':'Black--Scholes','mlp':'MLP','hist_gradient_boosting':'HGB','crr_1000':'CRR 1.000 bước','mc_plain_100000':'MC thường 100.000','mc_antithetic_100000':'MC đối ngẫu 100.000'}
    rows=[]
    for method in methods:
        r=comparison.loc[method]
        rows.append([labels[method],number(r.mae),number(r.rmse),number(r.microseconds_per_option,2)])
    write_table(tables/'res_comparison.tex','lrrr','Phương pháp & MAE & RMSE & $\\mu$s/hợp đồng',rows)
    d=pd.read_csv(SOURCE/'predictions_in_domain_test.csv')
    lower=np.maximum(d['S']-d['K']*np.exp(-d['r']*d['T']),0)
    bounds={};rows=[]
    for method in ['mlp','hist_gradient_boosting']:
        gap=np.maximum(lower-d[method],0)
        hit=gap>1e-8
        record={'count':int(hit.sum()),'rate':float(hit.mean()),'mean_when_violated':float(gap[hit].mean()),'maximum':float(gap.max()),'upper_count':int((d[method]>d['S']+1e-8).sum())}
        bounds[method]=record
        rows.append([names[method],str(record['count']),number(100*record['rate'],2)+'\\%',number(record['mean_when_violated'],4),number(record['maximum'],4)])
    write_table(tables/'res_bounds.tex','lrrrr','Mô hình & Số vi phạm & Tỷ lệ & Mức thiếu TB & Lớn nhất',rows)

    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(7.0,2.75),layout='constrained')
    ref=d.bs_price.to_numpy();pred=d.mlp.to_numpy();err=pred-ref
    upper=np.ceil(max(ref.max(),pred.max())/10)*10
    axes[0].scatter(ref,pred,s=4,alpha=.27,color='#225b85',edgecolors='none')
    axes[0].plot([0,upper],[0,upper],color='#777777',linewidth=.8,zorder=0)
    axes[0].set(xlabel='Giá chuẩn Black–Scholes',ylabel='Giá dự đoán MLP',xlim=(0,upper),ylim=(min(-.5,float(pred.min())-.15),upper))
    axes[0].set_title('(a) Giá dự đoán và giá chuẩn',fontsize=10)
    axes[1].scatter(ref,err,s=4,alpha=.25,color='#225b85',edgecolors='none')
    axes[1].axhline(0,color='#777777',linewidth=.8,zorder=0)
    axes[1].set(xlabel='Giá chuẩn Black–Scholes',ylabel='Sai lệch dự đoán',xlim=(0,upper))
    axes[1].set_title('(b) Sai lệch theo mức giá chuẩn',fontsize=10)
    for ax in axes:ax.grid(color='#e4e4e4',linewidth=.5,zorder=0)
    fig.savefig(figures/'res_mlp_diagnostics.pdf',bbox_inches='tight')
    fig.savefig(figures/'res_mlp_diagnostics.png',bbox_inches='tight',dpi=180)
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(7,2.65),layout='constrained')
    offsets={'mlp':(7,3),'hist_gradient_boosting':(7,3),'crr_1000':(-7,5),'mc_plain_100000':(7,8),'mc_antithetic_100000':(7,-13)}
    plot_labels={'mlp':'MLP','hist_gradient_boosting':'HGB','crr_1000':'CRR 1.000','mc_plain_100000':'MC 100.000','mc_antithetic_100000':'MC đối ngẫu 100.000'}
    for method in methods[1:]:
        r=comparison.loc[method];dx,dy=offsets[method]
        marker='s' if method.startswith('crr') else '^' if method.startswith('mc') else 'o'
        ax.scatter(r.microseconds_per_option,r.rmse,s=40,marker=marker,color='#225b85' if method=='mlp' else '#666666',zorder=3)
        ax.annotate(plot_labels[method],(r.microseconds_per_option,r.rmse),xytext=(dx,dy),textcoords='offset points',ha='right' if dx<0 else 'left',fontsize=9)
    ax.set(xscale='log',yscale='log',xlabel='Thời gian tính giá (µs/hợp đồng)',ylabel='RMSE (đơn vị giá)',xlim=(1.7,18000),ylim=(.0012,.8))
    ax.grid(which='major',color='#dddddd',linewidth=.6)
    fig.savefig(figures/'res_accuracy_time.pdf',bbox_inches='tight')
    fig.savefig(figures/'res_accuracy_time.png',bbox_inches='tight',dpi=180)
    plt.close(fig)
    files=['evaluation.csv','comparison.csv','training.csv','predictions_in_domain_test.csv']
    manifest={name:hashlib.sha256((SOURCE/name).read_bytes()).hexdigest() for name in files}
    stats={'source_directory':'results/full','source_sha256':manifest,'scope_statistics_sha256':hashlib.sha256(scope_path.read_bytes()).hexdigest(),'test_n':len(d),'benchmark_n':int(comparison.loc['mlp','n']),'benchmark_methods':methods,'mean_bs_price':float(ref.mean()),'mlp_error':{'p95_absolute':float(np.quantile(abs(err),.95)),'maximum_absolute':float(abs(err).max())},'bounds':bounds}
    (DEST/'tables/res_sources.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'test_rows':len(d),'benchmark_methods':len(methods),'tables':3,'figures':2,'mlp_bound_count':bounds['mlp']['count']},ensure_ascii=True))

if __name__=='__main__':main()
