
import os, sys, json, hashlib, tempfile, subprocess, argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd
import scipy
from scipy.special import ndtr
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import partial3 as p3
import partial4 as p4
C=['#0072B2','#D55E00','#009E73','#CC79A7']
plt.rcParams.update({'font.size':10,'axes.titlesize':11,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.22,'axes.axisbelow':True,'legend.frameon':False,'pdf.fonttype':42,'svg.fonttype':'none','savefig.dpi':300})
BASE=['TableI_sim_exact.csv','Figure3_data.csv','Figure4_phys_raw_forward.csv','Figure4_phys_calibrated_data.csv']
ARCH=ROOT/'data/archive'

def save(fig,name):
    for ext in ('png','pdf','svg'):fig.savefig(FIGS/f'{name}.{ext}',bbox_inches='tight',pad_inches=.12)
    plt.close(fig)

def table(d,name):
    pd.DataFrame(d).to_csv(RESULTS/f'{name}.csv',index=False,float_format='%.15g')

def compare(a,b):
    if list(a.columns)!=list(b.columns) or a.shape!=b.shape:
        raise ValueError('Regression table schema or shape differs')
    errs=[]
    for k in a:
        if pd.api.types.is_numeric_dtype(a[k]):
            np.testing.assert_allclose(a[k],b[k],rtol=1e-10,atol=1e-10);errs.append(float(np.max(abs(a[k]-b[k]))))
        elif not a[k].equals(b[k]):raise ValueError(f'Regression labels differ: {k}')
    return max(errs,default=0.)

def regress():
    checks=[]
    with tempfile.TemporaryDirectory() as tmp:
        for s in ('partial3.py','partial4.py'):
            r=subprocess.run([sys.executable,str(ROOT/'src'/s)],cwd=tmp,env={**os.environ,'MPLBACKEND':'Agg','PYTHONDONTWRITEBYTECODE':'1'},capture_output=True,text=True,check=True)
            (RESULTS/f'{s}.log').write_text(r.stdout+'\n'+r.stderr,encoding='utf-8')
        for n in BASE:checks.append({'file':n,'max_abs_error':compare(pd.read_csv(ARCH/n),pd.read_csv(Path(tmp)/n)),'status':'PASS'})
    table(checks,'regression');return checks

def signal(i,fs=None,noise=None):
    row=p3.TEST_META.iloc[i];p=p3.PARAMS[row.Test];fs=p3.FS if fs is None else fs
    return p3.simulate_pd_signal(fs,p3.T,p['num_pulses'],row.frequency_kHz,p['noise_std'] if noise is None else noise,p['tau_us']*1e-6,p['amp_jitter'],p3.SEED_BASE+1000*i,p['time_mode'],p['time_jitter_us']*1e-6)

def spectrum(u,fs):
    # One-sided rectangular-window periodogram. Integral equals mean square.
    u=np.asarray(u,dtype=float);n=len(u)
    if u.ndim!=1 or n<2 or fs<=0 or not np.all(np.isfinite(u)):
        raise ValueError('Spectrum requires a finite 1-D signal, at least two samples and positive fs')
    f=np.fft.rfftfreq(n,1/fs);psd=abs(np.fft.rfft(u))**2/(fs*n);psd[1:-1 if n%2==0 else None]*=2
    df=fs/n; ms=np.mean(u*u);err=abs(psd.sum()*df-ms);assert np.isclose(psd.sum()*df,ms,rtol=1e-12,atol=1e-12)
    band=(f>=20000)&(f<=120000);w=psd[band];fb=f[band]
    if not len(w) or w.sum()<=0:raise ValueError('Spectrum has no energy in the analysis band')
    cent=np.sum(fb*w)/sum(w)
    return f,psd,dict(dominant_frequency_kHz=f[1+np.argmax(psd[1:])]/1e3,band_peak_kHz=fb[np.argmax(w)]/1e3,band_centroid_kHz=cent/1e3,band_rms_bandwidth_kHz=np.sqrt(np.sum((fb-cent)**2*w)/sum(w))/1e3,mean_square_mV2=ms,rms_mV=np.sqrt(ms),fft_bin_Hz=df,parseval_abs_error_mV2=err)

def signals():
    rows=[];raw=[];spectra=[];events=[];conv=[]
    figfft,axs=plt.subplots(2,2,figsize=(7.5,5.2),sharex=True)
    for i,row in p3.TEST_META.iterrows():
        name=row.Test;p=p3.PARAMS[name];tau=p['tau_us']*1e-6;sig,ts=signal(i);u=sig*p3.UNIT_MV;t=np.arange(len(u))/p3.FS
        mav,cv=p3.extract_mean_variance(sig,ts,p3.FS,tau);half=int(3*tau*p3.FS);ix=[]
        for k,tp in enumerate(ts):
            j=int(tp*p3.FS);lo=max(0,j-half);hi=min(len(u),j+half);a=lo+int(np.argmax(abs(u[lo:hi])));ix.append(a)
            events.append(dict(test=name,iteration_order=k,wave_packet_center_s=tp,selected_peak_index=a,window_peak_mV=abs(u[a])))
        gaps=np.diff(np.sort(ts));rows.append(dict(test=name,preset_ultrasonic_mV=row.ultrasonic,nominal_frequency_kHz=row.frequency_kHz,mean_absolute_amplitude_mV=mav,window_peak_cv_pct=cv,window_peak_variance_mV2_ddof0=np.var(abs(u[ix])),absolute_waveform_peak_mV=max(abs(u)),duplicate_peak_indices=len(ix)-len(set(ix)),min_gap_us=min(gaps)*1e6,adjacent_window_overlaps=int(sum(gaps<6*tau))))
        raw.append([name,row.ultrasonic,row.frequency_kHz,cv,mav]);f,psd,s=spectrum(u,p3.FS);s.update(test=name,nominal_frequency_kHz=row.frequency_kHz,band_peak_minus_nominal_kHz=s['band_peak_kHz']-row.frequency_kHz);spectra.append(s)
        table(dict(time_s=t,signal_mV=u),f'signal_{i+1}');table(dict(frequency_Hz=f,PSD_mV2_per_Hz=psd),f'fft_{i+1}')
        fig,ax=plt.subplots(figsize=(6.4,2.6));ax.plot(t*1e3,u,color=C[0],lw=.65);ax.set(xlabel='Time (ms)',ylabel='Simulated voltage (mV)',title=f'{name} | full observation window');save(fig,f'waveform_{i+1}')
        tp=ts[0];mask=abs(t-tp)<=4*tau;fig,ax=plt.subplots(figsize=(5.2,2.7));ax.plot((t[mask]-tp)*1e6,u[mask],color=C[0],lw=1);ax.axvline(0,color='.45',ls='--',lw=.8);ax.set(xlabel='Relative time (µs)',ylabel='Simulated voltage (mV)',title=f'{name} | first generated event window');save(fig,f'pulse_{i+1}')
        ax=axs.flat[i];m=f<=150e3;ax.plot(f[m]/1e3,10*np.log10(np.maximum(psd[m],1e-30)),color=C[0],lw=.7);ax.axvline(row.frequency_kHz,color=C[1],ls='--',lw=1,label='Nominal frequency');ax.set_title(name)
        if i==0:ax.legend(fontsize=8)
        for fs in (250000,500000,1000000,2000000,5000000,10000000):
            clean,tss=signal(i,fs,0.);assert np.array_equal(tss,ts);uu=clean*p3.UNIT_MV;_,_,sp=spectrum(uu,fs);conv.append(dict(test=name,fs_Hz=fs,MAV_mV=np.mean(abs(uu)),RMS_mV=sp['rms_mV'],peak_mV=max(abs(uu)),band_peak_kHz=sp['band_peak_kHz']))
    figfft.supxlabel('Frequency (kHz)');figfft.supylabel('PSD (dB re 1 mV²/Hz)');figfft.tight_layout();save(figfft,'fft_spectra')
    table(rows,'signal_features');table(events,'event_windows');table(spectra,'spectral_features');df=pd.DataFrame(rows)
    raw=pd.DataFrame(raw,columns=['Test','ultrasonic','frequency_kHz','variance','mean_value']);fmt=raw.copy();fmt['variance']=fmt.variance.round(2);fmt['mean_value']=fmt.mean_value.round(0).astype(int);compare(fmt,pd.read_csv(ARCH/BASE[0]))
    fig,axs=plt.subplots(1,2,figsize=(7,2.8));axs[0].bar(df.test,df.mean_absolute_amplitude_mV,color=C[0]);axs[0].set_ylabel('Mean absolute amplitude (mV)');axs[1].bar(df.test,df.window_peak_cv_pct,color=C[2]);axs[1].set_ylabel('Window-peak CV (%)');fig.tight_layout();save(fig,'figure3_unmapped_features')
    d=pd.DataFrame(conv);fig,axs=plt.subplots(1,3,figsize=(9,3),sharex=True)
    for j,k in enumerate(('MAV_mV','RMS_mV','peak_mV')):
        ref=d.groupby('test')[k].transform('last');d[k+'_relative_error']=abs(d[k]-ref)/abs(ref)
        for i,(name,g) in enumerate(d.groupby('test')):axs[j].loglog(g.fs_Hz/1e6,np.maximum(g[k+'_relative_error'],1e-14),'o-',ms=3,label=name,color=C[i])
        axs[j].set(title=k.replace('_mV',''),xlabel='Sampling rate (MHz)')
    axs[0].set_ylabel('Relative difference vs 10 MHz');axs[-1].legend(fontsize=8);fig.tight_layout();save(fig,'sampling_convergence');table(d,'sampling_convergence');return raw

def logistic():
    x=p3.logistic_sequence(n=1001000,burn=1000);F=lambda z:2/np.pi*np.arcsin(np.sqrt(z));rows=[]
    for n in (1000,10000,100000,1000000):
        a=x[:n];s=np.sort(a);y=F(s);j=np.arange(1,n+1);rows.append(dict(N=n,mean=a.mean(),variance_ddof0=a.var(),cdf_max_distance=max(np.max(j/n-y),np.max(y-(j-1)/n)),endpoint_count=sum((a==0)|(a==1))))
    d=pd.DataFrame(rows);table(d,'logistic_convergence');e=np.linspace(0,1,81);emp=np.histogram(x,e)[0]/len(x)/np.diff(e);theory=np.diff(F(e))/np.diff(e);table(dict(left=e[:-1],right=e[1:],empirical_bin_density=emp,theoretical_bin_average=theory),'logistic_density')
    fig,ax=plt.subplots(figsize=(5.6,3.4));ax.stairs(emp,e,fill=True,color=C[0],alpha=.4,label='Empirical (N = 1,000,000)');ax.stairs(theory,e,color=C[1],lw=1.5,label='Theoretical bin average');ax.set(xlabel='Logistic state x',ylabel='Probability density',xlim=(0,1));ax.legend(fontsize=9);save(fig,'logistic_density')
    fig,ax=plt.subplots(figsize=(5.3,3.3));ax.loglog(d.N,d.cdf_max_distance,'o-',color=C[0]);ax.set(xlabel='Orbit length N',ylabel='Maximum empirical CDF distance');save(fig,'logistic_convergence')

# Quadrature benchmark for the clipped Gaussian observation mean.
def analytic_means(E,m):
    p=p4.MEDIUM_PARAMS[m];base=10*max(0,E-p['E0'])**p['gamma'];s=p['sigma_mult'];z,w=np.polynomial.hermite.hermgauss(64);q=base*np.exp(np.sqrt(2)*s*z)
    def clipped(v):
        r=v/.15;return v*ndtr(r)+.15*np.exp(-r*r/2)/np.sqrt(2*np.pi)
    obs=np.sum(w*clipped(q))/np.sqrt(np.pi)
    if m=='Liquid insulation':
        a,b=np.polynomial.legendre.leggauss(32);obs=.94*obs+.06*np.sum(w[:,None]*b[None,:]*clipped(q[:,None]*(2+.2*a[None,:])))/(2*np.sqrt(np.pi))
    return base*np.exp(s*s/2)*(1.06 if m=='Liquid insulation' else 1),obs

def insulation():
    samples={};rows=[];conv=[];ns=[100,500,1000,2000,4000,8000,16000,32000,64000];reps=24
    for mi,m in enumerate(p4.MEDIUM_LIST):
        for li,l in enumerate(p4.LEVELS):
            E=p4.strength_to_enorm(l);r=p4.get_rng_for_bar(m,l);x=np.array([p4.single_discharge_value(E,m,r) for _ in range(p4.N_SAMPLES)]);samples[m,l]=x;latent,expected=analytic_means(E,m);sd=x.std(ddof=1);se=sd/np.sqrt(len(x));q=np.quantile(x,[.025,.25,.5,.75,.975]);rows.append(dict(medium=m,level=l,E_norm=E,N=len(x),mean_observed_au=x.mean(),variance_ddof1_au2=sd**2,sd_au=sd,SE_mean_au=se,CI95_mean_low_au=x.mean()-1.96*se,CI95_mean_high_au=x.mean()+1.96*se,q025=q[0],q25=q[1],median=q[2],q75=q[3],q975=q[4],zero_mass=np.mean(x==0),analytic_latent_mean_au=latent,quadrature_observed_mean_au=expected))
            # Independent supplementary streams, same probability law, not same draws as archive.
            v=[];s=[];p=p4.MEDIUM_PARAMS[m]
            for rep in range(reps):
                r=np.random.default_rng(np.random.SeedSequence([2026,mi,li,rep]));N=ns[-1];mult=np.exp(r.normal(0,p['sigma_mult'],N))
                if m=='Liquid insulation':mult*=np.where(r.random(N)<.06,r.uniform(1.8,2.2,N),1)
                a=np.maximum(0,10*max(0,E-p['E0'])**p['gamma']*mult+r.normal(0,.15,N));v.append([a[:n].mean() for n in ns]);s.append([a[:n].std(ddof=1)/np.sqrt(n) for n in ns])
            v=np.asarray(v);s=np.asarray(s)
            for j,n in enumerate(ns):conv.append(dict(medium=m,level=l,E_norm=E,N=n,replicates=reps,reference_mean=expected,RMSE_mean=np.sqrt(np.mean((v[:,j]-expected)**2)),mean_estimated_SE=s[:,j].mean()))
    d=pd.DataFrame(rows);c=pd.DataFrame(conv);table(d,'insulation_statistics');table(c,'monte_carlo_convergence');raw=pd.read_csv(ARCH/BASE[2])
    for m in p4.MEDIUM_LIST:np.testing.assert_allclose(d[d.medium==m].mean_observed_au,raw[m],rtol=1e-10,atol=1e-10)
    edges=np.linspace(0,max(x.max() for x in samples.values())*(1+1e-12),81)
    for (m,l),x in samples.items():
        slug=m.lower().replace(' ','_')+f'_L{l}';h=np.histogram(x[x>0],edges)[0]/len(x)/np.diff(edges);p0=np.mean(x==0);assert np.isclose(sum(h*np.diff(edges))+p0,1)
        xx,ct=np.unique(x,return_counts=True);F=np.cumsum(ct)/len(x)
        table(dict(left_au=edges[:-1],right_au=edges[1:],positive_subdensity_per_au=h,zero_mass=np.full(len(h),p0)),f'pdf_{slug}');table(dict(q_au=xx,ecdf=F),f'cdf_{slug}')
        fig,axs=plt.subplots(1,2,figsize=(7,2.9));axs[0].stairs(h,edges,color=C[0],fill=True,alpha=.55);axs[0].set(xlabel='Observed magnitude (a.u.)',ylabel='Positive subdensity',title=f'Zero mass = {p0:.3%}',xlim=(0,edges[-1]));axs[1].step(np.r_[0,xx,edges[-1]],np.r_[0,F,1],where='post',color=C[0]);axs[1].set(xlabel='Observed magnitude (a.u.)',ylabel='Empirical CDF',xlim=(0,edges[-1]),ylim=(0,1.02));fig.suptitle(f'{m} | normalized field {p4.strength_to_enorm(l):.1f}');fig.tight_layout();save(fig,f'distribution_{slug}')
    fig,axs=plt.subplots(1,3,figsize=(9.4,3.3),sharex=True)
    for ax,m in zip(axs,p4.MEDIUM_LIST):
        for i,(l,g) in enumerate(c[c.medium==m].groupby('level')):
            ax.loglog(g.N,g.RMSE_mean,'o-',color=C[i],ms=3,label=f'E*={p4.strength_to_enorm(l):.1f}');ax.loglog(g.N,g.mean_estimated_SE,'--',color=C[i],lw=.9)
        ax.set(title=m,xlabel='Sample count')
    axs[0].set_ylabel('RMSE / estimated SE (a.u.)');axs[-1].legend(fontsize=8);fig.tight_layout();save(fig,'monte_carlo_convergence')
    fig,ax=plt.subplots(figsize=(5.7,3.5))
    for i,(m,g) in enumerate(d.groupby('medium',sort=False)):ax.errorbar(g.E_norm,g.mean_observed_au,yerr=1.96*g.SE_mean_au,marker='o',capsize=3,label=m,color=C[i])
    ax.set(xlabel='Normalized electric field',ylabel='Mean observed magnitude (a.u.)');ax.legend(fontsize=8);save(fig,'figure4_unmapped_means')

def mappings(raw):
    u,f,v,m=[raw[k].to_numpy() for k in ('ultrasonic','frequency_kHz','variance','mean_value')];w=p3.FIG3_PARA['GIS_WEIGHTS'];g=w[0]*p3._zscore(u)-w[1]*p3._zscore(f)+w[2]*p3._zscore(v);d3=[];d4=[];sweep=[]
    def add(dest,fig,group,labels,values,mp):
        for label,x,d in zip(labels,values,mp['delta']):
            a,b=mp['a'],mp['b'];base=a*x+b;y=base+d;dest.append(dict(group=group,condition=label,raw=x,scale=a,offset=b,base_mapping=base,prescribed_perturbation=d,mapped=y))
            for alpha in (0,.25,.5,.75,1,1.5,2):sweep.append(dict(figure=fig,group=group,condition=label,alpha=alpha,mapped=base+alpha*d))
    for k,x in [('GIS',g),('Variance data',v),('Mean data',m)]:add(d3,3,k,raw.Test,x,p3.FIG3_PARA['MAP'][k])
    r4=pd.read_csv(ARCH/BASE[2])
    for k in p4.MEDIUM_LIST:add(d4,4,k,[f'{p4.strength_to_enorm(l):.1f}' for l in p4.LEVELS],r4[k],p4.CAL[k])
    a=pd.DataFrame(d3);b=pd.DataFrame(d4);table(a,'figure3_mapping_decomposition');table(b,'figure4_mapping_decomposition');table(sweep,'perturbation_sweep')
    names={'GIS':'Composite GIS index','Variance data':'Mapped window-peak CV','Mean data':'Mapped MAV'}
    for d,num,original,xlabel in [(a,3,BASE[1],'Simulation scenario'),(b,4,BASE[3],'Normalized electric field')]:
        orig=pd.read_csv(ARCH/original);groups=list(d.group.unique());x=np.arange(4);width=.23;fig,ax=plt.subplots(figsize=(6.4,3.45))
        for i,k in enumerate(groups):
            sub=d[d.group==k];np.testing.assert_allclose(sub.mapped,orig[k],rtol=1e-10,atol=1e-10);ax.bar(x+(i-1)*width,sub.mapped,width,label=names.get(k,k),color=C[i])
        ax.set(xticks=x,xticklabels=list(d.condition.unique()),xlabel=xlabel,ylabel='Mapped indicator (a.u.)',ylim=(0,50 if num==3 else 30),title='Available archived simulation (not field data)');ax.legend(fontsize=8,ncol=3,loc='lower center',bbox_to_anchor=(.5,1.01));save(fig,f'figure{num}_archived_mapped')
        fig,axs=plt.subplots(1,3,figsize=(9,3.1),sharex=True)
        for i,k in enumerate(groups):
            sub=d[d.group==k];ax=axs[i];ax.plot(x,sub.base_mapping,'o--',color='.45',label='Without condition perturbation');ax.plot(x,sub.mapped,'o-',color=C[i],label='Original mapping');ax.set(xticks=x,xticklabels=list(sub.condition),title=names.get(k,k),xlabel=xlabel)
        axs[0].set_ylabel('Mapped indicator (a.u.)');axs[-1].legend(fontsize=8);fig.tight_layout();save(fig,f'figure{num}_perturbation_comparison')

def diagrams():
    fig,ax=plt.subplots(figsize=(6.5,4.3));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    nodes={'earthing':(.5,.86,'Gas-insulated\nearthing switch'),'bus':(.5,.63,'Bus\ndisconnector'),'operating':(.16,.63,'Operating\nmechanism'),'current':(.84,.63,'Current\ntransformer'),'unknown':(.5,.36,'Disconnector appears*'),'end':(.25,.13,'Cable\ntermination'),'hv':(.75,.13,'HV cable')}
    for k,(x,y,t) in nodes.items():
        w=.30 if k=='unknown' else .27;ax.add_patch(FancyBboxPatch((x-w/2,y-.065),w,.13,boxstyle='round,pad=.008',fc='#F2F5F7',ec='#34495E',lw=1));ax.text(x,y,t,ha='center',va='center',fontsize=9)
    for a,b in [('earthing','bus'),('bus','operating'),('bus','current'),('operating','unknown'),('current','unknown'),('unknown','end'),('unknown','hv')]:
        x,y,_=nodes[a];xx,yy,_=nodes[b];d=np.hypot(xx-x,yy-y);dx=(xx-x)/d;dy=(yy-y)/d;wa=.30 if a=='unknown' else .27;wb=.30 if b=='unknown' else .27;r1=min(wa/2/max(abs(dx),1e-12),.065/max(abs(dy),1e-12));r2=min(wb/2/max(abs(dx),1e-12),.065/max(abs(dy),1e-12));ax.add_patch(FancyArrowPatch((x+dx*r1,y+dy*r1),(xx-dx*r2,yy-dy*r2),arrowstyle='-|>',mutation_scale=12,color='#34495E',lw=1))
    fig.text(.5,.025,'* Original wording retained; intended component requires author confirmation.',ha='center',fontsize=8);save(fig,'figure1_gis_schematic_draft')
    fig,ax=plt.subplots(figsize=(5.4,3));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off');root=(.5,.54)
    for x,y,t in [(.5,.86,'Factory inspection'),(.19,.16,'Live detection'),(.81,.16,'Online detection')]:
        ax.plot([root[0],x],[root[1],y],color='#617282',lw=1.1,zorder=0);ax.text(x,y,t,ha='center',va='center',fontsize=10,bbox=dict(boxstyle='round,pad=.6',fc='#F2F5F7',ec='#617282'))
    ax.text(*root,'Partial discharge\ninspection',ha='center',va='center',fontsize=11,bbox=dict(boxstyle='round,pad=.7',fc='#E2F0F8',ec='#0072B2'));save(fig,'figure2_pd_inspection_modes')

def numerical_checks():
    # Validate odd and even one-sided PSD normalization and a known peak.
    for n in (999,1000):
        fs=1_000_000;u=3*np.sin(2*np.pi*65*fs/n*np.arange(n)/fs)
        _,_,sp=spectrum(u,fs)
        np.testing.assert_allclose(sp['band_peak_kHz'],65*fs/n/1000)
        np.testing.assert_allclose(sp['mean_square_mV2'],4.5,rtol=1e-12)
    # At zero latent magnitude, clipped Gaussian noise has this exact mean.
    for m in p4.MEDIUM_LIST:
        latent,obs=analytic_means(0.,m)
        np.testing.assert_allclose(latent,0.,atol=1e-12)
        np.testing.assert_allclose(obs,.15/np.sqrt(2*np.pi),rtol=1e-12)
    # Check the theoretical bin masses and finite orbit against known moments.
    edges=np.linspace(0,1,81);cdf=2/np.pi*np.arcsin(np.sqrt(edges))
    np.testing.assert_allclose(np.diff(cdf).sum(),1.)
    x=p3.logistic_sequence(n=101000,burn=1000)
    np.testing.assert_allclose([x.mean(),x.var()],[.5,.125],atol=.01,rtol=0)
    return ['odd/even FFT normalization and frequency','clipped-noise analytical mean','logistic probability normalization and finite-orbit moments']

def main():
    global FIGS,RESULTS
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'output/refinement')
    p.add_argument('--check-only',action='store_true',help='Run regression and numerical self-checks only')
    args=p.parse_args();out=args.out.resolve()
    protected=[ROOT/k for k in ('src','data','docs','.git','legacy')]
    if out==ROOT or out in ROOT.parents or any(out==k or k in out.parents for k in protected):
        raise ValueError('Choose a separate output directory outside protected inputs')
    FIGS=out/'figures';RESULTS=out/'results'
    for target in (FIGS,RESULTS):
        if target.is_symlink() or (target.exists() and target.resolve()!=target):
            raise ValueError('Output subdirectories must not be symbolic links')
        target.mkdir(parents=True,exist_ok=True)
        if any(f.is_symlink() for f in target.iterdir()):raise ValueError('Output files must not be symbolic links')
    if (out/'manifest.json').is_symlink():raise ValueError('Manifest must not be a symbolic link')
    checks=numerical_checks();check=regress()
    if not args.check_only:
        raw=signals();logistic();insulation();mappings(raw);diagrams()
    inputs=[ROOT/'src/partial3.py',ROOT/'src/partial4.py',*sorted(ARCH.glob('*'))]
    manifest=dict(python=sys.version.split()[0],numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__,scipy=scipy.__version__,archived_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs if f.is_file()},regression=check,self_checks=checks,mode='check-only' if args.check_only else 'full',figures=None if args.check_only else len(list(FIGS.glob('*.png'))),scope='Retrospective numerical validation; not field validation or new model.')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');print(json.dumps(manifest,indent=2))

if __name__=='__main__':main()
