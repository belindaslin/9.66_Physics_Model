"""Fit by maximum likelihood; evaluate on held-out participants."""
import argparse
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.models import physical_features,kalman_filter,transition
ROOT=Path(__file__).resolve().parent

def run(support='visible', by_condition=False, qy=100., obs_sd=2.):
    d=pd.read_csv(ROOT/'data/trials.csv'); f=pd.read_csv(ROOT/'data/observations.csv')
    keys=sorted(d.key.unique()); obs={k:f[f.key==k][['t','x','y']].to_numpy() for k in keys}
    idx=pd.Categorical(d.key,categories=keys).codes; y=d.response.to_numpy()
    start,v,fall=np.array([physical_features(obs[k],200 if int(k[-1])<3 else 290,support=='both' or '_shelf_' in k) for k in keys]).T
    # Repeated stimuli across conditions: cache identical observed arrays.
    @lru_cache(maxsize=512)
    def filtered(qx):
        memo={}; out=[]
        for k in keys:
            b=obs[k].tobytes()
            if b not in memo: memo[b]=kalman_filter(obs[k],qx,qy,obs_sd)
            out.append(memo[b])
        return out
    def components(name,t):
        if name=='physical':
            sv,sr=np.exp(t);return np.column_stack((start+v*fall,np.hypot(sv*fall,sr)))
        qx,sr=np.exp(t[:2]); T=t[2];F,Q=transition(T,qx,qy)
        return np.array([((F@m)[0],np.sqrt((F@P@F.T+Q)[0,0]+sr**2)) for m,P in filtered(qx)])
    def fit(name,sel):
        if name=='physical': starts=[[np.log(25),np.log(50)]]; bounds=[(np.log(.1),np.log(300)),(np.log(1),np.log(400))]
        else: starts=[[np.log(q),np.log(40),T] for q,T in [(100,2),(1000,3)]]; bounds=[(np.log(.01),np.log(1e5)),(np.log(1),np.log(400)),(.05,6.)]
        def objective(t):
            a=components(name,t)[idx[sel]]; return -norm.logpdf(y[sel],a[:,0],a[:,1]).sum()
        res=min((minimize(objective,s,method='L-BFGS-B',bounds=bounds,options={'maxiter':150}) for s in starts),key=lambda r:r.fun)
        return res.x,res.success
    allpred=[]; params=[]; folds=sorted(d.fold.unique()); rng=np.random.default_rng(123)
    for name in ['physical','kalman']:
        pred=d.copy(); pred['model']=name; pred['mean']=np.nan; pred['sd']=np.nan
        for group in sorted(d.group.unique()) if by_condition else ['pooled']:
            mask=np.ones(len(d),bool) if group=='pooled' else (d.group==group).to_numpy()
            for fold in folds:
                tr=np.flatnonzero(mask&(d.fold!=fold)); te=np.flatnonzero(mask&(d.fold==fold))
                if not len(te): continue
                t,ok=fit(name,tr); pred.loc[te,['mean','sd']]=components(name,t)[idx[te]]
                if not ok: print('Optimizer warning',name,group,fold,flush=True)
            t,ok=fit(name,np.flatnonzero(mask)); row=dict(model=name,fit_group=group,converged=ok,response_sd_px=np.exp(t[1]))
            if name=='physical':row['speed_sd_px_s']=np.exp(t[0])
            else:row.update(qx=np.exp(t[0]),qy_fixed=qy,horizon_s=t[2],observation_sd_fixed=obs_sd)
            params.append(row)
        assert pred['mean'].notna().all()
        pred['loglik']=norm.logpdf(pred.response,pred['mean'],pred.sd); pred['squared_error']=(pred.response-pred['mean'])**2
        allpred.append(pred); print(name,'done',flush=True)
    pred=pd.concat(allpred,ignore_index=True); rows=[]
    for (model,group),p in pred.groupby(['model','group']):
        actual=(p.response-p.truth).groupby(p.session).std().mean()
        sim=[]
        for _ in range(100):sim.append(pd.Series(rng.normal(p['mean'],p.sd)-p.truth.to_numpy(),index=p.index).groupby(p.session).std().mean())
        rows.append(dict(model=model,group=group,n=len(p),heldout_loglik_per_trial=p.loglik.mean(),rmse_px=np.sqrt(p.squared_error.mean()),observed_within_sd_px=actual,predicted_within_sd_px=np.mean(sim)))
    out=ROOT/'results'/f'{support}_{"by_condition" if by_condition else "pooled"}';out.mkdir(parents=True,exist_ok=True)
    metrics=pd.DataFrame(rows); metrics.to_csv(out/'metrics.csv',index=False);pd.DataFrame(params).to_csv(out/'parameters.csv',index=False);pred.to_csv(out/'heldout_predictions.csv',index=False)
    print(metrics.to_string(index=False));print(pd.DataFrame(params).to_string(index=False))
    groups=sorted(d.group.unique()); x=np.arange(len(groups));fig,ax=plt.subplots(figsize=(8,4.5))
    for j,name in enumerate(['physical','kalman']):
        m=metrics[metrics.model==name].set_index('group').loc[groups];ax.bar(x+(j-.5)*.34,m.heldout_loglik_per_trial,.34,label=name)
    ax.set_xticks(x,groups);ax.set_ylabel('Held-out log likelihood (nats/trial)');ax.legend();fig.tight_layout();fig.savefig(out/'likelihood.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5));m=metrics[metrics.model=='physical'].set_index('group').loc[groups];ax.bar(x-.25,m.observed_within_sd_px,.25,label='Human')
    for j,name in enumerate(['physical','kalman']):
        m=metrics[metrics.model==name].set_index('group').loc[groups];ax.bar(x+j*.25,m.predicted_within_sd_px,.25,label=name)
    ax.set_xticks(x,groups);ax.set_ylabel('Mean within-participant error SD (px)');ax.legend();fig.tight_layout();fig.savefig(out/'variability.png',dpi=160);plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--support',choices=['visible','both'],default='visible');p.add_argument('--by-condition',action='store_true');p.add_argument('--qy',type=float,default=100.);p.add_argument('--observation-sd',type=float,default=2.);a=p.parse_args();run(a.support,a.by_condition,a.qy,a.observation_sd)
