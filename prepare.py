"""Extract anonymized responses and observed ball centers from the original ZIP."""
import argparse, zipfile, re, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from sklearn.model_selection import StratifiedGroupKFold
ROOT=Path(__file__).resolve().parent

def prepare(archive, passed_only=False):
    rows=[]; ids={}; frames=[]
    with zipfile.ZipFile(archive) as z:
        for name in sorted(z.namelist()):
            m=re.search(r'^Physical Context/.*/analysis/Exp([12])/[^/]+_concise\.csv$',name)
            if not m: continue
            d=pd.read_csv(z.open(name)); exp=int(m[1]); pid=ids.setdefault(str(d.prolificId.iloc[0]),len(ids)+1)
            if passed_only and d.allSurveyCorrect.iloc[0]!=1: continue
            if not {'flippedClickX','flippedGroundTruthX'}.issubset(d): continue
            d=d[(d.nClicks==1)&d.flippedClickX.notna()&d.flippedGroundTruthX.notna()].copy()
            d['stimulus']=d.stim.str.extract(r'clip_(\d+)')[0].astype(int)
            d['participant']=pid; d['session']=f'{exp}_{pid}'; d['experiment']=exp
            d['condition']=d.condition.astype(str); d['response']=d.flippedClickX; d['truth']=d.flippedGroundTruthX
            d['group']=f'E{exp} '+d.condition
            d['key']=f'E{exp}_'+d.condition+'_'+d.stimulus.astype(str)
            rows.append(d[['participant','session','experiment','condition','group','key','stimulus','response','truth','allSurveyCorrect']])
        for name in sorted(z.namelist()):
            m=re.search(r'^Physical Context/.*/where_will_it_hit_Exp([12])/[^/]+/assets/(shelf|line)_clip_([0-5])\.mp4$',name)
            if not m: continue
            exp,condition,stim=int(m[1]),m[2],int(m[3]); key=f'E{exp}_{condition}_{stim}'
            with tempfile.NamedTemporaryFile(suffix='.mp4') as f:
                f.write(z.read(name)); f.flush(); cap=cv2.VideoCapture(f.name); fps=cap.get(cv2.CAP_PROP_FPS); i=0
                while True:
                    ok,im=cap.read()
                    if not ok: break
                    b,g,r=cv2.split(im.astype('int16'))
                    yy,xx=np.where((b>g+30)&(r>g+25)&(b>r+10)&(g<140))
                    if len(xx)<400: raise ValueError(f'Ball detection failed: {key} frame {i}')
                    if xx.min()>0 and xx.max()<im.shape[1]-1:
                        frames.append(dict(key=key,frame=i,t=i/fps,x=xx.mean(),y=im.shape[0]-yy.mean()))
                    i+=1
                cap.release()
    data=pd.concat(rows,ignore_index=True); obs=pd.DataFrame(frames)
    assert obs.key.nunique()==24 and set(data.key)<=set(obs.key)
    folds=np.zeros(len(data),int)
    for j,(_,te) in enumerate(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=17).split(data,data.group,data.participant)): folds[te]=j+1
    data['fold']=folds
    data.to_csv(ROOT/'data/trials.csv',index=False); obs.to_csv(ROOT/'data/observations.csv',index=False)
    print(f'{len(data)} trials, {data.participant.nunique()} people, {data.session.nunique()} sessions; {obs.key.nunique()} clips, {len(obs)} fully visible frames')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('--passed-only',action='store_true'); a=p.parse_args();prepare(a.archive,a.passed_only)
