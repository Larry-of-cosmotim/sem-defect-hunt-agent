"""Offline: survey ranking with and without DINOv2, on saved agent runs the server judged correct."""
import json, math, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
from semhunt import scout
from semhunt.agent import Toolbox
from semhunt.agent.tools import _drop_pattern, _neighbours, _region_candidates
from semhunt.scope import Frame
ROOT=Path('runs')
tally={}
picked={}
for run in sorted(ROOT.glob('20261216-*-agent-try-hunt-*'),reverse=True):
    ev=[json.loads(l) for l in open(run/'events.jsonl')]
    v=[e for e in ev if e.get('kind')=='agent_submit']
    if not v or not v[0]['verdict']['correct']: continue
    task=run.name.split('try-hunt-')[1]
    if picked.get(task,0)>=3: continue
    ins=[e['result'] for e in ev if e.get('kind')=='agent_tool' and e['name']=='inspect' and e['result'].get('ok')]
    truth=ins[-1]['stage']; tol=max(6e-6,.6*max(ins[-1]['size_um'])*1e-6)
    tiles=[];on=False
    for e in ev:
        if e.get('kind')=='agent_tool' and e['name']=='prepare': on=True
        elif e.get('kind')=='agent_tool' and e['name']=='survey': break
        elif on and e.get('kind')=='frame': tiles.append(e)
    frames=[Frame(np.asarray(Image.open(run/t['file'])),t['readouts'],-t['readouts']['stage']['rot']) for t in tiles]
    picked[task]=picked.get(task,0)+1
    out=[]
    for dino in (False,True):
        tb=Toolbox(SimpleNamespace(limits={k:{'min':-6e-4,'max':6e-4} for k in('stageX','stageY')},ro={'t':0},c={},writes=0),json.loads((run/'brief.json').read_text()))
        keep=[];t0=time.time()
        for f in frames:
            span=float(np.ptp(np.percentile(f.img[::3,::3],[2,98]))) or 1.
            found=_drop_pattern(scout.find(f.img,f.pixel,top=150,use_dino=dino))
            for c in found:
                x,y=f.to_stage(c.u,c.v);l,q=_neighbours(c,found);keep.append(dict(c=c,x=x,y=y,span=span,pixel=f.pixel,frame=f.img,linked=l,clutter=q))
            for c in _region_candidates(f.img,f.pixel,tb._desc()):
                x,y=f.to_stage(c.u,c.v);keep.append(dict(c=c,x=x,y=y,span=span,pixel=f.pixel,frame=f.img,linked=False,clutter=0))
        tb._make_candidates(keep)
        rank=next((i for i,c in tb.cands.items() if math.dist((c['x'],c['y']),truth)<tol),None)
        out.append((rank,len(keep),time.time()-t0));tally.setdefault((task,dino),[]).append(rank)
    print(task,run.name[:15],'classical rank %s (%d dets, %.0f s) | +DINO rank %s (%d dets, %.0f s)'%(*out[0],*out[1]),flush=True)
print({f'{k[0]} {"dino" if k[1] else "classical"}':v for k,v in tally.items()})
