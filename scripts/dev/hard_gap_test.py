"""Offline stress test: synthetic particles planted in REAL empty gap tiles. Line/2-D detector vs a DINOv2 strip search.
Each method's cut is set so that it gives no false hit on the calibration half of the empty tiles."""
import json, math
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from semhunt import embed, regions
ROOT=Path('runs'); rng=np.random.default_rng(3)
def tiles():
    for r,lo,hi in (('113824',56,67),('114241',52,57),('114535',54,62)):
        d=ROOT/f'20261216-{r}-agent-try-hunt-gap-particle'
        for e in map(json.loads,open(d/'events.jsonl')):
            if e.get('kind')=='frame' and lo<=int(e['file'][:4])<hi and 1300<e['readouts']['mag']<1500:
                a=np.asarray(Image.open(d/e['file'])).astype(np.float32)
                if a.shape==(768,1024): yield a,e['readouts']['pixel']
def bands(a,px):
    p=ndi.gaussian_filter1d(np.median(a[:,340:690],1),1);lo,hi=np.percentile(p,[10,75]);t=(lo+hi)/2;out=[]
    for (s,) in ndi.find_objects(ndi.label(p<t)[0]):
        w=s.stop-s.start
        if s.start<10 or s.stop>758 or w*px<.7e-6: continue
        fl=[ndi.gaussian_filter1d(b.mean(0),8)>t for b in(a[s.start-7:s.start-3],a[s.stop+3:s.stop+7])]
        ok=ndi.binary_erosion(fl[0]&fl[1],iterations=25);ok[:40]=ok[-40:]=False
        if ok.sum()>200: out.append((s.start,s.stop,np.flatnonzero(ok),hi-lo))
    return out
def dino(a,px):
    hits=[]
    for y0,y1,ok,_ in bands(a,px):
        pad=max(6,(48-(y1-y0))//2);ya,yb=max(0,y0-pad),min(768,y1+pad);xa,xb=ok[0]-20,ok[-1]+20
        s=ndi.gaussian_filter(ndi.median_filter(a[ya:yb,xa:xb],(3,1)),.8)
        f=embed.patch_features(s,scale=3.5);R,C,_d=f.shape
        m=np.median(f,1,keepdims=True);m/=np.linalg.norm(m,axis=-1,keepdims=True);q=1-(f*m).sum(-1)
        q=ndi.uniform_filter1d(q,2,axis=1);md=np.median(q,1,keepdims=True);z=(q-md)/(1.4826*np.median(abs(q-md),1,keepdims=True)+1e-6)
        rows=(np.arange(R)+.5)*(yb-ya)/R+ya;z[(rows<y0+2)|(rows>y1-2)]=0;z[:,:3]=z[:,-3:]=0
        for _ in range(3):
            r,c=np.unravel_index(z.argmax(),z.shape);hits.append((float(z[r,c]),(c+.5)*(xb-xa)/C+xa,rows[r]));z[max(0,r-3):r+4,max(0,c-4):c+5]=0
    return hits
def line(a,px): return [(b.z or b.snr,b.u,b.v) for b in regions.find_gap_particles(a,px,min_z=3.5)]
def plant(a,px,size,c,where,wide,astig):
    B=bands(a,px);w=np.array([b[1]-b[0] for b in B]);med=(w.min()+w.max())/2
    if w.max()<1.25*w.min(): return None
    sel=[b for b in B if (b[1]-b[0]>med)==wide];y0,y1,ok,step=sel[rng.integers(len(sel))]
    u=float(rng.choice(ok));half=(y1-y0)/2;v=(y0+y1)/2+where*(half-.35e-6/px)*rng.choice([-1,1])
    yy,xx=np.mgrid[:768,:1024];over=2
    g=1/(1+np.exp((np.hypot(xx-u,yy-v)-size/2/px)/.35))
    g=ndi.gaussian_filter(g,(.11e-6/px,(.28e-6 if astig else .13e-6)/px))
    return a+(g*c*step).astype(np.float32),u,v
T=list(tiles());cal,test=T[::2],T[1::2];print('empty tiles',len(T))
cuts={};
for n,fn in(('line+2D',line),('dino',dino)):
    cm=[max([h[0] for h in fn(a,p)]or[0]) for a,p in cal];tm=[max([h[0] for h in fn(a,p)]or[0]) for a,p in test]
    cuts[n]=max(6 if n=='line+2D' else 0,max(cm));print(n,'cut %.1f'%cuts[n],'false tiles on the other half: %d/%d'%(sum(x>cuts[n] for x in tm),len(tm)),flush=True)
cases=[('easy: 0.6um c.6 centre narrow',.6e-6,.6,0,False,False),('faint: 0.6um c.3 centre narrow',.6e-6,.3,0,False,False),('small: 0.35um c.6 centre narrow',.35e-6,.6,0,False,False),
('astigmatic 0.5um c.5 narrow',.5e-6,.5,0,False,True),('dark: 0.6um c-.4 wide',.6e-6,-.4,0,True,False),('wide gap 0.6um c.5 centre',.6e-6,.5,0,True,False),('wide gap 0.6um c.5 off-centre',.6e-6,.5,.7,True,False),('wide gap faint 0.6um c.3 off',.6e-6,.3,.7,True,False),('touching a finger, wide',.6e-6,.5,1.0,True,False)]
for name,*k in cases:
    n=0;got={'line+2D':0,'dino':0,'either':0}
    for i in range(24):
        a,p=test[i%len(test)];r=plant(a,p,*k)
        if r is None: continue
        b,u,v=r;n+=1;h={}
        for m,fn in(('line+2D',line),('dino',dino)):
            h[m]=any(z>cuts[m] and math.hypot(x-u,y-v)*p<.7e-6 for z,x,y in fn(b,p));got[m]+=h[m]
        got['either']+=any(h.values())
    print(f'{name:38s} n={n}',got,flush=True)
