import json,math,numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage as ndi
from semhunt.scope import Frame
P=[('20261216-093956-gaps',40,70),('20261216-094219-gaps',40,70),('20261216-110556-agent',60,72),('20261216-110010-agent',50,54),('20261216-113824-agent',55,67),('20261216-114241-agent',51,57),('20261216-114535-agent',50,62)]
W=Image.new('L',(4*300,7*160));ri=0
for r,lo,hi in P:
    d=f'runs/{r}-try-hunt-gap-particle/';c=[]
    for e in map(json.loads,open(d+'events.jsonl')):
        if e.get('kind')!='frame': continue
        n=int(e['file'][:4]);ro=e['readouts']
        if not(lo<=n<hi and 1200<ro['mag']<1600): continue
        a=np.asarray(Image.open(d+e['file'])).astype(np.float32);a=a if a.ndim==2 else a[...,0];a=a/257
        if a.shape!=(768,1024): continue
        F=Frame(a,ro,-ro['stage']['rot']);k=F.pixel*1e6
        p=ndi.gaussian_filter1d(np.median(a[:,330:690],1),1);t=(np.percentile(p,10)+np.percentile(p,75))/2
        if np.ptp(np.percentile(p,[10,90]))<20: continue
        L,m=ndi.label(p<t);g=[np.where(L==i)[0] for i in range(1,m+1)];g=[q for q in g if q[0]>8 and q[-1]<758 and len(q)*k>.8]
        if not g: continue
        wn=min(len(q) for q in g)
        for q in g:
            if len(q)>1.35*wn: continue
            q0,q1=q[0],q[-1];h=max(1,len(q)//4);mid=(q0+q1)//2
            st=a[mid-h:mid+h+1];s=np.median(st,0)
            up=ndi.gaussian_filter1d(a[q0-7:q0-3].mean(0),8)>t;dn=ndi.gaussian_filter1d(a[q1+4:q1+8].mean(0),8)>t
            ok=ndi.binary_erosion(up&dn,iterations=25);ok[:25]=ok[-25:]=False
            bg=ndi.median_filter(s,41);ok&=ndi.binary_erosion(np.abs(bg-np.median(s[ok]) if ok.any() else bg)<.2*(t-p.min()),iterations=15)
            if ok.sum()<200: continue
            f=ndi.gaussian_filter1d(s-ndi.median_filter(s,101),3);sd=1.4826*np.median(np.abs(f[ok]-np.median(f[ok])))
            for pol in (1,-1):
                z=np.where(ok,pol*f/sd,0)
                for x in np.where((z==ndi.maximum_filter1d(z,25))&(z>3.5))[0]:
                    X,Y=F.to_stage(x,mid);c.append((float(z[x]),pol,round(len(q)*k,1),e['file'][:4],int(x),int(mid),X*1e6,Y*1e6,a))
    c.sort(key=lambda t:-t[0]);print('##',r,len(c))
    for t in c[:6]:
        rp=[f'{o[3]}:{o[0]:.1f}' for o in c if o[3]!=t[3] and o[1]==t[1] and math.dist(o[6:8],t[6:8])<.7]
        print('  z%.1f pol%+d gap%.1f %s (%d,%d) %.2f,%.2f'%t[:8],'also',rp)
    for i,t in enumerate(c[:4]):
        x,y,a=t[4],t[5],t[8];b=ndi.gaussian_filter(np.pad(a,60,mode='edge')[y+25:y+95,x:x+120],.8);l,h2=np.percentile(b,[1,99.5])
        im=Image.fromarray((np.clip((b-l)/(h2-l),0,1)*255).astype('uint8')).resize((296,156));ImageDraw.Draw(im).text((3,3),f'{r[9:15]} {t[3]} z{t[0]:.0f}',fill=255);W.paste(im,(i*300,ri*160))
    ri+=1
W.save('/tmp/narrow_gap_probe.png')
