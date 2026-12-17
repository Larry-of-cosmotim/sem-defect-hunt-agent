import json,glob,re
first=True
for d in sorted(glob.glob('runs/2026121[67]-*-agent-try-hunt-*')+glob.glob('runs/scored-*/*')):
    t=d.split('hunt-')[-1]
    if t in('particle-size','patch-unetched'): continue
    fr=None;sweep=None;st={}
    for l in open(d+'/events.jsonl'):
        e=json.loads(l)
        if e['kind']=='open': st.update(e['controls'])
        if e['kind']=='set': st.update(e.get('applied') or e['requested'])
        if e['kind']=='frame': fr=e
        if e['kind']=='agent_submit':
            r=fr['readouts'];P=r.get('panel',{})
            if first: print(json.dumps(P)[:1500]);first=False
            dof=re.search(r'DoF[^\d]*([\d.]+)',P.get('lensMeta',''));
            print(d.split('/')[-1][:15],t[:13],'|',e['verdict']['reason'][:22],'| nm/px %.1f foc-wd %.0f um'%(r['pixel']*1e9,(r['focus']-r['stage']['wd'])*1e6),'DoF',dof and dof.group(1),'stig %.3f %.3f'%(st['stigX'],st['stigY']),'|',{k:str(v)[-42:] for k,v in P.items() if k in('apMeta','scMeta','stigMeta','gunMeta')})
