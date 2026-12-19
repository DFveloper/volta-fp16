from pathlib import Path
import json,csv
m=json.load(open('summary.json'))
for r in m:
    assert r['exact']==1 and r['cpuL2']<=1e-4 and r['l2']==0 and r['max_abs']==0, r
    assert r['rounds']==(5 if r['run'].startswith('final/') else 3),r
for path in [*Path('.').glob('*.sync'),*Path('.').glob('*.memcheck')]:
    assert 'ERROR SUMMARY: 0 errors' in path.read_text(),path
print('Validated',len(m)//2,'experiments and',sum(r['rounds'] for r in m)//2,'paired rounds.')
print('Maximum CPU FP64 sampled relative L2',max(r['cpuL2'] for r in m))
d={r['run']:r for r in m if r['impl']=='custom'}
for x,y in [('p0','d90'),('p1','d81'),('p2','d82'),('p2','d92'),('3','c3'),('6','11')]:
    a,b=[d['final/e2m1-'+k] for k in (x,y)]
    print(x,y,'%.2f%%'%(100*(b['TF']/a['TF']-1)))
