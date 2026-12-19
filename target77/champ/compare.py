from pathlib import Path
import csv,json,statistics as st
records=json.load(open('summary.json'))
d={r['run']:r for r in records if r['impl']=='custom'}
for n,r in d.items():
    assert r['exact']==1 and r['l2']==0 and r['max_abs']==0 and r['cpuL2']<=1.e-4
    assert r['rounds']==(8 if 'pair-' in n else 5 if 'final/' in n else 3)
print(len(d),'runs',sum(r['rounds'] for r in d.values()),'paired rounds')
for inp in ['e2m1','uniform']:
    a,b=['final/pair-'+inp+'-'+n for n in ('14','27')]
    x,y=[[float(r[15]) for r in csv.reader(open(n+'.csv'))] for n in (a,b)]
    delta=[100*(j/i-1) for i,j in zip(x,y)]
    print(inp,'14',d[a]['TF'],'27',d[b]['TF'],'ratio_delta_pct',100*(d[b]['TF']/d[a]['TF']-1),'median_paired_delta_pct',st.median(delta),'wins_27',sum(i>0 for i in delta))
    print('per-round relative change (%)',*[round(i,4) for i in delta])
for f in ['27.memcheck','27.sync']:
    assert 'ERROR SUMMARY: 0 errors' in Path(f).read_text()
