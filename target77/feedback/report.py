import collections
import csv,statistics as st,pathlib,re,json
P=pathlib.Path
results=[]
for f in sorted([*P('final').glob('*.csv'),*P().glob('*.csv')]):
 if not f.with_suffix('.tel').exists():continue
 rows=list(csv.reader(f.open()))
 if not rows:continue
 raw=f.with_suffix('.tel').read_text()
 t=list(csv.reader(raw.splitlines()))
 for j,impl in enumerate(['custom','blas']):
    v=[float(r[15+j]) for r in rows]
    tf=st.median(v)
    seen=collections.Counter(); data=[]
    for r in t:
        if r[0]=="cap" and r[1]==impl:seen[r[2]]+=1
        if r[0]==impl and seen[r[1]]<2:data.append(r)
    if not data:continue
    def med(i):return st.median(float(r[i]) for r in data)
    mhz=med(2); w=med(4)/1000
    flags=[int(r[11]) for r in data if len(r)>11]
    d=dict(run=str(f.with_suffix('')),impl=impl,M=rows[0][7],input=rows[0][10],rounds=len(v),us=st.median(float(r[13+j]) for r in rows),TF=tf,min=min(v),max=max(v),CV=100*st.pstdev(v)/st.mean(v),vs_blas=tf/st.median(float(r[16]) for r in rows),MHz=mhz,mem=med(3),W=w,gpu=med(5),temp=med(6),samples=len(data),cap_fraction=st.mean(flags) if flags else None,TF_GHz=tf*1000/mhz,TF_W=tf/w,FLOP_SM_cycle=tf*12500/mhz,peak=mhz*.08192,util_pct=tf/(mhz*.0008192),l2=float(rows[0][17]),max_abs=float(rows[0][18]))
    for k in ['cpuL2','cosine','exact','packA_us','packB_us','blocks','threads','dynamic']:
        match=re.search(k+'=([0-9.e+-]+)',raw)
        d[k]=float(match[1]) if match else None
    d['occupancy_pct']=100*d['blocks']*d['threads']/2048
    results.append({k:round(x,12) if type(x)==float else x for k,x in d.items()})
with open('summary.csv','w') as o:
 w=csv.DictWriter(o,results[0]); w.writeheader();w.writerows(results)
json.dump(results,open('summary.json','w'),indent=2)
for r in results:
 if r['M']=='4096':print(r['run'],r['impl'],*[round(r[k],3) for k in ['TF','CV','MHz','W','peak','util_pct']])
