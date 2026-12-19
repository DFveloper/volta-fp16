import json, csv, re
from pathlib import Path
data=json.load(open('summary.json'))
d={(r['run'],r['impl']):r for r in data}
with open('tables.md','w') as out:
 def line(s):print(s,file=out)
 line('# 측정표\n\n각 행은 독립적인 측정 구간이다. TF는 TFLOP/s, 온도는 섭씨, cap은 SW Power Cap 플래그가 켜진 표본 비율이다. 클럭과 전력은 해당 구현의 중앙값이다.\n')
 line('|run|구현|TF|최소|최대|CV %|us|MHz|W|온도|cap %|TF/GHz|TF/W|FLOP/SM/cycle|상한 TF|효율 %|cuBLAS 대비|')
 line('|---|'+'---:|'*16)
 for r in data:
    if not r['run'].startswith('final/'):continue
    line('|'+r['run'][6:]+'|'+r['impl']+'|'+'|'.join('%.3f'%r[k] for k in ['TF','min','max','CV','us','MHz','W','temp'])+'|%.1f|'%(100*r['cap_fraction'])+'|'.join('%.3f'%r[k] for k in ['TF_GHz','TF_W','FLOP_SM_cycle','peak','util_pct','vs_blas'])+'|')
 line('\n## 4096³ E2M1 탐색\n\n3라운드 중앙값. 아래 차이는 각 묶음의 기준 대비 관측치다. 각 측정의 클럭과 온도 차이도 포함된다.\n')
 line('|run|TF|기준|차이 TF|MHz|TF/GHz|cuBLAS TF|\n|---|---:|---|---:|---:|---:|---:|')
 for r in data:
    key=r['run']
    if r['impl']!='custom' or r['rounds']!=3:continue
    prefix=key.split('-')[0]
    ref={'test':'test-1','tiles':'test-1','late':'late-1','redesign':'redesign-p0' if '-p' in key else 'test-1','waves':'waves-11'}[prefix]
    if (ref,'custom') not in d:continue
    line('|%s|%.3f|%s|%+.3f|%.0f|%.3f|%.3f|'%(key,r['TF'],ref,r['TF']-d[ref,'custom']['TF'],r['MHz'],r['TF_GHz'],d[key,'blas']['TF']))
with open('micro.csv','w') as out:
 w=csv.writer(out);w.writerow(['run','mode','ms','TFLOPS'])
 for name in ['micro','grid','grid-repeat','ilp','match','historic']:
    for mode,ms,tf in re.findall(r'^(\w+) +PASS .*?fused +([\d.]+) ms +\| +([\d.]+)',Path(name+'.log').read_text(),re.M):
        w.writerow([name,mode,ms,tf])
