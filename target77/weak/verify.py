import json,glob,csv,re
from pathlib import Path
d=json.load(open('summary.json'))
assert all(x['l2']<=1e-4 and x['cpuL2']<=1e-4 for x in d)
print('runs',len(d)//2,'rounds',sum(r['rounds'] for r in d)//2)
for p in sorted(glob.glob('*.check')+glob.glob('*.memcheck')+glob.glob('*.synccheck')):
 s=Path(p).read_text()
 if not p.endswith('.check'):assert 'ERROR SUMMARY: 0 errors' in s
 assert float(re.search('relative_L2=([^ ]+)',s)[1])<=1e-4
 print(p,*[l for l in s.splitlines() if l.startswith(('relative','finite'))])
for a,b in [('37','14_tail'),('38','33_tail'),('39','41_tail'),('14_main','41_main')]:
 assert Path(a+'.loop.sass').read_text().split()==Path(b+'.loop.sass').read_text().split()
 print(a,b,'loop matched')
