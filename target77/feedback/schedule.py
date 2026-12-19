import csv,re,pathlib,sys
def inspect(name):
 lines=pathlib.Path(name+'.loop.sass').read_text().splitlines()
 ops=[s for s in lines if re.search(r'\b(HMMA|LDS|LDG|STS|BAR)\.',s)]
 counts={}; times={}
 for s in ops:
    op=re.search(r'\b(HMMA|LDS|LDG|STS|BAR)\.',s)[1]
    times.setdefault(op,[]).append(counts.get('HMMA',0))
    counts[op]=counts.get(op,0)+1
 return [name,counts['HMMA'],*[counts.get(k,0) for k in ['LDG','LDS','STS','BAR']],*[str(min(times[k]))+'..'+str(max(times[k])) for k in ['LDG','STS','BAR']],sum('STRONG.GPU' in s for s in ops)]
w=csv.writer(sys.stdout)
w.writerow(['name','HMMA','LDG','LDS','STS','BAR','LDG_after_HMMA','STS_after_HMMA','BAR_after_HMMA','strong_gpu'])
for p in sorted(pathlib.Path('.').glob('*.loop.sass')):w.writerow(inspect(p.name[:-10]))
