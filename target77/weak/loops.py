import re,csv,statistics,collections,pathlib
out=csv.writer(open('loops.csv','w'))
keys=['LDS','STS','LDG','INT','BAR']
out.writerow(['kernel','start','end','HMMA','total',*keys,'HMMA/total',*['HMMA/'+k for k in keys],'reuse_per_HMMA','median_dest_gap','mean_stall_field','warp_FLOP','STEP0','STEP1','STEP2','STEP3'])
for path in sorted(pathlib.Path('.').glob('*.sass')):
 if '.loop.' in path.name: continue
 for index,section in enumerate(path.read_text().split('Function :')[1:]):
    name=path.stem
    if name=="43" and index>0: continue
    if name=="37" and "ILi64ELi32ELi32EE" not in section.splitlines()[0]:continue
    if name.isdigit() and (13<=int(name)<=36 or 41<=int(name)<=42): name+=("_tail" if "ILi128ELi128ELi" in section.splitlines()[0].split("transform")[0] or "ILi64ELi" in section.splitlines()[0].split("transform")[0] else "_main")
    if name in ('grid','ilp','match','historic'):
        m=re.search('fused_kernelILi([24])',section)
        if not m:continue
        name+='_'+m[1]
    code=[]
    lines=section.splitlines()
    best=[]
    for i,line in enumerate(lines):
        m=re.search(r'/\*([0-9a-f]+)\*/\s+(?:@!?P\d+\s+)?(\w+)',line)
        if not m:continue
        addr=int(m[1],16)
        code.append((addr,m[2],line,lines[i+1]))
        b=re.search('BRA 0x([a-f0-9]+)',line)
        if b and int(b[1],16)<addr:
            loop=[x for x in code if x[0]>=int(b[1],16)]
            if sum(x[1]=='HMMA' for x in loop)>sum(x[1]=='HMMA' for x in best):best=loop
    if not best:continue
    c=collections.Counter(x[1] for x in best)
    c['INT']=sum(v for k,v in c.items() if k.startswith(('I','LOP','SHF','LEA','PRMT','BMSK','BFE','BREV','PLOP','R2P','P2R')))
    h=c['HMMA']
    last={};gap=[];stall=[];reuse=0;step=[0]*4
    with open(name+'.loop.sass','w') as f:
        for i,(_,op,line,ctrl) in enumerate(best):
            print(line,ctrl,sep='\n',file=f)
            if op!='HMMA':continue
            t,d=re.search(r'STEP(\d) (R\d+)',line).groups()
            step[int(t)]+=1
            if d in last:gap.append(i-last[d])
            last[d]=i
            reuse+=line.count('.reuse')
            stall.append(int(re.search('0x([0-9a-f]+)',ctrl)[1],16)>>41&15)
    out.writerow([name,hex(best[0][0]),hex(best[-1][0]),h,len(best),*[c[k] for k in keys],round(h/len(best),4),*[round(h/c[k],3) if c[k] else '' for k in keys],round(reuse/h,3),statistics.median(gap or [0]),round(statistics.mean(stall),3),512*h,*step])
