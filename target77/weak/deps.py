from pathlib import Path
import csv,sys,re,statistics
out=csv.writer(sys.stdout)
out.writerow(['name','from_last_hmma_writer','median_HMMA_gap','gap_4_or_less','reuse_per_HMMA','registers','spill_store_bytes','spill_load_bytes'])
for f in sorted(Path('.').glob('*.loop.sass')):
    n=f.name[:-10]
    last={};gaps=[];i=0;reuse=0
    for line in f.read_text().splitlines():
        if 'HMMA.' not in line:continue
        regs=re.findall(r'\bR(\d+)',line)
        if len(regs)!=4: continue
        dst,a,b,src=regs
        if src in last:gaps.append(i-last[src])
        last[dst]=i
        reuse+=line.count('.reuse')
        i+=1
    build=Path(n.split('_')[0]+'.build')
    c=build.read_text() if build.exists() else ''
    def field(pattern):
        matches=re.findall(pattern,c); return matches[-1 if n.endswith('_tail') else 0] if matches else ''
    out.writerow([n,len(gaps),statistics.median(gaps),sum(g<=4 for g in gaps),round(reuse/i,4),field(r'Used (\d+) registers'),field(r'(\d+) bytes spill stores'),field(r'(\d+) bytes spill loads')])
