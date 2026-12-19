import json,csv
metrics=json.load(open('summary.json'))
d={(r['run'],r['impl']):r for r in metrics}
with open('results.md','w') as f:
 for final in [True,False]:
    print('## '+('장기 측정' if final else '탐색')+'\n',file=f)
    print('|측정|입력|TFLOPS|cuBLAS|차이 %|CV %|최소|최대|SM MHz|W|TF/GHz|A 패킹 us|B 패킹 us|',file=f)
    print('|---|---|'+'---:|'*11,file=f)
    for r in metrics:
        n=r['run']
        if n.startswith('final/')!=final or r['impl']!='custom':continue
        cols=[n,r['input'],'%.3f'%r['TF'],'%.3f'%d[n,'blas']['TF'],'%+.2f'%((r['vs_blas']-1)*100)]
        for k in ['CV','min','max','MHz','W','TF_GHz','packA_us','packB_us']:
            cols.append('%.3f'%r[k] if r[k] is not None else '-')
        print('|'+'|'.join(cols)+'|',file=f)
    print('',file=f)
