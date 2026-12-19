import sqlite3,csv
db=sqlite3.connect('trace.sqlite')
rows=db.execute('select value,gridX,gridY,gridZ,blockX,registersPerThread,staticSharedMemory,dynamicSharedMemory from CUPTI_ACTIVITY_KIND_KERNEL join StringIds on demangledName=id order by start').fetchall()
with open('kernels.csv','w') as f:
 w=csv.writer(f)
 w.writerow(['kernel','gridX','gridY','gridZ','threads','registers','static','dynamic'])
 w.writerows(rows)
s=db.execute("select value from StringIds where value like '_ZN%128x128_tn_align8%'").fetchall()
assert len(s)==1 and '128x128_tn_align8' in rows[0][0]
open('symbol','w').write(s[0][0]+'\n')
