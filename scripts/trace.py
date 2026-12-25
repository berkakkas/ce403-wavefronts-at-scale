"""Extract every wave of the fastest measured CUDA configuration, without machine identifiers."""
import csv
import os
import sys
import sqlite3
import statistics as st
import subprocess
from collections import defaultdict
from pathlib import Path

base=os.environ.get('SW_ROOT',os.getcwd())
os.chdir(base)
if os.name=='nt':
    os.environ['TEMP']=os.environ['TMP']=str(Path(base)/'bin')
exe=str(Path(base)/'bin'/('gpu.exe' if os.name=='nt' else 'gpu'))
runs=defaultdict(list)
large='--large' in sys.argv
suffix='_large' if large else ''
records=[row for file in (['extra','large'] if large else ['gpu'])
         for row in csv.DictReader(open('logs/'+file+'.csv'))
         if row['variant'].startswith('gpu/')]
for r in records:
    runs[(r['variant'].split('/')[1],int(r['tile']))].append(float(r['seconds']))
mode,tile=min(runs,key=lambda key:st.median(runs[key]))
n=int(r['n'])
Path('logs/nsys_version.txt').write_bytes(subprocess.check_output(['nsys','--version']))
with open('logs/nsys_waves'+suffix+'.csv','w',newline='') as waves, open('logs/nsys'+suffix+'.csv','w',newline='') as summary:
    w=csv.writer(waves)
    s=csv.writer(summary)
    w.writerow('trial mode tile kernel start_ns end_ns blocks threads registers shared_bytes'.split())
    s.writerow('trial mode tile SMs max_warps_per_sm warp_size launches span_ns active_ns gap_ns thin_waves thin_ns'.split())
    for trial in range(1,6):
        path=str(Path(base)/'bin'/f'trace{suffix}{trial}')
        cmd=['nsys','profile','--trace=cuda','--sample=none','--cpuctxsw=none',
             '--cuda-event-trace=false','--export=sqlite','--force-overwrite=true','-o',path,
             exe,mode,str(n),str(n),r['id'],str(tile)]
        proc=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=180)
        if proc.returncode:
            raise RuntimeError(proc.stdout.decode(errors='replace')[-2000:])
        db=sqlite3.connect(path+'.sqlite')
        sm,warps,warp=db.execute('select smCount,maxWarpsPerSm,threadsPerWarp from TARGET_INFO_GPU where id=0').fetchone()
        events=list(db.execute('''select value,start,end,gridX,blockX,registersPerThread,
            staticSharedMemory+dynamicSharedMemory from CUPTI_ACTIVITY_KIND_KERNEL k
            join StringIds s on s.id=k.shortName order by start'''))
        db.close()
        kernel='diagonal' if mode=='naive' else 'tile_wave'
        active=[event for event in events if event[0]==kernel]
        assert len(active)==(2*n-1 if mode=='naive' else 2*((n+tile-1)//tile)-1)
        w.writerows([[trial,mode,tile,*event] for event in events])
        span=active[-1][2]-active[0][1]
        busy=sum(e[2]-e[1] for e in active)
        thin=[e for e in active if e[3]<sm]
        line=[trial,mode,tile,sm,warps,warp,len(active),span,busy,span-busy,
              len(thin),sum(e[2]-e[1] for e in thin)]
        print(line,flush=True)
        s.writerow(line)
        waves.flush()
        summary.flush()
