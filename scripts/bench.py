"""Run from the project root. All plotted observations come from these CSVs."""
import csv
import os
from pathlib import Path
import statistics
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from check import run, HEADER

N=8192
K=5
TRIALS=5
CORES=int(os.environ.get('SW_CORES',14))
COUNTS=sorted({p for p in (1,2,4,8,CORES) if p<=CORES})
expected={}

def measure(study,version,n=N,m=N,threads=1,ranks=1,tile=64,block=256):
    times=[]
    for trial in range(1,TRIALS+1):
        row=run(version,n,m,K,threads,ranks,tile,block)
        if (n,m) not in expected:
            if version!='cpu/seq':
                raise RuntimeError('sequential reference missing')
            expected[n,m]=row[8:12]
        if row[8:12]!=expected[n,m]:
            raise AssertionError((row,expected[n,m]))
        if float(row[12])<=0:
            raise RuntimeError('timer resolution insufficient')
        writer.writerow([study,*row[:8],trial,*row[8:]])
        f.flush()
        times.append(float(row[12]))
    value=statistics.median(times)
    print(study,version,n,m,threads,ranks,tile,block,'median',value,flush=True)
    return value

def cpu():
    measure('baseline','cpu/seq')
    timings={}
    for t in [16,32,64,128,256,512]:
        timings[t]=measure('omp_tile','cpu/tiled',threads=CORES,tile=t)
    best=min(timings,key=timings.get)
    for p in COUNTS:
        measure('omp','cpu/diag',threads=p)
        measure('omp','cpu/tiled',threads=p,tile=best)
    # Large case exercises uint32_t wraparound for ID 5.
    measure('large','cpu/seq',48000,48000)
    measure('large','cpu/tiled',48000,48000,threads=CORES,tile=best)

def dist():
    ping=subprocess.run(['mpiexec','-n','2','bin/dist','pingpong'],stdout=subprocess.PIPE,
                        check=True,text=True,timeout=120)
    rows=list(csv.DictReader(ping.stdout.splitlines()))
    assert len(rows)==125 and int(rows[-1]['bytes'])==2**24
    Path('logs/ping.csv').write_text(ping.stdout)
    p_model=min(CORES,4)
    sweep={}
    for b in [16,32,64,128,256,512,1024,2048,4096]:
        sweep[b]=measure('height','dist/mpi',ranks=p_model,block=b)
    best=min(sweep,key=sweep.get)
    for p in COUNTS:
        measure('strong','dist/mpi',ranks=p,block=best)
        m=1024*p
        if (N,m) not in expected:
            measure('weak_ref','cpu/seq',m=m)
        measure('weak','dist/mpi',m=m,ranks=p,block=best)
    # One rank on this single socket, with a full-height strip.
    for p in COUNTS:
        measure('hybrid','dist/hybrid',threads=p,block=N,tile=64)
    if CORES>=4:
        measure('hybrid_split','dist/hybrid',threads=CORES//2,ranks=2,block=1024,tile=64)

def gpu():
    measure('cuda','gpu/naive')
    for t in [16,32,64,128,256]:
        measure('cuda','gpu/tiled',tile=t)
        measure('cuda','gpu/optimized',tile=t)

if __name__=='__main__':
    for group in sys.argv[1:] or ('cpu','dist','gpu'):
        if group!='cpu':
            with open('logs/cpu.csv') as data:
                first=next(csv.DictReader(data))
                assert int(first['id'])==K and int(first['n'])==int(first['m'])==N
                expected[N,N]=[int(first[k]) for k in ('best','i','j','checksum')]
        with open('logs/'+group+'.csv','w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(HEADER)
            {'cpu':cpu,'dist':dist,'gpu':gpu}[group]()
