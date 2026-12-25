"""Follow-up measurements, in their own log so the initial sweep is preserved."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bench as b
import csv
import statistics as st
from collections import defaultdict

def fastest(file,study,field):
    times=defaultdict(list)
    for r in csv.DictReader(open('logs/'+file+'.csv')):
        if r['study']==study:
            times[int(r[field])].append(float(r['seconds']))
    return min(times,key=lambda k:st.median(times[k]))
with open('logs/cpu.csv') as f:
    first=next(csv.DictReader(f))
    b.expected[b.N,b.N]=[int(first[k]) for k in ('best','i','j','checksum')]
tile=fastest('cpu','omp_tile','tile')
block=fastest('dist','height','block')
with open('logs/extra.csv','w',newline='') as b.f:
    b.writer=csv.writer(b.f)
    b.writer.writerow(b.HEADER)
    for h in (2,4,8,12,14,16,24):
        b.measure('fine','dist/mpi',ranks=min(b.CORES,4),block=h)
    for p in b.COUNTS:
        b.measure('tuned','dist/hybrid',threads=p,block=b.N,tile=tile)
    n=100000
    b.measure('scale','cpu/seq',n,n)
    b.measure('scale','cpu/tiled',n,n,threads=b.CORES,tile=tile)
    b.measure('scale','dist/mpi',n,n,ranks=b.CORES,block=block)
    b.measure('scale','gpu/tiled',n,n,tile=128)
    b.measure('scale','gpu/optimized',n,n,tile=256)
