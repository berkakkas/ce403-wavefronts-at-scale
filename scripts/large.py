"""Complete the large-size comparison and separate optimization from tile size."""
import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bench as b

n=100000
with open('logs/extra.csv') as data:
    reference=next(r for r in csv.DictReader(data) if r['study']=='scale' and r['variant']=='cpu/seq')
    b.expected[n,n]=[int(reference[k]) for k in ('best','i','j','checksum')]
with open('logs/large.csv','w',newline='') as b.f:
    b.writer=csv.writer(b.f)
    b.writer.writerow(b.HEADER)
    b.measure('scale','gpu/naive',n,n)
    b.measure('control','gpu/tiled',n,n,tile=256)
    b.measure('control','gpu/optimized',n,n,tile=128)
    b.measure('scale','dist/hybrid',n,n,threads=b.CORES,tile=256,block=n)
    b.measure('scale','cpu/diag',n,n,threads=b.CORES)
