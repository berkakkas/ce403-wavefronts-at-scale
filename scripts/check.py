"""Public answers, all eight scoring rows and uneven wavefronts."""
import csv
import os
import re
import subprocess
import sys
from pathlib import Path

PUBLIC = {(10,10):(4,3,5,53), (1000,1000):(22,356,813,1026557),
          (2000,3000):(24,1994,2135,6187447),
          (20000,20000):(32,4969,18131,411094352)}
HEADER = 'study variant n m id threads ranks tile block trial best i j checksum seconds peak_kib device_bytes'.split()
PATTERN = r'best=(\d+) i=(\d+) j=(\d+) checksum=(\d+) time=(\d+\.\d+)'
def run(variant,n,m,k=5,threads=1,ranks=1,tile=64,block=256):
    exe,mode=variant.split('/')
    command=[str(Path('bin')/exe),mode,n,m,k,tile,block]
    if exe=='dist':
        command=['mpiexec','-n',ranks]+command
    env=dict(os.environ,OMP_NUM_THREADS=str(threads),OMP_DYNAMIC='FALSE',SW_METRICS='1')
    p=subprocess.run(list(map(str,command)),capture_output=True,text=True,errors='replace',
                     env=env,timeout=180)
    match=re.fullmatch(PATTERN,p.stdout.strip())
    peak=re.search(r'peak_kib=(\d+) device_bytes=(\d+)',p.stderr)
    if p.returncode or not match or not peak:
        raise RuntimeError(f'{command}\n{p.stdout}\n{p.stderr}')
    return [variant,n,m,k,threads,ranks,tile,block,*map(int,match.groups()[:4]),
            match.group(5),*map(int,peak.groups())]

def reference(n,m,k):
    # Independent tiny full-table oracle. Never used for performance timings.
    assert n*m<=100000
    match=(2,3,2,3,2,3,2,3)[k%8]
    mis=(-3,-3,-2,-4,-4,-3,-3,-4)[k%8]
    gap=(-4,-5,-4,-5,-3,-6,-5,-6)[k%8]
    def seq(stream,length):
        out=[None]
        for i in range(1,length+1):
            x=(stream^(i*0x9e3779b9))&0xffffffff
            x=((x^(x>>16))*0x85ebca6b)&0xffffffff
            x=((x^(x>>13))*0xc2b2ae35)&0xffffffff
            out.append('ACGT'[(x^(x>>16))>>30])
        return out
    a=seq(2000*k+34,n)
    b=seq(2000*k+35,m)
    if k==0 and min(n,m)>=10:
        assert ''.join(a[1:11])=='AGTTTGAGAA' and ''.join(b[1:11])=='CATGTCTCGT'
    h=[[0]*(m+1) for _ in range(n+1)]
    best=-1
    for i in range(1,n+1):
        for j in range(1,m+1):
            v=max(0,h[i-1][j-1]+(match if a[i]==b[j] else mis),
                  h[i-1][j]+gap,h[i][j-1]+gap)
            h[i][j]=v
            if v>best:
                best,row,col=v,i,j
    return (best,row,col,sum(map(sum,h))%2**32)

def check(group):
    variants={'cpu':['cpu/seq','cpu/diag','cpu/tiled'],
              'dist':['dist/mpi','dist/hybrid'],
              'gpu':['gpu/naive','gpu/tiled','gpu/optimized']}[group]
    cases=[(n,m,0,64,256) for n,m in PUBLIC]
    cases+=[(1,1,0,32,1),(1,79,5,32,1),(71,1,5,32,17),(67,95,5,32,19),
            (261,277,5,128,137),(129,73,5,16,29),(10,10,5,16,3)]
    cases+=[(43+k,31+k*2,k,16,13) for k in range(8)]
    if group!='gpu':
        cases+=[(13,17,5,1,1),(258,191,5,47,53)]
    with open('logs/test_'+group+'.csv','w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(HEADER+['expected','status'])
        for n,m,k,t,b in cases:
            target=PUBLIC[n,m] if k==0 and (n,m) in PUBLIC else reference(n,m,k)
            if n==m==10 and k==0:
                assert reference(n,m,k)==target
            for variant in variants:
                threads=4 if variant in ('cpu/tiled','cpu/diag') else 2 if variant=='dist/hybrid' else 1
                row=run(variant,n,m,k,threads,3 if group=='dist' else 1,t,b)
                ok=tuple(row[8:12])==target
                writer.writerow(['test',*row[:8],1,*row[8:],str(target),'PASS' if ok else 'FAIL'])
                f.flush()
                if not ok:
                    raise AssertionError((row,target))
            print(group,n,m,k,'passed',flush=True)
if __name__=='__main__':
    for group in sys.argv[1:] or ('cpu','dist','gpu'):
        check(group)
