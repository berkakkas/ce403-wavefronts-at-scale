"""Build a print-ready CE-403 report from the CSV runs. Python standard library only."""
import csv
import json
import math
import os
import shutil
import statistics as st
import subprocess
from collections import defaultdict
from pathlib import Path
from html import escape

out=Path('report')
out.mkdir(exist_ok=True)
def read(name):
    with open('logs/'+name+'.csv',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
hw=dict(line.split('=',1) for line in Path('logs/hardware.txt').read_text(encoding='utf-8-sig').splitlines() if '=' in line)
groups=defaultdict(list)
checks={}
for file in ['cpu','dist','gpu','extra','large']:
    for r in read(file):
        assert int(r['id'])==5
        n,m=int(r['n']),int(r['m'])
        result=tuple(int(r[k]) for k in ('best','i','j','checksum'))
        assert checks.setdefault((n,m),result)==result
        key=(r['study'],r['variant'],n,m,*[int(r[k]) for k in ('threads','ranks','tile','block')])
        groups[key].append(r)
runs=[]
for key,records in groups.items():
    assert sorted(int(r['trial']) for r in records)==[1,2,3,4,5],key
    secs=[float(r['seconds']) for r in records]
    study,variant,n,m,threads,ranks,tile,block=key
    runs.append(dict(study=study,variant=variant,n=n,m=m,threads=threads,ranks=ranks,
                     tile=tile,block=block,median=st.median(secs),minimum=min(secs),maximum=max(secs),
                     peak=max(int(r['peak_kib']) for r in records),device=int(records[0]['device_bytes'])))
def select(study,variant=None):
    return [r for r in runs if r['study']==study and (not variant or r['variant']==variant)]
def fastest(study,variant=None):
    return min(select(study,variant),key=lambda r:r['median'])
base=fastest('baseline')
N,M=base['n'],base['m']
ref=base['median']
refs={(r['n'],r['m']):r['median'] for r in runs if r['variant']=='cpu/seq'}
for r in runs:
    r['gcups']=r['n']*r['m']/r['median']/1e9
    r['speed']=refs[r['n'],r['m']]/r['median']
    r['eff']='' if r['variant'].startswith('gpu/') else r['speed']/r['threads']/r['ranks']
with open('logs/medians.csv','w',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=list(runs[0]))
    wr.writeheader()
    wr.writerows(runs)
tests=read('test_cpu')+read('test_dist')+read('test_gpu')
assert all(r['status']=='PASS' for r in tests)
pings=defaultdict(list)
for r in read('ping'):
    pings[int(r['bytes'])].append(float(r['one_way_s']))
assert all(len(v)==5 for v in pings.values())
sizes=sorted(pings)
times=[st.median(pings[n]) for n in sizes]
full_beta,full_alpha=st.linear_regression(sizes,times)
small=[n for n in sizes if n<=32768]
beta,alpha=st.linear_regression(small,times[:len(small)])
tc=ref/(N*M)
P=fastest('height')['ranks']
a=alpha+4*beta
q=tc*M/P
slope=(P-1)*q+(P-2)*4*beta
bstar=math.sqrt(N*a/slope)
def predict(b):
    k=math.ceil(N/b)
    return (k+P-1)*q*b+(k+P-2)*(a+4*beta*b)
heights=sorted(select('height')+select('fine'),key=lambda r:r['block'])
with open('logs/model.csv','w',newline='') as f:
    wr=csv.writer(f)
    wr.writerow('study block predicted_s measured_s residual_s'.split())
    for r in heights:
        pred=predict(r['block'])
        wr.writerow([r['study'],r['block'],pred,r['median'],r['median']-pred])
prof=read('nsys')
assert len(prof)==5
def med(field):
    return st.median(int(r[field]) for r in prof)
busy=st.median(int(r['active_ns'])/int(r['span_ns']) for r in prof)
thin=st.median(int(r['thin_ns'])/int(r['active_ns']) for r in prof)
waves=read('nsys_waves')
active=[r for r in waves if r['kernel'] in ('tile_wave','diagonal')]
params=dict(tc_s=tc,alpha_s=alpha,beta_s_per_byte=beta,all_alpha_s=full_alpha,
            all_beta_s_per_byte=full_beta,continuous_optimum=bstar,profile_busy_fraction=busy,
            profile_thin_fraction=thin,tests=len(tests),seed=5017,match=3,mismatch=-3,gap=-6,
            id5_8192=checks[N,M],id5_100000=checks[100000,100000])
Path('logs/model.json').write_text(json.dumps(params,indent=2)+'\n')
C=int(hw['Cores'])
T=fastest('omp_tile')['tile']
omp=select('omp','cpu/tiled')
diag=select('omp','cpu/diag')
strong,weak=select('strong'),select('weak')
tuned=select('tuned')
naive=fastest('cuda','gpu/naive')
til=fastest('cuda','gpu/tiled')
opt=fastest('cuda','gpu/optimized')
winner=fastest('cuda')
scale=select('scale')
p0=checks[N,M]
p1=checks[100000,100000]
def fmt(n):
    return f'{n:,.0f}'
def ms(r):
    return f"{r['median']*1000:.2f}"
def pct(x):
    return f'{x:.1%}'
def table(header,body):
    return '<table><thead><tr>'+''.join(f'<th>{h}</th>' for h in header)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{v}</td>' for v in row)+'</tr>' for row in body)+'</tbody></table>'
def facts(*items):
    return '<div class="facts">'+''.join(f'<div><strong>{v}</strong><span>{k}</span></div>' for k,v in items)+'</div>'
def note(t):
    return '<div class="note">'+t+'</div>'
def eq(t):
    return '<div class="eq">'+t+'</div>'
def head(t):
    return '<h2>'+t+'</h2>'
def para(t):
    return '<p>'+t+'</p>'
def intro(t):
    return '<p class="intro">'+t+'</p>'
def source(t):
    return '<div class="source">Data &nbsp; / &nbsp; '+t+'</div>'
colors=['#007a72','#b84619','#4966b7','#7160a1']
def chart(title,xlabel,ylabel,series,xticks,yticks,xlog=False,ylog=False,height=232):
    # Series are (legend text, [(x,y),...]). The axis bounds come from labeled ticks.
    w=700
    l,r,top,bot=66,676,38,height-42
    def map_axis(z,ticks,log):
        fun=math.log if log else float
        return (fun(z)-fun(ticks[0][0]))/(fun(ticks[-1][0])-fun(ticks[0][0]))
    def X(z): return l+(r-l)*map_axis(z,xticks,xlog)
    def Y(z): return bot-(bot-top)*map_axis(z,yticks,ylog)
    svg=[f'<svg viewBox="0 0 {w} {height}" xmlns="http://www.w3.org/2000/svg">']
    def line(x1,y1,x2,y2,color='#dbe3e7',width=1):
        svg.append(f'<line x1="{x1}" x2="{x2}" y1="{y1}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>')
    def text(x,y,s,align='middle',weight=400):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="12" fill="#31485d" font-weight="{weight}">{escape(str(s))}</text>')
    text(7,16,ylabel,'start',600)
    pos=674
    for ix in reversed(range(len(series))):
        name=series[ix][0]
        text(pos,16,name,'end')
        pos-=len(name)*6.6+9
        line(pos-18,12,pos,12,colors[ix],3)
        pos-=36
    for val,label in yticks:
        y=Y(val)
        line(l,y,r,y)
        text(l-9,y+4,label,'end')
    for val,label in xticks:
        x=X(val)
        line(x,bot,x,bot+4,'#678399')
        text(x,bot+18,label)
    line(l,bot,r,bot,'#678399')
    text((l+r)/2,height-4,xlabel,'middle',600)
    for ix,(name,data) in enumerate(series):
        pts=' '.join(f'{X(x):.2f},{Y(y):.2f}' for x,y in data)
        col=colors[ix]
        svg.append(f'<polyline points="{pts}" stroke="{col}" stroke-width="2.3" fill="none" stroke-linejoin="round"/>')
        for x,y in data:
            svg.append(f'<circle cx="{X(x):.2f}" cy="{Y(y):.2f}" r="3.25" stroke="white" stroke-width="1" fill="{col}"/>')
    svg.append('</svg>')
    return '<figure><b>'+title+'</b>'+''.join(svg)+'</figure>'
def ticks(xs):
    return [(x,str(x)) for x in xs]
def yt(maximum,steps=4):
    unit=10**math.floor(math.log10(maximum/steps))
    step=math.ceil(maximum/(steps*unit))*unit
    return [(i*step,f'{i*step:g}') for i in range(steps+1)]
def points(rows,x,y):
    return [(r[x],r[y]) for r in rows]
pages=[]
def page(section,title,body):
    i=len(pages)+1
    pages.append(f'''<section><header><b>CE–403</b><span>{section.upper()}</span><em>ID 05</em></header>
        <h1>{title}</h1>{body}
        <footer><span>Wavefronts at Scale &nbsp; / &nbsp; Parallel local sequence alignment</span><b>{i:02d}</b></footer></section>''')


summary=[
    ('Sequential','Two rows',base),
    ('OpenMP diagonal',f'{C} threads',diag[-1]),
    ('OpenMP tiled',f'{C} threads · T {T}',omp[-1]),
    ('MPI',f'{C} ranks · B {strong[-1]["block"]}',strong[-1]),
    ('MPI + OpenMP',f'1 rank · {C} threads · T {T}',tuned[-1]),
    ('CUDA naive','Cell waves',naive),
    ('CUDA tiled',f'T {til["tile"]}',til),
    ('CUDA optimized',f'T {opt["tile"]}',opt)]
bestlabel={'gpu/tiled':'The tiled CUDA kernel','gpu/optimized':'The optimized CUDA kernel',
           'gpu/naive':'The naive CUDA kernel'}[winner['variant']]
page('Results overview','Wavefronts at Scale',
    intro(f'{bestlabel} completed the {N:,} × {M:,} alignment in <b>{ms(winner)} ms</b>, a {winner["speed"]:.1f}× speedup over sequential execution. All eight implementations returned the same score, first position and checksum.')
    +facts(('Best local score',p0[0]),('First row and column',f'{p0[1]:,} · {p0[2]:,}'),('Unsigned checksum',f'{p0[3]:,}'))
    +head('Throughput on the same input')
    +table(['Implementation','Configuration','Time (ms)','GCUPS','Speedup'],
        [[name,conf,ms(r),f'{r["gcups"]:.3f}',f'{r["speed"]:.2f}×'] for name,conf,r in summary])
    +para('Each time is the median of five launches of the program. GCUPS equals N × M divided by seconds and 10⁹. Speedup divides the sequential median by the version median for the same input. The table uses the full physical core count for CPU parallelism and each CUDA variant’s fastest tested tile.')
    +head('Personal parameters and measurement boundary')
    +para('Project ID 5 gives seed 5017. Identical letters earn 3 points, a mismatch costs 3, and a horizontal or vertical gap costs 6. Sequences use the supplied 32-bit generator at positions starting from one.')
    +para('Timers exclude process startup, allocation and sequence generation. OpenMP uses omp_get_wtime. MPI reports the slowest rank after synchronized entry, including result collectives. CUDA events span the wave kernels and final reduction, with input and result copies outside the interval.')
    +note(f'The large-scale experiment checks a {100000:,} × {100000:,} table. Its {10**10:,} cells would require 40 GB for the scores alone. Page 8 reports the measured memory use.')
    +source('cpu.csv · dist.csv · extra.csv · gpu.csv · medians.csv'))

workers=ticks([r['threads'] for r in omp])
waves_cpu=math.ceil(N/T)+math.ceil(M/T)-1
page('Part A / shared memory','Why the tile boundary matters',
    intro(f'With {C} threads, grouping work into {T} × {T} tiles reduced the number of wave barriers from {N+M-1:,} to {waves_cpu}. The median fell from {ms(diag[-1])} ms to {ms(omp[-1])} ms.')
    +chart('01   OpenMP speedup','OpenMP threads','Speedup relative to sequential',
           [('Tiled',points(omp,'threads','speed')),('Cell diagonal',points(diag,'threads','speed'))],
           workers,yt(max(r['speed'] for r in omp+diag)))
    +head('Two rows, three diagonals or a pair of borders')
    +para('The sequential loop scans rows from left to right. It reads north and northwest from the previous row and west from the current row. Swapping two pointers after each row keeps the working table at O(M). A strictly greater score replaces the current best because traversal already follows row-major order.')
    +eq('H(i,j) = max { 0, NW + substitution, north − 6, west − 6 }')
    +para('For a cell wave d = i + j, rows range from max(1, d − M) to min(N, d − 1). North and west lie on d − 1 and northwest on d − 2. Each thread rotates private pointers after the implicit loop barrier. Three buffers suffice, but a short wave still requires every thread to wait.')
    +para('The tiled loop gives each thread a whole tile. A tile consumes the top and left edges and overwrites them with bottom and right scores. The old top-right value becomes the next tile’s corner. Tiles on one wave touch disjoint edge segments. Sequential inner loops repeatedly access a short contiguous row that can stay in cache.')
    +table(['Tile side T']+[r['tile'] for r in select('omp_tile')],
           [[f'{C} threads (ms)']+[ms(r) for r in select('omp_tile')]])
    +para(f'The independent tile sweep selected T = {T}. Smaller tiles require more barriers and more border updates. Larger tiles expose fewer independent blocks. At the chosen size the first and last waves each contain just one tile and the widest contains {min(math.ceil(N/T),math.ceil(M/T))}.')
    +source('cpu.csv · studies baseline, omp_tile and omp'))

page('Part B / message passing','Measuring the cost of a message',
    intro('Each rank owns a contiguous strip of columns. It generates all of sequence A and only its own slice of B. Remainder columns go to the first ranks. Empty ranks still participate in result collectives.')
    +head('One boundary per block row')
    +para('After computing B rows, a rank sends B right-edge values and the corner immediately above them to its right neighbor. The next block starts from the saved bottom row. A short last block sends only its valid values. Blocking sends move in one direction, so there is no circular wait.')
    +para('An unsigned sum reduction combines the checksums modulo 2³². An all-reduce first finds the largest score. Ranks holding that score contribute (i − 1)M + j − 1 in 64 bits and all others contribute the largest unsigned value. Taking the minimum implements row-major order even when a later rank wins on an earlier row.')
    +chart('02   Two-rank ping-pong on one socket','Message size in bytes · logarithmic scale','One-way time in µs · logarithmic scale',
           [('Median',list(zip(sizes,[t*1e6 for t in times]))),
            ('Local fit',[(n,(alpha+n*beta)*1e6) for n in small])],
           [(1,'1'),(16,'16'),(256,'256'),(4096,'4 KiB'),(65536,'64 KiB'),(2**20,'1 MiB'),(2**24,'16 MiB')],
           [(.1,'0.1'),(1,'1'),(10,'10'),(100,'100'),(1000,'1,000'),(10000,'10,000')],True,True)
    +para('After warm-up, two ranks exchanged each power-of-two payload from 1 byte to 16 MiB. One-way time is batch duration divided by twice the number of round trips. Each point is a median of five batches. Only one node was available.')
    +eq(f'T(n) = α + βn &nbsp; · &nbsp; α = {alpha*1e6:.3f} µs &nbsp; · &nbsp; β = {beta*1e9:.4f} ns/byte')
    +para(f'Unweighted least squares over the entire range gave α = {full_alpha*1e6:.3f} µs and β = {full_beta*1e9:.4f} ns/byte. The negative intercept is physically implausible. Large messages dominate that slope. The displayed fit uses 1 byte through 32 KiB, covering the pipeline’s largest message of {4*(4096+1):,} bytes.')
    +source('ping.csv · model.json · dist.csv'))

coarse=select('height')
fine=select('fine')
besth=fastest('height')
finebest=fastest('fine')
bh=besth['block']
modelx=sorted({r['block'] for r in heights})
page('Part B / performance model','Choosing a block height',
    intro(f'The model predicts a continuous optimum of {bstar:.1f} rows. The coarse sweep was fastest at B = {bh}, and the finer sweep reached its lowest median at B = {finebest["block"]}.')
    +para(f'For P = {P} equal strips, t<sub>c</sub> = T<sub>seq</sub>/(NM) = {1e9*tc:.3f} ns per cell. Define q = Mt<sub>c</sub>/P. A block needs C = qB seconds of computation. The boundary costs L = α + 4β(B + 1) because each score occupies four bytes.')
    +head('Pipeline fill, steady state and drain')
    +para('Assume identical ranks and charge each stage for computation plus a serialized handoff. The first block completes after PC + (P − 1)L. Each of the remaining K − 1 blocks adds C + L. For K = ⌈N/B⌉ this gives the following model, treating a short final block as full.')
    +eq('T(B) ≈ (K + P − 1)qB + (K + P − 2)[α + 4β(B + 1)]')
    +para('Relax K to N/B and set a = α + 4β. The terms depending on B are Na/B + [(P − 1)q + 4β(P − 2)]B. The derivative vanishes at the value below. The second derivative 2Na/B³ is positive.')
    +eq('B* = √{ Na / [(P − 1)q + 4β(P − 2)] } &nbsp; for P ≥ 2')
    +chart('03   Pipeline model against measurements','Rows per block B · logarithmic scale','Time in ms',
           [('Prediction',[(b,1000*predict(b)) for b in modelx]),
            ('Coarse',[(r['block'],1000*r['median']) for r in coarse]),
            ('Fine',[(r['block'],1000*r['median']) for r in fine])],
           ticks([2,4,8,16,32,64,128,256,512,1024,2048,4096]),
           yt(1000*max(max(predict(b) for b in modelx),max(r['median'] for r in heights))),True,False,216)
    +para(f'At B = {bh} the estimate was {1000*predict(bh):.2f} ms versus {ms(besth)} ms measured in the coarse sweep. The model omits collective costs, scheduling delays and variation in per-cell time. Transfers on different links can overlap. A partial last block also costs less than a full stage. Small B increases message count while large B lengthens the drain.')
    +source('cpu.csv · ping.csv · dist.csv · extra.csv · model.csv · model.json'))
w0=weak[0]['median']
split=fastest('hybrid_split')
original=select('hybrid')
page('Parts B and D2 / scaling','Ranks and threads on one socket',
    intro(f'At {C} workers pure MPI achieved {strong[-1]["speed"]:.2f}× speedup. One MPI rank with {C} OpenMP threads achieved {tuned[-1]["speed"]:.2f}×. The crossover depends on the worker count.')
    +chart('04a   Fixed work and fixed work per rank','MPI ranks','Speedup over matching sequential input',
        [('Strong',points(strong,'ranks','speed')),('Weak',points(weak,'ranks','speed'))],
        workers,yt(max(r['speed'] for r in strong+weak)),height=184)
    +chart('04b   Parallel efficiency','MPI ranks','Efficiency (%)',
        [('Strong',[(r['ranks'],100*r['eff']) for r in strong]),
         ('Weak',[(r['ranks'],100*r['eff']) for r in weak])],
        workers,yt(100*max(r['eff'] for r in strong+weak)),height=174)
    +para(f'Strong scaling holds N and M at {N:,}. Weak scaling holds N at {N:,} and sets M = 1,024P. Both graphs divide the corresponding sequential time by MPI time, with efficiency equal to speedup divided by P. The weak time ratio T₁/Tₚ at {C} ranks was {pct(w0/weak[-1]["median"])}. More stages lengthen the pipeline and add opportunities to wait for a slower core.')
    +table(['Workers','Strong ms','Weak ms','Hybrid ms','Hybrid speedup'],
          [[a['ranks'],ms(a),ms(b),ms(c),f'{c["speed"]:.2f}×'] for a,b,c in zip(strong,weak,tuned)])
    +para(f'D2 uses one rank on the only socket, a full-height block and T = {T}. The same worker counts apply to pure MPI. At two workers the hybrid took {ms(tuned[1])} ms against {ms(strong[1])} ms for MPI. At {C} workers the hybrid fell behind, consistent with tile barriers and short end waves. The default T = 64 took {ms(original[-1])} ms. Two ranks with {split["threads"]} threads each took {ms(split)} ms at T = 64 and B = 1,024.')
    +source('dist.csv · extra.csv · medians.csv'))

gpu_t=select('cuda','gpu/tiled')
gpu_o=select('cuda','gpu/optimized')
sizes_t=[r['tile'] for r in gpu_t]
ctl=select('control')
large_gpu=[r for r in scale+ctl if r['variant'].startswith('gpu/')]
def findgpu(mode,tile):
    return next(r for r in large_gpu if r['variant']=='gpu/'+mode and r['tile']==tile)
page('Part C / CUDA','From cell launches to tile launches',
    intro(f'On the smaller square, the best tiled and optimized medians differed by {abs(til["median"]-opt["median"])*1e6:.1f} µs. At the larger size, the results separated. A matched tile comparison helps isolate the effect of the code change.')
    +chart('05   Throughput by GPU kernel and tile side','Tile side T · logarithmic scale','GCUPS',
       [('Tiled',points(gpu_t,'tile','gcups')),('Optimized',points(gpu_o,'tile','gcups')),
        ('Naive reference',[(t,naive['gcups']) for t in sizes_t])],
       ticks(sizes_t),yt(max(r['gcups'] for r in gpu_t+gpu_o)),True)
    +head('Why the naive kernel falls behind')
    +para(f'One thread produces one cell using three global diagonals. The host launches N + M − 1 waves, or {N+M-1:,} at the smaller size and 199,999 at the larger one. Adjacent launches serialize in one stream. The shortest waves perform little work per launch. The horizontal reference shows the same untiled measurement at every T.')
    +para(f'Tiling reduces the wave count to ⌈N/T⌉ + ⌈M/T⌉ − 1. At side {N:,}, T = 16 requires {2*math.ceil(N/16)-1:,} launches and T = 256 requires {2*math.ceil(N/256)-1}. Larger tiles save launches but increase the number of barriers within a block and narrow the grid. The tiled throughput peaks at T = {til["tile"]}.')
    +head('Shared memory and reduction')
    +para('A block loads its north and west borders. One thread owns each local row and computes column j = d − i on local diagonal d. A block barrier makes writes visible before the next diagonal. Global storage holds tile borders, corners and a bounded set of reduction slots. The optimized path holds west and northwest in registers, caches B and groups the border writes across lanes.')
    +para('Warps combine score, position and sum using shuffle operations. One warp combines the warp winners. Each block updates its own slot, reused only by later launches in the same stream. A final kernel reduces all slots. Only the four result fields return to the CPU.')
    +table(['100,000 × 100,000','Tiled ms','Optimized ms','Tiled / optimized'],
           [[f'T = {t}',ms(findgpu('tiled',t)),ms(findgpu('optimized',t)),
             f'{findgpu("tiled",t)["median"]/findgpu("optimized",t)["median"]:.2f}×'] for t in (128,256)])
    +source('gpu.csv · extra.csv · large.csv · medians.csv'))

big_trace=read('nsys_large')
big_waves=read('nsys_waves_large')
def profstats(trace,raw,n):
    sample=trace[0]
    sm=int(sample['SMs'])
    work=[e for e in raw if e['kernel'] in ('tile_wave','diagonal')]
    block=int(work[0]['threads'])
    maxgrid=max(int(e['blocks']) for e in work)
    cap=sm*int(sample['max_warps_per_sm'])*int(sample['warp_size'])
    def median_ratio(a,b):
        return st.median(int(e[a])/int(e[b]) for e in trace)
    return [n,sample['mode'],int(sample['tile']),int(sample['launches']),maxgrid,
            median_ratio('active_ns','span_ns'),int(sample['thin_waves']),median_ratio('thin_ns','active_ns'),
            block,cap,st.median(int(e['span_ns'])/1e6 for e in trace)]
sp=profstats(prof,waves,N)
bp=profstats(big_trace,big_waves,100000)
bygrid=defaultdict(list)
for e in active:
    bygrid[int(e['blocks'])].append((int(e['end_ns'])-int(e['start_ns']))/1e3)
trend=[(g,st.median(v)) for g,v in sorted(bygrid.items())]
SM=med('SMs')
page('Part C / profiling','How much parallel work is available?',
    intro(f'The fastest kernel at {N:,} × {M:,} spent {pct(busy)} of its wave interval executing GPU kernels. Limited parallelism within each wave is a clearer constraint here than idle time between launches.')
    +chart('06   Duration versus width of a tile wave','Thread blocks in the wave','Median kernel time in µs',
           [('Tiled kernel',trend)],ticks([1]+list(range(8,sp[4]+1,8))),yt(max(y for x,y in trend)),height=202)
    +para(f'Nsight Systems recorded five CUDA-only traces per size. Each point groups kernel durations by grid width across traces. The GPU has {SM} streaming multiprocessors (SMs). The {sp[6]} waves with fewer than {SM} blocks consumed {pct(thin)} of active kernel time. Increasing width initially adds many cells at little extra cost.')
    +table(['Input side','Kernel','T','Waves','Peak blocks','Active share','Span (ms)'],
        [[fmt(z[0]),z[1],z[2],fmt(z[3]),z[4],pct(z[5]),f'{z[10]:.3f}'] for z in (sp,bp)])
    +head('A bound on resident work')
    +para(f'At the small input’s widest wave the grid contains {sp[4]} × {sp[8]} = {fmt(sp[4]*sp[8])} threads. The hardware limit is {fmt(sp[9])} threads across all SMs. Even perfect placement would fill at most {pct(sp[4]*sp[8]/sp[9])} of those slots. Within each tile many lanes also wait at barriers while the local diagonal grows and shrinks.')
    +para(f'At the larger size, the widest wave contains {bp[4]} blocks. Only {bp[6]} of {bp[3]} launches have fewer blocks than SMs, accounting for {pct(bp[7])} of active time. Larger grids offer more work to hide synchronization latency. The active share leaves {pct(1-bp[5])} of the span between kernels.')
    +note('Span covers the first through last wave, excluding setup and the final reduction. Active share sums the durations in the single stream and divides by span. Traces show scheduling gaps and grid sizes. They cannot establish DRAM saturation or measured instruction stalls. Unprofiled event times determine the speedups. Tracing adds overhead, especially on the larger run.')
    +source('nsys.csv · nsys_waves.csv · nsys_large.csv · nsys_waves_large.csv'))


names={r['variant']:label for label,_,r in summary}
large_rows=sorted(scale,key=lambda r:list(names).index(r['variant']))
assert len(large_rows)==8 and len(big_trace)==5
big_winner=fastest('scale')
def mem(r):
    return f"{r['device']/1024:.1f}" if r['device'] else '—'
page('Validation / hardware','Ten billion cells, one result',
    intro(f'All eight implementations returned score <b>{p1[0]}</b> at <b>({fmt(p1[1])}, {fmt(p1[2])})</b> with checksum <b>{fmt(p1[3])}</b> on the 100,000 × 100,000 input. The fastest median was {ms(big_winner)} ms.')
    +table(['Version','Median s','Range (s)','GCUPS','Speedup','Host MiB','GPU KiB'],
         [[names[r['variant']],f"{r['median']:.3f}",f"{r['minimum']:.3f}–{r['maximum']:.3f}",
           f"{r['gcups']:.2f}",f"{r['speed']:.2f}×",f"{r['peak']/1024:.2f}",mem(r)] for r in large_rows])
    +para(f'The large comparison uses {C} workers for parallel CPU versions, B = {bh} for MPI, T = 256 for CPU tiles and one full-height block for the hybrid. CUDA uses T = 128 for tiled and T = 256 for optimized. Ranges span all five observations. The sequential runs varied most in absolute time. No samples were discarded.')
    +para('Host memory is the largest peak working set across all runs and, for MPI, across ranks. GPU memory counts simultaneously live application buffers, excluding runtime context and on-chip storage. The two sequences and score borders together require O(N + M) space. No timed implementation stores the full matrix.')
    +head('Checks and experimental conditions')
    +para(f'{len(tests)} correctness checks passed. Each version matched the four published ID 0 answers. An independent small-table oracle checked rectangular cases, all scoring classes and zero scores. A zero maximum selects the first interior cell (1, 1). Every timed result was checked against the sequential result for that same ID and size.')
    +para(f'{escape(hw["OS"])} · {escape(hw["CPU"])} · {C} physical cores, {hw["Threads"]} logical processors and {int(float(hw["RAM"]))/2**30:.2f} GiB accessible RAM. GPU and driver were {escape(hw["GPU"])}.')
    +para(f'{escape(hw["GCC"])} with <code>{escape(hw["CPUFlags"])}</code>. {escape(hw["MPI"])} used shared memory without pinning. {escape(hw["CUDA"])} with <code>{escape(hw["GPUFlags"])}</code>. {escape(Path("logs/nsys_version.txt").read_text().strip())}.')
    +source('extra.csv · large.csv · hardware.txt · test_cpu.csv · test_dist.csv · test_gpu.csv'))

page('Appendix / disclosure','AI usage statement',
    intro('OpenAI Codex assisted with the implementation, experiments and preparation of this report. The project ID came from the student. Measurements came from programs executed on the local Windows laptop.')
    +head('Scope of assistance')
    +para('Codex read the assignment, wrote the C++ and CUDA sources, and prepared the build scripts and correctness tests. It implemented the sequential, OpenMP, MPI and CUDA versions and selected the MPI + OpenMP extension. It also set up portable development tools, ran the benchmarks and extracted CUDA kernel timing data from Nsight Systems.')
    +para('Codex helped derive the pipeline model, fit the communication constants and generate plots from the recorded observations. It drafted the analysis, this disclosure and a separate defense study guide. The repository contains the scripts, measurements and intermediate calculations needed to check those outputs.')
    +head('A mistake and how it was detected')
    +para('Codex initially assumed that a working MPI installation could launch ranks from the normal Windows project path. The launcher printed its version correctly, but a two-process test failed with a file lookup error for the Hydra helper. The helper was present on disk.')
    +para('The project path contained a non-ASCII character. Repeating the same small run with the Windows short path produced both expected outputs. The environment script now resolves that path before starting MPI. The profiling script also sets the working directory explicitly because Nsight failed to parse the original path.')
    +head('How the results can be checked')
    +para('The reference checks use the published examples and an independently written small-table calculation. The performance scripts compare all four output fields with the sequential program before accepting a measurement. The model log retains both fits, including the physically implausible full-range latency estimate.')
    +note('The timing data cover one computer. The report makes no claim about inter-node performance. The Git history records the actual development session. An oral explanation and a live code change are separate parts of the assessment.'))

css='''
@page {size:A4;margin:0}
* {box-sizing:border-box}
body {margin:0;background:#edf2f3;color:#132e41;font-family:Arial,sans-serif;font-size:10.4pt;line-height:1.43;
      -webkit-print-color-adjust:exact;print-color-adjust:exact}
section {position:relative;width:210mm;height:297mm;padding:14mm 16mm 16mm;margin:6mm auto;
         background:#fff;break-after:page}
section:last-child {break-after:auto}
header,footer {display:flex;align-items:center;color:#4b6472;font-size:8.4pt;letter-spacing:1.1px}
header {border-top:3px solid #0b7368;padding:9px 0 10px;gap:15px}
header b {color:#066960}
header em {margin-left:auto;font-style:normal;font-weight:bold}
footer {position:absolute;bottom:10mm;left:16mm;right:16mm;letter-spacing:.15px;
        justify-content:space-between;padding-top:7px;border-top:1px solid #c4d2d6}
h1 {font-size:22pt;line-height:1.12;letter-spacing:-.75px;margin:10px 0 13px}
h2 {font-size:13pt;line-height:1.2;letter-spacing:-.15px;margin:16px 0 6px}
p {margin:7px 0}
.intro {font-size:12pt;color:#304f63;line-height:1.42;margin-bottom:15px}
code {font-size:9pt;overflow-wrap:anywhere}
table {font-size:9.2pt;line-height:1.25;width:100%;border-collapse:collapse;margin:10px 0;
       font-variant-numeric:tabular-nums}
td,th {text-align:right;padding:6px 7px;border-bottom:1px solid #d5e0e5;white-space:nowrap}
td:first-child,th:first-child {text-align:left;font-weight:bold}
th {background:#1b3d50;color:#fff;font-size:8.5pt}
tbody tr:nth-child(even) {background:#f2f6f7}
.facts {display:flex;gap:24px;border-top:1px solid #b2cdc7;border-bottom:1px solid #b2cdc7;
        padding:14px 0;margin:15px 0 20px}
.facts div {flex:1}
.facts strong {display:block;color:#006d62;font-size:19pt;letter-spacing:-.5px}
.facts span {font-size:9.5pt;color:#405c6b}
.eq,.note {padding:9px 13px;margin:12px 0;background:#edf6f4;border-left:3px solid #087a70}
.eq {font-family:Cambria,Georgia,serif;font-size:12pt;font-weight:bold;text-align:center}
.note {font-size:10pt;line-height:1.4}
figure {margin:12px 0 11px;padding:7px 10px 6px;border:1px solid #d8e2e4;border-radius:5px}
figure b {display:block;font-size:10.5pt;margin:0 0 5px}
svg {display:block;width:100%}
.source {color:#506a77;font-size:8.6pt;line-height:1.3;margin-top:12px}
@media print {body {background:white}section {margin:0}}
'''
doc='<!doctype html><html lang="en"><meta charset="utf-8"><title>Wavefronts at Scale | CE-403 · ID 5</title><style>'+css+'</style><body>'+''.join(pages)+'</body></html>'
html=(out/'report.html').resolve()
html.write_text(doc,encoding='utf-8')
browser=os.environ.get('CHROME') or next((exe for exe in (
    shutil.which('chromium'),shutil.which('google-chrome'),shutil.which('chromium-browser'),
    r'C:\Program Files\Google\Chrome\Application\chrome.exe',
    r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe') if exe and Path(exe).is_file()),None)
if browser:
    pdf=(out/'CE403-ID5.pdf').resolve()
    cmd=[browser,'--headless','--no-first-run','--disable-background-networking','--disable-sync',
         '--disable-gpu','--no-pdf-header-footer','--disable-extensions',
         '--user-data-dir='+str(Path('bin/report-browser').resolve()),
         '--print-to-pdf='+str(pdf),html.as_uri()]
    subprocess.run(cmd,check=True,timeout=90)
    assert pdf.is_file()
    print('Report:',pdf)
else:
    print('HTML ready. Set CHROME to a Chromium executable for PDF export.')
