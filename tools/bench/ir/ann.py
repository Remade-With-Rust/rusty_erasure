# ann.py <bin> <hist> [fnregex [topN]] : per-function totals, or annotated asm
import re,subprocess,sys,collections
b,h=sys.argv[1:3]; cnt={int(l.split()[0],16):int(l.split()[1]) for l in open(h)}
T=collections.Counter();fn='';rows=[]
for l in subprocess.run(['objdump','-d','--no-show-raw-insn','-C',b],capture_output=True,text=True).stdout.splitlines():
    m=re.match(r'[0-9a-f]+ <(.*)>:',l)
    if m: fn=m[1]; continue
    m=re.match(r'\s+([0-9a-f]+):\s+(.*)',l)
    if m:
        a=int(m[1],16)
        if a in cnt: T[fn]+=cnt[a]; rows.append((fn,a,cnt[a],m[2]))
tot=sum(cnt.values())
if len(sys.argv)<4:
    print('total',tot,'unattributed',tot-sum(T.values()))
    for f,n in T.most_common(14): print(f'{n:9d} {100*n/tot:5.1f}% {f[:110]}')
else:
    r=re.compile(sys.argv[3]); lo=int(sys.argv[4]) if len(sys.argv)>4 else 1
    for f,a,n,t in rows:
        if r.search(f) and n>=lo: print(f'{n:8d} {a:x} {t[:100]}')
