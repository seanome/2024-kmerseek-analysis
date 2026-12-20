import csv, math, subprocess, sys
from pathlib import Path
# No flag: rebuild Figure 1 v14 byte for byte (verify.py checks this).
# --panel a: write panel a alone as Figure1a-v15 with the v15 fixes; nothing else is written.
V15='--panel' in sys.argv and sys.argv[sys.argv.index('--panel')+1:][:1]==['a']
from html import escape
from statistics import median
# One colour, one meaning, across all four panels (Okabe-Ito, per the seanome-style skill).
ink='#152d40'; muted='#465d6e'; line='#d1dce2'
hyd='#E69F00'; pol='#56B4E9'  # residue classes: hydrophobic, polar
hpc='#CC79A7'; teal='#009E73'; red='#D55E00'  # alphabets H/P, Dayhoff6, Cys2 (Protein20 is ink)
bh1c=ink  # UniProt BH1 motif: drawn as an outline box with no fill, so it shares no colour with a data class
seedc='#F0E442'; seedline='#b8ab00'  # exact seed (fill) and extension (outline)
if V15:
 # v15: seed and extension use the HP alphabet's pink, so no yellow sits next to hydrophobic gold.
 seedc='#F3DDE9'; seedline=hpc  # seed: light pink fill, pink outline; extension: pink outline, no fill
extfill='none' if V15 else 'white'
runc='#5a5a5a'; kac='#b0b0b0'  # E-value methods: run, Karlin-Altschul; step-adjusted is white with a runc outline
ICON={'search': 'M784-120 532-372q-30 24-69 38t-83 14q-109 0-184.5-75.5T120-580q0-109 75.5-184.5T380-840q109 0 184.5 75.5T640-580q0 44-14 83t-38 69l252 252-56 56ZM380-400q75 0 127.5-52.5T560-580q0-75-52.5-127.5T380-760q-75 0-127.5 52.5T200-580q0 75 52.5 127.5T380-400Z', 'database': 'M480-120q-151 0-255.5-46.5T120-280v-400q0-66 105.5-113T480-840q149 0 254.5 47T840-680v400q0 67-104.5 113.5T480-120Zm0-479q89 0 179-25.5T760-679q-11-29-100.5-55T480-760q-91 0-178.5 25.5T200-679q14 30 101.5 55T480-599Zm0 199q42 0 81-4t74.5-11.5q35.5-7.5 67-18.5t57.5-25v-120q-26 14-57.5 25t-67 18.5Q600-528 561-524t-81 4q-42 0-82-4t-75.5-11.5Q287-543 256-554t-56-25v120q25 14 56 25t66.5 18.5Q358-408 398-404t82 4Zm0 200q46 0 93.5-7t87.5-18.5q40-11.5 67-26t32-29.5v-98q-26 14-57.5 25t-67 18.5Q600-328 561-324t-81 4q-42 0-82-4t-75.5-11.5Q287-343 256-354t-56-25v99q5 15 31.5 29t66.5 25.5q40 11.5 88 18.5t94 7Z'}
s=['<svg xmlns="http://www.w3.org/2000/svg" width="183mm" height="213.195mm" viewBox="0 0 1200 1398">']
def t(x,y,v,z=21,c=ink,b=0,a='start',mono=False):
 f='Liberation Mono' if mono else 'Liberation Sans'
 if V15:f+=', Courier New, monospace' if mono else ', Arial, sans-serif'  # same letter widths
 s.append(f'<text x="{x}" y="{y}" font-family="{f}" font-size="{z}" font-weight="{700 if b else 400}" fill="{c}" text-anchor="{a}">{escape(str(v))}</text>')
def l(x,y,u,v,c=line,w=1.5,d=''):
 s.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{d or "none"}"/>')
def r(x,y,w,h,c):
 s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
def box(x,y,w,h,fill,stroke,sw=2):
 s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
def icon(name,x,y,size=20,c=ink):
 # Material Symbols Outlined (Apache 2.0), 960-unit viewBox with y from -960 to 0.
 s.append(f'<path transform="translate({x} {y}) scale({size/960}) translate(0 960)" d="{ICON[name]}" fill="{c}"/>')
def ring(x,y,c,r=6):
 s.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="white" stroke="{c}" stroke-width="2.4"/>')
def dot(x,y,c,r=6):
 s.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')
def title(x,y,label,txt):
 s.append(f'<g id="panel-{label}">')
 if V15:t(x,y,label,18.5,ink,1);t(x+24,y,txt,26,ink,1)  # panel letter 18.5 units = 8 pt
 else:t(x,y,label,32,ink,1);t(x+38,y,txt,26,ink,1)
def end():s.append('</g>')
r(0,0,1200,1398,'white')
title(18,36,'a','Kmerseek extends an exact seed in a reduced alphabet')
q='QCPMSYGRLIGLISFGGFV';h='RDGVNWGRIVAFFEFGGVM'
hp=['AFGILMPVWY','CDEHKNQRST']
def enc(q):return ''.join('H' if x in hp[0] else 'P' for x in q)
assert enc(q)==enc(h) and sum(x==y for x,y in zip(q,h))==5
def tiles(x,y,word,w=18):
 for j,c in enumerate(word):
  r(x+j*w,y-19,w-1,25,hyd if c=='H' else pol)
  t(x+j*w+w/2-.5,y,c,min(19,w*1.4),ink,1,'middle',True)
proteins=open("proteins.txt").read().splitlines()
assert [len(p) for p in proteins]==[280,239]
# 1-based CED-9 coordinates, with BCL2 position = CED-9 position - 24.
A,B=map(enc,proteins)
def same(i):return A[i-1]==B[i-25]
k=17; C=2; X=8
scores={i:k for i in range(163,180)}
assert all(map(same,scores))
def walk(i,d):
 best=score=k; peak=i
 while score>best-X:
  i+=d
  assert 25<=i<=min(len(A),len(B)+24)
  score+=1 if same(i) else -C
  scores[i]=score
  if score>best:peak=i;best=score
 return peak,i
left,lo=walk(163,-1)
right,hi=walk(179,1)
N=right-left+1;M=sum(same(i) for i in range(left,right+1));S=M-C*(N-M)
assert (lo,left,right,hi,N,M,S)==(156,163,188,192,26,24,20)
assert S==scores[left]+scores[right]-k
if V15:
 # Identical residues next to HP matches, counted from the UniProt FASTA, position by position with no gaps.
 fasta=Path(__file__).resolve().parents[2]/'data/fig1_ced9_bcl2/ced9_P41958_bcl2_P10415.fasta'
 records=[]
 for row in fasta.read_text().splitlines():
  if row.startswith('>'):records.append('')
  else:records[-1]+=row.strip()
 assert records==proteins,'proteins.txt differs from the FASTA'
 def counts(a0,a1,b0,b1):
  a,b=proteins[0][a0-1:a1],proteins[1][b0-1:b1];assert len(a)==len(b)
  return len(a),sum(x==y for x,y in zip(a,b)),sum(x==y for x,y in zip(enc(a),enc(b)))
 _,bh1_ident,bh1_same=counts(160,179,136,155);_,kept_ident,kept_same=counts(left,right,left-24,right-24)
 assert (bh1_ident,bh1_same,kept_ident,kept_same)==(5,18,5,24) and kept_same==M
 with open('Figure1a-v15-values.tsv','w') as out:
  print('region','CED9','BCL2','columns','identical','same_HP_class','source',sep='\t',file=out)
  for name,a0,a1,b0,b1 in [('BH1 motif',160,179,136,155),('kept region',left,right,left-24,right-24)]:
   print(name,f'{a0}-{a1}',f'{b0}-{b1}',*counts(a0,a1,b0,b1),'data/fig1_ced9_bcl2/ced9_P41958_bcl2_P10415.fasta',sep='\t',file=out)
with open('extension.tsv','w') as out:
 print('CED9','BCL2','CED9_AA','BCL2_AA','CED9_HP','BCL2_HP','score','seed','retained','stop',sep='\t',file=out)
 for i in sorted(scores):print(i,i-24,proteins[0][i-1],proteins[1][i-25],A[i-1],B[i-25],scores[i],163<=i<=179,left<=i<=right,i in (lo,hi),sep='\t',file=out)
for x,txt in [(18,'1   Encode each protein'),(304,'2   Extend a shared 17-mer in both directions'),(924,'3   Map the match to BH1')]:t(x,80,txt,20,ink,1)
for i,(name,seq) in enumerate(zip(['CED-9','BCL2'],proteins)):
 y=130+i*106
 t(18,y,name,19,ink,1);t(224,y+29,'…',18)
 icon(['search','database'][i],88,y-16,20)
 t(113,y,['Query','Target, in a database'][i],16,muted)
 for j,c in enumerate(seq[:10]):t(27.5+20*j,y+29,c,21,ink,0,'middle',True)
 tiles(18,y+60,enc(seq[:10]),20)
 t(224,y+60,'…',18)
for i,(c,word) in enumerate([('H','Hydrophobic'),('P','Polar')]):
 tiles(18,350+33*i,c,23);t(51,350+33*i,word,18)
t(18,429,'Lehninger HP alphabet' if V15 else 'Lehninger H/P alphabet',17,muted)
if V15:
 # Legend for the row between the two HP rows: a tick where the classes match, × where they differ.
 l(27,449,27,458,ink,2);t(40,458,'same class',16)
 t(27,483,'×',17,ink,1,'middle');t(40,482,'different class',16)
w=13.5
pos=lambda i:398+w*(i-lo)
Y=lambda v:261-(v-8)*10
t(304,116,'Score',17,ink,1)
s.append(f'<rect x="{pos(162.5)}" y="130" width="{k*w}" height="143" fill="{seedc}"'+('/>' if V15 else ' fill-opacity="0.45"/>'))
for v in [8,12,16,20]:
 l(pos(lo)-7,Y(v),pos(hi)+7,Y(v),line,1)
 t(378,Y(v)+5,v,15,muted,0,'end')
if V15:
 # The trace is flat over the seed because the starting score, 17, already counts its 17 matches.
 t(pos(171),198,'Exact seed:',16,ink,1,'middle');t(pos(171),216,'17 matches = 17 points',16,ink,1,'middle')
 t(pos(lo),116,'+1 match     −2 mismatch     X = 8',17,ink,1)
else:
 t(pos(171),154,'Exact seed',17,ink,1,'middle')
 for side,start in [(-1,163),(1,179)]:
  a=pos(start);b=a+side*65
  l(a,111,b,111,ink,2)
  l(b,111,b-side*8,106,ink,2);l(b,111,b-side*8,116,ink,2)
 t(pos(171),116,'17 H/P matches',16,ink,1,'middle')
for i in [lo,hi]:l(pos(i),130,pos(i),275,ink,2,'2 3')
for i in range(lo,hi):l(pos(i),Y(scores[i]),pos(i+1),Y(scores[i+1]),hpc,3)
def head(x,y,dx,dy,c=hpc,L=12,W=5.5):
 # Filled arrowhead whose tip is at (x, y), pointing along (dx, dy).
 n=math.hypot(dx,dy);ux,uy=dx/n,dy/n;bx,by=x-ux*L,y-uy*L
 s.append(f'<polygon points="{x:.2f},{y:.2f} {bx-uy*W:.2f},{by+ux*W:.2f} {bx+uy*W:.2f},{by-ux*W:.2f}" fill="{c}"/>')
if V15:
 # Extension runs outward from the seed: one arrowhead on each side, centred on one step of the trace.
 s.append('<g id="extension-arrows">')
 for a,b in [(159,158),(183,184)]:
  xa,ya,xb,yb=pos(a),Y(scores[a]),pos(b),Y(scores[b])
  head((xa+xb)/2+(xb-xa)*.25,(ya+yb)/2+(yb-ya)*.25,xb-xa,yb-ya)
 end()
for i in [left,right]:
 l(pos(i),Y(scores[i]),pos(i),276,'#b9c4cb',1.2)
 ring(pos(i),Y(scores[i]),hpc,5.8)
 t(pos(i),Y(scores[i])-12,scores[i],16,ink,1,'middle')
# UniProt BH1 annotations share columns on this ungapped alignment.
bh1 = ((160,179),(136,155))
assert tuple(i+24 for i in bh1[1]) == bh1[0]
assert bh1[0][1]-bh1[0][0]+1 == 20
s.append('<g id="bh1-alignment">')
for j,(start,finish) in enumerate(bh1):
 x=pos(start+24*j-.5)
 width=(finish-start+1)*w
 box(x,[297,397][j],width,20,'none',bh1c,2)
box(x,420,width,20,'none',bh1c,2)
t(x+width/2,435,'BH1 motif (20 aa)',16,ink,1,'middle')
end()
if V15:t(x+width/2,459,f'{bh1_ident} of 20 identical, {bh1_same} of 20 same HP class',16,ink,0,'middle')
for i in range(lo,hi+1):
 x=pos(i);keep=left<=i<=right
 for j,seq in enumerate(proteins):
  y=[313,413][j];z=[342,384][j]
  aa1=seq[i-1-j*24];c=enc(aa1)
  t(x,y,aa1,17,ink if keep or bh1[0][0]<=i<=bh1[0][1] else '#758796',0,'middle',True)
  if keep:tiles(x-w/2+.5,z,c,w)
  else:t(x,z,c,16,muted,0,'middle',True)
 if same(i):l(x,352,x,361,ink if keep else line,2)
 else:t(x,362,'×',17,ink if keep else muted,1,'middle')
hpname='HP' if V15 else 'H/P'
for y,name in [(313,'CED-9'),(342,'CED-9 '+hpname),(384,'BCL2 '+hpname),(413,'BCL2')]:t(294,y,name,16,ink,1)
box(pos(left-.5),278,N*w,7,extfill,seedline,1.6)
if V15:box(pos(162.5),278,k*w,7,seedc,seedline,1.6)
else:r(pos(162.5),278,k*w,7,seedc)
t(294,286,'Kept',16,ink,1)
if V15:
 # Legend row 24 units lower; the scoring rule now sits above the score plot.
 ring(305,482,hpc,5);t(317,488,'Best endpoint',16)
 l(440,473,440,492,ink,2,'2 3');t(452,488,'X-drop stop',16)
 l(562,482,590,482,hpc,3);head(598,482,1,0);t(608,488,'Direction of extension',16)
else:
 ring(305,458,hpc,5);t(317,464,'Best endpoint',16)
 l(452,449,452,468,ink,2,'2 3');t(464,464,'X-drop stop',16)
 t(592,464,'+1 match     −2 mismatch     X = 8',17,ink,1)
x0=928;scale=.78
a=x0+(left-1)*scale;b=x0+(left-25)*scale;ww=N*scale
s.append(f'<polygon points="{a},162 {a+ww},162 {b+ww},249 {b},249" fill="{line}" fill-opacity="0.6" stroke="none"/>')
for name,n,start,x,y,bh in [('CED-9',280,left,a,162,160),('BCL2',239,left-24,b,249,136)]:
 direction=-1 if name=='CED-9' else 1
 assert start-bh==3 and bh+19==start+k-1
 l(x0,y,x0+n*scale,y,muted,4)
 box(x,y-7,ww,14,extfill,seedline,1.6);box(x,y-7,k*scale,14,seedc,seedline,1.6)
 box(x0+(bh-1)*scale,y+direction*15-5,20*scale,10,'none',bh1c,1.8)
 ty=y+direction*38+6
 t(x0,ty,name,19,ink,1)
 t(x0+72,ty,f'BH1 {bh}–{bh+19}',18,bh1c,1)
 t(x0+n*scale+6,y+6,n,16,muted)
 t(x0,y-direction*24+6,f'{start}–{start+N-1}',17,ink,1)
for i,(fill,edge,txt) in enumerate([('none',bh1c,'BH1 motif (20 aa)'),(seedc,seedline,'Exact seed (17 aa)'),(extfill,seedline,'Extension (+9 aa)')]):
 box(937,314+i*26,14,11,fill,edge,1.6);t(961,326+i*26,txt,17,ink)
if V15:
 t(1050,410,f'{M} of {N} HP matches',19,ink,1,'middle')
 t(1050,436,f'{kept_ident} of {N} identical',17,ink,0,'middle')
 t(1050,470,'S = 24 − 2 × 2 = 20',20,ink,1,'middle')
 end()
 # Panel a alone, 506 units tall (24 more than in v14), at the same 0.1525 mm per unit.
 out='\n'.join(['<svg xmlns="http://www.w3.org/2000/svg" width="183mm" height="77.165mm" viewBox="0 0 1200 506">','<rect x="0" y="0" width="1200" height="506" fill="white"/>']+s[2:]+['</svg>'])
 Path('Figure1a-v15.svg').write_text(out)
 if '--svg-only' not in sys.argv:
  for opt in [['--export-filename=Figure1a-v15.pdf'],['--export-filename=Figure1a-v15.png','--export-width=4320']]:
   subprocess.run(['inkscape','Figure1a-v15.svg']+opt,check=True)
 sys.exit()
t(1050,412,'24 of 26 H/P matches',19,ink,1,'middle')
t(1050,446,'S = 24 − 2 × 2 = 20',20,ink,1,'middle')
end();l(18,477,1182,477)
subprocess.run([sys.executable,'panel_b.py','--preview'],check=True)
panel=Path('Figure1b-preview.svg').read_text()
s.append('<g transform="translate(0 478)">'+panel[panel.index('<g id="panel-b"'):panel.index('</svg>')]+'</g>')
s.append('<g transform="translate(0 390)">')
l(18,575,1182,575)
aa={a:int(n) for a,n,f in list(csv.reader(open('aa.tsv'),delimiter='\t'))[1:]}
groups=[list(sorted(aa)),['C','AGPST','DENQ','HKR','ILMV','FWY'],hp,['C','ADEFGHIKLMNPQRSTVWY']]
names=['Protein20','Dayhoff6','H/P','Cys2'];cols=[ink,teal,hpc,red]
bits=[]
for g in groups:
 p=[sum(aa[c] for c in a)/sum(aa.values()) for a in g]
 bits.append(-sum(v*math.log2(v) for v in p))
title(18,616,'c','How long is a 29.2-bit k-mer?')
t(18,650,'Independent draws from Swiss-Prot residue frequencies',19,muted)
X=lambda k:88+k*14
Y=lambda v:923-v*6.45
for v in [0,10,20,30,40]:
 y=Y(v);l(88,y,536,y);t(74,y+6,v,18,muted,0,'end')
for k in range(0,33,4):t(X(k),949,k,18,muted,0,'middle')
t(310,986,'k-mer length (residues)',21,ink,0,'middle')
s.append('<g transform="translate(28,796) rotate(-90)">');t(0,0,'Mean bits per k-mer',20,ink,0,'middle');end()
target=bits[0]*7
l(88,Y(target),536,Y(target),'#8c9ba5',1.8,'7 5')
for i,B in enumerate(bits):
 k=round(target/B);stop=min(32,38/B);print(names[i],B,k)
 l(X(0),Y(0),X(stop),Y(stop*B),cols[i],4)
 if i<3:
  dot(X(k),Y(B*k),cols[i],7)
  t(X(k)-18,Y(B*k)-14,k,21,cols[i],1,'end')
for x,y,i in [(94,693,0),(243,794,1),(383,837,2),(281,892,3)]:
 t(x,y,names[i]+('   k = 276 →' if i==3 else ''),19,cols[i],1)
end()
l(587,600,587,992)
from pathlib import Path
import sys
fresh='--v060' in sys.argv
prefix='Figure1-v060' if fresh else 'Figure1-v14'
ticks=[.01,.1,1,10,100]
methods=['region_run_evalue','region_ka_evalue']
if fresh:
 data=[]
 for slug in Path('tasks.txt').read_text().splitlines():
  for method in methods:
   name=f'kmerseek.{slug}.by_{method}'
   for row in csv.DictReader(open(f'curves/{name}.evalue_check.tsv'),delimiter='\t'):
    assert int(row['n_queries'])==5713
    data.append(dict(row,name=name))
else:
 data=list(csv.DictReader(open('check.tsv'),delimiter='\t'))
D={}
for row in data:
 name,_,method=row['name'].partition('.by_')
 e=float(row['reported_evalue'])
 if method in methods and int(row['n_hits_with_score']) and e in ticks:
  assert abs(int(row['n_fp'])/5713-float(row['measured_fp_per_query']))<1e-8
  D[name,method,e]=int(row['n_fp'])/5713/e
settings=sorted({n for n,m,e in D if all((n,v,x) in D for v in methods for x in ticks)})
assert settings
if not fresh:assert len(settings)==22
with open(prefix+'-values.tsv','w') as out:
 print('setting','cutoff','run_ratio','ka_ratio',sep='\t',file=out)
 for name in settings:
  for e in ticks:print(name,e,*[D[name,m,e] for m in methods],sep='\t',file=out)
title(610,616,'d','E-value calibration')
def mark(x,y,i):
 if i==0:dot(x,y,runc,5.6)
 elif i==3:r(x-5,y-5,10,10,runc)
 elif i==1:r(x-5,y-5,10,10,kac)
 else:box(x-5,y-5,10,10,'white',runc,1.6)
def legend(x,y,i,label):
 mark(x,y-6,i);t(x+11,y,label,17)
version='0.6.0-rc1' if fresh else '0.5.0'
center=930 if fresh else 798
t(center,656,'SCOPe40  ·  v'+version,20,ink,1,'middle')
t(center,683,f'{len(settings)} settings, 5,713 queries',18,muted,0,'middle')
legend(center-111,717,0,'Run');legend(center-40,717,1,'Karlin–Altschul')
if not fresh:
 t(1065,656,'Shuffled decoys  ·  v0.6',20,ink,1,'middle')
 t(1065,683,'25 queries, E ≤ 10',18,muted,0,'middle')
 legend(958,717,3,'Run');legend(1021,717,2,'Step-adjusted')
 l(938,636,938,992)
Y=lambda v:912-v*153
for v in [0,.25,.5,.75,1]:
 y=Y(v);t(666,y+6,f'{v:g}',17,muted,0,'end')
 for a,b in ([(678,1170)] if fresh else [(678,921),(952,1182)]):
  l(a,y,b,y,'#8c9ba5' if v==1 else line,1.6,'6 4' if v==1 else '')
s.append('<g transform="translate(613,834) rotate(-90)">');t(0,0,'Observed / expected',19,ink,0,'middle');end()
for i,m in enumerate(methods):
 pts=[]
 for j,e in enumerate(ticks):
  x=center+(j-2)*(108 if fresh else 52)
  vals=[D[n,m,e] for n in settings]
  y=Y(median(vals))
  assert y>=730,'Expand calibration axis'
  if not i:t(x,939,f'{e:g}',17,muted,0,'middle')
  if pts:l(*pts[-1],x,y,[runc,kac][i],2.6)
  pts.append((x,y))
  if e==1:print(m,median(vals),sum(.5<=v<=2 for v in vals))
 for x,y in pts:mark(x,y,i)
t(center,977,'E-value cutoff',20,ink,0,'middle')
if not fresh:
 for j,a in enumerate(csv.DictReader(open('decoys.tsv'),delimiter='\t')):
  x=986+j*78
  for i,m in enumerate(['run','step']):
   n=int(a[m]);y=Y(n/240);xx=x+(-12 if not i else 12)
   (r(xx-10,y,20,912-y,runc) if not i else box(xx-9,y+1,18,910-y,'white',runc,2))
  t(x,939,a['alphabet'],16,ink,0,'middle');t(x,966,'k = '+a['k'],17,muted,0,'middle')
end()
end()
open(prefix+'.svg','w').write('\n'.join(s+['</svg>']))
# Copy for Adobe Illustrator: same artwork with the fonts installed on macOS.
# Liberation Sans/Mono have the same letter widths as Arial/Courier New, so nothing moves.
open(prefix+'-illustrator.svg','w').write('\n'.join(s+['</svg>']).replace('Liberation Sans','Arial').replace('Liberation Mono','Courier New'))
if '--svg-only' not in sys.argv:
 for opt in [['--export-filename='+prefix+'.pdf'],['--export-filename='+prefix+'.png','--export-width=4320']]:
  subprocess.run(['inkscape',prefix+'.svg']+opt,check=True)
