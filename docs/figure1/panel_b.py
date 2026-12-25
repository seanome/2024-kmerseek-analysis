import csv, math, subprocess
from html import escape
from statistics import median
# One colour, one meaning, across all four panels (Okabe-Ito, per the seanome-style skill).
ink='#152d40'; muted='#465d6e'; line='#d1dce2'
hyd='#E69F00'; pol='#56B4E9'  # residue classes: hydrophobic, polar
hpc='#CC79A7'; teal='#009E73'; red='#D55E00'  # alphabets H/P, Dayhoff6, Cys2 (Protein20 is ink)
bh1c='#0072B2'  # UniProt BH1 motif
seedc='#F0E442'; seedline='#b8ab00'  # exact seed (fill) and extension (outline)
runc='#5a5a5a'; kac='#b0b0b0'  # E-value methods: run, Karlin-Altschul; step-adjusted is white with a runc outline
s=['<svg xmlns="http://www.w3.org/2000/svg" width="183mm" height="73.505mm" viewBox="0 0 1200 482">']
def t(x,y,v,z=21,c=ink,b=0,a='start',mono=False):
 f='Liberation Mono' if mono else 'Liberation Sans'
 s.append(f'<text x="{x}" y="{y}" font-family="{f}" font-size="{z}" font-weight="{700 if b else 400}" fill="{c}" text-anchor="{a}">{escape(str(v))}</text>')
def l(x,y,u,v,c=line,w=1.5,d=''):
 s.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{d or "none"}"/>')
def r(x,y,w,h,c):
 s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
def dot(x,y,c,r=6):
 s.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')
def title(x,y,label,txt):
 s.append(f'<g id="panel-{label}">')
 t(x,y,label,32,ink,1);t(x+38,y,txt,26,ink,1)
def end():s.append('</g>')
hp=['AFGILMPVWY','CDEHKNQRST']
aa={a:int(n) for a,n,f in list(csv.reader(open('aa.tsv'),delimiter='\t'))[1:]}
assert sum(aa.values())==209008777
groups=[list(sorted(aa)),['C','AGPST','DENQ','HKR','ILMV','FWY'],hp,['C','ADEFGHIKLMNPQRSTVWY']]
names=['Protein20','Dayhoff6','H/P','Cys2'];cols=[ink,teal,hpc,red]
from pathlib import Path
dbs=['UniRef100','UniRef90','UniRef50','BFD','Swiss-Prot','Human']
import sys
preview='--preview' in sys.argv
def read(name):
 path=Path(name+'.tsv')
 if not path.exists():
  if not preview:raise FileNotFoundError(path)
  if name=='Swiss-Prot':return aa
  if name=='Human':return dict(zip(sorted(aa),[692,225,476,718,359,658,261,434,576,985,215,360,636,481,568,836,536,598,123,263]))
  return None
 header,*rows=csv.reader(path.open(),delimiter='\t')
 assert header in (['amino_acid','count'],['amino_acid','frequency'])
 d={a:float(n) for a,n in rows}
 assert len(rows)==20 and set(d)==set(aa) and all(math.isfinite(v) and v>=0 for v in d.values()) and sum(d.values())>0
 if header[1]=='frequency':assert abs(sum(d.values())-1)<1e-5
 return d
def entropy(d,g):
 p=[sum(d[c] for c in a)/sum(d.values()) for a in g]
 return -sum(v*math.log2(v) for v in p if v)
data=[read(n) for n in dbs]+[dict.fromkeys(aa,1/20)]
dbs.append('Uniform AA')
r(0,0,1200,482,'white')
title(18,36,'b','Amino acid alphabets')
t(824,36,'Mean information content (bits/letter)',24,ink,1,'middle')
r(1083,51,104,383,'#edf3f7')
t(18,76,'Alphabet',18,muted,1)
t(148,76,'Residues in each class',18,muted,1)
for j,name in enumerate(dbs):t(535+j*100,76,name,17,ink,1,'middle')
base='Figure1b-preview' if preview else 'Figure1b'
with open(base+'.tsv','w') as out:
 print('database','alphabet','bits_per_letter',sep='\t',file=out)
 for i,g in enumerate(groups):
  assert sorted(''.join(g))==sorted(aa)
  y=169+i*87
  t(18,y-39,names[i],20,cols[i],1)
  t(18,y-13,['Residue identity','Substitutions','Hydrophobicity','Cysteine'][i],16,muted)
  x=150
  for j,a in enumerate(g):
   w=len(a)*11+ (5 if i==0 else 12)
   r(x,y-47,w-1.5,26,([hyd,pol][j] if i==2 else ['#e5edf1','#d0dee6'][j%2]))
   t(x+w/2-.75,y-28,a,17,ink,1,'middle',True)
   if i==2:t(x+w/2-.75,y-54,['Hydrophobic','Polar'][j],15,ink,1,'middle')
   x+=w
  for k in [0,2,4]:
   l(507,y-13*k,1180,y-13*k,'#bacbd3' if not k else '#dbe4ea',1.2)
   t(499,y-13*k+5,k,14,muted,0,'end')
  for j,d in enumerate(data):
   if d is None: continue
   v=entropy(d,g)
   print(dbs[j],names[i],v,sep='\t',file=out)
   x=535+100*j
   r(x-23,y-13*v,46,13*v,cols[i])
   t(x,y-13*v-6,f'{v:.3f}',17,cols[i],1,'middle')
t(18,463,'Uniform AA assigns 5% to each amino acid before grouping.',17,ink)
if preview:t(1182,463,'Blank columns await counts. Human frequencies are historical.',16,muted,0,'end')
end()
Path(base+'.svg').write_text('\n'.join(s+['</svg>']))
