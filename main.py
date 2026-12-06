import os,json as j
E=os.getenv;I=E('MAKEFUN_INPUT_DIR','/input');O=E('MAKEFUN_OUTPUT_DIR','/output')
f=os.listdir(I)[0];t,v=j.load(open(I+'/'+f)).values()
M=lambda a:sorted(a)[len(a)//2]
m=max(v)/10;t,v=zip(*[q for q in zip(t,v)if q[1]>m])
n=len(v);b=(sorted(v[:20])+[0]*9)[8]
d=M([abs(x-b)for x in v[:20]]);h=b+3.5*d
c=[x for x in v[:20]if x<h]
if len(c)>5:b=M(c);d=M([abs(x-b)for x in c]);h=b+3.5*d
e=M(v[-8:]);p=max([M(v[q:q+6])for q in range(n-5)]or[0])
i=-1;s=0
for q in range(6,n-6):
 if M(v[q:q+6])>h and t[q+5]-t[q]<7:
  E=[j for j in range(q,min(q+12,n))if v[j]>h]
  if p/b>1.8 and e<p*.8 and e/b<1.6 and(len(E)>5 or t[E[-1]]-t[E[0]]>=2):i=q;s=1;break
  if M(v[q+3:q+9])>h and M(v[q+6:q+12])>h and e/b>1.12 and e>=p*.7:i=q;break
L='no_change';o=None
if n<15 or t[-1]-t[0]<14:L='insufficient_data'
elif i>=0:
 if t[-1]-t[i]<14:L='insufficient_data'
 elif s:L='spike_recovery';o=t[[j for j in range(i,i+6)if v[j]>h][0]]
 elif e/b>1.12:L='sustained_rise'if e/M(v[i+(n-i)//3:i+2*(n-i)//3])>1.12 else 'step_stable';o=t[[j for j in range(i,i+6)if v[j]>h][0]]
elif M(v[-3:])>h:L='insufficient_data'
open(O+'/'+f[:-3]+'.out','w').write(j.dumps({'label':L,'onset_time':o}))
