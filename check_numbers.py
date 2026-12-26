"""For checking by eye: one row per number, a crop every few seconds. Private: faces are not blurred."""
import sys,cv2,numpy as np,video as v
out=sys.argv[1]; v.ready(); P=v.prepared()[4]; T=np.arange(152,210,5.0)
F={}
for s in 'ab':
    c=cv2.VideoCapture(v.CLIP[s])
    for t in T: c.set(1,round(t*30)); F[s,t]=c.read()[1]
def crop(f,b):
    x1,y1,x2,y2=[int(q) for q in b]; c=f[max(0,y1):y2,max(0,x1):x2]; o=np.zeros((110,60,3),np.uint8)
    if c.size: k=min(110/c.shape[0],60/c.shape[1]); c=cv2.resize(c,(max(1,int(c.shape[1]*k)),max(1,int(c.shape[0]*k)))); o[:c.shape[0],:c.shape[1]]=c
    return o
rows=[]
for p in P:
    r=[np.full((110,40,3),40,np.uint8)]; cv2.putText(r[0],str(p.number),(3,60),0,.7,(0,255,255),2)
    for t in T:
        for s in 'ab':
            b=v.at(p.boxes_only[s],t,.45); r.append(crop(F[s,t],b) if b is not None else np.zeros((110,60,3),np.uint8))
        r.append(np.full((110,4,3),255,np.uint8))
    rows.append(np.hstack(r))
n=0
for i in range(0,len(rows),14): cv2.imwrite(f'{out}/ids{n}.jpg',np.vstack(rows[i:i+14])); n+=1
g=np.concatenate([v.apart(P,t) for t in np.arange(150,210,.2)]); print('numbers',len(P),'sheets',n,'gap median',np.median(g,0),'90%',np.percentile(g,90,axis=0),len(g))
