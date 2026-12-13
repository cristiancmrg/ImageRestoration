import sys,json
from pathlib import Path
import numpy as np, torch
from torch import nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter,label
from skimage.metrics import structural_similarity
from PIL import Image,ImageDraw
P=Path(__file__).resolve().parent;B=P/'baseline' if (P/'baseline').exists() else P.parent/'blind_mixed_noise';sys.path.insert(0,str(B))
from train import Net,dataset,corrupt,H,W
torch.set_num_threads(3);torch.manual_seed(121)
models=[]
for name in ('fixed','mixed'):
 m=Net();m.load_state_dict(torch.load(B/(name+'.pt'),weights_only=True));models.append(m.eval())
co=np.load(B/'fusion_coefficients.npz')
def blur(a,s):return gaussian_filter(a,(0,s,s),mode='reflect')
def inputs(y):
 with torch.no_grad():f,m=[torch.cat([n(b) for b in y.split(32)])[:,0].numpy() for n in models]
 d=f-m;dl=blur(d,2);dh=d-dl;c=m-blur(m,7);e=np.sqrt(np.maximum(blur(dh**2,3),1e-8));g=np.broadcast_to(np.sqrt(np.mean(dh**2,axis=(1,2),keepdims=True)),d.shape)
 ft=np.stack([m,d,dl,dh,c,e,g,d*g,dl*g,dh*g,d*e,dl*e,dh*e,c*g,c*e,d*np.abs(c),blur(m,1)-m],axis=-1)
 r=np.clip(m+ft@co['coef']+co['intercept'],0,1);a=y[:,0].numpy();return torch.tensor(np.stack([a,f,m,d,r,a-blur(a,2)],1),dtype=torch.float32)
def hard(n,seed,mode,null=False):
 rng=np.random.default_rng(seed);ys=[];xs=[];ms=[]
 for _ in range(n):
  b=rng.uniform(.18,.72);z=np.full((H,W),b,np.float32);mask=np.zeros((H,W),np.int32)
  if not null:
   for j in range(rng.integers(1,4)):
    im=Image.new('L',(W,H));dr=ImageDraw.Draw(im);x,y=rng.integers(2,W-12),rng.integers(2,H-12);w,h=rng.integers(3,12,2)
    if j%2==0:dr.line((x,y,x+w,y+h),fill=255,width=int(rng.integers(1,4)))
    else:dr.ellipse((x,y,x+w,y+h),fill=255)
    a=np.asarray(im)>0;z[a]=b+rng.choice([-1,1])*rng.uniform(.035,.20);mask[a]=j+1
  z=gaussian_filter(z,.4);ys.append(corrupt(z,rng,mode));xs.append(z);ms.append(mask)
 return torch.tensor(np.array(ys)[:,None]),torch.tensor(np.array(xs)[:,None]),np.array(ms)
def weights(x,mask=None):
 a=x[:,0].numpy();c=np.abs(a-blur(a,3));w=1+3*np.clip(c/.075,0,1)
 for i in range(len(a)):
  labs,n=label(c[i]>.025);cnt=np.bincount(labs.ravel());w[i]+=3*((cnt[labs]<90)&(labs>0))
  if mask is not None:w[i]+=5*(mask[i]>0)
 return torch.tensor(w[:,None],dtype=torch.float32)
class Fusion(nn.Module):
 def __init__(self):
  super().__init__();self.stem=nn.Sequential(nn.Conv2d(6,12,3,padding=1),nn.LeakyReLU(.1),nn.Conv2d(12,12,3,padding=1),nn.LeakyReLU(.1));self.low=nn.Sequential(nn.Conv2d(12,16,3,padding=1),nn.LeakyReLU(.1),nn.Conv2d(16,12,3,padding=2,dilation=2),nn.LeakyReLU(.1));self.head=nn.Sequential(nn.Conv2d(24,12,3,padding=1),nn.LeakyReLU(.1),nn.Conv2d(12,1,3,padding=1));nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
 def forward(self,x):
  h=self.stem(x);l=self.low(F.avg_pool2d(h,2));l=F.interpolate(l,size=h.shape[-2:],mode='bilinear',align_corners=False);return (x[:,4:5]+self.head(torch.cat([h,l],1))).clamp(0,1)
def hp(z,k):return z-F.avg_pool2d(z,k,1,k//2,count_include_pad=False)
def lossfn(p,t,w):
 e=p-t;return (w*e.square()).sum()/w.sum()+.35*(w*hp(e,7).abs()).sum()/w.sum()+.12*(w*hp(e,3).abs()).sum()/w.sum()+.10*(e[:,:,:,1:]-e[:,:,:,:-1]).abs().mean()+.10*(e[:,:,1:,:]-e[:,:,:-1,:]).abs().mean()
def generate(seed,n,nh):
 aa=[];bb=[];ww=[]
 for j,mode in enumerate(('fixed','mixed')):
  y,x=dataset(n,seed+j,mode);aa.append(inputs(y));bb.append(x);ww.append(weights(x))
  for null in (False,True):
   y,x,m=hard(max(10,nh//5) if null else nh,seed+100+100*null+j,mode,null);aa.append(inputs(y));bb.append(x);ww.append(weights(x,m))
 return tuple(torch.cat(z) for z in (aa,bb,ww))
def infer(net,a):
 with torch.no_grad():return torch.cat([net(b) for b in a.split(32)])[:,0].numpy()
def metrics(p,t):
 mse=float(np.mean((p-t)**2));c=np.abs(t-blur(t,7));sel=(c>=.02)&(c<.12);return dict(mse=mse,psnr=float(-10*np.log10(mse)),ssim=float(np.mean([structural_similarity(a,b,data_range=1) for a,b in zip(p,t)])),low_contrast_mse=float(np.mean((p[sel]-t[sel])**2)) if sel.any() else None)
def main():
 a,t,w=generate(12400,160,100);va,vt,vw=generate(15100,30,20);print('train',len(a),'val',len(va),flush=True)
 net=Fusion();opt=torch.optim.AdamW(net.parameters(),lr=.0015);best=1e9;log=[]
 for ep in range(6):
  net.train();ls=[]
  for ids in torch.randperm(len(a)).split(32):
   loss=lossfn(net(a[ids]),t[ids],w[ids]);opt.zero_grad();loss.backward();opt.step();ls.append(loss.item())
  net.eval()
  with torch.no_grad():vl=float(np.mean([lossfn(net(aa),tt,ww).item() for aa,tt,ww in zip(va.split(32),vt.split(32),vw.split(32))]))
  if vl<best:best=vl;torch.save(net.state_dict(),P/'contrast_model.pt')
  log.append(dict(epoch=ep+1,train=float(np.mean(ls)),val=vl));print(log[-1],flush=True)
 net.load_state_dict(torch.load(P/'contrast_model.pt',weights_only=True));net.eval()
 results={'train_samples':len(a),'validation_samples':len(va),'training':log,'fresh':{},'previous':{},'hard':{},'null':{},'nine':{}};panels=[]
 def variants(a):return {'fixed':a[:,1].numpy(),'mixed':a[:,2].numpy(),'ridge':a[:,4].numpy(),'new':infer(net,a)}
 for j,mode in enumerate(('fixed','mixed','novel')):
  for seed,key in [(800,'previous'),(22600,'fresh')]:
   y,x=dataset(80,seed+j,mode);a=inputs(y);t=x[:,0].numpy();vs=variants(a);results[key][mode]={n:metrics(p,t) for n,p in vs.items()}
   if key=='previous':
    for i in range(3):
     results['nine'][mode+' '+str(i+1)]={n:float(structural_similarity(p[i],t[i],data_range=1)) for n,p in vs.items()};panels.append((mode+' '+str(i+1),[t[i],y[i,0].numpy(),*[v[i] for v in vs.values()]]))
  y,x,ms=hard(80,24100+j,mode);a=inputs(y);t=x[:,0].numpy();vs=variants(a);results['hard'][mode]={}
  for n,p in vs.items():
   gains=[];sg=[]
   for i,mask in enumerate(ms):
    bg=mask==0
    for k in range(1,mask.max()+1):
     sel=mask==k
     if not sel.any():continue
     c=t[i][sel].mean()-t[i][bg].mean();q=p[i][sel].mean()-p[i][bg].mean()
     if abs(c)<.02:continue
     gains.append(float(q/c));sg.append(c>0)
   g=np.array(gains);s=np.array(sg);results['hard'][mode][n]={**metrics(p,t),'objects':len(g),'median_signed_gain':float(np.median(g)),'contrast_error':float(np.mean(abs(g-1))),'recall_half_contrast':float(np.mean(g>=.5)),'bright_recall':float(np.mean(g[s]>=.5)),'dark_recall':float(np.mean(g[~s]>=.5))}
  y,x,_=hard(60,25200+j,mode,True);a=inputs(y);t=x[:,0].numpy();vs=variants(a);results['null'][mode]={}
  for n,p in vs.items():
   flags=[]
   for im in p:
    labs,k=label(np.abs(im-np.median(im))>=.075);counts=np.bincount(labs.ravel());flags.append(bool(np.any(counts[1:]>=4)))
   results['null'][mode][n]={'false_structure_image_rate':float(np.mean(flags)),'mse':float(np.mean((p-t)**2))}
 (P/'metrics.json').write_text(json.dumps(results,indent=2))
 cw,ch=196,151;left=80;im=Image.new('RGB',(left+6*cw,32+len(panels)*ch),'white');dr=ImageDraw.Draw(im)
 for i,l in enumerate(['Ground truth','Noisy input','Fixed CNN','Mixed CNN','Prior fusion','Contrast fusion']):dr.text((left+i*cw,9),l,fill='black')
 for j,(name,ims) in enumerate(panels):
  dr.text((5,38+j*ch),name,fill='black')
  for i,a in enumerate(ims):im.paste(Image.fromarray(np.uint8(np.clip(a,0,1)*255)).resize((192,144),Image.Resampling.NEAREST),(left+i*cw,32+j*ch))
 im.save(P/'comparison.png');print('done',flush=True)
if __name__=='__main__':main()
