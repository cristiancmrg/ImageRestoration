import numpy as np, torch, json
from torch import nn
from scipy.ndimage import gaussian_filter,map_coordinates
from skimage.metrics import structural_similarity
from PIL import Image,ImageDraw
from pathlib import Path
P=Path(__file__).parent; torch.set_num_threads(3)
H,W=48,64; Y,X=np.mgrid[:H,:W].astype('float32')
def clean(r):
 im=Image.new('L',(W,H),int(r.integers(10,95))); d=ImageDraw.Draw(im)
 for _ in range(r.integers(2,8)):
  x,y=r.integers(0,W),r.integers(0,H); a,b=r.integers(4,26,2); c=int(r.integers(40,250)); k=r.integers(3)
  if k==0:d.ellipse((x,y,x+a,y+b),fill=c)
  elif k==1:d.rectangle((x,y,x+a,y+b),fill=c)
  else:d.line((x,y,x+a,y+b),fill=c,width=int(r.integers(2,6)))
 z=gaussian_filter(np.asarray(im,dtype='float32')/255,.5)
 if r.random()<.5:z+=gaussian_filter(r.normal(0,.13,(H,W)),1.1)
 return np.clip(z,0,1)
def corrupt(z,r,mode,*,repeat_rng=None,repeats=0):
 if repeats < 0 or (repeats and (repeat_rng is None or repeat_rng is r)):
  raise ValueError('Repeats require a separate random generator')
 mix=mode!='fixed'; p,q=(r.uniform(3.4,7),r.uniform(8,18)) if mix else (4.52,13.43); a,b,c=r.uniform(0,6.283,3)
 j=gaussian_filter(r.normal(size=(H,W)),(3,6))*9 if mix else 0
 f=2*np.pi*X/p+a+j; g=2*np.pi*Y/q+b-j; amp=r.uniform(.09,.32) if mix else .20
 envelope=np.clip(1+gaussian_filter(r.normal(size=(H,W)),3)*9,.1,2) if mix else 1
 z=gaussian_filter(z,r.uniform(.3,1.3) if mix else .8)
 if mix and r.random()<.5:z=map_coordinates(z,[Y,X+gaussian_filter(r.normal(size=(H,W)),(1,5))*5],order=1,mode='reflect')
 k=int(r.integers(1,5)) if mix else 2; z=z[::k,::k].repeat(k,0).repeat(k,1)[:H,:W]; l=int(r.choice([8,16,32,64])) if mix else 16; z=np.round(z*(l-1))/(l-1)
 z=z*(1+amp*np.sin(f)*envelope)+amp*.55*np.sin(g)+amp*.35*np.cos(f/2+c)
 if mix:
  z+=gaussian_filter(r.normal(size=(H,W)),r.uniform(.5,2.5))*r.uniform(.04,.26)
  z+=r.normal(0,r.uniform(.01,.065),(H,1))+r.normal(0,r.uniform(.01,.045),(1,W))
  for _ in range(r.integers(0,5)):
   i,j=r.integers(0,H),r.integers(0,W); h,w=r.integers(2,14,2); z[i:i+h,j:j+w]+=r.uniform(-.2,.2)
  if r.random()<.4:z+=r.choice([-1,0,1],(H,W),p=[.012,.976,.012])*.3
 if mode=='novel':
  z+=.1*np.sin(2*np.pi*(X/7.8+Y/15)+.035*X**2+a)*np.exp(-((X-32)**2+(Y-24)**2)/400)
  z[H//2:]+=np.roll(z[H//2:],3,axis=1)*.12
 sigma=r.uniform(.012,.06) if mix else .018
 original=np.clip(z+r.normal(0,sigma,z.shape),0,1).astype('float32')
 if repeats:
  repeated=np.clip(z[None]+repeat_rng.normal(0,sigma,(repeats,*z.shape)),0,1).astype('float32')
  return original,repeated
 return original
def dataset(n,seed,mode):
 r=np.random.default_rng(seed); xs=np.stack([clean(r) for _ in range(n)]).astype('float32'); ys=np.stack([corrupt(x,r,mode) for x in xs]); return torch.tensor(ys[:,None]),torch.tensor(xs[:,None])
class Net(nn.Module):
 def __init__(self):
  super().__init__(); self.net=nn.Sequential(nn.Conv2d(1,16,5,padding=2),nn.ReLU(),nn.Conv2d(16,16,3,padding=1),nn.ReLU(),nn.Conv2d(16,16,3,padding=2,dilation=2),nn.ReLU(),nn.Conv2d(16,1,3,padding=1))
 def forward(self,y):return (y+self.net(y)).clamp(0,1)
def main():
 tests={m:dataset(80,800+i,m) for i,m in enumerate(['fixed','mixed','novel'])}; models={}; logs={}
 for mode in ['fixed','mixed']:
  y,x=dataset(480,31,mode); torch.manual_seed(17); net=Net(); opt=torch.optim.AdamW(net.parameters(),lr=.002); logs[mode]=[]
  for ep in range(6):
   losses=[]
   for ids in torch.randperm(len(y)).split(32):
    loss=(net(y[ids])-x[ids]).square().mean(); opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
   logs[mode].append(float(np.mean(losses))); print(mode,ep+1,logs[mode][-1],flush=True)
  models[mode]=net.eval();torch.save(net.state_dict(),P/(mode+'.pt'))
 results={}; panels=[]
 with torch.no_grad():
  for mode,(y,x) in tests.items():
   variants={'raw':y,'fixed_cnn':models['fixed'](y),'mixed_cnn':models['mixed'](y)}; results[mode]={}
   for k,v in variants.items():
    aa=v[:,0].numpy(); bb=x[:,0].numpy(); mse=float(np.mean((aa-bb)**2)); ss=np.array([structural_similarity(a,b,data_range=1) for a,b in zip(aa,bb)]); results[mode][k]={'mse':mse,'ssim':float(ss.mean()),'fraction_ssim_90':float((ss>=.9).mean()),'psnr':float(-10*np.log10(mse))}
   for i in [0,1,2]:panels.append((mode+' '+str(i+1),[x[i,0].numpy(),y[i,0].numpy(),variants['fixed_cnn'][i,0].numpy(),variants['mixed_cnn'][i,0].numpy()]))
 print(json.dumps(results,indent=2),flush=True); (P/'metrics.json').write_text(json.dumps({'results':results,'training':logs},indent=2))
 cw=204; ch=153; im=Image.new('RGB',(4*cw+75,len(panels)*ch+32),'white'); d=ImageDraw.Draw(im)
 for i,t in enumerate(['Ground truth','Noisy input','Fixed CNN','Mixed-noise CNN']):d.text((75+i*cw,8),t,fill='black')
 for j,(title,images) in enumerate(panels):
  d.text((3,32+j*ch+10),title,fill='black')
  for i,a in enumerate(images):im.paste(Image.fromarray(np.uint8(a*255)).resize((192,144),Image.Resampling.NEAREST),(75+i*cw,32+j*ch))
 im.save(P/'comparison.png')
if __name__=='__main__':main()
