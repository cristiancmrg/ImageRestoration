import json
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from sklearn.linear_model import Ridge
from skimage.metrics import structural_similarity
from PIL import Image, ImageDraw
from pathlib import Path
from train import Net, dataset
P=Path(__file__).parent
torch.set_num_threads(3)
models=[]
for name in ('fixed','mixed'):
    m=Net(); m.load_state_dict(torch.load(P/(name+'.pt'),map_location='cpu',weights_only=True)); models.append(m.eval())
def predict(y):
    with torch.no_grad(): return [torch.cat([m(b) for b in y.split(32)])[:,0].numpy() for m in models]
def blur(a,s):return gaussian_filter(a,(0,s,s),mode='reflect')
def features(f,m):
    d=f-m; dl=blur(d,2); dh=d-dl
    bg=blur(m,7); c=m-bg
    e=np.sqrt(np.maximum(blur(dh**2,3),1e-8)); eg=np.sqrt(np.mean(dh**2,axis=(1,2),keepdims=True)); g=np.broadcast_to(eg,d.shape)
    return np.stack([m,d,dl,dh,c,e,g,d*g,dl*g,dh*g,d*e,dl*e,dh*e,c*g,c*e, d*np.abs(c),blur(m,1)-m],axis=-1)
# Fit corrections on new calibration images, never on either evaluation set.
xx=[]; yy=[]; rng=np.random.default_rng(9)
for j,mode in enumerate(('fixed','mixed','novel')):
    y,x=dataset(160,5600+j,mode); f,m=predict(y); X=features(f,m).reshape(-1,17); t=(x[:,0].numpy()-m).ravel(); ids=rng.choice(len(t),70000,replace=False); xx.append(X[ids]); yy.append(t[ids])
reg=Ridge(alpha=2).fit(np.concatenate(xx),np.concatenate(yy))
np.savez(P/'fusion_coefficients.npz',coef=reg.coef_,intercept=reg.intercept_)
def run(seed):
    out={}; panels=[]
    for j,mode in enumerate(('fixed','mixed','novel')):
        y,x=dataset(80,seed+j,mode); f,m=predict(y); t=x[:,0].numpy(); d=f-m; a=(f+m)*.5
        v=np.clip(m+reg.predict(features(f,m).reshape(-1,17)).reshape(m.shape),0,1)
        # Low local contrast relative to smoothed ground truth; excludes nearly uniform locations.
        ct=np.abs(t-blur(t,7)); mask=(ct>=.02)&(ct<.12)
        out[mode]={}
        for name,z in [('fixed',f),('mixed',m),('mean',a),('fusion',v)]:
            mse=float(np.mean((z-t)**2)); out[mode][name]={'mse':mse,'ssim':float(np.mean([structural_similarity(u,w,data_range=1) for u,w in zip(z,t)])),'low_contrast_mse':float(np.mean((z[mask]-t[mask])**2))}
        for i in range(3):panels.append((mode+' '+str(i+1),[t[i],y[i,0].numpy(),f[i],m[i],np.clip(.5+d[i]*1.5,0,1),v[i]]))
    return out,panels
old,panels=run(800); fresh,_=run(9600)
(P/'fusion_metrics.json').write_text(json.dumps({'previous_test':old,'fresh_test':fresh,'calibration_samples':480,'test_samples_per_set':240,'difference_display':'0.5+1.5*(fixed-mixed)'},indent=2))
print(json.dumps({'previous':old,'fresh':fresh},indent=2))
cw,ch=200,154; left=78; im=Image.new('RGB',(left+6*cw,32+len(panels)*ch),'white'); draw=ImageDraw.Draw(im)
for i,l in enumerate(['Ground truth','Noisy input','Fixed CNN','Mixed CNN','Signed diff','Calibrated fusion']):draw.text((left+i*cw,9),l,fill='black')
for j,(title,ims) in enumerate(panels):
    draw.text((5,38+j*ch),title,fill='black')
    for i,a in enumerate(ims):im.paste(Image.fromarray(np.uint8(np.clip(a,0,1)*255)).resize((192,144),Image.Resampling.NEAREST),(left+i*cw,32+j*ch))
im.save(P/'fusion_comparison.png')
