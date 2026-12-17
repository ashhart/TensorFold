"""Build the Q8 MTP draft vocabulary index for a Qwen4 group-64 Q8 checkpoint."""

import argparse,hashlib,json
from pathlib import Path
import numpy as np
import mlx.core as mx

V=248320
H=2048
RANKS=(128,256,512)

def head(folder):
    index=json.loads((folder/"model.safetensors.index.json").read_text())["weight_map"]
    keys=[key for key in index if key in ("lm_head.weight","language_model.lm_head.weight")]
    if len(keys)!=1: raise ValueError("expected one Qwen4 output readout")
    def load(field):
        key=keys[0].removesuffix("weight")+field
        file=(folder/index[key]).resolve()
        return mx.load(str(file))[key]
    w=load("weight")
    s,b=(load(k).astype(mx.float32) for k in ("scales","biases"))
    if w.dtype!=mx.uint32 or w.shape!=(V,H//4) or s.shape!=(V,H//64) or b.shape!=s.shape:
        raise ValueError("requires an affine Q8 group-64 output readout")
    result=mx.dequantize(w,s,b,group_size=64,bits=8).astype(mx.float32)
    mx.eval(result)
    return result

def fit(w,x):
    if x.ndim!=2 or x.shape[1]!=H or len(x)<512 or not np.isfinite(x).all():
        raise ValueError("expected at least 512 finite activation rows")
    # Diagonalize the weighted covariance in 2048 dimensions. Never materialize
    # the potentially huge training-examples by vocabulary matrix.
    gram=w.T@w/V
    values,axes=np.linalg.eigh(gram.astype(np.float64))
    if values.min() < -1e-8*values.max() or values.max()<=0:raise ValueError("invalid gram matrix")
    scales=np.sqrt(np.maximum(values,1e-12*values.max()))
    weighted=axes*scales
    x=x.astype(np.float64)
    _,dirs=np.linalg.eigh(weighted.T@(x.T@x/len(x))@weighted)
    order=dirs[:,::-1]
    return (weighted@order)[:,:512].T.astype('<f2'),((axes/scales)@order)[:,:512].astype('<f4')

def write_index(output,w,left,right):
    if left.shape!=(512,H) or right.shape!=(H,512) or not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("invalid projection")
    approx=np.asarray(w@mx.array(right.astype('<f4'))).reshape(V,-1,64)
    bias=approx.min(axis=2)
    scale=np.maximum((approx.max(axis=2)-bias)/15,1e-7)
    codes=np.clip(np.rint((approx-bias[:,:,None])/scale[:,:,None]),0,15).astype(np.uint8)
    block=(codes[...,::2]|(codes[...,1::2]<<4)).reshape(V,-1)
    params=np.stack((scale,bias),axis=-1).astype('<f2')
    if not np.isfinite(params).all() or np.any(params[:,:,0]<=0):raise ValueError("invalid quantization")
    with output.open("xb") as f:
        left.astype('<f2').tofile(f)
        for k in RANKS:
            block[:,:k//2].tofile(f)
            params[:,:k//64].tofile(f)
    if output.stat().st_size!=127250432:raise ValueError("invalid layout")
    with output.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('model',type=Path)
    cli.add_argument('output',type=Path)
    sel=cli.add_mutually_exclusive_group(required=True)
    sel.add_argument('--train',type=Path)
    sel.add_argument('--projection',type=Path)
    cli.add_argument('--save-projection',type=Path)
    a=cli.parse_args()
    w=head(a.model)
    if a.train:
        left,right=fit(np.asarray(w),np.load(a.train,allow_pickle=False))
    else:
        with np.load(a.projection,allow_pickle=False) as p:left,right=p['left'],p['right']
    if a.save_projection:
        with a.save_projection.open('xb') as f:np.savez(f,left=left,right=right)
    print(write_index(a.output,w,left,right))
