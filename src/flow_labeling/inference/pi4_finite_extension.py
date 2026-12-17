"""Opt-in edge-depth-ray-v1. No GT, no substitution for unexplained nonfinite values.

Keep native finite XYZ exactly. Where Pi4 explicitly masks an out-of-frame
corner, extrapolate its ray with an RGB-model-derived pinhole fit and assume the
nearest image edge depth at the target time. Neither operation is native Pi4.
"""
import base64
import zlib
import numpy as np


def _cpu(x): return x.detach().float().cpu().numpy().astype(np.float64)


def _fit_rays(points, us, vs):
    # Median full-span secant per row/column; median intercept over the grid.
    # Fit X/Z = ax*u + bx and Y/Z = ay*v + by independently for each frame.
    if not np.isfinite(points).all() or not (points[...,2]>0).all(): raise ValueError('nonfinite/nonpositive Pi4 calibration geometry')
    rx=points[...,0]/points[...,2]; ry=points[...,1]/points[...,2]
    ax=np.median((rx[:,:,-1]-rx[:,:,0])/(us[-1]-us[0]),axis=1)
    ay=np.median((ry[:,-1,:]-ry[:,0,:])/(vs[-1]-vs[0]),axis=1)
    bx=np.median(rx-ax[:,None,None]*us[None,None,:],axis=(1,2)); by=np.median(ry-ay[:,None,None]*vs[None,:,None],axis=(1,2))
    k=np.stack([ax,bx,ay,by],axis=1)
    if not np.isfinite(k).all() or not ((ax>0)&(ay>0)).all(): raise ValueError('degenerate model-derived camera ray fit')
    return k


def sample_tracks(result,xy,native_tracks,indices,audit,*,h,w):
    import torch
    local=result['local_points'][0]; T,H,W,_=local.shape
    if (h,w)!=(H,W) or native_tracks.shape!=(T,len(xy),3): raise ValueError('Pi4 model-coordinate lattice mismatch')
    # The mask is retained even when all its values are zero. Row-major bits
    # correspond to [frame, indices[column]], not re-numbered benchmark points.
    invalid=~np.isfinite(native_tracks).all(-1); mask=zlib.compress(np.packbits(invalid,bitorder='little').tobytes())
    record=dict(anchor=int(result['query_frame'].item()),indices=np.asarray(indices).tolist(),mask_shape=list(invalid.shape),mask_encoding='zlib+base64; packbits little; row-major',native_missing_mask=base64.b64encode(mask).decode(),filled=int(invalid.sum()))
    if not invalid.any(): audit.append(record); return native_tracks
    device=local.device
    def idx(a):return torch.as_tensor(a,device=device,dtype=torch.long)
    fi,ni=np.nonzero(invalid); x,y=np.clip(np.asarray(xy)[ni],0,[W-1,H-1]).T
    x0=x.astype(int);y0=y.astype(int);x1=(x0+1).clip(max=W-1);y1=(y0+1).clip(max=H-1); dx=x-x0;dy=y-y0
    tf=np.repeat(fi,4);yy=np.stack([y0,y0,y1,y1],1).ravel();xx=np.stack([x0,x1,x0,x1],1).ravel();weight=np.stack([(1-dx)*(1-dy),dx*(1-dy),(1-dx)*dy,dx*dy],1).ravel(); active=weight>0
    tf=tf[active];yy=yy[active];xx=xx[active];weight=weight[active];rows=np.repeat(np.arange(len(fi)),4)[active]; keys=idx(tf),idx(yy),idx(xx)
    xyz=_cpu(result['tracks_3d'][0][keys]);uv=_cpu(result['tracks_2d'][0][keys]);
    if not np.isfinite(uv).all():raise ValueError('nonfinite 2D motion cannot be extrapolated')
    outside=(uv[:,0]<0)|(uv[:,1]<0)|(uv[:,0]>W-1)|(uv[:,1]>H-1)
    if not outside.any() or not np.isfinite(xyz[~outside]).all() or not np.isnan(xyz[outside]).all() or np.unique(rows[outside]).size!=len(fi):raise ValueError('missing XYZ not explained solely by native out-of-view mask')
    miss=uv[outside]; t=tf[outside]; unique,inv=np.unique(t,return_inverse=True)
    us=np.unique(np.linspace(0,W-1,9).round().astype(int));vs=np.unique(np.linspace(0,H-1,9).round().astype(int)); grid=_cpu(local[idx(unique[:,None,None]),idx(vs[None,:,None]),idx(us[None,None,:])]); k=_fit_rays(grid,us,vs)[inv]; ax,bx,ay,by=k.T
    # Only depth uses a border pixel; u,v used for the ray stay outside.
    bxpix=np.clip(np.rint(miss[:,0]),0,W-1).astype(int); bypix=np.clip(np.rint(miss[:,1]),0,H-1).astype(int);depth=_cpu(local[idx(t),idx(bypix),idx(bxpix),2]);
    if not np.isfinite(depth).all() or not (depth>0).all():raise ValueError('invalid model edge depth')
    cam=depth[:,None]*np.stack([ax*miss[:,0]+bx,ay*miss[:,1]+by,np.ones(len(t))],axis=1)
    pose=_cpu(result['camera_poses'][0])[t];scale=float(result['metric_scale'].item())
    if not np.isfinite(scale) or scale<=0: raise ValueError('invalid Pi4 metric scale')
    xyz[outside]=(np.einsum('nij,nj->ni',pose[:,:3,:3],cam)+pose[:,:3,3])*scale
    repaired=np.zeros((len(fi),3));np.add.at(repaired,rows,weight[:,None]*xyz)
    if not np.isfinite(repaired).all():raise ValueError('extrapolated nonfinite Pi4 XYZ')
    output=native_tracks.copy();output[fi,ni]=repaired; audit.append(record);return output
