"""Reconstruct all 30 joint columns from 12 hand feedback channels."""
import numpy as np
import mujoco as mj
from pathlib import Path
base=Path(__file__).resolve().parents[1]/'model'
m=mj.MjModel.from_xml_path(str(base/'robot.xml'))
raw=np.load(base/'feedback.npz')
clip=np.load(base/'motion.npz')
t=clip['time']
names=['thumb_rotation','thumb_bend','index','middle','ring','pinky']
ip=[-3.165836419625452e-10,3.375077694073263e-8,1.4226203416690038e-5,.0008700587110865065,.7415826805031832,.0009504681330759783]
H5p=[[2.608695451123226e-7,-3.767378659478008e-5,.0021938467825287455,-.0750460170208145,2.6149131794980787,.07229526876532712],ip,ip,[-8.718365564212979e-10,2.7020810946574795e-7,-1.8913072951744384e-5,-.0037483684585433263,1.4069374583000513,.004368415527925759],ip]
def mapped(pre):
 sig=np.stack([np.interp(t,*raw[pre+k].T) for k in names],axis=1)
 angles=sig*[135,45,90,90,90,90]
 values=[angles[:,0]]
 for i,p in enumerate(H5p):
  u=angles[:,i+1];values.extend([u,np.polyval(p,u)])
  if i>0:values.append(u)
  values.append(u*0)
 keys=[j for j in range(m.njnt) if m.joint(j).name.startswith(pre) and 'arm' not in m.joint(j).name]
 active=[v for i,v in enumerate(values) if i%4!=3]
 assert len(keys)==len(active)==15
 for k,vals in zip(keys,active):
  q=np.clip(np.deg2rad(vals),*m.jnt_range[k])
  assert np.allclose(q,clip['qpos'][:,k],atol=1e-9,rtol=0),m.joint(k).name
 return np.stack([clip['qpos'][:,k] for k in keys],axis=1)
if __name__=='__main__':
 for s in ['right_','left_']:mapped(s)
 print('PASS | 12 hand inputs, 30 reconstructed joint channels,',len(t),'timestamps')
