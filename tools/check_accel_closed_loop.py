"""Minimal closed-loop check (usage: python3 tools/check_accel_closed_loop.py deploy deploy/policy.npz): same airframe + PX4 rate loop model as the repo, ideal sensors
(no latency/noise), ONLY the accelerometer model differs:
  real : specific force in body frame (what a real IMU / MAVROS gives)
  isaac: Isaac Lab lazy IMU as trained: (v_now - v_at_last_read)/dt_phys + g_bias, rotated to body
"""
import sys, math, numpy as np
sys.path.insert(0, sys.argv[1]); from dd24_policy_core import Policy
P=Policy(sys.argv[2]); m=0.828; g=9.81; I=np.diag([3.593e-3,3.9e-3,6.106e-3]); L=0.1133/math.sqrt(2)
Fmax=10.8; kc=0.4; tau=0.03; yawc=0.0125; dt=1/200; dec=4
Pg=np.array([.15,.15,.2]); Ig=np.array([.2,.2,.1]); Dg=np.array([.003,.003,0])
AR=np.array([[-1,-1,1,1],[-1,1,1,-1],[-1,1,-1,1]],float); MIX=np.array([.7071,.7071,1.])
def lpf(c): rc=1/(2*math.pi*c); return dt/(dt+rc)
def qmul(a,b):
    w1,x1,y1,z1=a; w2,x2,y2,z2=b
    return np.array([w1*w2-x1*x2-y1*y2-z1*z2,w1*x2+x1*w2+y1*z2-z1*y2,w1*y2-x1*z2+y1*w2+z1*x2,w1*z2+x1*y2-y1*x2+z1*w2])
def R(q):
    w,x,y,z=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],[2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],[2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])
def fly(mode, seed, T=15.0, tgt=0.8):
    rng=np.random.default_rng(seed)
    p=np.array([0,0,tgt+rng.uniform(-.2,.2)]); v=rng.uniform(-.3,.3,3); q=np.array([1.,0,0,0]); w=rng.uniform(-.5,.5,3)
    u=np.full(4,0.27); integ=np.zeros(3); gf=np.zeros(3); pgf=np.zeros(3); dgf=np.zeros(3)
    cmd=np.zeros(4); hist=[]; v_last_read=v.copy(); step=0
    for k in range(int(T/dt)):
        Rm=R(q)
        if k%dec==0:
            gr=Rm.T@np.array([0,0,-1.])
            fz=((1-kc)*u+kc*u*u).sum()*Fmax/m
            if mode=="real" or step<3: acc=np.array([0,0,fz]) if (mode=="real") else -gr*g
            else: acc=Rm.T@((v-v_last_read)/dt+np.array([0,0,g]))
            v_last_read=v.copy()
            acc=np.clip(acc,-30,30)
            h=p[2]/max(-gr[2],0.1)
            vb=Rm.T@v
            fr=np.concatenate([acc,w,gr,[min(h,4)/4,1,1,1,1],cmd,[vb[0],vb[1],1.0],[tgt]])
            hist=[fr]*8 if not hist else hist[1:]+[fr]
            cmd=2*P(np.concatenate(hist))-1; step+=1
            thr=0.27+0.2*cmd[0]; rsp=cmd[1:]*np.array([2.5,2.5,1.5])
        # PX4 rate loop
        gf=gf+lpf(40)*(w-gf); dg=(gf-pgf)/dt; pgf=gf.copy(); dgf=dgf+lpf(20)*(dg-dgf)
        e=rsp-gf; integ=np.clip(integ+np.clip(1-(e/math.radians(400))**2,0,1)*Ig*e*dt,-.3,.3)
        tq=Pg*e+integ-Dg*dgf
        uc=thr+(tq*MIX)@AR; uc-=max(uc.max()-1,0); uc+=max(0.04-uc.min(),0); uc=np.clip(uc,.04,1)
        u=u+(uc-u)*(dt/(tau+dt)); f=((1-kc)*u+kc*u*u)*Fmax
        tau_b=np.array([L*((f[2]+f[3])-(f[0]+f[1])),L*((f[1]+f[2])-(f[0]+f[3])),yawc*((f[1]+f[3])-(f[0]+f[2]))])
        a=Rm@np.array([0,0,f.sum()/m])-np.array([0,0,g])
        v=v+a*dt; p=p+v*dt
        w=w+np.linalg.solve(I,tau_b-np.cross(w,I@w))*dt
        q=qmul(q,np.concatenate([[1],0.5*w*dt])); q/=np.linalg.norm(q)
        tilt=math.degrees(math.acos(np.clip(R(q)[2,2],-1,1)))
        if p[2]<0.05 or tilt>70 or abs(p[0])>1.5 or abs(p[1])>1.5 or p[2]>2.5:
            return k*dt, tilt, p
    return T, tilt, p
for mode in ("isaac","real"):
    res=[fly(mode,s) for s in range(20)]
    surv=sum(r[0]>=15.0 for r in res)
    print(f"{mode:6s} accel: survived 15 s in {surv}/20 | mean time aloft {np.mean([r[0] for r in res]):5.1f} s | examples:",
          "; ".join(f"t={r[0]:.1f}s tilt={r[1]:.0f}° z={r[2][2]:.2f} xy=({r[2][0]:+.2f},{r[2][1]:+.2f})" for r in res[:3]))
