"""Two trackers. Units: pixels and seconds, vertical axis positive upward."""
import numpy as np
G=350.; RADIUS=20.; GROUND=20.; SHELF_TOP=250.

def physical_features(obs, edge, supported):
    """Idealized surface contact then ballistic flight; no edge tipping or drag."""
    t,x,y=obs.T
    v=np.polyfit(t[-8:],x[-8:],1)[0]
    vy=np.polyfit(t[-8:],y[-8:],1)[0]
    start=edge if supported else x[-1]
    height=max((SHELF_TOP+RADIUS if supported else y[-1])-(GROUND+RADIUS),0.)
    vy=0. if supported else vy
    fall=(vy+np.sqrt(vy**2+2*G*height))/G
    return start,v,fall

def physical_prediction(obs, edge, supported, speed_noise, response_noise):
    start,v,fall=physical_features(obs,edge,supported)
    return start+v*fall, np.hypot(speed_noise*fall,response_noise)

def transition(dt,qx,qy):
    F=np.array([[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1.]])
    Q=np.zeros((4,4))
    for p,v,q in [(0,2,qx),(1,3,qy)]:
        Q[np.ix_([p,v],[p,v])]=q*np.array([[dt**3/3,dt**2/2],[dt**2/2,dt]])
    return F,Q

def kalman_filter(obs,qx,qy,observation_sd=2.):
    """Filter 2D positions from video frames; no future observations."""
    t,x,y=obs.T; H=np.eye(4)[:2]; R=np.eye(2)*observation_sd**2
    m=np.array([x[0],y[0],0.,0.]); P=np.diag([observation_sd**2]*2+[300.**2]*2)
    I=np.eye(4)
    for i in range(1,len(t)):
        F,Q=transition(t[i]-t[i-1],qx,qy); m=F@m; P=F@P@F.T+Q
        K=np.linalg.solve(H@P@H.T+R,H@P).T
        m=m+K@(np.array([x[i],y[i]])-H@m)
        A=I-K@H; P=A@P@A.T+K@R@K.T
    return m,P

def kalman_prediction(obs,qx,qy,horizon,response_noise,observation_sd=2.):
    """Fixed-time horizontal readout, NOT physical ground crossing."""
    m,P=kalman_filter(obs,qx,qy,observation_sd)
    F,Q=transition(horizon,qx,qy); m=F@m; P=F@P@F.T+Q
    return m[0],np.sqrt(P[0,0]+response_noise**2)
