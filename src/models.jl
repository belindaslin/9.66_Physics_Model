using Gen, LinearAlgebra, Statistics

const GRAVITY = 350.0
const RADIUS = 20.0
const GROUND = 20.0
const SHELF_TOP = 250.0

# observations are a matrix with columns time, x, y (positive upward).
function physical_features(obs, edge, supported)
    t, x, y = obs[:,1], obs[:,2], obs[:,3]
    i = (length(t)-7):length(t)
    tc = t[i] .- mean(t[i])
    vx = dot(tc,x[i].-mean(x[i])) / dot(tc,tc)
    vy = supported ? 0.0 : dot(tc,y[i].-mean(y[i])) / dot(tc,tc)
    start = supported ? edge : x[end]
    h = max((supported ? SHELF_TOP+RADIUS : y[end])-(GROUND+RADIUS),0.)
    fall = (vy+sqrt(vy^2+2*GRAVITY*h))/GRAVITY
    return start,vx,fall
end

function physical_prediction(obs, edge, supported, speed_sd, response_sd)
    start,vx,fall = physical_features(obs,edge,supported)
    return start+vx*fall, hypot(speed_sd*fall,response_sd)
end

# Velocity uncertainty is an explicit latent choice in the physical program.
@gen function physical_trial(obs, edge, supported, speed_sd, response_sd)
    start,vx,fall = physical_features(obs,edge,supported)
    perceived_v = @trace(normal(vx,speed_sd), :perceived_velocity)
    response = @trace(normal(start+perceived_v*fall,response_sd), :response)
    return response
end

function transition(dt,qx,qy)
    F = [1. 0. dt 0.; 0. 1. 0. dt; 0. 0. 1. 0.; 0. 0. 0. 1.]
    Q = zeros(4,4)
    for (p,v,q) in ((1,3,qx),(2,4,qy))
        Q[[p,v],[p,v]] = q .* [dt^3/3 dt^2/2; dt^2/2 dt]
    end
    return F,Q
end

function kalman_filter(obs,qx,qy,observation_sd=2.0)
    H = [1. 0. 0. 0.; 0. 1. 0. 0.]
    R = observation_sd^2 .* Matrix{Float64}(I,2,2)
    Id = Matrix{Float64}(I,4,4)
    m = [obs[1,2],obs[1,3],0.,0.]
    P = diagm([observation_sd^2,observation_sd^2,300.0^2,300.0^2])
    for i in 2:size(obs,1)
        F,Q = transition(obs[i,1]-obs[i-1,1],qx,qy)
        m = F*m; P = F*P*F'+Q
        K = (P*H')/(H*P*H'+R)
        m = m + K*(obs[i,2:3]-H*m)
        A = Id-K*H; P = A*P*A'+K*R*K'
    end
    return m,P
end

function kalman_prediction(obs,qx,qy,horizon,response_sd,observation_sd=2.)
    m,P = kalman_filter(obs,qx,qy,observation_sd)
    F,Q = transition(horizon,qx,qy)
    m = F*m; P = F*P*F'+Q
    return m[1],sqrt(P[1,1]+response_sd^2)
end

# The Kalman filter analytically marginalizes the Gaussian state uncertainty.
@gen function kalman_trial(obs,qx,qy,horizon,response_sd,observation_sd)
    m,P = kalman_filter(obs,qx,qy,observation_sd)
    F,Q = transition(horizon,qx,qy)
    m = F*m; P = F*P*F'+Q
    x_future = @trace(normal(m[1],sqrt(P[1,1])), :future_x)
    response = @trace(normal(x_future,response_sd), :response)
    return response
end
