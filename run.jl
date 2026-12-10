using Gen, CSV, DataFrames, Optim, Statistics, Random
include(joinpath(@__DIR__,"src","models.jl"))
const ROOT=@__DIR__
# Same model as Python, exact Gaussian marginal for maximum likelihood.
const SUPPORT_BOTH="--both" in ARGS
const BY_CONDITION="--by-condition" in ARGS
const QY=100.0
const OBS_SD=2.0
trials=CSV.read(joinpath(ROOT,"data","trials.csv"),DataFrame)
frames=CSV.read(joinpath(ROOT,"data","observations.csv"),DataFrame)
keys=sort(unique(trials.key))
obs=Dict(k=>Matrix{Float64}(frames[frames.key .== k,[:t,:x,:y]]) for k in keys)
keyindex=Dict(k=>i for (i,k) in enumerate(keys))
indices=[keyindex[k] for k in trials.key]
features=[physical_features(obs[k],parse(Int,last(split(k,'_'))) < 3 ? 200. : 290., SUPPORT_BOTH || occursin("_shelf_",k)) for k in keys]
function components(model,t)
    if model=="physical"
        return [(start+v*fall,hypot(exp(t[1])*fall,exp(t[2]))) for (start,v,fall) in features]
    end
    return [kalman_prediction(obs[k],exp(t[1]),QY,t[3],exp(t[2]),OBS_SD) for k in keys]
end
function fit_model(model,sel)
    if model=="physical"
        lower=log.([.1,1.]);upper=log.([300.,400.]);starts=[log.([25.,50.])]
    else
        lower=[log(.01),log(1.),.05];upper=[log(1e5),log(400.),6.];starts=[[log(100.),log(40.),2.],[log(1000.),log(40.),3.]]
    end
    function objective(t)
        a=components(model,t)
        return -sum(Gen.logpdf(normal,trials.response[i],a[indices[i]]...) for i in sel)
    end
    fits=[optimize(objective,lower,upper,x,Fminbox(LBFGS()),Optim.Options(iterations=150)) for x in starts]
    best=fits[argmin(Optim.minimum.(fits))]
    !Optim.converged(best) && @warn "Optimizer did not report convergence" model
    return Optim.minimizer(best),Optim.converged(best)
end
out=joinpath(ROOT,"results","julia_"*(SUPPORT_BOTH ? "both" : "visible")*(BY_CONDITION ? "_by_condition" : "_pooled"));mkpath(out)
params=DataFrame(model=String[],fit_group=String[],converged=Bool[],speed_sd=Float64[],response_sd=Float64[],qx=Float64[],qy_fixed=Float64[],horizon=Float64[])
predictions=DataFrame[]
for model in ["physical","kalman"]
    pred=copy(trials);pred.model=fill(model,nrow(pred));pred.mean=fill(NaN,nrow(pred));pred.sd=fill(NaN,nrow(pred))
    for group in (BY_CONDITION ? sort(unique(trials.group)) : ["pooled"])
        mask=group=="pooled" ? trues(nrow(trials)) : trials.group .== group
        for fold in sort(unique(trials.fold))
            train=findall(mask .& (trials.fold .!= fold)); test=findall(mask .& (trials.fold .== fold));isempty(test) && continue
            t,_=fit_model(model,train);a=components(model,t)
            for i in test
                pred.mean[i],pred.sd[i]=a[indices[i]]
            end
        end
        t,ok=fit_model(model,findall(mask))
        if model=="physical"
            push!(params,(model,group,ok,exp(t[1]),exp(t[2]),NaN,NaN,NaN))
        else
            push!(params,(model,group,ok,NaN,exp(t[2]),exp(t[1]),QY,t[3]))
        end
    end
    @assert all(isfinite,pred.mean)
    pred.loglik=[Gen.logpdf(normal,r.response,r.mean,r.sd) for r in eachrow(pred)]
    pred.squared_error=(pred.response.-pred.mean).^2
    push!(predictions,pred)
end
p=vcat(predictions...)
metrics=combine(groupby(p,[:model,:group]),nrow=>:n,:loglik=>mean=>:heldout_loglik_per_trial,:squared_error=>(x->sqrt(mean(x)))=>:rmse_px)
CSV.write(joinpath(out,"metrics.csv"),metrics);CSV.write(joinpath(out,"parameters.csv"),params);CSV.write(joinpath(out,"heldout_predictions.csv"),p)
println(metrics)
