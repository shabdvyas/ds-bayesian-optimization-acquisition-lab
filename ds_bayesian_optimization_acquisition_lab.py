#!/usr/bin/env python3
"""Bayesian optimisation with a Gaussian-process surrogate and Expected Improvement acquisition."""
import math, random
random.seed(42)

def mean(xs): return sum(xs)/len(xs) if xs else 0.0
def variance(xs):
    m=mean(xs); return sum((x-m)**2 for x in xs)/len(xs) if xs else 0.0
def std(xs): return math.sqrt(variance(xs))
def rmse(a,b): return math.sqrt(mean([(x-y)**2 for x,y in zip(a,b)]))
def mae(a,b): return mean([abs(x-y) for x,y in zip(a,b)])
def dot(a,b): return sum(x*y for x,y in zip(a,b))
def clamp(x,lo,hi): return max(lo,min(hi,x))
def fmt(xs,nd=3): return "["+", ".join(f"{x:.{nd}f}" for x in xs)+"]"
def bar(label,value,scale=40):
    n=int(clamp(abs(value),0,1)*scale) if abs(value)<=1 else int(min(scale,abs(value)))
    print(f"{label:<28} {value:8.3f} "+"#"*n)


def percentile(xs,q):
    if not xs: return 0.0
    s=sorted(xs); pos=q*(len(s)-1); lo=int(pos); hi=min(lo+1,len(s)-1)
    return s[lo]+(s[hi]-s[lo])*(pos-lo)
def median(xs): return percentile(xs,0.5)
def correlation(a,b):
    ma,mb=mean(a),mean(b)
    num=sum((x-ma)*(y-mb) for x,y in zip(a,b))
    den=math.sqrt(sum((x-ma)**2 for x in a)*sum((y-mb)**2 for y in b)) or 1.0
    return num/den
def zscores(xs):
    m,s=mean(xs),std(xs) or 1.0
    return [(x-m)/s for x in xs]
def train_test_split(X,y,test_frac=0.25,seed=42):
    idx=list(range(len(y))); random.Random(seed).shuffle(idx)
    cut=int(len(y)*(1-test_frac)); tr,te=idx[:cut],idx[cut:]
    return [X[i] for i in tr],[X[i] for i in te],[y[i] for i in tr],[y[i] for i in te]
def summary_stats(xs,label="values"):
    print(f"{label}: n={len(xs)} mean={mean(xs):.3f} median={median(xs):.3f} "
          f"std={std(xs):.3f} min={min(xs):.3f} max={max(xs):.3f} "
          f"p25={percentile(xs,0.25):.3f} p75={percentile(xs,0.75):.3f}")
def ascii_histogram(xs,bins=10,label="histogram"):
    lo,hi=min(xs),max(xs); width=(hi-lo)/bins or 1.0
    counts=[0]*bins
    for x in xs: counts[min(bins-1,int((x-lo)/width))]+=1
    peak=max(counts) or 1
    print(label)
    for i,c in enumerate(counts):
        print(f" {lo+i*width:7.2f} |"+"#"*int(c/peak*36)+f" {c}")
    return counts

def solve(A,b):
    n=len(b); M=[row[:]+[b[i]] for i,row in enumerate(A)]
    for col in range(n):
        piv=max(range(col,n),key=lambda r:abs(M[r][col])); M[col],M[piv]=M[piv],M[col]
        d=M[col][col]; M[col]=[v/d for v in M[col]]
        for r in range(n):
            if r!=col and M[r][col]!=0:
                f=M[r][col]; M[r]=[M[r][j]-f*M[col][j] for j in range(n+1)]
    return [M[i][n] for i in range(n)]

def objective(x): return math.sin(3*x)+0.5*math.cos(7*x)-0.15*(x-2)**2

class GPSurrogate:
    def __init__(self,ls=0.8): self.ls=ls
    def kernel(self,a,b): return math.exp(-((a-b)**2)/(2*self.ls**2))
    def fit(self,X,y):
        self.X=X; n=len(X)
        self.K=[[self.kernel(X[i],X[j])+(0.01 if i==j else 0) for j in range(n)] for i in range(n)]
        self.alpha=solve(self.K,y); return self
    def predict(self,x):
        k=[self.kernel(x,xi) for xi in self.X]
        mu=dot(k,self.alpha); var=max(0.0,1.0-dot(k,solve(self.K,k)))
        return mu,math.sqrt(var)

def expected_improvement(mu,sigma,best):
    if sigma<1e-9: return 0.0
    z=(mu-best)/sigma
    cdf=0.5*(1+math.erf(z/math.sqrt(2)))
    pdf=math.exp(-z*z/2)/math.sqrt(2*math.pi)
    return (mu-best)*cdf+sigma*pdf

def bayesian_optimize(rounds=14):
    X=[0.3,2.4,4.6]; y=[objective(x) for x in X]; history=[]
    grid=[i*0.05 for i in range(121)]
    for r in range(rounds):
        gp=GPSurrogate().fit(X,y); best=max(y)
        scored=[(expected_improvement(*gp.predict(x),best),x) for x in grid]
        ei,x_next=max(scored); y_next=objective(x_next)
        X.append(x_next); y.append(y_next); history.append((r+1,x_next,y_next,max(y)))
    return X,y,history

def main():
    print("=== Bayesian Optimisation Acquisition Lab ===")
    grid=[i*0.01 for i in range(601)]
    true_best=max(grid,key=objective)
    print(f"True optimum near x={true_best:.2f}, f={objective(true_best):.3f}")
    X,y,hist=bayesian_optimize()
    for r,x,fx,best in hist:
        print(f" round {r:2d}: tried x={x:.2f} f={fx:.3f} best so far={best:.3f}")
    print(f"Bayesian opt best after {len(y)} evals: {max(y):.3f}")
    random.seed(1)
    rand_best=max(objective(random.uniform(0,6)) for _ in range(len(y)))
    print(f"Random search best with same budget: {rand_best:.3f}")
    print("EI balances exploiting good regions with exploring uncertain ones.")

if __name__=="__main__":
    main()
