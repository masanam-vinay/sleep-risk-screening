import numpy as np, pandas as pd, joblib, importlib, os
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix, recall_score, f1_score
# name: (minimum, maximum, default)
LIFE={"age":(18,90,30),"bmi":(14,50,24),"stress_level":(1,10,5),"caffeine_mg":(0,800,150),"screen_hours":(0,16,5),
      "activity_min":(0,240,30),"sleep_hours":(2,12,7),"bedtime_hour":(0,23,23),"wake_hour":(0,23,7)}
WEAR={"heart_rate":(40,130,70),"hrv_ms":(10,150,50),"spo2":(85,100,97),"daily_steps":(0,30000,6000),"resp_rate":(8,30,15),"sleep_efficiency":(40,100,85)}
FEATURES=[*LIFE,*WEAR]; LABELS=["Low","Moderate","High"]; MODEL="data/model.joblib"
def synthetic(n=2000,seed=42):
    g=np.random.default_rng(seed)
    d=pd.DataFrame({k:np.clip(g.normal(v[2],(v[1]-v[0])/9,n),v[0],v[1]).round(1) for k,v in {**LIFE,**WEAR}.items()})
    d["bedtime_hour"]=g.choice([21,22,23,0,1,2],n); d["wake_hour"]=g.choice([5,6,7,8,9],n)
    # SYNTHETIC demonstration labels from a made-up score, not medical thresholds
    s=(7-d.sleep_hours)*.8+(d.stress_level-5)*.35+(d.screen_hours-5)*.15+(d.caffeine_mg-150)/250+(85-d.sleep_efficiency)/10+g.normal(0,.6,n)
    d["risk"]=np.digitize(s,np.quantile(s,[.5,.8]))
    for c in FEATURES: d.loc[g.random(n)<(.25 if c in WEAR else .05),c]=np.nan
    return d
def available():
    m={"Random Forest":RandomForestClassifier(n_estimators=150,random_state=0,n_jobs=-1),"Extra Trees":ExtraTreesClassifier(n_estimators=150,random_state=0,n_jobs=-1)}
    for name,mod,cls,kw in [("XGBoost","xgboost","XGBClassifier",dict(n_estimators=150,max_depth=4)),
        ("LightGBM","lightgbm","LGBMClassifier",dict(n_estimators=150,verbose=-1)),
        ("CatBoost","catboost","CatBoostClassifier",dict(iterations=150,verbose=0,allow_writing_files=False))]:
        try: m[name]=getattr(importlib.import_module(mod),cls)(**kw)
        except Exception: pass
    return m
def pipe(model,indicator=True):
    return Pipeline([("impute",SimpleImputer(strategy="median",add_indicator=indicator,keep_empty_features=True)),("model",model)])
def train(d,progress=lambda x:None):
    miss=set(FEATURES+["risk"])-set(d.columns)
    if miss: raise ValueError(f"Missing columns: {sorted(miss)}")
    X=d[FEATURES].apply(pd.to_numeric,errors="coerce"); y=d.risk.astype(int)
    if set(y)!={0,1,2}: raise ValueError("risk must contain the labels 0, 1 and 2")
    a,b,ya,yb=train_test_split(X,y,test_size=.25,stratify=y,random_state=0)
    models=available(); res={}; fitted={}
    for i,(n,m) in enumerate(models.items()):
        p=pipe(m).fit(a,ya); pr=p.predict_proba(b); yh=pr.argmax(1)
        P,R,F,_=precision_recall_fscore_support(yb,yh,average="macro",zero_division=0)
        auc=roc_auc_score(yb,pr,multi_class="ovr"); high=recall_score(yb,yh,labels=[2],average="macro")
        res[n]=dict(accuracy=accuracy_score(yb,yh),precision=P,recall=R,f1=F,roc_auc=auc,high_recall=high,score=.4*F+.3*auc+.3*high)
        fitted[n]=p; progress((i+1)/len(models))
    best=max(res,key=lambda n:res[n]["score"]); proba=fitted[best].predict_proba(b)
    robust=[]; g=np.random.default_rng(1)
    variants={"Median only":pipe(models[best].__class__(**models[best].get_params()),False).fit(a,ya),"Median + indicators":fitted[best]}
    for rate in (0,.1,.3,.5):
        bm=b.mask(g.random(b.shape)<rate)
        for n,p in variants.items(): robust.append(dict(extra_missing=int(rate*100),method=n,f1=f1_score(yb,np.ravel(p.predict(bm)).astype(int),average="macro")))
    art=dict(model=fitted[best],best=best,results=res,y=yb.values,proba=proba,cm=confusion_matrix(yb,proba.argmax(1)),robust=pd.DataFrame(robust),sample=b.head(150))
    joblib.dump(art,MODEL); return art
def load(): return joblib.load(MODEL) if os.path.exists(MODEL) else None
def predict(art,values):
    x=pd.DataFrame([values],columns=FEATURES).astype(float); p=art["model"].predict_proba(x)[0]
    return LABELS[int(p.argmax())],float(p.max())

def advice(v):
    """
    Generate exactly 4 suggestions based on
    lifestyle and wearable input values.
    """

    # Identify sleep-related warning indicators
    sleep_low = v.get("sleep_hours") is not None and v["sleep_hours"] < 7
    stress_high = v.get("stress_level") is not None and v["stress_level"] >= 7
    caffeine_high = v.get("caffeine_mg") is not None and v["caffeine_mg"] > 200
    screen_high = v.get("screen_hours") is not None and v["screen_hours"] > 6
    activity_low = v.get("activity_min") is not None and v["activity_min"] < 30
    efficiency_low = v.get("sleep_efficiency") is not None and v["sleep_efficiency"] < 80
    spo2_low = v.get("spo2") is not None and v["spo2"] < 94

    # Count warning indicators
    warning_count = sum([
        sleep_low,
        stress_high,
        caffeine_high,
        screen_high,
        activity_low,
        efficiency_low,
        spo2_low
    ])

    # Determine category using the same trained model
    art = load()

    if art is None:
        return [
            "Maintain a regular sleep schedule.",
            "Reduce screen exposure before bedtime.",
            "Continue regular physical activity.",
            "Avoid caffeine close to bedtime."
        ]

    risk, probability = predict(art, v)

    # LOW RISK
    if risk == "Low":
        return [
            "Maintain a consistent sleep schedule and aim for 7-9 hours of sleep.",
            "Reduce mobile and screen usage before bedtime.",
            "Continue regular physical activities such as walking or exercise.",
            "Avoid consuming caffeine close to bedtime."
        ]

    # MODERATE RISK
    elif risk == "Moderate":
        return [
            "Try to improve your sleep duration by following a regular bedtime.",
            "Reduce screen time at least 30-60 minutes before sleeping.",
            "Practice relaxation techniques such as meditation or deep breathing.",
            "Avoid caffeine during the evening and maintain a healthy daily routine."
        ]

    # HIGH RISK
    else:
        return [
            "Prioritize sufficient sleep and maintain a consistent sleep schedule.",
            "Avoid excessive mobile usage and screen exposure before bedtime.",
            "Limit caffeine intake, especially during the evening.",
            "Consider consulting a qualified healthcare professional if sleep difficulties persist."
        ]

