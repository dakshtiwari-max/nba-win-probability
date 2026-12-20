import json
import numpy as np
from sklearn.calibration import calibration_curve
from train import load_all,fit,TRAIN,TEST
from features import build_features,build_baseline

plays,games=load_all()
train=plays[plays.season.isin(TRAIN)]
test=plays[plays.season.isin(TEST)].copy()
full=fit(build_features(train),train.home_win)
base=fit(build_baseline(train),train.home_win)
test["wp"]=full.predict_proba(build_features(test))[:,1]
test["wp_base"]=base.predict_proba(build_baseline(test))[:,1]
test["elapsed"]=np.where(test.period_number<=4,2880-test.t,2880+(test.period_number-5)*300+(300-test.t))/60
test["swing"]=test.groupby("game_id").wp.diff().abs()

coef=dict(zip(build_features(train).columns,full.coef_[0].tolist()))
coef["intercept"]=float(full.intercept_[0])

calib={}
for name,col in [("full","wp"),("base","wp_base")]:
    frac,mean=calibration_curve(test.home_win,test[col],n_bins=15,strategy="quantile")
    calib[name]=[[round(m,4),round(f,4)] for m,f in zip(mean,frac)]

from sklearn.metrics import brier_score_loss
quarters=[]
for q,label in [(1,"Q1"),(2,"Q2"),(3,"Q3"),(4,"Q4")]:
    m=test.period_number==q
    quarters.append({"q":label,"base":round(brier_score_loss(test.home_win[m],test.wp_base[m]),4),"full":round(brier_score_loss(test.home_win[m],test.wp[m]),4)})

close=test[test.final_margin.abs()<=5]
top_ids=list(dict.fromkeys(close.nlargest(40,"swing").game_id))[:9]
low=test.assign(ww=np.where(test.home_win==1,test.wp,1-test.wp)).groupby("game_id").ww.min()
ids=[low.idxmin()]+[g for g in top_ids if g!=low.idxmin()]

out=[]
for gid in ids:
    g=test[test.game_id==gid]
    k=g.swing.idxmax()
    key=g.loc[k]
    last=g.iloc[-1]
    pts=[[round(e,2),round(w,4),int(m)] for e,w,m in zip(g.elapsed,g.wp,g.margin)]
    slim=[pts[0]]
    for p in pts[1:]:
        if p[1]!=slim[-1][1] or p[2]!=slim[-1][2]:
            slim.append(p)
    out.append({"id":str(gid),"date":str(last.game_date)[:10],"home":last.home_team_abbrev,"away":last.away_team_abbrev,
        "hs":int(last.home_score),"as":int(last.away_score),"ot":bool(g.period_number.max()>4),
        "key":{"x":round(float(key.elapsed),2),"text":str(key.text),"swing":round(float(key.swing),3)},
        "pts":slim})

n_games=int(plays.game_id.nunique())
data={"coef":coef,"calib":calib,"quarters":quarters,"games":out,
      "stats":{"plays":int(len(plays)),"games":n_games,"brier_full":0.1501,"brier_base":0.1633,"brier_spread":0.1440,"pregame_acc":0.65,
               "test_games":int(test.game_id.nunique())}}
import os
os.makedirs("docs",exist_ok=True)
page=open("site_template.html").read().replace("__DATA__",json.dumps(data,separators=(",",":")).replace("<","\\u003c"))
open("docs/index.html","w").write(page)
print("saved docs/index.html, games",len(out),"bytes",len(json.dumps(data,separators=(",",":"))))
print(json.dumps(coef,indent=1))
for g in out:
    print(g["date"],g["away"],"at",g["home"],g["as"],"-",g["hs"],"OT" if g["ot"] else "",len(g["pts"]),"|",g["key"]["text"])
