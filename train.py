import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss,log_loss
from sklearn.calibration import calibration_curve
from features import load_season,add_state,game_results,add_elo,build_features,build_baseline

TRAIN=[2021,2022,2023]
TEST=[2024,2025]

def load_all():
    plays=pd.concat([add_state(load_season(s)) for s in TRAIN+TEST],ignore_index=True)
    games=add_elo(game_results(plays))
    plays=plays.merge(games[["game_id","elo_diff"]],on="game_id")
    plays=plays.dropna(subset=["t","margin"])
    return plays,games

def fit(X,y):
    model=LogisticRegression(C=1e6,max_iter=1000)
    model.fit(X,y)
    return model

def spread_features(d):
    X=build_features(d)
    s=d.home_team_spread.to_numpy()/6
    tf=d.t.to_numpy()/2880
    X["elo_logit_times_tf"]=s*tf
    X["elo_logit"]=s
    return X.rename(columns={"elo_logit_times_tf":"spread_times_tf","elo_logit":"spread"})

def score(name,y,p,phase):
    rows=[{"model":name,"phase":"all plays","brier":brier_score_loss(y,p),"log_loss":log_loss(y,p),"plays":len(y)}]
    for q,label in [(1,"Q1"),(2,"Q2"),(3,"Q3"),(4,"Q4"),(5,"OT")]:
        m=phase==q if q<5 else phase>=5
        if m.sum()>0:
            rows.append({"model":name,"phase":label,"brier":brier_score_loss(y[m],p[m]),"log_loss":log_loss(y[m],p[m],labels=[0,1]),"plays":int(m.sum())})
    return rows

def reliability_plot(y,p_full,p_base):
    plt.figure(figsize=(6,6))
    for p,label,c in [(p_base,"Score-only baseline","#9aa4b6"),(p_full,"Full model","#1a6fc4")]:
        frac,mean=calibration_curve(y,p,n_bins=15,strategy="quantile")
        plt.plot(mean,frac,"o-",label=label,color=c)
    plt.plot([0,1],[0,1],"--",color="black",lw=1,label="Perfect calibration")
    plt.xlabel("Predicted home win probability")
    plt.ylabel("Actual home win rate")
    plt.title("Calibration on 2023-24 and 2024-25 seasons")
    plt.legend()
    plt.tight_layout()
    plt.savefig("figures/reliability_curve.png",dpi=150)
    plt.close()

def game_plot(g,title,path):
    elapsed=np.where(g.period_number<=4,2880-g.t,2880+(g.period_number-5)*300+(300-g.t))
    plt.figure(figsize=(9,4))
    plt.plot(elapsed/60,g.wp,color="#1a6fc4")
    plt.axhline(0.5,color="black",lw=0.8,ls="--")
    for x in [12,24,36,48]:
        plt.axvline(x,color="#dfe4ec",lw=0.8)
    plt.ylim(0,1)
    plt.xlabel("Minutes played")
    plt.ylabel(f"{g.home_team_abbrev.iloc[0]} win probability")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path,dpi=150)
    plt.close()

def main():
    plays,games=load_all()
    train=plays[plays.season.isin(TRAIN)]
    test=plays[plays.season.isin(TEST)].copy()
    y_tr=train.home_win.to_numpy()
    y_te=test.home_win.to_numpy()
    phase=test.period_number.to_numpy()

    base=fit(build_baseline(train),y_tr)
    full=fit(build_features(train),y_tr)
    p_base=base.predict_proba(build_baseline(test))[:,1]
    p_full=full.predict_proba(build_features(test))[:,1]
    test["wp"]=p_full

    rows=score("Score-only baseline",y_te,p_base,phase)+score("Full model (Elo)",y_te,p_full,phase)

    has=train.home_team_spread.notna()
    has_te=test.home_team_spread.notna().to_numpy()
    spread=fit(spread_features(train[has]),y_tr[has.to_numpy()])
    p_spread=spread.predict_proba(spread_features(test[has_te]))[:,1]
    rows+=score("Full model (Vegas spread)",y_te[has_te],p_spread,phase[has_te])
    metrics=pd.DataFrame(rows)
    metrics.to_csv("results/metrics.csv",index=False)

    first=test.groupby("game_id").head(1)
    pre_acc=((first.wp>0.5).astype(int)==first.home_win).mean()

    coef=pd.Series(full.coef_[0],index=build_features(train).columns)
    coef["intercept"]=full.intercept_[0]
    coef.to_csv("results/coefficients.csv",header=["value"])

    reliability_plot(y_te,p_full,p_base)

    test["swing"]=test.groupby("game_id").wp.diff().abs()
    close=test[test.final_margin.abs()<=5]
    top=close.nlargest(10,"swing")
    keep=["game_date","away_team_abbrev","home_team_abbrev","period_number","clock_minutes","clock_seconds","home_score","away_score","text","swing"]
    top[keep].to_csv("results/top_moments.csv",index=False)

    low=test.assign(winner_wp=np.where(test.home_win==1,test.wp,1-test.wp)).groupby("game_id").winner_wp.min()
    comeback=low.idxmin()
    g=test[test.game_id==comeback]
    title=f"{g.away_team_abbrev.iloc[0]} at {g.home_team_abbrev.iloc[0]}, {str(g.game_date.iloc[0])[:10]}: biggest comeback in test set"
    game_plot(g,title,"figures/biggest_comeback.png")

    print(metrics.to_string(index=False))
    print("\npre-game accuracy (Elo):",round(pre_acc,4),"on",len(first),"games")
    print("\ncoefficients:\n",coef.round(4).to_string())
    print("\nbiggest comeback: winner's lowest win probability",round(low.min(),4))
    print("\ntop moments:\n",top[keep].to_string(index=False))
    print("\ntrain plays",len(train),"test plays",len(test),"train games",train.game_id.nunique(),"test games",test.game_id.nunique())

if __name__=="__main__":
    main()
