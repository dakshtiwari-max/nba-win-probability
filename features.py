import numpy as np
import pandas as pd

COLS=["game_id","season","season_type","game_date","game_play_number","period_number",
      "clock_minutes","clock_seconds","home_score","away_score","offense_team_id",
      "home_team_id","away_team_id","home_team_abbrev","away_team_abbrev",
      "home_team_spread","type_text","text"]

def load_season(season):
    d=pd.read_parquet(f"data/play_by_play_{season}.parquet",columns=COLS)
    d=d[d.season_type.isin([2,3])]
    d=d.sort_values(["game_id","game_play_number"]).reset_index(drop=True)
    return d

def time_left(d):
    clock=d.clock_minutes.astype(float)*60+d.clock_seconds.astype(float)
    regulation=(4-d.period_number).clip(lower=0)*720+clock
    return np.where(d.period_number<=4,regulation,clock)

def add_state(d):
    d=d.copy()
    d["t"]=time_left(d)
    d["margin"]=d.home_score-d.away_score
    nxt=d.groupby("game_id").offense_team_id.shift(-1)
    d["poss"]=np.select([nxt==d.home_team_id,nxt==d.away_team_id],[1,-1],0)
    last=d.groupby("game_id").tail(1).set_index("game_id")
    win=(last.home_score>last.away_score).astype(int)
    final=last.home_score-last.away_score
    d["home_win"]=d.game_id.map(win)
    d["final_margin"]=d.game_id.map(final)
    return d

def game_results(d):
    g=d.groupby("game_id").agg(season=("season","first"),date=("game_date","first"),
        home=("home_team_id","first"),away=("away_team_id","first"),
        home_score=("home_score","last"),away_score=("away_score","last"),
        spread=("home_team_spread","first"))
    g=g.reset_index().sort_values(["date","game_id"]).reset_index(drop=True)
    g["home_win"]=(g.home_score>g.away_score).astype(int)
    return g

def add_elo(games,k=20,home_adv=70,carry=0.75):
    rating={}
    season=None
    pre=[]
    for row in games.itertuples():
        if row.season!=season:
            season=row.season
            for team in rating:
                rating[team]=1500+carry*(rating[team]-1500)
        rh=rating.get(row.home,1500)
        ra=rating.get(row.away,1500)
        diff=rh+home_adv-ra
        pre.append(diff)
        expect=1/(1+10**(-diff/400))
        change=k*(row.home_win-expect)
        rating[row.home]=rh+change
        rating[row.away]=ra-change
    games=games.copy()
    games["elo_diff"]=pre
    return games

def build_features(d):
    t=d.t.to_numpy()
    tf=t/2880
    root=np.sqrt(t+1)
    pre=d.elo_diff.to_numpy()/400*np.log(10)
    X=pd.DataFrame({
        "margin_over_root_t":d.margin.to_numpy()/root,
        "possession_over_root_t":d.poss.to_numpy()/root,
        "elo_logit_times_tf":pre*tf,
        "elo_logit":pre,
    })
    return X

def build_baseline(d):
    root=np.sqrt(d.t.to_numpy()+1)
    return pd.DataFrame({"margin_over_root_t":d.margin.to_numpy()/root})
