import sys
from train import load_all,fit,game_plot,TRAIN
from features import build_features

def main():
    if len(sys.argv)<4:
        print("use: python plot_game.py AWAY HOME YYYY-MM-DD   (example: python plot_game.py BOS NY 2024-10-22)")
        return
    away,home,date=sys.argv[1].upper(),sys.argv[2].upper(),sys.argv[3]
    plays,games=load_all()
    train=plays[plays.season.isin(TRAIN)]
    model=fit(build_features(train),train.home_win)
    g=plays[(plays.away_team_abbrev==away)&(plays.home_team_abbrev==home)&(plays.game_date.astype(str).str[:10]==date)].copy()
    if g.empty:
        print("game not found, check team abbreviations and date")
        return
    g["wp"]=model.predict_proba(build_features(g))[:,1]
    path=f"figures/{away}_at_{home}_{date}.png"
    game_plot(g,f"{away} at {home}, {date}",path)
    print("saved",path)

if __name__=="__main__":
    main()
