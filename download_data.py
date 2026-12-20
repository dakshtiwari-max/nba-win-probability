import os
import urllib.request

SEASONS=[2021,2022,2023,2024,2025]
URL="https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_pbp/play_by_play_{}.parquet"

os.makedirs("data",exist_ok=True)
for s in SEASONS:
    path=f"data/play_by_play_{s}.parquet"
    if os.path.exists(path):
        print("already have",path)
        continue
    print("downloading season",s)
    urllib.request.urlretrieve(URL.format(s),path)
print("done")
