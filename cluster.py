import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# load and clean:-_____________________________________________

df = pd.read_csv("IPL.csv",encoding="latin1",low_memory=False)
df = df.drop_duplicates()
team_mapping = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bengaluru": "Royal Challengers Bangalore",
    "Rising Pune Supergiant": "Rising Pune Supergiants"
}

df["batting_team"] = df["batting_team"].replace(team_mapping)
df["bowling_team"] = df["bowling_team"].replace(team_mapping)
df["match_won_by"] = df["match_won_by"].replace(team_mapping)
df = df[df["season"] !=2026]

# batting stats___________________________________________

batting = df.groupby("batting_team").agg(
    total_runs_scored   = ("runs_total", "sum"),
    balls_faced         = ("runs_total", "count"),
    matches_batted      = ("match_id",   "nunique"),
    avg_runs_per_ball   = ("runs_total", "mean"),
    # total_matches = ("match_id", "nunique")
).reset_index().rename(columns={"batting_team": "team"})

# bowling_stats____________________________________________________

bowling = df.groupby("bowling_team").agg(
    total_runs_conceded = ("runs_total", "sum"),
    balls_bowled        = ("runs_total", "count"),
    matches_bowled      = ("match_id",   "nunique"),
    avg_runs_conceded_per_ball = ("runs_total", "mean"),
).reset_index().rename(columns={"bowling_team": "team"})

# win stats________________________________________________________

wins = df[df["batting_team"] == df["match_won_by"]]

wins = df.groupby("match_won_by").agg(
    total_match_won=("match_id", "nunique")
).reset_index().rename(columns={"match_won_by": "team"})


# # merge
df2 = batting.merge(bowling, on="team", how="inner")
df2 = df2.merge(wins, on="team", how="left")

# # fill NaN with 0
df2["total_match_won"] = df2["total_match_won"].fillna(0)

# win percentage
df2["win_percentage"] = (
    df2["total_match_won"] / df2["matches_batted"]
) * 100


# avg_score:-

df2["avg_score"] = df2["total_runs_scored"]/df2["matches_batted"]

# avg_NRR:-

df2["avg_NRR"] = (df2["total_runs_scored"]/df2["balls_faced"])-(df2["total_runs_conceded"]/df2["balls_bowled"])

# how many season played bt a team:-

team_seasons = (
    df.groupby("batting_team")["season"]
    .nunique()
    .reset_index()
    .rename(columns={"batting_team": "team", "season": "total_seasons_played"})
)

df2 = df2.merge(team_seasons, on="team", how="left")
# df2 = df2[df2["total_seasons_played"] >= 5]

# avg_playoffs:-_____________________________________________________

playoff_stages = [
    "Semi Final",
    "Final",
    "3rd Place Play-Off",
    "Qualifier 1",
    "Qualifier 2",
    "Eliminator",
    "Elimination Final"
]
playoff_df = df[df["stage"].isin(playoff_stages)]
playoff_teams = pd.concat([
    playoff_df[["season", "batting_team"]].rename(columns={"batting_team": "team"}),
    playoff_df[["season", "bowling_team"]].rename(columns={"bowling_team": "team"})
])
playoff_stats = playoff_teams.groupby("team").agg(
    total_playoff_matches=("season", "nunique"),
).reset_index()

playoff_stats.columns = ["team", "total_playoff_seasons"]
# print(playoff_stats)
playoff_stats["total_playoff_seasons"] = playoff_stats["total_playoff_seasons"].fillna(0)
playoff_stats = playoff_stats.merge(team_seasons, on="team", how="left")

playoff_stats["playoff_percentage"] = (playoff_stats["total_playoff_seasons"]/playoff_stats["total_seasons_played"])*100
df2 = df2.merge(
    playoff_stats[["team", "playoff_percentage"]],
    on="team",
    how="left"
)
df2["playoff_percentage"] = df2["playoff_percentage"].fillna(0)

# final appearance:-____________________________________________________

final_df = df[df["stage"]=="Final"]
final_teams = pd.concat([
    final_df[["season", "batting_team"]].rename(columns={"batting_team": "team"}),
    final_df[["season", "bowling_team"]].rename(columns={"bowling_team": "team"})
])

final_appearances = final_teams.groupby("team").agg(
    final_played = ("season","nunique"),
).reset_index()
final_appearances.columns = ["team", "total_final_played"]
# print(final_appearances)
final_appearances = final_appearances.merge(team_seasons,on="team",how="inner")
final_appearances["total_final_played"] = final_appearances["total_final_played"].fillna(0)
# print(final_appearances)

final_appearances["final_appearances_percentage"] = (final_appearances["total_final_played"]/final_appearances["total_seasons_played"])*100
df2 = df2.merge(
    final_appearances[["team", "final_appearances_percentage"]],
    on="team",
    how="left"
)
df2["final_appearances_percentage"] = df2["final_appearances_percentage"].fillna(0) 

# trophy rate:-__________________________________________________

titles = final_df.groupby("match_won_by").agg(
    total_titles=("season", "nunique")
).reset_index()

titles = titles.rename(columns={
    "match_won_by": "team"
})
titles = titles.merge(
    team_seasons,
    on="team",
    how="left"
)
titles["title_percentage"] = (
    titles["total_titles"]
    /
    titles["total_seasons_played"]
) * 100

df2 = df2.merge(
    titles[["team", "title_percentage"]],
    on="team",
    how="left"
)

df2["title_percentage"] = (
    df2["title_percentage"].fillna(0)
)
# df2.to_csv("ipl_team_clusters.csv", index=False)

# print("Saved successfully")
print(df2[[
    "team", "win_percentage", "avg_score", "avg_NRR",
    "playoff_percentage", "final_appearances_percentage","total_seasons_played","title_percentage"
]])


# print(df2.columns)
X = df2[[
     "win_percentage", "avg_score", "avg_NRR",
    "playoff_percentage", "final_appearances_percentage","total_seasons_played","title_percentage"
]]

model = KMeans(n_clusters=3,random_state=42,n_init=10)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

df2["group"] = model.fit_predict(X_scaled)
df2.to_csv("ipl_team_clusters.csv", index=False)
pca = PCA(n_components=2)

# X_pca = pca.fit_transform(X_scaled)
# plt.figure(figsize=(8,6))

# plt.scatter(
#     X_pca[:,0],
#     X_pca[:,1],
#     c=df2["group"]
# )

# for i, team in enumerate(df2["team"]):
#     plt.text(
#         X_pca[i,0],
#         X_pca[i,1],
#         team,
#         fontsize=8
#     )

# plt.xlabel("PCA 1")
# plt.ylabel("PCA 2")
# plt.title("IPL Team Clusters")
# plt.grid()

# plt.show()

# plt.figure(figsize=(6,5))
# for group in df2["group"].unique():
#     group_data = df2[df2["group"]==group]
#     plt.scatter(group_data["team"],group_data["avg_score"],label = f"Group{group}")
# plt.grid()
# plt.legend()
# plt.show()

# print(df2[["team", "group"]].sort_values("group"))

