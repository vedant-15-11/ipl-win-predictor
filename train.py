import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# data load
matches = pd.read_csv("matches.csv")
deliveries = pd.read_csv("deliveries.csv")

# purani teams ke naam badal rahe hain
naam = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Deccan Chargers": "Sunrisers Hyderabad",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
}
matches = matches.replace(naam)
deliveries = deliveries.replace(naam)

teams = [
    "Chennai Super Kings", "Delhi Capitals", "Gujarat Titans",
    "Kolkata Knight Riders", "Lucknow Super Giants", "Mumbai Indians",
    "Punjab Kings", "Rajasthan Royals", "Royal Challengers Bengaluru",
    "Sunrisers Hyderabad",
]
matches = matches[matches["team1"].isin(teams) & matches["team2"].isin(teams)]
matches = matches[matches["winner"].isin(teams)]

# pehli innings ka score = target
first = deliveries[deliveries["inning"] == 1]
target = first.groupby("match_id")["total_runs"].sum().reset_index()
target.columns = ["id", "target"]
target["target"] = target["target"] + 1

# sirf second innings ki balls chahiye
second = deliveries[deliveries["inning"] == 2]
df = matches[["id", "city", "winner"]].merge(target, on="id")
df = df.merge(second, left_on="id", right_on="match_id")

# naye columns
df["score"] = df.groupby("id")["total_runs"].cumsum()
df["runs_left"] = df["target"] - df["score"]
df["balls_left"] = 120 - (df["over"] * 6 + df["ball"])

df["out"] = df["player_dismissed"].notna().astype(int)
df["wickets_left"] = 10 - df.groupby("id")["out"].cumsum()

# jo team chase kar rahi hai wo jeeti ya nahi
df["result"] = (df["batting_team"] == df["winner"]).astype(int)

# bad rows hata do
df = df[df["balls_left"] > 0]
df = df.dropna(subset=["city"])

df["rrr"] = df["runs_left"] * 6 / df["balls_left"]

data = df[["batting_team", "bowling_team", "city",
           "runs_left", "balls_left", "wickets_left", "target", "rrr", "result"]]
print("rows:", len(data))

X = data.drop(columns="result")
y = data["result"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)

# text columns ko numbers mein badalna padega
encoder = ColumnTransformer(
    [("cat", OneHotEncoder(handle_unknown="ignore"), ["batting_team", "bowling_team", "city"])],
    remainder="passthrough",
)

model = Pipeline([
    ("encode", encoder),
    ("lr", LogisticRegression(max_iter=1000)),
])
model.fit(X_train, y_train)

print("accuracy:", accuracy_score(y_test, model.predict(X_test)))
from sklearn.metrics import log_loss, roc_auc_score
prob = model.predict_proba(X_test)[:, 1]
print("log loss:", log_loss(y_test, prob))
print("roc auc:", roc_auc_score(y_test, prob))

# save karo taaki app use kar sake
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump({"teams": sorted(teams), "cities": sorted(data["city"].unique())},
            open("info.pkl", "wb"))
print("model.pkl aur info.pkl ban gayi")
