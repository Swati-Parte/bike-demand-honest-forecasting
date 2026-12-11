import json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error as mae
from sklearn.ensemble import GradientBoostingRegressor

df = pd.read_csv("data/bike_demand.csv")
TR, VA, TE = (1, 120), (121, 150), (151, 180)
train = df[df.day.between(*TR)].copy()
val   = df[df.day.between(*VA)].copy()
# NOTE: the test slice (days 151-180) is deliberately never created or used in this file.
# For lag features on validation we only need rows up to day 150, which `df` slices below.
hist = df[df.day <= VA[1]].copy()      # days 1..150 only: test rows are dropped here
R = {}

# ---------- EDA (training days only) ----------
R["train_demand_describe"] = train.demand.describe().round(2).to_dict()
R["weekday_effect"] = train.groupby("is_weekday").demand.mean().round(2).to_dict()
R["rain_effect"]    = train.groupby("rain").demand.mean().round(2).to_dict()
R["rain_share_train"] = round(train.rain.mean(), 3)
R["corr_temp_demand_train"] = round(train.temp.corr(train.demand), 3)

fig, ax = plt.subplots(2, 2, figsize=(11, 7))
ax[0,0].hist(train.demand, bins=20, color="#5b3bb5"); ax[0,0].set_title("Demand distribution (train)")
ax[0,0].set_xlabel("rentals/day")
train.boxplot(column="demand", by="is_weekday", ax=ax[0,1]); ax[0,1].set_title("Weekday effect (0=weekend,1=weekday)"); ax[0,1].set_xlabel("")
train.boxplot(column="demand", by="rain", ax=ax[1,0]); ax[1,0].set_title("Rain effect (0=dry,1=rain)"); ax[1,0].set_xlabel("")
c = train.rain.map({0:"#2a9d8f",1:"#e76f51"})
ax[1,1].scatter(train.temp, train.demand, c=c, s=18); ax[1,1].set_title("Temp vs demand (orange=rain)")
ax[1,1].set_xlabel("temp °C"); ax[1,1].set_ylabel("demand")
plt.suptitle(""); plt.tight_layout(); plt.savefig("figures/01_eda.png", dpi=130); plt.close()

# ---------- split diagram ----------
fig, ax = plt.subplots(figsize=(11, 2.6))
for (a,b), col, name in [(TR,"#5b3bb5","TRAIN\ndays 1–120"),(VA,"#2a9d8f","VALIDATION\ndays 121–150"),(TE,"#999999","TEST (locked)\ndays 151–180")]:
    ax.add_patch(Rectangle((a-1,0),b-a+1,1,color=col,alpha=.9))
    ax.text((a+b-1)/2,.5,name,ha="center",va="center",color="white",fontsize=11,weight="bold")
ax.annotate("", xy=(180,-.25), xytext=(0,-.25), arrowprops=dict(arrowstyle="->"))
ax.text(90,-.55,"time order — never shuffled; tomorrow never leaks into yesterday",ha="center",fontsize=10)
ax.set_xlim(0,180); ax.set_ylim(-.8,1.2); ax.axis("off")
plt.tight_layout(); plt.savefig("figures/02_split_diagram.png", dpi=130); plt.close()

# ---------- baselines (validation only) ----------
y_val = val.demand.values
bA = np.full(len(val), train.demand.mean())
yest = hist.demand.shift(1); bB = yest[hist.day.between(*VA)].values
lag7 = hist.demand.shift(7);  bC = lag7[hist.day.between(*VA)].values  # same weekday last week
R["baseline_A_train_mean_MAE"]  = round(mae(y_val, bA), 3)
R["baseline_B_yesterday_MAE"]   = round(mae(y_val, bB), 3)
R["baseline_C_same_day_last_week_MAE"] = round(mae(y_val, bC), 3)

# ---------- features available BEFORE the day starts ----------
f = hist.copy()
f["lag1"]  = f.demand.shift(1)
f["lag7"]  = f.demand.shift(7)
f["roll7"] = f.demand.shift(1).rolling(7).mean()      # mean of days t-7..t-1
f["rain_lag1"] = f.rain.shift(1)
f["temp_lag1"] = f.temp.shift(1)
SAFE = ["is_weekday","lag1","lag7","roll7","rain_lag1","temp_lag1"]
# calendar (weekday) is known in advance; everything else is strictly yesterday-or-older
ftr = f[f.day.between(8,TR[1])].dropna(); fva = f[f.day.between(*VA)]
assert fva[SAFE].notna().all().all()

models = {
 "Linear (scaled)": make_pipeline(StandardScaler(), LinearRegression()),
 "Ridge a=10 (scaled)": make_pipeline(StandardScaler(), Ridge(alpha=10)),
 "GradBoost (small)": GradientBoostingRegressor(n_estimators=100, max_depth=2, learning_rate=.05, random_state=42),
}
preds = {}
for name, m in models.items():
    m.fit(ftr[SAFE], ftr.demand)               # scaler fitted inside pipeline on TRAIN only
    preds[name] = m.predict(fva[SAFE])
    R[f"model_{name}_MAE"] = round(mae(y_val, preds[name]), 3)
# weekday-only model (simplest)
wk = train.groupby("is_weekday").demand.mean()
R["model_weekday_mean_MAE"] = round(mae(y_val, val.is_weekday.map(wk)), 3)

# ---------- LEAKY demonstration (validation; NOT a result) ----------
lk = ["is_weekday","temp","rain"]
m = LinearRegression().fit(train[lk], train.demand)
R["LEAKY_same_day_features_MAE"] = round(mae(y_val, m.predict(val[lk])), 3)
# shuffle check on days 1..150 only, safe features: does shuffling change a simple linear model's score?
Xs = f.dropna(subset=SAFE).reset_index(drop=True); cut = int(.8*len(Xs))
a_, b_ = Xs.iloc[:cut], Xs.iloc[cut:]
R["seq_80_20_safe_linear_MAE_days8to150"] = round(mae(b_.demand, LinearRegression().fit(a_[SAFE],a_.demand).predict(b_[SAFE])),3)
sh=[]
for sd in range(20):
    ix = np.random.RandomState(sd).permutation(len(Xs)); a_, b_ = Xs.iloc[ix[:cut]], Xs.iloc[ix[cut:]]
    sh.append(mae(b_.demand, LinearRegression().fit(a_[SAFE],a_.demand).predict(b_[SAFE])))
R["shuffled_80_20_safe_linear_MAE_mean_of_20"] = round(float(np.mean(sh)),3)
R["mean_demand_train"] = round(train.demand.mean(),2); R["mean_demand_val"] = round(val.demand.mean(),2)
R["mean_temp_train"] = round(train.temp.mean(),2); R["mean_temp_val"] = round(val.temp.mean(),2)

# ---------- noise floor (from the generator, analytical) ----------
# noise ~ U(-8,8): E|e| = 8/2 = 4.0 ; rounding adds ~0 ; max(0,.) never binds (demand>=~35)
R["noise_floor_MAE_theory"] = 4.0
R["min_demand_in_data_up_to_150"] = int(hist.demand.min())
# oracle: true formula with same-day inputs on validation (knows truth except noise)
oracle = 40 + 2*val.temp - 18*val.rain + 10*val.is_weekday
R["oracle_true_formula_MAE_val"] = round(mae(y_val, oracle), 3)

# ---------- plots ----------
fig, ax = plt.subplots(figsize=(11,4.2))
ax.plot(val.day, y_val, "k-o", ms=3, label="actual")
ax.plot(val.day, bA, "--", label=f"A: train mean ({R['baseline_A_train_mean_MAE']})")
ax.plot(val.day, bB, "--", label=f"B: yesterday ({R['baseline_B_yesterday_MAE']})")
ax.plot(val.day, bC, "--", label=f"C: same day last wk ({R['baseline_C_same_day_last_week_MAE']})")
best = min(models, key=lambda k:R[f"model_{k}_MAE"])
ax.plot(val.day, preds[best], "-", lw=2, color="#5b3bb5", label=f"{best} ({R['model_'+best+'_MAE']})")
ax.set_title("Validation (days 121–150): actual vs baselines vs model — legend shows MAE"); ax.set_xlabel("day"); ax.set_ylabel("rentals")
ax.legend(fontsize=8, ncol=2); plt.tight_layout(); plt.savefig("figures/03_validation.png", dpi=130); plt.close()

labels = ["A train mean","B yesterday","C last week","Weekday-mean",*models.keys(),"Oracle*\n(same-day, unusable)","Noise floor\n(theory)"]
vals = [R["baseline_A_train_mean_MAE"],R["baseline_B_yesterday_MAE"],R["baseline_C_same_day_last_week_MAE"],R["model_weekday_mean_MAE"],
        *[R[f"model_{k}_MAE"] for k in models], R["oracle_true_formula_MAE_val"], 4.0]
cols = ["#bbb"]*3+["#999"]+["#5b3bb5"]*len(models)+["#e76f51","#2a9d8f"]
fig, ax = plt.subplots(figsize=(11,4.2)); bars = ax.bar(labels, vals, color=cols)
for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2, v+.15, f"{v:.2f}", ha="center", fontsize=9)
ax.set_ylabel("MAE on validation"); ax.set_title("Validation MAE: baselines (grey) vs usable models (purple) vs floor")
plt.xticks(fontsize=8); plt.tight_layout(); plt.savefig("figures/04_mae_comparison.png", dpi=130); plt.close()

json.dump(R, open("outputs/results.json","w"), indent=2)
print(json.dumps(R, indent=2))
