"""Telco churn analysis. Run: python src/analysis.py  (from repo root)"""
import json, warnings, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (confusion_matrix, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, accuracy_score, precision_recall_curve)
warnings.filterwarnings("ignore"); sns.set_theme(style="whitegrid"); SEED = 42
R = {}
df = pd.read_csv("data/telco.csv")

# ---------- Data quality audit ----------
R["shape"] = list(df.shape)
R["duplicate_rows"] = int(df.duplicated().sum())
R["duplicate_ids"] = int(df.customerID.duplicated().sum())
R["dtypes_raw_TotalCharges"] = str(df.TotalCharges.dtype)
blank = df.TotalCharges.str.strip().eq("")
R["blank_totalcharges"] = int(blank.sum())
R["blank_tenure_values"] = df.loc[blank, "tenure"].unique().tolist()
df["TotalCharges"] = pd.to_numeric(df.TotalCharges, errors="coerce")
R["missing_after_coercion"] = df.isna().sum()[lambda s: s > 0].to_dict()
cats = df.select_dtypes("object").columns.drop(["customerID"])
R["category_levels"] = {c: sorted(df[c].unique().tolist()) for c in cats}
# inconsistent categories: "No internet service"/"No phone service" duplicate information
internet_cols = ["OnlineSecurity","OnlineBackup","DeviceProtection","TechSupport","StreamingTV","StreamingMovies"]
for c in internet_cols: df[c] = df[c].replace("No internet service", "No")
df["MultipleLines"] = df["MultipleLines"].replace("No phone service", "No")
df["y"] = (df.Churn == "Yes").astype(int)
R["churn_rate"] = float(df.y.mean()); R["churn_counts"] = df.Churn.value_counts().to_dict()
num = ["tenure","MonthlyCharges","TotalCharges"]
R["describe"] = df[num].describe().round(2).to_dict()
R["skew"] = df[num].skew().round(2).to_dict()
R["median_by_churn"] = df.groupby("Churn")[num].median().round(2).to_dict()
R["mean_by_churn"] = df.groupby("Churn")[num].mean().round(2).to_dict()
iqr = {}
for c in num:
    q1,q3 = df[c].quantile([.25,.75]); i = q3-q1
    iqr[c] = int(((df[c]<q1-1.5*i)|(df[c]>q3+1.5*i)).sum())
R["iqr_outliers"] = iqr
R["corr_tot_vs_tenure_x_monthly"] = float(df[["TotalCharges"]].assign(p=df.tenure*df.MonthlyCharges).corr().iloc[0,1])

# ---------- Hypothesis tests (inferential, associational only) ----------
def chi(col):
    ct = pd.crosstab(df[col], df.y); chi2,p,_,_ = stats.chi2_contingency(ct)
    return {"chi2": round(chi2,1), "p": float(p), "cramers_v": round(float(np.sqrt(chi2/len(df))),3)}
R["tests"] = {"Contract": chi("Contract"), "InternetService": chi("InternetService"),
              "PaymentMethod": chi("PaymentMethod"), "TechSupport": chi("TechSupport"), "gender": chi("gender")}
u = stats.mannwhitneyu(df.loc[df.y==1,"tenure"], df.loc[df.y==0,"tenure"])
R["tests"]["tenure_MWU"] = {"U": float(u.statistic), "p": float(u.pvalue)}
R["churn_by"] = {c: (df.groupby(c).y.mean()*100).round(1).to_dict() for c in ["Contract","InternetService","PaymentMethod","TechSupport","SeniorCitizen"]}
df["tenure_bin"] = pd.cut(df.tenure,[-1,12,24,48,72],labels=["0-12","13-24","25-48","49-72"])
R["churn_by"]["tenure_bin"] = (df.groupby("tenure_bin").y.mean()*100).round(1).to_dict()

# ---------- Figures ----------
fig,ax = plt.subplots(figsize=(4.2,3.2)); df.Churn.value_counts().plot.bar(ax=ax,color=["#4C72B0","#C44E52"],rot=0)
for i,v in enumerate(df.Churn.value_counts()): ax.text(i,v+60,f"{v} ({v/len(df):.1%})",ha="center",fontsize=8)
ax.set_title("Fig 1. Target distribution"); ax.set_ylabel("Customers"); ax.set_ylim(0,6000); plt.tight_layout(); plt.savefig("figures/fig1_target.png",dpi=160); plt.close()
fig,ax = plt.subplots(1,2,figsize=(7.5,3.2))
sns.histplot(data=df,x="tenure",hue="Churn",bins=36,stat="density",common_norm=False,ax=ax[0],palette=["#4C72B0","#C44E52"]); ax[0].set_title("Fig 2a. Tenure by churn")
sns.histplot(data=df,x="MonthlyCharges",hue="Churn",bins=30,stat="density",common_norm=False,ax=ax[1],palette=["#4C72B0","#C44E52"]); ax[1].set_title("Fig 2b. Monthly charges by churn")
plt.tight_layout(); plt.savefig("figures/fig2_numeric.png",dpi=160); plt.close()
fig,ax = plt.subplots(1,3,figsize=(9,3.2))
for a,c in zip(ax,["Contract","InternetService","PaymentMethod"]):
    s = df.groupby(c).y.mean()*100; s.sort_values().plot.barh(ax=a,color="#C44E52"); a.set_xlabel("Churn rate (%)"); a.set_ylabel("")
    a.set_title(c,fontsize=9); a.tick_params(labelsize=7)
fig.suptitle("Fig 3. Churn rate by categorical attribute",fontsize=10); plt.tight_layout(); plt.savefig("figures/fig3_categorical.png",dpi=160); plt.close()
fig,ax = plt.subplots(1,3,figsize=(8,3.2))
for a,c in zip(ax,num): sns.boxplot(data=df,x="Churn",y=c,ax=a,palette=["#4C72B0","#C44E52"]); a.set_title(c,fontsize=9)
fig.suptitle("Fig 4. Outlier assessment (boxplots, IQR rule)",fontsize=10); plt.tight_layout(); plt.savefig("figures/fig4_outliers.png",dpi=160); plt.close()
fig,ax = plt.subplots(figsize=(4.6,3.8)); sns.heatmap(df[num+["SeniorCitizen","y"]].corr(),annot=True,fmt=".2f",cmap="vlag",center=0,ax=ax,annot_kws={"size":7})
ax.set_title("Fig 5. Correlation matrix (Pearson)"); plt.tight_layout(); plt.savefig("figures/fig5_corr.png",dpi=160); plt.close()
fig,ax = plt.subplots(figsize=(4.6,3.2)); (df.groupby("tenure_bin").y.mean()*100).plot.bar(ax=ax,color="#C44E52",rot=0); ax.set_ylabel("Churn rate (%)"); ax.set_title("Fig 6. Churn rate by tenure band")
plt.tight_layout(); plt.savefig("figures/fig6_tenure.png",dpi=160); plt.close()

# ---------- Split FIRST, then fit transforms ----------
feat_cat = ["gender","SeniorCitizen","Partner","Dependents","PhoneService","MultipleLines","InternetService"]+internet_cols+["Contract","PaperlessBilling","PaymentMethod"]
X = df[feat_cat+num]; y = df.y
Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.2,stratify=y,random_state=SEED)
R["split"] = {"train":len(Xtr),"test":len(Xte),"train_churn":float(ytr.mean()),"test_churn":float(yte.mean())}
cv = StratifiedKFold(5,shuffle=True,random_state=SEED)

def prep(numeric_strategy="median", scale=True, cols_num=num, cols_cat=feat_cat):
    steps = [("imp",SimpleImputer(strategy=numeric_strategy))] + ([("sc",StandardScaler())] if scale else [])
    return ColumnTransformer([("n",Pipeline(steps),cols_num),("c",OneHotEncoder(drop="if_binary",handle_unknown="ignore"),cols_cat)])
def lr(**kw): return LogisticRegression(max_iter=2000,random_state=SEED,**kw)

# ---------- Treatment comparison (train-only CV) ----------
comp = {}
# A: median impute vs B: impute 0 (domain: tenure 0 => no charges yet) vs C: drop rows
for name,strat in [("A median impute","median"),("B zero impute (domain rule)","constant")]:
    imp = SimpleImputer(strategy="constant",fill_value=0) if strat=="constant" else SimpleImputer(strategy="median")
    ct = ColumnTransformer([("n",Pipeline([("imp",imp),("sc",StandardScaler())]),num),("c",OneHotEncoder(drop="if_binary",handle_unknown="ignore"),feat_cat)])
    comp[name] = float(cross_val_score(Pipeline([("p",ct),("m",lr())]),Xtr,ytr,cv=cv,scoring="roc_auc").mean())
keep = Xtr.TotalCharges.notna()
comp["C drop rows with missing"] = float(cross_val_score(Pipeline([("p",prep()),("m",lr())]),Xtr[keep],ytr[keep],cv=cv,scoring="roc_auc").mean())
R["missing_treatment_cv_auc_LR"] = comp
sc = {}
for s in [True,False]:
    for nm,m in [("LR",lr()),("KNN(k=25)",KNeighborsClassifier(25))]:
        sc[f"{nm} scaled={s}"] = float(cross_val_score(Pipeline([("p",prep(scale=s)),("m",m)]),Xtr,ytr,cv=cv,scoring="roc_auc").mean())
R["scaling_cv_auc"] = sc
# Feature-set comparison: with vs without TotalCharges (redundant, ~tenure x monthly)
fs = {}
for nm,cn in [("all numeric",num),("drop TotalCharges",["tenure","MonthlyCharges"])]:
    fs[nm] = float(cross_val_score(Pipeline([("p",prep(cols_num=cn)),("m",lr())]),Xtr,ytr,cv=cv,scoring="roc_auc").mean())
R["feature_set_cv_auc_LR"] = fs
# Outlier treatment check: IQR flagged 0 -> no capping needed (report)
# ---------- K selection ----------
ks = [1,3,5,7,11,15,21,31,41,51,71,101]; kauc = {}
for k in ks: kauc[k] = float(cross_val_score(Pipeline([("p",prep(cols_num=["tenure","MonthlyCharges"])),("m",KNeighborsClassifier(k))]),Xtr,ytr,cv=cv,scoring="roc_auc").mean())
R["knn_k_cv_auc"] = kauc; bestk = max(kauc,key=kauc.get); R["best_k"] = bestk
fig,ax = plt.subplots(figsize=(4.6,3.2)); ax.plot(list(kauc),list(kauc.values()),"o-"); ax.axvline(bestk,ls="--",c="grey"); ax.set_xscale("log")
ax.set_xlabel("K (log)"); ax.set_ylabel("5-fold CV ROC-AUC (train only)"); ax.set_title(f"Fig 7. KNN K selection (best K={bestk})"); plt.tight_layout(); plt.savefig("figures/fig7_k.png",dpi=160); plt.close()

# ---------- Final models ----------
cn = ["tenure","MonthlyCharges"]
models = {"LogReg (default)":Pipeline([("p",prep(cols_num=cn)),("m",lr())]),
          "LogReg (balanced)":Pipeline([("p",prep(cols_num=cn)),("m",lr(class_weight="balanced"))]),
          f"KNN (K={bestk})":Pipeline([("p",prep(cols_num=cn)),("m",KNeighborsClassifier(bestk))])}
res = {}; probs = {}
for nm,m in models.items():
    m.fit(Xtr,ytr); p = m.predict_proba(Xte)[:,1]; probs[nm]=p; yh = (p>=0.5).astype(int)
    tn,fp,fn,tp = confusion_matrix(yte,yh).ravel()
    res[nm] = dict(acc=accuracy_score(yte,yh),prec=precision_score(yte,yh),rec=recall_score(yte,yh),f1=f1_score(yte,yh),auc=roc_auc_score(yte,p),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))
base = np.zeros(len(yte)); res["Majority baseline"] = dict(acc=accuracy_score(yte,base),prec=0.0,rec=0.0,f1=0.0,auc=0.5,tn=int((yte==0).sum()),fp=0,fn=int((yte==1).sum()),tp=0)
R["test_results"] = res
# KNN scaling failure case on test: unscaled KNN with all numerics
bad = Pipeline([("p",prep(scale=False)),("m",KNeighborsClassifier(bestk))]).fit(Xtr,ytr)
pb = bad.predict_proba(Xte)[:,1]; R["failure_knn_unscaled_all_numeric"] = dict(auc=roc_auc_score(yte,pb),rec=recall_score(yte,(pb>=.5).astype(int)))
# Threshold analysis for LR default
p = probs["LogReg (default)"]; thr = {}
for t in [0.5,0.4,0.3,0.25]:
    yh=(p>=t).astype(int); tn,fp,fn,tp=confusion_matrix(yte,yh).ravel()
    thr[t]=dict(prec=precision_score(yte,yh),rec=recall_score(yte,yh),f1=f1_score(yte,yh),fp=int(fp),fn=int(fn))
R["threshold_LR"] = thr
# Cost-based illustration: FN cost 500 (lost customer value), FP cost 50 (retention offer)
cost = {}
for t in [0.5,0.4,0.3,0.25,0.2]:
    yh=(p>=t).astype(int); tn,fp,fn,tp=confusion_matrix(yte,yh).ravel(); cost[t]=int(500*fn+50*fp+50*tp)
R["cost_illustration"] = cost
# ROC + confusion matrices
fig,ax = plt.subplots(1,3,figsize=(10,3.2))
for nm in list(models):
    f,t,_ = roc_curve(yte,probs[nm]); ax[0].plot(f,t,label=f"{nm} AUC={res[nm]['auc']:.3f}")
ax[0].plot([0,1],[0,1],"k:"); ax[0].legend(fontsize=6); ax[0].set_title("Fig 8a. ROC (test)",fontsize=9); ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR")
for a,nm in zip(ax[1:],["LogReg (default)",f"KNN (K={bestk})"]):
    r=res[nm]; sns.heatmap([[r["tn"],r["fp"]],[r["fn"],r["tp"]]],annot=True,fmt="d",cmap="Blues",cbar=False,ax=a,xticklabels=["Pred stay","Pred churn"],yticklabels=["Actual stay","Actual churn"]); a.set_title(f"Fig 8. {nm}",fontsize=9)
plt.tight_layout(); plt.savefig("figures/fig8_eval.png",dpi=160); plt.close()
# Coefficients (association, not causation)
m = models["LogReg (default)"]; names = m[:-1].get_feature_names_out(); coef = pd.Series(m[-1].coef_[0],index=names).sort_values()
R["coef_top_pos"] = coef.tail(5).round(2).to_dict(); R["coef_top_neg"] = coef.head(5).round(2).to_dict()
# Minority-class error inspection: false negatives
te = Xte.copy(); te["y"]=yte; te["p"]=p; fnr = te[(te.y==1)&(te.p<.5)]; tpr = te[(te.y==1)&(te.p>=.5)]
R["fn_profile"] = {"n_fn":len(fnr),"fn_median_tenure":float(fnr.tenure.median()),"tp_median_tenure":float(tpr.tenure.median()),
  "fn_contract_share":(fnr.Contract.value_counts(normalize=True)*100).round(1).to_dict(),"tp_contract_share":(tpr.Contract.value_counts(normalize=True)*100).round(1).to_dict(),
  "fn_fiber_share":float((fnr.InternetService=="Fiber optic").mean()*100)}
json.dump(R,open("outputs/results.json","w"),indent=1,default=float)
pd.DataFrame(res).T.round(3).to_csv("outputs/model_comparison.csv")
print(json.dumps(R,indent=1,default=float))
