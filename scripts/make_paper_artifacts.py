#!/usr/bin/env python3
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
FINAL=ROOT/"results/final_five_seed"
SWEEP=ROOT/"results/exposure_harm_sweep"
REPLAY=ROOT/"results/replay_ablation"
TABLES=ROOT/"paper_artifacts/tables"
FIGURES=ROOT/"paper_artifacts/figures"
TABLES.mkdir(parents=True,exist_ok=True)
FIGURES.mkdir(parents=True,exist_ok=True)

# Table II
full=pd.read_csv(FINAL/"future_global_all_attacks_summary.csv")
nscan=pd.read_csv(FINAL/"future_global_without_scanning_summary.csv")
def rows(df,view):
    labels={"static":"Static","clean":"Clean adaptive","poison50":"Poisoned adaptive (rhoB=0.50)"}
    out=[]
    for cond in ["static","clean","poison50"]:
        r=df[df.condition==cond].iloc[0]
        out.append({"evaluation_view":view,"method":labels[cond],
          "attack_recall_mean_pct":100*r.recall_mean,"attack_recall_std_pct":100*r.recall_std,
          "attack_f1_mean_pct":100*r.f1_mean,"attack_f1_std_pct":100*r.f1_std,
          "fpr_mean_pct":100*r.fpr_mean,"fpr_std_pct":100*r.fpr_std})
    return out
pd.DataFrame(rows(full,"All families")+rows(nscan,"Non-Scanning sensitivity")).to_csv(
    TABLES/"table2_future_performance.csv",index=False)

# Table III: pooled denominators, matching manuscript definitions.
u=pd.read_csv(FINAL/"candidate_update_summary.csv")
p=u[u.condition=="poison50"].copy()
requested=int(p.requested_poison.sum())
realized=int(p.realized_injected_poison.sum())
untrusted=int(p.untrusted_update_rows.sum())
candidate=int(p.candidate_training_rows.sum())
prom_poison=int(p.promoted_poison_rows.sum())
prom_rows=int(p.promoted_candidate_training_rows.sum())
pd.DataFrame([
 {"quantity":"Requested replacements","result":requested},
 {"quantity":"Realized replacements","result":realized},
 {"quantity":"Request realization (%)","result":100*realized/requested},
 {"quantity":"Untrusted-update exposure rhoU (%)","result":100*realized/untrusted},
 {"quantity":"Candidate-training exposure rhoC (%)","result":100*realized/candidate},
 {"quantity":"Promoted-model exposure rhoP (%)","result":100*prom_poison/prom_rows},
]).to_csv(TABLES/"table3_poison_exposure.csv",index=False)

# Table IV: supporting three-seed budget sweep.
sw=pd.read_csv(SWEEP/"exposure_harm_sweep_summary.csv")
sw=sw[sw.condition!="clean"].copy()
pd.DataFrame({
    "rhoB":sw.rho,
    "requested":sw.requested_poison_total.astype(int),
    "realized":sw.realized_poison_total.astype(int),
    "request_realization_pct":100*sw.request_realization_pooled,
    "candidate_exposure_pct":100*sw.candidate_exposure_pooled,
}).to_csv(TABLES/"table4_budget_sweep.csv",index=False)

# Replay retention evidence retained as supporting methodology artifact, not a manuscript table number.
rg=pd.read_csv(REPLAY/"future_global_summary.csv")
rf=pd.read_csv(REPLAY/"family_forgetting_summary.csv")
def rr(mode,label):
    fpr=100*rg[rg.replay_mode==mode].iloc[0].fpr_mean
    m=rf[(rf.replay_mode==mode)&(rf.attack_family=="mitm")].iloc[0]
    r=rf[(rf.replay_mode==mode)&(rf.attack_family=="ransomware")].iloc[0]
    return {"replay":label,"future_fpr_pct":fpr,
      "mitm_candidate_recall_mean_pct":100*m.candidate_recall_mean,
      "mitm_candidate_recall_min_pct":100*m.minimum_candidate_recall,
      "ransomware_candidate_recall_mean_pct":100*r.candidate_recall_mean,
      "ransomware_candidate_recall_min_pct":100*r.minimum_candidate_recall}
pd.DataFrame([rr("random_attack_replay","Random attack"),
              rr("family_balanced_attack_replay","Family-balanced")]).to_csv(
    TABLES/"replay_retention_audit.csv",index=False)

# Fig. 2
family=pd.read_csv(FINAL/"future_family_recall_summary.csv")
order=["Backdoor","ddos","dos","injection","mitm","password","ransomware","scanning","xss"]
names={"Backdoor":"Backdoor","ddos":"DDoS","dos":"DoS","injection":"Injection","mitm":"MITM",
       "password":"Password","ransomware":"Ransomware","scanning":"Scanning","xss":"XSS"}
conds=[("static","Static"),("clean","Clean adaptive"),("poison50","Poisoned (rhoB=0.50)")]
x=np.arange(len(order)); width=.25
fig,ax=plt.subplots(figsize=(9.2,4.8))
for j,(cond,label) in enumerate(conds):
    vals=[100*family[(family.condition==cond)&(family.attack_family==f)].iloc[0].recall_mean for f in order]
    ax.bar(x+(j-1)*width,vals,width,label=label)
ax.set_ylabel("Attack-family recall (%)")
ax.set_xticks(x); ax.set_xticklabels([names[f] for f in order],rotation=30,ha="right")
ax.set_ylim(0,105); ax.legend(); fig.tight_layout()
fig.savefig(FIGURES/"fig2_attack_family_recall.png",dpi=300,bbox_inches="tight")
fig.savefig(FIGURES/"fig2_attack_family_recall.pdf",bbox_inches="tight")
plt.close(fig)

# Fig. 3
b=pd.read_csv(FINAL/"false_positive_temporal_blocks.csv")
fig,ax=plt.subplots(figsize=(7.2,4.7))
st=(b.groupby(["seed","window_block_10"],as_index=False).static_fpr.mean()
      .groupby("window_block_10").static_fpr.mean())
ax.plot(st.index,100*st.values,marker="o",label="Static")
for cond,label in [("clean","Clean adaptive"),("poison50","Poisoned (rhoB=0.50)")]:
    c=b[b.condition==cond].groupby("window_block_10").adaptive_fpr.mean()
    ax.plot(c.index,100*c.values,marker="o",label=label)
ax.set_xlabel("Future-stream block (10 windows)")
ax.set_ylabel("Benign FPR (%)")
ax.set_xticks(sorted(b.window_block_10.unique()))
ax.legend(); fig.tight_layout()
fig.savefig(FIGURES/"fig3_temporal_fpr.png",dpi=300,bbox_inches="tight")
fig.savefig(FIGURES/"fig3_temporal_fpr.pdf",bbox_inches="tight")
plt.close(fig)

print("Paper artifacts regenerated.")
