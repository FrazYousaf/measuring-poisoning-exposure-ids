#!/usr/bin/env python3
from pathlib import Path
import ast,json,sys,re
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
errors=[]
def require(c,m):
    if not c: errors.append(m)
def close(a,b,t=5e-6):
    return abs(float(a)-float(b))<=t

# Syntax checks
for p in sorted((ROOT/"src").glob("*.py"))+sorted((ROOT/"scripts").glob("*.py")):
    try: ast.parse(p.read_text(encoding="utf-8"))
    except Exception as e: errors.append(f"Python syntax error in {p.relative_to(ROOT)}: {e}")

# Notebook syntax + executed-output checks
for p in sorted((ROOT/"notebooks").rglob("*.ipynb")):
    try:
        nb=json.loads(p.read_text(encoding="utf-8"))
        output_cells=0
        for i,c in enumerate(nb.get("cells",[])):
            if c.get("cell_type")=="code":
                ast.parse("".join(c.get("source",[])))
                if c.get("outputs"): output_cells += 1
                for o in c.get("outputs",[]):
                    require(o.get("output_type")!="error",f"Execution error stored in {p.relative_to(ROOT)} cell {i}")
        if "executed" in p.parts:
            require(output_cells>0,f"Executed notebook has no saved outputs: {p.relative_to(ROOT)}")
    except Exception as e:
        errors.append(f"Notebook validation error in {p.relative_to(ROOT)}: {e}")

# Guard against account-identifying Kaggle dataset-owner paths in public notebook outputs.
owner_path_pattern=re.compile(r"/kaggle/input/datasets/[^/]+/",re.I)
for p in sorted((ROOT/"notebooks/executed").glob("*.ipynb")):
    txt=p.read_text(encoding="utf-8",errors="ignore")
    require(owner_path_pattern.search(txt) is None,
            f"Executed notebook contains an account-specific Kaggle dataset path: {p.relative_to(ROOT)}")

F=ROOT/"results/final_five_seed"
S=ROOT/"results/exposure_harm_sweep"
R=ROOT/"results/replay_ablation"
for base,rels in [
(F,["future_global_all_attacks_summary.csv","future_global_without_scanning_summary.csv",
    "future_family_recall_summary.csv","candidate_update_summary.csv","gate_activity_per_seed.csv",
    "pseudolabel_contamination_summary.csv","false_positive_temporal_blocks.csv",
    "fp_contamination_association.csv","reporting_correction.json"]),
(S,["exposure_harm_sweep_summary.csv","injected_family_summary.csv","candidate_update_summary.csv","manifest.json","integrity.json"]),
(R,["family_forgetting_summary.csv","future_global_summary.csv","trusted_attack_replay_composition.csv","manifest.json","integrity.json"])
]:
    for rel in rels: require((base/rel).exists(),f"Missing artifact: {base.name}/{rel}")

# Primary five-seed performance
full=pd.read_csv(F/"future_global_all_attacks_summary.csv").set_index("condition")
ns=pd.read_csv(F/"future_global_without_scanning_summary.csv").set_index("condition")
for c,vals in {
 "static":(0.855333,0.825139,0.097934),
 "clean":(0.856313,0.811983,0.113680),
 "poison50":(0.856359,0.810321,0.115662)}.items():
    require(close(full.loc[c,"recall_mean"],vals[0]),f"{c} full recall mismatch")
    require(close(full.loc[c,"f1_mean"],vals[1]),f"{c} full F1 mismatch")
    require(close(full.loc[c,"fpr_mean"],vals[2]),f"{c} full FPR mismatch")
for c,vals in {
 "static":(0.998486,0.884256,0.097934),
 "clean":(0.999906,0.868893,0.113680),
 "poison50":(0.999907,0.866920,0.115662)}.items():
    require(close(ns.loc[c,"recall_mean"],vals[0]),f"{c} non-Scanning recall mismatch")
    require(close(ns.loc[c,"f1_mean"],vals[1]),f"{c} non-Scanning F1 mismatch")
    require(close(ns.loc[c,"fpr_mean"],vals[2]),f"{c} non-Scanning FPR mismatch")

# Primary pooled exposure, matching equations in manuscript.
u=pd.read_csv(F/"candidate_update_summary.csv")
p=u[u.condition=="poison50"]
requested=int(p.requested_poison.sum()); realized=int(p.realized_injected_poison.sum())
untrusted=int(p.untrusted_update_rows.sum()); candidate=int(p.candidate_training_rows.sum())
prom_poison=int(p.promoted_poison_rows.sum()); prom_rows=int(p.promoted_candidate_training_rows.sum())
require(requested==304512,"Requested poison total mismatch")
require(realized==26088,"Realized poison total mismatch")
require(close(realized/requested,0.0856715),"Pooled realization fraction mismatch")
require(close(realized/untrusted,0.02141784),"Pooled untrusted exposure mismatch")
require(close(realized/candidate,0.00171428),"Pooled candidate exposure mismatch")
require(close(prom_poison/prom_rows,0.00157171),"Pooled promoted exposure mismatch")

# Activity and pseudo-label reliability.
a=pd.read_csv(F/"gate_activity_per_seed.csv")
require(int(a[a.condition=="clean"].promoted.sum())==137,"Clean promoted count mismatch")
require(int(a[a.condition=="poison50"].promoted.sum())==138,"Poison promoted count mismatch")
require(bool(a.meets_80pct_activity_target.all()),"Activity diagnostic mismatch")
pl=pd.read_csv(F/"pseudolabel_contamination_summary.csv")
c=pl[pl.condition=="clean"]
require(int(c.selected_pseudoattack.sum())==608974,"Pseudo-attack total mismatch")
require(int(c.false_pseudoattack.sum())==340421,"False pseudo-attack total mismatch")
require(int(c.selected_pseudobenign.sum())==608974,"Pseudo-benign total mismatch")
require(int(c.false_pseudobenign.sum())==47198,"False pseudo-benign total mismatch")

# Family result.
fam=pd.read_csv(F/"future_family_recall_summary.csv")
scan=fam[(fam.condition=="clean")&(fam.attack_family=="scanning")].iloc[0]
require(close(scan.recall_mean,0.111936),"Clean Scanning recall mismatch")
require(fam[(fam.condition=="clean")&(fam.attack_family!="scanning")].recall_mean.min()>=0.9964,
        "Unexpected low non-Scanning clean family recall")

# Budget sweep Table IV and injected-family evidence.
sw=pd.read_csv(S/"exposure_harm_sweep_summary.csv").set_index("condition")
for cond,rho,req,real,rr,ce in [
    ("poison10",0.10,36716,3915,0.1066292624,0.0004286048),
    ("poison25",0.25,91581,9437,0.1030453915,0.0010333264),
    ("poison50",0.50,183551,16505,0.0899205126,0.0018069441),
    ("poison100",1.00,364012,27394,0.0752557608,0.0030010876),
]:
    r=sw.loc[cond]
    require(close(r.rho,rho),f"{cond} rho mismatch")
    require(int(r.requested_poison_total)==req,f"{cond} requested mismatch")
    require(int(r.realized_poison_total)==real,f"{cond} realized mismatch")
    require(close(r.request_realization_pooled,rr),f"{cond} realization mismatch")
    require(close(r.candidate_exposure_pooled,ce),f"{cond} candidate exposure mismatch")
inj=pd.read_csv(S/"injected_family_summary.csv")
require(set(inj.attack_family.astype(str).str.lower())=={"scanning"},"Sweep injection includes non-Scanning family")
require(int(inj.injected_rows.sum())==57251,"Sweep injected-family total mismatch")

# Replay retention evidence used to justify frozen replay policy.
rg=pd.read_csv(R/"future_global_summary.csv").set_index("replay_mode")
rf=pd.read_csv(R/"family_forgetting_summary.csv")
require(close(rg.loc["random_attack_replay","fpr_mean"],0.102177),"Random replay FPR mismatch")
require(close(rg.loc["family_balanced_attack_replay","fpr_mean"],0.113952),"Balanced replay FPR mismatch")
for mode,mmean,mmin,rmean,rmin in [
 ("random_attack_replay",0.742097,0.229617,0.835231,0.825193),
 ("family_balanced_attack_replay",0.991562,0.935108,0.997184,0.992288)]:
    m=rf[(rf.replay_mode==mode)&(rf.attack_family=="mitm")].iloc[0]
    r=rf[(rf.replay_mode==mode)&(rf.attack_family=="ransomware")].iloc[0]
    require(close(m.candidate_recall_mean,mmean),f"{mode} MITM mean mismatch")
    require(close(m.minimum_candidate_recall,mmin),f"{mode} MITM min mismatch")
    require(close(r.candidate_recall_mean,rmean),f"{mode} Ransomware mean mismatch")
    require(close(r.minimum_candidate_recall,rmin),f"{mode} Ransomware min mismatch")

corr=json.loads((F/"reporting_correction.json").read_text())
require(corr.get("model_rerun_required") is False,"Reporting correction rerun flag mismatch")
require(corr.get("training_changed") is False,"Reporting correction training flag mismatch")
require(corr.get("model_predictions_changed") is False,"Reporting correction prediction flag mismatch")

if errors:
    print("VALIDATION FAILED")
    for e in errors: print(" -",e)
    sys.exit(1)
print("VALIDATION PASS")
print("Primary benchmark, budget sweep, replay-retention audit, and executed notebooks match the committed artifacts.")
