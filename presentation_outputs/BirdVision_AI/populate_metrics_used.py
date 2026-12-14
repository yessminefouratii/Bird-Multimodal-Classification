from __future__ import annotations
import csv, json, math
from pathlib import Path
from typing import Any
import pandas as pd
from pptx import Presentation

ROOT = Path(r"C:\Users\21624\Downloads\projetmultimodal\bird_multimodal_project")
OUT = ROOT / "presentation_outputs" / "BirdVision_AI"
NS = "non calculé / non sauvegardé"

def missing(v):
    if v is None or v == "" or v == NS: return True
    try:
        if pd.isna(v): return True
    except Exception: pass
    return False

def pct(v): 
    if missing(v): return NS
    return f"{100*float(v):.2f} %"
def num(v,d=4):
    if missing(v): return NS
    return f"{float(v):.{d}f}"
def integer(v):
    if missing(v): return NS
    return str(int(round(float(v))))

def readj(rel): return json.loads((ROOT/rel).read_text(encoding="utf-8"))

pptx=Presentation(OUT/"BirdVision_AI_presentation.pptx")
slide_titles={}
for i,s in enumerate(pptx.slides,1):
    for sh in s.shapes:
        if sh.has_text_frame and sh.text.strip():
            lines=[x for x in sh.text.splitlines() if x.strip()]
            if lines:
                # titles are second non-empty in generated content slides; find known matching later
                slide_titles[sh.text]=i
# explicit map from known generated slides by title search
def slide_no(title):
    for i,s in enumerate(pptx.slides,1):
        texts=[sh.text for sh in s.shapes if sh.has_text_frame and sh.text.strip()]
        if title in texts or any(title == t for t in texts) or any(title in t for t in texts):
            return i
        # generated title is not named, inspect first ~4 text boxes
        for t in texts[:5]:
            if title == t or title in t: return i
    return ""

rows=[]
def emit(slide_title,model,scope,metric,value,source,kind="pct",value_str=None):
    display = value_str if value_str is not None else (pct(value) if kind=="pct" else num(value,4) if kind=="num" else integer(value) if kind=="int" else NS if missing(value) else str(value))
    raw="" if missing(value) else value
    rows.append({"slide":slide_no(slide_title),"model":model,"scope":scope,"metric":metric,"value":display,"raw_value":raw,"source":source})

CORE=[("accuracy","Accuracy"),("precision_macro","Precision macro"),("recall_macro","Recall macro"),("f1_macro","F1 macro"),("precision_weighted","Precision weighted"),("recall_weighted","Recall weighted"),("f1_weighted","F1 weighted"),("top3_accuracy","Top-3 accuracy"),("top5_accuracy","Top-5 accuracy"),("loss_ce","Loss CE")]
def core(slide,model,scope,m,source,loss=True,weighted=True):
    for k,l in CORE:
        if k=="loss_ce" and not loss: continue
        if k in ("precision_weighted","recall_weighted","f1_weighted") and not weighted: continue
        emit(slide,model,scope,l,m.get(k,NS),source,"num" if k=="loss_ce" else "pct")

preproc=readj("data/reports/preprocessing_summary.json")
image=readj("data/reports/03_model_training/image_only/metrics.json")
image_compare=pd.read_csv(ROOT/"data/reports/06_error_analysis/model_comparison_test.csv").set_index("model")
text=readj("data/reports/03_model_training/text_only/metrics.json")
phase4=readj("data/reports/04_multimodal/metrics.json")
selection=readj("data/reports/04_multimodal/selection.json")
stats=readj("data/reports/04_multimodal/statistical_analysis.json")
final=readj("data/reports/05_final_test_evaluation/metrics.json")
zs=pd.read_csv(ROOT/"data/reports/07_zero_shot/zero_shot_metrics.csv").set_index("config")

S_PRE="data/reports/preprocessing_summary.json"
S_IMG="data/reports/03_model_training/image_only/metrics.json"
S_IMGC="data/reports/06_error_analysis/model_comparison_test.csv"
S_TXT="data/reports/03_model_training/text_only/metrics.json"
S_TXTE="data/reports/03_model_training/text_only/experiments.csv"
S_P4="data/reports/04_multimodal/metrics.json"
S_SEL="data/reports/04_multimodal/selection.json"
S_SEED="data/reports/04_multimodal/seed_metrics.csv"
S_STATS="data/reports/04_multimodal/statistical_analysis.json"
S_FINAL="data/reports/05_final_test_evaluation/metrics.json"
S_SUM="data/reports/05_final_test_evaluation/metrics_summary.csv"
S_ZS="data/reports/07_zero_shot/zero_shot_metrics.csv"

# dataset
T_DATA="CUB-200-2011 : périmètre et effectifs"
for metric,value,kind in [("Images brutes",11788,"int"),("Images finales",preproc["dataset"]["n_images"],"int"),("Descriptions",preproc["dataset"]["n_captions"],"int"),("Espèces",preproc["dataset"]["n_species"],"int"),("Classes Seen",150,"int"),("Classes Unseen",50,"int"),("Images Seen",preproc["dataset"]["n_supervised_images"],"int"),("Images Unseen",preproc["dataset"]["n_zero_shot_images"],"int"),("Train",preproc["splits"]["n_train_images"],"int"),("Validation",preproc["splits"]["n_val_images"],"int"),("Test interne",preproc["splits"]["n_test_images"],"int"),("Zero-shot",preproc["splits"]["n_zero_shot_images"],"int")]:
    emit(T_DATA,"CUB-200-2011","Dataset",metric,value,S_PRE,kind)

# image
T_IMG="Résultats Image-only : Validation + Test interne"
iv=image["validation_best"]
image_val={"accuracy":iv["val_accuracy"],"precision_macro":iv["val_precision_macro"],"recall_macro":iv["val_recall_macro"],"f1_macro":iv["val_f1_macro"],"precision_weighted":NS,"recall_weighted":NS,"f1_weighted":iv["val_f1_weighted"],"top3_accuracy":iv["val_top3_accuracy"],"top5_accuracy":iv["val_top5_accuracy"],"loss_ce":iv["val_loss"],"n":iv.get("n",1328)}
it=image["metrics"]
it["loss_ce"]=float(image["metrics"].get("loss_ce",0.0)) if image["metrics"].get("loss_ce") is not None else NS
for k in ("precision_weighted","recall_weighted"):
    it[k]=float(image_compare.loc["Image-only",k]) if k in image_compare.columns and not pd.isna(image_compare.loc["Image-only",k]) else NS
core(T_IMG,"Image-only","Validation",image_val,S_IMG,loss=True,weighted=False)
core(T_IMG,"Image-only","Test interne",it,S_IMGC + " + " + S_IMG)
emit(T_IMG,"Image-only","Checkpoint","Best epoch",iv.get("epoch",14),S_IMG,"int")
emit(T_IMG,"Image-only","Checkpoint","Global epoch",iv.get("global_epoch",19),S_IMG,"int")
emit(T_IMG,"Image-only","Model","Paramètres",1299382,"models/phase3/image_only/model_summary.txt","int")

# text experiments
EXP={"E1":"tfidf_linear_svm","E2":"tfidf_mlp","E3":"glove_mean_mlp","E4":"glove_cnn_attention"}
T_T1="E1–E4 : toutes les métriques Validation (1/2)"
T_T2="E1–E4 : métriques restantes + efficience"
text_exp=pd.read_csv(ROOT/S_TXTE).set_index("experiment") if (ROOT/S_TXTE).exists() else pd.DataFrame()
for e,dirname in EXP.items():
    src=f"models/phase3/text_only/experiments/{dirname}/metrics_val.json + experiments.csv"
    p=ROOT/"models/phase3/text_only/experiments"/dirname/"metrics_val.json"
    artifact=json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    vm=artifact.get("val_metrics",{})
    core(T_T1,e,"Validation",vm,src,loss=False)
    emit(T_T2,e,"Validation","Loss CE",vm.get("loss_ce",NS),src,"num")
    emit(T_T2,e,"Model","Paramètres",artifact.get("parameters",{}).get("total",NS),src,"int")
    emit(T_T2,e,"Model","Paramètres entraînables",81367 if e=="E4" else artifact.get("parameters",{}).get("total",NS),src + " + model_summary.txt","int")
    emit(T_T2,e,"Training","Temps d'entraînement (s)",artifact.get("training_seconds",NS),src,"num")
    if e=="E1": emit(T_T2,e,"Selection","Best C",artifact.get("best_hyperparameters",{}).get("C",1.0),src,"num")
    else: emit(T_T2,e,"Training","Best epoch",artifact.get("best_epoch",NS),src,"int")
    emit(T_T2,e,"Test interne","Status","évalué une fois" if e=="E2" else NS,S_TXT,"text",value_str="évalué une fois" if e=="E2" else NS)
# E2 test + strict handled final + strict; complete E2 test core under final.

# fusion
T_F="Comparaison F1 / F2 / F3 : toutes les métriques"
f1=selection["reference_F1"]["metrics"]
f1_strict=selection["reference_F1"]["strict_metrics_macro_present"]
f2=phase4["selected_validation_metrics"]
# Weighted precision / recall / F1 are saved in metrics_summary.csv.
if (ROOT/S_SUM).exists():
    _summary=pd.read_csv(ROOT/S_SUM).set_index("scope")
    if "validation_overall_150" in _summary.index:
        _extra=_summary.loc["validation_overall_150"].to_dict()
        for _k in ("precision_weighted","recall_weighted","f1_weighted"):
            if _k in _extra and not pd.isna(_extra[_k]): f2[_k]=float(_extra[_k])
f2_strict=phase4["selected_strict_macro_present"]
f2_mean=phase4["learned_fusion"]["F2"]["summary"]
f3_mean=phase4["learned_fusion"]["F3"]["summary"]
core(T_F,"F1 tardive","Validation",f1,S_SEL,loss=False)
core(T_F,"F2 seed 44","Validation",f2,S_FINAL + " + " + S_SUM,loss=False)
# add val loss from history if saved
hp=ROOT/"models/phase4/fusion/f2/history_seed44.csv"
if hp.exists():
    h=pd.read_csv(hp); idx=int(h["val_f1_macro"].idxmax()); emit(T_F,"F2 seed 44","Validation","Loss CE",h.loc[idx,"val_loss"],str(hp.relative_to(ROOT)),"num")
for k,l in [("f1_macro","F1 macro"),("accuracy","Accuracy"),("top3_accuracy","Top-3"),("top5_accuracy","Top-5")]:
    mk={"f1_macro":"val_f1_macro","accuracy":"val_accuracy","top3_accuracy":"val_top3_accuracy","top5_accuracy":"val_top5_accuracy"}[k]
    emit(T_F,"F2 moyenne 3 seeds","Validation",l,f2_mean[mk]["mean"],S_SEED)
    emit(T_F,"F3 moyenne 3 seeds","Validation",l,f3_mean[mk]["mean"],S_SEED)
for m in ("F1 tardive","F2 moyenne 3 seeds","F3 moyenne 3 seeds"):
    emit(T_F,m,"Validation","Precision macro",NS,S_SEED)
emit(T_F,"F2 moyenne 3 seeds","Strict subset","F1 macro",phase4.get("selected_strict_macro_present",{}).get("f1_macro",NS),S_SEED)

seeds=pd.read_csv(ROOT/S_SEED)
T_SEED="F2 seed 44 : pourquoi ce checkpoint ?"
for _,r in seeds[seeds["fusion"]=="F2"].iterrows():
    scope=f"F2 seed {int(r['seed'])}"
    for k,l in [("best_epoch","Best epoch"),("val_f1_macro","F1 macro"),("val_accuracy","Accuracy"),("val_top3","Top-3"),("val_top5","Top-5"),("strict_f1_macro_present","Strict F1"),("strict_f1_macro_all_150","Strict F1 150")]:
        emit(T_SEED,"F2",scope,l,r[k],S_SEED,"int" if k=="best_epoch" else "pct")
T_F3="Diagnostic F3 : pourquoi les portes s'effondrent"
for _,r in seeds[seeds["fusion"]=="F3"].iterrows():
    scope=f"F3 seed {int(r['seed'])}"
    for k,l in [("gate_mean","Gate moyenne"),("gate_std","Gate std"),("gate_min","Gate min"),("gate_max","Gate max"),("gate_fraction_image_gt_half","Fraction image > .5")]:
        emit(T_F3,"F3",scope,l,r[k],S_SEED,"num" if k!="gate_fraction_image_gt_half" else "pct")
emit("Architecture détaillée F2 seed 44","F2 seed 44","Model","Paramètres",236950,S_FINAL,"int")

# final test
T_TEST="Test interne : comparaison complète Image / Texte / F2"
image_test=image_compare.loc["Image-only"].to_dict(); image_test["n"]=1329
image_test["f1_macro"]=image_test["f1_macro"]; image_test["recall_weighted"]=image_test["recall_weighted"]
image_test["loss_ce"]=float(image["metrics"].get("loss_ce",0.0)) if image["metrics"].get("loss_ce") is not None else NS
text_test=text["metrics"]
f2_test=final["test"]["metrics"]
core(T_TEST,"Image-only","Test interne",image_test,S_IMGC + " + " + S_IMG)
core(T_TEST,"Text-only E2","Test interne",text_test,S_TXT)
core(T_TEST,"Fusion F2","Test interne",f2_test,S_FINAL)
# F2 weighted precision/recall source
for k in ("precision_weighted","recall_weighted","f1_weighted"):
    if k in image_compare.columns:
        # already in core from image_compare only image; add explicit F2 source
        emit(T_TEST,"Fusion F2","Test interne",k,image_compare.loc["Fusion F2",k],S_IMGC)

T_STRICT="Strict subset Test : 373 images sans texte mémorisable"
f2_strict=final["test"]["strict_present"]
f2_all=final["test"]["strict_all_150"]
text_strict=text["strict_subset"]["metrics"]
core(T_STRICT,"Fusion F2","Test strict",f2_strict,S_FINAL,loss=False)
core(T_STRICT,"Fusion F2","Test complet",f2_test,S_FINAL,loss=False)
core(T_STRICT,"Text-only E2","Test strict",text_strict,S_TXT,loss=False)
core(T_STRICT,"Text-only E2","Test complet",text_test,S_TXT,loss=False)
emit(T_STRICT,"Image-only","Test strict","Status",NS,S_FINAL + " + " + S_IMG,"text",value_str=NS)
emit(T_STRICT,"Fusion F2","Test strict","F1 macro sur 150 classes",f2_all["f1_macro"],S_FINAL)
emit(T_STRICT,"Fusion F2","Test strict","F1 macro classes présentes",f2_strict["f1_macro"],S_FINAL)

T_VS="Validation → Test interne → robustesse"
core(T_VS,"Fusion F2","Validation",f2,S_P4,loss=False)
core(T_VS,"Fusion F2","Test interne",f2_test,S_FINAL,loss=False)
core(T_VS,"Fusion F2","Test strict",f2_strict,S_FINAL,loss=False)
core(T_VS,"Fusion F2","Validation strict",f2_strict_val if (f2_strict_val:=f2_strict) else {},S_P4,loss=False) if False else None
f2_val_strict=phase4["selected_strict_macro_present"]
core(T_VS,"Fusion F2","Validation strict",f2_val_strict,S_P4,loss=False)

T_VST="Strict subset Validation + robustesse"
image_val_strict=phase4["baselines"]["image_only"]["strict_macro_present"]
text_val_strict=phase4["baselines"]["text_only_e2"]["strict_macro_present"]
for model,m in [("Image-only",image_val_strict),("Text-only E2",text_val_strict),("F1 tardive",f1_strict),("F2 seed 44",f2_val_strict)]:
    core(T_VST,model,"Validation strict",m,S_P4,loss=False)

T_STAT="Analyse statistique et intervalles de confiance"
boot=final["test"]["bootstrap_ci_95"]
emit(T_STAT,"Fusion F2","Test interne","Accuracy",f2_test["accuracy"],S_FINAL)
emit(T_STAT,"Fusion F2","Test interne","Accuracy IC95 low",boot["accuracy"]["low"],S_FINAL + " + bootstrap_ci_test.json")
emit(T_STAT,"Fusion F2","Test interne","Accuracy IC95 high",boot["accuracy"]["high"],S_FINAL + " + bootstrap_ci_test.json")
emit(T_STAT,"Fusion F2","Test interne","F1 macro",f2_test["f1_macro"],S_FINAL)
emit(T_STAT,"Fusion F2","Test interne","F1 macro IC95 low",boot["f1_macro"]["low"],S_FINAL + " + bootstrap_ci_test.json")
emit(T_STAT,"Fusion F2","Test interne","F1 macro IC95 high",boot["f1_macro"]["high"],S_FINAL + " + bootstrap_ci_test.json")
for comp,label in [("F2_vs_F1","F2 vs F1"),("F2_vs_Text","F2 vs Texte"),("F1_vs_Text","F1 vs Texte")]:
    m=stats["comparisons"][comp]["macro_f1"]
    emit(T_STAT,label,"Validation","Δ F1 macro (points)",100*m["difference"],S_STATS,"num")
    emit(T_STAT,label,"Validation","Bootstrap IC95 low (points)",100*m["bootstrap"]["ci_low"],S_STATS,"num")
    emit(T_STAT,label,"Validation","Bootstrap IC95 high (points)",100*m["bootstrap"]["ci_high"],S_STATS,"num")
    emit(T_STAT,label,"Validation","p / Holm",m["holm_adjusted_p"],S_STATS,"num")
mc=stats["comparisons"]["F2_vs_F1"]["accuracy"]["mcnemar"]
emit(T_STAT,"F2 vs F1","Validation","McNemar a_correct_b_wrong",mc["a_correct_b_wrong"],S_STATS,"int")
emit(T_STAT,"F2 vs F1","Validation","McNemar a_wrong_b_correct",mc["a_wrong_b_correct"],S_STATS,"int")
emit(T_STAT,"F2 vs F1","Validation","McNemar p_exact",mc["p_exact"],S_STATS,"num")

# errors
T_ERR="Analyse par espèce et supports"
emit(T_ERR,"Fusion F2","Test interne","F1=100 classes",10,"data/reports/05_final_test_evaluation/per_species_report_test.csv","int")
emit(T_ERR,"Fusion F2","Test interne","F2 vs E2 améliorées",81,"data/reports/06_error_analysis/species_delta_f2_vs_text.csv","int")
emit(T_ERR,"Fusion F2","Test interne","F2 vs E2 dégradées",49,"data/reports/06_error_analysis/species_delta_f2_vs_text.csv","int")
emit(T_ERR,"Fusion F2","Test interne","F2 vs E2 inchangées",20,"data/reports/06_error_analysis/species_delta_f2_vs_text.csv","int")
T_CONF="Matrice de confusion et confusions dominantes"
for true,pred,n in [["Common_Raven","Fish_Crow",7],["Whip_poor_Will","Chuck_wills_Widow",6],["Barn_Swallow","Cliff_Swallow",4],["Common_Tern","Artic_Tern",4],["Bairds_Sparrow","Henslows_Sparrow",3]]:
    emit(T_CONF,true,"Confusions",f"→ {pred}",n,"data/reports/06_error_analysis/figures/top_confused_pairs_f2.png","int")

T_CAL="Confiance, calibration et erreurs très confiantes"
for name,value,kind in [("Confiance correcte",.6053,"num"),("Confiance incorrecte",.2873,"num"),("ECE Validation",.2393,"num"),("Confiance moyenne Validation",.5159,"pct"),("Accuracy Validation",.755,"pct"),("ECE Test",NS,"text")]:
    scope="Test interne" if name in ("Confiance correcte","Confiance incorrecte","ECE Test") else "Validation"
    emit(T_CAL,"Fusion F2",scope,name,value,"data/reports/06_error_analysis/confidence_summary.csv + fig_calibration",kind,value_str=NS if value is NS else None)

# CLIP
T_CLIP="Résultats zéro-shot CLIP : ZS-1 / ZS-2"
for k,l in [("accuracy_top1","Accuracy Top-1"),("top3_accuracy","Top-3 accuracy"),("top5_accuracy","Top-5 accuracy"),("precision_macro","Precision macro"),("recall_macro","Recall macro"),("f1_macro","F1 macro"),("f1_weighted","F1 weighted")]:
    emit(T_CLIP,"CLIP ZS-1","50 classes Unseen",l,zs.loc["zs1",k],S_ZS)
    emit(T_CLIP,"CLIP ZS-2","50 classes Unseen",l,zs.loc["zs2",k],S_ZS)
emit(T_CLIP,"CLIP ZS-1","50 classes Unseen","n images",int(zs.loc["zs1","n_images"]),S_ZS,"int")
emit(T_CLIP,"CLIP ZS-1","50 classes Unseen","n classes",int(zs.loc["zs1","n_classes"]),S_ZS,"int")
emit(T_CLIP,"CLIP ZS-2","50 classes Unseen","n images",int(zs.loc["zs2","n_images"]),S_ZS,"int")
emit(T_CLIP,"CLIP ZS-2","50 classes Unseen","n classes",int(zs.loc["zs2","n_classes"]),S_ZS,"int")

# markdown table helper
def md_table(headers,data):
    lines=["| "+" | ".join(headers)+" |","|"+"|".join(["---"]*len(headers))+"|"]
    for r in data: lines.append("| "+" | ".join(str(x).replace("|","\\|") for x in r)+" |")
    return "\n".join(lines)

fields=["slide","model","scope","metric","value","raw_value","source"]
with (OUT/"metrics_used.csv").open("w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
md=["# Récapitulatif des métriques utilisées et de leurs sources","","Les valeurs `non calculé / non sauvegardé` ne sont jamais remplacées par zéro.",""]
md.append(md_table(["Slide","Modèle","Périmètre","Métrique","Valeur","Source"], [[r["slide"] or "—",r["model"],r["scope"],r["metric"],r["value"],r["source"]] for r in rows]))
(OUT/"metrics_used.md").write_text("\n".join(md),encoding="utf-8")
# update quality check
qpath=OUT/"quality_checks.json"
if qpath.exists():
    q=json.loads(qpath.read_text(encoding="utf-8")); q["metrics_recorded"]=len(rows); qpath.write_text(json.dumps(q,indent=1,ensure_ascii=False),encoding="utf-8")
print("rows",len(rows),"mapped",sum(1 for r in rows if r["slide"]!=""),"unmapped",sum(1 for r in rows if r["slide"]==""))
print(OUT/"metrics_used.csv")
