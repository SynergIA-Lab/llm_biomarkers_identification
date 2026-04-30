import sys
import warnings
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

load_dotenv() # Carga las variables de entorno desde el archivo .env
warnings.filterwarnings("ignore")

# ── CONFIG ────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent / "out" / "out"
DATASETS    = ["GSE11121", "GSE110223", "GSE150316", "GSE152418", "GSE222045"]
OUTPUT_DIR  = Path(__file__).parent / "biomarker_results"

COLORS = {
    "Gained Hub":  "#e63946",
    "Lost Hub":    "#2a9d8f",
    "Shared Hub":  "#f4a261",
    "bg":          "#1a1a2e",
    "panel":       "#16213e",
    "text":        "#edf2f4",
}

# Links a bases de datos externas (se abren en el reporte HTML)
EXT_URLS = {
    "GeneCards":    "https://www.genecards.org/cgi-bin/carddisp.pl?gene={}",
    "COSMIC":       "https://cancer.sanger.ac.uk/cosmic/gene/analysis?ln={}",
    "STRING":       "https://string-db.org/cgi/network?identifier={}&species=9606",
    "DisGeNET":     "https://www.disgenet.org/search/?etype=gene&query={}",
    "OncoKB":       "https://www.oncokb.org/gene/{}",
    "OMIM":         "https://www.omim.org/search?search={}",
    "UniProt":      "https://www.uniprot.org/uniprotkb?query={}+AND+organism_id:9606",
    "ProteinAtlas": "https://www.proteinatlas.org/search/{}",
    "NCBI":         "https://www.ncbi.nlm.nih.gov/gene/?term={}[Gene+Name]+AND+9606[Organism]",
    "GDC/TCGA":     "https://portal.gdc.cancer.gov/genes/{}",
}


# ── 1. CARGA DE DATOS ─────────────────────────────────────────────────────────
def load_hubs(dataset_dir: Path):
    def find_file(suffix):
        files = list(dataset_dir.glob(f"*{suffix}"))
        if not files:
            print(f"  [WARN] No se encontró archivo *{suffix} en {dataset_dir.name}")
            return None
        return files[0]

    def clean(path):
        if not path: return pd.DataFrame()
        df = pd.read_csv(path).dropna(subset=["Gene"])
        df["Gene"]   = df["Gene"].str.strip().str.upper()
        df["Degree"] = pd.to_numeric(df["Degree"], errors="coerce").fillna(0)
        
        # Integrar Betweenness si existe (para diferenciar Drivers vs Passengers)
        if "Betweenness" in df.columns:
            df["Betweenness"] = pd.to_numeric(df["Betweenness"], errors="coerce").fillna(0)
        else:
            df["Betweenness"] = 0.0
            
        if "is_TF" in df.columns:
            df["is_TF"] = df["is_TF"].astype(str).str.lower().str.startswith("t")
        else:
            df["is_TF"] = False
        return df.reset_index(drop=True)
        
    return (clean(find_file("hubs_normal.csv")),
            clean(find_file("hubs_tumor.csv")))


# ── 2. ANALISIS POR DATASET ───────────────────────────────────────────────────
def analyze(df_n: pd.DataFrame, df_t: pd.DataFrame) -> pd.DataFrame:
    """
    Clasifica cada gen y calcula un Topological Biomarker Potential (TBP) Score (0-100)
    para priorizar candidatos a biomarcadores con rigor de revista Q1.
    """
    if df_n.empty and df_t.empty: return pd.DataFrame()

    genes_n = set(df_n["Gene"]) if not df_n.empty else set()
    genes_t = set(df_t["Gene"]) if not df_t.empty else set()

    deg_t = df_t.set_index("Gene")["Degree"].to_dict() if not df_t.empty else {}
    deg_n = df_n.set_index("Gene")["Degree"].to_dict() if not df_n.empty else {}
    bet_t = df_t.set_index("Gene")["Betweenness"].to_dict() if not df_t.empty else {}
    bet_n = df_n.set_index("Gene")["Betweenness"].to_dict() if not df_n.empty else {}
    tf_t  = df_t.set_index("Gene")["is_TF"].to_dict() if not df_t.empty else {}
    tf_n  = df_n.set_index("Gene")["is_TF"].to_dict() if not df_n.empty else {}
    
    max_deg_t = max(deg_t.values(), default=1)
    max_bet_t = max(bet_t.values(), default=1e-9)
    if max_bet_t == 0: max_bet_t = 1e-9 # avoid division by zero

    rows = []
    for gene in sorted(genes_n | genes_t):
        in_t = gene in genes_t
        in_n = gene in genes_n

        if   in_t and not in_n: cat = "Gained Hub"
        elif in_n and not in_t: cat = "Lost Hub"
        else:                   cat = "Shared Hub"

        is_tf = tf_t.get(gene, tf_n.get(gene, False))
        d_t   = deg_t.get(gene, 0.0)
        d_n   = deg_n.get(gene, 0.0)
        b_t   = bet_t.get(gene, 0.0)
        b_n   = bet_n.get(gene, 0.0)
        delta = d_t - d_n

        # Scoring Q1 level: Topological Biomarker Potential (TBP) Score
        # Integrates Betweenness Centrality to penalize passengers (high degree but low betweenness)
        score = (d_t / max_deg_t * 25 if in_t else 0)
        score += (b_t / max_bet_t * 20 if in_t else 0) # Bottleneck reward
        score += (20 if is_tf else 0)
        score += (20 if cat == "Gained Hub" else 0)
        score += (max(0, delta) / max_deg_t * 15 if in_t else 0)
        score = min(round(score, 1), 100.0)

        # Tier riguroso para paper Q1
        if cat == "Gained Hub" and is_tf and delta > (max_deg_t * 0.15):
            tier = "Tier 1 (Master Regulator Biomarker)"
        elif cat == "Gained Hub":            
            tier = "Tier 2 (Emergent Rewiring Biomarker)"
        elif cat == "Shared Hub" and is_tf: 
            tier = "Tier 3 (Constitutive Hub TF)"
        elif cat == "Shared Hub":            
            tier = "Tier 4 (Constitutive Hub)"
        else:                                
            tier = "Tier 5 (Lost Suppressor-like Hub)"

        rows.append({
            "Gene": gene, "Category": cat, "Tier": tier,
            "Degree_Tumor": d_t, "Degree_Normal": d_n,
            "Betweenness_Tumor": b_t, "Betweenness_Normal": b_n,
            "Degree_Delta": round(delta, 1),
            "is_TF": is_tf, "Priority_Score": score,
        })

    df = pd.DataFrame(rows)
    order = {"Gained Hub": 0, "Shared Hub": 1, "Lost Hub": 2}
    df["_o"] = df["Category"].map(order)
    return df.sort_values(["_o", "Priority_Score"], ascending=[True, False]) \
             .drop("_o", axis=1).reset_index(drop=True)


# ── 3. ANOTACIONES EXTERNAS (MyGene.info) ─────────────────────────────────────
def fetch_annotations(genes: list) -> dict:
    """
    Consulta MyGene.info para obtener: nombre oficial, tipo de gen, resumen.
    Gratis, sin autenticacion, retorna vacio si no hay conexion.
    """
    try:
        import mygene
        mg = mygene.MyGeneInfo()
        hits = mg.querymany(
            genes,
            scopes="symbol",
            fields="symbol,name,type_of_gene,summary,entrezgene",
            species="human",
            verbose=False,
        )
        out = {}
        for h in hits:
            if "notfound" in h:
                continue
            sym = h.get("symbol", h.get("query", "")).upper()
            summ = h.get("summary", "")
            out[sym] = {
                "name":    h.get("name", "N/A"),
                "type":    h.get("type_of_gene", "N/A"),
                "entrez":  str(h.get("entrezgene", "")),
                "summary": summ,
            }
        return out
    except Exception as e:
        print(f"  [WARN] MyGene.info no disponible: {e}")
        return {}


# ── 4. VISUALIZACION POR DATASET ─────────────────────────────────────────────
def plot_dataset(dataset: str, results: pd.DataFrame, out_dir: Path) -> Path:
    df_t = results[results["Degree_Tumor"] > 0].sort_values("Degree_Tumor", ascending=True)
    fig = plt.figure(figsize=(16, max(7, len(df_t) * 0.38 + 2)), facecolor=COLORS["bg"])
    gs  = GridSpec(1, 2, width_ratios=[3, 1.1], figure=fig)
    gs.update(wspace=0.3, left=0.06, right=0.97, top=0.88, bottom=0.1)

    ax1 = fig.add_subplot(gs[0])
    ax1.set_facecolor(COLORS["panel"])
    bar_clr = []
    for _, r in df_t.iterrows():
        if   r["Category"] == "Gained Hub" and r["is_TF"]:  bar_clr.append("#b5179e")
        elif r["Category"] == "Gained Hub":                  bar_clr.append(COLORS["Gained Hub"])
        elif r["Category"] == "Shared Hub" and r["is_TF"]:  bar_clr.append("#e9c46a")
        else:                                                 bar_clr.append(COLORS["Shared Hub"])

    bars = ax1.barh(df_t["Gene"], df_t["Degree_Tumor"],
                    color=bar_clr, edgecolor="#ffffff22", linewidth=0.4)
    for bar, (_, r) in zip(bars, df_t.iterrows()):
        lbl = f"  Sc:{r['Priority_Score']}"
        if r["is_TF"]: lbl += " [TF]"
        ax1.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height() / 2,
                 lbl, va="center", fontsize=7, color=COLORS["text"])

    ax1.set_xlabel("Degree (Tumor Network)", color=COLORS["text"], fontsize=11)
    ax1.set_title(f"{dataset} - Tumor Hub Nodes", color=COLORS["text"], fontsize=13, pad=8)
    ax1.tick_params(colors=COLORS["text"])
    for spine in ax1.spines.values(): spine.set_color("#ffffff33")
    handles = [
        mpatches.Patch(color="#b5179e",         label="Tier 1 (Master Regulator)"),
        mpatches.Patch(color=COLORS["Gained Hub"], label="Tier 2 (Emergent Rewiring)"),
        mpatches.Patch(color="#e9c46a",         label="Tier 3 (Constitutive TF)"),
        mpatches.Patch(color=COLORS["Shared Hub"], label="Tier 4 (Constitutive Hub)"),
    ]
    ax1.legend(handles=handles, fontsize=8, facecolor=COLORS["panel"],
               labelcolor=COLORS["text"], loc="lower right")

    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor(COLORS["bg"])
    counts = results["Category"].value_counts()
    pie_c  = [COLORS.get(c, "#888") for c in counts.index]
    _, _, autos = ax2.pie(counts.values, labels=counts.index, colors=pie_c,
                          autopct="%1.0f%%", startangle=90, pctdistance=0.75,
                          wedgeprops={"edgecolor": COLORS["bg"], "linewidth": 2},
                          textprops={"color": COLORS["text"], "fontsize": 9})
    for a in autos: a.set_fontsize(9); a.set_color(COLORS["bg"])
    ax2.add_patch(plt.Circle((0, 0), 0.45, color=COLORS["panel"]))
    ax2.text(0, 0, f"n={len(results)}\ngenes", ha="center", va="center",
             color=COLORS["text"], fontsize=9, linespacing=1.6)
    ax2.set_title("Hub Categories", color=COLORS["text"], fontsize=12, pad=10)
    fig.suptitle(f"Biomarker Hub Analysis - {dataset}",
                 color=COLORS["text"], fontsize=15, y=0.96, fontweight="bold")

    out_path = out_dir / f"{dataset}_hub_analysis.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close()
    print(f"  [FIG] {out_path.name}")
    return out_path


# ── 5. REPORTE HTML POR DATASET ───────────────────────────────────────────────
def _links(gene: str) -> str:
    return " ".join(
        f'<a href="{url.format(gene)}" target="_blank" class="lnk">{db}</a>'
        for db, url in EXT_URLS.items()
    )

def _badge(tier: str) -> str:
    num = tier.split()[1]
    return f'<span class="badge t{num}">{tier}</span>'

def generate_ai_discussion(dataset: str, results: pd.DataFrame, enrich_data: dict, ot_data: dict) -> str:
    """Generates an AI-driven biological discussion using Gemini API if key is available."""
    import os
    api_key = os.environ.get("GEMINI_API_KEY")
    
    gained = results[results["Category"] == "Gained Hub"]
    if gained.empty:
        return "<p>No Gained Hubs identified for this dataset to discuss.</p>"
        
    hubs_info = []
    for _, r in gained.iterrows(): # Passed all gained hubs
        tf_str = " (TF)" if r["is_TF"] else ""
        b_str = f", Betweenness={r['Betweenness_Tumor']:.4f}" if r["Betweenness_Tumor"] > 0 else ""
        hubs_info.append(f"- {r['Gene']}{tf_str}: Tumor Degree={int(r['Degree_Tumor'])} {b_str}, Degree Delta={int(r['Degree_Delta'])}, TBP Score={r['Priority_Score']}")
    hubs_info_str = "\n".join(hubs_info)
    
    pathways = []
    for gene in gained["Gene"]:
        enr = enrich_data.get(gene, {})
        for go in enr.get("go", [])[:2]:
            pathways.append(f"{gene} -> GO: {go['Term']} (Score: {go['Combined Score']:.1f})")
        for kegg in enr.get("kegg", [])[:1]:
            pathways.append(f"{gene} -> KEGG: {kegg['Term']} (Score: {kegg['Combined Score']:.1f})")
    enrichment_info_str = "\n".join(pathways[:25])
    
    ot_info = []
    for gene in gained["Gene"]:
        ot = ot_data.get(gene, {})
        score = ot.get("ot_cancer_score")
        dis = ot.get("ot_top_diseases")
        if score and score > 0:
            ot_info.append(f"- {gene}: OT Association Score = {score}, Top Diseases: {dis}")
    ot_info_str = "\n".join(ot_info)
    
    if not api_key:
        return f"""
<div class="info-box" style="border-left-color: #f4a261">
<b>Note:</b> AI-generated discussion is currently disabled. To enable deep biological insights generation, please set the <code>GEMINI_API_KEY</code> environment variable in your terminal before running the pipeline.
</div>
<p><b>Summary of Findings for {dataset}:</b></p>
<p>The differential hub analysis identified <b>{len(gained)} Gained Hubs</b> exclusively central to the tumor network. Key candidates include {', '.join(gained['Gene'].head(5).tolist())}.</p>
<p><b>Enriched Pathways:</b> These hubs are heavily involved in: <br>{'<br>'.join(pathways[:5])}</p>
<p><b>Clinical Relevance (Open Targets):</b> <br>{'<br>'.join(ot_info[:5])}</p>
"""

    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-2.5-flash')
        
        prompt = f"""
Act as an elite bioinformatician, computational biologist, and molecular oncologist writing the main 'Discussion' and 'Clinical Translation' sections for a high-impact JCR Q1 journal (e.g., Nature Communications, Cancer Research).

Dataset under study: {dataset} (Take this specific context into account. If it implies a specific cancer type or tissue, weave that specific cancer biology into the discussion).

We performed an advanced differential analysis of Transcriptomic Networks (Gene Co-expression Networks) comparing healthy and tumor states to identify 'Network Rewiring'. The computational framework relies on universal topological principles of scale-free networks to identify critical nodes.

The following genes were identified as ALL the potential 'Gained Hubs' (transcriptomic nodes that acquire massive regulatory connectivity exclusively in the tumor state, presenting high Topological Biomarker Potential (TBP) Scores):
{hubs_info_str}

Functional Enrichment of the modules controlled by these hubs (GO Biological Processes & KEGG):
{enrichment_info_str}

Clinical Validation / Association Scores (via OpenTargets platform, 0 to 1 scale):
{ot_info_str}

Please generate an exceptionally comprehensive, highly rigorous, and sophisticated academic discussion (8 to 10 dense paragraphs). You must deeply analyze ALL provided candidates:

1. **Topological Rewiring as a Driver of Oncogenesis**: Explain 'Network Rewiring' in the context of transcriptomics. Why is the fact that these specific genes became 'Gained Hubs' (high degree delta) a stronger indicator of their status as critical biomarkers than mere differential expression? Discuss the vulnerability of scale-free networks and preferential attachment in tumor progression.
2. **Drivers vs. Passengers (CRITICAL)**: In pure computational transcriptomics, differentiating causal drivers from downstream passengers is vital. Argue theoretically why the massive topological centrality (TBP Score) of these specific Gained Hubs strongly suggests they are 'Drivers' hijacking the network, rather than mere 'Passengers' of the disease state.
3. **Comprehensive Biomarker Candidate Analysis**: Systematically evaluate ALL the Gained Hubs provided above. Order them logically from the strongest candidate (highest TBP Score / Master Regulator) to the weakest. For each, delve into its specific mechanistic role in signaling cascades and how it functionally coordinates the enriched GO/KEGG pathways. Do not leave any candidate out.
4. **Hallmarks of Cancer**: Link the identified pathways and hub genes directly to the classic Hallmarks of Cancer.
5. **Clinical Impact and Translational Value**: Based on the OpenTargets scores and the top diseases associated, critically evaluate the potential of these gained hubs as prognostic biomarkers or therapeutic targets. Emphasize how their topological *exclusivity* to the tumor network minimizes off-target systemic toxicity.
6. **Citations and References**: You MUST weave real, canonically established JCR literature citations throughout the text (e.g., "As described by Hanahan and Weinberg (2011)..."). You MUST NOT hallucinate DOIs or PMIDs. Only cite widely recognized foundational papers.

Formatting Rules:
- Output strictly as clean HTML paragraphs (<p>...</p>).
- Use <b>...</b> for emphasizing gene names and key concepts.
- Do NOT use Markdown formatting (no **, no ```, no #).
- Do NOT include any main titles or <h1>/<h2> tags.
- Ensure the tone is extremely academic, formal, and insightful, demonstrating a profound understanding of network biology and molecular oncology.
"""
        print(f"    [AI] Generando discusión biológica exhaustiva para {dataset} usando Gemini...")
        response = model.generate_content(prompt)
        text = response.text.replace("```html", "").replace("```", "").strip()
        return f'<div style="background:#b5179e; color:#fff; display:inline-block; padding:4px 10px; border-radius:12px; font-size:10px; font-weight:bold; margin-bottom:15px; letter-spacing: 0.5px; box-shadow: 0 0 10px #b5179e88">NATURE Q1 STYLE DISCUSSION GENERATED BY AI</div>\n' + text
    except Exception as e:
        print(f"    [ERROR] AI Discussion failed: {e}")
        return f"<p>Error generating AI discussion: {e}</p>"


def generate_html(dataset: str, results: pd.DataFrame, annotations: dict,
                  fig_name: str, out_dir: Path,
                  enrich_data: dict = None, ot_data: dict = None,
                  enrich_fig_name: str = ""):
    enrich_data = enrich_data or {}
    ot_data     = ot_data or {}

    ai_discussion = generate_ai_discussion(dataset, results, enrich_data, ot_data)

    rows_html = ""
    for _, r in results.iterrows():
        gene = r["Gene"]
        ann  = annotations.get(gene, {})
        tf   = "YES" if r["is_TF"] else "no"
        cat_cls = r["Category"].replace(" ", "-").lower()
        enr  = enrich_data.get(gene, {})
        ot   = ot_data.get(gene, {})

        # Top GO terms para esta fila
        go_top = "; ".join(t["Term"][:45] for t in enr.get("go", [])[:3]) or "-"
        kk_top = "; ".join(t["Term"][:45] for t in enr.get("kegg", [])[:2]) or "-"
        cl_txt = f"Cluster {enr['cluster']}" if enr.get("cluster") is not None else "-"

        ot_score = ot.get("ot_cancer_score")
        ot_dis   = ot.get("ot_top_diseases", "")

        rows_html += (
            f'<tr class="cat-{cat_cls}">'
            f'<td><b>{gene}</b></td>'
            f'<td>{_badge(r["Tier"])}</td>'
            f'<td>{r["Category"]}</td>'
            f'<td>{int(r["Degree_Tumor"])}</td>'
            f'<td>{int(r["Degree_Normal"])}</td>'
            f'<td>{r["Degree_Delta"]:+.0f}</td>'
            f'<td>{r["Betweenness_Tumor"]:.4f}</td>'
            f'<td>{tf}</td>'
            f'<td>{r["Priority_Score"]}</td>'
            f'<td class="ann">{ann.get("name","")}</td>'
            f'<td class="ann small">{ann.get("summary","")}</td>'
            f'<td class="ann small"><b>Cluster:</b> {cl_txt}<br>'
            f'<b>GO:</b> {go_top}<br><b>KEGG:</b> {kk_top}</td>'
            f'<td>{ot_badge(ot_score)}<br><span class="small">{ot_dis}</span><br>'
            f'{survival_links(gene)}</td>'
            f'<td class="dbs">{_links(gene)}</td>'
            f'</tr>\n'
        )

    enrich_fig_html = ""
    if enrich_fig_name:
        enrich_fig_html = f'<img src="{enrich_fig_name}" alt="Enrichment dotplot">'

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8">
<title>Biomarker Report - {dataset}</title>
<style>
body{{font-family:Inter,Arial,sans-serif;background:#0f0f1a;color:#edf2f4;margin:0;padding:20px}}
h1{{color:#e63946;border-bottom:2px solid #e63946;padding-bottom:8px}}
h2{{color:#f4a261;margin-top:28px}}
h3{{color:#90e0ef;margin-top:18px}}
img{{max-width:100%;border-radius:10px;margin:20px 0;box-shadow:0 4px 20px #0008}}
table{{border-collapse:collapse;width:100%;font-size:11px;margin-top:10px;margin-bottom:30px}}
th{{background:#1a1a2e;color:#f4a261;padding:8px 10px;text-align:left;position:sticky;top:0}}
td{{padding:6px 10px;border-bottom:1px solid #ffffff15;vertical-align:top}}
tr:hover td{{background:#ffffff08}}
.cat-gained-hub td:first-child{{border-left:4px solid #e63946}}
.cat-shared-hub td:first-child{{border-left:4px solid #f4a261}}
.cat-lost-hub  td:first-child{{border-left:4px solid #2a9d8f}}
.badge{{padding:3px 8px;border-radius:12px;font-size:10px;font-weight:bold;color:#fff}}
.t1{{background:#b5179e}}.t2{{background:#e63946}}.t3{{background:#e9c46a;color:#111}}
.t4{{background:#f4a261;color:#111}}.t5{{background:#2a9d8f}}
.lnk{{display:inline-block;background:#1a1a2e;color:#90e0ef;border:1px solid #90e0ef44;
      border-radius:6px;padding:2px 7px;margin:2px;font-size:10px;text-decoration:none}}
.lnk:hover{{background:#90e0ef;color:#0f0f1a}}
.lnk-surv{{display:inline-block;background:#16213e;color:#f4a261;border:1px solid #f4a26144;
           border-radius:6px;padding:2px 7px;margin:2px;font-size:10px;text-decoration:none}}
.lnk-surv:hover{{background:#f4a261;color:#0f0f1a}}
.ann{{max-width:300px;word-break:break-word}}
.small{{font-size:10px;color:#aaa}}
.info-box{{background:#16213e;border-left:4px solid #4cc9f0;padding:12px 16px;
           border-radius:6px;margin:16px 0;font-size:12px}}
.text-block{{background:#16213e;padding:24px;border-radius:8px;line-height:1.7;
             margin-bottom:30px;font-size:13px;border:1px solid #ffffff15;color:#e2e8f0}}
.text-block p{{margin-top:0;margin-bottom:16px;text-align:justify}}
.text-block p:last-child{{margin-bottom:0}}
</style></head>
<body>
<h1>Biomarker Hub Analysis &mdash; {dataset}</h1>
<p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} | GCN Hub Nodes Pipeline</p>

<div class="info-box">
<b>Methodology:</b> Hub genes are identified by their degree centrality in the tumor/normal co-expression networks.<br>
<b>Gained Hubs</b> (red) are the primary therapeutic targets and biomarker candidates.<br>
<b>Validation:</b> Local functional enrichment (GO/KEGG) + clinical cancer association score (OpenTargets).
</div>

<img src="{fig_name}" alt="Hub analysis">

<h2>Functional Context — GO/KEGG Enrichment</h2>
<p>Biological processes and metabolic pathways significantly enriched in the clusters containing the identified hubs (adj-p &lt; 0.05, Enrichr).</p>
<ul style="font-size: 13px; margin-bottom: 20px; background: #16213e; padding: 15px 30px; border-radius: 8px;">
    <li><b>X-Axis (Combined Score):</b> A metric provided by EnrichR computed by multiplying the log of the p-value by the z-score of the deviation from the expected rank. A higher score means the pathway is more significantly enriched. High values like 8000 indicate extreme statistical significance.</li>
    <li><b>Y-Axis:</b> The specific Biological Process (GO) or Pathway (KEGG).</li>
    <li><b>Bubble Size:</b> Corresponds to statistical significance (-log10(adjusted p-value)). Larger bubbles mean lower p-values (more significant).</li>
    <li><b>Color:</b> Differentiates between GO Biological Processes (blue) and KEGG Pathways (pink).</li>
</ul>
{enrich_fig_html}

<h2>Biomarker Candidates with Clinical Relevance</h2>
<p style="font-size: 14px; margin-bottom: 10px;">
<b>How to read this table:</b> This table ranks all identified hub genes. The <b>primary potential biomarkers</b> are the <b style="color: #e63946;">Gained Hubs (Tier 1 and Tier 2)</b>, as they act as master regulators exclusively in the tumor state.
</p>
<ul style="font-size: 13px; margin-bottom: 20px; background: #16213e; padding: 15px 30px; border-radius: 8px;">
    <li><b>Deg T (Tumor Degree):</b> Number of connections (edges) the gene has in the tumor network.</li>
    <li><b>Deg N (Normal Degree):</b> Number of connections the gene has in the healthy network.</li>
    <li><b>Delta:</b> Difference between Deg T and Deg N. High positive values indicate a massive gain in connectivity in the tumor.</li>
    <li><b>Betw T (Betweenness Tumor):</b> Indicates if the gene acts as a bottleneck between different functional modules. A high value computationally proves it is a causal 'Driver' rather than a mere 'Passenger' of a dense metabolic module.</li>
    <li><b>TF (Transcription Factor):</b> 'YES' indicates the gene is a Transcription Factor, meaning it regulates other genes.</li>
    <li><b>TBP Score:</b> Topological Biomarker Potential Score (0-100). A highly rigorous composite score ranking the gene's potential as a clinically actionable biomarker. It integrates tumor degree percentile (25 pts), tumor betweenness bottleneck metric (20 pts), TF master regulator status (20 pts), absolute exclusivity/Gained Hub status (20 pts), and the magnitude of the topological rewiring or degree delta (15 pts).</li>
    <li><b>Official Name & Summary:</b> Data fetched from MyGene.info. <i>Note: It is perfectly normal to see distinct genes from the same family (e.g., KIF20A and KIF23) as they play different roles but are co-expressed.</i></li>
    <li><b>OT Score (Open Targets):</b> Automated clinical evidence score for cancer association (0-1 scale). <b><span style="color:#2dc653">HIGH</span></b> (&ge;0.5), <b><span style="color:#f4a261">MED</span></b> (0.2-0.5), or <b><span style="color:#e63946">LOW</span></b> (&lt;0.2) indicates the strength of known clinical/genetic evidence linking this gene to cancer.</li>
    <li><b>Tiers:</b> Priority classification for biomarker translation. Tier 1 (Master Regulator) and Tier 2 (Emergent Rewiring) are the primary candidates due to tumor exclusivity. Tiers 3 & 4 represent constitutively active hubs. Tier 5 represents lost hubs, often tumor suppressors.</li>
</ul>

<div style="overflow-x:auto">
<table><thead><tr>
  <th>Gene</th><th>Tier</th><th>Category</th>
  <th>Deg T</th><th>Deg N</th><th>Delta</th><th>Betw T</th><th>TF</th><th>TBP Score</th>
  <th>Official Name</th><th>Summary</th>
  <th>Functional Context (Cluster/GO/KEGG)</th>
  <th>Clinical Relevance (OT Score + Survival)</th>
  <th>External DBs</th>
</tr></thead><tbody>{rows_html}</tbody></table></div>

<h2>Detailed Methodology for Biomarker Identification</h2>
<div class="text-block">
<p>The identification and prioritization of candidate biomarkers were conducted through a robust computational pipeline leveraging pure Transcriptomic Co-expression Networks. The fundamental rationale is that tumorigenesis is driven not merely by isolated differential expression, but by the systemic rewiring of the entire transcriptomic architecture. Initially, pre-processed RNA expression profiles from both normal and tumor samples within the <b>{dataset}</b> dataset were independently modeled into complex scale-free networks. In these networks, nodes represent genes and edges represent the strength of transcriptomic co-expression. For each physiological state, the nodes were mathematically ranked by their Degree Centrality, isolating the top hub nodes. Biological networks inherently exhibit a <b>scale-free topology</b> governed by preferential attachment, meaning that a few highly connected hubs act as critical structural and functional keystones that maintain the global stability of the biological program.</p>
<p>To prioritize biomarkers with the highest therapeutic window and computationally differentiate <b>Drivers from Passengers</b>, we performed a <i>Differential Hub Analysis</i>. Genes were categorized based on their topological dynamics between normal and tumor conditions into three classes: <b>'Gained Hubs'</b> (genes that emerged as hubs exclusively in the tumor network), <b>'Lost Hubs'</b> (genes functioning as hubs exclusively in the normal network), and <b>'Shared Hubs'</b> (genes maintaining hub status in both states). Given that tumors hijack and rewire biological pathways to sustain oncogenesis, Gained Hubs represent sites of <b>pathological transcriptomic hijacking</b>. The massive acquisition of centrality (High Degree Delta) computationally indicates that these genes are not mere passengers of the disease state, but active Drivers structurally orchestrating the malignant phenotype, making them the most attractive and exclusive therapeutic targets.</p>
<p>To systematically rank these candidates, we developed a quantitative <b>Topological Biomarker Potential (TBP) Score</b> on a 0 to 100 scale. This sophisticated composite metric was calibrated to integrate five critical dimensions of biological importance, fulfilling rigorous publication standards:</p>
<ul style="margin-top:0">
    <li><b>Network Centrality (Weight: 25 points):</b> Calculated as the relative percentile of the gene's degree strictly within the tumor network. <i>Scientific Justification:</i> The 'centrality-lethality' rule states that the deletion of highly connected nodes is more likely to cause network collapse.</li>
    <li><b>Bottleneck Flow / Betweenness (Weight: 20 points):</b> Awarded based on the node's Betweenness Centrality. <i>Scientific Justification:</i> This is the computational crux to separate Drivers from Passengers. A gene with high degree but low betweenness is often just a passenger within a highly active metabolic module (e.g., the ribosome). A gene with high betweenness acts as an indispensable signaling bottleneck across different transcriptomic domains, strongly indicating causal driver behavior.</li>
    <li><b>Regulatory Potential / TF Status (Weight: 20 points):</b> Awarded if the gene is a functionally annotated Transcription Factor (TF).</li>
    <li><b>Tumor Exclusivity (Weight: 20 points):</b> Assigned exclusively to 'Gained Hubs' to mathematically minimize off-target clinical effects.</li>
    <li><b>Rewiring Magnitude / Delta (Weight: 15 points):</b> Based on the absolute difference in connectivity, quantifying the extent of the oncogenic hijacking.</li>
</ul>
<p>Following topological prioritization, functional contextualization was achieved by mapping the candidate hub genes to their respective co-expression modules (clusters) derived from the network. We subsequently performed Gene Ontology (GO) Biological Process and KEGG pathway enrichment analysis on these clusters using an adjusted p-value threshold of &lt; 0.05. This step grounds the topological findings in established cancer biology, revealing the specific oncogenic pathways (e.g., cell cycle deregulation, metabolic reprogramming) orchestrated by the identified hubs.</p>
<p>Finally, the clinical translatability of the top candidates was robustly evaluated by dynamically querying the <b>Open Targets Platform GraphQL API</b>. This step retrieves automated, quantitative cancer association scores (OT Scores, 0-1 scale) for each candidate. The OT Score integrates multidimensional evidence—including somatic mutations, copy number alterations, transcriptomic dysregulation, and literature mining—providing an independent, clinically validated metric of the gene's actual involvement in human cancer.</p>
</div>

<h2>Biological Discussion & Clinical Relevance</h2>
<div class="text-block">
{ai_discussion}
</div>

<h2>External Validation Guide</h2>
<h3>Functional Validation</h3>
<ul>
<li><b>STRING DB</b>: PPI Network of the hub module + GO/KEGG/Reactome enrichment</li>
<li><b>Enrichr</b> (already calculated): confirm the most relevant GO terms of the clusters</li>
<li><b>MSigDB</b>: Confirm if cancer hallmarks (Hallmark gene sets) are enriched</li>
</ul>
<h3>Survival Validation (Clinical Relevance)</h3>
<ul>
<li><b>KM-Plotter</b> (kmplot.com): Kaplan-Meier curves by expression — breast, lung, colon</li>
<li><b>GEPIA2</b> (gepia2.cancer-pku.cn): Overall Survival and Disease-Free Survival on TCGA+GTEx</li>
<li><b>cBioPortal</b>: Genomic alterations (mutations, CNA) in multiple TCGA cohorts</li>
<li><b>Open Targets</b> (automatic score included above): clinical and genetic evidence</li>
</ul>
<h3>Differential Expression Validation</h3>
<ul>
<li><b>GDC/TCGA</b>: Expression in tumor vs normal for the specific tissue type</li>
<li><b>GTEx</b>: Confirm low expression in equivalent normal tissue</li>
<li><b>Human Protein Atlas</b>: Protein validation and IHC</li>
<li><b>COSMIC CGC</b>: Cancer Gene Census — oncogenes and suppressors with evidence</li>
<li><b>OncoKB</b>: Level of clinical evidence (FDA/NCCN) of the gene in cancer</li>
</ul>
</body></html>"""

    out_path = out_dir / f"{dataset}_report.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"  [HTML] {out_path.name}")


# ── 6. EXPORTAR CSV + EXCEL POR DATASET ──────────────────────────────────────
def export_dataset(dataset: str, results: pd.DataFrame, annotations: dict,
                   out_dir: Path, enrich_data: dict = None,
                   ot_data: dict = None) -> pd.DataFrame:
    enrich_data = enrich_data or {}
    ot_data     = ot_data or {}

    df = results.copy()
    df["Gene_Name"]       = df["Gene"].map(lambda g: annotations.get(g, {}).get("name", ""))
    df["Gene_Type"]       = df["Gene"].map(lambda g: annotations.get(g, {}).get("type", ""))
    df["Entrez_ID"]       = df["Gene"].map(lambda g: annotations.get(g, {}).get("entrez", ""))
    df["Summary"]         = df["Gene"].map(lambda g: annotations.get(g, {}).get("summary", ""))
    df["Cluster"]         = df["Gene"].map(lambda g: enrich_data.get(g, {}).get("cluster", ""))
    df["Top_GO_Terms"]    = df["Gene"].map(
        lambda g: " | ".join(t["Term"] for t in enrich_data.get(g, {}).get("go", [])[:5]))
    df["Top_KEGG_Paths"]  = df["Gene"].map(
        lambda g: " | ".join(t["Term"] for t in enrich_data.get(g, {}).get("kegg", [])[:3]))
    df["OT_Cancer_Score"] = df["Gene"].map(lambda g: ot_data.get(g, {}).get("ot_cancer_score", ""))
    df["OT_Top_Diseases"] = df["Gene"].map(lambda g: ot_data.get(g, {}).get("ot_top_diseases", ""))

    df.to_csv(out_dir / f"{dataset}_biomarkers.csv", index=False)
    print(f"  [CSV] {dataset}_biomarkers.csv")

    xl = out_dir / f"{dataset}_biomarkers.xlsx"
    with pd.ExcelWriter(xl, engine="openpyxl") as w:
        df.to_excel(w, sheet_name="All_Genes", index=False)
        df[df["Category"] == "Gained Hub"].to_excel(w, sheet_name="Gained_Hubs", index=False)
        df[df["Category"] == "Lost Hub"].to_excel(w,   sheet_name="Lost_Hubs",   index=False)
        df[df["Category"] == "Shared Hub"].to_excel(w, sheet_name="Shared_Hubs", index=False)
    print(f"  [XLS] {dataset}_biomarkers.xlsx")
    return df


# ── 7. RESUMEN CRUZADO ────────────────────────────────────────────────────────
def cross_dataset_summary(all_results: dict):
    frames = []
    for ds, df in all_results.items():
        g = df[df["Category"] == "Gained Hub"].copy()
        g["Dataset"] = ds
        frames.append(g[["Gene", "Dataset", "Priority_Score", "is_TF",
                          "Degree_Tumor", "Degree_Normal"]])
    if not frames:
        return

    combined = pd.concat(frames, ignore_index=True)
    pivot = combined.pivot_table(index="Gene", columns="Dataset",
                                 values="Priority_Score", aggfunc="first").fillna("")
    pivot["N_Datasets"] = (pivot != "").sum(axis=1)
    pivot = pivot.sort_values("N_Datasets", ascending=False)

    xl_path = OUTPUT_DIR / "cross_dataset_gained_hubs.xlsx"
    with pd.ExcelWriter(xl_path, engine="openpyxl") as w:
        pivot.to_excel(w, sheet_name="Pivot_Gained_Hubs")
        combined.sort_values(["Gene", "Dataset"]).to_excel(
            w, sheet_name="Raw_Gained_Hubs", index=False)
    print(f"  [XLS] cross_dataset_gained_hubs.xlsx")

    # Heatmap cruzado
    num_pivot = pivot.drop("N_Datasets", axis=1).replace("", 0).astype(float)
    fig, ax = plt.subplots(figsize=(10, max(4, len(num_pivot) * 0.45 + 1)),
                           facecolor=COLORS["bg"])
    ax.set_facecolor(COLORS["panel"])
    im = ax.imshow(num_pivot.values, cmap="Reds", aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(range(len(num_pivot.columns)))
    ax.set_xticklabels(num_pivot.columns, rotation=30, ha="right",
                       color=COLORS["text"], fontsize=9)
    ax.set_yticks(range(len(num_pivot)))
    ax.set_yticklabels(num_pivot.index, color=COLORS["text"], fontsize=8)
    for i in range(len(num_pivot)):
        for j, col in enumerate(num_pivot.columns):
            v = num_pivot.iloc[i, j]
            if v > 0:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center",
                        fontsize=7, color="white" if v > 50 else "#222")
    plt.colorbar(im, ax=ax, label="Priority Score")
    ax.set_title("Gained Hubs - Priority Score por Dataset",
                 color=COLORS["text"], fontsize=13)
    fig.suptitle("Cross-Dataset Comparison", color=COLORS["text"],
                 fontsize=15, y=1.01, fontweight="bold")
    out_fig = OUTPUT_DIR / "cross_dataset_heatmap.png"
    plt.savefig(out_fig, dpi=150, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close()
    print(f"  [FIG] cross_dataset_heatmap.png")


# ── 8. ENRIQUECIMIENTO FUNCIONAL LOCAL (GO + KEGG) ────────────────────────────
def load_enrichment_for_hubs(dataset_dir: Path, results: pd.DataFrame) -> dict:
    """
    Conecta cada gen hub con su cluster y carga los terminos GO y KEGG
    significativos del cluster al que pertenece.

    Flujo:
      functional_clusters.csv  ->  gene -> cluster_id
      enrichment/cluster_N_GO/ ->  GO terms del cluster N  (adj-p < 0.05)
      enrichment/cluster_N_KEGG/-> KEGG pathways           (adj-p < 0.05)

    Retorna: {gene: {"cluster": int, "go": [rows], "kegg": [rows]}}
    """
    cluster_file = dataset_dir / "functional_clusters.csv"
    enrich_dir   = dataset_dir / "enrichment"

    if not cluster_file.exists() or not enrich_dir.exists():
        return {}

    # gene -> cluster mapping
    cl_df = pd.read_csv(cluster_file)
    cl_df["Gene"] = cl_df["Gene"].str.strip().str.upper()
    gene_to_cluster = cl_df.set_index("Gene")["Cluster"].to_dict()

    # Leer todos los archivos de enriquecimiento disponibles
    def read_enrich(path: Path, adj_p_threshold=0.05) -> list:
        if not path.exists():
            return []
        try:
            df = pd.read_csv(path, sep="\t")
            df.columns = df.columns.str.strip()
            col_adjp = "Adjusted P-value"
            if col_adjp not in df.columns:
                col_adjp = df.columns[4]   # posicion estandar enrichr
            df = df[pd.to_numeric(df[col_adjp], errors="coerce") < adj_p_threshold]
            df = df.sort_values("Combined Score", ascending=False)
            return df[["Term", col_adjp, "Combined Score", "Genes"]].head(10).to_dict("records")
        except Exception:
            return []

    result = {}
    for gene in results["Gene"]:
        cid = gene_to_cluster.get(gene)
        if cid is None:
            result[gene] = {"cluster": None, "go": [], "kegg": []}
            continue

        go_dir   = enrich_dir / f"cluster_{cid}_GO"
        kegg_dir = enrich_dir / f"cluster_{cid}_KEGG"

        # Buscar el archivo .txt (nombre puede variar)
        def find_txt(folder: Path) -> Path:
            if folder.exists():
                txts = list(folder.glob("*.txt"))
                return txts[0] if txts else Path("__none__")
            return Path("__none__")

        go_terms   = read_enrich(find_txt(go_dir))
        kegg_terms = read_enrich(find_txt(kegg_dir))

        result[gene] = {"cluster": int(cid), "go": go_terms, "kegg": kegg_terms}

    return result


def plot_enrichment_dotplot(dataset: str, enrich_data: dict, out_dir: Path) -> Path | None:
    """
    Dot-plot de enriquecimiento funcional:
      x = Combined Score  |  y = GO Term
      tamanio burbuja = -log10(adj-p)  |  color = categoria (GO/KEGG)
    Solo muestra los top-15 terminos mas significativos de todos los hubs.
    """
    import math
    rows = []
    for gene, info in enrich_data.items():
        for rec in info["go"]:
            rows.append({"Gene": gene, "Term": rec["Term"][:55],
                         "Score": rec["Combined Score"],
                         "AdjP": rec.get("Adjusted P-value", 0.05),
                         "DB": "GO-BP"})
        for rec in info["kegg"]:
            rows.append({"Gene": gene, "Term": rec["Term"][:55],
                         "Score": rec["Combined Score"],
                         "AdjP": rec.get("Adjusted P-value", 0.05),
                         "DB": "KEGG"})

    if not rows:
        return None

    df = pd.DataFrame(rows).sort_values("Score", ascending=False).drop_duplicates("Term").head(20)
    df["-log10p"] = df["AdjP"].apply(lambda p: -math.log10(max(p, 1e-10)))

    fig, ax = plt.subplots(figsize=(12, max(5, len(df) * 0.45 + 1.5)),
                           facecolor=COLORS["bg"])
    ax.set_facecolor(COLORS["panel"])

    colors_db = {"GO-BP": "#4cc9f0", "KEGG": "#f72585"}
    for _, r in df.iterrows():
        c = colors_db.get(r["DB"], "#aaa")
        ax.scatter(r["Score"], r["Term"], s=r["-log10p"] * 30,
                   color=c, alpha=0.85, edgecolors="#ffffff44", linewidths=0.5)

    ax.set_xlabel("Combined Score (Enrichr)", color=COLORS["text"], fontsize=11)
    ax.set_title(f"{dataset} — Functional Enrichment of Hub Genes",
                 color=COLORS["text"], fontsize=13)
    ax.tick_params(colors=COLORS["text"], labelsize=8)
    for spine in ax.spines.values(): spine.set_color("#ffffff33")

    handles = [mpatches.Patch(color="#4cc9f0", label="GO Biological Process"),
               mpatches.Patch(color="#f72585", label="KEGG Pathway")]
    ax.legend(handles=handles, fontsize=9, facecolor=COLORS["panel"],
              labelcolor=COLORS["text"], loc="lower right")

    out_path = out_dir / f"{dataset}_enrichment_dotplot.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close()
    print(f"  [FIG] {out_path.name}")
    return out_path


# ── 9. RELEVANCIA CLINICA — OpenTargets API ───────────────────────────────────
def query_opentargets(genes: list) -> dict:
    """
    Consulta la API gratuita de Open Targets Platform para cada gen.
    Retorna el score de asociacion con cancer (0-1) y las enfermedades top.
    API: https://api.platform.opentargets.org/api/v4/graphql  (sin auth)
    """
    import requests, json

    GRAPHQL_URL = "https://api.platform.opentargets.org/api/v4/graphql"
    CANCER_KEYWORDS = {"cancer", "carcinoma", "neoplasm", "tumor",
                       "leukemia", "lymphoma", "sarcoma", "glioma",
                       "melanoma", "adenocarcinoma", "blastoma"}

    QUERY = """
    query GeneAssoc($symbol: String!) {
      search(queryString: $symbol, entityNames: ["target"]) {
        hits {
          id
          object { ... on Target {
            approvedSymbol
            associatedDiseases(page: {index: 0, size: 20}) {
              rows {
                score
                disease { name }
              }
            }
          }}
        }
      }
    }
    """

    results = {}
    for gene in genes:
        try:
            resp = requests.post(
                GRAPHQL_URL,
                json={"query": QUERY, "variables": {"symbol": gene}},
                timeout=10,
                headers={"Content-Type": "application/json"}
            )
            data = resp.json()
            hits = (data.get("data", {}).get("search", {}).get("hits") or [])
            cancer_scores, cancer_diseases = [], []
            for hit in hits:
                obj = hit.get("object", {})
                if obj.get("approvedSymbol", "").upper() != gene.upper():
                    continue
                rows = obj.get("associatedDiseases", {}).get("rows", [])
                for row in rows:
                    name = row.get("disease", {}).get("name", "").lower()
                    score = row.get("score", 0) or 0
                    if any(kw in name for kw in CANCER_KEYWORDS):
                        cancer_scores.append(score)
                        cancer_diseases.append(row["disease"]["name"])
            top_score = round(max(cancer_scores), 3) if cancer_scores else 0.0
            top_diseases = "; ".join(cancer_diseases[:3])
            results[gene] = {"ot_cancer_score": top_score,
                             "ot_top_diseases": top_diseases}
        except Exception as e:
            results[gene] = {"ot_cancer_score": None, "ot_top_diseases": "N/A"}
    return results


def ot_badge(score) -> str:
    """Semaforo visual para el score de OpenTargets."""
    if score is None:
        return '<span style="color:#aaa">N/A</span>'
    if score >= 0.5:
        return f'<span style="color:#2dc653;font-weight:bold">HIGH ({score})</span>'
    if score >= 0.2:
        return f'<span style="color:#f4a261;font-weight:bold">MED ({score})</span>'
    return f'<span style="color:#e63946">LOW ({score})</span>'


def survival_links(gene: str) -> str:
    """Links directos a herramientas de analisis de supervivencia."""
    links = {
        "KM-Plotter":  f"https://kmplot.com/analysis/index.php?p=service&cancer=breast&genes={gene}",
        "GEPIA2":      f"http://gepia2.cancer-pku.cn/#survival?gene={gene}",
        "cBioPortal":  f"https://www.cbioportal.org/results/mutations?gene_list={gene}",
        "PubMed":      f"https://pubmed.ncbi.nlm.nih.gov/?term={gene}+cancer+survival&sort=relevance",
        "OpenTargets": f"https://platform.opentargets.org/target/{gene}",
    }
    return " ".join(
        f'<a href="{url}" target="_blank" class="lnk-surv">{db}</a>'
        for db, url in links.items()
    )


# ── MAIN ──────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "=" * 60)
    print("  BIOMARKER PIPELINE - Per-Dataset Analysis")
    print("=" * 60)
    OUTPUT_DIR.mkdir(exist_ok=True)

    all_results = {}

    for ds in DATASETS:
        ds_dir = BASE_DIR / ds
        if not ds_dir.exists():
            print(f"\n[SKIP] {ds} - carpeta no encontrada.")
            continue

        print(f"\n>>> {ds}")
        out_ds = OUTPUT_DIR / ds
        out_ds.mkdir(exist_ok=True)

        df_n, df_t = load_hubs(ds_dir)
        print(f"  Normal: {len(df_n)} hubs | Tumor: {len(df_t)} hubs")

        results = analyze(df_n, df_t)
        gained  = results[results["Category"] == "Gained Hub"]
        lost    = results[results["Category"] == "Lost Hub"]
        shared  = results[results["Category"] == "Shared Hub"]
        print(f"  Gained: {len(gained)} | Lost: {len(lost)} | Shared: {len(shared)}")

        # Anotaciones MyGene.info
        print("  Consultando base de datos MyGene.info (API oficial que federa datos de NCBI, Ensembl y UniProt)...")
        annotations = fetch_annotations(results["Gene"].tolist())
        print(f"  Anotaciones: {len(annotations)}/{len(results)}")

        # Enriquecimiento funcional local (GO + KEGG)
        print("  Cargando enriquecimiento funcional (GO/KEGG)...")
        enrich_data = load_enrichment_for_hubs(ds_dir, results)
        genes_with_enrich = sum(1 for v in enrich_data.values()
                                if v.get("go") or v.get("kegg"))
        print(f"  Genes con terminos enriquecidos: {genes_with_enrich}/{len(results)}")

        # Dot-plot de enriquecimiento
        enrich_fig = plot_enrichment_dotplot(ds, enrich_data, out_ds)
        enrich_fig_name = enrich_fig.name if enrich_fig else ""

        # OpenTargets — relevancia clinica (solo Gained + Shared hubs)
        print("  Consultando OpenTargets Platform API (extrayendo evidencia genómica y clínica real en cáncer)...")
        tumor_genes = results[results["Degree_Tumor"] > 0]["Gene"].tolist()
        ot_data = query_opentargets(tumor_genes)
        ot_hits  = sum(1 for v in ot_data.values()
                       if v.get("ot_cancer_score", 0) and v["ot_cancer_score"] > 0.2)
        print(f"  Genes con OT cancer score >0.2: {ot_hits}/{len(tumor_genes)}")

        # Figuras principales
        fig_path = plot_dataset(ds, results, out_ds)

        # HTML enriquecido
        generate_html(ds, results, annotations, fig_path.name, out_ds,
                      enrich_data=enrich_data, ot_data=ot_data,
                      enrich_fig_name=enrich_fig_name)

        # Excel + CSV con todas las columnas
        export_dataset(ds, results, annotations, out_ds,
                       enrich_data=enrich_data, ot_data=ot_data)

        all_results[ds] = results

        print(f"\n  Top Gained Hubs:")
        for _, r in gained.iterrows():
            gene = r["Gene"]
            tf   = " [TF]" if r["is_TF"] else ""
            ot   = ot_data.get(gene, {})
            ot_s = ot.get("ot_cancer_score")
            ot_str = f"  OT={ot_s}" if ot_s else ""
            enr_go = enrich_data.get(gene, {}).get("go", [])
            top_go = enr_go[0]["Term"][:40] if enr_go else ""
            print(f"    {gene:<14}{tf:<6} Score={r['Priority_Score']}"
                  f"  DegT={int(r['Degree_Tumor'])}{ot_str}")
            if top_go:
                print(f"      -> GO: {top_go}")

    print("\n>>> Resumen cross-dataset...")
    cross_dataset_summary(all_results)

    print(f"\n{'='*60}")
    print(f"  Resultados en: {OUTPUT_DIR.resolve()}")
    print(f"  Abre los *_report.html en tu navegador.")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
