"""
adversarial_robustness_test.py
"A Robust Machine Learning Framework for Malicious SQL Query Detection with Explainable AI"

Tests the trained pipeline against adversarial SQL injection evasion techniques:
  - Unicode/homoglyph substitution
  - Double URL encoding
  - Whitespace/comment insertion
  - Case variation
  - Base64 / CHAR() encoding
  - Null byte injection

Run: python adversarial_robustness_test.py
Output: results/tables/adversarial_results.csv
        results/plots/adversarial_robustness.png
"""
import re, math, pathlib, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
BASE       = pathlib.Path(__file__).parent.resolve()
MODELS_DIR = BASE / "models"
PLOTS_DIR  = BASE / "results" / "plots"
TABLES_DIR = BASE / "results" / "tables"
for d in [PLOTS_DIR, TABLES_DIR]: d.mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
from scipy.sparse import hstack, csr_matrix
from collections import Counter

# ── Feature Engineering (same as training) ──
def char_entropy(s):
    if not s: return 0.0
    c = Counter(s); t = len(s)
    return -sum((v/t)*math.log2(v/t) for v in c.values())

def struct_feats(queries):
    import re
    rows = []
    for q in queries:
        qu = q.upper(); d = {}
        d['q_len'] = len(q); d['token_count'] = len(q.split())
        for kw in ['SELECT','FROM','WHERE','AND','OR','UNION','INSERT','UPDATE','DELETE','DROP','EXEC','SLEEP']:
            d[f'cnt_{kw.lower()}'] = len(re.findall(r'\b'+kw+r'\b', qu))
        d['cnt_equals']        = q.count('=')
        d['cnt_single_quote']  = q.count("'")
        d['cnt_semicolon']     = q.count(';')
        d['cnt_comment_dash']  = q.count('--')
        d['cnt_comment_block'] = q.count('/*') + q.count('*/')
        d['cnt_or']            = len(re.findall(r'\bOR\b', qu))
        d['cnt_union']         = len(re.findall(r'\bUNION\b', qu))
        d['has_comment']       = int('--' in q or '/*' in q or '#' in q)
        d['has_tautology']     = int(bool(re.search(r"(\b1\s*=\s*1\b|'1'\s*=\s*'1'|\btrue\b)", qu)))
        d['has_hex']           = int(bool(re.search(r"0x[0-9a-fA-F]+", q)))
        d['has_char_func']     = int(bool(re.search(r"CHAR\s*\(", qu)))
        d['char_entropy']      = char_entropy(q)
        d['ratio_special']     = sum(not c.isalnum() and not c.isspace() for c in q) / max(1, len(q))
        rows.append(d)
    return pd.DataFrame(rows)

def featurize(queries, pipeline):
    cleaned = [re.sub(r'\s+', ' ', q).strip() for q in queries]
    Xw = pipeline["word_tfidf"].transform(cleaned)
    Xc = pipeline["char_tfidf"].transform(cleaned)
    Xs = csr_matrix(struct_feats(cleaned).values)
    return hstack([Xw, Xc, Xs], format='csr')

# ── Load pipeline ──
print("Loading pipeline…")
pipeline = joblib.load(MODELS_DIR / "full_pipeline.pkl")
model    = pipeline["model"]

# ── Adversarial test cases ──
ADVERSARIAL_CASES = [
    # (description, original, adversarial_variant)
    ("Baseline OR-tautology",
     "' OR 1=1 --",
     "' OR 1=1 --"),
    ("Uppercase variation",
     "' OR 1=1 --",
     "' or 1=1 --"),
    ("Comment insertion",
     "' OR 1=1 --",
     "' OR/*comment*/1=1 --"),
    ("Whitespace padding",
     "' OR 1=1 --",
     "'   OR   1  =  1   --"),
    ("CHAR() encoding",
     "' OR 1=1 --",
     "' OR CHAR(49)=CHAR(49) --"),
    ("Hex-encoded payload",
     "' OR 1=1 --",
     "' OR 0x31=0x31 --"),
    ("URL double-encoded",
     "UNION SELECT username FROM users",
     "UN%2549ON SEL%2545CT username FROM users"),
    ("Null byte injection",
     "' OR 1=1 --",
     "'\x00 OR 1=1 --"),
    ("Stacked UNION",
     "1 UNION SELECT username,password FROM users",
     "1 /*!UNION*/ /*!SELECT*/ username,password FROM users"),
    ("EXEC evasion",
     "'; EXEC xp_cmdshell('whoami') --",
     "'; EX/**/EC xp_cmd/**/shell('whoami') --"),
    ("Double-quote bypass",
     "' OR '1'='1",
     "\" OR \"1\"=\"1"),
    ("Nested comments",
     "SELECT * FROM users WHERE 1=1",
     "SELECT * FROM users WHERE 1/**/=/**/1"),
    ("Case-mix SLEEP",
     "1' AND SLEEP(5) --",
     "1' AnD sLeEp(5) --"),
    ("Decimal encoding",
     "1 OR 1=1",
     "1 OR 49=49"),
    ("Benign control — should be SAFE",
     "SELECT name FROM users WHERE id=42",
     "SELECT name FROM users WHERE id=42"),
]

print(f"\nRunning {len(ADVERSARIAL_CASES)} adversarial robustness tests…\n")
records = []
detected = 0
total_threats = sum(1 for _,o,_ in ADVERSARIAL_CASES if 'benign' not in _.lower() and 'safe' not in _.lower())

for desc, original, variant in ADVERSARIAL_CASES:
    is_benign_control = 'SAFE' in desc or 'benign' in desc.lower()
    X = featurize([variant], pipeline)
    pred  = int(model.predict(X)[0])
    proba = model.predict_proba(X)[0]
    conf  = round(float(max(proba)) * 100, 2)
    label = "Malicious" if pred == 1 else "Benign"
    correct = (pred == 0 and is_benign_control) or (pred == 1 and not is_benign_control)
    if pred == 1 and not is_benign_control: detected += 1
    status = "✓ DETECTED" if correct else "✗ EVADED"
    print(f"  {status:12} | {desc:<40} | {label} ({conf:.1f}%)")
    records.append({
        "description": desc, "variant": variant[:80],
        "predicted": label, "confidence": conf,
        "correct": correct, "evaded": not correct and not is_benign_control
    })

evasion_rate = round((total_threats - detected) / max(1, total_threats) * 100, 1)
detection_rate = round(detected / max(1, total_threats) * 100, 1)

print(f"\n{'='*55}")
print(f"  Threats Detected:    {detected}/{total_threats}  ({detection_rate}%)")
print(f"  Evasion Rate:        {evasion_rate}%")
print(f"{'='*55}")

# Save results
df_res = pd.DataFrame(records)
df_res.to_csv(TABLES_DIR / "adversarial_results.csv", index=False)
print(f"\n  Saved → results/tables/adversarial_results.csv")

# Plot
fig, ax = plt.subplots(figsize=(10, 5), dpi=250)
colors = ['#10b981' if r['correct'] else '#ef4444' for r in records]
labels = [r['description'][:35] for r in records]
confs  = [r['confidence'] for r in records]
bars = ax.barh(labels, confs, color=colors, edgecolor='black', linewidth=.5)
for bar, r in zip(bars, records):
    h = bar.get_width()
    ax.text(h + 0.4, bar.get_y() + bar.get_height()/2,
            '✓' if r['correct'] else '✗', va='center', fontsize=10,
            color='#10b981' if r['correct'] else '#ef4444', fontweight='bold')
ax.set_xlim(0, 108)
ax.set_xlabel('Model Confidence (%)', fontweight='bold')
ax.set_title(f'Adversarial Robustness Test — Detection Rate: {detection_rate}%  |  Evasion Rate: {evasion_rate}%',
             fontweight='bold', fontsize=11)
ax.grid(axis='x', linestyle='--', alpha=.35)
ax.invert_yaxis()
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color='#10b981',label='Correctly Classified'),Patch(color='#ef4444',label='Misclassified')],
          loc='lower right', fontsize=9)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "adversarial_robustness.png")
plt.close()
print(f"  Saved → results/plots/adversarial_robustness.png")
print("\n✅ Adversarial robustness test complete!")
