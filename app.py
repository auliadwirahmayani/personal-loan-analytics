
# ===== Source notebook cell 4 =====
import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gradio as gr

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, balanced_accuracy_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve, average_precision_score
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler

RANDOM_STATE = 42
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bank_personal_loan_data.csv")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        "Dataset bank_personal_loan_data.csv belum ditemukan di folder aplikasi."
    )

df = pd.read_csv(DATA_PATH)

print(f"Ukuran dataset: {df.shape[0]:,} baris × {df.shape[1]} kolom")
# Output display notebook dihilangkan pada aplikasi web.
print("\nInformasi tipe data:")
# Output display notebook dihilangkan pada aplikasi web.
print("\nJumlah missing value:", int(df.isna().sum().sum()))


# ===== Source notebook cell 6 =====
TARGET = "Personal Loan"

FEATURES = [
    "Age", "Income", "Family", "CCAvg", "Education", "Mortgage",
    "Securities Account", "CD Account", "Online", "CreditCard"
]

missing_columns = [col for col in FEATURES + [TARGET] if col not in df.columns]
if missing_columns:
    raise ValueError(f"Kolom berikut tidak ditemukan: {missing_columns}")

X = df[FEATURES].copy()
y = df[TARGET].astype(int).copy()

numeric_features = ["Age", "Income", "Family", "CCAvg", "Mortgage"]
categorical_features = ["Education"]
binary_features = ["Securities Account", "CD Account", "Online", "CreditCard"]

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

binary_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features),
    ("bin", binary_transformer, binary_features)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

print("Jumlah data latih :", len(X_train))
print("Jumlah data uji   :", len(X_test))
print("\nDistribusi target data latih sebelum oversampling:")
# Output display notebook dihilangkan pada aplikasi web.
print("\nDistribusi target data uji (tetap asli):")
# Output display notebook dihilangkan pada aplikasi web.


# ===== Source notebook cell 8 =====
model_definitions = {
    "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
    "KNN": KNeighborsClassifier(n_neighbors=7, weights="distance"),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
}

models = {}
results = []
predictions = {}
probabilities = {}

for model_name, estimator in model_definitions.items():
    pipeline = ImbPipeline(steps=[
        ("preprocessor", preprocessor),
        ("sampler", RandomOverSampler(random_state=RANDOM_STATE)),
        ("model", estimator)
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    models[model_name] = pipeline
    predictions[model_name] = y_pred
    probabilities[model_name] = y_prob

    results.append({
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Balanced Accuracy": balanced_accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-Score": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_prob)
    })

results_df = pd.DataFrame(results).sort_values(
    by=["F1-Score", "ROC-AUC"], ascending=False
).reset_index(drop=True)

best_model_name = results_df.loc[0, "Model"]
best_model = models[best_model_name]

print(f"Model terbaik berdasarkan F1-score: {best_model_name}")
# Tabel metrik ditampilkan melalui komponen Gradio pada dashboard.


# ===== Source notebook cell 10 =====
best_predictions = predictions[best_model_name]
best_probabilities = probabilities[best_model_name]
cm = confusion_matrix(y_test, best_predictions)

print("Classification Report —", best_model_name)
print(classification_report(
    y_test, best_predictions,
    target_names=["Tidak menerima", "Menerima"],
    zero_division=0
))

fig, ax = plt.subplots(figsize=(5, 4))
im = ax.imshow(cm, cmap="Purples")
ax.set_title(f"Confusion Matrix — {best_model_name}")
ax.set_xlabel("Prediksi Model")
ax.set_ylabel("Kondisi Sebenarnya")
ax.set_xticks([0, 1], ["Tidak menerima", "Menerima"])
ax.set_yticks([0, 1], ["Tidak menerima", "Menerima"])
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha="center", va="center", color="#494253", fontsize=12)
fig.colorbar(im, ax=ax)
plt.tight_layout()
plt.show()


# ===== Source notebook cell 12 =====
perm = permutation_importance(
    best_model,
    X_test,
    y_test,
    scoring="f1",
    n_repeats=10,
    random_state=RANDOM_STATE,
    n_jobs=1
)

importance_df = pd.DataFrame({
    "Fitur": FEATURES,
    "Importance": perm.importances_mean,
    "Std": perm.importances_std
}).sort_values("Importance", ascending=False).reset_index(drop=True)

# Output display notebook dihilangkan pada aplikasi web.

fig, ax = plt.subplots(figsize=(9, 5))

plot_data = importance_df.sort_values(
    "Importance", ascending=True
)

ax.barh(
    plot_data["Fitur"],
    plot_data["Importance"],
    xerr=plot_data["Std"],
    color="#A895CC",
    edgecolor="#8270A8",
    capsize=4
)

ax.set_title(
    f"Pengaruh Fitur terhadap Prediksi - {best_model_name}",
    fontsize=13,
    pad=15
)
ax.set_xlabel("Nilai Permutation Importance")
ax.set_ylabel("Fitur")

ax.set_facecolor("#F7F3ED")
fig.patch.set_facecolor("#F7F3ED")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
fig_importance = fig
plt.show()


# ===== Source notebook cell 14 =====
EDUCATION_LABELS = {
    1: "Sarjana (Undergraduate)",
    2: "Pascasarjana (Graduate)",
    3: "Lanjutan/Profesional (Advanced)"
}

def predict_one(age, income, family, ccavg, education, mortgage,
                securities, cd_account, online, credit_card):
    row = pd.DataFrame([{
        "Age": age,
        "Income": income,
        "Family": family,
        "CCAvg": ccavg,
        "Education": education,
        "Mortgage": mortgage,
        "Securities Account": securities,
        "CD Account": cd_account,
        "Online": online,
        "CreditCard": credit_card
    }], columns=FEATURES)

    score = float(best_model.predict_proba(row)[0, 1])
    prediction = int(score >= 0.5)
    label = "Diprediksi menerima tawaran Personal Loan" if prediction == 1 else "Diprediksi tidak menerima tawaran Personal Loan"

    return label, f"{score:.1%}"

def predict_csv(file):
    if file is None:
        raise gr.Error("Silakan unggah file CSV terlebih dahulu.")

    uploaded = pd.read_csv(file)
    missing = [col for col in FEATURES if col not in uploaded.columns]
    if missing:
        raise gr.Error("Kolom wajib belum tersedia: " + ", ".join(missing))

    input_data = uploaded[FEATURES].copy()
    pred = best_model.predict(input_data)
    score = best_model.predict_proba(input_data)[:, 1]

    output = uploaded.copy()
    output["Skor Model"] = score
    output["Hasil Prediksi"] = np.where(
        pred == 1, "Menerima Personal Loan", "Tidak Menerima Personal Loan"
    )
    output_path = os.path.join(os.getcwd(), "hasil_prediksi_personal_loan.csv")
    output.to_csv(output_path, index=False)
    return output.head(20), output_path


# ===== Source notebook cell 16 =====
# ============================================================
# PERSONAL LOAN ANALYTICS — CLIENT-READY DASHBOARD
# Palette: warm ivory, charcoal, sage, muted plum, dusty rose
# ============================================================

PALETTE = {
    "bg": "#F5F3EE",          # warm ivory
    "surface": "#FFFFFF",    # white
    "ink": "#343A40",        # charcoal
    "muted": "#73777B",      # grey
    "line": "#E5E1D9",       # warm border
    "sage": "#829487",       # muted sage
    "sage_light": "#DCE5DE",
    "plum": "#887C91",       # muted mauve, not bright purple
    "plum_light": "#E7E1E9",
    "rose": "#C58F88",       # dusty rose
    "sand": "#D8C9AE",
    "slate": "#8B9AA5"
}

CUSTOM_CSS = f"""
:root {{
    --body-background-fill: {PALETTE['bg']};
    --background-fill-primary: {PALETTE['surface']};
    --background-fill-secondary: {PALETTE['bg']};
    --border-color-primary: {PALETTE['line']};
    --body-text-color: {PALETTE['ink']};
    --color-accent: {PALETTE['sage']};
}}
.gradio-container {{
    background: {PALETTE['bg']} !important;
    color: {PALETTE['ink']} !important;
    max-width: 1440px !important;
}}
.gradio-container .block {{
    border: 1px solid {PALETTE['line']} !important;
    border-radius: 12px !important;
    box-shadow: 0 2px 8px rgba(52,58,64,0.035) !important;
}}
.gradio-container button.primary {{
    background: {PALETTE['sage']} !important;
    border-color: {PALETTE['sage']} !important;
    color: white !important;
}}
.gradio-container button.primary:hover {{
    background: #6F8174 !important;
}}
.gradio-container .tab-nav button.selected {{
    color: {PALETTE['ink']} !important;
    border-color: {PALETTE['sage']} !important;
}}
"""

def polish_axis(fig, ax, title=None):
    fig.patch.set_facecolor(PALETTE["surface"])
    ax.set_facecolor(PALETTE["surface"])
    if title:
        ax.set_title(title, fontsize=12, fontweight="semibold",
                     color=PALETTE["ink"], loc="left", pad=14)
    ax.tick_params(colors=PALETTE["muted"], labelsize=9)
    ax.xaxis.label.set_color(PALETTE["muted"])
    ax.yaxis.label.set_color(PALETTE["muted"])
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color(PALETTE["line"])
    fig.tight_layout()
    return fig

def metric_fmt(value):
    return f"{value:.1%}"

# ----- Data profile -----
target_counts = df[TARGET].value_counts().sort_index()
positive_rate = float((y == 1).mean())
negative_rate = float((y == 0).mean())

fig_target, ax = plt.subplots(figsize=(5.5, 4))
ax.pie(
    [int(target_counts.get(0, 0)), int(target_counts.get(1, 0))],
    labels=["Tidak menerima", "Menerima"],
    autopct="%1.1f%%",
    startangle=90,
    colors=[PALETTE["sage_light"], PALETTE["rose"]],
    textprops={"color": PALETTE["ink"], "fontsize": 9},
    wedgeprops={"width": 0.42, "edgecolor": "white", "linewidth": 2}
)
polish_axis(fig_target, ax, "Komposisi target Personal Loan")

# ----- Comparison metrics -----
metric_names = [
    "Accuracy", "Balanced Accuracy", "Precision",
    "Recall", "F1-Score", "ROC-AUC"
]
model_names = results_df["Model"].tolist()
model_colors = [PALETTE["sage"], PALETTE["plum"], PALETTE["rose"]]

fig_comparison, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(metric_names))
width = 0.23
for i, model_name in enumerate(model_names):
    row = results_df.loc[results_df["Model"] == model_name].iloc[0]
    vals = [float(row[m]) for m in metric_names]
    ax.bar(
        x + (i - 1) * width, vals, width,
        label=model_name, color=model_colors[i % len(model_colors)],
        edgecolor="white", linewidth=0.7
    )
ax.set_xticks(x)
ax.set_xticklabels(metric_names, rotation=12, ha="right")
ax.set_ylim(0, 1.08)
ax.set_ylabel("Skor")
ax.grid(axis="y", color=PALETTE["line"], linewidth=0.7)
ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=3, loc="upper center",
          bbox_to_anchor=(0.5, -0.20), fontsize=9)
polish_axis(fig_comparison, ax, "Perbandingan kinerja pada data uji")

# ----- Best model confusion matrix -----
best_predictions = predictions[best_model_name]
best_probabilities = probabilities[best_model_name]
cm = confusion_matrix(y_test, best_predictions)
tn, fp, fn, tp = cm.ravel()

fig_cm, ax = plt.subplots(figsize=(5.7, 4.6))
ax.imshow(cm, cmap="Greens", alpha=0.72)
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["Tidak menerima", "Menerima"])
ax.set_yticklabels(["Tidak menerima", "Menerima"])
ax.set_xlabel("Prediksi model")
ax.set_ylabel("Aktual")
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                color=PALETTE["ink"], fontsize=13, fontweight="bold")
polish_axis(fig_cm, ax, f"Confusion matrix — {best_model_name}")

# ----- ROC curve -----
fig_roc, ax = plt.subplots(figsize=(6.0, 4.7))
for i, name in enumerate(model_names):
    fpr, tpr, _ = roc_curve(y_test, probabilities[name])
    auc_value = roc_auc_score(y_test, probabilities[name])
    ax.plot(fpr, tpr, linewidth=2.1, color=model_colors[i],
            label=f"{name} · AUC {auc_value:.3f}")
ax.plot([0, 1], [0, 1], linestyle="--", color="#B7B4AE", linewidth=1)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend(frameon=False, fontsize=8, loc="lower right")
ax.grid(color=PALETTE["line"], linewidth=0.6)
ax.set_axisbelow(True)
polish_axis(fig_roc, ax, "ROC curve — seluruh model")

# ----- Precision-recall curve -----
fig_pr, ax = plt.subplots(figsize=(6.0, 4.7))
for i, name in enumerate(model_names):
    p_curve, r_curve, _ = precision_recall_curve(y_test, probabilities[name])
    ap = average_precision_score(y_test, probabilities[name])
    ax.plot(r_curve, p_curve, linewidth=2.1, color=model_colors[i],
            label=f"{name} · AP {ap:.3f}")
ax.axhline(positive_rate, linestyle="--", color="#A8A39A",
           linewidth=1, label=f"Baseline {positive_rate:.1%}")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.legend(frameon=False, fontsize=8, loc="lower left")
ax.grid(color=PALETTE["line"], linewidth=0.6)
ax.set_axisbelow(True)
polish_axis(fig_pr, ax, "Precision–Recall curve — seluruh model")

# ----- Tables and analytical commentary -----
metrics_table = results_df.copy()
for col in metric_names:
    metrics_table[col] = metrics_table[col].apply(lambda v: f"{v:.2%}")

report_dict = classification_report(
    y_test, best_predictions,
    target_names=["Tidak menerima", "Menerima"],
    output_dict=True, zero_division=0
)
classification_df = (
    pd.DataFrame(report_dict).transpose()
    .reset_index().rename(columns={"index": "Kategori"})
)

ranked_models = results_df.sort_values(
    ["F1-Score", "ROC-AUC"], ascending=False
).reset_index(drop=True)
best_row = ranked_models.iloc[0]
highest_recall = results_df.loc[results_df["Recall"].idxmax()]
highest_precision = results_df.loc[results_df["Precision"].idxmax()]
top_features = importance_df.sort_values(
    "Importance", ascending=False
).head(3)

best_ap = average_precision_score(y_test, best_probabilities)
best_auc = roc_auc_score(y_test, best_probabilities)
baseline_ap = positive_rate

insight_text = f"""
### Ringkasan interpretasi hasil

**Model dengan F1-score tertinggi adalah {best_model_name}.**  
Model ini memperoleh F1-score **{best_row['F1-Score']:.1%}**, precision
**{best_row['Precision']:.1%}**, recall **{best_row['Recall']:.1%}**,
dan ROC-AUC **{best_row['ROC-AUC']:.1%}** pada data uji.

- **Keseimbangan prediksi:** F1-score merangkum keseimbangan precision dan recall.
  Nilainya perlu dibaca bersama kedua metrik tersebut, bukan berdiri sendiri.
- **Recall tertinggi:** {highest_recall['Model']} ({highest_recall['Recall']:.1%}).
  Ini menunjukkan model tersebut menangkap proporsi penerima tawaran yang lebih besar.
- **Precision tertinggi:** {highest_precision['Model']} ({highest_precision['Precision']:.1%}).
  Ini menunjukkan proporsi prediksi positif yang benar lebih tinggi pada model tersebut.
- **Kelas target tidak seimbang:** proporsi nasabah yang menerima tawaran pada data uji
  adalah **{positive_rate:.1%}**. Karena itu, accuracy saja tidak cukup untuk menilai model.
- **Precision–Recall:** Average Precision model terbaik adalah **{best_ap:.3f}**,
  dibandingkan baseline prevalensi kelas positif sebesar **{baseline_ap:.3f}**.

### Pembacaan confusion matrix model terbaik

Model mengklasifikasikan **{tp:,}** nasabah penerima dengan benar (true positive)
dan **{tn:,}** nasabah bukan penerima dengan benar (true negative).
Terdapat **{fp:,}** false positive dan **{fn:,}** false negative.
False negative berarti nasabah yang sebenarnya menerima tawaran tetapi tidak terdeteksi
oleh model; false positive berarti model memprediksi menerima padahal label aktualnya tidak.

### Fitur dengan kontribusi prediktif tertinggi

Fitur teratas berdasarkan permutation importance adalah:
{chr(10).join([f"- **{r['Fitur']}** (importance {r['Importance']:.4f})" for _, r in top_features.iterrows()])}

Permutation importance mengukur perubahan kinerja model ketika suatu fitur diacak.
Nilai ini menggambarkan kontribusi prediktif pada model dan data uji, bukan hubungan sebab-akibat.
"""

# ----- Build Gradio dashboard -----
with gr.Blocks(
    theme=gr.themes.Soft(
        primary_hue="stone",
        secondary_hue="green",
        neutral_hue="slate"
    ),
    css=CUSTOM_CSS,
    title="Personal Loan Analytics"
) as demo:

    gr.Markdown("""
    # Personal Loan Analytics
    **Customer response modelling & decision support**

    Dashboard untuk memahami karakteristik data, membandingkan model,
    membaca faktor prediktif, dan menjalankan simulasi.
    """)

    with gr.Tabs():

        # TAB 1 — DATA PROFILE
        with gr.Tab("Profil Data"):
            gr.Markdown("### Dataset overview")
            with gr.Row():
                gr.Number(value=len(df), label="Total records", interactive=False)
                gr.Number(value=len(df.columns), label="Kolom dataset", interactive=False)
                gr.Number(value=int(df.isna().sum().sum()), label="Missing values", interactive=False)
                gr.Number(value=len(FEATURES), label="Fitur model", interactive=False)
            with gr.Row():
                gr.Plot(value=fig_target)
                gr.Dataframe(
                    value=pd.DataFrame({
                        "Status": ["Tidak menerima", "Menerima"],
                        "Jumlah": [int(target_counts.get(0, 0)), int(target_counts.get(1, 0))],
                        "Proporsi": [f"{negative_rate:.1%}", f"{positive_rate:.1%}"]
                    }),
                    label="Distribusi target",
                    interactive=False
                )
            gr.Markdown(
                "**Fitur yang digunakan:** Age, Income, Family, CCAvg, Education, "
                "Mortgage, Securities Account, CD Account, Online, dan CreditCard."
            )
            gr.Markdown(
                "**Catatan data:** model menggunakan 10 fitur. ID, ZIP Code, dan "
                "Experience tidak dimasukkan ke model utama sesuai keputusan preprocessing."
            )

        # TAB 2 — MODEL PERFORMANCE
        with gr.Tab("Kinerja Model"):
            gr.Markdown("### Model performance")
            gr.Markdown(
                f"## Model terpilih: {best_model_name}\n"
                "Kriteria pemilihan: F1-score tertinggi, dengan ROC-AUC sebagai metrik pendukung."
            )
            with gr.Row():
                gr.Number(value=float(best_row["Accuracy"]), label="Accuracy", precision=3, interactive=False)
                gr.Number(value=float(best_row["Balanced Accuracy"]), label="Balanced accuracy", precision=3, interactive=False)
                gr.Number(value=float(best_row["Precision"]), label="Precision", precision=3, interactive=False)
                gr.Number(value=float(best_row["Recall"]), label="Recall", precision=3, interactive=False)
                gr.Number(value=float(best_row["F1-Score"]), label="F1-score", precision=3, interactive=False)
                gr.Number(value=float(best_row["ROC-AUC"]), label="ROC-AUC", precision=3, interactive=False)

            gr.Markdown("### Perbandingan algoritma")
            gr.Plot(value=fig_comparison)
            gr.Dataframe(value=metrics_table, label="Tabel metrik pada data uji", interactive=False)

            gr.Markdown("### Evaluasi model terpilih")
            with gr.Row():
                gr.Plot(value=fig_cm)
                gr.Plot(value=fig_roc)
            gr.Plot(value=fig_pr)

            gr.Markdown("### Classification report")
            gr.Dataframe(
                value=classification_df.round(4),
                label="Metrik berdasarkan kelas",
                interactive=False
            )
            gr.Markdown(insight_text)

            gr.Markdown(
                "*Evaluasi menggunakan data uji yang tidak mengalami oversampling. "
                "Skor model dan hasil klasifikasi bergantung pada data serta konfigurasi eksperimen; "
                "hasil ini belum merupakan validasi operasional pada data nasabah baru.*"
            )

        # TAB 3 — FEATURE ANALYSIS
        with gr.Tab("Analisis Fitur"):
            gr.Markdown("### Kontribusi fitur terhadap prediksi")
            gr.Markdown(f"Model yang dianalisis: **{best_model_name}**")
            gr.Plot(value=fig_importance)
            gr.Dataframe(
                value=importance_df[["Fitur", "Importance", "Std"]].round(4),
                label="Peringkat permutation importance",
                interactive=False
            )
            feature_summary = (
                "Fitur dengan nilai importance tertinggi pada pengujian ini adalah "
                + ", ".join(top_features["Fitur"].tolist())
                + ". Nilai importance menunjukkan perubahan F1-score ketika fitur diacak. "
                "Nilai mendekati nol menunjukkan kontribusi prediktif yang kecil pada evaluasi ini; "
                "nilai negatif dapat terjadi karena variasi sampel atau noise."
            )
            gr.Markdown(feature_summary)

        # TAB 4 — SINGLE CUSTOMER SIMULATION
        with gr.Tab("Simulasi Nasabah"):
            gr.Markdown("### Simulasi prediksi satu nasabah")
            with gr.Row():
                with gr.Column():
                    age = gr.Number(label="Usia nasabah (tahun)", value=40, minimum=18)
                    income = gr.Number(label="Pendapatan tahunan (ribu USD)", value=80, minimum=0)
                    family = gr.Dropdown(choices=[1, 2, 3, 4], value=2, label="Jumlah anggota keluarga")
                    ccavg = gr.Number(label="Pengeluaran kartu kredit per bulan (ribu USD)", value=2.0, minimum=0)
                    education = gr.Dropdown(
                        choices=[
                            ("Sarjana (Undergraduate)", 1),
                            ("Pascasarjana (Graduate)", 2),
                            ("Lanjutan/Profesional (Advanced)", 3)
                        ],
                        value=1, label="Pendidikan"
                    )
                with gr.Column():
                    mortgage = gr.Number(label="Nilai hipotek rumah (ribu USD)", value=0, minimum=0)
                    securities = gr.Radio(choices=[("Tidak", 0), ("Ya", 1)], value=0, label="Memiliki Securities Account?")
                    cd_account = gr.Radio(choices=[("Tidak", 0), ("Ya", 1)], value=0, label="Memiliki CD Account?")
                    online = gr.Radio(choices=[("Tidak", 0), ("Ya", 1)], value=1, label="Menggunakan layanan online?")
                    credit_card = gr.Radio(choices=[("Tidak", 0), ("Ya", 1)], value=0, label="Memiliki Credit Card?")

            predict_button = gr.Button("Jalankan simulasi", variant="primary")
            prediction_output = gr.Textbox(label="Hasil prediksi", interactive=False)
            score_output = gr.Textbox(label="Skor keluaran model", interactive=False)
            predict_button.click(
                fn=predict_one,
                inputs=[age, income, family, ccavg, education, mortgage,
                        securities, cd_account, online, credit_card],
                outputs=[prediction_output, score_output]
            )
            gr.Markdown(
                "*Skor keluaran model bukan probabilitas yang telah dikalibrasi dan "
                "bukan keputusan persetujuan kredit dari bank.*"
            )

        # TAB 5 — BATCH PREDICTION
        with gr.Tab("Prediksi Massal"):
            gr.Markdown("### Prediksi banyak nasabah")
            gr.Markdown(
                "Unggah file CSV dengan 10 kolom fitur yang digunakan model. "
                "Hasil prediksi dapat ditinjau dan diunduh."
            )
            csv_input = gr.File(label="Pilih file CSV", file_types=[".csv"], type="filepath")
            bulk_button = gr.Button("Proses file", variant="primary")
            bulk_preview = gr.Dataframe(label="Pratinjau hasil (maksimal 20 baris)")
            bulk_download = gr.File(label="Unduh hasil prediksi")
            bulk_button.click(
                fn=predict_csv,
                inputs=csv_input,
                outputs=[bulk_preview, bulk_download]
            )

    gr.Markdown(
        "<center><small>Personal Loan Analytics · Model hasil eksperimen pada dataset yang digunakan</small></center>"
    )

demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 10000)))
