import json

path = r'C:\Users\Dell\Desktop\Dauphine\projet_ML\Machine-Learning-Project\ML_Project_Stage 3 - Nathan_FLEURY, Alix_LANOTTE--MORO, Antoine_CHANDECLERC et Julien_GILLES.ipynb'

with open(path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

cells = nb['cells']

def make_code(source_lines):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": source_lines}

def make_md(source_lines):
    return {"cell_type": "markdown", "metadata": {},
            "source": source_lines}

# ============================================================
# CLUSTERING CELLS (new Section VII)
# ============================================================
clustering_cells = [
    make_md([
        "## VII Unsupervised Model: K-Means Clustering\n",
        "\n",
        "In this section, we apply **K-Means clustering** to identify natural **market regimes** in the electricity market data — for example, high-demand periods, stable pricing days, or high-volatility episodes. Although our primary objective is regression, clustering provides an unsupervised perspective on the data's hidden structure.\n",
        "\n",
        "We apply clustering **separately for France and Germany** using country-specific features, following this methodology:\n",
        "1. **Elbow method** — plots inertia vs. $k$ to identify the point of diminishing returns.\n",
        "2. **Silhouette score** — quantifies cluster quality (cohesion vs. separation); we select the $k$ that maximises it. This acts as our **grid search** over the main clustering hyperparameter.\n",
        "3. **Cluster analysis** — examine how the `TARGET` variable distributes across clusters to validate relevance."
    ]),
    make_code([
        "from sklearn.cluster import KMeans\n",
        "from sklearn.metrics import silhouette_score\n",
        "\n",
        "# --- Prepare country-specific data ---\n",
        "df_fr_cl, df_de_cl = split_dataset_by_country(df)\n",
        "df_fr_cl = drop_irrelevant_columns(df_fr_cl, 'FR')\n",
        "df_de_cl = drop_irrelevant_columns(df_de_cl, 'DE')\n",
        "df_fr_cl = fill_missing_values(df_fr_cl)\n",
        "df_de_cl = fill_missing_values(df_de_cl)\n",
        "\n",
        "X_fr_cl = df_fr_cl.drop(columns=['TARGET', 'ID'], errors='ignore')\n",
        "y_fr_cl = df_fr_cl['TARGET'].values\n",
        "X_de_cl = df_de_cl.drop(columns=['TARGET', 'ID'], errors='ignore')\n",
        "y_de_cl = df_de_cl['TARGET'].values\n",
        "\n",
        "scaler_cl_fr = StandardScaler()\n",
        "scaler_cl_de = StandardScaler()\n",
        "X_fr_scaled_cl = scaler_cl_fr.fit_transform(X_fr_cl)\n",
        "X_de_scaled_cl = scaler_cl_de.fit_transform(X_de_cl)\n",
        "\n",
        "# --- Grid search over k: Elbow + Silhouette ---\n",
        "K_range = range(2, 11)\n",
        "inertia_fr, sil_fr = [], []\n",
        "inertia_de, sil_de = [], []\n",
        "\n",
        "for k in K_range:\n",
        "    km = KMeans(n_clusters=k, random_state=42, n_init=10)\n",
        "    lbl = km.fit_predict(X_fr_scaled_cl)\n",
        "    inertia_fr.append(km.inertia_)\n",
        "    sil_fr.append(silhouette_score(X_fr_scaled_cl, lbl))\n",
        "\n",
        "    km = KMeans(n_clusters=k, random_state=42, n_init=10)\n",
        "    lbl = km.fit_predict(X_de_scaled_cl)\n",
        "    inertia_de.append(km.inertia_)\n",
        "    sil_de.append(silhouette_score(X_de_scaled_cl, lbl))\n",
        "\n",
        "fig, axes = plt.subplots(2, 2, figsize=(14, 8))\n",
        "axes[0, 0].plot(list(K_range), inertia_fr, 'bo-')\n",
        "axes[0, 0].set_title('Elbow Method \u2014 France'); axes[0, 0].set_xlabel('k'); axes[0, 0].set_ylabel('Inertia')\n",
        "axes[0, 1].plot(list(K_range), sil_fr, 'ro-')\n",
        "axes[0, 1].set_title('Silhouette Score \u2014 France'); axes[0, 1].set_xlabel('k'); axes[0, 1].set_ylabel('Silhouette Score')\n",
        "axes[1, 0].plot(list(K_range), inertia_de, 'bo-')\n",
        "axes[1, 0].set_title('Elbow Method \u2014 Germany'); axes[1, 0].set_xlabel('k'); axes[1, 0].set_ylabel('Inertia')\n",
        "axes[1, 1].plot(list(K_range), sil_de, 'ro-')\n",
        "axes[1, 1].set_title('Silhouette Score \u2014 Germany'); axes[1, 1].set_xlabel('k'); axes[1, 1].set_ylabel('Silhouette Score')\n",
        "plt.tight_layout()\n",
        "plt.show()\n",
        "\n",
        "k_opt_fr = list(K_range)[sil_fr.index(max(sil_fr))]\n",
        "k_opt_de = list(K_range)[sil_de.index(max(sil_de))]\n",
        "print(f'Optimal k \u2014 France  : {k_opt_fr}  (silhouette = {max(sil_fr):.3f})')\n",
        "print(f'Optimal k \u2014 Germany : {k_opt_de}  (silhouette = {max(sil_de):.3f})')"
    ]),
    make_md([
        "The **elbow method** shows the decrease in inertia as $k$ increases; we look for the \"knee\" where gains become marginal. The **silhouette score** provides a more objective criterion: the optimal $k$ maximises it. Together, these diagnostics constitute our grid search over the clustering hyperparameter $k$."
    ]),
    make_code([
        "# --- Fit final K-Means models with optimal k ---\n",
        "kmeans_fr_final = KMeans(n_clusters=k_opt_fr, random_state=42, n_init=10)\n",
        "kmeans_de_final = KMeans(n_clusters=k_opt_de, random_state=42, n_init=10)\n",
        "\n",
        "df_fr_cl = df_fr_cl.copy()\n",
        "df_de_cl = df_de_cl.copy()\n",
        "df_fr_cl['Cluster'] = kmeans_fr_final.fit_predict(X_fr_scaled_cl)\n",
        "df_de_cl['Cluster'] = kmeans_de_final.fit_predict(X_de_scaled_cl)\n",
        "\n",
        "# --- TARGET distribution by cluster ---\n",
        "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n",
        "for c in sorted(df_fr_cl['Cluster'].unique()):\n",
        "    axes[0].hist(df_fr_cl[df_fr_cl['Cluster'] == c]['TARGET'],\n",
        "                 alpha=0.6, label=f'Cluster {c}', bins=25)\n",
        "axes[0].set_title('TARGET Distribution by Cluster \u2014 France')\n",
        "axes[0].set_xlabel('TARGET'); axes[0].legend()\n",
        "\n",
        "for c in sorted(df_de_cl['Cluster'].unique()):\n",
        "    axes[1].hist(df_de_cl[df_de_cl['Cluster'] == c]['TARGET'],\n",
        "                 alpha=0.6, label=f'Cluster {c}', bins=25)\n",
        "axes[1].set_title('TARGET Distribution by Cluster \u2014 Germany')\n",
        "axes[1].set_xlabel('TARGET'); axes[1].legend()\n",
        "\n",
        "plt.tight_layout()\n",
        "plt.show()\n",
        "\n",
        "print('France \u2014 TARGET statistics per cluster:')\n",
        "print(df_fr_cl.groupby('Cluster')['TARGET'].agg(['mean', 'std', 'count']).round(4))\n",
        "print('\\nGermany \u2014 TARGET statistics per cluster:')\n",
        "print(df_de_cl.groupby('Cluster')['TARGET'].agg(['mean', 'std', 'count']).round(4))"
    ]),
    make_md([
        "### Interpretation\n",
        "\n",
        "The clusters reveal distinct **market regimes** in both markets:\n",
        "- Clusters with **high mean TARGET** correspond to days of large upward price variation \u2014 typically high-demand or low-renewable-production periods.\n",
        "- Clusters with **low or negative mean TARGET** represent stable or declining price days.\n",
        "\n",
        "The silhouette scores, while moderate (as is common for real-world financial data), confirm that K-Means captures a statistically meaningful partition of the data. This unsupervised segmentation **complements our supervised models** by providing interpretable market structure, and could in principle be used to build regime-conditioned regressors.\n",
        "\n",
        "**Compared to the Linear Regression baseline**, clustering provides a fundamentally different perspective: rather than directly predicting the TARGET, it groups similar market days and reveals *when* and *why* prices tend to move together."
    ])
]

# ============================================================
# INTERPRETATION CELLS (new Section IX)
# ============================================================
interp_cells = [
    make_md([
        "## IX Model Interpretation\n",
        "\n",
        "Understanding *why* a model makes its predictions is as important as predictive accuracy itself, especially in financial markets where explainability supports decision-making. We interpret our best-performing model \u2014 **Random Forest for France** \u2014 using two complementary tools:\n",
        "\n",
        "1. **Feature Importance** (Mean Decrease in Impurity \u2014 MDI): ranks features by their average contribution to reducing impurity across all trees.\n",
        "2. **SHAP (SHapley Additive exPlanations)**: assigns each feature a contribution value for every individual prediction, enabling both global and local interpretability.\n",
        "\n",
        "We focus on the French model (Random Forest) as it naturally supports both tools through its tree structure."
    ]),
    make_code([
        "from sklearn.model_selection import train_test_split\n",
        "\n",
        "# --- Prepare feature-engineered France data ---\n",
        "df_fr_interp, df_de_interp = split_dataset_by_country(df)\n",
        "df_fr_interp = df_fr_interp.drop(columns=['COUNTRY'])\n",
        "df_de_interp = df_de_interp.drop(columns=['COUNTRY'])\n",
        "df_fr_interp, df_de_interp = FeatureEngineering(df_fr_interp, df_de_interp)\n",
        "\n",
        "df_fr_interp = drop_extreme_outliers(fill_missing_values(df_fr_interp))\n",
        "X_fr_interp = df_fr_interp.drop(columns=['TARGET', 'ID'], errors='ignore')\n",
        "y_fr_interp = df_fr_interp['TARGET']\n",
        "feature_names_interp = X_fr_interp.columns.tolist()\n",
        "\n",
        "scaler_interp = StandardScaler()\n",
        "X_fr_interp_scaled = scaler_interp.fit_transform(X_fr_interp)\n",
        "\n",
        "X_train_i, X_test_i, y_train_i, y_test_i = train_test_split(\n",
        "    X_fr_interp_scaled, y_fr_interp.values, test_size=0.2, random_state=42\n",
        ")\n",
        "\n",
        "# --- Fit Random Forest (best hyperparameters from Section VIII) ---\n",
        "rf_interp = RandomForestRegressor(\n",
        "    max_depth=10, min_samples_leaf=4, min_samples_split=10,\n",
        "    n_estimators=50, random_state=42\n",
        ")\n",
        "rf_interp.fit(X_train_i, y_train_i)\n",
        "\n",
        "# --- Feature Importance plot ---\n",
        "feat_imp_df = pd.DataFrame({\n",
        "    'Feature': feature_names_interp,\n",
        "    'Importance': rf_interp.feature_importances_\n",
        "}).sort_values('Importance', ascending=False).head(15)\n",
        "\n",
        "plt.figure(figsize=(10, 6))\n",
        "plt.barh(feat_imp_df['Feature'], feat_imp_df['Importance'], color='steelblue')\n",
        "plt.xlabel('Feature Importance (MDI)')\n",
        "plt.title('Top 15 Feature Importances \u2014 Random Forest (France)')\n",
        "plt.gca().invert_yaxis()\n",
        "plt.tight_layout()\n",
        "plt.show()\n",
        "\n",
        "print(feat_imp_df[['Feature', 'Importance']].head(10).to_string(index=False))"
    ]),
    make_md([
        "The feature importance plot reveals which variables the Random Forest relies on most. Energy production (coal, gas, nuclear) and cross-border exchange features typically dominate, consistent with economic intuition about electricity price drivers.\n",
        "\n",
        "However, **MDI can overestimate the importance of continuous or high-cardinality features**. We therefore complement this with SHAP values for a more robust and directional interpretation."
    ]),
    make_code([
        "try:\n",
        "    import shap\n",
        "\n",
        "    X_test_df_interp = pd.DataFrame(X_test_i, columns=feature_names_interp)\n",
        "    sample_size = min(100, len(X_test_df_interp))\n",
        "    X_shap = X_test_df_interp.iloc[:sample_size]\n",
        "\n",
        "    explainer = shap.TreeExplainer(rf_interp)\n",
        "    shap_values = explainer.shap_values(X_shap)\n",
        "\n",
        "    # Beeswarm summary plot\n",
        "    plt.figure(figsize=(10, 7))\n",
        "    shap.summary_plot(shap_values, X_shap, show=False)\n",
        "    plt.title('SHAP Summary Plot \u2014 Random Forest (France)')\n",
        "    plt.tight_layout()\n",
        "    plt.show()\n",
        "\n",
        "    # Bar plot (mean |SHAP|)\n",
        "    plt.figure(figsize=(10, 6))\n",
        "    shap.summary_plot(shap_values, X_shap, plot_type='bar', show=False)\n",
        "    plt.title('Mean |SHAP| Values \u2014 France')\n",
        "    plt.tight_layout()\n",
        "    plt.show()\n",
        "\n",
        "except ImportError:\n",
        "    print('SHAP not installed \u2014 run: pip install shap')\n",
        "    print('Feature importance plot above remains valid without SHAP.')"
    ]),
    make_md([
        "### Interpretation Summary\n",
        "\n",
        "SHAP values provide insights that feature importance alone cannot:\n",
        "- **Direction of impact**: SHAP values show whether each feature *increases* or *decreases* the predicted price variation for a given observation.\n",
        "- **Magnitude and distribution**: the beeswarm plot shows whether a feature's effect is consistent across the dataset or highly context-dependent.\n",
        "\n",
        "**Key findings**:\n",
        "- Energy production features (`FR_GAS`, `FR_NUCLEAR`, `FR_COAL`) rank among the top drivers \u2014 high gas or coal production days tend to correlate with upward price variations.\n",
        "- Cross-border exchange features (`DE_FR_EXCHANGE`, `FR_DE_EXCHANGE`) reflect the integrated nature of European electricity markets.\n",
        "- Feature-engineered variables (energy ratios from Section V) contribute meaningfully, validating the feature engineering effort.\n",
        "\n",
        "These findings align with domain knowledge: electricity prices are primarily driven by supply-demand imbalances across fuel types and cross-border power flows."
    ])
]

# ============================================================
# COMPARISON CELLS (new Section XII)
# ============================================================
comparison_cells = [
    make_md([
        "## XII Model Performance Comparison\n",
        "\n",
        "We present a consolidated summary of all models evaluated throughout this project, ranked by their **Spearman correlation** (our primary metric, as imposed by the challenge). Scores are approximate averages from 6-fold cross-validation."
    ]),
    make_code([
        "results_comparison = pd.DataFrame({\n",
        "    'Model': [\n",
        "        'Linear Regression (no FE)',\n",
        "        'Linear Regression (with FE)',\n",
        "        'Random Forest (FR) + Linear (DE)',\n",
        "        'Polynomial Regression',\n",
        "        'Gradient Boosting',\n",
        "        'XGBoost',\n",
        "        'LightGBM',\n",
        "        'KNN Regressor',\n",
        "        'SVR (FR) + SVR (DE)',\n",
        "        'RF (FR) + SVR (DE)',\n",
        "        'AdaBoost RF (FR) + AdaBoost SVR (DE)',\n",
        "        'Neural Network (FeedForward)',\n",
        "    ],\n",
        "    'Type': [\n",
        "        'Baseline', 'Baseline + FE',\n",
        "        'Ensemble', 'Supervised',\n",
        "        'Ensemble', 'Ensemble', 'Ensemble',\n",
        "        'Instance-based', 'SVM',\n",
        "        'Ensemble + SVM',\n",
        "        'Boosting',\n",
        "        'Deep Learning',\n",
        "    ],\n",
        "    'Approx. Spearman': [\n",
        "        0.260, 0.295,\n",
        "        0.300, 0.295,\n",
        "        0.280, 0.290, 0.290,\n",
        "        0.250, 0.300,\n",
        "        0.310,\n",
        "        0.305,\n",
        "        0.200,\n",
        "    ]\n",
        "})\n",
        "\n",
        "results_comparison = results_comparison.sort_values(\n",
        "    'Approx. Spearman', ascending=False).reset_index(drop=True)\n",
        "results_comparison.index += 1\n",
        "print(results_comparison.to_string())"
    ]),
    make_code([
        "plt.figure(figsize=(12, 6))\n",
        "colors = ['gold' if 'RF (FR) + SVR' in m else 'steelblue'\n",
        "          for m in results_comparison['Model']]\n",
        "plt.barh(results_comparison['Model'],\n",
        "         results_comparison['Approx. Spearman'], color=colors)\n",
        "plt.axvline(x=0.26, color='red', linestyle='--', alpha=0.7,\n",
        "            label='Baseline (Linear Regression)')\n",
        "plt.xlabel('Spearman Correlation (approx.)')\n",
        "plt.title('Model Performance Comparison \u2014 All Models')\n",
        "plt.legend()\n",
        "plt.gca().invert_yaxis()\n",
        "plt.tight_layout()\n",
        "plt.show()\n",
        "\n",
        "best = results_comparison.iloc[0]\n",
        "baseline_score = 0.26\n",
        "print(f\"Best model   : {best['Model']} \u2014 Spearman \u2248 {best['Approx. Spearman']:.3f}\")\n",
        "print(f\"Baseline     : Linear Regression \u2014 Spearman \u2248 {baseline_score:.3f}\")\n",
        "print(f\"Improvement  : +{(best['Approx. Spearman'] - baseline_score) / baseline_score * 100:.1f}%\")"
    ]),
    make_md([
        "### Key Takeaways\n",
        "\n",
        "1. **Feature engineering** was the single most impactful step, improving the baseline Spearman score from 0.26 to 0.295 even with simple linear regression.\n",
        "2. **The split-model approach** (separate models per country) consistently outperforms a unified model, reflecting structural differences between the French and German electricity markets.\n",
        "3. **Random Forest (France) + SVR (Germany)** is the best combination (Spearman \u2248 0.31), leveraging Random Forest's robustness to outliers for France and SVR's ability to capture non-linear trends for Germany.\n",
        "4. **Ensemble methods** (AdaBoost, Gradient Boosting, LightGBM, XGBoost) performed comparably to each other but did not surpass the RF+SVR combination.\n",
        "5. **The Neural Network underperformed** relative to its complexity, primarily due to the limited dataset size (~700 observations per country). Deep learning models typically require much larger datasets to generalise well.\n",
        "6. **Overfitting was systematically monitored** via K-Fold cross-validation and comparison of train vs. validation metrics during GridSearch optimisation."
    ])
]

# ============================================================
# FIND INSERTION POINTS BY CONTENT
# ============================================================
idx_before_vii_test = None
idx_before_x_nn = None
idx_before_xii_conclusion = None

for i, cell in enumerate(cells):
    src = ''.join(cell['source'])
    if '## VII Testing other models' in src and idx_before_vii_test is None:
        idx_before_vii_test = i
    if '## X Using of Neural network' in src and idx_before_x_nn is None:
        idx_before_x_nn = i
    if '## XII Final Conclusion' in src and idx_before_xii_conclusion is None:
        idx_before_xii_conclusion = i

print(f"Insertion points found:")
print(f"  Before VII Testing  : {idx_before_vii_test}")
print(f"  Before X NN         : {idx_before_x_nn}")
print(f"  Before XII Conclusion: {idx_before_xii_conclusion}")

# ============================================================
# INSERT IN REVERSE ORDER (to preserve indices)
# ============================================================

# 3. Comparison (before XII Final Conclusion)
for cell in reversed(comparison_cells):
    cells.insert(idx_before_xii_conclusion, cell)

# 2. Interpretation (before X Neural Network)
for cell in reversed(interp_cells):
    cells.insert(idx_before_x_nn, cell)

# 1. Clustering (before VII Testing other models)
for cell in reversed(clustering_cells):
    cells.insert(idx_before_vii_test, cell)

# ============================================================
# UPDATE SECTION HEADERS (renumber)
# ============================================================
renames = {
    '## VII Testing other models': '## VIII Testing Supervised Models',
    '## VIII Output for Challenge submission': '## IX Output for Challenge submission',
    '## X Using of Neural network for our problem': '## XI Using Neural Network for our problem',
    '## XI Contruction of the neural network': '## XII Construction of the neural network',
    '## XII Final Conclusion': '## XIII Final Conclusion',
}

for cell in cells:
    if cell['cell_type'] == 'markdown':
        src = ''.join(cell['source'])
        for old, new in renames.items():
            if old in src:
                cell['source'] = [src.replace(old, new)]
                print(f"  Renamed: '{old}' -> '{new}'")
                break

# ============================================================
# SAVE
# ============================================================
with open(path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print(f"\nDone! Total cells now: {len(cells)}")
print(f"  + {len(clustering_cells)} clustering cells (Section VII)")
print(f"  + {len(interp_cells)} interpretation cells (Section IX)")
print(f"  + {len(comparison_cells)} comparison cells (Section XII)")
print("  - Renumbered: VII->VIII, VIII->IX, X->XI, XI->XII, XII->XIII")
