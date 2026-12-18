import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import combinations

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# Supervised Models
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

# Unsupervised Models
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

# Evaluation Metrics
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
    silhouette_score, davies_bouldin_score
)

st.set_page_config(page_title="Vegetable Market ML Suite", layout="wide")
st.title("Vegetable Price & Arrival Analysis — Complete ML & Data Mining UI")

# ---------------------------------------------------------
# 1. Data Loading & Preprocessing
# ---------------------------------------------------------
@st.cache_data
def load_and_clean(path, clip_outliers=True):
    df = pd.read_csv(path)

    # Consolidate the 3 split Min Price columns
    min_cols = [
        'daily_price_arrival_report-01-12-2025_to_30-11-2026',
        'daily_price_arrival_report-15-12-2026_to_15-12-2026',
        'daily_price_arrival_report-17-12-2025_to_15-12-2026'
    ]
    existing_min = [c for c in min_cols if c in df.columns]
    df['Min_Price'] = df[existing_min].bfill(axis=1).iloc[:, 0] if existing_min else np.nan

    # Rename columns
    df = df.rename(columns={
        'unnamed:_0': 'State',
        'unnamed:_1': 'District',
        'unnamed:_2': 'Market',
        'unnamed:_4': 'Commodity',
        'unnamed:_5': 'Variety',
        'unnamed:_6': 'Grade',
        'unnamed:_8': 'Max_Price',
        'unnamed:_9': 'Modal_Price',
        'unnamed:_11': 'Arrival_Qty',
        'unnamed:_13': 'Arrival_Date'
    })

    keep_cols = ['State', 'District', 'Market', 'Commodity', 'Variety', 'Grade',
                 'Min_Price', 'Max_Price', 'Modal_Price', 'Arrival_Qty', 'Arrival_Date']
    df = df[[c for c in keep_cols if c in df.columns]].copy()

    # Clean numeric strings (remove commas)
    for col in ['Min_Price', 'Max_Price', 'Modal_Price', 'Arrival_Qty']:
        df[col] = pd.to_numeric(
            df[col].astype(str).str.replace(',', '', regex=False).str.strip(),
            errors='coerce'
        )

    # Date & temporal feature engineering
    df['Arrival_Date'] = pd.to_datetime(df['Arrival_Date'], format='%d-%m-%Y', errors='coerce')
    df['Month'] = df['Arrival_Date'].dt.month.fillna(1).astype(int)
    df['DayOfWeek'] = df['Arrival_Date'].dt.dayofweek.fillna(0).astype(int)

    # Impute missing numeric values with median
    for col in ['Min_Price', 'Max_Price', 'Modal_Price', 'Arrival_Qty']:
        df[col] = df[col].fillna(df[col].median())

    # Derived feature: Price Spread
    df['Price_Spread'] = (df['Max_Price'] - df['Min_Price']).clip(lower=0)

    # Outlier clipping
    if clip_outliers:
        for col in ['Min_Price', 'Max_Price', 'Modal_Price', 'Arrival_Qty']:
            q1, q3 = df[col].quantile(0.01), df[col].quantile(0.99)
            df[col] = df[col].clip(lower=q1, upper=q3)

    # Classification target: Price Category (Low, Medium, High)
    df['Price_Category'] = pd.qcut(
        df['Modal_Price'], q=3, labels=['Low', 'Medium', 'High'], duplicates='drop'
    ).astype(str)

    return df

# ---------------------------------------------------------
# Helper: Pure-Python Apriori Association Rule Miner
# ---------------------------------------------------------
def run_apriori(df_cat, min_support=0.05, min_confidence=0.4):
    # Convert rows into transaction sets of "Col=Val"
    txns = []
    for _, row in df_cat.iterrows():
        txns.append(frozenset(f"{col}={row[col]}" for col in df_cat.columns))
    n = len(txns)

    # 1-itemsets
    item_counts = {}
    for t in txns:
        for item in t:
            item_counts[item] = item_counts.get(item, 0) + 1
    freq1 = {frozenset([k]): v / n for k, v in item_counts.items() if v / n >= min_support}

    # 2-itemsets
    cand2 = [a | b for a, b in combinations(freq1.keys(), 2)]
    freq2 = {}
    for c in cand2:
        cnt = sum(1 for t in txns if c.issubset(t))
        sup = cnt / n
        if sup >= min_support:
            freq2[c] = sup

    # 3-itemsets (optional, only if enough 2-itemsets)
    freq3 = {}
    items2 = list(freq2.keys())
    seen3 = set()
    for i in range(len(items2)):
        for j in range(i + 1, len(items2)):
            u = items2[i] | items2[j]
            if len(u) == 3 and u not in seen3:
                seen3.add(u)
                cnt = sum(1 for t in txns if u.issubset(t))
                sup = cnt / n
                if sup >= min_support:
                    freq3[u] = sup

    all_freq = {**freq1, **freq2, **freq3}

    # Generate rules A -> B
    rules = []
    for itemset, sup in {**freq2, **freq3}.items():
        for r in range(1, len(itemset)):
            for ant in combinations(itemset, r):
                ant_fs = frozenset(ant)
                con_fs = itemset - ant_fs
                ant_sup = all_freq.get(ant_fs)
                con_sup = all_freq.get(con_fs)
                if ant_sup and con_sup:
                    conf = sup / ant_sup
                    lift = conf / con_sup
                    if conf >= min_confidence:
                        rules.append({
                            'Antecedent': ', '.join(sorted(ant_fs)),
                            'Consequent': ', '.join(sorted(con_fs)),
                            'Support': round(sup, 4),
                            'Confidence': round(conf, 4),
                            'Lift': round(lift, 4)
                        })
    if not rules:
        return pd.DataFrame()
    return pd.DataFrame(rules).sort_values('Lift', ascending=False).reset_index(drop=True)

# ---------------------------------------------------------
# Sidebar Configuration
# ---------------------------------------------------------
st.sidebar.header("Configuration")
file_path = st.sidebar.text_input("CSV File Path", "cleaned_vegetables_25k.csv")
clip_opt = st.sidebar.checkbox("Clip Outliers (1st–99th percentile)", value=True)
sample_size = st.sidebar.slider("Sample Size (for speed)", 2000, 25000, 8000, step=1000)
test_size = st.sidebar.slider("Test Split Ratio", 0.1, 0.4, 0.2, step=0.05)

try:
    df_raw = pd.read_csv(file_path)
    df = load_and_clean(file_path, clip_outliers=clip_opt)
    df_model = df.sample(sample_size, random_state=42).copy() if sample_size < len(df) else df.copy()
except Exception as e:
    st.error(f"Could not load `{file_path}`: {e}")
    st.stop()

# Navigation Tabs
tab1, tab2, tab3 = st.tabs([
    "2. Preprocessing & Feature Engineering",
    "3. Model Building & Training",
    "4. Evaluation, Results & Visualizations"
])

# =========================================================
# TAB 1: Data Preprocessing and Feature Engineering
# =========================================================
with tab1:
    st.header("2. Data Preprocessing and Feature Engineering")

    c1, c2, c3 = st.columns(3)
    c1.metric("Raw Dataset Shape", f"{df_raw.shape[0]:,} × {df_raw.shape[1]}")
    c2.metric("Cleaned Dataset Shape", f"{df.shape[0]:,} × {df.shape[1]}")
    c3.metric("Missing Values Remaining", int(df.isnull().sum().sum()))

    st.markdown("""
    **Preprocessing & Engineering Pipeline Applied:**
    - **Column Consolidation:** Merged the 3 date-split `Min Price` report columns into one unified `Min_Price` feature.
    - **Noise Removal:** Dropped constant/metadata columns (`Vegetables`, `Rs./Quintal`, `Metric Tonnes`, `source_file`) and stripped commas from numeric strings.
    - **Missing & Outlier Handling:** Median imputation for missing numerics + optional 1st–99th percentile clipping.
    - **Feature Engineering:** Extracted `Month` & `DayOfWeek` from `Arrival_Date`, created `Price_Spread = Max_Price - Min_Price`, and binned `Modal_Price` into `Price_Category` (`Low`, `Medium`, `High`).
    """)

    st.subheader("Cleaned Data Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Statistical Summary")
    st.dataframe(df[['Min_Price', 'Max_Price', 'Modal_Price', 'Arrival_Qty', 'Price_Spread']].describe().T, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        sns.histplot(df['Modal_Price'], bins=40, kde=True, color='teal', ax=ax)
        ax.set_title("Distribution of Modal Price (Rs./Quintal)")
        st.pyplot(fig)
    with col_b:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        sns.countplot(data=df, x='Commodity', order=df['Commodity'].value_counts().index, palette='viridis', ax=ax)
        ax.set_title("Commodity Frequency")
        plt.xticks(rotation=30, ha='right')
        st.pyplot(fig)

    fig, ax = plt.subplots(figsize=(7, 3.8))
    num_cols = ['Min_Price', 'Max_Price', 'Modal_Price', 'Arrival_Qty', 'Price_Spread', 'Month']
    sns.heatmap(df[num_cols].corr(), annot=True, fmt='.2f', cmap='coolwarm', ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    st.pyplot(fig)

# =========================================================
# Shared Feature Setup
# =========================================================
feature_cols = ['State', 'Commodity', 'Grade', 'Min_Price', 'Max_Price', 'Arrival_Qty', 'Price_Spread', 'Month', 'DayOfWeek']
cat_features = ['State', 'Commodity', 'Grade']
num_features = ['Min_Price', 'Max_Price', 'Arrival_Qty', 'Price_Spread', 'Month', 'DayOfWeek']

preprocessor = ColumnTransformer([
    ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]), num_features),
    ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')), ('ohe', OneHotEncoder(handle_unknown='ignore'))]), cat_features)
])

# =========================================================
# TAB 2: Model Building and Application of ML Algorithms
# =========================================================
with tab2:
    st.header("3. Model Building and Application of ML Algorithms")

    st.markdown("""
    ### Algorithm Selection & Justification
    - **Regression (`Modal_Price`):**
      - *Ridge Regression* handles multicollinearity between `Min_Price` and `Max_Price` via L2 regularization.
      - *Random Forest Regressor* captures non-linear interactions across geography, commodity, and arrival volume.
    - **Classification (`Price_Category` — Low / Medium / High):**
      - *Logistic Regression* provides a fast, interpretable linear baseline on scaled and one-hot encoded features.
      - *Random Forest Classifier* creates robust non-linear boundaries resilient to noisy market prices.
    - **PCA (Dimensionality Reduction):** Reduces correlated numeric features (`Min_Price`, `Max_Price`, `Modal_Price`, `Arrival_Qty`, `Price_Spread`, `Month`) into orthogonal principal components for visualization and variance analysis.
    - **K-Means Clustering:** Segments market records into distinct price-volume profiles without labels, evaluated with **Silhouette Score** and **Davies-Bouldin Index**.
    - **Association Rule Mining (Apriori):** Discovers frequent co-occurrences among `State`, `Commodity`, `Grade`, and `Price_Category` using **Support**, **Confidence**, and **Lift**.
    """)

    c1, c2, c3 = st.columns(3)
    k_clusters = c1.slider("K-Means: Number of Clusters (k)", 2, 8, 3)
    min_sup = c2.slider("Apriori: Min Support", 0.02, 0.25, 0.05, step=0.01)
    min_conf = c3.slider("Apriori: Min Confidence", 0.2, 0.9, 0.4, step=0.05)

    if st.button("Run All 5 ML Pipelines", type="primary"):
        with st.spinner("Running Regression, Classification, PCA, K-Means, and Apriori..."):
            results = {}

            # --- 1. Regression ---
            X_reg = df_model[feature_cols]
            y_reg = df_model['Modal_Price']
            X_tr, X_te, y_tr, y_te = train_test_split(X_reg, y_reg, test_size=test_size, random_state=42)
            reg_models = {
                'Ridge Regression': Pipeline([('prep', preprocessor), ('model', Ridge(alpha=1.0))]),
                'Random Forest Regressor': Pipeline([('prep', preprocessor), ('model', RandomForestRegressor(n_estimators=50, max_depth=12, random_state=42, n_jobs=-1))])
            }
            reg_res = {}
            for name, pipe in reg_models.items():
                pipe.fit(X_tr, y_tr)
                preds = pipe.predict(X_te)
                reg_res[name] = {
                    'MAE': mean_absolute_error(y_te, preds),
                    'RMSE': np.sqrt(mean_squared_error(y_te, preds)),
                    'R2': r2_score(y_te, preds),
                    'y_test': y_te.values,
                    'preds': preds
                }
            results['regression'] = reg_res

            # --- 2. Classification ---
            X_clf = df_model[feature_cols]
            y_clf = df_model['Price_Category']
            X_tr, X_te, y_tr, y_te = train_test_split(X_clf, y_clf, test_size=test_size, random_state=42, stratify=y_clf)
            clf_models = {
                'Logistic Regression': Pipeline([('prep', preprocessor), ('model', LogisticRegression(max_iter=500))]),
                'Random Forest Classifier': Pipeline([('prep', preprocessor), ('model', RandomForestClassifier(n_estimators=50, max_depth=12, random_state=42, n_jobs=-1))])
            }
            clf_res = {}
            labels = ['Low', 'Medium', 'High']
            for name, pipe in clf_models.items():
                pipe.fit(X_tr, y_tr)
                preds = pipe.predict(X_te)
                clf_res[name] = {
                    'Accuracy': accuracy_score(y_te, preds),
                    'Precision': precision_score(y_te, preds, average='weighted', zero_division=0),
                    'Recall': recall_score(y_te, preds, average='weighted', zero_division=0),
                    'F1-Score': f1_score(y_te, preds, average='weighted', zero_division=0),
                    'cm': confusion_matrix(y_te, preds, labels=labels),
                    'labels': labels
                }
            results['classification'] = clf_res

            # --- 3. PCA ---
            pca_cols = ['Min_Price', 'Max_Price', 'Modal_Price', 'Arrival_Qty', 'Price_Spread', 'Month']
            X_scaled = StandardScaler().fit_transform(df_model[pca_cols])
            pca = PCA(n_components=len(pca_cols))
            X_pca = pca.fit_transform(X_scaled)
            results['pca'] = {
                'explained_ratio': pca.explained_variance_ratio_,
                'cum_var': np.cumsum(pca.explained_variance_ratio_),
                'pc1': X_pca[:, 0],
                'pc2': X_pca[:, 1],
                'categories': df_model['Price_Category'].values,
                'cols': pca_cols
            }

            # --- 4. K-Means Clustering ---
            km = KMeans(n_clusters=k_clusters, random_state=42, n_init=10)
            cluster_labels = km.fit_predict(X_scaled)
            # Sample for silhouette speed if large
            sil_n = min(3000, len(X_scaled))
            sil = silhouette_score(X_scaled[:sil_n], cluster_labels[:sil_n])
            dbi = davies_bouldin_score(X_scaled, cluster_labels)
            inertias = []
            k_range = range(2, 8)
            for k in k_range:
                kmt = KMeans(n_clusters=k, random_state=42, n_init=5).fit(X_scaled)
                inertias.append(kmt.inertia_)
            results['kmeans'] = {
                'k': k_clusters,
                'silhouette': sil,
                'dbi': dbi,
                'labels': cluster_labels,
                'k_range': list(k_range),
                'inertias': inertias,
                'pc1': X_pca[:, 0],
                'pc2': X_pca[:, 1]
            }

            # --- 5. Association Rule Mining (Apriori) ---
            arm_df = df_model[['State', 'Commodity', 'Grade', 'Price_Category']].astype(str)
            # Limit top states to keep rules meaningful & fast
            top_states = arm_df['State'].value_counts().nlargest(6).index
            arm_df['State'] = arm_df['State'].where(arm_df['State'].isin(top_states), 'Other_State')
            rules_df = run_apriori(arm_df, min_support=min_sup, min_confidence=min_conf)
            results['apriori'] = rules_df

            st.session_state['all_results'] = results
            st.success("All 5 pipelines finished! Open **'4. Evaluation, Results & Visualizations'** to inspect the outputs.")

# =========================================================
# TAB 3: Model Evaluation, Results & Visualizations
# =========================================================
with tab3:
    st.header("4. Model Evaluation, Results & Visualizations")

    if 'all_results' not in st.session_state:
        st.info("Go to **'3. Model Building & Training'** and click **Run All 5 ML Pipelines** first.")
    else:
        res = st.session_state['all_results']

        # --- Regression ---
        st.subheader("A. Regression Performance (`Modal_Price`)")
        reg_df = pd.DataFrame({k: {'MAE': v['MAE'], 'RMSE': v['RMSE'], 'R²': v['R2']} for k, v in res['regression'].items()}).T
        st.dataframe(reg_df.style.format("{:.4f}"), use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            reg_df[['MAE', 'RMSE']].plot(kind='bar', ax=ax)
            ax.set_title("Regression Error Comparison (Lower is Better)")
            plt.xticks(rotation=15)
            st.pyplot(fig)
        with c2:
            best_reg = max(res['regression'], key=lambda k: res['regression'][k]['R2'])
            d = res['regression'][best_reg]
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            ax.scatter(d['y_test'][:500], d['preds'][:500], alpha=0.4, color='royalblue')
            lims = [min(d['y_test']), max(d['y_test'])]
            ax.plot(lims, lims, 'r--', lw=2)
            ax.set_xlabel("Actual Modal Price")
            ax.set_ylabel("Predicted Modal Price")
            ax.set_title(f"Actual vs Predicted ({best_reg})")
            st.pyplot(fig)

        st.divider()

        # --- Classification ---
        st.subheader("B. Classification Performance (`Price_Category`)")
        clf_df = pd.DataFrame({
            k: {'Accuracy': v['Accuracy'], 'Precision': v['Precision'], 'Recall': v['Recall'], 'F1-Score': v['F1-Score']}
            for k, v in res['classification'].items()
        }).T
        st.dataframe(clf_df.style.format("{:.4f}"), use_container_width=True)

        cols = st.columns(2)
        for col, (name, v) in zip(cols, res['classification'].items()):
            with col:
                fig, ax = plt.subplots(figsize=(4.5, 3.5))
                sns.heatmap(v['cm'], annot=True, fmt='d', cmap='Blues',
                            xticklabels=v['labels'], yticklabels=v['labels'], ax=ax)
                ax.set_xlabel("Predicted")
                ax.set_ylabel("Actual")
                ax.set_title(f"Confusion Matrix — {name}")
                st.pyplot(fig)

        st.divider()

        # --- PCA ---
        st.subheader("C. Principal Component Analysis (PCA)")
        p = res['pca']
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            comps = [f"PC{i+1}" for i in range(len(p['explained_ratio']))]
            ax.bar(comps, p['explained_ratio'], alpha=0.7, label='Individual Variance')
            ax.plot(comps, p['cum_var'], 'ro-', label='Cumulative Variance')
            ax.set_ylabel("Variance Ratio")
            ax.set_title("PCA Scree Plot")
            ax.legend()
            st.pyplot(fig)
        with c2:
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            sns.scatterplot(x=p['pc1'][:1500], y=p['pc2'][:1500], hue=p['categories'][:1500], alpha=0.6, s=20, ax=ax)
            ax.set_xlabel("PC1")
            ax.set_ylabel("PC2")
            ax.set_title("2D PCA Projection by Price Category")
            st.pyplot(fig)

        st.divider()

        # --- K-Means Clustering ---
        st.subheader("D. K-Means Clustering Evaluation")
        km = res['kmeans']
        m1, m2, m3 = st.columns(3)
        m1.metric("Clusters (k)", km['k'])
        m2.metric("Silhouette Score (Higher is Better)", f"{km['silhouette']:.4f}")
        m3.metric("Davies-Bouldin Index (Lower is Better)", f"{km['dbi']:.4f}")

        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            ax.plot(km['k_range'], km['inertias'], 'bo-')
            ax.set_xlabel("Number of Clusters (k)")
            ax.set_ylabel("Inertia (WCSS)")
            ax.set_title("Elbow Method for Optimal k")
            st.pyplot(fig)
        with c2:
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            sns.scatterplot(x=km['pc1'][:1500], y=km['pc2'][:1500], hue=km['labels'][:1500], palette='tab10', alpha=0.6, s=20, ax=ax)
            ax.set_xlabel("PC1")
            ax.set_ylabel("PC2")
            ax.set_title(f"K-Means Clusters (k={km['k']}) on PCA Space")
            st.pyplot(fig)

        st.divider()

        # --- Association Rule Mining ---
        st.subheader("E. Association Rule Mining (Apriori)")
        rules_df = res['apriori']
        if rules_df.empty:
            st.warning("No rules met the current Support/Confidence thresholds. Try lowering them in Tab 3.")
        else:
            st.write(f"Discovered **{len(rules_df)}** association rules (sorted by Lift):")
            st.dataframe(rules_df.head(20), use_container_width=True)

            fig, ax = plt.subplots(figsize=(6.5, 3.8))
            sc = ax.scatter(rules_df['Support'], rules_df['Confidence'], c=rules_df['Lift'], cmap='plasma', alpha=0.75, s=40)
            plt.colorbar(sc, ax=ax, label='Lift')
            ax.set_xlabel("Support")
            ax.set_ylabel("Confidence")
            ax.set_title("Association Rules: Support vs Confidence (colored by Lift)")
            st.pyplot(fig)