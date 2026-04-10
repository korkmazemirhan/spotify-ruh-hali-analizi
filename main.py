import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.svm import SVC
import xgboost as xgb
import lightgbm as lgb
from sklearn.metrics import roc_curve, auc, confusion_matrix, accuracy_score
import shap
import warnings
import os

warnings.filterwarnings('ignore')

print("\n" + "="*80)
print("🎵 SPOTIFY YAPAY ZEKA RUH HALİ VE ÖNERİ SİSTEMİ")
print("="*80)

# =========================================================
# 1. DOSYA KONTROLÜ VE VERİ YÜKLEME (ZIRHLI SİSTEM)
# =========================================================
print("📂 1. ADIM: Veri seti aranıyor...")

dosya_adi = "spotify_data.csv"
if not os.path.exists(dosya_adi):
    # VS Code terminali yönünü kaybederse masaüstündeki tam konumu ara
    alternatif_yol = r"c:\Users\emirh\OneDrive\Desktop\spotify_ML_proje\spotify_data.csv"
    if os.path.exists(alternatif_yol):
        dosya_adi = alternatif_yol
    else:
        print("❌ KRİTİK HATA: 'spotify_data.csv' dosyası hiçbir yerde bulunamadı!")
        print("Lütfen dosyanın adını ve klasörünü kontrol et.")
        exit()

df = pd.read_csv(dosya_adi).dropna()
df = df.drop_duplicates(subset=['track_name']) # Temiz veri için kopyaları siliyoruz

# RUH HALİ TANIMI: Valence ve Energy > 0.5 ise 1 (Mutlu), değilse 0 (Sakin/Düşük)
df['Mood_Class'] = ((df['valence'] > 0.5) & (df['energy'] > 0.5)).astype(int)

# Sayısal özellikler (Modelin kullanacağı ana veriler)
features = ['valence', 'energy', 'danceability', 'loudness', 'acousticness', 'tempo']

# Eğitim için veri örnekleme (Hızlı ve stabil sonuç için)
df_sample = df.sample(2000, random_state=42)
X = df_sample[features]
y = df_sample['Mood_Class']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=features)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=features)

# =========================================================
# 2. 6 FARKLI MODEL, GRID SEARCH VE K-FOLD CV
# =========================================================
print("🧠 2. ADIM: 6 Algoritma Eğitiliyor (Grid Search & K-Fold)...")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models_params = {
    'Random Forest': (RandomForestClassifier(random_state=42), {'n_estimators': [50, 100], 'max_depth': [5]}),
    'XGBoost': (xgb.XGBClassifier(random_state=42, eval_metric='logloss'), {'n_estimators': [50], 'learning_rate': [0.1]}),
    'LightGBM': (lgb.LGBMClassifier(random_state=42, verbosity=-1), {'n_estimators': [50], 'learning_rate': [0.1]}),
    'Logistic Regression': (LogisticRegression(random_state=42), {'C': [0.1, 1, 10]}),
    'KNN': (KNeighborsClassifier(), {'n_neighbors': [3, 5, 7]}),
    'SVM': (SVC(probability=True, random_state=42), {'C': [1, 10], 'kernel': ['rbf']})
}

best_models = {}
comparison_table = []

for name, (model, params) in models_params.items():
    gs = GridSearchCV(model, params, cv=cv, scoring='accuracy', n_jobs=-1)
    gs.fit(X_train_scaled, y_train)
    best_models[name] = gs.best_estimator_
    
    acc = accuracy_score(y_test, gs.predict(X_test_scaled))
    comparison_table.append({'Model': name, 'En İyi Parametreler': str(gs.best_params_), 'K-Fold Skoru': gs.best_score_, 'Test Skoru': acc})
    print(f"   ✅ {name} tamamlandı.")

pd.DataFrame(comparison_table).to_csv("GridSearch_Sonuclari.csv", index=False)

# =========================================================
# 3. GÖRSELLEŞTİRME (ROC, HATA MATRİSİ, SHAP)
# =========================================================
print("📊 3. ADIM: Akademik Grafikler oluşturuluyor...")

# ROC Eğrisi
plt.figure(figsize=(10, 7))
for name, model in best_models.items():
    y_proba = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X_test_scaled)
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.plot(fpr, tpr, label=f'{name} (AUC = {auc(fpr, tpr):.2f})')
plt.plot([0, 1], [0, 1], '--', color='gray')
plt.title('Modeller Arası ROC Eğrisi Karşılaştırması')
plt.legend(); plt.savefig('ROC_Egrisi.png'); plt.close()

# Hata Matrisleri
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()
for i, (name, model) in enumerate(best_models.items()):
    sns.heatmap(confusion_matrix(y_test, model.predict(X_test_scaled)), annot=True, fmt='d', cmap='Greens', ax=axes[i])
    axes[i].set_title(f'{name} Hata Matrisi')
plt.tight_layout(); plt.savefig('Hata_Matrisleri.png'); plt.close()

# SHAP Analizi (Sürüm hatasına karşı zırhlı)
print("🧬 4. ADIM: SHAP Karar Analizi yapılıyor...")
plt.figure(figsize=(8, 6))
explainer = shap.TreeExplainer(best_models['XGBoost'])
shap_values = explainer.shap_values(X_test_scaled)

# SHAP sürüm kontrolü
if isinstance(shap_values, list): shap_to_plot = shap_values[1]
elif len(np.shape(shap_values)) == 3: shap_to_plot = shap_values[:, :, 1]
else: shap_to_plot = shap_values

shap.summary_plot(shap_to_plot, X_test_scaled, show=False)
plt.title('SHAP Analizi: Özelliklerin Karar Üzerindeki Etkisi')
plt.savefig('SHAP_Analizi.png', bbox_inches='tight'); plt.close()

# =========================================================
# 5. KULLANICI ŞARKI ÖNERİ SİSTEMİ (SİMÜLASYON)
# =========================================================
# Öneri sistemi için tüm veriyi KNN ile hazırlıyoruz
X_full_scaled = scaler.transform(df[features])
rec_engine = NearestNeighbors(n_neighbors=6, metric='cosine').fit(X_full_scaled)

print("\n" + "="*80)
print("🎯 GERÇEK DATA ÜZERİNDEN KULLANICI ANALİZİ VE ÖNERİSİ")
print("="*80)

user_row = df.sample(1)
user_song = user_row['track_name'].values[0]
user_artist = user_row['artists'].values[0]
user_data = user_row[features]

user_scaled = scaler.transform(user_data)
predicted_mood = best_models['XGBoost'].predict(user_scaled)[0]

print(f"👤 KULLANICI ŞU AN BU ŞARKIYI DİNLİYOR:")
print(f"   ▶️ Şarkı: {user_song} | Sanatçı: {user_artist}")
print(f"   🔢 Ses Özellikleri: {user_data.to_dict('records')[0]}")

print("\n🧠 YAPAY ZEKA MODELİ (XGBoost) YORUMU:")
if predicted_mood == 1:
    print("   👉 Bu akustik ve ritmik verilere göre kullanıcının 'MUTLU / ENERJİK' ruh halinde olduğu saptandı.")
else:
    print("   👉 Bu akustik ve ritmik verilere göre kullanıcının 'SAKİN / MELANKOLİK' ruh halinde olduğu saptandı.")

print(f"\n🎶 YAPAY ZEKA BU RUH HALİNE GÖRE ŞU 5 ŞARKIYI ÖNERİYOR:")
distances, indices = rec_engine.kneighbors(user_scaled)

for i in range(1, 6):
    idx = indices[0][i]
    print(f"   {i}. {df.iloc[idx]['track_name']} - {df.iloc[idx]['artists']} (Eşleşme Oranı: %{(1-distances[0][i])*100:.1f})")

print("="*80)
print("🎉 PROJE TAMAMLANDI! Klasöründeki ROC, Hata Matrisi ve SHAP görsellerini kontrol edebilirsin.")
print("="*80 + "\n")