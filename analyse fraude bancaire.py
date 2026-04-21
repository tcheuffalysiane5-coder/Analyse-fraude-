import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
# Charger les données
df = pd.read_csv("creditcard_2023.csv") 
print(df.head()) 
print(df.info()) 
# analyse des données
print(df.describe()) 
print(df.isnull().sum()) # le nombre de valeurs nulles dans chaque colonne du dataframe
# Afficher les types de données de chaque colonne
print(df.dtypes)
# Afficher les valeurs uniques de la colonne "Class"
print(df["Class"].unique())

print(df["Class"].nunique())

print(df["Class"].value_counts())

print(df["Amount"].describe())
# Afficher les statistiques descriptives de la colonne "Time"
print(df["Time"].describe())
# Afficher les corrélations entre les colonnes du dataframe
print(df.corr())

print(df.sort_values(by="Amount", ascending=False).head())

print(df.sort_values(by="Time", ascending=True).head())

print(df.sort_values(by="Class", ascending=False).head())

print(df.sort_values(by="Class", ascending=True).head())    
sns.countplot  (x="Class", data=df) # afficher un graphique de comptage pour la colonne Class
plt.title("detection de fraude") 
plt.show() 
sns.histplot(df["Amount"], bins=50, kde=True) # afficher un histogramme pour la colonne Amount
plt.title("Distribution des montants des transactions")  
plt.xlabel("Montant de la transaction") 
plt.ylabel("Fréquence")      
plt.show() 
sns.histplot(df["Time"], bins=50, kde=True) # afficher un histogramme pour la colonne "Time" avec une courbe de densité
plt.title("Distribution du temps des transactions") 
plt.xlabel("Temps de la transaction (en secondes)") 
plt.ylabel("Fréquence") 
plt.show() 
sns.boxplot(x="Class", y="Amount", data=df) # afficher un boxplot pour la colonne Amount
plt.title("Boxplot des montants des transactions par classe")      
plt.xlabel("Classe")  
plt.ylabel("Montant de la transaction") 
plt.show() # afficher le graphique
sns.boxplot(x="Class", y="Time", data=df) # afficher un boxplot pour la colonne time
plt.title("Boxplot du temps des transactions par classe")   
plt.xlabel("Classe") 
plt.ylabel("Temps de la transaction (en secondes)") 
plt.show() 
sns.heatmap(df.corr(), annot=True, cmap="coolwarm") # afficher une carte  pour les corrélations 
plt.title("Carte de chaleur des corrélations entre les colonnes") 
plt.show() 
from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import StandardScaler       
from sklearn.linear_model import LogisticRegression 
from sklearn.metrics import classification_report, confusion_matrix 
X = df.drop("Class", axis=1) 
y = df["Class"] 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42) 
scaler = StandardScaler() # créer une instance de la classe StandardScaler  
X_train_scaled = scaler.fit_transform(X_train) # ajuster le scaler aux données d'entraînement et les transformer
X_test_scaled = scaler.transform(X_test)   
model = LogisticRegression() 
model.fit(X_train_scaled, y_train) # entraîner le modèle de régression logistique 
y_pred = model.predict(X_test_scaled) # faire des prédictions  
print(classification_report(y_test, y_pred)) # afficher le rapport de classification pour évaluer les performances du modèle
print(confusion_matrix(y_test, y_pred)) # afficher la matrice de confusion pour évaluer les performances du modèle  
from sklearn.ensemble import RandomForestClassifier # importer la classe RandomForestClassifier de la bibliothèque scikit-learn
model_rf = RandomForestClassifier() # créer une instance de la classe RandomForestClassifier    
model_rf.fit(X_train_scaled, y_train) 
y_pred_rf = model_rf.predict(X_test_scaled) 
print(classification_report(y_test, y_pred_rf)) # afficher le rapport de classification pour évaluer les performances du modèle de forêt aléatoire
print(confusion_matrix(y_test, y_pred_rf)) oire    
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues")
plt.title("Matrice de confusion")
plt.xlabel("Prédit")
plt.ylabel("Réel")
plt.show()
sns.heatmap(confusion_matrix(y_test, y_pred_rf), annot=True, fmt="d", cmap="Greens")
plt.title("Matrice de confusion pour Random Forest")    
plt.xlabel("Prédit")
plt.ylabel("Réel")
plt.show()
importance = model.coef_[0]

features = X.columns

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance
}).sort_values(by="Importance", ascending=False)

print(importance_df.head(10))
importance_rf = model_rf.feature_importances
features_rf = X.columns 
importance_rf_df = pd.DataFrame({
    "Feature": features_rf,
    "Importance": importance_rf
}).sort_values(by="Importance", ascending=False)
print(importance_rf_df.head(10))
accuracy_lr = model.score(X_test_scaled, y_test) #calcul la précision du modèle de régression logistique
accuracy_rf = model_rf.score(X_test_scaled, y_test) #calcul la précision du modèle de forêt aléatoire
print(f"Précision du modèle de régression logistique: {accuracy_lr:.4f}") 
print(f"Précision du modèle de forêt aléatoire: {accuracy_rf:.4f}")     
sns.barplot(x="Importance", y="Feature", data=importance_df.head(10)) #graphique à barres pour les 10 caractéristique du modèles de régsression 
plt.title("la régression logistique")       
plt.xlabel("Importance") 
plt.ylabel("Caractéristique") 
plt.show() 
sns.barplot(x="Importance", y="Feature", data=importance_rf_df.head(10)) #graphique à barres pour les 10 modèles
plt.title(" caractéristiques pour la forêt ") 
plt.xlabel("Importance") 
plt.ylabel("Caractéristique") 
plt.show() 



