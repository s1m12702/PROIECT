import pandas as pd
import numpy as np
from sklearn import svm
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV

train_data = pd.read_csv('ticdata2000.txt', sep='\t', header=None)
X_test = pd.read_csv('ticeval2000.txt', sep='\t', header=None)
y_test = pd.read_csv('tictgts2000.txt', sep='\t', header=None).iloc[:, 0]


X_train = train_data.iloc[:, :-1] 
y_train = train_data.iloc[:, -1]  

print("Configurăm grila de parametri pentru nucleul RBF...")

valori_C = [2**i for i in range(-5, 8)]
valori_gamma = [2**i for i in range(-15, 4)]

parametri = {
    'kernel': ['rbf'],
    'C': valori_C,
    'gamma': valori_gamma
}


model_base = svm.SVC()
grid_search = GridSearchCV(model_base, parametri, cv=3, n_jobs=-1, verbose=2)

print("Începem procesul de antrenare (Grid Search)...")
grid_search.fit(X_train, y_train)


print("Salvăm raportul de acuratețe pentru fiecare combinație...")
rezultate = grid_search.cv_results_

with open("rezultate_analiza_svm.txt", "w") as f:
    f.write("Raport Parametri SVM (Kernel RBF) - Proiect TIC Data 2000\n")
    f.write("-" * 50 + "\n")
    
    for acuratete, p in zip(rezultate['mean_test_score'], rezultate['params']):
        linie = f"C: {p['C']:.5f} | Gamma: {p['gamma']:.5f} | Acuratete Validare: {acuratete * 100:.2f}%\n"
        f.write(linie)
    
    f.write("-" * 50 + "\n")
    f.write(f"Cei mai buni parametri: {grid_search.best_params_}\n")


best_svm = grid_search.best_estimator_
predictii = best_svm.predict(X_test)
scor_final = accuracy_score(y_test, predictii)

print(f"\nProces finalizat!")
print(f"Acuratețea pe datele de test (ticeval): {scor_final * 100:.2f}%")

print("\nIdentificăm cei mai probabili 800 de clienți pentru campania de marketing...")

scoruri_incredere = best_svm.decision_function(X_test)
indecsi_sortati = np.argsort(scoruri_incredere)[::-1]
top_800_indecsi = indecsi_sortati[:800]

nume_fisier_800 = "top_800_clienti_target.txt"

with open(nume_fisier_800, "w") as f:
    f.write("=== TOP 800 CLIENTI PENTRU CAMPANIA DE MARKETING ===\n")
    f.write("Acesti clienti au cea mai mare probabilitate de a cumpara asigurarea de rulota.\n")
    f.write("Format: [ID Client in TICEVAL2000] -> [Scor SVM]\n\n")
    
    for i, idx in enumerate(top_800_indecsi):
        scor = scoruri_incredere[idx]
        id_client_uman = idx + 1 
        f.write(f"Prioritate {i+1}: Clientul ID {id_client_uman} (Scor certitudine: {scor:.4f})\n")

print(f"Succes! Lista celor 800 de ținte a fost generată și salvată în '{nume_fisier_800}'.")

print("Analizam profilul socio-demografic si traducem variabilele...")

nume_coloane = {}
try:
    with open("dictionary.txt", "r", encoding="latin-1") as f:
        for linie in f:
            parti = linie.strip().split()
            # Căutăm doar liniile care încep cu un număr (1 la 86)
            if len(parti) >= 3 and parti[0].isdigit():
                numar_coloana = int(parti[0])
                if numar_coloana <= 86:
                    index_python = numar_coloana - 1  # Scădem 1 pentru că Python numără de la 0
                    nume_scurt = parti[1]
                    descriere = " ".join(parti[2:]).replace("see L0", "").replace("see L1", "").replace("see L2", "").replace("see L3", "").replace("see L4", "").strip()
                    nume_coloane[index_python] = f"{nume_scurt} ({descriere})"
except FileNotFoundError:
    print("Avertisment: Fisierul dictionary.txt nu a fost gasit! Ne bazam doar pe numere de coloane.")

cumparatori = train_data[train_data.iloc[:, 85] == 1].iloc[:, :43]
ne_cumparatori = train_data[train_data.iloc[:, 85] == 0].iloc[:, :43]

diferenta = cumparatori.mean() - ne_cumparatori.mean()
top_dif = diferenta.sort_values(ascending=False).head(10)

with open("analiza_socio_demografica.txt", "w", encoding="utf-8") as f:
    f.write("=== ANALIZA SOCIO-DEMOGRAFICĂ: CUMPĂRĂTORI VS RESTUL ===\n")
    f.write("Trăsăturile de mai jos îi definesc cel mai bine pe cumpărătorii de asigurări pentru rulote:\n\n")
    
    for col, scor in top_dif.items():
        nume_variabila = nume_coloane.get(col, f"Coloana {col + 1}")
        f.write(f"-> {nume_variabila}\n")
        f.write(f"   Diferență medie: +{scor:.4f}\n\n")