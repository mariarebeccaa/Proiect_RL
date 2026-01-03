# 🚗 Q-Learning Highway Traffic Navigation

Proiect de Reinforcement Learning care antrenează un agent să navigheze în trafic dens pe autostradă folosind algoritmul Q-Learning.

## 📋 Cerințe

> ⚠️ **IMPORTANT**: Proiectul funcționează doar cu **Python 3.13**. Nu folosiți Python 3.14, deoarece există incompatibilități cu librăriile necesare (în special Gymnasium și Highway-env).

### Versiuni Necesare:
- Python 3.13.x
- pip (instalat automat cu Python)

## 🚀 Instalare și Configurare

### 1. Verifică versiunea de Python

```powershell
python --version
```

Ar trebui să vezi `Python 3.13.x`. Dacă ai Python 3.14, dezinstalează-l și instalează Python 3.13 de pe [python.org](https://www.python.org/downloads/).

### 2. Clonează repository-ul

```powershell
git clone https://github.com/mariarebeccaa/Proiect_RL.git
cd Proiect_RL
```

### 3. Creează un mediu virtual (recomandat)

```powershell
python -m venv .venv
```

### 4. Activează mediul virtual

**Windows PowerShell:**
```powershell
.\.venv\Scripts\Activate.ps1
```

**Windows CMD:**
```cmd
.venv\Scripts\activate.bat
```

**Linux/Mac:**
```bash
source .venv/bin/activate
```

### 5. Instalează dependențele

```powershell
pip install -r requirements.txt
```

## 🎮 Utilizare

### Pasul 1: Antrenează Agentul

Deschide fișierul [`joc.py`](joc.py) și decomentează linia de antrenament în secțiunea `if __name__ == "__main__"`:

```python
if __name__ == "__main__":
    # Pasul A: Antrenăm
    train_q_learning(episodes=3000)  # <-- Decomentează această linie
    
    # Pasul B & C: Comentate deocamdată
    # ...
```

Apoi rulează:

```powershell
python joc.py
```

⏱️ **Durată**: ~10-30 minute (depinde de procesorul tău). La final se va salva fișierul `q_table_student1.pkl`.

### Pasul 2: Evaluează Performanța

După antrenament, comentează antrenamentul și decomentează evaluarea:

```python
if __name__ == "__main__":
    # Pasul A: Antrenăm (comentat acum)
    # train_q_learning(episodes=3000)
    
    # Pasul B: Evaluăm performanța
    try:
        with open("q_table_student1.pkl", "rb") as f:
            q_table = pickle.load(f)
        metrics = evaluate_agent(q_table, num_episodes=20)  # <-- Decomentează
    except FileNotFoundError:
        print("Nu am găsit tabelul antrenat. Rulează antrenamentul mai întâi!")
```

Rulează din nou:

```powershell
python joc.py
```

Vei vedea un raport cu metrici și un scor de la 1 la 10.

### Pasul 3: Vezi Agentul în Acțiune (Opțional)

Pentru a vizualiza agentul conducând, decomentează:

```python
if __name__ == "__main__":
    # ...
    
    # Pasul C: Testăm vizual
    test_agent()  # <-- Decomentează această linie
```

Rulează:

```powershell
python joc.py
```

Se va deschide o fereastră unde poți vedea mașina conducând în timp real.

Studentul 1: Arhitectul Mediului și Algoritmul Clasic

Configurarea Mediului: Instalarea și modificarea HighwayEnv pentru a crea scenariul de „trafic dens”.



Implementare Algoritm 1 (Tabular): Implementarea Q-Learning sau SARSA.



Notă: Va trebui să discretizezi spațiul de stări (care este continuu în simulator) pentru a funcționa cu un tabel Q. Aceasta este o provocare „medie” foarte utilă pentru înțelegerea conceptelor de bază.


Documentare: Secțiunea de "Environment Design" din raport.
