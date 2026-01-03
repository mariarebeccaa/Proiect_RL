import gymnasium as gym
import highway_env
import numpy as np
import random
import pickle  # Pentru salvarea tabelului Q la final

# ==========================================
# PARTEA 1: ARHITECTUL (Configurarea Mediului)
# ==========================================

def make_env():
    # Creăm mediul de autostradă
    env = gym.make("highway-v0", render_mode = 'human') # 'human' ca să vezi ce se întâmplă. Pentru viteză, poți șterge render_mode.
    
    # Aici setăm scenariul de "Trafic Dens"
    env.unwrapped.configure({
        "lanes_count": 4,           # 4 Benzi
        "vehicles_count": 50,       # 50 de mașini (Aici e densitatea!)
        "duration": 40,             # Cât durează o cursă (secunde)
        "observation": {
            "type": "Kinematics",
            "vehicles_count": 5,    # Agentul vede doar cele mai apropiate 5 mașini
            "features": ["presence", "x", "y", "vx", "vy"],
            "absolute": False,      # Coordonate relative față de noi
            "order": "sorted"
        },
        "action": {
            "type": "DiscreteMetaAction", # Acțiuni simple: Stânga, Dreapta, Accelerare, Frână, Nimic
        }
    })
    return env

# ==========================================
# PARTEA 2: DISCRETIZAREA (Traducerea pentru Tabel)
# ==========================================

def discretize_observation(observation, n_bins=10):
    """
    Transformă numerele complexe (ex: distanța 10.43m) în categorii simple pentru tabelul Q.
    Fără asta, tabelul ar fi infinit.
    """
    # observation este o matrice cu 5 mașini. O aplatizăm (o facem un șir lung de numere)
    flat_obs = observation.flatten()
    
    # Împărțim valorile în categorii (binning). 
    # Ex: tot ce e între 0 și 1 devine 0, între 1 și 2 devine 1 etc.
    discretized = np.round(flat_obs * n_bins).astype(int)
    
    # Returnăm o tuplă (care poate fi folosită ca cheie în dicționar/tabel)
    return tuple(discretized)

# ==========================================
# PARTEA 3: ALGORITMUL Q-LEARNING
# ==========================================

def train_q_learning(episodes=3000): # <--- AM CRESCUT LA 3000
    # IMPORTANT: render_mode=None face antrenamentul de 100x mai rapid!
    env = gym.make("highway-v0", render_mode=None) 
    
    # Re-configurăm mediul aici (trebuie făcut și aici dacă nu folosim make_env cu render)
    env.unwrapped.configure({
        "lanes_count": 4,
        "vehicles_count": 50,
        "duration": 40,
        "observation": {
            "type": "Kinematics",
            "vehicles_count": 5,
            "features": ["presence", "x", "y", "vx", "vy"],
            "absolute": False,
            "order": "sorted"
        },
        "action": {
            "type": "DiscreteMetaAction",
        }
    })
    
    q_table = {}

    alpha = 0.1
    gamma = 0.9
    epsilon = 1.0
    # Scădem epsilon mult mai lent. 
    # Formula: vrei ca epsilon să ajungă la minim cam pe la jumătatea antrenamentului.
    epsilon_decay = 0.9995 
    min_epsilon = 0.05

    print(f"🚀 Începe antrenamentul serios ({episodes} episoade)... Ia-ți o cafea.")

    for episode in range(episodes):
        obs, info = env.reset()
        state = discretize_observation(obs)
        done = False
        truncated = False
        total_reward = 0

        while not (done or truncated):
            if state not in q_table:
                q_table[state] = np.zeros(env.action_space.n)

            if random.uniform(0, 1) < epsilon:
                action = env.action_space.sample()
            else:
                action = np.argmax(q_table[state])

            next_obs, reward, done, truncated, info = env.step(action)
            next_state = discretize_observation(next_obs)

            if next_state not in q_table:
                q_table[next_state] = np.zeros(env.action_space.n)

            old_value = q_table[state][action]
            next_max = np.max(q_table[next_state])
            
            new_value = old_value + alpha * (reward + gamma * next_max - old_value)
            q_table[state][action] = new_value

            state = next_state
            total_reward += reward

        # Scădere epsilon
        epsilon = max(min_epsilon, epsilon * epsilon_decay)
        
        # Printează progresul la fiecare 100 de episoade, nu la 10
        if episode % 100 == 0:
            print(f"Episod {episode}/{episodes} | Reward: {total_reward:.1f} | Epsilon: {epsilon:.4f}")

    print("Antrenament complet! ✅")
    env.close()
    
    with open("q_table_student1.pkl", "wb") as f:
        pickle.dump(q_table, f)
    print("Tabelul Q a fost salvat.")
    return q_table

# ==========================================
# PARTEA 4: TESTARE (Vedem cum conduce)
# ==========================================

def test_agent():
    print("\n🎥 Rulăm un test cu agentul antrenat...")
    
    # Încărcăm tabelul antrenat
    try:
        with open("q_table_student1.pkl", "rb") as f:
            q_table = pickle.load(f)
    except FileNotFoundError:
        print("Nu am găsit tabelul antrenat. Rulează antrenamentul mai întâi!")
        return

    env = make_env()
    obs, info = env.reset()
    state = discretize_observation(obs)
    done = False
    truncated = False

    while not (done or truncated):
        env.render() # Aici e obligatoriu să vedem
        
        # Dacă știe situația, alege cea mai bună acțiune, altfel merge random
        if state in q_table:
            action = np.argmax(q_table[state])
        else:
            action = env.action_space.sample()
            
        obs, reward, done, truncated, info = env.step(action)
        state = discretize_observation(obs)

    env.close()

if __name__ == "__main__":
    # Pasul A: Antrenăm (comentează linia asta după ce ai antrenat o dată, ca să nu reiei de la zero)
    # train_q_learning(episodes=100) 
    
    # Pasul B: Testăm
    test_agent()