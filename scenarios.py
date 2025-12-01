# scenarios.py
import matplotlib.pyplot as plt
import numpy as np
import random
from environment import DynamicGridWorld
from agent import QLearningAgent
from visualizer import create_grid, draw_agent, plot_state_values


def set_display_speed():
    """Demande la vitesse d'animation"""
    while True:
        print("\n" + "-"*50)
        speed = input("Vitesse d'affichage :\n"
                      "  1 → Très lent (parfait pour observer chaque pas)\n"
                      "  2 → Lent\n"
                      "  3 → Normal (recommandé)\n"
                      "  4 → Rapide\n"
                      "  5 → Très rapide (presque instantané)\n"
                      "→ Ton choix (1-5, Entrée = 3) : ").strip()
        if speed == "": 
            return 0.05
        if speed in "12345":
            delays = {1: 0.35, 2: 0.18, 3: 0.05, 4: 0.01, 5: 0.001}
            return delays[int(speed)]
        print("Choix invalide !")


def ask_show_values(episode):
    """Demande si on veut voir la carte de valeurs maintenant"""
    while True:
        rep = input(f"\nÉpisode {episode} terminé → Voir la carte de valeurs d'état MAINTENANT ? (o/N) : ").strip().lower()
        if rep in ['o', 'oui', 'y', 'yes']:
            return True
        elif rep in ['', 'n', 'non', 'no']:
            return False


def run_fixed_goal():
    print("\n" + "="*70)
    print(" SCÉNARIO 1 : Goal FIXE à (4,4) – Apprentissage classique")
    print("="*70)
    pause_time = set_display_speed()

    env = DynamicGridWorld()
    agent = QLearningAgent(env, alpha=0.1, gamma=0.95, epsilon=0.9)

    fig, ax = plt.subplots(figsize=(7, 7))
    plt.ion()

    rewards = []

    for episode in range(1, 701):
        state = env.reset(goal=(4, 4))
        total_reward = 0
        steps = 0

        while steps < 100:
            action = agent.choose_action(state)
            next_state, reward, done = env.step(state, action)
            agent.update(state, action, reward, next_state, done)

            state = next_state
            total_reward += reward
            steps += 1

            create_grid(ax, env)
            draw_agent(ax, state, color='red')
            ax.set_title(f"[Goal Fixe] Épisode {episode} | Pas {steps} | R {total_reward:+.2f} | ε {agent.epsilon:.3f}")
            plt.pause(pause_time)

            if done:
                break

        rewards.append(total_reward)
        agent.decay_epsilon(decay_rate=0.995, min_epsilon=0.01)

        if episode % 50 == 0:
            avg50 = np.mean(rewards[-50:])
            print(f"\nÉpisode {episode:3d} → Récompense {total_reward:6.2f} | Moyenne 50 ép. {avg50:6.2f}")

            # Early stopping + affichage à la demande
            if avg50 > 8.5:
                print("Convergence détectée ! Arrêt automatique.")
                if ask_show_values(episode):
                    plt.ioff()
                    plot_state_values(agent, title=f"VALEURS FINALES – Goal Fixe (épisode {episode})")
                    plt.ion()
                break

            if ask_show_values(episode):
                plt.ioff()
                plot_state_values(agent, title=f"Valeurs à l'épisode {episode} – Goal Fixe")
                plt.ion()  # on reprend l'animation

    plt.ioff()
    plt.show()
    plot_state_values(agent, title="VALEURS D'ÉTAT FINALES – Goal Fixe")
    return agent


def run_user_defined_goal():
    print("\n" + "="*70)
    print(" SCÉNARIO 2 : Tu choisis le goal à chaque épisode")
    print("="*70)
    pause_time = set_display_speed()

    env = DynamicGridWorld()
    agent = QLearningAgent(env, alpha=0.15, gamma=0.95, epsilon=0.8)

    fig, ax = plt.subplots(figsize=(7, 7))
    plt.ion()

    for episode in range(1, 401):
        print(f"\n{'─'*20} Épisode {episode} {'─'*20}")
        while True:
            try:
                inp = input("Goal (x,y) ou 'r' pour aléatoire : ").strip()
                if inp.lower() == 'r':
                    candidates = [(x, y) for x in range(5) for y in range(5)
                                  if (x, y) not in env.obstacles and (x, y) != env.start_pos]
                    goal = random.choice(candidates)
                    print(f"Goal aléatoire → {goal}")
                else:
                    x, y = map(int, inp.split(','))
                    goal = (x, y)
                    if not (0 <= x <= 4 and 0 <= y <= 4) or goal in env.obstacles:
                        raise ValueError
                env.set_goal(goal)
                break
            except:
                print("Invalide ! x,y entre 0 et 4, pas d'obstacle.")

        state = env.reset()
        total_reward = 0
        steps = 0

        while steps < 150:
            action = agent.choose_action(state)
            next_state, reward, done = env.step(state, action)
            agent.update(state, action, reward, next_state, done)

            state = next_state
            total_reward += reward
            steps += 1

            create_grid(ax, env)
            draw_agent(ax, state, color='red')
            ax.set_title(f"[Ton Goal → {goal}] Épisode {episode} | Pas {steps} | R {total_reward:+.2f}")
            plt.pause(pause_time)

            if done:
                print(f"Goal {goal} atteint en {steps} étapes !")
                break

        agent.decay_epsilon(decay_rate=0.99, min_epsilon=0.05)

        if episode % 50 == 0:
            if ask_show_values(episode):
                plt.ioff()
                plot_state_values(agent, title=f"Valeurs à l'épisode {episode} – Goal choisi")
                plt.ion()

    plt.ioff()
    plt.show()
    plot_state_values(agent, title="VALEURS FINALES – Goal choisi par l'utilisateur")
    return agent


def run_moving_goal():
    print("\n" + "="*70)
    print(" SCÉNARIO 3 : Goal bouge à chaque épisode (non-stationnaire)")
    print("="*70)
    pause_time = set_display_speed()

    env = DynamicGridWorld()
    agent = QLearningAgent(env, alpha=0.2, gamma=0.95, epsilon=1.0)

    fig, ax = plt.subplots(figsize=(7, 7))
    plt.ion()

    rewards = []

    for episode in range(1, 801):
        env.move_goal_randomly()
        state = env.reset()
        total_reward = 0
        steps = 0

        while steps < 150:
            action = agent.choose_action(state)
            next_state, reward, done = env.step(state, action)
            agent.update(state, action, reward, next_state, done)

            state = next_state
            total_reward += reward
            steps += 1

            create_grid(ax, env, highlight_goal=env.goal_pos)
            draw_agent(ax, state, color='red')
            ax.set_title(f"[Goal Mobile @ {env.goal_pos}] Épisode {episode} | Pas {steps} | R {total_reward:+.2f}")
            plt.pause(pause_time)

            if done:
                break

        rewards.append(total_reward)
        agent.decay_epsilon(decay_rate=0.998, min_epsilon=0.1)

        if episode % 50 == 0:
            avg = np.mean(rewards[-50:]) if len(rewards) >= 50 else np.mean(rewards)
            print(f"\nÉpisode {episode:3d} → Goal {env.goal_pos} | R {total_reward:6.2f} | Moy. 50: {avg:6.2f}")

            if ask_show_values(episode):
                plt.ioff()
                plot_state_values(agent, title=f"Valeurs à l'épisode {episode} – Goal Mobile")
                plt.ion()

    plt.ioff()
    plt.show()
    plot_state_values(agent, title="VALEURS FINALES – Goal Mobile (non-stationnaire)")
    return agent