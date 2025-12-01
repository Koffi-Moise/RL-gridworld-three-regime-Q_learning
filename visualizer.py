# visualizer.py
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

def create_grid(ax, env, highlight_goal=None):
    """
    Dessine la grille complète + obstacles + case spéciale
    highlight_goal : tuple (x,y) à surligner en particulier (utile quand il bouge)
    """
    ax.clear()
    size = env.size
    ax.set_xlim(0, size)
    ax.set_ylim(0, size)
    ax.set_xticks(np.arange(0, size + 1, 1))
    ax.set_yticks(np.arange(0, size + 1, 1))
    ax.grid(True, linewidth=1.5, color='gray')
    ax.set_aspect('equal')
    plt.gca().invert_yaxis()

    # Obstacles
    for (x, y) in env.obstacles:
        ax.add_patch(patches.Rectangle((x, y), 1, 1, color='black', zorder=1))

    # Case spéciale + flèche de téléportation
    ax.add_patch(patches.Rectangle((3, 1), 1, 1, facecolor='lightblue', edgecolor='blue', linewidth=2))
    ax.text(3.5, 1.5, '+5 → (3,3)', ha='center', va='center', fontsize=9, color='darkblue', fontweight='bold')
    ax.arrow(3.5, 1.5, 0, 1.5, head_width=0.15, head_length=0.2, fc='blue', ec='blue', linewidth=2)

    # Goal (dynamique)
    goal = highlight_goal if highlight_goal is not None else env.goal_pos
    ax.add_patch(patches.Rectangle(
        goal, 1, 1,
        facecolor='lime' if highlight_goal == env.goal_pos else 'yellow',
        edgecolor='red' if highlight_goal != env.goal_pos else 'green',
        linewidth=4, alpha=0.8, zorder=5
    ))
    ax.text(goal[0] + 0.5, goal[1] + 0.5, '+10', ha='center', va='center',
            fontsize=14, fontweight='bold', color='black')

    ax.set_title("GridWorld - Q-Learning", fontsize=14, pad=20)

def draw_agent(ax, pos, color='red'):
    x, y = pos
    ax.add_patch(patches.Circle((x + 0.5, y + 0.5), 0.35, color=color, zorder=10))
    # Petite flèche pour indiquer la direction (optionnel, joli)
    ax.plot(x + 0.5, y + 0.5, marker='o', markersize=15, color='white', alpha=0.6, zorder=11)

def plot_state_values(agent, title="Valeurs d'état apprises (max Q)"):
    values = np.zeros((5, 5))
    for (x, y), qvals in agent.Q.items():
        values[y, x] = max(qvals)

    plt.figure(figsize=(7, 6))
    im = plt.imshow(values, cmap='plasma', vmin=values.min(), vmax=values.max())
    plt.colorbar(im, label='Max Q-value')

    for y in range(5):
        for x in range(5):
            plt.text(x, y, f"{values[y, x]:.2f}",
                     ha='center', va='center',
                     color='white' if values[y, x] > values.mean() else 'black',
                     fontweight='bold', fontsize=10)

    plt.title(title, fontsize=16, pad=20)
    plt.axis('off')
    plt.tight_layout()
    plt.show()