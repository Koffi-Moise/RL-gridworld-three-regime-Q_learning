# run.py
from scenarios import run_fixed_goal, run_user_defined_goal, run_moving_goal

def main():
    print(" GRIDWORLD Q-LEARNING – 3 SCÉNARIOS ")
    print("Analyse du comportement face à un objectif fixe / choisi / mobile\n")

    while True:
        print("Choisis un scénario :")
        print("  1 → Goal fixe (classique)")
        print("  2 → Tu choisis le goal à chaque épisode")
        print("  3 → Goal qui bouge aléatoirement")
        print("  0 → Quitter")
        choice = input("\n→ ")

        if choice == "1":
            run_fixed_goal()
        elif choice == "2":
            run_user_defined_goal()
        elif choice == "3":
            run_moving_goal()
        elif choice == "0":
            break
        else:
            print("Choix invalide")

        print("\n" + "─"*60)

if __name__ == "__main__":
    main()