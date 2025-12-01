# GridWorld Q-Learning Dynamics

Comparaison du comportement d'un agent Q-Learning dans 3 environnements de difficulté croissante :

1. **Goal fixe** → convergence rapide et politique optimale  
2. **Goal choisi par l'utilisateur** → apprentissage de la généralisation  
3. **Goal mobile** → environnement non-stationnaire (pas de convergence)

## Fonctionnalités
- Affichage en temps réel avec Matplotlib
- Vitesse d'animation réglable
- Carte de valeurs d'état à la demande (touche `o`)
- Early stopping intelligent (scénario 1)

## Lancer le projet
```bash
pip install numpy matplotlib
python run.py