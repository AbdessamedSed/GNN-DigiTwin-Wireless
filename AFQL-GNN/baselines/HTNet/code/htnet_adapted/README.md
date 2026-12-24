# HTNet adapté — GNN-DigiTwin-Wireless

Implémentation indépendante de HTNet pour la prédiction du throughput DL individuel sur les mêmes données que WirelessNet/AFQL-GNN.

## Entrées réellement utilisées

- Flow/STA (4) : packet size, packet interval, packet loss, HARQ error rate.
- gNB/AP (7) : queue size, active DL flows, TX power, active DL UEs, scheduler, cell throughput DL et UL.
- Arête UE-gNB (4) : SINR DL, SINR UL, distance, vitesse.
- gNB-gNB : relation structurelle, aucune feature numérique ajoutée.
- Cible : throughput DL individuel en bps.
- Les champs de délai ne sont jamais lus.

Les deux débits agrégés de cellule sont conservés dans la campagne principale. Utiliser `--without-cell-throughput` pendant le prétraitement pour l'ablation anti-fuite.

## Architecture conservée de HTNet

Relation-specific edge-aware graph attention pour `STA->AP`, `AP->STA` et `AP->AP`; mise à jour des arêtes; agrégation par attention; Jumping Knowledge; LSTM causal; projection linéaire et Softplus. La configuration `H00_original_anchor` reprend les hyperparamètres structurants du code officiel (2 couches, 128 dimensions, une tête, LSTM à 2 couches, LR 1e-3, RMSE).

## Protocole

- `snapshot` : compatible avec la première campagne WirelessNet (seed 42, 70/15/15). Pour réutiliser exactement des IDs existants, fournir `--split-file` à `run.py`.
- `simulation` : split final par simulations complètes, sans chevauchement temporel.
- La comparaison principale utilise `sequence-length 1`, donc exactement l'information du snapshot courant comme WirelessNet. `sequence-length 5` est une ablation temporelle séparée et ne doit pas être mélangée au tableau principal.
- Normalisation calculée uniquement sur le train; aucun clipping.
- Sélection du checkpoint et du meilleur grid point : Acc@10 validation maximale, puis MAE validation minimale.
- MAE/RMSE/R² utilisent toutes les cibles, y compris zéro. MAPE et Acc@10 utilisent les cibles strictement supérieures à `relative_eps_bps` (1 bps par défaut); les effectifs sont enregistrés.

## Exécution rapide sur le serveur

```bash
cd ~/GNN-DigiTwin-Wireless
source .venv/bin/activate

# Copier le dossier htnet_adapted à la racine du dépôt, puis :
python -m htnet_adapted.sanity_check --device cuda

python -m htnet_adapted.preprocessing \
  --dataset-root ~/omnet/GNN-DigiTwin-Wireless-merge \
  --cache-root htnet_cache \
  --scenarios SC01 SC02 SC03 SC04 SC05 SC06 SC07 \
  --sample-period 0.5 --min-time 0.6 --max-time 119.1

# Pilote fidèle à la configuration officielle sur SC01
python -m htnet_adapted.run \
  --cache-root htnet_cache --scenario SC01 \
  --output runs_htnet_full/pilot/SC01/H00_original_anchor \
  --protocol snapshot --sequence-length 1 \
  --hidden 128 --layers 2 --heads 1 --lstm-layers 2 \
  --dropout 0 --lr 0.001 --loss rmse \
  --epochs 20 --patience 7 --batch-size 32 --device cuda
```

## Grid Search en tmux

```bash
tmux new -s htnet_grid
cd ~/GNN-DigiTwin-Wireless
source .venv/bin/activate

python -m htnet_adapted.grid \
  --cache-root htnet_cache \
  --output-root runs_htnet_full/grid_all \
  --protocol snapshot --sequence-length 1 \
  --scenarios SC01 SC02 SC03 SC04 SC05 SC06 SC07 \
  --epochs 150 --patience 25 --batch-size 32 --num-workers 4 \
  2>&1 | tee runs_htnet_full/grid_all/grid.log

# Détacher : Ctrl-b puis d
# Reprendre : tmux attach -t htnet_grid
```

Si les partitions exactes de WirelessNet existent déjà, ajouter par exemple :

```bash
  --split-template 'runs_wirelessnet_full/splits/{scenario}.json'
```

Le chargeur accepte JSON, NPZ ou PT, avec des IDs ou des indices `train/val/test` (`valid` et `validation` sont aussi reconnus).

Le lanceur est reprenable : avec `--resume`, tout `result.json` marqué `complete` est ignoré.

## Split final par simulation

```bash
python -m htnet_adapted.grid \
  --cache-root htnet_cache \
  --output-root runs_htnet_simulation_split/grid_all \
  --protocol simulation --sequence-length 1 \
  --scenarios SC01 SC02 SC03 SC04 SC05 SC06 SC07 \
  --epochs 150 --patience 25 --batch-size 32
```

## Résumés

```bash
python -m htnet_adapted.summarize --root runs_htnet_full/grid_all
```

Fichiers produits : `all_grid_results.csv`, `best_per_scenario.csv`, `global_ranking.csv`, `global_winner_test_results.csv`. Chaque run contient aussi `config.json`, `scaler.json`, `best.pt`, `history.csv`, `predictions.npz` et `result.json` avec MAE, RMSE, MAPE, R², Acc@10, paramètres, durée/epoch, temps d'inférence, mémoire GPU, nombre de fenêtres et de flows.

## Ablation sans débits de cellule

Utiliser un cache séparé pour éviter d'écraser la campagne principale :

```bash
python -m htnet_adapted.preprocessing \
  --dataset-root ~/omnet/GNN-DigiTwin-Wireless-merge \
  --cache-root htnet_cache_no_cell_thr \
  --scenarios SC01 SC02 SC03 SC04 SC05 SC06 SC07 \
  --sample-period 0.5 --without-cell-throughput
```

## Ablation temporelle HTNet (à reporter séparément)

```bash
python -m htnet_adapted.grid \
  --cache-root htnet_cache \
  --output-root runs_htnet_temporal5/grid_all \
  --protocol simulation --sequence-length 5 \
  --scenarios SC01 SC02 SC03 SC04 SC05 SC06 SC07 \
  --epochs 150 --patience 25 --batch-size 32
```

