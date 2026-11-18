# Experiment decisions

- Validation games use seeds 1000–1049. Final evaluation games use 10000–10099. This gives checkpoints comparable validation games and keeps the final evaluation separate from policy selection.
- Five policy replicates use seeds 0–4. Repeating optimization and exploration on each seed makes training variability visible. The random baseline uses the same replicate IDs and an independent action generator per game.
- Width strings list the hidden layers in order, so `64-32` means a 64-unit layer followed by a 32-unit layer. Run IDs include the experiment, width string, and seed so run records can be joined across analysis stages.
- Score is the number of foods eaten. Checkpoint evaluation chooses the action with the greatest predicted value. The random baseline samples all three actions uniformly. This gives the comparison a consistent metric independent of the reward used during learning.
- The baseline uses a provisional 100-move starvation cap. The reference pilot will select the final cap using validation only. If the cap changes, both baseline splits will be regenerated under the final rules.
