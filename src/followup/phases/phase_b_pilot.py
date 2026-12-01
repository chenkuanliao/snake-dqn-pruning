"""Phase B pilot: choose the group-lasso strength on separate pilot seeds.

Seeds 100-102 are disjoint from the main seeds. For each lambda, train a
group-lasso reference, cut it once to 16-8 by group norm with bias
compensation, and fine-tune. The chosen lambda maximizes mean validation
score after fine-tuning; held-out scores play no part.
"""

from .common import REF_STEPS, TARGETS, ft_config, ref_job

PHASE = "phase_b_pilot"
SEEDS = [100, 101, 102]
LAMBDAS = {"lam1em4": 1e-4, "lam3em4": 3e-4, "lam1em3": 1e-3, "lam3em3": 3e-3}


def jobs():
    out = []
    for code, lam in LAMBDAS.items():
        for seed in SEEDS:
            out.append(ref_job(seed, name=f"glref_{code}", gl_lambda=lam))
            out.append({"type": "prune", "name": f"gl_{code}_16-8_s{seed}", "parent": f"glref_{code}_s{seed}",
                        "parent_budget": REF_STEPS, "stages": [
                            {"arch": "16-8", "method": "group", "bias_comp": True,
                             "config": ft_config(seed, "16-8", TARGETS["16-8"], "hi", seed * 100 + 50)}]})
    return out
