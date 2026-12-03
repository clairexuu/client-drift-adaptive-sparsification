# Cheatsheet: project_paper_revised_v2.tex

- **Adaptive**: our threshold rule; a client sends 10% of coordinates if its cosine similarity with the previous global update is ≥ 0.5, else 30% (20% in round 0).
- **Matched (budget-matched fixed Top-K)**: every client sends the same fixed k each round, set to equal Adaptive's average uplink; tests whether Adaptive helps beyond total bytes.
- **IID data**: 55k images shuffled and split evenly across 5 clients; every client sees all 10 classes.
- **Label-skewed non-IID**: data sorted into 10 single-class shards, 2 per client; each client sees only 2 classes, causing client drift.
- **Uniform**: each round's budget split evenly across clients (unlike Matched, which uses one fixed quota every round).
- **Ranking rule (Eq. 4, Sec. 5.5)**: keeps the round's total budget fixed and moves ¼ of an even share between the highest- and lowest-similarity clients.
- **Aligned**: ranking where the most-aligned client gets the extra coordinates.
- **Divergent**: ranking where the least-aligned client gets the extra coordinates (same direction as Adaptive).
- **Reweight-aligned**: control with Uniform quotas that shifts aggregation weight, not coordinates, toward the most-aligned client.
- **Encoded uplink cost**: actual bytes sent per client: 8 bytes per kept coordinate (int32 index + float32 value) + 13-byte header.
- **Adaptive's budget**: per-round total budgets from Adaptive's runs in the main experiment, reused so every ablation method spends exactly Adaptive's bytes per round.
- **Reverse Adaptive**: Adaptive's own quotas reassigned so the most aligned clients get the larger ones; differs from Adaptive only in rounds where Adaptive's quotas differ.
- **Preset 30% budget**: per-round budget fixed before training at 5⌈0.30d⌉ coordinates; does not depend on Adaptive, so it also works on new seeds.
- **Divergent / aligned client**: a client whose update has low / high cosine similarity with the previous global update; "most divergent / most aligned" = the single lowest / highest one in a round.
- **d / O(d)**: d = number of model parameters (105,866); O(d) = cost grows linearly with d. Cosine similarity is O(d) (one dot product + two norms), negligible next to local training.
- **FedProx**: drift-correction method that penalizes a client's model for moving far from the global model during local training.
