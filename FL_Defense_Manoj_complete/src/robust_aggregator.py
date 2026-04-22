"""
=============================================================
  MODULE 3: Lightweight Robust Aggregation
=============================================================
  Paper : Lightweight Adaptive Trust-Based Poisoning Defense
          Framework for Federated IoT Networks
  Team  : Manoj M, K.P.V. Pinkey Roshan,
          Subha Sree V, Vasanth Ram R

WHAT THIS FILE DOES:
  Stage 1 → Cosine Similarity Filter
    - Check if client's update direction matches global model
    - Malicious updates go OPPOSITE direction → sim = -1.0 → REJECT

  Stage 2 → Trimmed Mean Aggregation
    - After filtering, remove extreme top & bottom values
    - Average the remaining middle values safely

FORMULAS (from paper):
  Cosine: sim(ui, G) = (ui · G) / (||ui|| × ||G||)
  Trimmed Mean: Average of middle (n - 2k) values
=============================================================
"""

import torch
import torch.nn.functional as F
import copy


class RobustAggregator:
    def __init__(self, theta_sim=0.3, trim_fraction=0.2):
        """
        Parameters:
        -----------
        theta_sim     : Minimum cosine similarity to accept update
                        (updates below this are poisoned)
        trim_fraction : Fraction to trim from top & bottom (k%)
        """
        self.theta_sim     = theta_sim
        self.trim_fraction = trim_fraction

        # Track statistics
        self.total_accepted = 0
        self.total_rejected = 0

    # ----------------------------------------------------------
    def _flatten(self, state_dict):
        """
        Flatten all model parameters into one long 1D tensor.
        Example: model with layers [256, 128, 10] → one vector of 394 values
        """
        return torch.cat([
            param.data.view(-1).float()
            for param in state_dict.values()
        ])

    # ----------------------------------------------------------
    def cosine_filter(self, client_updates, global_state):
        """
        STAGE 1: Cosine Similarity Filtering

        For each client update, compute angle between:
          - Client's update vector
          - Current global model vector

        If angle is too large (sim < theta_sim) → REJECT (poisoned)
        If angle is small (sim >= theta_sim)    → ACCEPT (clean)

        A poisoned update that flips signs has sim = -1.0
        A clean update aligned with global has sim close to +1.0
        """
        global_flat = self._flatten(global_state)
        accepted    = []
        rejected    = []

        for (client_id, update) in client_updates:
            update_flat = self._flatten(update)

            # ── Cosine similarity formula ────────────────────
            sim = F.cosine_similarity(
                update_flat.unsqueeze(0),
                global_flat.unsqueeze(0)
            ).item()
            # ─────────────────────────────────────────────────

            if sim >= self.theta_sim:
                accepted.append((client_id, update, sim))
                self.total_accepted += 1
            else:
                rejected.append((client_id, round(sim, 4)))
                self.total_rejected += 1
                print(f"      ❌ Client {client_id} REJECTED "
                      f"(cosine sim = {sim:.3f} < {self.theta_sim})")

        return accepted, rejected

    # ----------------------------------------------------------
    def trimmed_mean(self, accepted_updates):
        """
        STAGE 2: Coordinate-wise Trimmed Mean

        For each parameter dimension:
          1. Sort values from all accepted clients
          2. Remove top k% and bottom k% (trim)
          3. Average the remaining middle values

        This removes any extreme values that slipped through Stage 1.
        """
        if not accepted_updates:
            return None

        # Stack all updates: shape = (num_clients, num_params)
        all_flat = torch.stack([
            self._flatten(upd) for _, upd, _ in accepted_updates
        ])

        n = all_flat.shape[0]
        k = max(1, int(n * self.trim_fraction))

        if n <= 2 * k:
            # Too few clients to trim — just average all
            aggregated = all_flat.mean(dim=0)
        else:
            # Sort each parameter across clients
            sorted_vals, _ = torch.sort(all_flat, dim=0)
            # Remove k from top and k from bottom
            trimmed = sorted_vals[k : n - k, :]
            aggregated = trimmed.mean(dim=0)

        return aggregated

    # ----------------------------------------------------------
    def aggregate(self, client_updates, global_model_state):
        """
        Full 2-stage aggregation pipeline:
          Stage 1: Cosine Similarity Filter → remove obvious attacks
          Stage 2: Trimmed Mean → safely average remaining updates

        Returns:
        --------
        new_state : Updated global model state dict
        accepted  : List of accepted (client_id, update, sim)
        rejected  : List of rejected (client_id, sim)
        """
        # ── Stage 1 ──────────────────────────────────────────
        accepted, rejected = self.cosine_filter(
            client_updates, global_model_state
        )

        if not accepted:
            print("      ⚠️  No updates accepted! Keeping current model.")
            return global_model_state, [], rejected

        # ── Stage 2 ──────────────────────────────────────────
        aggregated_flat = self.trimmed_mean(accepted)

        # Reconstruct state dict from flat aggregated tensor
        new_state = {}
        idx = 0
        for key, param in global_model_state.items():
            size          = param.numel()
            new_state[key] = aggregated_flat[idx : idx + size].reshape(param.shape)
            idx           += size

        return new_state, accepted, rejected
