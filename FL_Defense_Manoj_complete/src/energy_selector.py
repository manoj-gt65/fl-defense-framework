"""
=============================================================
  MODULE 2: Energy-Aware Client Selection
=============================================================
  Paper : Lightweight Adaptive Trust-Based Poisoning Defense
          Framework for Federated IoT Networks
  Team  : Manoj M, K.P.V. Pinkey Roshan,
          Subha Sree V, Vasanth Ram R

WHAT THIS FILE DOES:
  - Simulates battery level of each IoT device
  - Computes composite score = trust + energy combined
  - Only selects devices above the threshold to participate
  - Prevents exhausted devices from wasting bandwidth

FORMULA (from paper):
  S(i,r) = beta * T(i,r)  +  (1 - beta) * E(i,r)
            ^^^^^^^^^^^^^      ^^^^^^^^^^^^^^^
            Trust portion      Battery portion
=============================================================
"""

import random


class EnergyAwareSelector:
    def __init__(self,
                 num_clients,
                 beta=0.6,
                 theta_sel=0.45,
                 seed=42):
        """
        Parameters:
        -----------
        num_clients : Total IoT devices
        beta        : Weight for trust (0.6 = trust matters 60%)
        theta_sel   : Minimum composite score to be selected
        seed        : Random seed for reproducibility
        """
        self.beta      = beta
        self.theta_sel = theta_sel

        random.seed(seed)

        # Simulate initial battery levels (50% to 100%)
        self.battery = {
            i: round(random.uniform(0.5, 1.0), 2)
            for i in range(num_clients)
        }

        # Track selection history
        self.selection_history = []

    # ----------------------------------------------------------
    def drain_battery(self, client_id, amount=0.06):
        """
        Simulate battery draining after each training round.
        IoT devices lose battery every time they participate.
        """
        self.battery[client_id] = round(
            max(0.05, self.battery[client_id] - amount), 2
        )

    def recharge_battery(self, client_id, amount=0.12):
        """
        Simulate occasional recharge (solar, plug-in, etc.)
        """
        self.battery[client_id] = round(
            min(1.0, self.battery[client_id] + amount), 2
        )

    # ----------------------------------------------------------
    def composite_score(self, client_id, trust_score):
        """
        Compute selection score using paper formula:
          S(i,r) = beta * T(i,r) + (1 - beta) * E(i,r)

        Returns: float between 0.0 and 1.0
        """
        energy = self.battery[client_id]
        score  = self.beta * trust_score + (1 - self.beta) * energy
        return round(score, 4)

    # ----------------------------------------------------------
    def select_clients(self, candidate_clients, trust_scores):
        """
        Select clients whose composite score >= theta_sel.

        Parameters:
        -----------
        candidate_clients : List of client IDs to evaluate
        trust_scores      : Dict of {client_id: trust_score}

        Returns:
        --------
        selected : List of selected client IDs
        scores   : Dict of {client_id: composite_score}
        """
        selected = []
        scores   = {}

        for cid in candidate_clients:
            trust = trust_scores.get(cid, 0.5)
            score = self.composite_score(cid, trust)
            scores[cid] = score

            if score >= self.theta_sel:
                selected.append(cid)

            # Drain battery for all who attempted
            self.drain_battery(cid)

        self.selection_history.append(selected.copy())
        return selected, scores

    # ----------------------------------------------------------
    def print_battery_status(self):
        """Print current battery levels for all clients"""
        print("      Battery Levels → ", end="")
        for cid, level in self.battery.items():
            bar = "🔋" if level > 0.6 else "🪫"
            print(f"C{cid}:{level:.0%}{bar}", end="  ")
        print()
