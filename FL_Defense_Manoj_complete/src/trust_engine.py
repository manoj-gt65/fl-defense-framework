"""
=============================================================
  MODULE 1: Dynamic Trust Validation Engine
=============================================================
  Paper : Lightweight Adaptive Trust-Based Poisoning Defense
          Framework for Federated IoT Networks
  Team  : Manoj M, K.P.V. Pinkey Roshan,
          Subha Sree V, Vasanth Ram R
  Dept  : ECE, Meenakshi College of Engineering,
          Anna University, Chennai
=============================================================

WHAT THIS FILE DOES:
  - Assigns a trust score to every IoT client device
  - Updates score every round based on performance
  - Flags suspicious clients
  - Permanently blocks consistently malicious clients

FORMULA (from paper):
  T(i,r) = alpha * T(i,r-1)  +  (1 - alpha) * P(i,r)
            ^^^^^^^^^^^^^^^^^^     ^^^^^^^^^^^^^^^^^^
            Past history weight    Current performance
=============================================================
"""


class TrustEngine:
    def __init__(self,
                 num_clients,
                 alpha=0.7,
                 theta_low=0.4,
                 theta_block=0.25,
                 block_streak=3):
        """
        Parameters:
        -----------
        num_clients  : Total number of IoT clients
        alpha        : History weight (0.7 = trust past more)
        theta_low    : Below this → client is flagged suspicious
        theta_block  : Below this for block_streak rounds → permanently blocked
        block_streak : How many consecutive bad rounds before permanent ban
        """
        self.alpha        = alpha
        self.theta_low    = theta_low
        self.theta_block  = theta_block
        self.block_streak = block_streak

        # Start everyone with perfect trust score of 1.0
        self.trust_scores     = {i: 1.0 for i in range(num_clients)}

        # Track how many consecutive bad rounds each client has
        self.low_trust_streak = {i: 0   for i in range(num_clients)}

        # Set of permanently blocked client IDs
        self.blocked_clients  = set()

        # Full history of trust scores per client (for graph)
        self.history = {i: [1.0] for i in range(num_clients)}

    # ----------------------------------------------------------
    def compute_performance_score(self, client_loss, global_loss):
        """
        Calculate how good a client's update was this round.

        Logic:
          - If client loss is LOWER than global → good update → high score
          - If client loss is HIGHER than global → bad update → low score
          - Malicious clients have very high loss after poisoning

        Returns: float between 0.0 and 1.0
        """
        if global_loss < 1e-8:
            return 0.5  # Avoid division by zero

        ratio = client_loss / global_loss
        # Clamp score between 0 and 1
        score = max(0.0, min(1.0, 1.0 - (ratio - 1.0) * 0.5))
        return round(score, 4)

    # ----------------------------------------------------------
    def update_trust(self, client_id, performance_score):
        """
        Apply the trust update formula from the paper:
          T(i,r) = alpha * T(i,r-1) + (1 - alpha) * P(i,r)

        Then check if client should be flagged or permanently blocked.

        Returns: new trust score (float)
        """
        # Blocked clients stay blocked — no update needed
        if client_id in self.blocked_clients:
            return 0.0

        old_trust = self.trust_scores[client_id]

        # ── Core formula from paper ──────────────────────────
        new_trust = (self.alpha * old_trust +
                     (1 - self.alpha) * performance_score)
        # ─────────────────────────────────────────────────────

        self.trust_scores[client_id] = round(new_trust, 4)
        self.history[client_id].append(round(new_trust, 4))

        # ── Check for permanent block ────────────────────────
        if new_trust < self.theta_block:
            self.low_trust_streak[client_id] += 1
            if self.low_trust_streak[client_id] >= self.block_streak:
                self.blocked_clients.add(client_id)
                print(f"      🚫 Client {client_id} PERMANENTLY BLOCKED "
                      f"(trust={new_trust:.3f})")
        else:
            # Reset streak if client behaves well
            self.low_trust_streak[client_id] = 0

        return new_trust

    # ----------------------------------------------------------
    def is_flagged(self, client_id):
        """Returns True if client trust is below theta_low"""
        return self.trust_scores.get(client_id, 0) < self.theta_low

    def is_blocked(self, client_id):
        """Returns True if client is permanently banned"""
        return client_id in self.blocked_clients

    def get_active_clients(self, all_clients):
        """Return clients that are not blocked and not flagged"""
        return [c for c in all_clients
                if not self.is_blocked(c) and not self.is_flagged(c)]

    def print_status(self):
        """Print current trust scores for all clients"""
        print("      Trust Scores → ", end="")
        for cid, score in self.trust_scores.items():
            status = "🚫" if self.is_blocked(cid) else \
                     "⚠️ " if self.is_flagged(cid) else "✅"
            print(f"C{cid}:{score:.2f}{status}", end="  ")
        print()
