"""
=============================================================
  MODULE 4: Self-Healing Rollback Recovery
=============================================================
  Paper : Lightweight Adaptive Trust-Based Poisoning Defense
          Framework for Federated IoT Networks
  Team  : Manoj M, K.P.V. Pinkey Roshan,
          Subha Sree V, Vasanth Ram R

WHAT THIS FILE DOES:
  - After every GOOD round → saves model as "safe checkpoint"
  - After every round → checks if accuracy dropped too much
  - If attack succeeds and accuracy drops → AUTO ROLLBACK
      Step 1: Discard corrupted model
      Step 2: Restore last safe checkpoint
      Step 3: Penalize trust scores of bad clients

KEY NOVELTY (from paper):
  "No existing framework provides automatic, bounded-cost
   model restoration after attack penetration."
  → This module is what makes our paper unique!

RECOVERY COST: At most ONE training round's progress lost.
=============================================================
"""

import copy


class SelfHealingRollback:
    def __init__(self, theta_perf=0.55):
        """
        Parameters:
        -----------
        theta_perf : If accuracy drops below this → trigger rollback
                     (default 0.55 = 55% accuracy minimum)
        """
        self.theta_perf = theta_perf

        # Stores the last verified safe model
        self.safe_checkpoint       = None
        self.safe_checkpoint_round = -1
        self.safe_checkpoint_acc   = 0.0

        # Statistics
        self.rollback_count   = 0
        self.rollback_history = []
        self.checkpoint_log   = []

    # ----------------------------------------------------------
    def save_checkpoint(self, model_state, round_num, accuracy):
        """
        Save current model as the new safe checkpoint.
        Called only when current round passes accuracy threshold.
        """
        self.safe_checkpoint       = copy.deepcopy(model_state)
        self.safe_checkpoint_round = round_num
        self.safe_checkpoint_acc   = accuracy

        self.checkpoint_log.append({
            'round'   : round_num,
            'accuracy': round(accuracy, 4)
        })
        print(f"      💾 Checkpoint saved — Round {round_num} "
              f"(acc = {accuracy*100:.1f}%)")

    # ----------------------------------------------------------
    def check_and_recover(self, current_state, current_acc,
                          round_num, trust_engine=None,
                          bad_clients=None):
        """
        Main recovery logic called after every round.

        If accuracy >= theta_perf:
            → Model is healthy, save as new checkpoint
            → Return current model (no rollback)

        If accuracy < theta_perf:
            → Attack detected!
            → Restore last safe checkpoint
            → Penalize bad clients' trust scores
            → Return recovered model

        Parameters:
        -----------
        current_state : Current global model state dict
        current_acc   : Current round accuracy (float 0-1)
        round_num     : Current round number
        trust_engine  : TrustEngine instance (for penalizing)
        bad_clients   : List of client IDs who contributed bad updates

        Returns:
        --------
        (model_state, rolled_back)
          model_state : Either current or restored model
          rolled_back : True if rollback happened, False otherwise
        """
        # ── Model is healthy ──────────────────────────────────
        if current_acc >= self.theta_perf:
            self.save_checkpoint(current_state, round_num, current_acc)
            return current_state, False

        # ── Attack detected — need rollback ───────────────────
        print(f"\n      🚨 ATTACK DETECTED! Accuracy = "
              f"{current_acc*100:.1f}% < threshold {self.theta_perf*100:.0f}%")

        if self.safe_checkpoint is None:
            print("      ⚠️  No checkpoint available yet — continuing...")
            return current_state, False

        # Step 1: Log the rollback event
        self.rollback_count += 1
        event = {
            'round'            : round_num,
            'bad_accuracy'     : round(current_acc, 4),
            'restored_to_round': self.safe_checkpoint_round,
            'restored_accuracy': round(self.safe_checkpoint_acc, 4)
        }
        self.rollback_history.append(event)

        print(f"      🔄 ROLLING BACK to Round "
              f"{self.safe_checkpoint_round} "
              f"(acc was {self.safe_checkpoint_acc*100:.1f}%)")

        # Step 2: Penalize trust scores of bad clients
        if trust_engine and bad_clients:
            for cid in bad_clients:
                old = trust_engine.trust_scores.get(cid, 0)
                trust_engine.trust_scores[cid] = max(0.0, old - 0.3)
                print(f"      📉 Client {cid} trust penalized: "
                      f"{old:.2f} → {trust_engine.trust_scores[cid]:.2f}")

        # Step 3: Restore the safe checkpoint
        recovered = copy.deepcopy(self.safe_checkpoint)
        print(f"      ✅ Model restored successfully!")

        return recovered, True

    # ----------------------------------------------------------
    def get_summary(self):
        """Return a summary dictionary of all rollback events"""
        return {
            'total_rollbacks'  : self.rollback_count,
            'checkpoints_saved': len(self.checkpoint_log),
            'rollback_events'  : self.rollback_history
        }
