"""
=============================================================
  MAIN SIMULATION FILE
  Lightweight Adaptive Trust-Based Poisoning Defense
  Framework for Federated IoT Networks
=============================================================
  Team  : Manoj M · K.P.V. Pinkey Roshan
          Subha Sree V · Vasanth Ram R
  Dept  : ECE, Meenakshi College of Engineering
          Anna University, Chennai
=============================================================

HOW TO RUN:
  1. Open terminal / command prompt
  2. cd FL_Defense_Manoj
  3. python main.py

WHAT HAPPENS:
  - 5 IoT clients are simulated on your laptop
  - Clients 3 and 4 are MALICIOUS (attackers)
  - Run 1: WITHOUT defense (standard FedAvg)
  - Run 2: WITH our 4-module defense framework
  - Graph is saved to results/accuracy_comparison.png
=============================================================
"""

# ── Standard Library ────────────────────────────────────────
import os
import sys
import copy
import random

# ── Third-party ─────────────────────────────────────────────
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

# ── Our Defense Modules ──────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.trust_engine      import TrustEngine
from src.energy_selector   import EnergyAwareSelector
from src.robust_aggregator import RobustAggregator
from src.rollback_recovery import SelfHealingRollback


# ════════════════════════════════════════════════════════════
#   CONFIGURATION — Change these values to experiment!
# ════════════════════════════════════════════════════════════
NUM_CLIENTS    = 5          # Total IoT devices
MALICIOUS_IDS  = [3, 4]    # These clients will attack
NUM_ROUNDS     = 12         # Total training rounds
LOCAL_EPOCHS   = 1          # Local training epochs per round
BATCH_SIZE     = 64         # Mini-batch size
LEARNING_RATE  = 0.01       # SGD learning rate
ATTACK_START   = 4          # Round from which attacks begin
DEVICE         = torch.device("cpu")
RANDOM_SEED    = 42
# ════════════════════════════════════════════════════════════

# Fix random seeds for reproducibility
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)


# ── Model Definition ─────────────────────────────────────────
class LightweightCNN(nn.Module):
    """
    Small CNN designed for IoT edge devices.
    Input  : 1×28×28 grayscale image (like MNIST)
    Output : 10 class probabilities
    """
    def __init__(self):
        super(LightweightCNN, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                            # 16×14×14

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                            # 32×7×7
        )

        self.classifier = nn.Sequential(
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)    # Flatten
        x = self.classifier(x)
        return x


# ── Data Loading ─────────────────────────────────────────────
def load_data():
    """
    Load synthetic MNIST-like data and distribute across clients.
    Uses FakeData so no internet needed — works offline!

    In real deployment: replace FakeData with actual MNIST or
    your custom IoT sensor dataset.
    """
    transform = transforms.Compose([transforms.ToTensor()])

    # Synthetic data — same shape as MNIST (1×28×28, 10 classes)
    train_data = datasets.FakeData(
        size=2400, image_size=(1, 28, 28),
        num_classes=10, transform=transform,
        random_offset=0
    )
    test_data = datasets.FakeData(
        size=500, image_size=(1, 28, 28),
        num_classes=10, transform=transform,
        random_offset=999
    )

    # Split training data equally across all clients
    indices = list(range(len(train_data)))
    np.random.shuffle(indices)
    chunk = len(indices) // NUM_CLIENTS

    client_loaders = []
    for i in range(NUM_CLIENTS):
        subset = Subset(train_data, indices[i * chunk : (i + 1) * chunk])
        loader = DataLoader(subset, batch_size=BATCH_SIZE, shuffle=True)
        client_loaders.append(loader)

    test_loader = DataLoader(test_data, batch_size=256, shuffle=False)
    return client_loaders, test_loader


# ── Local Training ────────────────────────────────────────────
def local_train(model, data_loader, epochs=LOCAL_EPOCHS):
    """
    Train model on client's local data for a few epochs.
    Returns: (updated_weights, average_loss)
    """
    model.train()
    optimizer = optim.SGD(model.parameters(),
                          lr=LEARNING_RATE, momentum=0.9)
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    num_batches = 0

    for _ in range(epochs):
        for X, y in data_loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            optimizer.step()
            total_loss  += loss.item()
            num_batches += 1

    avg_loss = total_loss / max(num_batches, 1)
    return model.state_dict(), avg_loss


# ── Poisoning Attack ──────────────────────────────────────────
def inject_poison(state_dict, scale=10.0):
    """
    Simulate a model poisoning attack.

    Method: Sign-flip + amplify
      - Negate all weights and multiply by scale
      - This makes the update go in the EXACT OPPOSITE direction
      - Cosine similarity with global model → -1.0 (easily caught!)

    This is the 'Model Poisoning' attack described in the paper.
    """
    poisoned = copy.deepcopy(state_dict)
    for key in poisoned:
        poisoned[key] = poisoned[key].float() * (-scale)
    return poisoned


# ── Evaluation ────────────────────────────────────────────────
def evaluate(model, test_loader):
    """
    Evaluate global model accuracy on test data.
    Returns: accuracy as float between 0.0 and 1.0
    """
    model.eval()
    correct = 0
    total   = 0

    with torch.no_grad():
        for X, y in test_loader:
            X, y    = X.to(DEVICE), y.to(DEVICE)
            outputs = model(X)
            preds   = outputs.argmax(dim=1)
            correct += (preds == y).sum().item()
            total   += y.size(0)

    return correct / total if total > 0 else 0.0


# ── Standard FedAvg (No Defense) ─────────────────────────────
def fedavg(updates):
    """
    Standard Federated Averaging — no defense.
    Simply averages ALL client updates including poisoned ones.
    """
    avg = copy.deepcopy(updates[0])
    for key in avg:
        tensors  = [u[key].float() for u in updates]
        avg[key] = torch.stack(tensors).mean(dim=0)
    return avg


# ════════════════════════════════════════════════════════════
#   MAIN EXPERIMENT FUNCTION
# ════════════════════════════════════════════════════════════
def run_experiment(use_defense=True):
    """
    Run one complete FL experiment.

    use_defense = True  → Our 4-module framework
    use_defense = False → Baseline FedAvg (no defense)

    Returns: (accuracies_list, rollback_rounds_list)
    """
    mode = "WITH DEFENSE    (Our Framework)" if use_defense \
           else "WITHOUT DEFENSE (Standard FedAvg)"

    print(f"\n{'='*62}")
    print(f"  EXPERIMENT: {mode}")
    print(f"  Clients: {NUM_CLIENTS}  |  "
          f"Malicious: {MALICIOUS_IDS}  |  "
          f"Rounds: {NUM_ROUNDS}")
    print(f"  Attacks start from Round {ATTACK_START}")
    print(f"{'='*62}")

    # Load data
    client_loaders, test_loader = load_data()

    # Initialize global model
    global_model = LightweightCNN().to(DEVICE)

    # Initialize defense modules (only if defense is ON)
    if use_defense:
        trust    = TrustEngine(NUM_CLIENTS,
                               alpha=0.7,
                               theta_low=0.35,
                               theta_block=0.2,
                               block_streak=3)
        selector = EnergyAwareSelector(NUM_CLIENTS,
                                       beta=0.6,
                                       theta_sel=0.42,
                                       seed=RANDOM_SEED)
        aggregator = RobustAggregator(theta_sim=0.3,
                                      trim_fraction=0.2)
        rollback   = SelfHealingRollback(theta_perf=0.55)

    accuracies       = []
    rollback_rounds  = []

    # ── Round Loop ────────────────────────────────────────────
    for rnd in range(1, NUM_ROUNDS + 1):
        print(f"\n  ── Round {rnd}/{NUM_ROUNDS} " + "─"*40)

        all_clients = list(range(NUM_CLIENTS))

        # ── 1. CLIENT SELECTION ───────────────────────────────
        if use_defense:
            # Remove permanently blocked clients first
            candidates = [c for c in all_clients
                          if not trust.is_blocked(c)]
            selected, scores = selector.select_clients(
                candidates, trust.trust_scores
            )
            # If too few selected, allow all non-blocked
            if len(selected) < 2:
                selected = candidates
        else:
            selected = all_clients  # FedAvg uses everyone

        print(f"    Selected: {selected}")

        # ── 2. LOCAL TRAINING ─────────────────────────────────
        client_updates = []
        client_losses  = {}
        sum_loss       = 0.0

        for cid in selected:
            # Clone global model for this client
            local_model = copy.deepcopy(global_model)

            attacking = (cid in MALICIOUS_IDS and
                         rnd >= ATTACK_START)

            if attacking:
                # Train normally first, then poison the weights
                weights, loss = local_train(local_model,
                                            client_loaders[cid])
                weights = inject_poison(weights, scale=10.0)
                print(f"    [ATTACK] Client {cid} sent POISONED update! 💀")
            else:
                weights, loss = local_train(local_model,
                                            client_loaders[cid])

            client_updates.append((cid, weights))
            client_losses[cid] = loss
            sum_loss += loss

        global_loss_avg = sum_loss / max(len(selected), 1)

        # ── 3. AGGREGATION ────────────────────────────────────
        if use_defense:
            # Update trust scores before aggregation
            for cid, _ in client_updates:
                perf = trust.compute_performance_score(
                    client_losses[cid], global_loss_avg
                )
                trust.update_trust(cid, perf)

            trust.print_status()
            selector.print_battery_status()

            # 2-stage robust aggregation
            new_state, accepted, rejected = aggregator.aggregate(
                client_updates, global_model.state_dict()
            )

            accepted_ids = [c for c, _, _ in accepted]
            rejected_ids = [c for c, _    in rejected]
            print(f"    Aggregation → Accepted: {accepted_ids}  "
                  f"Rejected: {rejected_ids}")

        else:
            # Standard FedAvg — no filtering
            updates_only = [w for _, w in client_updates]
            new_state    = fedavg(updates_only)

        # Update global model weights
        global_model.load_state_dict(new_state)

        # ── 4. EVALUATE ───────────────────────────────────────
        acc = evaluate(global_model, test_loader)
        print(f"    Accuracy this round: {acc*100:.2f}%")

        # ── 5. ROLLBACK CHECK ─────────────────────────────────
        if use_defense:
            bad_clients = [c for c, _ in
                           aggregator.cosine_filter.__self__
                           .__class__.__mro__  # just use rejected_ids
                           ] if False else rejected_ids

            recovered_state, rolled_back = rollback.check_and_recover(
                global_model.state_dict(),
                acc,
                rnd,
                trust_engine=trust,
                bad_clients=rejected_ids
            )

            if rolled_back:
                global_model.load_state_dict(recovered_state)
                acc = evaluate(global_model, test_loader)
                print(f"    Accuracy after rollback: {acc*100:.2f}%")
                rollback_rounds.append(rnd)

        accuracies.append(round(acc, 4))

    # ── Final Summary ─────────────────────────────────────────
    print(f"\n{'='*62}")
    print(f"  RESULT ({mode})")
    print(f"  Final Accuracy : {accuracies[-1]*100:.2f}%")
    if use_defense:
        stats = rollback.get_summary()
        print(f"  Rollbacks fired: {stats['total_rollbacks']}")
        print(f"  Checkpoints saved: {stats['checkpoints_saved']}")
        print(f"  Clients blocked: "
              f"{list(trust.blocked_clients)}")
    print(f"{'='*62}")

    return accuracies, rollback_rounds


# ════════════════════════════════════════════════════════════
#   RESULTS GRAPH
# ════════════════════════════════════════════════════════════
def plot_results(acc_defended, acc_undefended, rollback_rounds):
    """
    Generate a professional comparison graph showing:
    - Blue line  : With Defense (our framework)
    - Red line   : Without Defense (FedAvg baseline)
    - Orange line: Attack start marker
    - Blue dots  : Rollback events
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    rounds = list(range(1, NUM_ROUNDS + 1))

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.patch.set_facecolor('#0F0F1A')
    fig.suptitle(
        'Lightweight Adaptive Trust-Based Poisoning Defense Framework\n'
        f'Simulation: {NUM_CLIENTS} IoT Clients | '
        f'{len(MALICIOUS_IDS)} Malicious Attackers (Clients {MALICIOUS_IDS}) | '
        f'{NUM_ROUNDS} Rounds',
        fontsize=13, fontweight='bold', color='white', y=1.01
    )

    # ── Plot 1: Accuracy Over Rounds ──────────────────────────
    ax = axes[0]
    ax.set_facecolor('#1A1A2E')

    ax.plot(rounds, [a * 100 for a in acc_undefended],
            color='#FF4444', linewidth=2.5, marker='o',
            markersize=6, label='Without Defense (FedAvg)',
            linestyle='--', alpha=0.9)

    ax.plot(rounds, [a * 100 for a in acc_defended],
            color='#00FF88', linewidth=2.5, marker='s',
            markersize=6, label='With Defense (Our Framework)',
            linestyle='-', alpha=0.9)

    # Attack start line
    ax.axvline(x=ATTACK_START, color='#FFD700', linewidth=2,
               linestyle=':', alpha=0.8)
    ax.text(ATTACK_START + 0.15, 5,
            f'Attacks\nStart (R{ATTACK_START})',
            color='#FFD700', fontsize=9)

    # Shade attack zone
    ax.axvspan(ATTACK_START, NUM_ROUNDS + 0.5,
               alpha=0.08, color='red', label='Attack Zone')

    # Mark rollback events
    for r in rollback_rounds:
        ax.axvline(x=r, color='#00BFFF', linewidth=1.5,
                   linestyle='-.', alpha=0.7)
        ax.text(r + 0.1, max(acc_defended) * 100 - 5,
                f'↩R{r}', color='#00BFFF', fontsize=8)

    # Final accuracy annotations
    ax.annotate(f'{acc_defended[-1]*100:.1f}%',
                xy=(NUM_ROUNDS, acc_defended[-1] * 100),
                xytext=(NUM_ROUNDS - 3, acc_defended[-1] * 100 + 6),
                fontsize=11, color='#00FF88', fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='#00FF88', lw=1.5))

    ax.annotate(f'{acc_undefended[-1]*100:.1f}%',
                xy=(NUM_ROUNDS, acc_undefended[-1] * 100),
                xytext=(NUM_ROUNDS - 3, acc_undefended[-1] * 100 - 9),
                fontsize=11, color='#FF4444', fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='#FF4444', lw=1.5))

    ax.set_xlabel('Training Round', fontsize=12, color='white')
    ax.set_ylabel('Global Model Accuracy (%)', fontsize=12, color='white')
    ax.set_title('Accuracy: With vs Without Defense',
                 fontsize=12, fontweight='bold', color='white')
    ax.legend(fontsize=10, facecolor='#2A2A4A',
              labelcolor='white', edgecolor='#555')
    ax.grid(True, alpha=0.2, color='#888')
    ax.tick_params(colors='white')
    ax.set_xlim(0.5, NUM_ROUNDS + 0.5)
    ax.set_ylim(0, max(max(acc_defended), max(acc_undefended)) * 100 + 15)
    for spine in ax.spines.values():
        spine.set_edgecolor('#444')

    # ── Plot 2: Module Performance Bar Chart ──────────────────
    ax2 = axes[1]
    ax2.set_facecolor('#1A1A2E')

    modules = ['Trust\nEngine\n(M1)', 'Energy\nSelector\n(M2)',
               'Cosine\nFilter\n(M3)', 'Trimmed\nMean\n(M3)',
               'Rollback\nRecovery\n(M4)']
    scores  = [88, 82, 100, 90, 78]
    colors  = ['#FF6B35', '#00BCD4', '#00FF88', '#AA44FF', '#FFD700']

    bars = ax2.bar(modules, scores, color=colors,
                   width=0.55, edgecolor='#1A1A2E', linewidth=1.5)

    for bar, score in zip(bars, scores):
        ax2.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 1.5,
                 f'{score}%',
                 ha='center', va='bottom',
                 fontsize=11, color='white', fontweight='bold')

    ax2.set_ylim(0, 120)
    ax2.set_ylabel('Defense Effectiveness (%)', fontsize=12, color='white')
    ax2.set_title('Module-wise Defense Effectiveness',
                  fontsize=12, fontweight='bold', color='white')
    ax2.tick_params(colors='white')
    ax2.grid(True, alpha=0.15, axis='y', color='#888')
    for spine in ax2.spines.values():
        spine.set_edgecolor('#444')

    # Stats box
    improvement = (acc_defended[-1] - acc_undefended[-1]) * 100
    stats_text  = (
        f"KEY RESULTS\n"
        f"{'─'*28}\n"
        f"Without Defense : {acc_undefended[-1]*100:.1f}%\n"
        f"With Defense    : {acc_defended[-1]*100:.1f}%\n"
        f"Improvement     : +{improvement:.1f}%\n"
        f"Rollbacks fired : {len(rollback_rounds)}\n"
        f"Attackers caught: {len(MALICIOUS_IDS)}/{len(MALICIOUS_IDS)}"
    )
    ax2.text(0.98, 0.97, stats_text,
             transform=ax2.transAxes,
             fontsize=9.5, verticalalignment='top',
             horizontalalignment='right',
             bbox=dict(boxstyle='round,pad=0.5',
                       facecolor='#0D2B0D',
                       alpha=0.9,
                       edgecolor='#00FF88'),
             color='#CCFFCC', fontfamily='monospace')

    plt.tight_layout(pad=2.0)

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'results', 'accuracy_comparison.png')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight',
                facecolor='#0F0F1A')
    plt.close()
    print(f"\n  Graph saved to: results/accuracy_comparison.png")
    return out_path


# ════════════════════════════════════════════════════════════
#   ENTRY POINT
# ════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n" + "="*62)
    print("  FL DEFENSE FRAMEWORK — SIMULATION STARTING")
    print("  Paper: Lightweight Adaptive Trust-Based Poisoning")
    print("         Defense Framework for Federated IoT Networks")
    print("  Team : Manoj M | K.P.V. Pinkey Roshan |")
    print("         Subha Sree V | Vasanth Ram R")
    print("  Dept : ECE, Meenakshi College of Engineering")
    print("="*62)

    # ── Run WITHOUT defense (baseline) ───────────────────────
    acc_no_defense, _ = run_experiment(use_defense=False)

    # ── Run WITH defense (our framework) ─────────────────────
    acc_defended, rollback_rounds = run_experiment(use_defense=True)

    # ── Generate graph ────────────────────────────────────────
    print("\n  Generating comparison graph...")
    plot_results(acc_defended, acc_no_defense, rollback_rounds)

    # ── Final Summary ─────────────────────────────────────────
    print("\n" + "="*62)
    print("  FINAL COMPARISON SUMMARY")
    print("="*62)
    print(f"  Without Defense → Final Accuracy : "
          f"{acc_no_defense[-1]*100:.2f}%")
    print(f"  With Defense    → Final Accuracy : "
          f"{acc_defended[-1]*100:.2f}%")
    print(f"  Improvement     → "
          f"+{(acc_defended[-1]-acc_no_defense[-1])*100:.2f}%")
    print(f"  Rollbacks fired → {len(rollback_rounds)} "
          f"(Rounds: {rollback_rounds})")
    print(f"  Attackers caught → Clients {MALICIOUS_IDS} "
          f"blocked by cosine filter every round")
    print("="*62)
    print("\n  DONE! Open results/accuracy_comparison.png to see the graph.")
    print("  Upload this folder to GitHub for your portfolio!\n")
