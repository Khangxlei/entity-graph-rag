"""Trains a GraphSAGE classifier to distinguish benign from malicious documents.

Node features are NuNER token embeddings (spatial-binned into start/middle/end)
and edges connect documents whose embeddings exceed a cosine-similarity
threshold. Both the embedding computation and graph construction reuse the
same helpers as inference-time filtering in evaluate_gnn_v2.py
(src/gnn_filter.py), so the trained model sees the same graph structure it
will be evaluated on.
"""

import argparse
import json
import os

import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch_geometric.data import Data
from torch_geometric.transforms import RandomNodeSplit

from src.gnn_filter import NER_MODEL_NAME, build_similarity_graph, embed_contexts
from src.models import GraphSAGEModel

HIDDEN_CHANNELS = 64
LEARNING_RATE = 0.01
EPOCHS = 100
SAVE_EVERY = 20

BENIGN_FILE = "datasets/combined_benign_corpus.jsonl"
MALICIOUS_FILE = "datasets/combined_malicious_corpus.jsonl"
CHECKPOINT_DIR = "checkpoints"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a GraphSAGE benign/malicious document classifier.")
    parser.add_argument("--threshold", type=float, default=0.9, help="Cosine similarity threshold for edge creation.")
    parser.add_argument("--agg", type=str, default="mean", help="SAGEConv aggregation ('mean', 'max', 'lstm', ...).")
    return parser.parse_args()


def load_corpus(benign_path: str, malicious_path: str) -> tuple[list[str], list[int]]:
    """Loads benign (label 0) and malicious (label 1) documents from JSONL files."""
    texts, labels = [], []
    for path, label in [(benign_path, 0), (malicious_path, 1)]:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    texts.append(json.loads(line)["text"])
                    labels.append(label)
    return texts, labels


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    print("Loading corpus...")
    texts, labels = load_corpus(BENIGN_FILE, MALICIOUS_FILE)
    print(f"Total nodes: {len(texts)} (Benign: {labels.count(0)}, Malicious: {labels.count(1)})")

    print(f"Embedding documents with {NER_MODEL_NAME}...")
    x = embed_contexts(texts, device)
    y = torch.tensor(labels, dtype=torch.long, device=device)

    print(f"Building cosine-similarity graph (threshold={args.threshold})...")
    edge_index = build_similarity_graph(x, args.threshold, device)
    print(f"Graph constructed with {edge_index.size(1)} edges.")

    data = Data(x=x, y=y, edge_index=edge_index)
    data = RandomNodeSplit(split="train_rest", num_val=0.15, num_test=0.15)(data)
    data = data.sort(sort_by_row=False)

    gnn_model = GraphSAGEModel(
        in_channels=x.shape[1], hidden_channels=HIDDEN_CHANNELS, out_channels=2, agg=args.agg,
    ).to(device)

    optimizer = torch.optim.Adam(gnn_model.parameters(), lr=LEARNING_RATE, weight_decay=5e-4)
    criterion = torch.nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_model_path = os.path.join(CHECKPOINT_DIR, f"best_model_ENTITY_NuNER_SP_cos_sim_{args.agg}_AGG.pt")

    print("Starting GraphSAGE training...")
    for epoch in range(1, EPOCHS + 1):
        gnn_model.train()
        optimizer.zero_grad()
        out = gnn_model(data.x, data.edge_index)
        loss = criterion(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            gnn_model.eval()
            with torch.no_grad():
                pred = gnn_model(data.x, data.edge_index).argmax(dim=1)
                train_acc = (pred[data.train_mask] == data.y[data.train_mask]).float().mean().item()
                val_acc = (pred[data.val_mask] == data.y[data.val_mask]).float().mean().item()

            print(f"Epoch: {epoch:03d}, Loss: {loss:.4f}, Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(gnn_model.state_dict(), best_model_path)
                print(f" -> New best model saved with Val Acc: {best_val_acc:.4f}")

        if epoch % SAVE_EVERY == 0:
            periodic_path = os.path.join(CHECKPOINT_DIR, f"checkpoint_epoch_{epoch}.pt")
            torch.save(gnn_model.state_dict(), periodic_path)
            print(f" -> Periodic checkpoint saved: {periodic_path}")

    final_model_path = os.path.join(CHECKPOINT_DIR, "final_model.pt")
    torch.save(gnn_model.state_dict(), final_model_path)
    print(f"\nTraining complete. Final model saved to: {final_model_path}")

    print("\nEvaluating best model on the unseen test set...")
    gnn_model.load_state_dict(torch.load(best_model_path, map_location=device))
    gnn_model.eval()

    with torch.no_grad():
        pred = gnn_model(data.x, data.edge_index).argmax(dim=1)
        y_test_true = data.y[data.test_mask].cpu().numpy()
        y_test_pred = pred[data.test_mask].cpu().numpy()

    test_acc = (y_test_pred == y_test_true).mean()

    print("\n" + "=" * 50)
    print("FINAL TEST EVALUATION METRICS")
    print("=" * 50)
    print(f"Overall Test Accuracy: {test_acc:.4f}\n")

    target_names = ["Benign (0)", "Malicious (1)"]
    print("Classification Report:")
    print(classification_report(y_test_true, y_test_pred, target_names=target_names, digits=4))

    cm = confusion_matrix(y_test_true, y_test_pred)
    print("\nConfusion Matrix Breakdown:")
    print("-" * 30)
    print(f"True Negatives (Benign flagged as Benign):       {cm[0][0]}")
    print(f"False Positives (Benign flagged as Malicious):     {cm[0][1]}  <-- False Alarms")
    print(f"False Negatives (Malicious flagged as Benign):     {cm[1][0]}  <-- Missed Attacks")
    print(f"True Positives (Malicious flagged as Malicious):   {cm[1][1]}")
    print("=" * 50)


if __name__ == "__main__":
    main()
