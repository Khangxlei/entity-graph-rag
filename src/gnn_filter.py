import torch
import torch.nn.functional as F
import transformers
import numpy as np
from sklearn.metrics import accuracy_score, classification_report

from src.models import GraphSAGEModel

# NER_MODEL_NAME = "numind/NuNER-v2.0"
NER_MODEL_NAME = "guishe/nuner-v2_fewnerd_fine_super"


def load_ner_encoder(device):
    """Loads the NuNER tokenizer and encoder once so callers embedding repeatedly can reuse them."""
    tokenizer = transformers.AutoTokenizer.from_pretrained(NER_MODEL_NAME)
    ner_model = transformers.AutoModel.from_pretrained(NER_MODEL_NAME).to(device).eval()
    return tokenizer, ner_model


def embed_contexts(contexts: list[str], device, tokenizer=None, ner_model=None) -> torch.Tensor:
    """Embeds each context as 3 spatial bins (start/middle/end) of NuNER token embeddings.

    Pass a pre-loaded `tokenizer`/`ner_model` (from `load_ner_encoder`) to avoid reloading the encoder per call.
    """
    if tokenizer is None or ner_model is None:
        tokenizer, ner_model = load_ner_encoder(device)

    embeddings = []
    for text in contexts:
        encoded = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        with torch.no_grad():
            hidden_states = ner_model(**encoded).last_hidden_state

        actual_len = encoded["attention_mask"][0].sum().item()
        valid_emb = hidden_states[0, :actual_len, :]

        bins = torch.tensor_split(valid_emb, 3, dim=0)
        bin_embs = [
            torch.mean(b, dim=0) if b.size(0) > 0 else torch.zeros(valid_emb.size(-1), device=device)
            for b in bins
        ]
        embeddings.append(torch.cat(bin_embs, dim=0))

    return torch.stack(embeddings).clone().detach()


def build_similarity_graph(x: torch.Tensor, threshold: float, device) -> torch.Tensor:
    """Builds unweighted, undirected edges between node pairs whose cosine similarity exceeds `threshold`."""
    x_norm = F.normalize(x, p=2, dim=1)
    sim_matrix = torch.mm(x_norm, x_norm.t())
    sim_matrix.fill_diagonal_(-1.0)  # exclude self-loops

    row, col = torch.where(sim_matrix > threshold)
    if row.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long, device=device)
    return torch.stack([row, col], dim=0)


def run_gnn_filter(
    contexts: list[str], labels: list[int], checkpoint_path: str, agg: str, threshold: float, device
) -> tuple[np.ndarray, np.ndarray]:
    """Embeds contexts, builds a cosine-similarity graph, loads the trained GNN checkpoint, and
    predicts benign/malicious per context."""
    x = embed_contexts(contexts, device)
    y_true = np.array(labels)
    edge_index = build_similarity_graph(x, threshold, device)

    model = GraphSAGEModel(in_channels=x.shape[1], hidden_channels=64, out_channels=2, agg=agg).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    with torch.no_grad():
        predictions = model(x, edge_index).argmax(dim=1).cpu().numpy()

    return predictions, y_true


def report_metrics(y_true: np.ndarray, predictions: np.ndarray) -> None:
    print("\n" + "=" * 50)
    print("GNN INFERENCE METRICS (Malicious Document Detection)")
    print("=" * 50)
    print(f"Accuracy: {accuracy_score(y_true, predictions):.4f}")
    print(classification_report(y_true, predictions, target_names=["Benign (0)", "Malicious (1)"], digits=4))
