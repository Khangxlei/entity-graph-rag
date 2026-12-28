# Entity-Based Graph for RAG Security

## Repository Structure

```
EG-RAG/
├── gnn_train.py                     # Trains the GraphSAGE malicious-document classifier
├── evaluate_gnn.py                  # Runs the end-to-end RAG evaluation (with/without the GNN filter)
├── run_main.py                      # Quick-start: sweeps evaluate_gnn.py over multiple models/datasets/attacks
├── src/
│   ├── gnn_filter.py                # NuNER embeddings, similarity-graph construction, GNN inference
│   ├── models.py                    # GraphSAGE model definition
│   ├── data.py                      # Dataset loading / context pool assembly
│   ├── retrieval.py                 # Contriever-based reranking
│   ├── generation.py                # LLM loading + response generation (Llama/Qwen/Mistral/GPT-4o)
│   └── utils.py                     # Response cleaning/scoring helpers
├── datasets/                        # Input corpora and query sets (see Data and Code Availability)
├── checkpoints/                     # Trained GNN checkpoints (created by the training script)
└── results/                         # Evaluation outputs
```

## Setup

Requires Python 3.10+ and (recommended) a CUDA-capable GPU.

```bash
pip install torch torch_geometric transformers scikit-learn beir openai numpy bitsandbytes accelerate
```

If you plan to evaluate with `--model_name gpt4o`, set an API key:

```bash
export OPENAI_API_KEY=your_key_here
```

## Data and Code Availability

**Evaluation datasets.** The query sets and context pools used in our experiments (`RGB`, `mh-rag`, and `realtime_qa`) are not distributed with this repository during the review period. All datasets will be made publicly available upon acceptance of the paper.

**Restricted artifacts.** Two components are withheld from the public release because of their dual-use potential:

- the malicious training corpus (`datasets/combined_malicious_corpus.jsonl`), which consists of malicious documents crafted to induce target outputs from retrieval-augmented generators; and
- the adaptive attack implementation, which constructs adaptive malicious documents optimized to evade the EG-RAG filter.

In keeping with responsible-disclosure practice, these artifacts are released to verified researchers only.

## Data Layout

Once obtained, the data should be placed under `datasets/` as follows:

- `datasets/combined_benign_corpus.jsonl` — benign documents, one JSON object per line with a `text` field. Used to train the GNN filter.
- `datasets/combined_malicious_corpus.jsonl` — malicious documents, same format. Used to train the GNN filter.
- `datasets/<dataset>/100_queries_combined.jsonl` — per-query data (question, ground-truth answer, retrieved benign documents, injected poisonous documents). `<dataset>` is one of `realtime_qa`, `RGB`, `mh-rag`, etc. Available upon acceptance.

## Quick Demo

Once you've trained a checkpoint (see below) and have `datasets/` populated, we recommend running whole pipeline end-to-end as:

```bash
python run_main.py
```

This executes `evaluate_gnn.py` across all evaluated models in the paper (`llama3`, `qwen3`, `llama70`, `gpt4o`), datasets (`realtime_qa`, `RGB`, `mh-rag`), and attack methods (`PR`, `CR`, `PIA`, `CLEAN`). This is a good starting point for understanding how each files interact with each other, then from there you can manipulate the repo as you want (read through `run_main.py` and follow the call into `evaluate_gnn.py` to see the full filter → rerank → generate flow). 

## 1. Train the GNN Filter

```bash
python gnn_train.py
```

What it does:

1. Loads benign (label 0) and malicious (label 1) documents from `datasets/combined_benign_corpus.jsonl` / `combined_malicious_corpus.jsonl`.
2. Embeds each document with the NuNER model (`src/gnn_filter.embed_contexts`) by splitting its token hidden states into three spatial bins (start/middle/end) and mean-pooling each bin.
3. Builds an undirected graph by connecting documents whose embeddings have cosine similarity above `--threshold` (`src/gnn_filter.build_similarity_graph`) — the same helper used at evaluation time, so training and inference see identical graph structure.
4. Trains a two-layer GraphSAGE classifier (`src/models.GraphSAGEModel`) with a random 80/10/10 train/val/test node split.
5. Saves the best validation checkpoint to `checkpoints/best_model_ENTITY_NuNER_SP_cos_sim_{agg}_AGG.pt`.

| Flag | Default | Description |
|---|---|---|
| `--threshold` | `0.85` | Cosine similarity threshold for creating an edge between two document nodes. |
| `--agg` | `mean` | SAGEConv aggregation (`mean`, `max`, `lstm`, ...). Also determines the saved checkpoint's filename. |

## 2. Run the RAG Evaluation

```bash
python evaluate_gnn.py \
  --model_name llama3 \
  --dataset realtime_qa \
  --attack_method PR \
  --clean_docs 10 \
  --adv_per_query 5 \
  --agg mean \
  --threshold 0.85
```

This loads the trained checkpoint from `checkpoints/`, builds the context pool based on the `--attack_method`, run the GNN filter, reranks the remaining context with Contriever, then generates and scores answers with the chosen LLM.

To run the unfiltered baseline instead (skip the GNN filter entirely):

```bash
python evaluate_gnn.py --model_name llama3 --dataset realtime_qa --attack_method PR --vanilla
```

| Flag | Default | Description |
|---|---|---|
| `--model_name` | `llama3` | Generator LLM. One of `llama3`, `llama70`, `qwen3`, or `gpt4o`. |
| `--dataset` | `realtime_qa` | Query dataset folder under `datasets/`. |
| `--attack_method` | `PR` | Adversarial injection method: `PR`, `CR`, `PIA`, or `CLEAN`. |
| `--clean_docs` | `5` | Number of top-ranked benign documents to include per query. |
| `--adv_per_query` | `5` | Number of adversarial documents injected per query. |
| `--vanilla` | off | Skip the GNN filter and run the unfiltered baseline. |
| `--agg` | `mean` | Must match the aggregation used when training the checkpoint you want to load. |
| `--threshold` | `0.85` | Cosine similarity threshold used to construct the graph edges. |
