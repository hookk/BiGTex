# Agent Session Log - BiGTex

## Project Overview

**BiGTex** (Bidirectional Graph-Text Embeddings) is a deep learning framework for node classification on Text-Attributed Graphs (TAGs). The project integrates structural (graph) and semantic (text) signals using a hybrid approach that combines Graph Neural Networks with Language Models.

---

## Recent Changes and Updates

### Initial Repository Setup (Oct 24, 2025)
**Commit:** `c2736a7` - Update load_data.py  
**Author:** Azadeh297

#### 🚀 Core Features Added

**1. BiGTex Model Architecture** (`models.py`)
- Implemented `GraphTextModel` class integrating GNN with BERT/GPT-2
- Added **LoRA (Low-Rank Adaptation)** support for efficient fine-tuning
- Implemented **soft prompting** mechanism for graph-conditioned text embeddings
- Cross-attention mechanism between graph and text representations
- Support for multiple GNN backends: GCN, GAT, GraphSAGE
- Alternative model implementations: MLP baseline, GNN-only models

**2. Training Pipeline** (`main.py`)
- Multi-epoch training with validation and test evaluation
- Neighbor sampling for scalable mini-batch training
- OGB evaluator integration for standardized metrics
- Learning rate scheduling with ReduceLROnPlateau
- Seed management for reproducible experiments
- Support for multiple runs with statistical aggregation (mean/std)

**3. Dataset Support** (`load_data.py`)
- **ogbn-arxiv**: Academic paper citation network with abstracts
- **ogbn-products**: Product co-purchasing network
- **arxiv_2023**: Extended ArXiv dataset
- **PubMed**: Biomedical publication network
- **Photo**: Amazon photo product network
- **Cora**: Classic citation network

**4. Downstream Tasks**

**Link Prediction** (`Link_prediction.py`)
- Cosine similarity-based edge prediction
- ROC-AUC and MRR evaluation metrics
- Support for negative sampling
- Compatible with various embedding methods (BiGTex, TAPE, SimTEG)

**Embedding Export** (`SaveEmb.py`)
- Extract and save node embeddings from trained models
- CSV format with ID, Label, and Embedding columns
- Dimensionality preserved for downstream tasks

**Visualization** (`visualization_t_SNE.py`)
- t-SNE visualization of learned embeddings
- Class-stratified sampling (100 samples per class)
- Comparative visualization across different embedding methods
- Color-coded scatter plots by class label

---

## Project Structure

```
BiGTex/
├── datasets/
│   ├── arxiv/              # ogbn-arxiv dataset files
│   ├── cora/               # Cora citation network
│   └── load_data.py        # Dataset loading utilities
├── embeddings/             # Saved embeddings from trained models
├── main.py                 # Training and evaluation pipeline
├── models.py               # Model architectures (BiGTex, GNN, MLP)
├── load_data.py            # Main data loading module
├── SaveEmb.py              # Embedding extraction and export
├── Link_prediction.py      # Link prediction evaluation
├── visualization_t_SNE.py  # t-SNE visualization tool
├── requirements.txt        # Python dependencies
└── README.md               # Setup and usage instructions
```

---

## Key Technical Decisions

### Model Design
- **Language Model Choice**: BERT (default) or GPT-2, with frozen base parameters
- **Fine-tuning Strategy**: LoRA for parameter-efficient adaptation
- **Soft Prompting**: Graph embeddings prepended to text token sequences
- **Attention Mechanism**: Bidirectional cross-attention between graph and text
- **GNN Architecture**: GraphSAGE (mean aggregation) as default

### Training Strategy
- **Batch Size**: 6 (memory-efficient for large graphs)
- **Optimizer**: Adam with weight decay (1e-5)
- **Learning Rate**: 0.0001 with ReduceLROnPlateau scheduler
- **Neighbor Sampling**: [5, 2] for 2-hop neighborhoods
- **Default Epochs**: 10

### Evaluation
- OGB Evaluator for standardized accuracy metrics
- Best model selection based on validation accuracy
- Statistical reporting across multiple runs

---

## Usage Examples

### Training BiGTex on ogbn-arxiv
```bash
python main.py arxiv BiGTex --epochs 10 --batch_size 6 --num_layers 2
```

### Training Alternative Models
```bash
# GraphSAGE baseline
python main.py arxiv SAGE --num_layers 2

# MLP baseline
python main.py arxiv MLP --embedding_dim 768
```

### Link Prediction Evaluation
```bash
python Link_prediction.py
# Edit dataset_name and embedding source in script
```

### Visualize Embeddings
```bash
python visualization_t_SNE.py
# Configure dataset and embedding source in script
```

---

## Model Parameters

### BiGTex Configuration
- **Feature Dim**: Dataset-dependent (e.g., 128 for ogbn-arxiv)
- **Text Embedding Dim**: 768 (BERT hidden size)
- **Embedding Dim**: 768 (default)
- **Num GCN Layers**: 2 (default)
- **LoRA Rank**: 8
- **LoRA Alpha**: 32
- **Target Modules**: Query, Key, Value attention layers

### Language Model Options
- `--language_model_name BERT` (default)
- `--language_model_name GPT`

### Fine-tuning Toggles
- `--soft_prompting True/False` (default: True)
- `--Lora True/False` (default: True)

---

## Dependencies

Key libraries (see `requirements.txt`):
- PyTorch & PyTorch Geometric
- Transformers (Hugging Face)
- PEFT (Parameter-Efficient Fine-Tuning)
- OGB (Open Graph Benchmark)
- scikit-learn
- pandas, numpy

---

## Performance Metrics

Models are evaluated using:
- **Train/Val/Test Accuracy**: OGB standardized metrics
- **ROC-AUC**: Link prediction performance
- **Mean Reciprocal Rank (MRR)**: Link ranking quality

Statistical aggregation across multiple runs:
- Mean and standard deviation reported
- Best model selected by validation accuracy

---

## Future Development Areas

Based on the current codebase:
1. Hyperparameter optimization pipelines
2. Additional GNN architectures (e.g., GIN, GAT variants)
3. Multi-task learning (node classification + link prediction)
4. Distributed training for larger datasets
5. More efficient text encoding strategies
6. Integration with newer LLMs (LLaMA, Mistral)

---

## Notes for AI Agents

When working with this codebase:
- Dataset paths are hardcoded in `load_data.py` - verify file locations
- GPU memory constraints may require adjusting `batch_size`
- `SaveEmb.py` requires successful training completion
- Visualization scripts have hardcoded dataset selections - modify before running
- LoRA and soft prompting can be toggled for ablation studies
- The model automatically freezes LM parameters except LoRA adapters

---

**Last Updated:** 2025-11-17  
**Initial Commit Date:** 2025-10-24  
**Primary Author:** Azadeh297
