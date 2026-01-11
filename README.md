# Local Learning Language Model

Implementation of a novel language model architecture using local learning rules (no backpropagation) compared against a NanoGPT baseline.

## Architecture

### Local Learning Model
- **Encoder layers**: Bottom-up prediction with sparse activation
- **Binding layer**: Sparse outer product for associative memory
- **Decoder layers**: Top-down reconstruction
- **Key feature**: Weights update during forward pass (learning = inference)

### Baseline
- Standard GPT-2 style transformer
- Multi-head self-attention
- Feed-forward networks
- Traditional backpropagation

## Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Training

### Train Local Learning Model
```bash
python train.py \
  --config configs/local_learning_config.yaml \
  --model-type local_learning \
  --device cuda
```

### Train Baseline
```bash
python train.py \
  --config configs/baseline_config.yaml \
  --model-type baseline \
  --device cuda
```

## Evaluation

```bash
python eval.py \
  --checkpoint experiments/results/LocalLearningLM/best_model.pt \
  --config configs/local_learning_config.yaml \
  --device cuda
```

## Inference

```bash
python inference.py \
  --checkpoint experiments/results/LocalLearningLM/best_model.pt \
  --config configs/local_learning_config.yaml \
  --prompt "The quick brown" \
  --max-tokens 100 \
  --temperature 0.8
```

## Expected Results

### Target Metrics (WikiText-2)

| Metric | NanoGPT Baseline | Local Learning | Goal |
|--------|------------------|----------------|------|
| Perplexity | ~110 | TBD | < 132 (within 20%) |
| Training time | 2-3 hrs | 3-4 hrs | < 6 hrs |
| Inference speed | ~15K tok/s | TBD | > 15K tok/s |
| Memory (train) | ~8 GB | TBD | < 10 GB |

## Experiment Timeline

1. **Week 1**: Setup + baseline training (2-3 hours)
2. **Week 2**: Local learning implementation + first training run
3. **Week 3**: Hyperparameter tuning + evaluation
4. **Total**: 2-3 weeks to conclusive results

## File Structure

```
src/
  model/          # Model implementations
  data/           # Dataset loaders
  training/       # Training loops
  evaluation/     # Metrics and benchmarks
configs/          # Configuration files
experiments/      # Saved models and logs
train.py          # Main training script
eval.py           # Evaluation script
inference.py      # Text generation
```

## Key Hyperparameters

### Local Learning
- `sparsity`: 0.05 (5% active neurons)
- `prediction_weight`: 1.0 (bottom-up loss)
- `reconstruction_weight`: 1.0 (top-down loss)
- `binding_weight`: 0.5 (associative memory)

### Both Models
- `learning_rate`: 3e-4
- `batch_size`: 16
- `max_steps`: 10,000
- `warmup_steps`: 1,000

## Troubleshooting

### CUDA Out of Memory
- Reduce `batch_size` in config
- Reduce `context_length`
- Use gradient checkpointing (add to model)

### Training Instability
- Lower learning rate
- Increase warmup steps
- Add gradient clipping
- Check layer normalization

### Poor Performance
- Tune sparsity level (try 3%, 5%, 10%)
- Adjust loss weights
- Try different layer counts
- Increase model size

## Citation

If you use this code, please cite:

```bibtex
@software{local_learning_lm,
  title = {Local Learning Language Model},
  author = {Your Name},
  year = {2026},
  url = {https://github.com/yourusername/local-learning-lm}
}
```
