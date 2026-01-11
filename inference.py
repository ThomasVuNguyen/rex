"""
Inference/generation script
"""

import torch
import yaml
import argparse

from src.data.dataset import WikiTextDataset
from src.model.local_learning import LocalLearningLM
from src.model.baseline import NanoGPT


def load_model(config, checkpoint_path, device="cuda"):
    """Load model from checkpoint"""
    if config['model']['name'] == "LocalLearningLM":
        model = LocalLearningLM(config)
    else:
        model = NanoGPT(config)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    return model


def main():
    parser = argparse.ArgumentParser(description="Generate text with trained model")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to config file"
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="The",
        help="Text prompt to start generation"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=100,
        help="Maximum tokens to generate"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use"
    )
    
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Load dataset for tokenization
    dataset = WikiTextDataset("train", context_length=512)
    config['model']['vocab_size'] = dataset.vocab_size
    
    # Load model
    print(f"Loading model from {args.checkpoint}...")
    model = load_model(config, args.checkpoint, args.device)
    
    # Encode prompt
    prompt_tokens = dataset.encode(args.prompt).unsqueeze(0).to(args.device)
    
    # Generate
    print(f"\nGenerating {args.max_tokens} tokens with temperature {args.temperature}...\n")
    print("="*60)
    print(f"Prompt: {args.prompt}")
    print("="*60)
    
    with torch.no_grad():
        generated = model.generate(
            prompt_tokens,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature
        )
    
    # Decode
    generated_text = dataset.decode(generated[0])
    
    print(generated_text)
    print("="*60)


if __name__ == "__main__":
    main()
