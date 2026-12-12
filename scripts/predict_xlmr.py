"""Predict one aspect with your own local XLM-R classification checkpoint."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--category", required=True)
    parser.add_argument("--domain", choices=["phone", "restaurant"], default="restaurant")
    args = parser.parse_args()
    assets = Path("pretrained_models/xlmr")
    if not args.checkpoint.is_file() or not assets.is_dir():
        parser.error("Supply local pretrained_models/xlmr and a trusted best.pt file.")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch
    from transformers import AutoTokenizer
    from src.data.dataset import ID2LABEL
    from src.models.xlmr import build_xlmr_model

    tokenizer = AutoTokenizer.from_pretrained(str(assets), local_files_only=True, use_fast=True)
    # Keep the review and category separate through tokenization.
    pair = tokenizer(args.text, args.category, return_tensors="pt", truncation="only_first",
                     max_length=128 if args.domain == "restaurant" else 160)
    mask = torch.tensor([[int(i == 1) for i in pair.sequence_ids(0)]])
    if not mask.any():
        parser.error("The category must contain at least one token.")
    model = build_xlmr_model({"model_paths": {"xlmr": str(assets)}})
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(weights["model_state_dict"])
    model.eval()
    with torch.inference_mode():
        logits = model(pair["input_ids"], pair["attention_mask"], mask)["logits"][0]
    print(json.dumps({"category": args.category, "sentiment": ID2LABEL[int(logits.argmax())]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
