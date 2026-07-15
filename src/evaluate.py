"""Evaluation script."""

import os
import sys
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import MiniSQLNet
from src.dataset import create_dataloader
from src.utils import load_json, build_sql_string, tokenize


def evaluate_model(model, loader, device):
    """Evaluate and show examples."""
    model.eval()
    
    correct = 0
    total = 0
    examples = []
    
    with torch.no_grad():
        for batch in tqdm(loader):
            q_ids = batch['question_ids'].to(device)
            col_ids = batch['col_ids'].to(device)
            col_mask = batch['col_mask'].to(device)
            
            preds = model.predict(q_ids, col_ids, col_mask)
            
            for i in range(q_ids.size(0)):
                total += 1
                
                # Check exact match
                match = (
                    preds['select_col'][i].item() == batch['select_col'][i].item() and
                    preds['select_agg'][i].item() == batch['select_agg'][i].item() and
                    preds['has_where'][i].item() == batch['has_where'][i].item()
                )
                
                if batch['has_where'][i] == 1:
                    match = match and (
                        preds['where_col'][i].item() == batch['where_col'][i].item() and
                        preds['where_op'][i].item() == batch['where_op'][i].item()
                    )
                
                if match:
                    correct += 1
                
                # Save examples
                if len(examples) < 10:
                    header = batch['header'][i]
                    question = batch['question_text'][i]
                    q_tokens = tokenize(question)
                    
                    start = preds['value_start'][i].item()
                    end = preds['value_end'][i].item()
                    value = ' '.join(q_tokens[start:end+1]) if start <= end else ''
                    
                    sql = build_sql_string(
                        preds['select_col'][i].item(),
                        preds['select_agg'][i].item(),
                        preds['where_col'][i].item() if preds['has_where'][i] else -1,
                        preds['where_op'][i].item(),
                        value,
                        header
                    )
                    
                    examples.append({
                        'question': question,
                        'predicted_sql': sql,
                        'correct': match
                    })
    
    accuracy = correct / total * 100
    return accuracy, examples


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', default='checkpoints/best_model.pt')
    parser.add_argument('--data_dir', default='data/processed')
    parser.add_argument('--split', default='test')
    parser.add_argument('--device', default='cpu')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Mini-SQLNet Evaluation")
    print("=" * 60)
    
    # Load vocab and model
    vocab = load_json(os.path.join(args.data_dir, 'vocab.json'))
    
    checkpoint = torch.load(args.model_path, map_location=args.device)
    device = torch.device(args.device)
    
    model = MiniSQLNet(vocab_size=len(vocab)).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"\n✓ Model loaded")
    
    # Load data
    loader = create_dataloader(
        os.path.join(args.data_dir, f'{args.split}.json'),
        vocab, batch_size=16, shuffle=False
    )
    
    print(f"✓ {args.split} set: {len(loader.dataset)} examples\n")
    
    # Evaluate
    accuracy, examples = evaluate_model(model, loader, device)
    
    print("\n" + "=" * 60)
    print(f"EXACT MATCH ACCURACY: {accuracy:.1f}%")
    print("=" * 60)
    
    print("\nExample Predictions:\n")
    for i, ex in enumerate(examples[:5], 1):
        status = "✓" if ex['correct'] else "✗"
        print(f"{i}. [{status}] {ex['question']}")
        print(f"   → {ex['predicted_sql']}\n")


if __name__ == '__main__':
    main()