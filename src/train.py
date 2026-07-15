"""Training script."""

import os
import sys
import time
import json
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import MiniSQLNet
from src.dataset import create_dataloader
from src.utils import load_json, AverageMeter


def compute_loss(outputs, batch, device):
    """Compute loss."""
    ce = nn.CrossEntropyLoss()
    
    loss = 0
    loss += ce(outputs['select_col'], batch['select_col'].to(device))
    loss += ce(outputs['select_agg'], batch['select_agg'].to(device))
    loss += ce(outputs['has_where'], batch['has_where'].to(device))
    loss += ce(outputs['where_col'], batch['where_col'].to(device))
    loss += ce(outputs['where_op'], batch['where_op'].to(device))
    loss += 0.5 * ce(outputs['value_start'], batch['value_start'].to(device))
    loss += 0.5 * ce(outputs['value_end'], batch['value_end'].to(device))
    
    return loss


def compute_accuracy(outputs, batch, device):
    """Compute accuracy."""
    correct = 0
    total = batch['select_col'].size(0)
    
    preds = {k: v.argmax(dim=1) for k, v in outputs.items()}
    
    for i in range(total):
        match = (
            preds['select_col'][i] == batch['select_col'][i].to(device) and
            preds['select_agg'][i] == batch['select_agg'][i].to(device) and
            preds['has_where'][i] == batch['has_where'][i].to(device)
        )
        
        if batch['has_where'][i] == 1:
            match = match and (
                preds['where_col'][i] == batch['where_col'][i].to(device) and
                preds['where_op'][i] == batch['where_op'][i].to(device)
            )
        
        if match:
            correct += 1
    
    return correct / total


def train_epoch(model, loader, optimizer, device):
    """Train one epoch."""
    model.train()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()
    
    for batch in tqdm(loader, desc="Training"):
        q_ids = batch['question_ids'].to(device)
        col_ids = batch['col_ids'].to(device)
        col_mask = batch['col_mask'].to(device)
        
        outputs = model(q_ids, col_ids, col_mask)
        loss = compute_loss(outputs, batch, device)
        acc = compute_accuracy(outputs, batch, device)
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        loss_meter.update(loss.item(), q_ids.size(0))
        acc_meter.update(acc, q_ids.size(0))
    
    return loss_meter.avg, acc_meter.avg


def evaluate(model, loader, device):
    """Evaluate."""
    model.eval()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            q_ids = batch['question_ids'].to(device)
            col_ids = batch['col_ids'].to(device)
            col_mask = batch['col_mask'].to(device)
            
            outputs = model(q_ids, col_ids, col_mask)
            loss = compute_loss(outputs, batch, device)
            acc = compute_accuracy(outputs, batch, device)
            
            loss_meter.update(loss.item(), q_ids.size(0))
            acc_meter.update(acc, q_ids.size(0))
    
    return loss_meter.avg, acc_meter.avg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='data/processed')
    parser.add_argument('--checkpoint_dir', default='checkpoints')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--device', default='cpu')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Mini-SQLNet Training")
    print("=" * 60)
    
    # Load vocab
    vocab = load_json(os.path.join(args.data_dir, 'vocab.json'))
    print(f"\nVocabulary size: {len(vocab)}")
    
    # Load data
    train_loader = create_dataloader(
        os.path.join(args.data_dir, 'train.json'),
        vocab, batch_size=args.batch_size, shuffle=True
    )
    dev_loader = create_dataloader(
        os.path.join(args.data_dir, 'dev.json'),
        vocab, batch_size=args.batch_size, shuffle=False
    )
    
    print(f"Train: {len(train_loader.dataset)} examples")
    print(f"Dev: {len(dev_loader.dataset)} examples")
    
    # Model
    device = torch.device(args.device)
    model = MiniSQLNet(vocab_size=len(vocab)).to(device)
    
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # Train
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    best_acc = 0
    
    print(f"\nTraining for {args.epochs} epochs...\n")
    
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, device)
        dev_loss, dev_acc = evaluate(model, dev_loader, device)
        
        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.3f} | "
              f"Dev Loss: {dev_loss:.4f} Acc: {dev_acc:.3f}")
        
        if dev_acc > best_acc:
            best_acc = dev_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'dev_acc': dev_acc,
                'config': vars(args),
                'vocab_size': len(vocab),
            }, os.path.join(args.checkpoint_dir, 'best_model.pt'))
            print(f"  >>> Saved best model (Acc: {best_acc:.3f})")
    
    print(f"\n✓ Training complete! Best accuracy: {best_acc:.3f}")


if __name__ == '__main__':
    main()