"""Utility functions."""

import json
import torch


def load_json(filepath):
    """Load JSON file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def tokenize(text):
    """Simple whitespace tokenizer."""
    tokens = text.lower().split()
    return [t.strip('?.,!;:\'"()[]{}') for t in tokens if t.strip('?.,!;:\'"()[]{}')]


def tokens_to_ids(tokens, vocab, max_len=20):
    """Convert tokens to IDs."""
    ids = [vocab.get(t, vocab['<UNK>']) for t in tokens[:max_len]]
    # Pad
    ids += [vocab['<PAD>']] * (max_len - len(ids))
    return ids


def find_value_positions(question_tokens, value_string):
    """Find value span in question."""
    if not value_string:
        return 0, 0
    
    value_tokens = tokenize(str(value_string))
    if not value_tokens:
        return 0, 0
    
    # Try exact match
    for i in range(len(question_tokens) - len(value_tokens) + 1):
        if question_tokens[i:i+len(value_tokens)] == value_tokens:
            return i, i + len(value_tokens) - 1
    
    # Try first token match
    for i, qt in enumerate(question_tokens):
        if qt == value_tokens[0]:
            return i, i
    
    return 0, 0


AGG_NAMES = {0: '', 1: 'MAX', 2: 'MIN', 3: 'COUNT', 4: 'SUM', 5: 'AVG'}
OP_NAMES = {0: '=', 1: '>', 2: '<'}


def build_sql_string(select_col, select_agg, where_col, where_op, where_value, header):
    """Build SQL string from predictions."""
    # SELECT clause
    agg = AGG_NAMES.get(select_agg, '')
    col = header[select_col] if select_col < len(header) else 'unknown'
    
    if agg:
        select_part = f"SELECT {agg}({col})"
    else:
        select_part = f"SELECT {col}"
    
    # WHERE clause
    if where_col >= 0 and where_value:
        where_col_name = header[where_col] if where_col < len(header) else 'unknown'
        op = OP_NAMES.get(where_op, '=')
        where_part = f" WHERE {where_col_name} {op} {where_value}"
    else:
        where_part = ""
    
    return select_part + where_part


class AverageMeter:
    """Track averages."""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0