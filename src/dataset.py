"""Dataset loader."""

import json
import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.dataloader import default_collate
from src.utils import tokenize, tokens_to_ids, find_value_positions


class MiniSQLDataset(Dataset):
    """WikiSQL dataset."""
    
    def __init__(self, data_path, vocab, max_question_len=20, max_columns=10):
        with open(data_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        
        self.vocab = vocab
        self.max_question_len = max_question_len
        self.max_columns = max_columns
        self.max_col_name_len = 5
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        example = self.data[idx]
        
        # Question
        q_tokens = tokenize(example['question'])
        q_ids = tokens_to_ids(q_tokens, self.vocab, self.max_question_len)
        
        # Columns
        header = example.get('header', [])
        col_ids = []
        col_mask = []
        
        for i in range(self.max_columns):
            if i < len(header):
                col_tokens = tokenize(header[i])
                col_id = tokens_to_ids(col_tokens, self.vocab, self.max_col_name_len)
                col_ids.append(col_id)
                col_mask.append(1)
            else:
                col_ids.append([0] * self.max_col_name_len)
                col_mask.append(0)
        
        # SQL labels
        sql = example['sql']
        select_col = min(sql['sel'], self.max_columns - 1)
        select_agg = sql['agg']
        
        has_where = 1 if len(sql['conds']) > 0 else 0
        
        if has_where:
            cond = sql['conds'][0]
            where_col = min(cond[0], self.max_columns - 1)
            where_op = cond[1]
            value_start, value_end = find_value_positions(q_tokens, str(cond[2]))
        else:
            where_col = 0
            where_op = 0
            value_start = 0
            value_end = 0
        
        return {
            'question_ids': torch.tensor(q_ids, dtype=torch.long),
            'col_ids': torch.tensor(col_ids, dtype=torch.long),
            'col_mask': torch.tensor(col_mask, dtype=torch.float),
            'num_cols': len(header),
            'select_col': torch.tensor(select_col, dtype=torch.long),
            'select_agg': torch.tensor(select_agg, dtype=torch.long),
            'has_where': torch.tensor(has_where, dtype=torch.long),
            'where_col': torch.tensor(where_col, dtype=torch.long),
            'where_op': torch.tensor(where_op, dtype=torch.long),
            'value_start': torch.tensor(value_start, dtype=torch.long),
            'value_end': torch.tensor(value_end, dtype=torch.long),
            'question_text': example['question'],
            'header': header,
            'sql': sql,
        }


def collate_batch(batch):
    """Collate batch while preserving variable-length metadata."""
    elem = batch[0]
    if isinstance(elem, dict):
        return {key: collate_batch([d[key] for d in batch]) for key in elem}
    if isinstance(elem, torch.Tensor):
        return default_collate(batch)
    if isinstance(elem, (int, float, bool)):
        return torch.tensor(batch)
    return batch


def create_dataloader(data_path, vocab, batch_size=16, shuffle=True):
    """Create DataLoader."""
    dataset = MiniSQLDataset(data_path, vocab)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        collate_fn=collate_batch,
    )