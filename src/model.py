"""Mini-SQLNet model - Simplified version."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MiniSQLNet(nn.Module):
    """Lightweight SQL generator."""
    
    def __init__(self, vocab_size, embed_dim=100, hidden_dim=64, max_columns=10, dropout=0.3):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.max_columns = max_columns
        
        # Embeddings
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        
        # Encoders
        self.question_lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.column_lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        
        # Attention
        self.col_att_W = nn.Linear(hidden_dim, hidden_dim, bias=False)
        
        # Prediction heads
        self.select_col_W = nn.Linear(hidden_dim * 2, 1)
        self.select_agg = nn.Linear(hidden_dim * 2, 6)
        
        self.has_where = nn.Linear(hidden_dim, 2)
        
        self.where_col_W = nn.Linear(hidden_dim * 2, 1)
        self.where_op = nn.Linear(hidden_dim * 2, 3)
        
        self.value_start_W = nn.Linear(hidden_dim * 2, hidden_dim)
        self.value_end_W = nn.Linear(hidden_dim * 2, hidden_dim)
        
        self.dropout = nn.Dropout(dropout)
    
    def column_attention(self, col_enc, q_outputs):
        """Compute column attention."""
        # col_enc: (batch, hidden)
        # q_outputs: (batch, seq_len, hidden)
        
        col_transformed = self.col_att_W(col_enc)  # (batch, hidden)
        scores = torch.bmm(q_outputs, col_transformed.unsqueeze(-1)).squeeze(-1)
        weights = F.softmax(scores, dim=1)
        context = torch.bmm(weights.unsqueeze(1), q_outputs).squeeze(1)
        return context
    
    def forward(self, question_ids, col_ids, col_mask):
        batch_size = question_ids.size(0)
        
        # Encode question
        q_embedded = self.dropout(self.embedding(question_ids))
        q_outputs, (q_hidden, _) = self.question_lstm(q_embedded)
        q_hidden = q_hidden.squeeze(0)
        
        # Encode columns
        col_flat = col_ids.view(batch_size * self.max_columns, -1)
        col_embedded = self.dropout(self.embedding(col_flat))
        _, (col_hidden, _) = self.column_lstm(col_embedded)
        col_encodings = col_hidden.squeeze(0).view(batch_size, self.max_columns, -1)
        
        # SELECT column
        select_col_scores = []
        for i in range(self.max_columns):
            col_enc = col_encodings[:, i, :]
            context = self.column_attention(col_enc, q_outputs)
            combined = torch.cat([col_enc, context], dim=1)
            score = self.select_col_W(combined).squeeze(-1)
            select_col_scores.append(score)
        
        select_col_logits = torch.stack(select_col_scores, dim=1)
        select_col_logits = select_col_logits + (1 - col_mask) * (-1e9)
        
        # SELECT aggregator
        best_sel_col = select_col_logits.argmax(dim=1)
        best_sel_col_enc = col_encodings[torch.arange(batch_size), best_sel_col]
        sel_context = self.column_attention(best_sel_col_enc, q_outputs)
        sel_combined = torch.cat([best_sel_col_enc, sel_context], dim=1)
        select_agg_logits = self.select_agg(self.dropout(sel_combined))
        
        # Has WHERE
        has_where_logits = self.has_where(self.dropout(q_hidden))
        
        # WHERE column
        where_col_scores = []
        for i in range(self.max_columns):
            col_enc = col_encodings[:, i, :]
            context = self.column_attention(col_enc, q_outputs)
            combined = torch.cat([col_enc, context], dim=1)
            score = self.where_col_W(combined).squeeze(-1)
            where_col_scores.append(score)
        
        where_col_logits = torch.stack(where_col_scores, dim=1)
        where_col_logits = where_col_logits + (1 - col_mask) * (-1e9)
        
        # WHERE operator
        best_where_col = where_col_logits.argmax(dim=1)
        best_where_col_enc = col_encodings[torch.arange(batch_size), best_where_col]
        where_context = self.column_attention(best_where_col_enc, q_outputs)
        where_combined = torch.cat([best_where_col_enc, where_context], dim=1)
        where_op_logits = self.where_op(self.dropout(where_combined))
        
        # WHERE value (pointer)
        start_transform = self.value_start_W(self.dropout(where_combined))
        value_start_logits = torch.bmm(q_outputs, start_transform.unsqueeze(-1)).squeeze(-1)
        
        end_transform = self.value_end_W(self.dropout(where_combined))
        value_end_logits = torch.bmm(q_outputs, end_transform.unsqueeze(-1)).squeeze(-1)
        
        return {
            'select_col': select_col_logits,
            'select_agg': select_agg_logits,
            'has_where': has_where_logits,
            'where_col': where_col_logits,
            'where_op': where_op_logits,
            'value_start': value_start_logits,
            'value_end': value_end_logits,
        }
    
    def predict(self, question_ids, col_ids, col_mask):
        """Inference mode."""
        self.eval()
        with torch.no_grad():
            outputs = self.forward(question_ids, col_ids, col_mask)
            return {k: v.argmax(dim=1) for k, v in outputs.items()}