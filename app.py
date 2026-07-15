"""Web demo."""

import os
import torch
from flask import Flask, request, jsonify, render_template

from src.model import MiniSQLNet
from src.utils import load_json, tokenize, tokens_to_ids, build_sql_string

app = Flask(__name__)

model = None
vocab = None
device = torch.device('cpu')


def load_model_and_vocab():
    global model, vocab
    
    vocab = load_json('data/processed/vocab.json')
    checkpoint = torch.load('checkpoints/best_model.pt', map_location=device)
    
    model = MiniSQLNet(vocab_size=len(vocab)).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print("✓ Model loaded")


def predict_sql(question, columns):
    """Predict SQL from question."""
    # Encode question
    q_tokens = tokenize(question)
    q_ids = tokens_to_ids(q_tokens, vocab, 20)
    
    # Encode columns
    col_ids = []
    col_mask = []
    for i in range(10):
        if i < len(columns):
            col_tokens = tokenize(columns[i])
            col_id = tokens_to_ids(col_tokens, vocab, 5)
            col_ids.append(col_id)
            col_mask.append(1)
        else:
            col_ids.append([0] * 5)
            col_mask.append(0)
    
    # Predict
    q_tensor = torch.tensor([q_ids], dtype=torch.long)
    col_tensor = torch.tensor([col_ids], dtype=torch.long)
    mask_tensor = torch.tensor([col_mask], dtype=torch.float)
    
    preds = model.predict(q_tensor, col_tensor, mask_tensor)
    
    # Extract value
    start = preds['value_start'][0].item()
    end = preds['value_end'][0].item()
    value = ' '.join(q_tokens[start:end+1]) if start <= end and start < len(q_tokens) else ''
    
    # Build SQL
    sql = build_sql_string(
        preds['select_col'][0].item(),
        preds['select_agg'][0].item(),
        preds['where_col'][0].item() if preds['has_where'][0] else -1,
        preds['where_op'][0].item(),
        value,
        columns
    )
    
    return sql


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def api_predict():
    data = request.json
    question = data.get('question', '')
    columns = data.get('columns', [])
    
    if not question or not columns:
        return jsonify({'error': 'Missing question or columns'}), 400
    
    try:
        sql = predict_sql(question, columns)
        return jsonify({'sql': sql})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    load_model_and_vocab()
    print("Starting server at http://localhost:5000")
    app.run(debug=False, host='0.0.0.0', port=5000)