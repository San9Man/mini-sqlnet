# Mini-SQLNet

**Lightweight Text-to-SQL with PyTorch**

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Stars](https://img.shields.io/github/stars/San9Man/mini-sqlnet?style=social)](https://github.com/San9Man/mini-sqlnet)

A compact, end-to-end neural network for translating natural language questions into SQL queries. **Mini-SQLNet** is a simplified, educational reimplementation inspired by SQLNet and the WikiSQL benchmark.

It focuses on **single-condition queries** and uses LSTM encoders + column attention for efficient prediction of SELECT columns, aggregations, and WHERE clauses.

## ✨ Highlights

- **Lightweight** — ~100K parameters (runs easily on CPU)
- **Complete Pipeline** — Data download → preprocessing → training → evaluation → inference
- **Column Attention** — Question-aware column selection
- **Value Pointer Network** — Extracts literal values directly from the input question
- **Interactive Web Demo** — Flask backend + clean vanilla JS frontend
- **Educational** — Clean, well-documented code perfect for learning neural semantic parsing

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/San9Man/mini-sqlnet.git
cd mini-sqlnet

python -m venv venv
source venv/bin/activate          # macOS / Linux
# venv\Scripts\activate           # Windows

pip install -r requirements.txt
```

**Requirements** (see `requirements.txt`):
- `torch >= 2.0.0`
- `numpy >= 1.24.0`
- `flask >= 2.3.0`
- `tqdm >= 4.65.0`

### 2. Download & Prepare Data

```bash
python scripts/download_data.py
```

**What happens:**
- Downloads WikiSQL from the official mirror
- Filters to simple queries (≤1 WHERE condition, questions ≤20 tokens, tables ≤10 columns)
- Builds vocabulary (~5,000 tokens)
- Saves processed splits to `data/processed/`

**Output files:**
- `train.json` (~8,000 examples)
- `dev.json` (~1,000 examples)
- `test.json` (~1,000 examples)
- `vocab.json`

### 3. Train

```bash
python train.py \
    --data_dir data/processed \
    --epochs 30 \
    --batch_size 16 \
    --lr 0.001 \
    --device cpu          # change to cuda if available
```

**Training output example:**
```
Epoch   8/30 | Train Loss: 0.9842 Acc: 0.712 | Dev Loss: 1.1023 Acc: 0.678
>>> Saved best model (Acc: 0.678)
```

Checkpoints saved to `checkpoints/best_model.pt`.

### 4. Evaluate

```bash
python -m src.evaluate \
    --model_path checkpoints/best_model.pt \
    --data_dir data/processed \
    --split test
```

### 5. Launch Web Demo

```bash
python app.py
```

Visit **http://localhost:5000**

## 📊 Model Architecture

MiniSQLNet is a compact sequence-to-SQL model:

| Component             | Description                              |
|-----------------------|------------------------------------------|
| Embedding             | Shared 100-dim embeddings                |
| Question Encoder      | LSTM (hidden=64)                         |
| Column Encoder        | LSTM over column names                   |
| Column Attention      | Soft attention from question to columns  |
| SELECT Heads          | Column selection + 6 aggregators         |
| WHERE Heads           | Binary has-where + column + operator     |
| Value Span            | Pointer network (start/end)              |

Total parameters: **~100K**

The model is fully defined in `src/model.py` with clear comments.

## 📈 Typical Performance

On the filtered WikiSQL test set:

| Metric                | Accuracy |
|-----------------------|----------|
| Exact Match           | 65–75%   |
| SELECT column         | ~85%     |
| SELECT aggregator     | ~90%     |
| WHERE column          | ~75%     |

> Note: These are **exact structural matches** (not execution accuracy). Performance can be improved with longer training or hyperparameter tuning.

## 🧪 Example Predictions

**Example 1**
```
Question: How many players are from england?
Columns:  player, nationality, team, goals
→ SELECT COUNT(player) WHERE nationality = england
```

**Example 2**
```
Question: What is the maximum salary in the sales department?
Columns:  department, salary, employee, bonus
→ SELECT MAX(salary) WHERE department = sales department
```

**Example 3**
```
Question: Which player scored more than 10 goals?
Columns:  player, goals, team
→ SELECT player WHERE goals > 10 goals
```

## 🛠️ Project Structure

```
mini-sqlnet/
├── app.py                     # Flask web application
├── train.py                   # Training entry point
├── requirements.txt
├── scripts/
│   └── download_data.py       # Full WikiSQL preprocessing pipeline
├── src/
│   ├── model.py               # MiniSQLNet core model + attention
│   ├── dataset.py             # PyTorch Dataset & DataLoader
│   ├── train.py               # Training loop + loss + accuracy
│   ├── evaluate.py            # Evaluation script with examples
│   └── utils.py               # Tokenization, vocab, SQL builder
├── templates/
│   └── index.html             # Web demo frontend
├── data/
│   └── processed/             # Generated training data
└── checkpoints/               # Saved model weights
```

## 🔧 Advanced Usage

### Custom Training

```bash
python train.py \
    --epochs 50 \
    --batch_size 32 \
    --lr 0.0005 \
    --device cuda
```

### Programmatic Inference

```python
import torch
from src.model import MiniSQLNet
from src.utils import load_json, tokenize, tokens_to_ids, build_sql_string

vocab = load_json("data/processed/vocab.json")
model = MiniSQLNet(vocab_size=len(vocab))
checkpoint = torch.load("checkpoints/best_model.pt", map_location="cpu")
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# See app.py:predict_sql() for full encoding logic
```

### API Usage

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"question": "Average price of phones?", "columns": ["product", "price", "category"]}'
```

## 🐛 Troubleshooting

**"No such file or directory: data/processed/vocab.json"**
→ Run `python scripts/download_data.py` first.

**Low accuracy**
- Try training for more epochs (50+)
- Increase learning rate slightly
- Use `--device cuda` if GPU is available

**Flask app not starting**
- Make sure `checkpoints/best_model.pt` exists
- Check that `data/processed/` contains the JSON files

**Out of memory**
- Reduce `--batch_size` to 8 or 4

## 🗺️ Roadmap

- [ ] Support for multi-condition WHERE clauses
- [ ] Execution accuracy evaluation
- [ ] Transformer-based encoder option
- [ ] Docker support
- [ ] Pre-trained model weights release
- [ ] Support for more SQL features (GROUP BY, ORDER BY)

## 🤝 Contributing

Contributions are welcome!

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-improvement`)
3. Commit your changes
4. Push to the branch
5. Open a Pull Request

**Good first issues:**
- Improve value span detection
- Add more example queries to the web demo
- Add unit tests
- Improve documentation

## 📜 License

Distributed under the MIT License. See `LICENSE` for more information.

## 🙏 Acknowledgments

- Original SQLNet paper and code by [Xiaojun Xu et al.](https://github.com/xiaojunxu/SQLNet)
- WikiSQL dataset by Salesforce Research
- Built as an educational project to make neural text-to-SQL accessible

## 📖 Citation

If you use Mini-SQLNet in your research or project, please cite:

```bibtex
@misc{mini-sqlnet-2026,
  author = {San9Man},
  title = {Mini-SQLNet: Lightweight Text-to-SQL with PyTorch},
  year = {2026},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/San9Man/mini-sqlnet}}
}
```

---

**Mini-SQLNet** — Simple. Educational. Extensible.

Made with ❤️ for the NLP and Deep Learning community.
