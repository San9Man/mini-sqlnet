"""
Download WikiSQL dataset from alternate source.
The original Salesforce repo is archived, so we use the official mirror.
"""

import json
import os
import zipfile
import urllib.request
from tqdm import tqdm

# Use the official WikiSQL mirror
DATA_URL = "https://github.com/salesforce/WikiSQL/archive/refs/heads/master.zip"
RAW_DIR = os.path.join("data", "raw")
PROCESSED_DIR = os.path.join("data", "processed")


class DownloadProgressBar(tqdm):
    """Progress bar for downloads."""
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_wikisql():
    """Download WikiSQL dataset."""
    os.makedirs(RAW_DIR, exist_ok=True)
    
    zip_path = os.path.join(RAW_DIR, "wikisql.zip")
    
    if os.path.exists(zip_path):
        print("✓ Dataset already downloaded")
        return zip_path
    
    print("Downloading WikiSQL dataset (this may take a few minutes)...")
    
    try:
        with DownloadProgressBar(unit='B', unit_scale=True, miniters=1) as t:
            urllib.request.urlretrieve(DATA_URL, zip_path, reporthook=t.update_to)
        print(f"✓ Downloaded to {zip_path}")
        return zip_path
    except Exception as e:
        print(f"✗ Error downloading: {e}")
        print("\nAlternative: Download manually from:")
        print("https://github.com/salesforce/WikiSQL")
        print(f"Extract to: {RAW_DIR}")
        return None


def extract_wikisql(zip_path):
    """Extract the downloaded zip file."""
    print("\nExtracting files...")
    
    extract_dir = os.path.join(RAW_DIR, "WikiSQL-master")
    
    if os.path.exists(extract_dir):
        print("✓ Already extracted")
        return extract_dir
    
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(RAW_DIR)
        print(f"✓ Extracted to {extract_dir}")
        return extract_dir
    except Exception as e:
        print(f"✗ Error extracting: {e}")
        return None


def load_jsonl(filepath):
    """Load JSONL file."""
    data = []
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
    except FileNotFoundError:
        print(f"✗ File not found: {filepath}")
    return data


def load_tables(filepath):
    """Load tables file."""
    tables = {}
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    table = json.loads(line)
                    tables[table['id']] = table
    except FileNotFoundError:
        print(f"✗ File not found: {filepath}")
    return tables


def filter_simple_queries(data, tables, max_samples=5000):
    """Keep only simple queries."""
    filtered = []
    
    for example in data:
        try:
            question = example.get('question', '')
            sql = example.get('sql', {})
            table_id = example.get('table_id', '')
            
            # Filter criteria
            conds = sql.get('conds', [])
            if len(conds) > 1:  # Skip multi-condition queries
                continue
            if len(question.split()) > 20:  # Skip long questions
                continue
            if table_id not in tables:
                continue
            if len(tables[table_id].get('header', [])) > 10:  # Skip large tables
                continue
            
            # Create clean example
            clean_example = {
                'question': question,
                'table_id': table_id,
                'sql': {
                    'sel': sql.get('sel', 0),
                    'agg': sql.get('agg', 0),
                    'conds': conds
                },
                'header': tables[table_id]['header'],
                'types': tables[table_id].get('types', [])
            }
            
            filtered.append(clean_example)
            
            if len(filtered) >= max_samples:
                break
                
        except Exception as e:
            continue
    
    return filtered


def build_vocab(data, max_vocab=5000):
    """Build vocabulary."""
    word_count = {}
    
    for example in data:
        # From question
        words = example['question'].lower().split()
        for w in words:
            w = w.strip('?.,!;:\'"()[]{}')
            if w:
                word_count[w] = word_count.get(w, 0) + 1
        
        # From column names
        for col in example.get('header', []):
            for w in col.lower().split():
                w = w.strip('?.,!;:\'"')
                if w:
                    word_count[w] = word_count.get(w, 0) + 1
    
    # Sort by frequency
    sorted_words = sorted(word_count.items(), key=lambda x: -x[1])
    
    # Build vocab
    vocab = {
        '<PAD>': 0,
        '<UNK>': 1,
        '<START>': 2,
        '<END>': 3
    }
    
    for word, _ in sorted_words[:max_vocab - 4]:
        vocab[word] = len(vocab)
    
    return vocab


def save_json(data, filepath):
    """Save as JSON."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def main():
    print("=" * 60)
    print("Mini-WikiSQL Data Preparation")
    print("=" * 60)
    
    # Step 1: Download
    print("\n[1/5] Downloading dataset...")
    zip_path = download_wikisql()
    if not zip_path:
        return
    
    # Step 2: Extract
    print("\n[2/5] Extracting files...")
    extract_dir = extract_wikisql(zip_path)
    if not extract_dir:
        return
    
    data_dir = os.path.join(extract_dir, 'data')
    
    # Step 3: Load raw data
    print("\n[3/5] Loading raw data...")
    
    train_data = load_jsonl(os.path.join(data_dir, 'train.jsonl'))
    dev_data = load_jsonl(os.path.join(data_dir, 'dev.jsonl'))
    test_data = load_jsonl(os.path.join(data_dir, 'test.jsonl'))
    
    train_tables = load_tables(os.path.join(data_dir, 'train.tables.jsonl'))
    dev_tables = load_tables(os.path.join(data_dir, 'dev.tables.jsonl'))
    test_tables = load_tables(os.path.join(data_dir, 'test.tables.jsonl'))
    
    print(f"  Train: {len(train_data)} examples, {len(train_tables)} tables")
    print(f"  Dev: {len(dev_data)} examples, {len(dev_tables)} tables")
    print(f"  Test: {len(test_data)} examples, {len(test_tables)} tables")
    
    if len(train_data) == 0:
        print("\n✗ ERROR: No data loaded. Check file paths.")
        return
    
    # Step 4: Filter
    print("\n[4/5] Filtering to simple queries...")
    train_filtered = filter_simple_queries(train_data, train_tables, max_samples=8000)
    dev_filtered = filter_simple_queries(dev_data, dev_tables, max_samples=1000)
    test_filtered = filter_simple_queries(test_data, test_tables, max_samples=1000)
    
    print(f"  Train: {len(train_filtered)} simple queries")
    print(f"  Dev: {len(dev_filtered)} simple queries")
    print(f"  Test: {len(test_filtered)} simple queries")
    
    # Step 5: Build vocab and save
    print("\n[5/5] Building vocabulary and saving...")
    
    all_data = train_filtered + dev_filtered + test_filtered
    vocab = build_vocab(all_data, max_vocab=5000)
    print(f"  Vocabulary size: {len(vocab)}")
    
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    
    save_json(train_filtered, os.path.join(PROCESSED_DIR, 'train.json'))
    save_json(dev_filtered, os.path.join(PROCESSED_DIR, 'dev.json'))
    save_json(test_filtered, os.path.join(PROCESSED_DIR, 'test.json'))
    save_json(vocab, os.path.join(PROCESSED_DIR, 'vocab.json'))
    
    print(f"\n✓ Saved to {PROCESSED_DIR}/")
    print("  - train.json")
    print("  - dev.json")
    print("  - test.json")
    print("  - vocab.json")
    
    print("\n" + "=" * 60)
    print("✓ Data preparation complete!")
    print("=" * 60)
    
    # Print sample
    print("\nSample question:")
    sample = train_filtered[0]
    print(f"  Q: {sample['question']}")
    print(f"  Columns: {', '.join(sample['header'][:5])}")


if __name__ == "__main__":
    main()