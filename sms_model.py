"""Train two sparse linear text classifiers or run one offline prediction."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata
import zipfile
import zlib

import numpy as np
from sms_details import details, match_preferences


DIM = 8192
SEED = 127
VERSION = 1
PLACEHOLDER = re.compile(r'\[(?:NUM|ID|WORD|TOKEN|NAME|PRIVATE|EMPTY|PHONE|DATE|TIME|URL|EMAIL|ADDRESS|HANDLE|SECRET|AMOUNT)\]', re.I)
WEB = re.compile(r'(?:https?://|www\.)\S+|\b[\w.-]+@[\w.-]+\.\w+|\b(?:[a-z0-9-]+\.)+[a-z]{2,}(?:/\S*)?', re.I)
TRANSLATION = str.maketrans('يىكۀةأإ', 'ییکههاا')


def normalize(text):
    text = unicodedata.normalize('NFKC', text).translate(TRANSLATION).lower()
    text = WEB.sub(' ', PLACEHOLDER.sub(' ', text))
    text = re.sub(r'\d+|[_\u200b-\u200f\ufeff]', ' ', text)
    text = re.sub(r'[\u064b-\u0652ـ]', '', text)
    return ' '.join(re.findall(r'[^\W\d_]+|[%٪+-]', text))


@lru_cache(maxsize=64000)
def bucket(token):
    return zlib.crc32(token.encode('utf-8')) % DIM


def counts(text):
    result = Counter()
    for word in text.split():
        result[bucket('w:' + word)] += 1
        padded = '^' + word + '$'
        for width in (3, 4, 5):
            for start in range(len(padded) - width + 1):
                result[bucket('c:' + padded[start:start + width])] += 1
    return result


def vector(count, idf):
    indices = np.fromiter(count.keys(), np.int32)
    tf = np.fromiter(count.values(), np.float32)
    vals = (1 + np.log(tf)) * idf[indices]
    active = vals > 0
    indices, vals = indices[active], vals[active]
    return indices, vals / max(float(np.linalg.norm(vals)), 1e-12)


def collect(dataset):
    parts = {}
    seen = set()
    log = {}
    with zipfile.ZipFile(dataset) as archive:
        for part in ('train', 'validation', 'test'):
            samples = defaultdict(Counter)
            source_count = 0
            with archive.open(part + '.jsonl') as stream:
                for line in stream:
                    row = json.loads(line)
                    source_count += 1
                    text = normalize(row['text'])
                    if row['typeLossWeight'] > 0 and text:
                        samples[text][row['messageType']] += row['typeLossWeight']
            keep = [(text, next(iter(c)), min(1., sum(c.values())))
                    for text, c in samples.items() if len(c) == 1 and text not in seen]
            seen.update(samples)
            parts[part] = keep
            log[part] = {'source_rows': source_count, 'distinct_usable_texts': len(keep)}
    return parts, log


def logits(weights, bias, item):
    idx, values = item
    return np.einsum('i,ij->j', values, weights[idx], optimize=False) + bias


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def probabilities(z):
    exp = np.exp(z - z.max())
    return exp / exp.sum()


def scores(weights, bias, items):
    matrix = np.stack([logits(weights, bias, x) for x in items])
    return sigmoid(matrix[:, -1]), matrix[:, :-1].argmax(axis=1)


def metrics(true, pred):
    tp = int(np.sum((true == 1) & (pred == 1)))
    fp = int(np.sum((true == 0) & (pred == 1)))
    fn = int(np.sum((true == 1) & (pred == 0)))
    tn = len(true) - tp - fp - fn
    return {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn, 'precision': tp / max(1, tp + fp),
            'recall': tp / max(1, tp + fn), 'f1': 2 * tp / max(1, 2 * tp + fp + fn)}


def threshold_on_validation(true, pred):
    # Maximize recall subject to 95% precision and at least five predicted positives.
    options = [(metrics(true, pred >= t), float(t)) for t in np.arange(.05, .96, .01)]
    good = [(m, t) for m, t in options if m['precision'] >= .95 and m['tp'] + m['fp'] >= 5]
    return max(good or options, key=lambda x: (x[0]['recall'] if good else x[0]['f1'],
                                                 x[0]['precision'], x[1]))[1]


def evaluate(y, yhat, labels):
    per_type = {}
    for name in sorted(set(y) | set(yhat)):
        m = metrics(y == name, yhat == name)
        per_type[str(name)] = dict(support=m['tp'] + m['fn'], predicted=m['tp'] + m['fp'],
                                   f1=m['f1'], precision=m['precision'], recall=m['recall'])
    return {'top1_accuracy': float(np.mean(y == yhat)),
            'macro_f1_present_in_reference': float(np.mean([m['f1'] for m in per_type.values() if m['support']])),
            'labels_seen_in_training': len(labels), 'classes_in_reference': len(set(y)),
            'per_type': per_type}


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def train(dataset, out):
    out.mkdir(parents=True, exist_ok=True)
    data, sizes = collect(dataset)
    if any(not rows for rows in data.values()):
        raise ValueError('The ZIP must contain usable train, validation and test examples.')
    train_rows = data['train']
    labels = sorted({row[1] for row in train_rows})
    by_label = {name: i for i, name in enumerate(labels)}
    train_counts = [counts(text) for text, _, _ in train_rows]
    df = np.zeros(DIM, dtype=np.int32)
    for count in train_counts:
        df[list(count)] += 1
    idf = np.where(df > 0, np.log((1 + len(train_rows)) / (1 + df)) + 1, 0).astype(np.float32)
    X = [vector(c, idf) for c in train_counts]
    val = [vector(counts(t), idf) for t, _, _ in data['validation']]
    train_y = np.array([by_label[row[1]] for row in train_rows])
    train_ad = np.array([row[1].startswith('promotion.') for row in train_rows], dtype=np.float32)
    val_y = np.array([row[1] for row in data['validation']])
    val_ad = np.char.startswith(val_y, 'promotion.')
    weights = np.zeros((DIM, len(labels) + 1), dtype=np.float32)
    bias = np.zeros(len(labels) + 1, dtype=np.float32)
    frequency = np.bincount(train_y)
    balancing = np.minimum(4, (frequency.max() / frequency) ** .35)
    rng = np.random.default_rng(SEED)
    best = None
    best_value = -1
    for epoch in range(1, 19):
        rate = .55 / np.sqrt(1 + .14 * (epoch - 1))
        for i in rng.permutation(len(X)):
            z = logits(weights, bias, X[i])
            grad = np.empty_like(z)
            grad[:-1] = -probabilities(z[:-1])
            grad[train_y[i]] += 1
            grad[:-1] *= balancing[train_y[i]]
            grad[-1] = train_ad[i] - sigmoid(z[-1])
            grad *= rate * train_rows[i][2]
            ids, vals = X[i]
            weights[ids] += vals[:, None] * grad
            bias += .2 * grad
        ad_p, category_idx = scores(weights, bias, val)
        threshold = threshold_on_validation(val_ad, ad_p)
        type_score = evaluate(val_y, np.asarray(labels)[category_idx], labels)['macro_f1_present_in_reference']
        selection = .5 * (type_score + metrics(val_ad, ad_p >= threshold)['f1'])
        if selection > best_value:
            best_value = selection
            best = (weights.copy(), bias.copy(), threshold, epoch)
    weights, bias, threshold, epoch = best
    np.savez_compressed(out/'weights.npz', weights=weights, bias=bias, idf=idf)
    meta = {'format_version': VERSION, 'hash_buckets': DIM, 'classes': labels,
            'promotion_threshold': threshold, 'chosen_epoch': epoch, 'seed': SEED}
    save_json(out/'model.json', meta)
    report = {'dataset_sha256': hashlib.sha256(dataset.read_bytes()).hexdigest(),
              'sizes': sizes, 'epoch_selected_on_validation': epoch, 'promotion_threshold': threshold}
    for part in ('validation','test'):
        rows = data[part]
        vectors = val if part == 'validation' else [vector(counts(t), idf) for t, _, _ in rows]
        ad_p, category_idx = scores(weights, bias, vectors)
        y = np.asarray([row[1] for row in rows])
        report[part] = {'promotion': metrics(np.char.startswith(y, 'promotion.'), ad_p >= threshold),
                        'type': evaluate(y, np.asarray(labels)[category_idx], labels),
                        'no_recognized_features': sum(len(x[0]) == 0 for x in vectors)}
    save_json(out/'evaluation.json', report)
    print(json.dumps({'sizes': sizes,'test_promotion':report['test']['promotion'],
                      'type_accuracy':report['test']['type']['top1_accuracy'],
                      'macro_f1':report['test']['type']['macro_f1_present_in_reference'],
                      'test_classes':report['test']['type']['classes_in_reference'],
                      'train_classes':len(labels),'threshold':threshold,'epoch':epoch}))


@lru_cache(maxsize=1)
def topic_patterns():
    path = Path(__file__).with_name('topic_rules.json')
    rules = json.loads(path.read_text(encoding='utf-8'))
    return {name: re.compile(pattern, re.I) for name, pattern in rules.items()}


def topic_evidence(text):
    # Track original spans through token normalization so spellings in evidence stay faithful.
    masked = WEB.sub(lambda m: ' ' * len(m.group()), text)
    masked = PLACEHOLDER.sub(lambda m: ' ' * len(m.group()), masked)
    token = r'(?<!\w)(?:ل[پب][\s\u200c]*تا[پب]|laptops?)(?:[\s\u200c]*های?)?(?!\w)'
    words = []
    offsets = []
    for m in re.finditer(token + r'|[^\W\d_]+(?:[\u064b-\u0652][^\W\d_]*)*', masked, re.I):
        word = 'لپ تاپ' if re.fullmatch(token, m.group(), re.I) else normalize(m.group())
        if not word:
            continue
        if words:
            offsets.append((m.start(), m.start()))
        words.append(word)
        offsets.extend([m.span()] * len(word))
    normalized = ' '.join(words)
    evidence = []
    for name, pattern in topic_patterns().items():
        match = pattern.search(normalized)
        if match:
            start = offsets[match.start()][0]
            end = offsets[match.end() - 1][1]
            evidence.append({'topic': name, 'method': 'dictionary', 'matchedText': text[start:end]})
    return evidence


def extract_topics(text):
    return [item['topic'] for item in topic_evidence(text)]


def predict(model, text, interests=None):
    meta = json.loads((model/'model.json').read_text(encoding='utf-8'))
    if meta['format_version'] != VERSION or meta['hash_buckets'] != DIM:
        raise ValueError('Unsupported model format')
    with np.load(model/'weights.npz', allow_pickle=False) as arrays:
        item = vector(counts(normalize(text)), arrays['idf'])
        message_type = 'unknown.insufficient_content'
        score = None
        if len(item[0]):
            z = logits(arrays['weights'], arrays['bias'], item)
            score = float(sigmoid(z[-1]))
            message_type = meta['classes'][int(z[:-1].argmax())]
    promotion = None if score is None else score >= meta['promotion_threshold']
    evidence = topic_evidence(text)
    version = hashlib.sha256((model/'weights.npz').read_bytes() + (model/'model.json').read_bytes()).hexdigest()[:12]
    result = {'messageType': message_type, 'isPromotion': promotion,
              'promotionScore': None if score is None else round(score,4),
              'topics': [item['topic'] for item in evidence], 'topicEvidence': evidence,
              **details(text, message_type, promotion),
              'modelVersion': 'baseline-1+' + version, 'taxonomyVersion': '1.0'}
    if interests is not None:
        result['preferenceMatch'] = match_preferences(result, interests)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command', required=True)
    t = commands.add_parser('train')
    t.add_argument('--data', type=Path, required=True)
    t.add_argument('--out', type=Path, default=Path('model'))
    p = commands.add_parser('predict')
    p.add_argument('--model', type=Path, default=Path('model'))
    p.add_argument('--text', required=True)
    p.add_argument('--interests', nargs='+', metavar='TOPIC',
                   help='Match one or more exact topic IDs or parent IDs')
    args = parser.parse_args()
    if args.command == 'train':
        train(args.data, args.out)
    else:
        sys.stdout.reconfigure(encoding='utf-8')
        print(json.dumps(predict(args.model, args.text, args.interests), ensure_ascii=False, indent=2))

