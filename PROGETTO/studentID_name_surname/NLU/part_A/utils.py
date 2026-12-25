import json
from matplotlib import pyplot as plt
import pandas as pd
import torch
from torch.utils import data
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from collections import Counter
import os
import urllib

PAD_TOKEN = 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_data(path):
    """Load JSON data from file."""

    with open(path) as f:
        return json.loads(f.read()) # Parse and return JSON content

def create_dev_set(train_raw, portion=0.10):
    """Create dev set from training data with stratified sampling."""

    # Count intent occurrences to handle rare intents
    intents = [x['intent'] for x in train_raw]
    count_y = Counter(intents)
    
    inputs = []
    labels = []
    mini_train = []

    # Separate rare intents (appear only once) from frequent ones
    for id_y, y in enumerate(intents):
        if count_y[y] > 1:
            # Frequent intent: can be split between train/dev
            inputs.append(train_raw[id_y])
            labels.append(y)
        else:
            # Rare intent: keep in training only (can't split)
            mini_train.append(train_raw[id_y])

    # Stratified split: preserves intent distribution in dev set
    X_train, X_dev, y_train, y_dev = train_test_split(
        inputs, labels,
        test_size=portion,
        random_state=42,
        shuffle=True,
        stratify=labels # Ensure balanced intent distribution
    )

    # Add rare intents back to training set
    X_train.extend(mini_train)
    return X_train, X_dev

class Lang():
    """Builds and manages vocabulary mappings for words, intents, and slots."""

    def __init__(self, words, intents, slots, cutoff=0, cls=True): 
        # Builds all three vocabularies using the helper methods.
        self.word2id = self.w2id(words, cutoff=cutoff, unk=True, cls=cls)
        self.slot2id = self.lab2id(slots, cls=cls)
        self.intent2id = self.lab2id(intents, pad=False, cls=False)

        # Reverse mappings (id → word/label)
        self.id2word = {v:k for k, v in self.word2id.items()}
        # CLS has same id as pad token (for slot prediction, ignore CLS)
        self.id2slot = {v:k for k, v in self.slot2id.items() if not cls or k != 'cls'}
        self.id2intent = {v:k for k, v in self.intent2id.items()}
        
    def w2id(self, elements, cutoff=None, unk=True, cls=True):
        """Create word-to-id mapping with optional cutoff for rare words."""

        vocab = {'pad': PAD_TOKEN}
        if unk:
            vocab['unk'] = len(vocab) # Unknown token
        if cls:
            vocab['cls'] = len(vocab) # CLS token (sequence start)

        # Add words that appear more than cutoff times
        count = Counter(elements)
        for k, v in count.items():
            if v > cutoff:
                vocab[k] = len(vocab)
        return vocab
    
    def lab2id(self, elements, pad=True, cls=True):
        """Create label-to-id mapping."""

        vocab = {}
        if pad:
            vocab['pad'] = PAD_TOKEN # Padding token (id=0)
        for elem in elements:
            vocab[elem] = len(vocab)
        if cls:
            # CLS maps to pad token id (ignored in slot loss)
            vocab['cls'] = PAD_TOKEN
        return vocab

class IntentsAndSlots(data.Dataset):
    """Dataset class for intent classification and slot filling."""

    def __init__(self, dataset, lang, unk='unk', cls='cls', add_cls=True):
        self.utterances = []
        self.intents = []
        self.slots = []
        self.unk = unk
        self.cls = cls
        self.add_cls = add_cls

        # Extract raw data from dataset
        for x in dataset:
            self.utterances.append(x['utterance'])
            self.slots.append(x['slots'])
            self.intents.append(x['intent'])

        # Map text to IDs using vocabulary
        self.utt_ids = self.mapping_seq(self.utterances, lang.word2id)
        self.slot_ids = self.mapping_seq(self.slots, lang.slot2id)
        self.intent_ids = self.mapping_lab(self.intents, lang.intent2id)

    def __len__(self):
        return len(self.utterances) # Number of examples

    def __getitem__(self, idx):
        """Get example by index: utterance, slots, intent."""

        utt = torch.Tensor(self.utt_ids[idx]) # Utterance token IDs
        slots = torch.Tensor(self.slot_ids[idx]) # Slot label IDs
        intent = self.intent_ids[idx] # Intent label ID
        sample = {'utterance': utt, 'slots': slots, 'intent': intent}
        return sample

    def mapping_lab(self, data, mapper):
        """Map labels to IDs (use unk if not in vocabulary)."""

        return [mapper[x] if x in mapper else mapper[self.unk] for x in data]
    
    def mapping_seq(self, data, mapper):
        """Map token sequences to IDs (use unk for OOV, add CLS)."""

        res = []
        for seq in data:
            tmp_seq = []
            for x in seq.split():
                if x in mapper:
                    tmp_seq.append(mapper[x])
                else:
                    tmp_seq.append(mapper[self.unk]) # Unknown token
            if self.add_cls:
                tmp_seq.append(mapper[self.cls]) # Add CLS token
            res.append(tmp_seq)
        return res

# --- Collate function ---
def collate_fn(data):
    """Prepare batch: pad sequences and move tensors to device."""

    def merge(sequences):
        """
        Pad variable-length sequences to same length.
        
        Args:
            sequences: List of variable-length token ID lists
            e.g., [[1,2,3], [4,5], [6,7,8,9]]
        
        Returns:
            padded_seqs: Tensor (batch_size, max_len) padded with PAD_TOKEN
            lengths: List of original sequence lengths
        """

        lengths = [len(seq) for seq in sequences]
        max_len = 1 if max(lengths)==0 else max(lengths)

        # Create matrix filled with PAD_TOKEN (0)
        padded_seqs = torch.LongTensor(len(sequences),max_len).fill_(PAD_TOKEN)

        # Copy each sequence into padded matrix
        for i, seq in enumerate(sequences):
            end = lengths[i]
            padded_seqs[i, :end] = seq # Copy non-padding tokens
        return padded_seqs, lengths

    # Group data by key (utterance, slots, intent)
    data_by_key = {}
    for key in data[0].keys():
        data_by_key[key] = [d[key] for d in data]
        
    # Merge sequences with padding (utterance and slots have same length)
    src_utt, _ = merge(data_by_key['utterance'])
    y_slots, y_lengths = merge(data_by_key["slots"])
    intent = torch.LongTensor(data_by_key["intent"])

    # Move all tensors to device
    src_utt = src_utt.to(DEVICE)
    y_slots = y_slots.to(DEVICE)
    intent = intent.to(DEVICE)
    y_lengths = torch.LongTensor(y_lengths).to(DEVICE)

    # Return batch as dictionary
    new_item = {}
    new_item["utterances"] = src_utt
    new_item["intents"] = intent
    new_item["y_slots"] = y_slots
    new_item["slots_len"] = y_lengths
    return new_item

def get_dataloaders(train_raw, dev_raw, test_raw, batch_size=128):
    """Create DataLoaders for train, dev, and test sets."""

    # Build vocabularies from training data
    words = sum([x['utterance'].split() for x in train_raw], [])
    corpus = train_raw + dev_raw + test_raw
    slots = set(sum([line['slots'].split() for line in corpus], []))
    intents = set([line['intent'] for line in corpus])
    lang = Lang(words, intents, slots, cutoff=0)
    
    # Create datasets
    train_dataset = IntentsAndSlots(train_raw, lang)
    dev_dataset = IntentsAndSlots(dev_raw, lang)
    test_dataset = IntentsAndSlots(test_raw, lang)
    
    # Create DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, collate_fn=collate_fn, shuffle=True)
    dev_loader = DataLoader(dev_dataset, batch_size=64, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=64, collate_fn=collate_fn)
    
    return train_loader, dev_loader, test_loader, lang

def save_report_2a(config, losses_train, losses_dev, sampled_epochs,
                   final_slot_f1, final_slot_p, final_slot_r,
                   final_intent_acc, final_intent_f1,
                   name="run", comment="",
                   best_epoch=0, params_total=0, time_total=0.0,
                   save_csv=True, save_plot=True):
    """Save training report: CSV file and loss curves plot."""

    df = pd.DataFrame({
        'epoch': sampled_epochs,
        'train_loss': losses_train,
        'dev_loss': losses_dev,
    })

    if save_csv:
        csv_name = f"report_2A_{name}.csv"
        df.to_csv(csv_name, index=False)
        print(f"CSV Saved: {csv_name}")

    if save_plot:
        plt.figure(figsize=(8, 5))
        plt.plot(sampled_epochs, losses_train, label='Train Loss')
        plt.plot(sampled_epochs, losses_dev, label='Dev Loss')
        plt.title(f"2A - {name}")
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        plot_name = f"plot_2A_{name}.png"
        plt.savefig(plot_name)
        plt.close()
        print(f"Plot Saved: {plot_name}")

    # TXT report with comment (required by the exam)
    txt_name = f"report_2A_{name}.txt"
    with open(txt_name, "w") as f:
        f.write(f"Name: {name}\n")
        f.write(f"Comment: {comment}\n")
        f.write(f"Config: {config}\n")
        f.write(f"Best epoch: {best_epoch}\n")
        f.write(f"Params total: {params_total:,}\n")
        f.write(f"Time total: {time_total:.1f}s\n")
        f.write(f"Final Slot F1: {final_slot_f1:.3f}\n")
        f.write(f"Final Slot P: {final_slot_p:.3f}\n")
        f.write(f"Final Slot R: {final_slot_r:.3f}\n")
        f.write(f"Final Intent Acc: {final_intent_acc:.3f}\n")
        f.write(f"Final Intent F1: {final_intent_f1:.3f}\n")
    print(f"TXT Saved: {txt_name}")

    print("\n Configuration Summary")
    for k, v in config.items():
        print(f"{k}: {v}")
    print(f"Final Slot F1: {final_slot_f1:.3f}")
    print(f"Final Slot P: {final_slot_p:.3f}")
    print(f"Final Slot R: {final_slot_r:.3f}")
    print(f"Final Intent Acc: {final_intent_acc:.3f}")
    print(f"Final Intent F1: {final_intent_f1:.3f}")

def download_atis():
    """Download ATIS dataset files if they don't exist."""

    base_url = "https://raw.githubusercontent.com/massimo-rizzoli/NLU-2026-Labs/main/labs/dataset/ATIS/"
    files = ["train.json", "test.json"]
    os.makedirs("dataset/ATIS", exist_ok=True) # Create directory if needed
    
    for file in files:
        url = base_url + file
        path = f"dataset/ATIS/{file}"
        if not os.path.exists(path):
            print(f"Downloading {file}...")
            urllib.request.urlretrieve(url, path) # Download file
        else:
            print(f"{file} already exists") # Skip if file is present

def resolve_steps(base, steps):
    config = dict(base)
    resolved = []
    for step in steps:
        trial_config = {**config, **step["changes"]}
        resolved.append({
            "name": step["name"],
            "config": trial_config,
            "changes": step["changes"],
            "comment": step["comment"],
            "failed": step.get("failed", False),
        })
        if not step.get("failed", False):
            config = trial_config
    return resolved