import os
from matplotlib import pyplot as plt
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer
from functools import partial
import urllib

class PennTreeBank(Dataset):
    """Custom Dataset for Penn Tree Bank corpus."""

    def __init__(self, corpus):
        self.sents = [sent for sent in corpus] # Store sentences

    def __len__(self):
        return len(self.sents) # Number of sentences

    def __getitem__(self, idx):
        return self.sents[idx] # Return sentence at index

def read_file(path, eos_token="<eos>"):
    """Read text file and append EOS token to each line."""
    
    output = []
    with open(path, "r") as f:
        for line in f.readlines():
            # Strip whitespace and add EOS token at the end
            output.append(line.strip() + " " + eos_token)
    return output

def collate_fn(batch, tokenizer, device):
    """Prepare batch for training: tokenize, shift, and move to device."""

    # Tokenize batch with padding
    tokenized = tokenizer(batch, padding=True, return_tensors="pt")

    # Input: tokens without last token; Labels: tokens without first token (shifted)
    input_ids = tokenized.input_ids[:, :-1].detach().clone().to(device)
    labels = tokenized.input_ids[:, 1:].detach().clone().to(device)

    # Count non-padding tokens for loss normalization
    n_tokens = torch.sum(input_ids != tokenizer.pad_token_id)

    return input_ids, labels, n_tokens

def get_dataloaders(tokenizer, train_path, dev_path, test_path, batch_size=8, device="cuda"):
    """Create DataLoaders for train, dev, and test sets."""

    # Read raw sentences from files
    train_raw = read_file(train_path)
    dev_raw = read_file(dev_path)
    test_raw = read_file(test_path)

    # Create datasets
    train_dataset = PennTreeBank(train_raw)
    dev_dataset = PennTreeBank(dev_raw)
    test_dataset = PennTreeBank(test_raw)

    # Create collate function with tokenizer and device
    collate = partial(collate_fn, tokenizer=tokenizer, device=device)

    # Train: shuffled, smaller batches
    train_loader = DataLoader(train_dataset, batch_size=batch_size, collate_fn=collate, shuffle=True)

    # Dev/Test: no shuffle, larger batches
    dev_loader = DataLoader(dev_dataset, batch_size=batch_size*2, collate_fn=collate)
    test_loader = DataLoader(test_dataset, batch_size=batch_size*2, collate_fn=collate)
    
    return train_loader, dev_loader, test_loader, tokenizer

def download_dataset():
    """Download Penn Tree Bank dataset if not already present."""

    base_url = "https://raw.githubusercontent.com/massimo-rizzoli/NLU-2026-Labs/main/labs/dataset/PennTreeBank/"
    files = ["ptb.train.txt", "ptb.valid.txt", "ptb.test.txt"]
    os.makedirs("dataset/PennTreeBank", exist_ok=True) # Create directory
    
    for file in files:
        url = base_url + file
        path = f"dataset/PennTreeBank/{file}"
        if not os.path.exists(path):
            print(f"Downloading {file}...")
            urllib.request.urlretrieve(url, path) # Download file
        else:
            print(f"{file} already exists") # Skip if present

def save_report(config, losses_train, losses_dev, sampled_epochs,
                final_ppl, final_loss, name="run", comment="",
                save_csv=True, save_plot=True):
    losses_train = [float(x) for x in losses_train] if isinstance(losses_train, list) else losses_train
    losses_dev = [float(x) for x in losses_dev] if isinstance(losses_dev, list) else losses_dev

    df = pd.DataFrame({
        'epoch': sampled_epochs,
        'train_loss': losses_train,
        'dev_loss': losses_dev
    })

    if save_csv:
        csv_name = f"report_{name}.csv"
        df.to_csv(csv_name, index=False)
        print(f"Saved CSV: {csv_name}")

    if save_plot:
        plt.figure(figsize=(8, 5))
        plt.plot(sampled_epochs, losses_train, label='Train Loss')
        plt.plot(sampled_epochs, losses_dev, label='Dev Loss')
        plt.title(f"Training curves - {name}")
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        plot_name = f"plot_{name}.png"
        plt.savefig(plot_name)
        plt.close()
        print(f"Plot Saved: {plot_name}")

    txt_name = f"report_{name}.txt"
    with open(txt_name, "w") as f:
        f.write(f"Name: {name}\n")
        f.write(f"Comment: {comment}\n")
        f.write(f"Config: {config}\n")
        f.write(f"Final Test PPL: {final_ppl:.4f}\n")
        f.write(f"Final Test Loss: {final_loss:.4f}\n")
    print(f"Saved TXT: {txt_name}")

    print("\n Configuration Summary:")
    for k, v in config.items():
        print(f"{k}: {v}")
    print(f"Final Test PPL: {final_ppl:.2f}")
    print(f"Final Test Loss: {final_loss:.4f}")

def resolve_steps(base, steps):
    config = dict(base)
    resolved = []
    for step in steps:
        trial_config = {**config, **step["changes"]}   # config DA ESEGUIRE
        resolved.append({
            "name": step["name"],
            "config": trial_config,
            "comment": step["comment"],
            "changes": step["changes"],
            "failed": step.get("failed", False),
        })
        # Propaga solo se lo step non è fallito
        if not step.get("failed", False):
            config = trial_config
    return resolved