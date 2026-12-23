import math
import torch.nn as nn
import torch
import torch.optim as optim
import copy
import matplotlib.pyplot as plt
from tqdm import tqdm
from model import GPT2
import pandas as pd
import matplotlib.pyplot as plt

def train_loop(data, optimizer, criterion, model):
    """Train model for one epoch."""

    model.train() # Set model to training mode
    loss_array = []
    number_of_tokens = []
    
    pbar = tqdm(data, desc="Training:", unit="batch", total=len(data))

    for i, (input_ids, labels, n_tokens) in enumerate(pbar):
        optimizer.zero_grad() # Zeroing the gradient
        output = model(input_ids)

        # Reshape: (B, L, vocab) → (B, vocab, L) for CrossEntropyLoss
        loss = criterion(output.permute(0,2,1), labels) # Compute loss
        loss_array.append(loss.item() * n_tokens) # Weight by tokens
        number_of_tokens.append(n_tokens)
        loss.backward() # Backward pass (compute gradients)
        optimizer.step() # Update weights

        if i % 100 == 0:
            pbar.set_postfix(loss=(sum(loss_array)/sum(number_of_tokens)).item())

    return sum(loss_array)/sum(number_of_tokens) # Average loss

def eval_loop(data, eval_criterion, model, tokenizer=None):
    """Evaluate model on validation/test set."""

    # Set model to evaluation mode (disable dropout)
    model.eval()
    loss_array = []
    number_of_tokens = []
    correct = 0
    total = 0
    
    with torch.no_grad(): # Disable gradient computation
        for input_ids, labels, n_tokens in data:
            output = model(input_ids) # Forward pass (B, L, vocab)
            loss = eval_criterion(output.permute(0, 2, 1), labels) # Loss
            loss_array.append(loss.item() * n_tokens)
            number_of_tokens.append(n_tokens)

    # Compute metrics
    avg_loss = sum(loss_array) / sum(number_of_tokens)
    ppl = math.exp(avg_loss) # Perplexity
    return ppl, avg_loss


def init_weights(mat, weight_tying=False):
    """Initialize Linear layers with uniform(-0.01, 0.01) as in the notebook.
    Skip lm_head when weight tying is active (it shares weights with token_embed,
    which keeps PyTorch's default N(0,1) init).
    """
    for name, m in mat.named_modules():
        if isinstance(m, nn.Linear):
            if weight_tying and name.endswith("lm_head"):
                continue
            torch.nn.init.uniform_(m.weight, -0.01, 0.01)
            if m.bias is not None:
                m.bias.data.fill_(0.01)
    
def train_model(model, train_loader, dev_loader, criterion, tokenizer, lr=0.001, n_epochs=100, patience=3, min_delta=0.0, device="cuda"):
    """Train model with early stopping and return best model.

    Args:
        min_delta: minimum improvement in validation PPL to count as
                   an improvement. Improvements smaller than min_delta
                   do NOT reset the patience counter.
    """

    model = model.to(device) # Move model to device
    init_weights(model, weight_tying=getattr(model, "weight_tying", False))
    
    optimizer = optim.AdamW(model.parameters(), lr=lr) # Optimizer
    
    losses_train, losses_dev, sampled_epochs = [], [], []
    best_ppl = math.inf
    best_model = None
    patience_counter = patience
    
    for epoch in range(n_epochs):
        # Training phase
        loss = train_loop(train_loader, optimizer, criterion, model)
        losses_train.append(loss)
        sampled_epochs.append(epoch)
        
        # Validation phase
        ppl_dev, loss_dev = eval_loop(dev_loader, criterion, model, tokenizer)
        losses_dev.append(loss_dev)

        improved = ppl_dev < (best_ppl - min_delta)
        
        print(f"Epoch {epoch}: Train Loss={loss:.4f} | Dev Loss={loss_dev:.4f} | PPL={ppl_dev:.2f}")

        if ppl_dev < best_ppl:
            best_ppl = ppl_dev
            best_model = copy.deepcopy(model)

        # Early stopping: save best model, reduce patience if no improvement
        if improved:
            patience_counter = patience # Reset patience
        else:
            patience_counter -= 1
            if patience_counter <= 0:
                print(f"Early stopping at epoch {epoch}")
                break
    
    return best_model, best_ppl, losses_train, losses_dev