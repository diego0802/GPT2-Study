import math
import torch
import torch.nn as nn
import torch.optim as optim
import copy
from tqdm import tqdm

def train_loop_1b(data, optimizer, model, tokenizer, device):
    """Train model for one epoch with LoRA adapters."""

    model.train() # Set model to training mode (enable dropout)
    loss_array = []
    number_of_tokens = []
    
    pbar = tqdm(data, desc="Training:", unit="batch", total=len(data))
    
    for i, (input_ids, _, n_tokens) in enumerate(pbar):
        # Move input to device (GPU/CPU)
        input_ids = input_ids.to(device)

        # Reset gradients
        optimizer.zero_grad()

        # Create labels: shift input by 1, mask padding with -100
        labels = input_ids.clone().detach()
        labels[labels == tokenizer.pad_token_id] = -100 # Ignore padding in loss

        # Forward pass with labels (loss computed internally by model)
        output = model(input_ids, labels=labels)
        loss = output.loss

        # Accumulate weighted loss (by number of non-pad tokens)
        loss_array.append(loss.item() * n_tokens)
        number_of_tokens.append(n_tokens)

        # Backward pass and optimizer step
        loss.backward()
        optimizer.step()

        # Update progress bar every 100 batches
        if i % 100 == 0:
            pbar.set_postfix(loss=(sum(loss_array)/sum(number_of_tokens)).item())
    
    return sum(loss_array) / sum(number_of_tokens) # Average loss

def eval_loop_1b(data, model, tokenizer, device):
    """Evaluate model on validation/test set."""

    model.eval() # Set model to evaluation mode (disable dropout)
    loss_array = []
    number_of_tokens = []
    correct = 0
    total = 0
    
    with torch.no_grad(): # Disable gradient computation (faster, less memory)
        for input_ids, _, n_tokens in data:
            # Move input to device (GPU/CPU)
            input_ids = input_ids.to(device)

            # Create labels: shift input by 1, mask padding with -100
            labels = input_ids.clone().detach()
            labels[labels == tokenizer.pad_token_id] = -100 # Ignore padding in loss

            # Forward pass with labels (loss computed internally by model)
            output = model(input_ids, labels=labels) 
            loss_array.append(output.loss.item() * n_tokens) # Weighted loss
            number_of_tokens.append(n_tokens)

    # Compute metrics: average loss, perplexity, accuracy
    loss_to_return = sum(loss_array) / sum(number_of_tokens)
    ppl = math.exp(loss_to_return) # Perplexity = exp(loss)
    return ppl, loss_to_return

def train_model_1b(model, train_loader, dev_loader, tokenizer, lr=0.001, n_epochs=100, patience=3, min_delta=0.2, device="cpu"):
    """Train GPT2-LoRA with early stopping."""

    model = model.to(device) # Move model to GPU/CPU

    # Optimize only LoRA params
    optimizer = optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr)
    losses_train, losses_dev, sampled_epochs = [], [], []
    best_ppl = math.inf # Track best validation PPL
    best_model = None
    patience_counter = patience
    
    for epoch in range(n_epochs):
        # Training phase: one epoch
        loss = train_loop_1b(train_loader, optimizer, model, tokenizer, device)
        losses_train.append(loss)
        sampled_epochs.append(epoch)
        
        # Validation phase: evaluate on dev set
        ppl_dev, loss_dev = eval_loop_1b(dev_loader, model, tokenizer, device)
        losses_dev.append(loss_dev)

        improved = ppl_dev < (best_ppl - min_delta)

        # Print epoch metrics
        print(f"Epoch {epoch}: Train Loss={loss:.4f} | Dev Loss={loss_dev:.4f} | PPL={ppl_dev:.2f}")
        torch.cuda.empty_cache() # Free GPU memory

        if ppl_dev < best_ppl:
                    best_ppl = ppl_dev
                    best_model = copy.deepcopy(model)

        # Early stopping: save best model if PPL improves
        if improved:
            patience_counter = patience # Reset patience
        else:
            patience_counter -= 1 # Decrease patience
            if patience_counter <= 0:
                print(f"Early stopping at epoch {epoch}")
                break
    
    return best_model, best_ppl, losses_train, losses_dev
