import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import time
import pandas as pd
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.utils.class_weight import compute_class_weight
from utils import *
from model import GPT2ForIntentSlots, BertForIntentSlots
from functions import train_loop_hf, eval_loop_hf

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def experiment_2b():
    # Download and load dataset-
    download_atis()
    train_raw = load_data('dataset/ATIS/train.json')
    test_raw = load_data('dataset/ATIS/test.json')
    train_raw, dev_raw = create_dev_set(train_raw, portion=0.10)
    
    # Build vocabulary with Lang
    print("Building vocabulary with Lang...")

    # Collect all words from training utterances
    words = sum([x['utterance'].split() for x in train_raw], [])

    # Collect all slots and intents from entire corpus (train + dev + test)
    corpus = train_raw + dev_raw + test_raw
    slots = set(sum([line['slots'].split() for line in corpus], []))
    intents = set([line['intent'] for line in corpus])

    # Create Lang object with all vocabularies (word2id, slot2id, intent2id)
    lang = Lang(words, intents, slots, cutoff=0)
    
    # Extract dictionaries from Lang object
    word2id = lang.word2id # Word → ID mapping
    id2word = lang.id2word # ID → Word mapping (reverse)
    slot2id = lang.slot2id # Slot label → ID mapping
    id2slot = lang.id2slot # ID → Slot label mapping (reverse)
    intent2id = lang.intent2id # Intent label → ID mapping
    id2intent = lang.id2intent # ID → Intent label mapping (reverse)

    # Print vocabulary sizes for verification
    print(f"   Vocabulary: {len(word2id)} words")
    print(f"   Slot: {len(slot2id)}")
    print(f"   Intent: {len(intent2id)}")

    best_per_group = {}
    
   # ============================================================
    # Experiment definition for Part 2.B
    # 4 model groups (BERT-base, BERT-large, GPT-2-base, GPT-2-medium)
    # Each group has a BASE cfg and 3 incremental steps
    # (different lr / dropout / batch_size).
    # ============================================================

    # --- Group 1: BERT-base ---
    BERT_BASE = {
        "model_type": "bert",
        "model_size": "base",
        "hf_name": "bert-base-uncased",
        "lr": 5e-5,
        "batch_size": 32,
        "dropout": 0.1,
        "weight_decay": 0.01,
        "n_epochs": 80,
        "patience": 10,
        "warmup_ratio": 0.05,
    }
    BERT_BASE_STEPS = [
        {"name": "bert_base_lr5e-5", "changes": {},
        "comment": "BERT-base baseline: lr=5e-5, batch=32, dropout=0.1"},
        {"name": "bert_base_lr3e-5_b64", "changes": {"lr": 3e-5, "batch_size": 64},
        "comment": "BERT-base: lower lr (3e-5), larger batch (64)"},
        {"name": "bert_base_lr4e-5_dr0.15", "changes": {"lr": 4e-5, "dropout": 0.15, "weight_decay": 0.02},
        "comment": "BERT-base: lr=4e-5, higher dropout (0.15), wd=0.02"},
    ]

    # --- Group 2: BERT-large ---
    BERT_LARGE = {
        "model_type": "bert",
        "model_size": "large",
        "hf_name": "bert-large-uncased",
        "lr": 1e-5,
        "batch_size": 16,
        "dropout": 0.1,
        "weight_decay": 0.01,
        "n_epochs": 50,
        "patience": 10,
        "warmup_ratio": 0.05,
    }
    BERT_LARGE_STEPS = [
        {"name": "bert_large_lr1e-5", "changes": {},
        "comment": "BERT-large baseline: lr=1e-5, batch=16, dropout=0.1"},
        {"name": "bert_large_lr1.5e-5_dr0.15", "changes": {"lr": 1.5e-5, "dropout": 0.15, "weight_decay": 0.02, "warmup_ratio": 0.08},
        "comment": "BERT-large: lr=1.5e-5, dropout=0.15, wd=0.02, warmup=0.08"},
        {"name": "bert_large_lr2e-5_b8", "changes": {"lr": 2e-5, "batch_size": 8, "warmup_ratio": 0.05},
        "comment": "BERT-large: lr=2e-5, batch=8"},
    ]

    # --- Group 3: GPT-2 base ---
    GPT2_BASE = {
        "model_type": "gpt2",
        "model_size": "base",
        "hf_name": "openai-community/gpt2",
        "lr": 1e-4,
        "batch_size": 32,
        "dropout": 0.1,
        "weight_decay": 0.05,
        "n_epochs": 100,
        "patience": 10,
        "warmup_ratio": 0.05,
    }
    GPT2_BASE_STEPS = [
        {"name": "gpt2_base_lr1e-4", "changes": {},
        "comment": "GPT-2-base baseline: lr=1e-4, batch=32, dropout=0.1"},
        {"name": "gpt2_base_lr3e-5", "changes": {"lr": 3e-5, "weight_decay": 0.01},
        "comment": "GPT-2-base: lower lr (3e-5)"},
        {"name": "gpt2_base_lr5e-5_b64", "changes": {"lr": 5e-5, "batch_size": 64, "n_epochs": 70, "patience": 12},
        "comment": "GPT-2-base: lr=5e-5, larger batch (64)"},
    ]

    # --- Group 4: GPT-2 medium ---
    GPT2_MEDIUM = {
        "model_type": "gpt2",
        "model_size": "medium",
        "hf_name": "openai-community/gpt2-medium",
        "lr": 5e-5,
        "batch_size": 24,
        "dropout": 0.1,
        "weight_decay": 0.01,
        "n_epochs": 60,
        "patience": 12,
        "warmup_ratio": 0.05,
    }
    GPT2_MEDIUM_STEPS = [
        {"name": "gpt2_medium_lr5e-5", "changes": {},
        "comment": "GPT-2-medium baseline: lr=5e-5, batch=24, dropout=0.1"},
        {"name": "gpt2_medium_lr3e-5_dr0.15", "changes": {"lr": 3e-5, "batch_size": 32, "dropout": 0.15, "weight_decay": 0.02, "warmup_ratio": 0.08, "n_epochs": 70, "patience": 15},
        "comment": "GPT-2-medium: lr=3e-5, batch=32, dropout=0.15, wd=0.02"},
        {"name": "gpt2_medium_lr2e-5_b8", "changes": {"lr": 2e-5, "batch_size": 8, "dropout": 0.1, "weight_decay": 0.01, "warmup_ratio": 0.05, "n_epochs": 80, "patience": 15},
        "comment": "GPT-2-medium: lr=2e-5, batch=8"},
    ]

    # --- Combine all groups into a single list of (name, cfg, comment) ---
    GROUPS = [
        ("bert_base", BERT_BASE, BERT_BASE_STEPS),
        ("bert_large", BERT_LARGE, BERT_LARGE_STEPS),
        ("gpt2_base", GPT2_BASE, GPT2_BASE_STEPS),
        ("gpt2_medium", GPT2_MEDIUM, GPT2_MEDIUM_STEPS),
    ]
    
    all_results = []
    for group_name, base, steps in GROUPS:
        resolved = resolve_group(base, steps)
        for step in resolved:
            cfg = step["config"]
            print(f"\n{'='*70}")
            print(f"GROUP:   {group_name}")
            print(f"STEP:    {step['name']}")
            print(f"cfg:  {cfg}")
            print(f"COMMENT: {step['comment']}")
            print(f"{'='*70}")
            start_time = time.time()
        
            # Setup tokenizer and model based on model type
            if cfg['model_type'] == 'gpt2':
                # GPT2: left padding (EOS at end for intent classification)
                tokenizer = AutoTokenizer.from_pretrained(cfg['hf_name'], add_prefix_space=True)
                tokenizer.pad_token = tokenizer.eos_token
                tokenizer.padding_side = "left"
                pad_token_id = tokenizer.eos_token_id
                model = GPT2ForIntentSlots(
                    model_name=cfg['hf_name'],
                    n_intents=len(intent2id),
                    n_slots=len(slot2id),
                    dropout=cfg['dropout']
                )
            elif cfg['model_type'] == 'bert':
                # BERT: right padding (CLS at beginning for intent classification)
                tokenizer = AutoTokenizer.from_pretrained(cfg['hf_name'])
                pad_token_id = tokenizer.pad_token_id
                model = BertForIntentSlots(
                    model_name=cfg['hf_name'],
                    n_intents=len(intent2id),
                    n_slots=len(slot2id),
                    dropout=cfg['dropout']
                )
            # Move model to device
            model.to(DEVICE)
            
            # Count parameters for reporting
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"   Total Parameters: {total_params/1_000_000:.2f}M")
            
            # Create Datasets
            train_dataset = ATISDataset(
                train_raw, 
                tokenizer, 
                slot2id, 
                intent2id, 
                model_type=cfg['model_type']
            )
            dev_dataset = ATISDataset(
                dev_raw, 
                tokenizer, 
                slot2id, 
                intent2id, 
                model_type=cfg['model_type']
            )
            test_dataset = ATISDataset(
                test_raw, 
                tokenizer, 
                slot2id, 
                intent2id, 
                model_type=cfg['model_type']
            )
            
            # Create DataLoaders
            # Train: shuffled, uses cfg batch_size
            train_loader = DataLoader(
                train_dataset, 
                batch_size=cfg['batch_size'], 
                shuffle=True, 
                collate_fn=lambda b: collate_fn_hf(b, pad_token_id=pad_token_id, model_type=cfg['model_type'])
            )

            # Dev/Test: no shuffle
            dev_loader = DataLoader(
                dev_dataset, 
                batch_size=cfg['batch_size'], 
                collate_fn=lambda b: collate_fn_hf(b, pad_token_id=pad_token_id, model_type=cfg['model_type'])
            )
            test_loader = DataLoader(
                test_dataset, 
                batch_size=cfg['batch_size'], 
                collate_fn=lambda b: collate_fn_hf(b, pad_token_id=pad_token_id, model_type=cfg['model_type'])
            )
            
            # Setup Optimizer
            optimizer = optim.AdamW(
                model.parameters(), 
                lr=cfg['lr'],
                weight_decay=cfg['weight_decay']
            )
            
            # Scheduler with warmup
            num_training_steps = len(train_loader) * cfg['n_epochs']
            num_warmup_steps = int(cfg['warmup_ratio'] * num_training_steps)
            scheduler = get_linear_schedule_with_warmup(
                optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=num_training_steps
            )

            # Calculate class weights for slots (handle class imbalance)
            print("\n=== Slot Class Weights ===")
            all_slots = []
            for example in train_raw:
                for slot in example['slots'].split():
                    if slot in slot2id:
                        all_slots.append(slot)

            # Convert to numpy array for compute_class_weight
            present_slots = np.array(list(set(all_slots)))
            class_weights = compute_class_weight('balanced', classes=present_slots, y=all_slots)

            # Create weight tensor for ALL slots
            class_weights_tensor = torch.ones(len(slot2id), dtype=torch.float32).to(DEVICE)
            for slot, weight in zip(present_slots, class_weights):
                slot_id = slot2id[slot]
                class_weights_tensor[slot_id] = weight

            # Normalize and clamp weights
            class_weights_tensor = class_weights_tensor / class_weights_tensor.mean()
            class_weights_tensor = torch.clamp(class_weights_tensor, max=5.0)

            print(f"Slot Class weights shape: {class_weights_tensor.shape}")

            # Calculate class weights for intents
            all_intents = [example['intent'] for example in train_raw if example['intent'] in intent2id]

            # Convert to numpy array
            present_intents = np.array(list(set(all_intents)))
            class_weights_intents = compute_class_weight('balanced', classes=present_intents, y=all_intents)

            # Create weight tensor for ALL intents
            class_weights_tensor_intents = torch.ones(len(intent2id), dtype=torch.float32).to(DEVICE)
            for intent, weight in zip(present_intents, class_weights_intents):
                intent_id = intent2id[intent]
                class_weights_tensor_intents[intent_id] = weight

            # Normalize and clamp weights
            class_weights_tensor_intents = class_weights_tensor_intents / class_weights_tensor_intents.mean()
            class_weights_tensor_intents = torch.clamp(class_weights_tensor_intents, max=5.0)

            print(f"Intents Class weights shape: {class_weights_tensor_intents.shape}")
            
            # Create loss functions with class weights
            criterion_slots = nn.CrossEntropyLoss(
                ignore_index=-100,  # Ignore padding/sub-token positions
            weight=class_weights_tensor
            )
            criterion_intents = nn.CrossEntropyLoss(weight=class_weights_tensor_intents)
            
            # Training loop
            best_f1 = 0
            best_model = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            losses_train, losses_dev, sampled_epochs = [], [], []
            epoch_times = []
            best_epoch = 0
            patience = cfg['patience']
            
            for epoch in range(cfg['n_epochs']):
                epoch_start = time.time()
                
                # Training phase
                loss = train_loop_hf(train_loader, optimizer, criterion_slots, criterion_intents, model)
                avg_train_loss = np.mean(loss)
                losses_train.append(avg_train_loss)
                sampled_epochs.append(epoch)
                
                scheduler.step() # Update learning rate
                epoch_time = time.time() - epoch_start
                epoch_times.append(epoch_time)
                
                # Validation phase
                results_dev, intent_res, loss_dev, intent_acc, intent_f1, slot_f1, slot_p, slot_r, avg_dev_loss = eval_loop_hf(
                    dev_loader, 
                    criterion_slots, 
                    criterion_intents, 
                    model,
                    slot2id, 
                    id2slot, 
                    id2intent,
                    model_type=cfg['model_type']
                )
                losses_dev.append(avg_dev_loss)

                # Print epoch metrics
                print(f"Epoch {epoch}: "
                    f"Slot F1={slot_f1:.3f} | Slot P={slot_p:.3f} | Slot R={slot_r:.3f} | "
                    f"Intent Acc={intent_acc:.3f} | Intent F1={intent_f1:.3f} | "
                    f"Train Loss={avg_train_loss:.3f} | Dev Loss={avg_dev_loss:.3f} | "
                    f"Time={epoch_time:.1f}s")
                
                # Early stopping: save best model if Slot F1 improves
                if slot_f1 > best_f1:
                    best_f1 = slot_f1
                    best_model = model.state_dict()
                    best_epoch = epoch
                    patience = cfg['patience']
                else:
                    patience -= 1
                    if patience <= 0:
                        print(f"⏹️ Early stopping at epoch {epoch}")
                        break
            
            # Final test evaluation
            model.load_state_dict(best_model)
            model.to(DEVICE)
            
            results_test, intent_res, loss_dev, intent_acc, intent_f1, slot_f1, slot_p, slot_r, avg_dev_loss = eval_loop_hf(
                test_loader, 
                criterion_slots, 
                criterion_intents, 
                model,
                slot2id, 
                id2slot, 
                id2intent,
                model_type=cfg['model_type']
            )
            
            # Calculate additional metrics
            elapsed = time.time() - start_time
            avg_epoch_time = np.mean(epoch_times) if epoch_times else 0
            
            # Store results
            results = {
                "cfg": cfg,
                "model": f"{cfg['model_type']}-{cfg['model_size']}",
                "lr": cfg['lr'],
                "batch_size": cfg['batch_size'],
                "dropout": cfg['dropout'],
                "params_total": total_params,
                "params_trainable": trainable_params,
                "slot_f1": slot_f1,
                "slot_p": slot_p,
                "slot_r": slot_r,
                "intent_acc": intent_acc,
                "intent_f1": intent_f1,
                "best_epoch": best_epoch,
                "total_epochs": len(sampled_epochs),
                "time_total": elapsed,
                "time_avg_epoch": avg_epoch_time,
                "best_train_loss": min(losses_train) if losses_train else 0,
                "best_dev_loss": min(losses_dev) if losses_dev else 0
            }
            all_results.append(results)
            pd.DataFrame(all_results).to_csv("final_results_2B_all_cfgs.csv", index=False)
            
            print(f"\n Test Results: Slot F1={slot_f1:.3f} | Intent Acc={intent_acc:.3f} | Time: {elapsed:.1f}s")

            if group_name not in best_per_group or slot_f1 > best_per_group[group_name]['slot_f1']:
                    best_per_group[group_name] = {
                        'slot_f1': slot_f1,
                        'model_state': {k: v.cpu().clone() for k, v in model.state_dict().items()},
                        'config': cfg,
                    }
            
            # Save report (CSV + plot)
            save_report_2b(
                config=cfg,
                losses_train=losses_train,
                losses_dev=losses_dev,
                sampled_epochs=sampled_epochs,
                final_slot_f1=slot_f1,
                final_slot_p=slot_p,
                final_slot_r=slot_r,
                final_intent_acc=intent_acc,
                final_intent_f1=intent_f1
            )
            
            # Save best model
        for group_name, best in best_per_group.items():
                torch.save(best['model_state'], f"/mnt/hf_cache/best_2B_{group_name}.pt")
                print(f"Saved best {group_name}: Slot F1={best['slot_f1']:.3f}")
        
    # Final Table
    print("\n" + "="*160)
    print("Final Table")
    print("="*160)
    print(f"{'Model':<14} {'LR':<10} {'Batch':<8} {'Dropout':<10} "
        f"{'Slot F1':<10} {'Slot P':<10} {'Slot R':<10} "
        f"{'Intent Acc':<12} {'Intent F1':<10} "
        f"{'Best Ep':<8} {'Params (M)':<12} {'Time (s)':<10}")
    print("-"*160)

    # Print all cfgurations results
    for result in all_results:
        params_m = result['params_total'] / 1_000_000
        print(f"{result['model']:<14} {result['lr']:<10.0e} {result['batch_size']:<8} {result['dropout']:<10} "
            f"{result['slot_f1']:<10.3f} {result['slot_p']:<10.3f} {result['slot_r']:<10.3f} "
            f"{result['intent_acc']:<12.3f} {result['intent_f1']:<10.3f} "
            f"{result['best_epoch']:<8} {params_m:<12.2f} {result['time_total']:<10.1f}")

    print("="*160)

    # Find best model for Slot F1
    best_result = max(all_results, key=lambda x: x['slot_f1'])

    # Save all results to CSV
    df_csv = pd.DataFrame(all_results)
    df_csv.to_csv("final_results_2B_all_cfgs.csv", index=False)
    print(f"\n CSV saved: final_results_2B_all_cfgs.csv ({len(all_results)} cfgurations)")

    # Print best model summary
    print("\n Best Model (Slot F1):")
    print(f"  Model={best_result['model']}, LR={best_result['lr']:.0e}, Batch={best_result['batch_size']}, Dropout={best_result['dropout']}")
    print(f"  Slot F1={best_result['slot_f1']:.3f} | Slot P={best_result['slot_p']:.3f} | Slot R={best_result['slot_r']:.3f}")
    print(f"  Intent Acc={best_result['intent_acc']:.3f} | Intent F1={best_result['intent_f1']:.3f}")
    print(f"  Parameters: {best_result['params_total']/1_000_000:.2f}M")
    print(f"  Time: {best_result['time_total']:.1f}s")

if __name__ == "__main__":
    experiment_2b()