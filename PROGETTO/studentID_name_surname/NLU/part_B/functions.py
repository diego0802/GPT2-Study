import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from conll import conlleval, evaluate
from sklearn.metrics import classification_report
from sklearn.metrics import accuracy_score
PAD_TOKEN = 0

def train_loop_hf(data, optimizer, criterion_slots, criterion_intents, model):
    """Train model for one epoch on intent and slot tasks."""

    model.train() # Set model to training mode (enable dropout)
    loss_array = []
    
    for batch in data:
        optimizer.zero_grad() # Reset gradients

        # Forward pass: get slot and intent logits
        slot_logits, intent_logits = model(batch['input_ids'], batch['attention_mask'])

        # Compute losses for both tasks
        loss_slot = criterion_slots(slot_logits.transpose(1, 2), batch['slot_ids'])
        loss_intent = criterion_intents(intent_logits, batch['intents'])
        
        # Balance the losses (joint training)
        loss = 0.5 * loss_slot + 0.5 * loss_intent
        
        loss_array.append(loss.item())
        loss.backward() # Backward pass (compute gradients)
        
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step() # Update weights

    return loss_array

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report
from conll import evaluate


def eval_loop_hf(data, criterion_slots, criterion_intents, model,
                 slot2id, id2slot, id2intent, model_type='gpt2'):
    """Evaluate model on validation/test set for intent and slot tasks."""

    model.eval()  # Set model to evaluation mode (disable dropout)
    loss_array = []

    ref_intents = []  # Ground truth intents
    hyp_intents = []  # Predicted intents
    ref_slots = []    # Ground truth slots
    hyp_slots = []    # Predicted slots

    with torch.no_grad():  # Disable gradient computation
        for batch in data:  # <-- FIX: era "for batch in enumerate(data)"
            # Forward pass: get slot and intent logits
            slot_logits, intent_logits = model(
                batch['input_ids'], batch['attention_mask']
            )

            # Compute losses
            loss_slot = criterion_slots(
                slot_logits.transpose(1, 2), batch['slot_ids']
            )
            loss_intent = criterion_intents(intent_logits, batch['intents'])

            loss = 0.5 * loss_slot + 0.5 * loss_intent
            loss_array.append(loss.item())

            # Intent inference: get most probable class
            out_intents = [
                id2intent[x] for x in torch.argmax(intent_logits, dim=1).tolist()
            ]
            gt_intents = [
                id2intent[x] for x in batch['intents'].tolist()
            ]
            ref_intents.extend(gt_intents)
            hyp_intents.extend(out_intents)

            # Slot inference: use word_ids for proper alignment
            output_slots = torch.argmax(slot_logits, dim=2)

            for i in range(len(batch['input_ids'])):
                # Get original words for this example
                words = batch['original_words'][i]

                # Get word_ids for this example
                word_ids_i = batch['word_ids'][i]

                # Build word → slot mappings (only for tokens with word_id, not special)
                pred_slots_by_word = {}
                gt_slots_by_word = {}

                for j, wid in enumerate(word_ids_i):
                    if wid is None or wid >= len(words):
                        continue  # Special tokens or out-of-range

                    # Prediction for this token (first sub-token of each word)
                    if wid not in pred_slots_by_word:
                        pred_id = output_slots[i][j].item()
                        pred_slots_by_word[wid] = id2slot.get(pred_id, 'O')

                    # Ground truth for this token (only if gt_id != -100)
                    gt_id = batch['slot_ids'][i][j].item()
                    if gt_id != -100 and gt_id in id2slot and wid not in gt_slots_by_word:
                        gt_slots_by_word[wid] = id2slot.get(gt_id, 'O')

                # Build sequences aligned to words
                pred_slots_seq = [
                    pred_slots_by_word.get(wid, 'O')
                    for wid in range(len(words))
                ]
                gt_slots_seq = [
                    gt_slots_by_word.get(wid, None)  # <-- None, non 'O'
                    for wid in range(len(words))
                ]

                # Filtra le parole con GT valido (g is not None)
                valid = [
                    (w, g, p)
                    for w, g, p in zip(words, gt_slots_seq, pred_slots_seq)
                    if g is not None
                ]
                if valid:
                    ref_slots.append([(w, g) for w, g, _ in valid])
                    hyp_slots.append([(w, p) for w, _, p in valid])

    # Compute metrics
    # Convert to conll format for evaluation
    ref_slots_conll = convert_to_conll_format(ref_slots)
    hyp_slots_conll = convert_to_conll_format(hyp_slots)

    try:
        results = evaluate(ref_slots_conll, hyp_slots_conll)
        if results is None:
            print("WARNING: evaluate() returned None!")
            results = {"total": {"f": 0, "p": 0, "r": 0}}
    except Exception as e:
        print("Warning in eval_loop:", e)
        results = {"total": {"f": 0, "p": 0, "r": 0}}

    # Intent metrics
    intent_acc = accuracy_score(ref_intents, hyp_intents)
    report_intent = classification_report(
        ref_intents, hyp_intents, zero_division=False, output_dict=True
    )
    intent_f1 = report_intent.get('macro avg', {}).get('f1-score', 0)

    # Extract slot metrics
    if results is not None:
        slot_f1 = results.get('total', {}).get('f', 0)
        slot_p = results.get('total', {}).get('p', 0)
        slot_r = results.get('total', {}).get('r', 0)
    else:
        slot_f1 = slot_p = slot_r = 0

    return (
        results, report_intent, loss_array,
        intent_acc, intent_f1, slot_f1, slot_p, slot_r,
        np.mean(loss_array),
    )

def convert_to_conll_format(slots_seq):
    """Convert slot sequences to CONLL format for evaluation."""

    converted = []
    for seq in slots_seq:
        converted_seq = []
        for word, slot in seq:
            # Case 1: 'O' label (Outside/No entity)
            if slot == 'O':
                converted_seq.append((word, 'O'))
            # Case 2: Already in BIO/S format (B-, I-, E-, S-)
            elif slot.startswith('B-') or slot.startswith('I-') or slot.startswith('E-') or slot.startswith('S-'):
                # If suffix is 'O', convert to simple 'O'
                if slot.split('-')[-1] == 'O':
                    converted_seq.append((word, 'O'))
                else:
                    converted_seq.append((word, slot))
            # Case 3: Plain label (e.g., 'flight', 'city') → convert to B- format
            else:
                converted_seq.append((word, f"B-{slot}"))
        converted.append(converted_seq)
    return converted