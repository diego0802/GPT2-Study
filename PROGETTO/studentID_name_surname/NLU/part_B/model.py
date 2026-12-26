import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Model, BertModel

class GPT2ForIntentSlots(nn.Module):
    """GPT2 model with classification heads for intent and slot filling."""

    def __init__(self, model_name='openai-community/gpt2', n_intents=21, n_slots=140, dropout=0.1):
        super().__init__()
        # Load pre-trained GPT2 model (decoder-only)
        self.gpt2 = GPT2Model.from_pretrained(model_name)
        self.hidden_size = self.gpt2.config.hidden_size

        # Classification heads
        self.slot_classifier = nn.Linear(self.hidden_size, n_slots) # Slot per token
        self.intent_classifier = nn.Linear(self.hidden_size, n_intents) # Intent per sequence

        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)

        # Initialize new layers (pre-trained layers already initialized)
        self._init_weights()
        
    def _init_weights(self):
        """Initialize classification heads with small random values."""

        for m in [self.slot_classifier, self.intent_classifier]:
            torch.nn.init.uniform_(m.weight, -0.01, 0.01)
            if m.bias is not None:
                m.bias.data.fill_(0.01)
    
    def forward(self, input_ids, attention_mask):
        """Forward pass: return slot and intent logits."""

        # Get hidden states from pre-trained GPT2
        outputs = self.gpt2(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state
        
        # Slot prediction: classify each token
        slot_logits = self.slot_classifier(self.dropout(hidden_states))
        
        # Intent prediction: use last token (EOS with left padding)
        # With left padding, the last token is always EOS
        last_hidden = hidden_states[:, -1, :]  # Last token hidden state
        intent_logits = self.intent_classifier(self.dropout(last_hidden))
        
        return slot_logits, intent_logits

class BertForIntentSlots(nn.Module):
    """BERT model with classification heads for intent and slot filling."""

    def __init__(self, model_name='bert-base-uncased', n_intents=21, n_slots=140, dropout=0.1):
        super().__init__()
        # Load pre-trained BERT model (encoder-only)
        self.bert = BertModel.from_pretrained(model_name, add_pooling_layer=False)
        self.hidden_size = self.bert.config.hidden_size

        # Classification heads
        self.slot_classifier = nn.Linear(self.hidden_size, n_slots) # Slot per token
        self.intent_classifier = nn.Linear(self.hidden_size, n_intents) # Intent per sequence

        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)
        
        # Initialize new layers (pre-trained layers already initialized)
        self._init_weights()
        
    def _init_weights(self):
        """Initialize classification heads with small random values."""

        for m in [self.slot_classifier, self.intent_classifier]:
            torch.nn.init.uniform_(m.weight, -0.01, 0.01)
            if m.bias is not None:
                m.bias.data.fill_(0.01)
        
    def forward(self, input_ids, attention_mask):
        """Forward pass: return slot and intent logits."""

        # Get hidden states from pre-trained BERT
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state
        
        # Slot prediction: classify each token (sequence labeling)
        slot_logits = self.slot_classifier(self.dropout(hidden_states))
        
        # Intent prediction: use CLS token (first token)
        # CLS token is designed for sequence classification in BERT
        cls_hidden = hidden_states[:, 0, :] # CLS token hidden state
        intent_logits = self.intent_classifier(self.dropout(cls_hidden))
        
        return slot_logits, intent_logits