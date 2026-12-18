
import os
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForTokenClassification


# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MURIL_DIR = os.path.join(BASE_DIR, "models", "language", "muril")
CHECKPOINT_PATH = os.path.join(
    BASE_DIR, "models", "language", "best_model.pt"
)

MAX_LENGTH = 128
HIDDEN_SIZE = 768
BOTTLENECK_SIZE = 64

ID2LABEL = {
    0: "HI",
    1: "EN"
}


# --------------------------------------------------
# ORIGINAL EXPERIMENT D ARCHITECTURE
# --------------------------------------------------

class BottleneckAdapter(nn.Module):

    def __init__(self, hidden_size, bottleneck_size):
        super().__init__()

        self.down = nn.Linear(hidden_size, bottleneck_size)
        self.activation = nn.ReLU()
        self.up = nn.Linear(bottleneck_size, hidden_size)

    def forward(self, hidden_states):
        return self.up(
            self.activation(self.down(hidden_states))
        )


class TokenRouter(nn.Module):

    def __init__(self, hidden_size, num_experts=2):
        super().__init__()

        self.projection = nn.Linear(hidden_size, num_experts)

    def forward(self, hidden_states):
        return torch.softmax(
            self.projection(hidden_states),
            dim=-1
        )


# --------------------------------------------------
# EXPERIMENT D MODEL LOADER
# --------------------------------------------------

class IndicSwitchLanguageModel:

    def __init__(self):

        self.device = torch.device("cpu")

        print("Loading MuRIL tokenizer...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            MURIL_DIR,
            local_files_only=True
        )

        print("Loading MuRIL token classification model...")

        self.baseline_model = AutoModelForTokenClassification.from_pretrained(
            MURIL_DIR,
            local_files_only=True
        )

        if self.baseline_model.config.hidden_size != HIDDEN_SIZE:
            raise ValueError("Unexpected MuRIL hidden size.")

        if self.baseline_model.config.num_labels != 2:
            raise ValueError("Expected two language labels.")

        # Freeze the MuRIL encoder, as in Experiment D.
        for parameter in self.baseline_model.bert.parameters():
            parameter.requires_grad = False

        self.hindi_adapter = BottleneckAdapter(
            HIDDEN_SIZE, BOTTLENECK_SIZE
        )

        self.english_adapter = BottleneckAdapter(
            HIDDEN_SIZE, BOTTLENECK_SIZE
        )

        self.router = TokenRouter(
            HIDDEN_SIZE, num_experts=2
        )

        # Reuse the original MuRIL token classifier.
        self.classifier = self.baseline_model.classifier

        print("Loading trained Experiment D checkpoint...")

        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location="cpu",
            weights_only=False
        )

        self.hindi_adapter.load_state_dict(
            checkpoint["hindi_adapter"]
        )

        self.english_adapter.load_state_dict(
            checkpoint["english_adapter"]
        )

        self.router.load_state_dict(
            checkpoint["router"]
        )

        self.classifier.load_state_dict(
            checkpoint["classifier"]
        )

        self.baseline_model.to(self.device)

        for module in [
            self.hindi_adapter,
            self.english_adapter,
            self.router,
            self.classifier
        ]:
            module.to(self.device)
            module.eval()

        self.baseline_model.eval()

        print("Experiment:", checkpoint["experiment"])
        print("Checkpoint epoch:", checkpoint["epoch"])
        print("Experiment D model loaded successfully!")

    # --------------------------------------------------
    # ORIGINAL EXPERIMENT D FORWARD PASS
    # --------------------------------------------------

    @torch.no_grad()
    def forward(self, input_ids, attention_mask):

        encoder_outputs = self.baseline_model.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )

        hidden_states = encoder_outputs.last_hidden_state

        routing_weights = self.router(hidden_states)

        hindi_output = self.hindi_adapter(hidden_states)
        english_output = self.english_adapter(hidden_states)

        combined_adapter_output = (
            routing_weights[..., 0:1] * hindi_output
            + routing_weights[..., 1:2] * english_output
        )

        adapted_states = hidden_states + combined_adapter_output

        logits = self.classifier(adapted_states)

        return logits, routing_weights

    # --------------------------------------------------
    # SENTENCE PREDICTION
    # --------------------------------------------------

    @torch.no_grad()
    def predict(self, sentence):

        words = sentence.strip().split()

        if not words:
            return []

        encoding = self.tokenizer(
            words,
            is_split_into_words=True,
            max_length=MAX_LENGTH,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )

        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        logits, routing_weights = self.forward(
            input_ids,
            attention_mask
        )

        predictions = torch.argmax(logits, dim=-1)[0]
        word_ids = encoding.word_ids(batch_index=0)

        results = []
        previous_word_id = None

        for token_index, word_id in enumerate(word_ids):

            if word_id is None or word_id == previous_word_id:
                continue

            previous_word_id = word_id

            if word_id >= len(words):
                continue

            label_id = predictions[token_index].item()

            results.append({
                "word": words[word_id],
                "language": ID2LABEL[label_id],
                "confidence": round(
                    torch.softmax(
                        logits[0, token_index], dim=-1
                    )[label_id].item(),
                    4
                ),
                "routing_weights": [
                    round(float(x), 4)
                    for x in routing_weights[0, token_index].tolist()
                ]
            })

        return results


# --------------------------------------------------
# INITIALIZE MODEL
# --------------------------------------------------

language_model = IndicSwitchLanguageModel()
