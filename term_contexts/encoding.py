"""Map a character span to the corresponding encoder output rows."""

from .matching import Match

MODEL = "distilbert/distilbert-base-multilingual-cased"
REVISION = "45c032ab32cc946ad88a166f7cb282f58c753c2e"


def window(total, first, stop, budget):
    if not 0 <= first < stop <= total:
        raise ValueError("Invalid token span")
    if stop - first > budget:
        raise ValueError("Target is longer than the available token window")
    remaining = budget - (stop - first)
    left = max(0, first - remaining // 2)
    right = min(total, left + budget)
    return max(0, right - budget), right


def prepare(hit: Match, tokenizer, max_length: int):
    if not 0 <= hit.start < hit.end <= len(hit.sentence):
        raise ValueError("Invalid character span")
    tokens = tokenizer(hit.sentence, add_special_tokens=False, return_offsets_mapping=True)
    ids = tokens["input_ids"]
    offsets = tokens["offset_mapping"]
    if len(ids) != len(offsets):
        raise ValueError("Expected one offset per token")
    target = [i for i, (a, b) in enumerate(offsets)
              if a < b and b > hit.start and a < hit.end]
    if not target:
        raise ValueError("No token overlaps the target")

    budget = max_length - tokenizer.num_special_tokens_to_add(pair=False)
    left, right = window(len(ids), target[0], target[-1] + 1, budget)
    wrap = tokenizer.build_inputs_with_special_tokens
    input_ids = list(wrap(ids[left:right]))
    # Trace the wrapper positions without assuming a fixed number of prefix tokens.
    markers = [-i - 1 for i in range(left, right)]
    layout = list(wrap(markers))
    if (len(input_ids) > max_length or len(input_ids) != len(layout)
            or [x for x in layout if x < 0] != markers):
        raise ValueError("Unexpected special-token layout")
    selected = {-i - 1 for i in target}
    positions = [i for i, marker in enumerate(layout) if marker in selected]
    return input_ids, positions


class Encoder:
    """Single-sentence inference for BERT-style encoders with a fast tokenizer."""

    def __init__(self, checkpoint=MODEL):
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=REVISION, use_fast=True)
        if not self.tokenizer.is_fast:
            raise ValueError("Character offsets require a fast tokenizer")
        self.model = AutoModel.from_pretrained(checkpoint, revision=REVISION, use_safetensors=True).eval()

    def encode(self, hit: Match):
        import torch

        ids, positions = prepare(hit, self.tokenizer, self.model.config.max_position_embeddings)
        with torch.inference_mode():
            hidden = self.model(input_ids=torch.tensor([ids])).last_hidden_state
            return hidden[0, positions].float().mean(dim=0)
