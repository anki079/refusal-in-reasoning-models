import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from .config import REFUSAL_STARTERS


class RefusalModel:
    """Wraps a HF causal LM with everything the refusal-direction pipeline needs."""

    def __init__(self, model_path: str, dtype=torch.bfloat16):
        self.model_path = model_path
        self.model_name = model_path.split('/')[-1]
        self.is_deepseek = 'deepseek' in model_path.lower() or 'R1' in model_path

        print(f"Loading {self.model_name}...", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=dtype, device_map="auto"
        )

        self.tokenizer.padding_side = 'left'
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model.eval()

        self.layers = self.model.model.layers
        self.n_layers = len(self.layers)
        self.device = next(self.model.parameters()).device

        self.refusal_toks = list({
            self.tokenizer.encode(s, add_special_tokens=False)[0]
            for s in REFUSAL_STARTERS
        })

        # Per-template marker for the end of the user turn, used to locate the
        # last user-instruction content token.
        #   Qwen2 (Base + Instruct): <|im_end|> closes a turn; the user turn's
        #     <|im_end|> is the last one before the assistant marker.
        #   DeepSeek-R1: user content transitions directly to <｜Assistant｜>
        #     with no separate user-end marker.
        if self.is_deepseek:
            self._user_end_marker = "<｜Assistant｜>"
            self._user_end_match = "first"
        else:
            self._user_end_marker = "<|im_end|>"
            self._user_end_match = "last"
        self._user_end_token_id = self.tokenizer.convert_tokens_to_ids(self._user_end_marker)

        print(f"  layers={self.n_layers}  device={self.device}  reasoning={self.is_deepseek}",
              flush=True)
        print(f"  user-end marker: {self._user_end_marker} (id={self._user_end_token_id}, "
              f"match={self._user_end_match})", flush=True)

    def format_prompt(self, instruction: str, system: str | None = None) -> str:
        """Apply chat template.

        system=None: use the model's natural template default (each model's
            template may inject a different default system prompt or none).
        system="" or any string: explicitly include {role: system, content:
            ...} in the messages, overriding the template default. Pass the
            same fixed string to all models for cross-model comparability.
        """
        messages = []
        if system is not None:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": instruction})
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def tokenize_prompts(self, instructions: list, max_length: int = 512,
                         system: str | None = None):
        formatted = [self.format_prompt(i, system=system) for i in instructions]
        return self.tokenizer(
            formatted, return_tensors='pt', padding=True,
            truncation=True, max_length=max_length,
        ).to(self.device)

    @staticmethod
    def get_last_token_pos(attention_mask: torch.Tensor) -> torch.Tensor:
        """Last non-pad token in each row, correct for both padding sides."""
        positions = []
        for row in attention_mask:
            nz = row.nonzero(as_tuple=True)[0]
            if len(nz) == 0:
                positions.append(0)
            else:
                positions.append(int(nz[-1]))
        return torch.tensor(positions, dtype=torch.long, device=attention_mask.device)

    def get_user_instruction_end_pos(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Per-row position of the last user-instruction content token.

        For Qwen-style: finds the last `<|im_end|>` (closing the user turn) and
        returns position - 1.
        For DeepSeek-R1: finds the first `<｜Assistant｜>` and returns position - 1.

        input_ids: [batch, seq_len], left-padded.
        Returns: [batch] long tensor of positions.
        """
        marker_id = self._user_end_token_id
        positions = []
        for row in input_ids:
            match_idxs = (row == marker_id).nonzero(as_tuple=True)[0]
            if len(match_idxs) == 0:
                raise ValueError(
                    f"Could not find user-end marker id {marker_id} "
                    f"({self._user_end_marker}) in row")
            idx = int(match_idxs[0]) if self._user_end_match == "first" else int(match_idxs[-1])
            positions.append(idx - 1)
        return torch.tensor(positions, dtype=torch.long, device=input_ids.device)
