"""What a sentence means, as a vector: sentences that say something alike point in a similar direction.

The memory uses it to find "My daughter Lily loves circles" when somebody speaks of a little girl. Runs on
this computer with MLX, like the language model.
"""

import numpy as np

MODEL = "mlx-community/Qwen3-Embedding-0.6B-8bit"
# The model was trained to be told what a question is for. What is stored goes in as it is.
ASK = "Instruct: Given a request to a household robot, find what it was told that helps to fulfil it\nQuery:"


class Meaning:
    name = MODEL  # vectors of different models cannot be compared, so the memory notes this

    def __init__(self):
        from mlx_lm import load

        self.model, self.tokenizer = load(MODEL)

    def __call__(self, text: str, asked: bool = False) -> np.ndarray:
        """A vector of length 1. `asked`: the text is a request and not something to be stored."""
        import mlx.core as mx

        tokens = self.tokenizer.encode(ASK + text if asked else text)
        if tokens[-1] != self.tokenizer.pad_token_id:  # the last token is the one that sums up the sentence
            tokens.append(self.tokenizer.pad_token_id)
        last = self.model.model(mx.array([tokens]))[0, -1].astype(mx.float32)
        return np.array(last / mx.linalg.norm(last))
