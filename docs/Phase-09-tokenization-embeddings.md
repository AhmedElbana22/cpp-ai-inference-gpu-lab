# Phase 09 - Tokenization & Embeddings

## Objective

This phase adds an isolated Python reference experiment to the repository. It demonstrates how natural-language text becomes tokens, how tokens map to integer IDs, how IDs retrieve learned vectors from a model's input embedding table, and how a pretrained Transformer encoder produces contextualized representations.

The repository's C++ application remains independent. No C++ source, header, CMake target, or CTest target is changed for this experiment.

## Natural Language Processing and vocabulary

**Natural Language Processing (NLP)** is the area of computing concerned with processing and working with human language. Neural language models cannot directly consume a sentence as ordinary text characters. A model's input pipeline converts text into a sequence of discrete token identifiers.

A **vocabulary** is the mapping between the tokens known to a tokenizer and integer IDs. A vocabulary has a model-specific size and is part of the tokenizer/model pairing. A token ID is an integer lookup index; it is not itself a vector and does not encode meaning as a standalone number.

## Tokenization: words and subwords

**Tokenization** divides input text into pieces called tokens. A simple Python whitespace split (`text.split()`) separates the sentence at whitespace. It is useful as a baseline, but it leaves punctuation attached to words and cannot divide an unfamiliar long word into smaller reusable pieces.

A **subword tokenizer** can split a word into smaller vocabulary items. This can reduce the need to store every possible whole word in a fixed vocabulary and can represent some rare or previously unseen words as combinations of known pieces. The selected `distilbert/distilbert-base-uncased` checkpoint uses **WordPiece** tokenization. The experiment reports the tokenizer implementation detected from the loaded tokenizer rather than assuming that every future model uses WordPiece.

The script does not implement tokenization itself. It calls `AutoTokenizer.from_pretrained(model_id)` and uses the tokenizer's actual output.

## Token IDs, special tokens, and attention masks

The tokenizer produces a sequence of token strings and an aligned sequence of integer **token IDs**. The ID at a position indexes the vocabulary row for that token.

The tokenizer may add **special tokens** required by the model's input format. For the DistilBERT/BERT family these include tokens such as `[CLS]` and `[SEP]`; the exact special-token map is read from the loaded tokenizer and printed by the script. The special tokens are model-specific and should not be assumed for every checkpoint.

An **attention mask** marks which sequence positions contain real input tokens and which positions are padding. In the common convention, `1` means a real token and `0` means padding. The experiment encodes one sentence without requesting padding, so its attention mask will normally contain only `1`s. A padded batch could contain `0` values.

The script displays a position/token/ID/mask table and decodes the returned IDs twice: once retaining special tokens and once skipping them. Decoding is a useful inspection step, but it is not guaranteed to reproduce every original whitespace or formatting detail exactly.

## Embedding tables and token lookup vectors

An **embedding table** is a learned matrix stored by the model. Its rows correspond to vocabulary IDs, and its columns are the dimensions of the model's embedding space. The experiment obtains the model's input embedding module with:

```python
embedding_layer = model.get_input_embeddings()
embedding_table = embedding_layer.weight
print(embedding_table.shape)
```

For a batch of input IDs, applying the embedding layer performs a lookup:

```python
token_lookup_vectors = embedding_layer(input_ids)
```

The lookup result has the general shape:

```text
[batch_size, sequence_length, hidden_size]
```

Each token ID selects a row from the learned word-embedding table. The script prints the embedding-table shape, lookup-tensor shape, hidden dimension, and only the first eight values of one selected token vector. It does not print the entire table or full vectors.

These are **token lookup vectors**. They are the word/token embeddings retrieved by ID, before the contextual processing performed by the Transformer encoder. A model's embedding module may combine token embeddings with other input information such as positional embeddings internally before the encoder layers; `get_input_embeddings()` specifically exposes the token lookup table.

## Contextualized representations

The experiment loads the matching base model with `AutoModel.from_pretrained(model_id)`, moves it to CPU, switches it to evaluation mode, and runs its forward pass inside `torch.inference_mode()`:

```python
model = AutoModel.from_pretrained(model_id)
model.to("cpu")
model.eval()

with torch.inference_mode():
    outputs = model(**model_inputs)

contextualized = outputs.last_hidden_state
```

`last_hidden_state` has the general shape `[batch_size, sequence_length, hidden_size]`. Its sequence dimension aligns with the token positions, but its vectors are no longer simple vocabulary lookups. They are the outputs of the Transformer encoder layers and therefore incorporate information from surrounding tokens.

The distinction is important:

| Representation | What it is | How it is obtained |
| --- | --- | --- |
| Token ID | Integer vocabulary index | Tokenizer encoding |
| Token lookup vector | Learned vector associated with one vocabulary ID | Input embedding table lookup |
| Contextualized representation | Encoder output for a token position after the sequence is processed | `outputs.last_hidden_state` |

The script previews the same selected token position in both the lookup tensor and `last_hidden_state`, which makes the difference observable without printing the full tensors.

## Why DistilBERT is used

The default checkpoint is `distilbert/distilbert-base-uncased`. It is a relatively compact BERT-family encoder suitable for CPU-based inspection. Its tokenizer uses WordPiece. DistilBERT is pretrained using a masked-language-modeling objective and produces bidirectional encoder representations. It is **not** a decoder-only autoregressive LLM, so this experiment does not use it to generate continuations.

The `--model-id` command-line option allows another compatible Hugging Face checkpoint to be selected. The tokenizer and model are always loaded with the same ID so that their vocabulary and embedding table correspond.

## Running the experiment

The isolated experiment is in `experiments/tokenization_embeddings/`. It requires Python 3.11 or newer, PyTorch, and Hugging Face Transformers. Follow the environment setup instructions in that directory's README. PyTorch's official installation selector should be used to choose the appropriate platform and CPU build; CUDA is not required.

From the experiment directory, run:

```bash
python explore_tokenization_embeddings.py
python explore_tokenization_embeddings.py "Transformers turn language into numerical representations."
python explore_tokenization_embeddings.py --model-id distilbert/distilbert-base-uncased "Tokenization is useful!"
```

The first run downloads tokenizer files and pretrained model weights from the Hugging Face Hub unless they are already cached locally. Model files and Python virtual environments are not part of the repository.

## Implementation decisions

- **Python experiment rather than C++ integration:** the goal is to learn how an established tokenizer and pretrained encoder expose their representations. This is separate from the C++ application and does not change its dependencies or architecture.
- **`AutoTokenizer` and `AutoModel`:** these load the tokenizer and base model associated with one configurable checkpoint. The script does not hardcode token IDs or hand-written tokenization results.
- **CPU execution:** the script explicitly creates a CPU device and moves the model and encoded tensors to it. This keeps the exercise accessible without CUDA.
- **Evaluation and inference mode:** `model.eval()` disables training-mode behavior such as dropout, while `torch.inference_mode()` avoids autograd bookkeeping during the forward pass. No training or fine-tuning occurs.
- **Short vector previews:** only eight values are displayed from selected vectors so that the output remains readable.
- **Separate requirements:** Python packages are installed in a dedicated virtual environment and are not added to CMake.

An alternative would be to print the complete embedding matrix or contextualized tensor. That would produce excessive output and obscure the important shapes and distinctions. Another alternative would be to build a tokenizer manually, but that would not teach how a pretrained model's actual tokenizer and vocabulary behave.

## Intentionally deferred

This phase does not implement a tokenizer from scratch, train or fine-tune a model, manually implement Transformer attention or Q/K/V projections, add multi-head attention or a KV cache, generate text with a causal model, use CUDA, or integrate Python into the C++ application. Those are later learning milestones.

## Verification note

The Python file can be syntax-checked without downloading packages or model files. A full end-to-end run requires PyTorch, Transformers, and access to the Hugging Face Hub (or a previously cached checkpoint). The repository's existing C++ build and CTest suite are validated independently. The current environment's verification status is reported in the delivery summary; no model output is documented as real unless the pretrained checkpoint was successfully loaded and executed.

## Official references

- [DistilBERT checkpoint and model card](https://huggingface.co/distilbert/distilbert-base-uncased)
- [DistilBERT model documentation](https://huggingface.co/docs/transformers/model_doc/distilbert)
- [Hugging Face Transformers installation](https://huggingface.co/docs/transformers/installation)
- [PyTorch - Get Started Locally](https://pytorch.org/get-started/locally/)
