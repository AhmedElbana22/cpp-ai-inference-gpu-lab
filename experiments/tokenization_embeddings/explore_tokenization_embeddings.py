#!/usr/bin/env python3
"""Phase 09: tokenization and embeddings with a pretrained DistilBERT model."""

from __future__ import annotations

import argparse
import sys
from typing import Any

DEFAULT_MODEL_ID = "distilbert/distilbert-base-uncased"
DEFAULT_TEXT = "I love artificial intelligence and neural networks."
PREVIEW_VALUES = 8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Explore how a pretrained Transformer converts text into tokens, "
            "IDs, embeddings, and contextualized representations."
        )
    )
    parser.add_argument("text", nargs="?", default=DEFAULT_TEXT)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    return parser.parse_args()


def print_section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def detect_tokenizer_algorithm(tokenizer: Any) -> str:
    """A small helper to display the tokenizer algorithm, when available."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    backend_model = getattr(backend, "model", None)

    if backend_model is not None:
        return type(backend_model).__name__
    if hasattr(tokenizer, "wordpiece_tokenizer"):
        return "WordPiece"
    return f"Not exposed by {type(tokenizer).__name__}"


def format_vector_preview(values: Any) -> str:
    """Display only the first few numbers of a vector."""
    numbers = values.detach().cpu().flatten()[:PREVIEW_VALUES].tolist()
    return ", ".join(f"{number:.6f}" for number in numbers)


def load_dependencies() -> tuple[Any, Any, Any, Any]:
    """Load the libraries used in this experiment."""
    try:
        import torch
        import transformers
        from transformers import AutoModel, AutoTokenizer
    except ImportError as error:
        package_name = getattr(error, "name", None) or "a required package"
        raise RuntimeError(
            f"Missing dependency: {package_name}. "
            "Install the packages from requirements.txt."
        ) from error

    return torch, transformers, AutoTokenizer, AutoModel


def load_tokenizer(AutoTokenizer: Any, model_id: str) -> Any:
    """Load the tokenizer that belongs to the selected pretrained model."""
    return AutoTokenizer.from_pretrained(model_id)


def tokenize_text(
    text: str, tokenizer: Any, device: Any
) -> tuple[dict[str, Any], Any, list[str]]:
    """Tokenize text and prepare the tensors that the model expects."""
    # Compare simple whitespace splitting with the model's real tokenizer.
    whitespace_pieces = text.split()
    subword_pieces = tokenizer.tokenize(text)

    print(f"Whitespace-based pieces ({len(whitespace_pieces)}): {whitespace_pieces}")
    print(f"Tokenizer pieces ({len(subword_pieces)}): {subword_pieces}")

    # Ask the tokenizer to return PyTorch tensors and add special tokens.
    encoded = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=True,
    )

    # Move every returned tensor to the device used by the model.
    model_inputs = {name: value.to(device) for name, value in encoded.items()}

    # input_ids contains the integer vocabulary ID for each token.
    input_ids = model_inputs["input_ids"]

    # Convert the IDs back to readable token strings (including [CLS]/[SEP]).
    tokens = tokenizer.convert_ids_to_tokens(input_ids[0].tolist())

    return model_inputs, input_ids, tokens


def load_pretrained_model(AutoModel: Any, model_id: str, device: Any) -> Any:
    """Load the base Transformer model and switch it to evaluation mode."""
    model = AutoModel.from_pretrained(model_id)
    model = model.to(device)
    model.eval()
    return model


def get_embedding_layer(model: Any) -> Any:
    """Get the learned lookup table that maps token IDs to vectors."""
    return model.get_input_embeddings()


def run_inference(
    torch: Any,
    model: Any,
    model_inputs: dict[str, Any],
    input_ids: Any,
    embedding_layer: Any,
) -> tuple[Any, Any]:
    """Run the embedding lookup and the complete Transformer forward pass."""
    # We do not need gradients because this experiment only runs inference.
    with torch.inference_mode():
        # Look up one learned vector for each token ID.
        token_lookup_vectors = embedding_layer(input_ids)

        # Run the full model. The output is now influenced by token context.
        outputs = model(**model_inputs)
        contextualized_representations = outputs.last_hidden_state

    return token_lookup_vectors, contextualized_representations


def run_experiment(text: str, model_id: str) -> int:
    if sys.version_info < (3, 11):
        print("Error: Python 3.11 or newer is required.", file=sys.stderr)
        return 1

    try:
        torch, transformers, AutoTokenizer, AutoModel = load_dependencies()
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    device = torch.device("cpu")

    print_section("PHASE 09 — TOKENIZATION & EMBEDDINGS")
    print(f"Python version:       {sys.version.split()[0]}")
    print(f"PyTorch version:      {torch.__version__}")
    print(f"Transformers version: {transformers.__version__}")
    print(f"Device:               {device}")
    print(f"Model ID:             {model_id}")
    print(f"Input text:           {text!r}")

    print_section("1. LOAD THE TOKENIZER")
    tokenizer = load_tokenizer(AutoTokenizer, model_id)
    print(f"Tokenizer class:     {type(tokenizer).__name__}")
    print(f"Tokenizer algorithm: {detect_tokenizer_algorithm(tokenizer)}")
    print(f"Vocabulary size:     {len(tokenizer):,}")

    print_section("2. TOKENIZE THE TEXT")
    model_inputs, input_ids, tokens = tokenize_text(text, tokenizer, device)
    token_ids = input_ids[0].tolist()

    attention_mask = model_inputs.get("attention_mask")
    if attention_mask is not None:
        attention_values = attention_mask[0].tolist()
    else:
        attention_values = [1] * len(token_ids)

    print(f"Token sequence (with special tokens): {tokens}")
    print(f"Token IDs:         {token_ids}")
    print(f"Attention mask:    {attention_values}")
    print(f"Decoded text:      {tokenizer.decode(token_ids)}")
    print(f"Special tokens:    {tokenizer.special_tokens_map}")

    print_section("3. LOAD THE PRETRAINED MODEL")
    model = load_pretrained_model(AutoModel, model_id, device)
    print(f"Model class: {type(model).__name__}")
    print(f"Model type:  {getattr(model.config, 'model_type', 'unknown')}")

    print_section("4. INSPECT THE TOKEN-EMBEDDING TABLE")
    embedding_layer = get_embedding_layer(model)
    embedding_table = embedding_layer.weight
    hidden_size = embedding_table.shape[-1]
    print(f"Embedding table shape: {tuple(embedding_table.shape)}")
    print(f"Hidden size:           {hidden_size}")

    print_section("5. GET TOKEN AND CONTEXTUALIZED VECTORS")
    token_vectors, contextualized_vectors = run_inference(
        torch, model, model_inputs, input_ids, embedding_layer
    )
    print(f"Input IDs shape:             {tuple(input_ids.shape)}")
    print(f"Token lookup tensor shape:   {tuple(token_vectors.shape)}")
    print(f"Contextual output shape:     {tuple(contextualized_vectors.shape)}")

    # Find the first regular token so this also works with different input text.
    preview_position = next(
        (index for index, token_id in enumerate(token_ids)
         if token_id not in tokenizer.all_special_ids),
        0,
    )
    preview_token = tokens[preview_position]
    print(f"\nExample token: {preview_token!r}")
    print(f"Embedding lookup: [{format_vector_preview(token_vectors[0, preview_position])}]")
    print(
        "Contextualized:   "
        f"[{format_vector_preview(contextualized_vectors[0, preview_position])}]"
    )

    print_section("EXPERIMENT COMPLETE")
    print("Compare the token lookup vector with the contextualized vector.")
    print("The lookup vector comes from the embedding table; the contextualized vector")
    print("is the Transformer output after the token has been processed with context.")
    return 0


def main() -> int:
    arguments = parse_args()
    return run_experiment(arguments.text, arguments.model_id)


if __name__ == "__main__":
    raise SystemExit(main())
