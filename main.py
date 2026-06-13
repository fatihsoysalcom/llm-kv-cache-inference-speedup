import time
import random

# Simulate embedding dimension and K/V dimension
EMBEDDING_DIM = 64
KV_DIM = 32 # K and V are usually of the same dimension

class Token:
    """Represents a simple token with an ID and a simulated embedding."""
    def __init__(self, token_id, text):
        self.token_id = token_id
        self.text = text
        # Simulate a fixed embedding for simplicity
        self.embedding = [random.random() for _ in range(EMBEDDING_DIM)]

    def __repr__(self):
        return f"Token(id={self.token_id}, text='{self.text}')"

def simulate_kv_computation(token_embedding):
    """
    Simulates the computation of Key (K) and Value (V) matrices for a single token.
    In a real LLM, this involves linear projections of the token's embedding.
    We add a small delay to emphasize the cost.
    """
    time.sleep(0.001) # Simulate some computation time
    # For simplicity, K and V are just derived from the embedding.
    # In reality, they are different linear projections.
    key = [x * 0.5 for x in token_embedding[:KV_DIM]]
    value = [x * 0.7 for x in token_embedding[:KV_DIM]]
    return key, value

def run_inference_without_kv_cache(prompt_tokens, max_new_tokens=3):
    """
    Simulates LLM inference *without* a KV cache.
    At each step, K and V for *all* previous tokens (including the current one)
    are re-computed from scratch, demonstrating the inefficiency.
    """
    print("\n--- Running Inference WITHOUT KV Cache ---")
    generated_tokens = list(prompt_tokens)
    total_kv_computations = 0
    start_time = time.perf_counter()

    for i in range(max_new_tokens):
        current_sequence = generated_tokens
        print(f"Step {i+1}: Generating token for sequence: {[t.text for t in current_sequence]}")

        # KV Cache (WITHOUT): Re-compute K/V for ALL tokens in the current sequence.
        # This is the redundant computation that KV caching aims to avoid.
        all_keys = []
        all_values = []
        for token in current_sequence:
            key, value = simulate_kv_computation(token.embedding)
            all_keys.append(key)
            all_values.append(value)
            total_kv_computations += 1
        
        # Simulate the model predicting the next token
        new_token_id = len(generated_tokens) + 1
        new_token = Token(new_token_id, f"new_token_{new_token_id}")
        generated_tokens.append(new_token)
        print(f"  -> Generated: '{new_token.text}'")

    end_time = time.perf_counter()
    print(f"Total time (without cache): {end_time - start_time:.4f}s")
    print(f"Total K/V computations (without cache): {total_kv_computations}")
    return generated_tokens

def run_inference_with_kv_cache(prompt_tokens, max_new_tokens=3):
    """
    Simulates LLM inference *with* a KV cache.
    K and V for previously processed tokens are stored and reused.
    Only the K and V for the *newly generated* token are computed at each step.
    """
    print("\n--- Running Inference WITH KV Cache ---")
    generated_tokens = list(prompt_tokens)
    cached_keys = []
    cached_values = []
    total_kv_computations = 0
    start_time = time.perf_counter()

    # 1. Process initial prompt to populate the cache
    print("Initializing KV cache with prompt tokens...")
    for token in prompt_tokens:
        key, value = simulate_kv_computation(token.embedding)
        cached_keys.append(key)
        cached_values.append(value)
        total_kv_computations += 1 # KV Cache: Compute K/V for prompt tokens once
    print(f"  -> Cache initialized with {len(prompt_tokens)} tokens.")

    # 2. Generate new tokens using the cache
    for i in range(max_new_tokens):
        # The current token is the last one in the generated_tokens list
        current_token = generated_tokens[-1]
        print(f"Step {i+1}: Generating token for sequence ending with: '{current_token.text}'")

        # Simulate the model predicting the next token
        new_token_id = len(generated_tokens) + 1
        new_token = Token(new_token_id, f"new_token_{new_token_id}")
        
        # KV Cache (WITH): Compute K/V ONLY for the newly generated token.
        # The K/V for all previous tokens are retrieved from `cached_keys` and `cached_values`.
        key, value = simulate_kv_computation(new_token.embedding)
        cached_keys.append(key) # KV Cache: Append new K to existing cached keys
        cached_values.append(value) # KV Cache: Append new V to existing cached values
        total_kv_computations += 1 # Only one K/V computation per new token

        generated_tokens.append(new_token)
        print(f"  -> Generated: '{new_token.text}' and added its K/V to cache.")

    end_time = time.perf_counter()
    print(f"Total time (with cache): {end_time - start_time:.4f}s")
    print(f"Total K/V computations (with cache): {total_kv_computations}")
    return generated_tokens

if __name__ == "__main__":
    prompt_text = "The quick brown fox jumps over the lazy dog."
    prompt_words = prompt_text.split()
    prompt_tokens = [Token(i, word) for i, word in enumerate(prompt_words)]

    print(f"Initial Prompt: {[t.text for t in prompt_tokens]}")

    # Run without KV Cache
    _ = run_inference_without_kv_cache(prompt_tokens, max_new_tokens=3)

    print("\n" + "="*50 + "\n")

    # Run with KV Cache
    _ = run_inference_with_kv_cache(prompt_tokens, max_new_tokens=3)

    print("\n--- Summary ---")
    print("Notice how 'Total K/V computations' is significantly lower with the KV Cache,")
    print("leading to faster inference, especially for longer sequences.")
    print("Without cache: Each new token requires re-computing K/V for the *entire* current sequence.")
    print("With cache: After initial prompt processing, each new token only requires computing K/V for *itself*.")
