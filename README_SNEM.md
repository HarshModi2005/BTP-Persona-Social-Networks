# Semantic Network Epidemic Model (S-NEM)

This module implements the **S-NEM** framework for modeling information virality using semantic embeddings.

## Files

1.  **`generate_fandom_embeddings_v2.py`**
    *   **Purpose**: Generates "Persona v2" embeddings using weighted aggregation (Consistency, Emotion, Time, Score).
    *   **Usage**: 
        ```bash
        python generate_fandom_embeddings_v2.py
        # Use --quick for testing
        ```
    *   **Output**: `fandom_user_embeddings_v2.json`, `fandom_user_embeddings_v2.npy`

2.  **`simulate_semantic_epidemic.py`**
    *   **Purpose**: Core simulation engine. Defines the `SNEMModel` class.
    *   **Features**: 
        *   Semantic Transmission ($\beta_{ij}$) & Recovery ($\gamma_i$)
        *   ODE Solver (Deterministic)
        *   Monte Carlo (Stochastic)
        *   $R_0$ Calculation
    *   **Usage**: Import in your scripts or run as demo:
        ```bash
        python simulate_semantic_epidemic.py --meme_topic "Game of Thrones"
        ```

3.  **`benchmark_snem.py`**
    *   **Purpose**: Compare S-NEM against Classical IC and Simple Homophily models on real cascades.
    *   **Usage**:
        ```bash
        python benchmark_snem.py --n_cascades 50
        ```

## Quick Start

1.  Generate the v2 embeddings (if not already done):
    ```bash
    python generate_fandom_embeddings_v2.py
    ```

2.  Run the benchmark:
    ```bash
    python benchmark_snem.py
    ```

3.  Explore $R_0$ for different topics:
    ```bash
    python simulate_semantic_epidemic.py --meme_topic "Harry Potter"
    python simulate_semantic_epidemic.py --meme_topic "Politics"
    ```
