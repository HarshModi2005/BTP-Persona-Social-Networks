# Implementation Plan - Persona Embedding v2

Refining the user embedding generation to create "Semantic Personas" that reflect **current** interests and **high-engagement** content, rather than a flat average.

## Proposed Changes

### [New Script] `generate_fandom_embeddings_v2.py`
Create a new script based on `generate_fandom_embeddings_mps.py` with the following enhancements:

1.  **Data Loading**:
    - Load `created_utc` and `score` columns in addition to `author` and `body`.
    - Pre-process `created_utc` to find `max_time` (most recent comment in dataset) for decay calculation.


2.  **Advanced Weighted Aggregation Strategies**:
    *   **Strategy A: Semantic Consistency (Cosine-based)**
        *   *Goal*: Remove "noise" (off-topic comments) and focus on the user's core identity.
        *   *Algorithm*:
            1.  Compute initial naive mean $\mu_0$.
            2.  For each comment $c_i$, calculate similarity $s_i = \text{cosine}(c_i, \mu_0)$.
            3.  Assign weight $w_{consistency} = s_i^{\alpha}$ (where $\alpha > 1$ penalizes outliers).
    
    *   **Strategy B: Emotional Intensity (Sentiment-based)**
        *   *Goal*: People are defined by what they feel strongly about, not their mundane comments.
        *   *Algorithm*:
            1.  Calculate sentiment polarity $p_i \in [-1, 1]$ (using VADER or TextBlob).
            2.  Assign weight $w_{emotion} = 1 + \beta \times |p_i|$.
    
    *   **Strategy C: Temporal & Social Relevance (Baseline)**
        *   Retain the proposed Recency ($w_{time}$) and Score ($w_{score}$) weights.

    *   **Final Combined Weight**:
        $$ W_{final} = w_{time} \times w_{emotion} \times w_{consistency} \times (1 + \log(score)) $$

    
3.  **Batch Processing Update**:
    - Current: Flattens `texts` and `owners`.
    - New: Flatten `texts`, `owners`, and `weights`.
    - During aggregation loop:
        ```python
        # old
        author_sums[owner] += vec
        author_counts[owner] += 1
        
        # new
        w = batch_weights[j]
        author_sums[owner] += vec * w
        author_weight_sums[owner] += w
        ```

4.  **Output**:
    - Save to `fandom_user_embeddings_v2.json` to avoid overwriting the baseline.

## Verification Plan

### Automated Verification
- **Run the Script**: `python generate_fandom_embeddings_v2.py --quick` (add a quick flag or just set a limit manually for testing).
- **Check Output**: Verify `fandom_user_embeddings_v2.json` exists and is not empty.
- **Sanity Check**:
    - Pick a user ID. Load v1 and v2 embeddings.
    - Compute cosine similarity. They should be consistently high (>0.8) but not identical (indicating refinement).
