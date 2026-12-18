# Attacks & Defenses

So far we've assumed all clients are non-malicious, but that may not be the case.

Either by providing false data, not participating or eavesdropping.

## What Federated Learning does

Federated Learning does not stop exposure, it just changes raw-data exposure with model weights, but they still encode information about the data that produced them

-   **Gradient inversion**
    -   Reconstruction of training inputs from shared gradients is doable with surprising fidelity, especially for small batches (_Inverting Gradients_, Geiping et al.)
-   **Membership inference**
    .   Attackers can decide wether a specific record was part of a client's training set, from model outputs or updates alone


## Attacks

### 1. Posioning

A malicious client alters its own local data before training on it.

-   Untargeted:
    -   Random label flips or noisy pixels, degrading overall accuracy
-   Targeted:
    -   Changing specific labels 
-   Clean-label:
    -   Perturbed features with correct labels.

Even with that, as long as the majority = 3(malicious + 1) is non-malicious we should be good (just slower in convergence)

### 2. Backdoors

Client labels wrongfuly on a specific value to trigger unwanted behavior only when that is taken as input, keeping the model normal otherwise

### 3. Sybil

Client runs many fake identities to inflate its aggregation weight

### 4. Free-Riding

Client returns nothing but benefits from the global model

## Defenses

Robust aggregation operators replaces the mean with something outlier-resistant

-   Trimmed Mean
    -   Drop the top/bottom $\beta%$ of each coordinate, average the rest
-   Median / GeoMed
    -   Geometric median tolerates up to $50%$ malicious clients
-   Krum
    -   Pick the update closest to their $n-f$ nearest neighbors, assuming bounded skewness amongst honest clients
-   Bulyan
    -   Compress with Krum or Geomed, then aggregate robustly (Expensive but resistant)



