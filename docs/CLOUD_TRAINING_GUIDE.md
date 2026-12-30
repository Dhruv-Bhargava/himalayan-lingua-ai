# Cloud training guide

The cloud workflow begins after an eligible dataset, frozen benchmark and approved run budget exist. Verify current GPU availability and storage terms for Kaggle or Colab before uploading. Keep authorization and provider secrets in their respective secret stores. Confirm that each dataset and consent scope permits the cloud destination.

Implement task runners as Python modules with versioned config, dataset and split fingerprints, seed and base-model revision. Notebook wrappers should install a pinned task environment, verify GPU device and memory, load authorized data, and first run a bounded smoke test. Train with compatible mixed precision, small batches and gradient accumulation. Checkpoint model, optimizer, scheduler, run state and dataset fingerprint to approved persistent storage. Validate compatibility on resume.

Record evaluation, elapsed time, memory, failures and model/dataset licences. Export approved weights and model cards with benchmark results, limitations and lineage. For insufficient free GPU memory or runtime, try smaller inputs, batches or models before requesting a paid run.
