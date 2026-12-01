# Changelog

## 0.1.1 — Spark training compatibility

- Add a revision-pinned Spark training template patch that preserves rendered UTF-8 bytes and token IDs across the tested conversations.
- Export explicit assistant-only labels and validate the installed Studio data path with short and exact 8,192-token synthetic examples.
- Publish the bounded SI2CA pilot findings and pin the deployment-first EvalPlus inputs and run settings.
- Include the pinned Spark tokenizer suite in CPU CI.

The GPU trainer batch, optimizer steps, adapter round trip and official benchmark scores remain pending. See the [Spark compatibility report](reports/spark-training-compatibility.md).
