# Architecture

`mcl` exposes separately callable environment, dataset, experiment and evaluation operations. The Python package and CPU tests run without a model backend. Training settings are project contracts that require mapping to a verified backend before execution.

Dataset records retain message roles, function calls and tool replies. The data path produces lineage and split summaries before training. Experiment manifests bind inputs and artifacts to immutable revisions or SHA-256 digests. Evaluation consumes externally produced task results and checks matching evaluation conditions.

The next integration is a verified Studio smoke run. A local inference API can provide candidate outputs once the model and permissions are verified. An official benchmark harness will execute outputs in its reviewed isolated environment. Comparison results remain independent from training selection.
