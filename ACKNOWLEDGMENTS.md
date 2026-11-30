# Acknowledgments

The project uses the contextual-graph data format supplied by [GNN-RAG](https://github.com/cmavro/GNN-RAG). The original research workspace was organized around **Knowledge Graph Retrieval-Augmented Generation via GNN-Guided Prompting** (GGR; Haochen Liu, Song Wang and Jundong Li). The local binary-path GNN is a controlled comparison using shared hashed features rather than an official GGR release.

The four heuristic probes in `controlled_baselines.py` are inspired by planning, lightweight similarity, topology support and verification ideas associated with PARoG, MobileKGQA, TopoRAG and VoG. Only the local probes are included; no third-party baseline repositories or official baseline implementations are vendored.

This code uses NumPy, PyTorch, SciPy, Matplotlib and the OpenAI Python client.


