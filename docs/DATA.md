# Data preparation and schema

The retrieval code consumes **pre-extracted contextual graphs**, not a raw Freebase dump and not only the original question-answer files. Obtain the compatible data through the [GNN-RAG authors' repository](https://github.com/cmavro/GNN-RAG) and its [dataset folder](https://drive.google.com/drive/folders/1ifgVHQDnvFEunP9hmVYT07Y3rvcpIfQp). The original GGR workspace used the same format.

Place files as follows (CWQ is case-sensitive on Linux):

```text
scripts/data/webqsp/{train.json,dev.json,test.json,entities.txt,relations.txt}
scripts/data/CWQ/{train.json,dev.json,test.json,entities.txt,relations.txt}
```

The `.json` split files are **JSON Lines**, one question record per line:

```json
{"id":"example-1","question":"Which films share a director with Film A?","entities":[0],"answers":[{"kb_id":"m.film_b","text":"Film B"}],"subgraph":{"tuples":[[0,0,1],[2,0,1]]}}
```

`entities` contains linked topic-entity integer IDs. Each tuple is `[head_entity_id, relation_id, tail_entity_id]`; IDs refer to the zero-based line positions in `entities.txt` and `relations.txt`. Answer `kb_id` may be a string from `entities.txt` or an integer entity ID. Entity/relation vocabularies must match the triples; do not regenerate their order independently.

For optional answer generation, also supply `scripts/entities_names_all.json` (WebQSP) and the appropriate CWQ entity-name map, or update the configured paths. A name map is a JSON object from KB identifier to readable name. The legacy multi-dataset generation configuration has one shared `entity_names` setting, so use a map covering both datasets or run them separately with their respective map. The repository does not download or silently replace name maps.

The retained final retrieval configurations use all available WebQSP split rows and a stable-hash sample of 2,000 CWQ training and 500 CWQ development questions, with all CWQ test rows. `0` sample count means all rows. Empty contextual graphs are excluded during graph preparation and are recorded in preparation statistics. Paths are bounded by `max_hops` and `max_gold_paths_per_answer`.

The synthetic files under `examples/toy_data/` exist only for software checks. Their repeated graph structure across splits must not be used as a research evaluation dataset. No benchmark data, pretrained weights or original result records are bundled in this code snapshot.
