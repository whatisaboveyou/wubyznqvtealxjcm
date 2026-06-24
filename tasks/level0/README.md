# Level0 Task Set

Level0 is a special marker for tasks that are not assigned to a difficulty tier. The set covers FLA-style recurrent memory updates, independent sequence/fusion/routing/attention patterns, LoRA adapter-indexed BGMV operators mined from vllm-ascend, and reviewed serving-contract tasks with source-level metadata.

## SFT Data Hygiene

- `L0` is a grouping marker only. Do not treat it as a difficulty label during downstream training data construction.
- This repository stores benchmark assets, not the final SFT prompt format. Downstream prompt builders may include `golden.py`, `cases.yaml`, and `cases.csv`; when they do, mark them as reference/test context rather than the Ascend C answer target.
- Use `docs/level0_training_manifest.jsonl` as the training filter. Tasks that still require upstream semantic review are not kept in the default `tasks/level0` training set until promoted.
- See `docs/level0_materialized_reference_semantics.md` for the current source-symbol reference contract, upstream anchors, and known limits of the CPU verifier.
- The 20 public cases per task are intentionally de-templated across operators: no two Level0 tasks reuse the same first-input shape signature.
- Case shapes include odd lengths, prime-ish dimensions, longer tails, non-power-of-two dimensions, and non-divisible chunk/block attributes to reduce shape memorization.
- LoRA cases cover rank 8/16/32/64, 3D and `[N,1,*,*]` 4D adapter weights, negative adapter ids that skip updates, and non-zero slice offsets.
- Serving-contract tasks must preserve source-level metadata semantics such as repeated adapter ids, non-zero base outputs, and exact preservation of columns outside update slices.
- Output/answer quality is out of scope for this task set. Any Ascend C answer must be separately checked for compile, hidden precision, anti-hardcode, and implementation quality before it can become SFT target data.
