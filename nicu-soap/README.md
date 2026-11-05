# NICU SOAP

Option A (status-only children) was removed. The case feedback page shows the child nodes, never
the root, so emptying the children left reviewers with no notes or evidence. Use option B.

# NICU SOAP, option B (sequence)

`nicu-soap-B-sequence.json` splits NICU SOAP into **two separate LLM calls**, the way
BH-OP-ABA-Treatment-Sequence does.

## What changed

- **Root:** the kernel is `sequence` instead of `flat_prompt`. `decision` is removed from the root
  output schema, because nothing produces it once the root makes no LLM call.
- **NICU Stay Summary** and **NICU Daily Extraction** are now `boundary`, so each one is its own call.
  - Each child gets the root's input bindings, so the documents reach both calls.
  - Each child's full prompt (about 13k characters) is now sent to the model. While the children were
    `inline`, those prompts were never used.

## What it needs and what to watch

- **It needs an Eagle change.** A `sequence` root passes up only its last child's output, so without
  the change `stay_soap_note` never reaches Eagle. The change merges the child outputs: Distillery
  branch `vidushi/soap-sequence-tree-output`. Don't run this tree on an Eagle build without that change.
- **The model reads different prompts than before**, so compare an eval run of B against today's tree
  before switching.
- **A bad call shows up under a different error.** If one call returns bad output, the sequence marks
  the run as not completed, and Eagle reports that instead of 5208.
