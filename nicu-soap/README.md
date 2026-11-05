# NICU SOAP, option A (single copy)

`nicu-soap-A-single-copy.json` is the NICU SOAP tree with one change: the model writes each note once.

## What changed

- **Children:** NICU Stay Summary and NICU Daily Extraction return only `status`, with one short
  reasoning sentence and empty evidence. Before, each child returned its full content.
- **Root:** writes `stay_soap_note` and `dates` once, straight from the documents. Before, it copied
  both children's content into its own output, so every value was written twice.
- **Root prompt:** the "combine the child outputs" wording now says to extract directly.
  All clinical rules are unchanged: citations, date formats, status prefixes and bed-level criteria.
- **Unchanged:** the root output schema, the tree shape (still one `flat_prompt` call with two
  inline children), and the component ids.

## Importing it safely

Save this as a **new tree, or as a new version that is not linked**. The Toolkit link takes
priority over the Distillery config pin, so saving over the linked NICU SOAP tree changes what
UAT runs straight away.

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
