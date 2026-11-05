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
