# Model-risk triage record: {{component_id}}

Triage status: {{triage_status}}. {{scope_note}}

- Component: {{code_ref}}
- Owner: {{owner}}

## Model scope: the SR 26-2 model test and the scope table

- Scope-table row (`{{kind}}`): {{scope_row}}
- The table, in SR 26-2 model scope? {{table_in_model_scope}}
- The model test makes it a model: {{model_test}}
- Classified: {{classified}}
- Control regime: {{control_regime}}
- Minimum artifact: {{minimum_artifact}}
- Classification note: {{classification_note}}

## Materiality: the entity view

- Tier: {{materiality_tier}}
- Tier note: {{tier_note}}
- Base tier from exposure ({{exposure}}) and purpose ({{purpose}}): {{base_tier}}
- Raised above the base by: {{raised_by}}
- Reversible: {{reversible}}; fast propagation: {{fast_propagation}}; independent fallback: {{independent_fallback}}
- Sophistication, recorded with zero weight: {{sophistication}}
- Dependencies, for the dependency view across the whole inventory (not run in this triage): {{depends_on}}

## The board's four questions

{{board_questions}}

## Evidence still missing

- Not assessed: {{unassessed}}
- Minimum artifact not on file: {{evidence_missing}}
- Minimum artifact on file, as the user stated: {{evidence_on_file}}
- Named, but not part of this row's minimum artifact: {{evidence_not_counted}}
- Input problems: {{input_problems}}

Decision: for the human reviewer. This record approves nothing.
