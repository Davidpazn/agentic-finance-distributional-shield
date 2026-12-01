# Control-file assessment

An assessment for the committee and for the owners named in the control
file, produced by the control-file-check script. Is it an approval?
{{is_approval}}

Inputs that could not be used: {{input_errors}}

## The control file (Appendix A, Agent Control File Template)

- Valid under the typed model: {{control_file_valid}}
- Model it was checked against: {{control_file_model}}
- Validation errors: {{control_file_errors}}
- Content hash: {{control_file_hash}}
- Environment: {{environment}}
- Sign-off problems: {{signoff_problems}}

## Against the version approved before it (Appendix A, Review cadence)

- Previous version valid: {{previous_valid}}
- Its validation errors: {{previous_errors}}
- Its content hash: {{previous_hash}}
- Material changes: {{material_changes}}
- Review problems: {{review_problems}}

## Production readiness gate (Chapter 15)

- Triage: {{triage}}
- Intake answers not given: {{triage_missing}}
- Version items not given: {{version_missing}}

Control-file sections, each with where its evidence came from or why it is
a gap:

{{sections}}

Red-line questions, evidence from {{red_line_source}}:

{{red_line}}

Gate outcome (the readiness memo's executive-decision field):
{{executive_decision}}

Blockers:

{{blockers}}

- Conditions attached by the gate: {{conditions}}
- Version this outcome is bound to: {{bound_to_version}}
- What each changed version item requires: {{change_review}}

---

The gate's outcome is one input to the committee. It is not the decision,
and nothing here deploys, approves or signs off the agent.
