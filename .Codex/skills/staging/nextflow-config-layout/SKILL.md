---
name: nextflow-config-layout
description: Use when generating Nextflow 25.04.7 configuration with several process selectors or diagnosing ConfigParserV1 VerifyError.
---

On 2026-12-17 the QfO matrix smoke failed before searching because compact process selector blocks produced `VerifyError: Instruction type does not match stack map` in ConfigParserV1. Merely removing one trailing semicolon did not fix it.

1. Emit each setting and selector block on separate lines.
2. Test the actual generated producer and consumer configuration with the pinned Nextflow parser, without launching a pipeline on the laptop.
3. Run the bounded Sherlock smoke before permitting the full matrix.

The reproducer and regression check are in `scripts/qfo06-cross-species/test_matrix.py::test_generated_config_parses_with_nextflow_parser`. This has occurred once and remains a staged skill.
