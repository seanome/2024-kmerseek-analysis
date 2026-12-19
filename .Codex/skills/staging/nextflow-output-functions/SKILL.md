---
name: nextflow-output-functions
description: Fixes early evaluation of function calls in Nextflow output paths. Use when a process output calls a filename helper with input variables and preview fails with No such variable.
---

# Function calls in Nextflow output paths

Added 2026-12-15 after PRs 237 and 238 constructed index names before the
process input variables existed on Sherlock Nextflow 25.04.7.

1. Read the error location. A bare function call inside an output `path`
   can execute while the process is defined.
2. Defer the call through a string expression:

   ```groovy
   // Fails before alphabet and ksize have input values.
   tuple val(alphabet), val(ksize), path(indexName(alphabet, ksize))

   // Evaluates with the process inputs.
   tuple val(alphabet), val(ksize), path("${indexName(alphabet, ksize)}")
   ```

3. Run `-preview` with the cluster's Nextflow version and real input paths.
4. Run a small stub workflow on a compute allocation. Verify the output
   directory name and that downstream processes receive it. Preview alone
   does not test output discovery.
5. A process without a `stub:` block executes its real script during a stub
   run. Keep its dependencies available; SCOPe40 `collectScores` needs polars.

Evidence: the time-split preview failed at the output expression, then passed
with the deferred expression. Its 23-task stub and SCOPe40 index, search and
aggregation test passed on Nextflow 25.04.7. No real searches ran in these tests.
