# Bootstrap evaluation

Each task requires a new behavioral test, an observed red run, a green run on the candidate, independent review, and the seven evaluation roles. A blocking finding, mandatory test failure, or missing human approval prevents a Git checkpoint. Evaluation artifacts carry the responsible agent, task, requirement IDs and observed evidence. Results are stored with the project in SQLite.

Configure exact test and public CLI command vectors in `configs/security.yaml` before registering a project. The default CLI probe is `python -B -m app --help`. Use a project-specific profile where the CLI requires a different import or invocation.
