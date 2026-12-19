# Factory self-optimization

The factory can measure its own audit-query performance, review possible redundant private functions, inspect recorded project latency, and prepare reproducible regression tests for defects.

## Measure

```bash
factory self optimize --rows 20000 --repeats 7 --target 100
factory self optimize --profile-project PROJECT
```

The first command compares the previous full-history algorithm with the current indexed audit queries on the same local synthetic data. It reports paired measurements, medians, speedup and whether the target was met. It compares the returned results during every repetition. The second also summarizes the project's recorded inference and validation durations. These measurements concern specific operations, and the profile's elapsed window includes pauses.

The cleanup report identifies private Python definitions whose names occur only at their definition in factory source and tests. Treat these as candidates for review. Dynamic imports, external consumers and runtime callbacks can require code that appears unused.

## Pipeline checkpoints

Factory candidate checkpoints automatically record the new inference and validation timing receipts since the previous profile. The existing architecture reviewer receives the measured bottleneck and the 100x target at that checkpoint. The measurements are local, revision-bound and idempotent. Changes still follow the normal refactor and regression approval process.

## Propose improvements

```bash
factory self optimize --project PROJECT
factory self optimize-review PROJECT REPORT_ARTIFACT --task TASK --actor OPERATOR
```

The first command measures and stores an optimization report in the registered candidate's local state. The running factory source, tests, and runtime configuration files must match the candidate checkpoint. The second routes its findings through the pinned read-only architecture and reviewer agents. After that review, the resulting assessment can be used with the existing refactor issue and plan approval APIs. Approve exact file scopes and acceptance criteria, then run the normal TDD, validation, independent review and checkpoint process. Repeat the same benchmark and compare results before accepting a performance change.

## Make bugs regression tests

```bash
factory self regression-test PROJECT DEFECT_ID --module package.module --function callable_name
```

This converts a current reproduced defect into a pytest file proposal. The verified reproduction must include its actual importable callable, benign fixture, observed outcome, and expected return value. The output includes its path, source code and defect link. The assertion uses the defect detector's JSON-equivalence semantics. Add the proposed file to the approved task's test scope and verify that it fails on the defective revision. After correcting the source, run the full regression suite and retain the test in subsequent checkpoints.

All these commands operate locally. They produce observations and proposals for the existing workflow's approval and publication controls.
