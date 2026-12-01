# Skills

The registry pins upstream files and licenses. The runtime applies the local guidance below and makes the original instructions and references available on demand. GitHub publishing steps become local artifacts and human checkpoints. Provider and security permissions always take precedence.

```yaml
version: 1
skills:
  grill-me:
    source: https://github.com/mattpocock/skills
    revision: bbadaa631c37af594e5a05c9cefacd9956136b18
    upstream_path: skills/productivity/grill-me
    license: MIT
    guidance: Ask one question at a time and inspect existing evidence before asking.
    files:
      agents/openai.yaml: c061e39c3e0f9d865fb1b97556d485704af2a8a58f4b8221a8917a5c2074a32b
      LICENSE: 0e7ac423bf2c6e223b7c5b156f8cf72da49d748e56a1641402c31f22ad07dbb5
      SKILL.md: caaf8b8de1684f96e26b28f3c29189db5c89cce4b73e1c93d86164f66ef88637
  write-a-prd:
    source: https://github.com/mattpocock/skills
    revision: a77fa6e7a6726f687aa36455b27ed8b7d09afdff
    upstream_path: write-a-prd
    license: MIT
    guidance: Use the upstream user-story and testing decisions format. Save locally. Ask about unresolved material decisions.
    files:
      LICENSE: 0e7ac423bf2c6e223b7c5b156f8cf72da49d748e56a1641402c31f22ad07dbb5
      SKILL.md: 72bd3f589ba90b10824d285757edeaab392f46974942b8f40de523bff02615d3
  prd-to-issues:
    source: https://github.com/mattpocock/skills
    revision: a77fa6e7a6726f687aa36455b27ed8b7d09afdff
    upstream_path: prd-to-issues
    license: MIT
    guidance: Slice end-to-end by user behavior and preserve source references and dependency order. Save and present local
      issues for approval.
    files:
      LICENSE: 0e7ac423bf2c6e223b7c5b156f8cf72da49d748e56a1641402c31f22ad07dbb5
      SKILL.md: 8d964c1c399ea58ce9c05cfb9dbfef9525d2c0b6d132caae384347a3cda33c9e
  tdd:
    source: https://github.com/mattpocock/skills
    revision: bbadaa631c37af594e5a05c9cefacd9956136b18
    upstream_path: skills/engineering/tdd
    license: MIT
    guidance: Use behavioral tests across public interfaces, record red then green, and refactor with regression evidence.
    files:
      agents/openai.yaml: ea6f01cf1b8c06a4b0f5b649d74b1b8ce8685e72af1b38d70d877693e092af0b
      LICENSE: 0e7ac423bf2c6e223b7c5b156f8cf72da49d748e56a1641402c31f22ad07dbb5
      mocking.md: 3ceb807fdf4a47d6a93d4d9a891e5ba6d362a6247bd08adc451feebfc17361ef
      SKILL.md: 5505d25bbaa8fc14a79e4d20163936958992a2995b7f1dd1d6197edc9ed722e0
      tests.md: 859f9e592c188fda4fc7277dd180e4ce9c7a2e13f6efe1f6f29eccc9d28c106a
  improve-codebase-architecture:
    source: https://github.com/mattpocock/skills
    revision: bbadaa631c37af594e5a05c9cefacd9956136b18
    upstream_path: skills/engineering/improve-codebase-architecture
    license: MIT
    guidance: Find shallow modules and coupling. Describe candidate deepening, seams, tradeoffs and evidence. Propose local
      decisions for review.
    files:
      agents/openai.yaml: c8cb20f68ebf0edb4e497bc11ae5fcaa196004e661cd189015b04f4109ced7f1
      HTML-REPORT.md: 581e8bb5a521e46bbda8ca7e19b15948bed882187108092ebb90c62513b77528
      LICENSE: 0e7ac423bf2c6e223b7c5b156f8cf72da49d748e56a1641402c31f22ad07dbb5
      SKILL.md: 35b03a3db61e0f5aa333ea59b54963e45a3d2ace6649b2ef4f9576603e2582a6
  caveman:
    source: https://github.com/JuliusBrussee/caveman
    revision: e74a11ccdb38b98d15c9f9545787c907dd15f0ab
    upstream_path: plugins/caveman/skills/caveman
    license: Apache-2.0 (see upstream NOTICE and LICENSE-MIT)
    guidance: Compress summaries while preserving substantive evidence, naming, correctness and safety.
    files:
      agents/openai.yaml: 4961a650c93d688aab1f68850149cfde235a9f25b20072fcad3ee192914808fc
      assets/caveman-small.svg: 1c8f55516541b6094cb20ceabb50ff89b01d1acafaae84487e53739deebcbb1f
      assets/caveman.svg: 8024fa96dce034675eb5610139e75f6d2b5db3b4cb3df3090adb8a2b2a285595
      LICENSE: cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30
      LICENSE-MIT: 5eb826cd03151bcc7cce3f80d40e87733237fedfc6c36d6908aca5fd650a0bdb
      NOTICE: 20112dc6e62e91da4f03c29fd10cfa41743a9c526389fdf1396c3649c18216fc
      SKILL.md: 415d43518f2b1a9498c15a445d4657117b129ee5e81b19454ce348439cc6672b
agents:
  intent:
  - grill-me
  prd:
  - write-a-prd
  ingestion:
  - prd-to-issues
  architect:
  - improve-codebase-architecture
  coder:
  - tdd
  - caveman
  tester:
  - tdd
  debugger:
  - tdd
  - caveman
  reviewer:
  - improve-codebase-architecture
```
