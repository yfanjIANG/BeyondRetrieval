# Phase 3 Execution-Guided Harness-v2 A/B Analysis Report

- **Run Directory**: `runs/ab_gemma4_31b_aistudio_16k`
- **Evaluated Arms**: `baseline`, `harness_v2_repair`
- **Automated Post-Training Verdict**: **`ALL_GATES_PASSED`**

## 1. Four-Stage Error Funnel & Subtype Attribution

| arm | total | parse_fail | apply_fail | pytest_fail | pass | infra_error | parse_apply_fail_rate | pass_rate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 32 | 2 | 2 | 4 | **24** | 0 | 12.5% (0.1250) | **75.0%** (0.7500) |
| `harness_v2_repair` | 32 | 0 | 0 | 5 | **27** | 0 | 0.0% (0.0000) | **84.4%** (0.8438) |

### 1b. Error Subtype Breakdown Across Arms

| error_subtype | `baseline` | `harness_v2_repair` |
| :--- | ---: | ---: |
| `none` | 24 | 27 |
| `pytest_assert_fail` | 4 | 5 |
| `search_not_found` | 2 | 0 |
| `truncated` | 2 | 0 |

## 2. Split & Repository Pass-Rate Breakdown

### 2a. By Split (`train_discriminative` vs `heldout`)

| split_tag | `baseline` | `harness_v2_repair` |
| :--- | ---: | ---: |
| `train_discriminative` | 17/21 (81.0%) | 18/21 (85.7%) |
| `heldout` | 7/11 (63.6%) | 9/11 (81.8%) |

### 2b. By Repository

| repo | `baseline` | `harness_v2_repair` |
| :--- | ---: | ---: |
| `Textualize/rich` | 10/16 (62.5%) | 12/16 (75.0%) |
| `encode/httpx` | 0/1 (0.0%) | 1/1 (100.0%) |
| `fastapi/fastapi` | 11/12 (91.7%) | 11/12 (91.7%) |
| `psf/requests` | 3/3 (100.0%) | 3/3 (100.0%) |

## 3. Paired Task Migration Matrix (Anchor: `baseline`)

| comparison | paired_n | Both Pass | Fixed (Base Fail -> v2 Pass) | Regressed (Base Pass -> v2 Fail) | Both Fail | Net Gain | Exact McNemar p-value |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` vs `harness_v2_repair` | 32 | 24 | **3** | 0 | 5 | +3 | `0.250000` |

- **`harness_v2_repair` Fixed (3)**: `httpx_3672`, `rich_3521`, `rich_4075`
- **`harness_v2_repair` Regressed (0)**: none

## 4. Test-Time Compute Cost Ledger

| arm | prompt_tokens (total / avg) | completion_tokens (total / avg) | wall_seconds (total / avg) | avg_attempts | marginal_tokens_per_net_pass |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 82,853 / 2,589.2 | 230,171 / 7,192.8 | 6449.67s / 201.55s | 1.00 | — |
| `harness_v2_repair` | 132,773 / 4,149.2 | 295,361 / 9,230.0 | 8262.38s / 258.20s | 1.28 | 38,370.0 |

## 5. Post-Training Hard Gates Verdict

| Gate | Criterion | Observed Evidence | Status |
| :--- | :--- | :--- | :--- |
| **Gate #1** | Best Harness Arm `parse + apply` fail rate `< 5.0%` | `harness_v2_repair` = `0.0%` (`0.0000`) | **PASS** |
| **Gate #2** | 100% schema-valid & 0 applied patches missing `pytest` rc/output | `schema_errors=0`, `missing_pytest_on_applied=0` (`checked=64`) | **PASS** |
| **Gate #3** | Fixed model `pass@k >= 15.0%` (`>= 20.0%` ideal) | `repair_pass@1=84.4%`, `bon_oracle_pass@N=N/A`, `best=84.4%` (`ideal_20pct`: YES (>=20.0% ideal)) | **PASS** |

### Final Automated Decision: **`ALL_GATES_PASSED`**
