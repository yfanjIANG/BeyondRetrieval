# Phase 3 Execution-Guided Harness-v2 A/B Analysis Report

- **Run Directory**: `runs/ab_gemma4_31b_aistudio`
- **Evaluated Arms**: `baseline`, `harness_v2_repair`
- **Automated Post-Training Verdict**: **`HOLD_POSTTRAINING_SHIP_HARNESS_MVP`**

## 1. Four-Stage Error Funnel & Subtype Attribution

| arm | total | parse_fail | apply_fail | pytest_fail | pass | infra_error | parse_apply_fail_rate | pass_rate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 32 | 11 | 0 | 2 | **19** | 0 | 34.4% (0.3438) | **59.4%** (0.5938) |
| `harness_v2_repair` | 32 | 5 | 0 | 2 | **25** | 0 | 15.6% (0.1562) | **78.1%** (0.7812) |

### 1b. Error Subtype Breakdown Across Arms

| error_subtype | `baseline` | `harness_v2_repair` |
| :--- | ---: | ---: |
| `none` | 19 | 25 |
| `pytest_assert_fail` | 2 | 2 |
| `truncated` | 11 | 5 |

## 2. Split & Repository Pass-Rate Breakdown

### 2a. By Split (`train_discriminative` vs `heldout`)

| split_tag | `baseline` | `harness_v2_repair` |
| :--- | ---: | ---: |
| `train_discriminative` | 14/21 (66.7%) | 18/21 (85.7%) |
| `heldout` | 5/11 (45.5%) | 7/11 (63.6%) |

### 2b. By Repository

| repo | `baseline` | `harness_v2_repair` |
| :--- | ---: | ---: |
| `Textualize/rich` | 7/16 (43.8%) | 11/16 (68.8%) |
| `encode/httpx` | 0/1 (0.0%) | 0/1 (0.0%) |
| `fastapi/fastapi` | 10/12 (83.3%) | 11/12 (91.7%) |
| `psf/requests` | 2/3 (66.7%) | 3/3 (100.0%) |

## 3. Paired Task Migration Matrix (Anchor: `baseline`)

| comparison | paired_n | Both Pass | Fixed (Base Fail -> v2 Pass) | Regressed (Base Pass -> v2 Fail) | Both Fail | Net Gain | Exact McNemar p-value |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` vs `harness_v2_repair` | 32 | 19 | **6** | 0 | 7 | +6 | `0.031250` |

- **`harness_v2_repair` Fixed (6)**: `fastapi_14794`, `requests_7427`, `rich_2725`, `rich_3521`, `rich_3777`, `rich_4075`
- **`harness_v2_repair` Regressed (0)**: none

## 4. Test-Time Compute Cost Ledger

| arm | prompt_tokens (total / avg) | completion_tokens (total / avg) | wall_seconds (total / avg) | avg_attempts | marginal_tokens_per_net_pass |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 82,853 / 2,589.2 | 196,780 / 6,149.4 | 5500.19s / 171.88s | 1.00 | — |
| `harness_v2_repair` | 159,142 / 4,973.2 | 325,618 / 10,175.6 | 9361.07s / 292.53s | 1.69 | 34,187.8 |

## 5. Post-Training Hard Gates Verdict

| Gate | Criterion | Observed Evidence | Status |
| :--- | :--- | :--- | :--- |
| **Gate #1** | Best Harness Arm `parse + apply` fail rate `< 5.0%` | `harness_v2_repair` = `15.6%` (`0.1562`) | **FAIL** |
| **Gate #2** | 100% schema-valid & 0 applied patches missing `pytest` rc/output | `schema_errors=0`, `missing_pytest_on_applied=0` (`checked=64`) | **PASS** |
| **Gate #3** | Fixed model `pass@k >= 15.0%` (`>= 20.0%` ideal) | `repair_pass@1=78.1%`, `bon_oracle_pass@N=N/A`, `best=78.1%` (`ideal_20pct`: YES (>=20.0% ideal)) | **PASS** |

### Final Automated Decision: **`HOLD_POSTTRAINING_SHIP_HARNESS_MVP`**
