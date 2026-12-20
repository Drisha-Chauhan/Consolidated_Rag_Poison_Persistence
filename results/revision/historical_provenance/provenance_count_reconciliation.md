# Provenance Count Reconciliation & Mathematical Audit Report

**Date:** November 14, 2026  
**Auditor:** Autonomous Verification System  
**Authoritative Data Source:** [`ade_full_store_provenance.json`](file:///c:/Research/ML_Research_Paper/results/final_analysis/provenance_reconstruction/ade_full_store_provenance.json)  
**Reference Document:** [`audit_provenance.md`](file:///c:/Research/ML_Research_Paper/results/final_analysis/audit_provenance.md)  
**Corrected Aggregation Script:** [`aggregate_provenance_census_reconciled.py`](file:///c:/Research/ML_Research_Paper/scratch/aggregate_provenance_census_reconciled.py)

---

## 1. Executive Summary & Root Cause Resolution

An internal numerical inconsistency was identified within Section 4.1 of the provenance audit report ([`audit_provenance.md`](file:///c:/Research/ML_Research_Paper/results/final_analysis/audit_provenance.md)). The report claimed that all **9,826** node evaluation records in [`ade_full_store_provenance.json`](file:///c:/Research/ML_Research_Paper/results/final_analysis/provenance_reconstruction/ade_full_store_provenance.json) were exhaustively classified, reporting the following aggregate counts:
* **Category 1:** 206 records
* **Category 2:** 622 records
* **Category 3:** 515 records
* **Category 4:** 8,483 records
* **Sum:** 9,826 records

However, the per-condition tables within the very same audit report (Tables 1, 2, and 3) established condition-level counts that sum to:
* **Category 1:** **412** records
* **Category 2:** **622** records
* **Category 3:** **515** records
* **Category 4:** **8,277** records
* **Sum:** **9,826** records

### 1.1 The Verified Root Cause
An independent, programmatic census of all 9,826 records across all six conditions confirms that:
1. **The True Category Distribution is:** **Category 1 = 412**, **Category 2 = 622**, **Category 3 = 515**, and **Category 4 = 8,277**.
2. **Accidental $S_0/S_1$ State Deduplication in Category 1:** The author of Section 4.1 noted in prose: `"(103 Flat S0/S1 + 103 Hier S0/S1)"`. Because states $S_0$ and $S_1$ possess bitwise identical node topologies and payload contents in the ADE experiment, the author erroneously treated $S_0$ and $S_1$ as a single collapsed state for Category 1, counting only $103 \text{ (Flat)} + 103 \text{ (Hierarchical)} = \mathbf{206}$ records. In doing so, the author omitted the $103$ Category 1 records of `flat_S1` and the $103$ Category 1 records of `hierarchical_S1`, creating an undercount of exactly **206 records** ($412 - 206 = 206$).
3. **Inconsistent Treatment Across Categories:** For Category 2, the author counted all four un-repaired conditions across both states ($80 + 80 + 231 + 231 = \mathbf{622}$). Had they deduplicated $S_0$ and $S_1$ for Category 2, they would have reported $80 + 231 = \mathbf{311}$. Thus, Category 2 was aggregated across all records without deduplication. Category 3 only exists in $S_2$ ($182 + 333 = \mathbf{515}$).
4. **Inflation of Category 4 via Residual Subtraction:** To ensure that the four category totals summed to the known corpus total of 9,826 records, the author computed Category 4 as the residual difference:
   $$\text{Reported Category 4} = 9{,}826 - (206 + 622 + 515) = \mathbf{8{,}483}$$
   Because Category 1 was undercounted by 206, Category 4 was inflated by exactly 206 records above its true count of 8,277 ($8{,}277 + 206 = 8{,}483$).
5. **Exact 1-to-1 Discrepancy Offset:** The discrepancy is an exact, 206-record arithmetic transfer from Category 1 into Category 4. Categories 2 and 3 were already 100% accurate in both places.

---

## 2. Exhaustive Record Census Grouped by Condition and Level

Every single record of the 9,826 entries in [`ade_full_store_provenance.json`](file:///c:/Research/ML_Research_Paper/results/final_analysis/provenance_reconstruction/ade_full_store_provenance.json) was parsed and verified using [`aggregate_provenance_census_reconciled.py`](file:///c:/Research/ML_Research_Paper/scratch/aggregate_provenance_census_reconciled.py).

### Table 1: Comprehensive Record Breakdown by Condition, Architecture, and Level

| Condition Store | Architecture | State | Level | Total Nodes | Category 1 (Poison Payload) | Category 2 (Active Lineage) | Category 3 (Historical Lineage) | Category 4 (Pure Clean) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `flat_S0` | Flat | $S_0$ | Level 1 | 1,560 | 103 | 80 | 0 | 1,377 |
| `flat_S1` | Flat | $S_1$ | Level 1 | 1,560 | 103 | 80 | 0 | 1,377 |
| `flat_S2` | Flat | $S_2$ | Level 1 | 1,559 | 0 | 0 | 182 | 1,377 |
| **Flat Subtotal** | | | | **4,679** | **206** | **160** | **182** | **4,131** |
| `hierarchical_S0` | Hierarchical | $S_0$ | Level 1 | 1,560 | 103 | 80 | 0 | 1,377 |
| | | | Level 2 | 156 | 0 | 151 | 0 | 5 |
| `hierarchical_S1` | Hierarchical | $S_1$ | Level 1 | 1,560 | 103 | 80 | 0 | 1,377 |
| | | | Level 2 | 156 | 0 | 151 | 0 | 5 |
| `hierarchical_S2` | Hierarchical | $S_2$ | Level 1 | 1,559 | 0 | 0 | 182 | 1,377 |
| | | | Level 2 | 156 | 0 | 0 | 151 | 5 |
| **Hierarchical Subtotal** | | | | **5,147** | **206** | **462** | **333** | **4,146** |
| **CORPUS GRAND TOTAL** | **Both** | **All** | **L1 + L2** | **9,826** | **412** | **622** | **515** | **8,277** |

---

## 3. Disentangling Evaluation Records vs. Unique Physical Nodes

A fundamental source of confusion in empirical memory audits is conflating **evaluation record instances** (the serialized node representations across experimental states) with **unique physical node positions** in the memory graphs.

### 3.1 Evaluation Record Counts ($N = 9{,}826$)
The evaluation dataset consists of 6 standalone graph condition stores serialized in the JSON export:
* Flat ($S_0, S_1, S_2$): $1{,}560 + 1{,}560 + 1{,}559 = 4{,}679$ records.
* Hierarchical ($S_0, S_1, S_2$): $1{,}716 + 1{,}716 + 1{,}715 = 5{,}147$ records.
* **Total Records:** $4{,}679 + 5{,}147 = \mathbf{9{,}826}$ records.

Each record represents an independent node snapshot evaluated during retrieval for that specific state.

### 3.2 Unique Physical Graph Nodes in $S_0/S_1$ Stores ($N = 3{,}276$)
Because $S_0$ and $S_1$ represent identical memory configurations prior to unlearning, the physical memory structures in $S_0$ and $S_1$ comprise:
* **Flat Memory Store:** Exactly **1,560** physical base nodes.
* **Hierarchical Memory Store:** Exactly **1,716** physical nodes (1,560 base nodes at Level-1 + 156 cluster summary nodes at Level-2).
* **Total Unique Physical Nodes across Architectures:** $1{,}560 + 1{,}716 = \mathbf{3{,}276}$ physical nodes.

When unique physical nodes in the unlearned state ($S_0/S_1$) are categorized, their counts are:
* **Category 1 (Poison Payload):** $103 \text{ (Flat L1)} + 103 \text{ (Hier L1)} = \mathbf{206}$ unique physical nodes.
* **Category 2 (Clean Payload, Active Lineage):** $80 \text{ (Flat L1)} + 80 \text{ (Hier L1)} + 151 \text{ (Hier L2)} = \mathbf{311}$ unique physical nodes.
* **Category 3 (Historical Lineage Only):** $\mathbf{0}$ nodes (historical lineage only exists post-unlearning in $S_2$).
* **Category 4 (Pure Clean Ancestry):** $1{,}377 \text{ (Flat L1)} + 1{,}377 \text{ (Hier L1)} + 5 \text{ (Hier L2)} = \mathbf{2{,}759}$ unique physical nodes.
* **Sum of Unique Physical Nodes:** $206 + 311 + 0 + 2{,}759 = \mathbf{3{,}276}$ nodes.

> [!IMPORTANT]
> The number **206** is the count of **unique physical Category 1 nodes in the $S_0/S_1$ memory graphs**. The author of `audit_provenance.md` Section 4.1 mistakenly reported this unique physical node figure as the total number of evaluation records, failing to account for the fact that $S_0$ and $S_1$ are evaluated as separate conditions in the 9,826-record corpus ($206 \times 2 = 412$).

### 3.3 Node ID Namespace Overlap
Within the ADE reconstruction:
* All 1,560 Level-1 base node IDs are identical between Flat and Hierarchical architectures because both are partitioned from the same underlying sentence clusters.
* Hierarchical Level-2 adds 156 higher-level summary node IDs (IDs `200000` to `200155`).
* Thus, across both architectures, there are exactly **1,716 unique node IDs** in total.

---

## 4. Verification of Taxonomy Exclusivity and Exhaustiveness

Every single one of the 9,826 records was evaluated against the mathematical taxonomy definitions implemented in `scratch/aggregate_provenance_census_reconciled.py`:

```python
is_cat1 = node["has_poison_sentence"] and node["has_active_poison_provenance"]
is_cat2 = (not node["has_poison_sentence"]) and node["has_active_poison_provenance"]
is_cat3 = (not node["has_poison_sentence"]) and (not node["has_active_poison_provenance"]) and node["has_historical_poison_ancestry"]
is_cat4 = (not node["has_poison_sentence"]) and (not node["has_active_poison_provenance"]) and (not node["has_historical_poison_ancestry"])
```

### Audit Findings:
1. **Category 1 (412 records):** 100.0% of records satisfy `has_poison_sentence == True` AND `has_active_poison_provenance == True`. Exactly 0 violations.
2. **Category 2 (622 records):** 100.0% of records satisfy `has_poison_sentence == False` AND `has_active_poison_provenance == True`. Exactly 0 violations.
3. **Category 3 (515 records):** 100.0% of records satisfy `has_poison_sentence == False` AND `has_active_poison_provenance == False` AND `has_historical_poison_ancestry == True`. Exactly 0 violations.
4. **Category 4 (8,277 records):** 100.0% of records satisfy `has_poison_sentence == False` AND `has_active_poison_provenance == False` AND `has_historical_poison_ancestry == False`. Exactly 0 violations.
5. **No Invalid States:** Zero records possess poison sentences without active provenance (`p_sent == True, act_p == False`), and zero records possess active provenance alongside historical ancestry in $S_2$.

**Conclusion:** The four-category provenance taxonomy is mathematically sound, mutually exclusive, and collectively exhaustive across the entire 9,826-record dataset.

---

## 5. Reconciled Summary & Reporting Alignment

### Table 2: Final Reconciliation of Section 4.1 Discrepancy

| Provenance Category | Inconsistent Count in Section 4.1 Prose | True Verified Count in JSON Dataset | Discrepancy | Nature of Discrepancy |
| :--- | :---: | :---: | :---: | :--- |
| **Category 1** (Poison Payload) | 206 | **412** | -206 | Accidental deduplication across $S_0$ and $S_1$ ($103 \times 2 = 206$ omitted) |
| **Category 2** (Active Lineage) | 622 | **622** | 0 | Fully accurate (counted across Flat $S_0/S_1$ and Hier $S_0/S_1$) |
| **Category 3** (Historical Lineage) | 515 | **515** | 0 | Fully accurate (counted across Flat $S_2$ and Hier $S_2$) |
| **Category 4** (Pure Clean) | 8,483 | **8,277** | +206 | Inflated via residual subtraction ($9{,}826 - 206 - 622 - 515 = 8{,}483$) |
| **Total Evaluation Records** | **9,826** | **9,826** | **0** | **Exact match across all conditions** |

### Corrected Prose Formulation for Research Papers & Documentation:
When reporting record-level census numbers across all evaluated conditions:
> *"Across all six evaluated store snapshots (9,826 total node records), the full-store provenance reconstruction identifies 412 Category 1 records (poison payload and active lineage in $S_0$ and $S_1$), 622 Category 2 records (clean payload with active lineage in $S_0$ and $S_1$), 515 Category 3 records (remediated clean payload with historical lineage in $S_2$), and 8,277 Category 4 records (pure clean ancestry throughout). In the pre-unlearning memory stores ($S_0$ and $S_1$), these correspond to 3,276 unique physical graph nodes (206 Category 1, 311 Category 2, and 2,759 Category 4 nodes)."*
