# 01 · Data Inspection: UCI Steel Plates Faults

**Project 27: Steel Defect Type Classifier** (Phase 2, part 1)

**Problem.** Surface defects on steel plates are detected by an inspection system and described by 27 geometric, luminosity and production measurements. Assigning each detected defect to its fault type (Pastry, Z_Scratch, K_Scatch, Stains, Dirtiness, Bumps, Other_Faults) is the decision a quality-control operator has to make; a classifier can triage defects consistently and flag uncertain cases for a human.

**Intended users.** Quality-control staff sorting inspected plates (the Streamlit dashboard in Phase 7).

**Dataset provenance.**
| Item | Value |
|---|---|
| Source | UCI Machine Learning Repository, dataset id 198, "Steel Plates Faults" |
| Donor | Semeion, Research Center of Sciences of Communication, Rome, Italy (2010) |
| URL | https://archive.ics.uci.edu/dataset/198/steel+plates+faults |
| Files | `Faults.NNA` (data, whitespace-separated, no header), `Faults27x7_var` (column names) |
| License | CC BY 4.0 (as listed on the UCI page) |
| Collection | Measurements extracted by an automatic surface-inspection system; the exact acquisition procedure is not documented by the donor (a limitation). |

**Goal of this notebook.** Load the file exactly as published, verify the schema, check missing values, duplicates and internal consistency, build the single-label target, and create the fixed stratified train/test split. No modelling and no learned transformation happens here.
