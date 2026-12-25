# Retrieving Statutory Articles for Indonesian Criminal Court Decisions

## Task
Rank statutory articles for the fact narrative of a criminal court decision (Indo-Law).

## Team
- Farros Raditya Ahmad Sifana (5003241017)
- Irfan Maulana (5003241083)
- Rafa Shabiqa Admin Imtiyaz (5003241109)
- Ahmad Qadavi (5003241126)

## Setup
1. Google Colab (Tesla T4 for notebooks 2 and 4, CPU for the others).
2. A Drive folder `MyDrive/SEMEL_Paralel/` containing:
   - `00_raw/indo-law-main.zip` and `00_raw/uu_pdf/*.pdf`
   - `01_preprocessing/{train,dev,test}.jsonl` (from preprocessing notebook 01)
   - `02_extraction/{dev,test}_elements.jsonl` (from case-element extraction, notebook 02)
3. Outputs are written to `SEMEL_Paralel/v2/`.

## Reproduce (Runtime > Run all, in this order)
| Step | Notebook in `src/notebooks/` | Produces |
|---|---|---|
| 0 | `v1_2_ekstraksi_perkara_shard0/1/2.ipynb` (Qwen3-4B, parallel; shard 0 merges) | case elements |
| 1 | `v2_1_siapkan_data.ipynb` | corpus and labels |
| 2 | `v2_2_ekstraksi_pasal.ipynb` | article elements |
| 3 | `v2_3_knowledge_graph.ipynb` | Table V, element-graph sensitivity, test candidates |
| 4 | `v2_4_graphrag_shard0/1/2.ipynb` (parallel) | reranking |
| 5 | `v2_5_evaluasi.ipynb` | Tables III, IV, VI (case graph), VII |

The element-graph rows of Table VI come from step 5 run on the element-graph candidates
(`test_candidates_v2.jsonl`, checkpoint `rag`), an earlier variant of step 3 and 4.
Fig. 1 is a schematic.

## Data sources
- Indo-Law: Nuranti et al., Computers 11(6):88, 2022.
- Statute texts: official Indonesian legal information sources (KUHP, UU 22/2009, 35/2009,
  36/2009, 23/2002, 35/2014, 41/1999).

## Seeds and hardware
Split seed 42; SGD seeds 42, 123, 2024. Tesla T4. Statute element extraction about 40 minutes,
reranking under 1 hour (from file timestamps).

## Older files
`app.py` is a demo interface and is not part of the reported experiments.

## Limitations
Labels are rule-based and not manually validated. This is not legal advice.
