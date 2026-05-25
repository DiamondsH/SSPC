# Paper-to-Code Map

| Paper term | Code location | Notes |
| --- | --- | --- |
| Main SSPC hyperparameter training | `hyperparam_search_fusion_full.py` | Searches dropout, CPUG utility margin `m`, LLM confidence threshold `tau`, and gate coupling weight `gamma`; calls `train_sspc.py`. |
| SSPC full framework | `train_sspc.py` | Runs Phase A cross-fitting, Phase B CPUG training, and Phase C final MGVP/LGR training and inference. |
| Prediction export | `predict_sspc.py` | Loads an SSPC checkpoint and writes train/test/all-node predictions. |
| LGR: Veracity-aware Learnable Graph Refinement | `train_llm_cs_lp_learnable.py::LearnableLGR`; called from `train_sspc.py` | Learns edge-weight multipliers from high-confidence pseudo-label relations. |
| MGVP: Multimodal Graph Veracity Predictor | `model.py::FCN_LP`; `LPN_layer.py::LPAconv` | Produces base prediction `p_base` and propagated prediction `p_lp`. |
| CPUG: Cross-fitted Propagation Utility Gate | `train_llm_cs_lp_coupled.py::UtilityGateCoupled`; `train_sspc.py::phase_a_cross_fitting_full` | Builds held-out utility labels and learns node-level propagation reliance. |
| SCGC: Semantic-Structural Conflict Coupling | `train_llm_cs_lp_coupled.py::compute_semantic_conflict`; `train_llm_cs_lp_coupled.py::coupled_gate_loss` | Adds the semantic-structural conflict feature and the `gamma * s_i * g_i` gate penalty. |
| Final prediction | `train_cs_lp.py::combine_predictions` | Computes `(1-g) * p_base + g * p_lp`. |
| Main multi-seed training | `run_appendix_seed_experiments.py`; `configs/best_hyperparams.csv` | Reuses fixed per-dataset hyperparameters and runs seeds. |
| Ablation training | `train_ablation.py` | Controlled by `--ablation-mode full|wo_lgr|wo_cpug|wo_scgc`. |

Some compatibility modules retain earlier internal filenames, but the reviewer-facing training and prediction entry points are `train_sspc.py` and `predict_sspc.py`.
