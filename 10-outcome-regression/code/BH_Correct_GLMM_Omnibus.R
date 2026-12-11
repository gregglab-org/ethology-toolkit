# =============================================================================
# BH_Correct_GLMM_Omnibus.R
#
# Applies Benjamini-Hochberg correction to the omnibus NB GLMM results,
# separately within each predictor (Option B):
#
#   Distance group     (n = 4 tests): Modules Exploration, Modules Foraging,
#                                     MicroMotifs Exploration, MicroMotifs Foraging
#   FoodConsumed group (n = 4 tests): same structure
#
# Adds two columns to each file:
#   LRT_p_BH   — BH-adjusted p-value
#   Sig_LRT_BH — significance stars (* p<0.05, ** p<0.01, *** p<0.001)
#
# Output:
#   results/NB_GLMM_Omnibus_Distance_Modules_BH.csv
#   results/NB_GLMM_Omnibus_Distance_MicroMotifs_BH.csv
#   results/NB_GLMM_Omnibus_FoodConsumed_Modules_BH.csv
#   results/NB_GLMM_Omnibus_FoodConsumed_MicroMotifs_BH.csv
#   results/NB_GLMM_Omnibus_BH_Summary.csv   (all 8 rows combined)
# =============================================================================

sig_stars <- function(p) {
  ifelse(is.na(p),    NA,
  ifelse(p < 0.001,  "***",
  ifelse(p < 0.01,   "**",
  ifelse(p < 0.05,   "*", "ns"))))
}

setwd("~/Library/CloudStorage/Dropbox-GreggLab/Coni Hoerndli/BehaviorCartography/Coni/claude-foraging-grammar-repo/analysis/10-outcome-regression")
dir.create("results", showWarnings = FALSE)

# ── Load the four result files ─────────────────────────────────────────────────
dist_mod <- read.csv("results/NB_GLMM_Omnibus_Distance_Modules.csv",
                     stringsAsFactors = FALSE)
dist_mm  <- read.csv("results/NB_GLMM_Omnibus_Distance_MicroMotifs.csv",
                     stringsAsFactors = FALSE)
fc_mod   <- read.csv("results/NB_GLMM_Omnibus_FoodConsumed_Modules.csv",
                     stringsAsFactors = FALSE)
fc_mm    <- read.csv("results/NB_GLMM_Omnibus_FoodConsumed_MicroMotifs.csv",
                     stringsAsFactors = FALSE)

# ── BH correction within predictor ────────────────────────────────────────────
# Distance group: 4 LRT p-values (2 outcome types × 2 phases)
dist_all <- rbind(dist_mod, dist_mm)
dist_all$LRT_p_BH   <- round(p.adjust(dist_all$LRT_p, method = "BH"), 6)
dist_all$Sig_LRT_BH <- sig_stars(dist_all$LRT_p_BH)

# FoodConsumed group: 4 LRT p-values
fc_all <- rbind(fc_mod, fc_mm)
fc_all$LRT_p_BH   <- round(p.adjust(fc_all$LRT_p, method = "BH"), 6)
fc_all$Sig_LRT_BH <- sig_stars(fc_all$LRT_p_BH)

# ── Split back and save individual files ──────────────────────────────────────
dist_mod_out <- dist_all[dist_all$Outcome_Type == "Module", ]
dist_mm_out  <- dist_all[dist_all$Outcome_Type == "Micro-Motif", ]
fc_mod_out   <- fc_all[fc_all$Outcome_Type == "Module", ]
fc_mm_out    <- fc_all[fc_all$Outcome_Type == "Micro-Motif", ]

write.csv(dist_mod_out, "results/NB_GLMM_Omnibus_Distance_Modules_BH.csv",
          row.names = FALSE)
write.csv(dist_mm_out,  "results/NB_GLMM_Omnibus_Distance_MicroMotifs_BH.csv",
          row.names = FALSE)
write.csv(fc_mod_out,   "results/NB_GLMM_Omnibus_FoodConsumed_Modules_BH.csv",
          row.names = FALSE)
write.csv(fc_mm_out,    "results/NB_GLMM_Omnibus_FoodConsumed_MicroMotifs_BH.csv",
          row.names = FALSE)

# ── Combined summary file ─────────────────────────────────────────────────────
# Add Predictor column to distinguish the two BH families
dist_all$Predictor <- "Distance"
fc_all$Predictor   <- "FoodConsumed"

# Rename predictor-specific estimate columns to generic names so rbind works
rename_est <- function(df, old_prefix) {
  names(df) <- gsub(paste0("f1_", old_prefix, "_"),
                    "f1_Predictor_", names(df))
  df
}
dist_all <- rename_est(dist_all, "Distance")
fc_all   <- rename_est(fc_all,   "FoodConsumed")

summary_all <- rbind(dist_all, fc_all)

# Reorder columns for readability
summary_all <- summary_all[, c("Predictor", "Outcome_Type", "Phase",
                                "n_mice", "n_outcomes",
                                "LRT_Chisq", "LRT_df",
                                "LRT_p", "LRT_p_BH", "Sig_LRT_BH",
                                "f0_AIC", "f1_AIC",
                                "f0_logLik", "f1_logLik",
                                "f1_Predictor_Estimate", "f1_Predictor_SE",
                                "f1_Predictor_z", "f1_Predictor_p",
                                "Converged")]

write.csv(summary_all, "results/NB_GLMM_Omnibus_BH_Summary.csv",
          row.names = FALSE)

# ── Print summary ─────────────────────────────────────────────────────────────
cat("── BH correction applied within predictor (4 tests each) ────────────────\n\n")

cat("Distance (n = 4 tests):\n")
print(dist_all[, c("Outcome_Type", "Phase", "LRT_p", "LRT_p_BH", "Sig_LRT_BH")],
      row.names = FALSE)

cat("\nFood Consumed (n = 4 tests):\n")
print(fc_all[, c("Outcome_Type", "Phase", "LRT_p", "LRT_p_BH", "Sig_LRT_BH")],
      row.names = FALSE)

cat("\n── Files written ─────────────────────────────────────────────────────────\n")
cat("  results/NB_GLMM_Omnibus_Distance_Modules_BH.csv\n")
cat("  results/NB_GLMM_Omnibus_Distance_MicroMotifs_BH.csv\n")
cat("  results/NB_GLMM_Omnibus_FoodConsumed_Modules_BH.csv\n")
cat("  results/NB_GLMM_Omnibus_FoodConsumed_MicroMotifs_BH.csv\n")
cat("  results/NB_GLMM_Omnibus_BH_Summary.csv\n")
