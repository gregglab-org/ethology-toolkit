# =============================================================================
# NB_GLMM_Omnibus_FoodConsumed_Modules.R
#
# Omnibus mixed model: does Food Consumed predict Module counts across all
# Module outcomes (excluding Module_nM), per phase?
#
# Data structure (long format):
#   One row per mouse × Module outcome combination.
#   Each mouse contributes one count per Module_ outcome per phase.
#   24hr fast mice excluded (no FoodConsumed data) → n = 73 mice.
#
# Model:
#   f1 (full):    Count ~ Sex + FoodConsumed + (1 | MouseID_Sex_State) + (1 | Outcome)
#   f0 (reduced): Count ~ Sex               + (1 | MouseID_Sex_State) + (1 | Outcome)
#
# Random effects:
#   (1 | MouseID_Sex_State) — baseline count differences between mice
#   (1 | Outcome)           — baseline count differences between Module outcomes
#
# LRT comparing f1 vs f0 gives ONE p-value per phase for the effect of FoodConsumed.
#
# Family: Negative binomial (nbinom2 via glmmTMB) to handle overdispersion.
#
# Output: results/NB_GLMM_Omnibus_FoodConsumed_Modules.csv
# =============================================================================

library(glmmTMB)
library(tidyr)
library(dplyr)

# ── 1. Load & clean ────────────────────────────────────────────────────────────
dat <- read.delim(
  "~/Library/CloudStorage/Dropbox-GreggLab/Coni Hoerndli/BehaviorCartography/Coni/claude-foraging-grammar-repo/analysis/10-outcome-regression/data/AllFFR_Combined_Distance_SandSeed.txt",
  sep = "\t", header = TRUE, stringsAsFactors = FALSE
)

# Composite unique mouse identifier
dat$MouseID_Sex_State <- paste(dat$MouseID, dat$Sex, dat$State, sep = "_")

# Module outcome columns — exclude Module_nM
outcome_cols <- grep("^Module_", names(dat), value = TRUE)
outcome_cols <- outcome_cols[outcome_cols != "Module_nM"]

# Strip commas, coerce to numeric
strip_cols <- c("FoodConsumed", outcome_cols)
dat[strip_cols] <- lapply(dat[strip_cols], function(x) {
  as.numeric(gsub(",", "", as.character(x)))
})

# Exclude 24hr fast mice (no FoodConsumed data)
dat_fc <- dat[!is.na(dat$FoodConsumed), ]

cat(sprintf("Total rows after excluding 24hr fast: %d\n", nrow(dat_fc)))
cat(sprintf("Unique mice: %d\n", length(unique(dat_fc$MouseID_Sex_State))))
cat(sprintf("Module outcomes included: %d\n", length(outcome_cols)))

# ── 2. Reshape to long format ──────────────────────────────────────────────────
dat_long <- dat_fc %>%
  select(MouseID_Sex_State, Sex, Phase, FoodConsumed, all_of(outcome_cols)) %>%
  pivot_longer(
    cols      = all_of(outcome_cols),
    names_to  = "Outcome",
    values_to = "Count"
  ) %>%
  filter(!is.na(FoodConsumed), !is.na(Count)) %>%
  mutate(
    Count             = pmax(as.integer(round(Count)), 0L),
    Sex               = factor(Sex),
    Outcome           = factor(Outcome),
    MouseID_Sex_State = factor(MouseID_Sex_State)
  )

cat(sprintf("Long-format rows after filtering: %d\n", nrow(dat_long)))
cat(sprintf("Unique mice: %d\n", n_distinct(dat_long$MouseID_Sex_State)))

# ── 3. Fit per phase ───────────────────────────────────────────────────────────
phases  <- c("Exploration", "Foraging")
results <- list()

for (ph in phases) {

  cat(sprintf("\n-- Phase: %s --\n", ph))

  d <- dat_long %>% filter(Phase == ph)

  n_mice     <- n_distinct(d$MouseID_Sex_State)
  n_rows     <- nrow(d)
  n_outcomes <- n_distinct(d$Outcome)
  cat(sprintf("  Mice: %d  |  Outcomes: %d  |  Rows: %d\n",
              n_mice, n_outcomes, n_rows))

  # Reduced model
  cat("  Fitting reduced model (f0)...\n")
  f0 <- tryCatch(
    glmmTMB(Count ~ Sex + (1 | MouseID_Sex_State) + (1 | Outcome),
            family = nbinom2, data = d,
            control = glmmTMBControl(optCtrl = list(iter.max = 1000,
                                                     eval.max = 1000))),
    error = function(e) { cat("  ERROR f0:", conditionMessage(e), "\n"); NULL }
  )

  # Full model
  cat("  Fitting full model (f1)...\n")
  f1 <- tryCatch(
    glmmTMB(Count ~ Sex + FoodConsumed + (1 | MouseID_Sex_State) + (1 | Outcome),
            family = nbinom2, data = d,
            control = glmmTMBControl(optCtrl = list(iter.max = 1000,
                                                     eval.max = 1000))),
    error = function(e) { cat("  ERROR f1:", conditionMessage(e), "\n"); NULL }
  )

  if (is.null(f0) || is.null(f1)) {
    cat("  Skipping LRT -- model failed to converge.\n")
    results[[ph]] <- data.frame(
      Phase                    = ph,
      Outcome_Type             = "Module",
      n_mice                   = n_mice,
      n_outcomes               = n_outcomes,
      n_rows                   = n_rows,
      f0_AIC                   = NA, f1_AIC    = NA,
      f0_logLik                = NA, f1_logLik = NA,
      LRT_Chisq                = NA, LRT_df    = NA, LRT_p = NA,
      f1_FoodConsumed_Estimate = NA, f1_FoodConsumed_SE = NA,
      f1_FoodConsumed_z        = NA, f1_FoodConsumed_p  = NA,
      Converged                = FALSE
    )
    next
  }

  # LRT
  lrt       <- anova(f0, f1)
  lrt_chisq <- as.numeric(lrt$Chisq[2])
  lrt_df    <- as.numeric(lrt$"Chi Df"[2])
  lrt_p     <- as.numeric(lrt$"Pr(>Chisq)")[2]

  # FoodConsumed fixed effect from f1
  cf      <- summary(f1)$coefficients$cond
  fc_row  <- cf[grepl("FoodConsumed", rownames(cf), fixed = TRUE), , drop = FALSE]
  if (nrow(fc_row) == 0) {
    fc_est <- fc_se <- fc_z <- fc_p <- NA
  } else {
    fc_est <- fc_row[1, "Estimate"]
    fc_se  <- fc_row[1, "Std. Error"]
    fc_z   <- fc_row[1, "z value"]
    fc_p   <- fc_row[1, "Pr(>|z|)"]
  }

  cat(sprintf("  LRT: chi2(%.0f) = %.4f,  p = %.6f\n", lrt_df, lrt_chisq, lrt_p))
  cat(sprintf("  FoodConsumed coef: %.6f (SE = %.6f, z = %.3f, p = %.6f)\n",
              fc_est, fc_se, fc_z, fc_p))

  results[[ph]] <- data.frame(
    Phase                    = ph,
    Outcome_Type             = "Module",
    n_mice                   = n_mice,
    n_outcomes               = n_outcomes,
    n_rows                   = n_rows,
    f0_AIC                   = round(AIC(f0), 3),
    f1_AIC                   = round(AIC(f1), 3),
    f0_logLik                = round(as.numeric(logLik(f0)), 3),
    f1_logLik                = round(as.numeric(logLik(f1)), 3),
    LRT_Chisq                = round(lrt_chisq, 4),
    LRT_df                   = lrt_df,
    LRT_p                    = round(lrt_p, 6),
    f1_FoodConsumed_Estimate = round(fc_est, 6),
    f1_FoodConsumed_SE       = round(fc_se,  6),
    f1_FoodConsumed_z        = round(fc_z,   4),
    f1_FoodConsumed_p        = round(fc_p,   6),
    Converged                = TRUE
  )
}

# ── 4. Combine and save ────────────────────────────────────────────────────────
results_combined <- do.call(rbind, results)

setwd("~/Library/CloudStorage/Dropbox-GreggLab/Coni Hoerndli/BehaviorCartography/Coni/claude-foraging-grammar-repo/analysis/10-outcome-regression")
dir.create("results", showWarnings = FALSE)
write.csv(results_combined,
          "results/NB_GLMM_Omnibus_FoodConsumed_Modules.csv",
          row.names = FALSE)

cat("\n\n-- Results --\n")
print(results_combined[, c("Phase", "Outcome_Type", "n_mice", "n_outcomes",
                            "LRT_Chisq", "LRT_df", "LRT_p",
                            "f1_FoodConsumed_Estimate", "f1_AIC", "f0_AIC")])
cat("\nSaved: results/NB_GLMM_Omnibus_FoodConsumed_Modules.csv\n")
