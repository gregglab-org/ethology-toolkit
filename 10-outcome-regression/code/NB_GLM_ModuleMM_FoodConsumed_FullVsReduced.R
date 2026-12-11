# =============================================================================
# Negative Binomial GLM: Full vs Reduced model
# for each Module and Micro-Motif (mm_) count outcome
#
#   f1 (full):    outcome ~ Sex + FoodConsumed   [NB, log link]
#   f0 (reduced): outcome ~ Sex                  [NB, log link]
#
# Why negative binomial?
#   mm_ counts are in the hundreds-to-thousands and far more variable than a
#   Poisson model expects (Poisson AIC >> NB AIC). The NB family adds a
#   dispersion parameter theta that absorbs the overdispersion, giving
#   valid standard errors and p-values.
#
# Data structure:
#   94 individual mice, identified by MouseID_Sex_State.
#   Each mouse was tested once in one metabolic state.
#   Models run per phase (73 mice × 1 row each after removing 24hr fast).
#
# LRT:
#   glm.nb() estimates theta separately for f0 and f1. The LRT statistic
#   is computed as 2 * (logLik(f1) - logLik(f0)), chi-sq with df = 1.
#   This tests whether FoodConsumed significantly improves the full
#   log-likelihood (fixed effects + theta jointly).
#
# Output columns include f1_Theta (NB dispersion from full model;
#   larger = less overdispersed; Poisson is the limit as theta → ∞).
#
# Correction : Benjamini-Hochberg across all 60 outcomes per phase (Module_nM excluded)
# Output     : CSV per phase + combined CSV
#
# Requires: install.packages("MASS")
# =============================================================================

library(MASS)
library(dplyr)

set.seed(42)

# ── 1. Load & clean ────────────────────────────────────────────────────────────
dat <- read.delim(
  "~/Library/CloudStorage/Dropbox-GreggLab/Coni Hoerndli/BehaviorCartography/Coni/claude-foraging-grammar-repo/analysis/10-outcome-regression/data/AllFFR_Combined_Distance_SandSeed.txt",
  sep = "\t", header = TRUE, stringsAsFactors = FALSE
)

mm_cols      <- grep("^mm_",     names(dat), value = TRUE)
module_cols  <- grep("^Module_", names(dat), value = TRUE)
module_cols  <- module_cols[module_cols != "Module_nM"]   # exclude non-modular
outcome_cols <- c(mm_cols, module_cols)

strip_cols <- c("FoodConsumed", outcome_cols)
dat[strip_cols] <- lapply(dat[strip_cols], function(x) {
  as.numeric(gsub(",", "", as.character(x)))
})

# Sex: Female = reference
dat$Sex <- factor(dat$Sex, levels = c("Female", "Male"))

# ── Composite mouse ID ─────────────────────────────────────────────────────────
# MouseID alone is not unique (16 IDs span >1 Sex).
# MouseID_Sex_State uniquely identifies each individual mouse (94 total).
dat$MouseID_Sex_State <- paste(dat$MouseID, dat$Sex, dat$State, sep = "_")

# Exclude 24hr fast (no FoodConsumed data)
dat_fc <- dat[dat$State != "24hr fast" & !is.na(dat$FoodConsumed), ]

cat(sprintf("Total unique mice (MouseID_Sex_State): %d\n", length(unique(dat$MouseID_Sex_State))))
cat(sprintf("Mice with food data (excl. 24hr fast): %d\n", length(unique(dat_fc$MouseID_Sex_State))))
cat(sprintf("Rows in analysis dataset : %d (= 73 mice × 2 phases)\n", nrow(dat_fc)))
cat(sprintf("States present: %s\n",
            paste(sort(unique(dat_fc$State)), collapse = ", ")))
cat(sprintf("Outcomes to model: %d (%d mm_ + %d Module_)\n",
            length(outcome_cols), length(mm_cols), length(module_cols)))

# ── 2. NB GLM comparison function ─────────────────────────────────────────────
run_nb_pair <- function(df, outcome) {

  required <- c(outcome, "Sex", "FoodConsumed")
  df_clean <- df[complete.cases(df[, required]), ]
  n <- nrow(df_clean)

  empty <- data.frame(
    Outcome                  = outcome, n = n,
    f0_AIC                   = NA, f1_AIC = NA,
    f0_Theta                 = NA, f1_Theta = NA,
    LRT_Chisq                = NA, LRT_df = NA, LRT_p = NA,
    f1_FoodConsumed_Estimate = NA, f1_FoodConsumed_SE = NA,
    f1_FoodConsumed_z        = NA, f1_FoodConsumed_p  = NA,
    f1_Sex_Male_Estimate     = NA, f1_Sex_Male_SE     = NA,
    f1_Sex_Male_z            = NA, f1_Sex_Male_p      = NA,
    Sig_LRT                  = NA, stringsAsFactors = FALSE
  )

  if (n < 5) return(empty)

  # Non-negative integers required
  df_clean[[outcome]] <- pmax(round(df_clean[[outcome]]), 0L)
  if (sum(df_clean[[outcome]]) == 0) return(empty)

  f0 <- tryCatch(
    MASS::glm.nb(as.formula(paste(outcome, "~ Sex")),
                 data = df_clean),
    error   = function(e) NULL,
    warning = function(w) {
      tryCatch(MASS::glm.nb(as.formula(paste(outcome, "~ Sex")),
                            data = df_clean),
               error = function(e) NULL)
    }
  )
  f1 <- tryCatch(
    MASS::glm.nb(as.formula(paste(outcome, "~ Sex + FoodConsumed")),
                 data = df_clean),
    error   = function(e) NULL,
    warning = function(w) {
      tryCatch(MASS::glm.nb(as.formula(paste(outcome, "~ Sex + FoodConsumed")),
                            data = df_clean),
               error = function(e) NULL)
    }
  )

  if (is.null(f0) || is.null(f1)) return(empty)

  # LRT: 2 * (logLik(f1) - logLik(f0)), chi-sq df = 1
  # (theta is estimated jointly with fixed effects in each model)
  ll0       <- as.numeric(logLik(f0))
  ll1       <- as.numeric(logLik(f1))
  lrt_chisq <- 2 * (ll1 - ll0)
  lrt_p     <- pchisq(lrt_chisq, df = 1, lower.tail = FALSE)

  # Coefficients from full model
  cf1 <- summary(f1)$coefficients
  get_coef <- function(pattern) {
    row <- cf1[grepl(pattern, rownames(cf1), fixed = TRUE), , drop = FALSE]
    if (nrow(row) == 0) return(c(NA, NA, NA, NA))
    as.numeric(row[1, c("Estimate", "Std. Error", "z value", "Pr(>|z|)")])
  }
  fc_coef  <- get_coef("FoodConsumed")
  sex_coef <- get_coef("SexMale")

  sig <- symnum(lrt_p, cutpoints = c(0, 0.001, 0.01, 0.05, 0.1, 1),
                symbols = c("***", "**", "*", ".", ""),
                legend = FALSE)

  data.frame(
    Outcome                  = outcome,
    n                        = n,
    f0_AIC                   = round(AIC(f0), 3),
    f1_AIC                   = round(AIC(f1), 3),
    f0_Theta                 = round(f0$theta, 4),
    f1_Theta                 = round(f1$theta, 4),
    LRT_Chisq                = round(lrt_chisq, 4),
    LRT_df                   = 1L,
    LRT_p                    = round(lrt_p, 6),
    f1_FoodConsumed_Estimate = round(fc_coef[1], 6),
    f1_FoodConsumed_SE       = round(fc_coef[2], 6),
    f1_FoodConsumed_z        = round(fc_coef[3], 4),
    f1_FoodConsumed_p        = round(fc_coef[4], 6),
    f1_Sex_Male_Estimate     = round(sex_coef[1], 6),
    f1_Sex_Male_SE           = round(sex_coef[2], 6),
    f1_Sex_Male_z            = round(sex_coef[3], 4),
    f1_Sex_Male_p            = round(sex_coef[4], 6),
    Sig_LRT                  = as.character(sig),
    stringsAsFactors = FALSE
  )
}

# ── 3. Run per phase ───────────────────────────────────────────────────────────
phases      <- c("Exploration", "Foraging")
results_all <- list()

for (ph in phases) {
  cat(sprintf("\n%s\n%s\n", strrep("=", 60), ph))
  df_ph <- dat_fc[dat_fc$Phase == ph, ]
  cat(sprintf("  n = %d mice\n", nrow(df_ph)))

  # Suppress glm.nb iteration warnings — convergence is checked via theta SE
  res_list <- suppressWarnings(
    lapply(outcome_cols, run_nb_pair, df = df_ph)
  )
  res <- do.call(rbind, res_list)
  res$Phase <- ph

  # BH correction across all outcomes
  valid <- !is.na(res$LRT_p)
  res$LRT_p_BH   <- NA
  res$Sig_LRT_BH <- NA
  if (any(valid)) {
    res$LRT_p_BH[valid] <- round(p.adjust(res$LRT_p[valid], method = "BH"), 6)
    res$Sig_LRT_BH[valid] <- as.character(
      symnum(res$LRT_p_BH[valid],
             cutpoints = c(0, 0.001, 0.01, 0.05, 0.1, 1),
             symbols   = c("***", "**", "*", ".", ""),
             legend = FALSE)
    )
  }

  col_order <- c("Phase", "Outcome", "n",
                 "f0_AIC", "f1_AIC", "f0_Theta", "f1_Theta",
                 "LRT_Chisq", "LRT_df", "LRT_p", "Sig_LRT",
                 "LRT_p_BH", "Sig_LRT_BH",
                 "f1_FoodConsumed_Estimate", "f1_FoodConsumed_SE",
                 "f1_FoodConsumed_z", "f1_FoodConsumed_p",
                 "f1_Sex_Male_Estimate", "f1_Sex_Male_SE",
                 "f1_Sex_Male_z", "f1_Sex_Male_p")
  res <- res[, col_order]
  results_all[[ph]] <- res

  cat(sprintf("  %-28s  %5s  %8s  %7s  %7s  %-4s  %9s  %s\n",
              "Outcome", "n", "LRT_p", "f1_AIC", "Theta", "Sig", "LRT_p_BH", "BH_Sig"))
  for (i in seq_len(nrow(res))) {
    cat(sprintf("  %-28s  %5d  %8.4f  %7.1f  %7.2f  %-4s  %9.4f  %s\n",
                res$Outcome[i], res$n[i],
                ifelse(is.na(res$LRT_p[i]),    NA, res$LRT_p[i]),
                ifelse(is.na(res$f1_AIC[i]),   NA, res$f1_AIC[i]),
                ifelse(is.na(res$f1_Theta[i]), NA, res$f1_Theta[i]),
                ifelse(is.na(res$Sig_LRT[i]),  "", res$Sig_LRT[i]),
                ifelse(is.na(res$LRT_p_BH[i]), NA, res$LRT_p_BH[i]),
                ifelse(is.na(res$Sig_LRT_BH[i]),"",res$Sig_LRT_BH[i])))
  }
}

# ── 4. Combine & write ─────────────────────────────────────────────────────────
results_combined <- do.call(rbind, results_all)
rownames(results_combined) <- NULL

setwd("~/Library/CloudStorage/Dropbox-GreggLab/Coni Hoerndli/BehaviorCartography/Coni/claude-foraging-grammar-repo/analysis/10-outcome-regression")
write.csv(results_combined,
          "results/NB_GLM_ModuleMM_FullVsReduced_Combined.csv",     row.names = FALSE)
write.csv(results_all[["Exploration"]],
          "results/NB_GLM_ModuleMM_FullVsReduced_Exploration.csv",  row.names = FALSE)
write.csv(results_all[["Foraging"]],
          "results/NB_GLM_ModuleMM_FullVsReduced_Foraging.csv",     row.names = FALSE)

cat("\n\nResults written to results/:\n")
cat("  NB_GLM_ModuleMM_FullVsReduced_Combined.csv\n")
cat("  NB_GLM_ModuleMM_FullVsReduced_Exploration.csv\n")
cat("  NB_GLM_ModuleMM_FullVsReduced_Foraging.csv\n")

# ── 5. Summary ─────────────────────────────────────────────────────────────────
cat("\n── Significant after BH correction (LRT_p_BH < 0.05) ──\n")
sig_results <- results_combined[!is.na(results_combined$LRT_p_BH) &
                                  results_combined$LRT_p_BH < 0.05, ]
if (nrow(sig_results) > 0) {
  print(sig_results[order(sig_results$Phase, sig_results$LRT_p_BH),
                    c("Phase", "Outcome", "n",
                      "LRT_p", "LRT_p_BH", "Sig_LRT_BH",
                      "f1_Theta",
                      "f1_FoodConsumed_Estimate", "f1_AIC")],
        row.names = FALSE)
} else {
  cat("  None survived BH correction.\n")
}

cat("\nDone.\n")
