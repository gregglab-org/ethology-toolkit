### Module_Motif count comparison
###
### Questions addressed:
###   Step 1: Does the Module_Motif landscape differ across fasting states? (PERMANOVA)
###   Step 2: Which modules are affected by fasting state? (NB glmmTMB LRT)
###   Step 3a: Within significant modules, which clusters are affected? (Per-cluster LRT)
###   Step 3b: For significant clusters, which fasting states differ? (emmeans post-hoc)
###
### Run this script once per phase by setting PHASE below.
### All outputs are automatically tagged with the phase name.

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION — change these to switch phases
# ─────────────────────────────────────────────────────────────────────────────

PHASE <- "Foraging"   # "Exploration" or "Foraging"

FASTING_LEVELS <- c("Fed", "24hr fast", "72hr fast", "72hr fast + 12hr refeed", "72hr fast + 1 week refeed")
SEX_LEVELS     <- c("Female", "Male")

# ─────────────────────────────────────────────────────────────────────────────
# LIBRARIES
# glmmTMB pulls in MASS, which masks dplyr::select and dplyr::filter.
# Load dplyr last so its verbs win, and use conflicted to catch any remaining
# ambiguities explicitly.
# ─────────────────────────────────────────────────────────────────────────────

library(purrr)
library(glmmTMB)
library(tidyr)
library(vegan)
library(emmeans)
library(tibble)
library(dplyr)
library(conflicted)
conflicts_prefer(dplyr::select)
conflicts_prefer(dplyr::filter)

# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING & PREPARATION
# ─────────────────────────────────────────────────────────────────────────────

load('~/Library/CloudStorage/Dropbox-GreggLab/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25/BehavioralVocabulary/Heatmaps/Heatmap_dfs/FFR_Module_Motif_Data_perMouse_ModularClustersOnly.Rdata', verbose = TRUE)

df_phase <- df_mod[df_mod$Phase == PHASE, ]

# Count frames per mouse x module x cluster combination
mouse_counts <- df_phase %>%
  count(
    uniMouseID, Sex, Fasting.state,
    module_labels, cluster_labels,
    name = "n_frames"
  )

# Set factor levels explicitly so glmmTMB uses the intended reference level
mouse_counts <- mouse_counts %>%
  mutate(
    Fasting.state  = factor(Fasting.state,  levels = FASTING_LEVELS),
    Sex            = factor(Sex,             levels = SEX_LEVELS),
    cluster_labels = factor(cluster_labels),
    module_labels  = factor(module_labels)
  )

# Compute total_frames before any modelling so the offset is always available
mouse_counts <- mouse_counts %>%
  group_by(uniMouseID, Fasting.state, module_labels) %>%
  mutate(total_frames = sum(n_frames)) %>%
  ungroup()

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: PERMANOVA
# Does the overall Module_Motif landscape differ across fasting states?
# ─────────────────────────────────────────────────────────────────────────────

mouse_mat <- mouse_counts %>%
  mutate(cell = interaction(module_labels, cluster_labels, drop = TRUE)) %>%
  group_by(uniMouseID, Fasting.state, Sex, cell) %>%
  summarise(n = sum(n_frames), .groups = "drop") %>%
  group_by(uniMouseID) %>%
  mutate(prop = n / sum(n)) %>%
  ungroup() %>%
  dplyr::select(uniMouseID, Fasting.state, Sex, cell, prop) %>%
  pivot_wider(names_from = cell, values_from = prop, values_fill = 0)

meta <- mouse_mat %>% dplyr::select(uniMouseID, Fasting.state, Sex)
X    <- mouse_mat %>% dplyr::select(-uniMouseID, -Fasting.state, -Sex)

set.seed(42)
perm_result <- adonis2(
  X ~ Fasting.state + Sex,
  data         = meta,
  method       = "bray",
  permutations = 999
)
print(perm_result)

# Homogeneity of dispersion diagnostic
set.seed(42)
bd       <- betadisper(vegdist(X, method = "bray"), meta$Fasting.state)
bd_anova <- anova(bd)
print(bd_anova)

# Interpretation guide:
#   PERMANOVA sig, betadisper not sig -> centroid shift (cleanest result)
#   PERMANOVA sig, betadisper sig     -> centroid shift AND/OR spread difference;
#                                        note this caveat in your methods

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: Which modules are significantly affected by fasting state?
# NB glmmTMB LRT: full model (with Fasting.state) vs. reduced (without)
# ─────────────────────────────────────────────────────────────────────────────

run_nb_lrt_safe <- function(df, module_id) {

  if (n_distinct(df$Fasting.state) < 2) return(tibble(module = module_id, p_value = NA_real_, status = "skipped: <2 fasting states"))
  if (n_distinct(df$cluster_labels) < 2) return(tibble(module = module_id, p_value = NA_real_, status = "skipped: <2 clusters"))
  if (n_distinct(df$Sex)            < 2) return(tibble(module = module_id, p_value = NA_real_, status = "skipped: <2 sexes"))
  if (all(df$total_frames == 0))         return(tibble(module = module_id, p_value = NA_real_, status = "skipped: all total_frames = 0"))

  warns <- character(0)

  tryCatch({

    fit_full <- withCallingHandlers(
      glmmTMB(
        n_frames ~ Fasting.state + cluster_labels + Sex + (1 | uniMouseID),
        family = nbinom2(), offset = log(total_frames), data = df
      ),
      warning = function(w) { warns <<- c(warns, conditionMessage(w)); invokeRestart("muffleWarning") }
    )

    fit_reduced <- withCallingHandlers(
      glmmTMB(
        n_frames ~ cluster_labels + Sex + (1 | uniMouseID),
        family = nbinom2(), offset = log(total_frames), data = df
      ),
      warning = function(w) { warns <<- c(warns, conditionMessage(w)); invokeRestart("muffleWarning") }
    )

    lrt        <- anova(fit_reduced, fit_full)
    status_msg <- if (length(warns) > 0) paste("ok, warnings:", paste(warns, collapse = " | ")) else "ok"
    tibble(module = module_id, p_value = lrt$`Pr(>Chisq)`[2], status = status_msg)

  }, error = function(e) {
    tibble(module = module_id, p_value = NA_real_, status = paste("error:", e$message))
  })
}

module_nb_tests <- mouse_counts %>%
  group_by(module_labels) %>%
  group_map(~ run_nb_lrt_safe(.x, module_id = .y$module_labels)) %>%
  bind_rows()

ok_idx <- grepl("^ok", module_nb_tests$status)
module_nb_tests$p_adj <- NA_real_
module_nb_tests$p_adj[ok_idx] <- p.adjust(module_nb_tests$p_value[ok_idx], method = "BH")

print(module_nb_tests, n=Inf)
cat("\nStatus summary:\n"); print(table(module_nb_tests$status))
cat("\nModules with warnings:\n")
print(dplyr::filter(module_nb_tests, grepl("warning", status)))

save(module_nb_tests,
     file = paste0("FFR_Module_Motif_Heatmap_nb_glmmTMB_", PHASE, "_Fastingstate.Rdata"))

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3a: Per-cluster LRT
# Within each significant module from Step 2, which clusters are
# significantly affected by fasting state?
#
# Each cluster is tested individually: full model (Fasting.state + Sex)
# vs. reduced (Sex only). This directly answers which motifs drive the
# fasting effect without requiring all fasting state x cluster cells
# to be populated (avoiding the sparsity issues of the interaction model).
#
# BH correction applied globally across all module x cluster tests.
# ─────────────────────────────────────────────────────────────────────────────


sig_modules <- module_nb_tests %>%
  dplyr::filter(p_adj < 0.05) %>%
  pull(module)

run_cluster_lrt_safe <- function(df_cluster, module_id, cluster_id) {

  if (n_distinct(df_cluster$Fasting.state) < 2) {
    return(tibble(module = module_id, cluster = cluster_id,
                  p_value = NA_real_, status = "skipped: <2 fasting states"))
  }
  if (n_distinct(df_cluster$uniMouseID) < 3) {
    return(tibble(module = module_id, cluster = cluster_id,
                  p_value = NA_real_, status = "skipped: <3 mice"))
  }
  if (all(df_cluster$total_frames == 0)) {
    return(tibble(module = module_id, cluster = cluster_id,
                  p_value = NA_real_, status = "skipped: all total_frames = 0"))
  }

  warns <- character(0)

  tryCatch({

    fit_full <- withCallingHandlers(
      glmmTMB(
        n_frames ~ Fasting.state + Sex + (1 | uniMouseID),
        family = nbinom2(), offset = log(total_frames), data = df_cluster
      ),
      warning = function(w) { warns <<- c(warns, conditionMessage(w)); invokeRestart("muffleWarning") }
    )

    fit_reduced <- withCallingHandlers(
      glmmTMB(
        n_frames ~ Sex + (1 | uniMouseID),
        family = nbinom2(), offset = log(total_frames), data = df_cluster
      ),
      warning = function(w) { warns <<- c(warns, conditionMessage(w)); invokeRestart("muffleWarning") }
    )

    lrt        <- anova(fit_reduced, fit_full)
    status_msg <- if (length(warns) > 0) paste("ok, warnings:", paste(warns, collapse = " | ")) else "ok"
    tibble(module  = module_id, cluster = cluster_id,
           p_value = lrt$`Pr(>Chisq)`[2], status = status_msg)

  }, error = function(e) {
    tibble(module = module_id, cluster = cluster_id,
           p_value = NA_real_, status = paste("error:", e$message))
  })
}

cluster_lrt_results <- mouse_counts %>%
  dplyr::filter(module_labels %in% sig_modules) %>%
  group_by(module_labels, cluster_labels) %>%
  group_map(~ run_cluster_lrt_safe(
    df_cluster = .x,
    module_id  = .y$module_labels,
    cluster_id = .y$cluster_labels
  )) %>%
  bind_rows()

ok_idx2 <- grepl("^ok", cluster_lrt_results$status)
cluster_lrt_results$p_adj <- NA_real_
cluster_lrt_results$p_adj[ok_idx2] <- p.adjust(
  cluster_lrt_results$p_value[ok_idx2], method = "BH"
)

print(cluster_lrt_results)
cat("\nClusters significantly affected by fasting (BH p < 0.05):\n")
print(dplyr::filter(cluster_lrt_results, p_adj < 0.05), n=Inf)
getwd()
save(cluster_lrt_results,
     file = paste0("FFR_Module_Motif_Heatmap_nb_glmmTMB_claudeMarch5_", PHASE, "_ClusterLRT.Rdata"))

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3b: emmeans post-hoc
# For clusters significant in Step 3a, which specific fasting states differ?
#
# BH correction applied globally across all pairwise tests from all
# significant module x cluster combinations.
# ─────────────────────────────────────────────────────────────────────────────

sig_clusters <- cluster_lrt_results %>%
  dplyr::filter(p_adj < 0.05)

run_emmeans_for_cluster <- function(df_cluster) {
  fit <- glmmTMB(
    n_frames ~ Fasting.state + Sex + (1 | uniMouseID),
    family = nbinom2(), offset = log(total_frames), data = df_cluster
  )
  emm <- emmeans(fit, ~ Fasting.state, type = "response")
  # adjust = "none" here because global BH is applied afterward
  pairs(emm, adjust = "none") %>% as.data.frame()
}

emmeans_results <- mouse_counts %>%
  dplyr::filter(
    total_frames > 0,
    paste(module_labels, cluster_labels) %in%
      paste(sig_clusters$module, sig_clusters$cluster)
  ) %>%
  group_by(module_labels, cluster_labels) %>%
  group_map(~ {
    tryCatch(
      run_emmeans_for_cluster(.x) %>%
        mutate(module = .y$module_labels, cluster = .y$cluster_labels),
      error = function(e) {
        message("emmeans failed for module ", .y$module_labels,
                " cluster ", .y$cluster_labels, ": ", e$message)
        NULL
      }
    )
  }) %>%
  bind_rows()

# Global BH correction applied once across all pairwise tests
emmeans_clean <- emmeans_results %>%
  dplyr::filter(!is.na(p.value)) %>%
  mutate(p_adj_global = p.adjust(p.value, method = "BH"))

sig_emmeans <- emmeans_clean %>%
  dplyr::filter(p_adj_global < 0.05)

save(sig_emmeans,
     file = paste0("FFR_Module_Motif_Heatmap_emmeans_claudeMarch5_", PHASE, "_ClusterLRT.Rdata"))

# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────────────────────────────

cat("\n===", PHASE, "— Analysis Summary ===\n")

cat("\nStep 1 — PERMANOVA:\n")
print(perm_result)
cat("\nBetadisper (dispersion homogeneity):\n")
print(bd_anova)

cat("\nStep 2 — Modules significantly affected by fasting state (BH p < 0.05):\n")
print(dplyr::filter(module_nb_tests, p_adj < 0.05))

cat("\nStep 3a — Clusters significantly affected by fasting within significant modules (BH p < 0.05):\n")
print(dplyr::filter(cluster_lrt_results, p_adj < 0.05))

cat("\nStep 3b — Significant pairwise fasting contrasts (global BH p < 0.05):\n")
sig_emmeans %>%
  group_by(module, cluster) %>%
  summarise(
    n_sig_pairs   = n(),
    sig_contrasts = paste(contrast, collapse = "; "),
    .groups       = "drop"
  ) %>%
  print()