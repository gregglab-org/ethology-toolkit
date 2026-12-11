library(tidyverse)
library(UpSetR)
library(dplyr)
library(readr)
library(tidyr)
library(ggplot2)
library(conflicted)
conflicts_prefer(dplyr::select)
conflicts_prefer(dplyr::filter)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

input_dir <- path.expand("~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25/BehavioralVocabulary/Motif_Location_Module_csvs")

PHASE <- "Exploration"  # "Exploration" or "Foraging"

all_states <- c(
  "Fed",
  "24hr fast",
  "72hr fast",
  "72hr fast + 12hr refeed",
  "72hr fast + 1 week refeed"
)

# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING & PREPARATION
# ─────────────────────────────────────────────────────────────────────────────

files <- list.files(path = input_dir, pattern = "\\.csv$", full.names = TRUE)
if (length(files) == 0) stop("No CSV files found in: ", input_dir)

df_all <- bind_rows(lapply(files, function(f) read_csv(f, show_col_types = FALSE)))

# Remove noise cluster and rows with missing key variables
df_all <- df_all %>%
  mutate(cluster_labels = as.character(cluster_labels)) %>%
  dplyr::filter(
    cluster_labels != "-1",
    !is.na(module_labels), module_labels != "",
    !is.na(Fasting.state), Fasting.state != ""
  )

required_cols <- c("Fasting.state", "Motif_Module", "cluster_labels", "module_labels")
missing_cols  <- setdiff(required_cols, names(df_all))
if (length(missing_cols) > 0) stop("Missing required columns: ", paste(missing_cols, collapse = ", "))

df_hm        <- df_all[, 21:30]
df_hm$uniMouseID <- paste(df_hm$Mouse.ID, df_hm$Sex, df_hm$Fasting.state, sep = "_")
df_hms       <- df_hm[, c(1, 4:8, 10:11)]

# Keep only modular clusters
load('~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25/FFR_correctedFilesAndOddMouseRemoved_121125_cluster_data_ratioTest.Rdata', verbose = TRUE)
modular <- cluster_data[cluster_data$modular == TRUE, ]
Mod     <- unique(modular$cluster)

df_mod    <- df_hms[df_hms$module_labels %in% Mod, ]
df_select <- dplyr::filter(df_mod, Phase == PHASE)

# ─────────────────────────────────────────────────────────────────────────────
# HEATMAP FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

plot_module_heatmap <- function(df_select, module_id, all_states) {

  dfoi <- dplyr::filter(df_select, module_labels == module_id)

  if (nrow(dfoi) == 0) {
    warning("No data for module ", module_id); return(NULL)
  }

  # Clusters present in this module, sorted numerically
  module_clusters <- sort(unique(as.numeric(dfoi$cluster_labels)))

  # Full roster of mice per fasting state from the entire phase dataset,
  # not just those observed in this module. This ensures mice with 0 frames
  # in a given cluster are included in the average rather than silently dropped.
  all_mice <- df_select %>%
    dplyr::select(uniMouseID, Fasting.state) %>%
    distinct()

  # Compute per-mouse proportions then average across mice per fasting state
  heatmap_df <- dfoi %>%
    count(uniMouseID, Fasting.state, cluster_labels, name = "n_frames") %>%
    # expand to full roster of mice x fasting states x clusters
    complete(
      nesting(uniMouseID = all_mice$uniMouseID,
              Fasting.state = all_mice$Fasting.state),
      cluster_labels = as.character(module_clusters),
      fill           = list(n_frames = 0)
    ) %>%
    group_by(uniMouseID, Fasting.state) %>%
    mutate(prop_mouse = n_frames / sum(n_frames)) %>%
    ungroup() %>%
    group_by(cluster_labels, Fasting.state) %>%
    # na.rm = TRUE handles mice whose total_frames = 0 in a fasting state
    # (i.e. mice not tested in that state — these remain excluded)
    summarise(mean_prop = mean(prop_mouse, na.rm = TRUE), .groups = "drop") %>%
    mutate(
      # Reverse level order so 0 appears at top, highest number at bottom
      cluster_labels = factor(as.numeric(cluster_labels),
                              levels = rev(module_clusters)),
      Fasting.state  = factor(Fasting.state, levels = all_states)
    )

  # Sanity check
  check <- heatmap_df %>%
    group_by(Fasting.state) %>%
    summarise(sum_prop = sum(mean_prop, na.rm = TRUE))
  cat("\nModule", module_id, "— proportion sums per fasting state:\n")
  print(check)

  ggplot(heatmap_df, aes(x = Fasting.state, y = cluster_labels, fill = mean_prop)) +
    geom_tile(color = "white") +
    scale_fill_viridis_c(
      trans  = "sqrt",
      breaks = c(0, 0.01, 0.05, 0.1, 0.25, 0.5),
      labels = scales::label_number(accuracy = 0.01)
    ) +
    labs(
      title = paste("Module", module_id, "—", PHASE),
      x     = "Fasting state",
      y     = "Cluster",
      fill  = "Mean proportion\nacross mice (sqrt scale)"
    ) +
    theme_minimal() +
    theme(axis.text.x = element_text(angle = 30, hjust = 1))
}

# ─────────────────────────────────────────────────────────────────────────────
# DIAGNOSTIC: Compare pooled vs. per-mouse proportions for a single module
# Run this block to verify whether the two approaches give different results.
# If max_diff is very small (< 0.001), your data are balanced enough that
# the two methods are equivalent and the identical heatmaps are expected.
# ─────────────────────────────────────────────────────────────────────────────

diagnose_proportion_method <- function(df_select, module_id, all_states) {

  dfoi          <- dplyr::filter(df_select, module_labels == module_id)
  module_clusters <- sort(unique(as.numeric(dfoi$cluster_labels)))

  all_mice      <- df_select %>%
    dplyr::select(uniMouseID, Fasting.state) %>%
    distinct()

  # Method 1: pooled (original approach)
  pooled <- dfoi %>%
    count(cluster_labels, Fasting.state, name = "n_frames") %>%
    complete(
      cluster_labels = as.character(module_clusters),
      Fasting.state  = all_states,
      fill           = list(n_frames = 0)
    ) %>%
    group_by(Fasting.state) %>%
    mutate(prop_pooled = n_frames / sum(n_frames)) %>%
    ungroup() %>%
    dplyr::select(cluster_labels, Fasting.state, prop_pooled)

  # Method 2: per-mouse average including 0-count mice (corrected approach)
  per_mouse <- dfoi %>%
    count(uniMouseID, Fasting.state, cluster_labels, name = "n_frames") %>%
    complete(
      nesting(uniMouseID    = all_mice$uniMouseID,
              Fasting.state = all_mice$Fasting.state),
      cluster_labels = as.character(module_clusters),
      fill           = list(n_frames = 0)
    ) %>%
    group_by(uniMouseID, Fasting.state) %>%
    mutate(prop_mouse = n_frames / sum(n_frames)) %>%
    ungroup() %>%
    group_by(cluster_labels, Fasting.state) %>%
    summarise(prop_per_mouse = mean(prop_mouse, na.rm = TRUE), .groups = "drop")

  # Join and compare
  comparison <- left_join(pooled, per_mouse, by = c("cluster_labels", "Fasting.state")) %>%
    mutate(diff = abs(prop_pooled - prop_per_mouse))

  cat("\nModule", module_id, "— max difference between methods:", round(max(comparison$diff, na.rm = TRUE), 6), "\n")
  cat("Largest discrepancies:\n")
  comparison %>% arrange(desc(diff)) %>% head(10) %>% print()

  # Check n mice per fasting state (imbalance drives differences between methods)
  cat("\nMice per fasting state:\n")
  dfoi %>%
    group_by(Fasting.state) %>%
    summarise(n_mice = n_distinct(uniMouseID), .groups = "drop") %>%
    print()
}

diagnose_proportion_method(df_select, module_id = sig_modules[5], all_states = all_states)

# ─────────────────────────────────────────────────────────────────────────────
# PLOT — single module
# ─────────────────────────────────────────────────────────────────────────────

i <- sig_modules[5]
plot_module_heatmap(df_select, module_id = i, all_states = all_states)


# ─────────────────────────────────────────────────────────────────────────────
# PLOT — all significant modules, saved to PDF
# ─────────────────────────────────────────────────────────────────────────────
setwd("~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25/BehavioralVocabulary/Heatmaps")

for (i in sig_modules) {
  p <- plot_module_heatmap(df_select, module_id = i, all_states = all_states)
  if (!is.null(p)) {
    ggsave(
      filename = paste0("FFR_Module", i, "_Motif_Heatmap_claudeVersion_March_v2_", PHASE, ".pdf"),
      plot     = p,
      width    = 8,
      height   = 6
    )
  }
}