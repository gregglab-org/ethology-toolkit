# =============================================================================
# Plot_NB_GLM_VolcanoAndSummary.R
#
# Generates two figure types from NB GLM per-phase results:
#
#   1. Volcano plots  — effect estimate (x) vs –log10(BH-p) (y)
#      One panel per phase, faceted side-by-side, for each predictor.
#      Saved as:
#        figures/Volcano_NB_FoodConsumed.pdf
#        figures/Volcano_NB_Distance.pdf
#
#   2. Summary bar plot — count of BH-significant outcomes (p < 0.05)
#      Grouped by: predictor × phase × outcome type (mm_ vs Module_)
#      Saved as:
#        figures/Summary_NB_SigCounts.pdf
#
# Requirements: ggplot2, ggrepel, patchwork, dplyr
# Run from project root (same working directory as the NB GLM scripts).
# =============================================================================

library(ggplot2)
library(ggrepel)
library(patchwork)
library(dplyr)

# ── colour palette ─────────────────────────────────────────────────────────────
COL_MM_SIG     <- "#E05C2A"   # orange-red  — significant mm_
COL_MOD_SIG    <- "#2A6FE0"   # blue        — significant Module_
COL_NS         <- "#AAAAAA"   # grey        — not significant

ALPHA_SIG <- 0.85
ALPHA_NS  <- 0.40
SIZE_SIG  <- 2.2
SIZE_NS   <- 1.6

BH_THRESH <- 0.05

# ── helpers ───────────────────────────────────────────────────────────────────
outcome_type <- function(outcome) {
  ifelse(grepl("^mm_", outcome), "Micro-Motif", "Module")
}

sig_colour <- function(type, significant) {
  case_when(
    significant & type == "Micro-Motif" ~ "mm sig",
    significant & type == "Module"      ~ "Module sig",
    TRUE                                ~ "ns"
  )
}

# ── load results ──────────────────────────────────────────────────────────────
fc_exp  <- read.csv("results/NB_GLM_ModuleMM_FullVsReduced_Exploration.csv",  stringsAsFactors = FALSE)
fc_for  <- read.csv("results/NB_GLM_ModuleMM_FullVsReduced_Foraging.csv",     stringsAsFactors = FALSE)
dist_exp <- read.csv("results/NB_GLM_ModuleMM_Distance_FullVsReduced_Exploration.csv", stringsAsFactors = FALSE)
dist_for <- read.csv("results/NB_GLM_ModuleMM_Distance_FullVsReduced_Foraging.csv",    stringsAsFactors = FALSE)

# Ensure output folders exist
dir.create("figures", showWarnings = FALSE)

# =============================================================================
# FUNCTION: make_volcano
#   df          — one-phase results data frame
#   estimate_col — column name for the predictor coefficient
#   phase_label  — string for plot title
#   x_label      — x-axis label
# =============================================================================
make_volcano <- function(df, estimate_col, phase_label, x_label) {

  df <- df %>%
    filter(!is.na(LRT_p_BH), !is.na(.data[[estimate_col]])) %>%
    mutate(
      Type      = outcome_type(Outcome),
      Sig       = LRT_p_BH < BH_THRESH,
      ColGroup  = sig_colour(Type, Sig),
      neglog10p = -log10(pmax(LRT_p_BH, 1e-300)),
      Label     = ifelse(Sig, Outcome, NA_character_)
    )

  # axis padding
  x_range  <- range(df[[estimate_col]], na.rm = TRUE)
  x_pad    <- diff(x_range) * 0.08
  y_max    <- max(df$neglog10p, na.rm = TRUE)
  sig_line <- -log10(BH_THRESH)

  ggplot(df, aes(x = .data[[estimate_col]], y = neglog10p,
                 colour = ColGroup, size = Sig, alpha = Sig)) +
    geom_hline(yintercept = sig_line, linetype = "dashed",
               colour = "grey50", linewidth = 0.4) +
    geom_point() +
    geom_text_repel(
      aes(label = Label),
      size          = 2.5,
      max.overlaps  = 25,
      segment.size  = 0.25,
      segment.colour = "grey60",
      show.legend   = FALSE,
      na.rm         = TRUE,
      min.segment.length = 0.2
    ) +
    scale_colour_manual(
      name   = NULL,
      values = c("mm sig" = COL_MM_SIG, "Module sig" = COL_MOD_SIG, "ns" = COL_NS),
      labels = c("mm sig" = "Micro-Motif (sig.)", "Module sig" = "Module (sig.)", "ns" = "n.s.")
    ) +
    scale_size_manual(values  = c(`TRUE` = SIZE_SIG, `FALSE` = SIZE_NS), guide = "none") +
    scale_alpha_manual(values = c(`TRUE` = ALPHA_SIG, `FALSE` = ALPHA_NS), guide = "none") +
    scale_x_continuous(expand = expansion(mult = c(0.08, 0.08))) +
    scale_y_continuous(expand = expansion(mult = c(0.02, 0.08)),
                       limits = c(0, NA)) +
    labs(
      title = phase_label,
      x     = x_label,
      y     = expression(-log[10](p[BH]))
    ) +
    theme_classic(base_size = 11) +
    theme(
      plot.title      = element_text(face = "bold", size = 12, hjust = 0.5),
      legend.position = "bottom",
      legend.text     = element_text(size = 9),
      axis.title      = element_text(size = 10)
    )
}

# =============================================================================
# 1. VOLCANO — FoodConsumed
# =============================================================================
cat("Building FoodConsumed volcano plots...\n")

p_fc_exp <- make_volcano(fc_exp,  "f1_FoodConsumed_Estimate",
                         "Exploration", "NB coefficient: Food Consumed")
p_fc_for <- make_volcano(fc_for,  "f1_FoodConsumed_Estimate",
                         "Foraging",    "NB coefficient: Food Consumed")

volcano_fc <- (p_fc_exp | p_fc_for) +
  plot_annotation(
    title    = "NB GLM: Food Consumed effect on Module & Micro-Motif counts",
    subtitle = "Full vs. reduced model  •  BH-corrected p < 0.05  •  labelled points are significant",
    theme    = theme(
      plot.title    = element_text(size = 13, face = "bold"),
      plot.subtitle = element_text(size = 9,  colour = "grey40")
    )
  ) +
  plot_layout(guides = "collect") &
  theme(legend.position = "bottom")

ggsave("figures/Volcano_NB_FoodConsumed.pdf",
       volcano_fc, width = 11, height = 5.5, device = "pdf")
cat("  Saved: figures/Volcano_NB_FoodConsumed.pdf\n")

# =============================================================================
# 2. VOLCANO — Distance
# =============================================================================
cat("Building Distance volcano plots...\n")

p_dist_exp <- make_volcano(dist_exp, "f1_Distance_Estimate",
                           "Exploration", "NB coefficient: Distance (per cm)")
p_dist_for <- make_volcano(dist_for, "f1_Distance_Estimate",
                           "Foraging",    "NB coefficient: Distance (per cm)")

volcano_dist <- (p_dist_exp | p_dist_for) +
  plot_annotation(
    title    = "NB GLM: Distance effect on Module & Micro-Motif counts",
    subtitle = "Full vs. reduced model  •  BH-corrected p < 0.05  •  labelled points are significant",
    theme    = theme(
      plot.title    = element_text(size = 13, face = "bold"),
      plot.subtitle = element_text(size = 9,  colour = "grey40")
    )
  ) +
  plot_layout(guides = "collect") &
  theme(legend.position = "bottom")

ggsave("figures/Volcano_NB_Distance.pdf",
       volcano_dist, width = 11, height = 5.5, device = "pdf")
cat("  Saved: figures/Volcano_NB_Distance.pdf\n")

# =============================================================================
# 3. SUMMARY BAR PLOT — significant outcome counts
# =============================================================================
cat("Building summary bar plot...\n")

count_sig <- function(df, predictor_label, phase_label) {
  df %>%
    filter(!is.na(LRT_p_BH)) %>%
    mutate(
      Type      = outcome_type(Outcome),
      Sig       = LRT_p_BH < BH_THRESH,
      Predictor = predictor_label,
      Phase     = phase_label
    ) %>%
    group_by(Predictor, Phase, Type) %>%
    summarise(
      N_sig   = sum(Sig),
      N_total = n(),
      .groups = "drop"
    )
}

summary_df <- bind_rows(
  count_sig(fc_exp,   "Food Consumed", "Exploration"),
  count_sig(fc_for,   "Food Consumed", "Foraging"),
  count_sig(dist_exp, "Distance",      "Exploration"),
  count_sig(dist_for, "Distance",      "Foraging")
) %>%
  mutate(
    Phase     = factor(Phase,     levels = c("Exploration", "Foraging")),
    Predictor = factor(Predictor, levels = c("Food Consumed", "Distance")),
    Type      = factor(Type,      levels = c("Micro-Motif", "Module"))
  )

# total outcomes per group (for annotation)
totals <- summary_df %>%
  group_by(Predictor, Phase) %>%
  summarise(N_total = unique(N_total)[1], .groups = "drop")

bar_plot <- ggplot(summary_df,
                   aes(x = Phase, y = N_sig, fill = Type)) +
  geom_col(position = position_dodge(width = 0.7), width = 0.65) +
  geom_text(aes(label = N_sig),
            position = position_dodge(width = 0.7),
            vjust = -0.4, size = 3.5, fontface = "bold") +
  # annotate total outcomes at top of plot area
  geom_text(data = totals,
            aes(x = Phase, y = -Inf, label = paste0("n = ", N_total)),
            inherit.aes = FALSE,
            vjust = -0.3, hjust = 0.5, size = 2.8, colour = "grey50") +
  facet_wrap(~ Predictor, ncol = 2) +
  scale_fill_manual(
    name   = "Outcome type",
    values = c("Micro-Motif" = COL_MM_SIG, "Module" = COL_MOD_SIG)
  ) +
  scale_y_continuous(expand = expansion(mult = c(0.07, 0.12))) +
  labs(
    title    = "Number of BH-significant outcomes (p < 0.05)",
    subtitle = "NB GLM full vs. reduced model per phase",
    x        = NULL,
    y        = "Count of significant outcomes"
  ) +
  theme_classic(base_size = 11) +
  theme(
    plot.title      = element_text(face = "bold", size = 13),
    plot.subtitle   = element_text(size = 9, colour = "grey40"),
    strip.text      = element_text(face = "bold", size = 11),
    strip.background = element_rect(fill = "grey93", colour = NA),
    legend.position = "bottom",
    legend.text     = element_text(size = 10),
    axis.text.x     = element_text(size = 10),
    panel.grid.major.y = element_line(colour = "grey90")
  )

ggsave("figures/Summary_NB_SigCounts.pdf",
       bar_plot, width = 7, height = 5, device = "pdf")
cat("  Saved: figures/Summary_NB_SigCounts.pdf\n")

# =============================================================================
# Also print a quick text summary to console
# =============================================================================
cat("\n── Significant outcomes (BH p < 0.05) ──────────────────────────────────\n")
print(as.data.frame(summary_df[, c("Predictor", "Phase", "Type", "N_sig", "N_total")]))
cat("─────────────────────────────────────────────────────────────────────────\n")
