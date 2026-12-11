# =============================================================================
# Plot_NB_GLM_HeatmapAndDotplot.R
#
# Generates two figure types from NB GLM per-phase results (FoodConsumed +
# Distance), combining all four conditions into a single view:
#
#   1. Significance heatmap
#      Rows = outcomes (mm_ then Module_, sorted within group by mean -log10p)
#      Columns = Exploration_FC | Foraging_FC | Exploration_Dist | Foraging_Dist
#      Fill = –log10(BH-corrected p);  asterisk overlay for p < 0.05
#      Saved as: figures/Heatmap_NB_Significance.pdf
#
#   2. Dot plot (effect size + direction + significance)
#      Same row/column layout as heatmap
#      Dot colour = NB coefficient (diverging: blue–white–red)
#      Dot size   = –log10(BH p)
#      Grey ring marks BH-significant outcomes
#      Saved as: figures/Dotplot_NB_EffectSize.pdf
#
# Requirements: ggplot2, dplyr, tidyr, scales
# Run from project root.
# =============================================================================

library(ggplot2)
library(dplyr)
library(tidyr)
library(scales)

BH_THRESH <- 0.05

# ── helpers ───────────────────────────────────────────────────────────────────
outcome_type <- function(x) ifelse(grepl("^mm_", x), "Micro-Motif", "Module")

# ── load results ──────────────────────────────────────────────────────────────
fc_exp   <- read.csv("results/NB_GLM_ModuleMM_FullVsReduced_Exploration.csv",          stringsAsFactors = FALSE)
fc_for   <- read.csv("results/NB_GLM_ModuleMM_FullVsReduced_Foraging.csv",             stringsAsFactors = FALSE)
dist_exp <- read.csv("results/NB_GLM_ModuleMM_Distance_FullVsReduced_Exploration.csv", stringsAsFactors = FALSE)
dist_for <- read.csv("results/NB_GLM_ModuleMM_Distance_FullVsReduced_Foraging.csv",    stringsAsFactors = FALSE)

dir.create("figures", showWarnings = FALSE)

# =============================================================================
# Build a single long data frame with all four conditions
# =============================================================================
prep_condition <- function(df, condition_label, estimate_col) {
  df %>%
    filter(!is.na(LRT_p_BH), !is.na(.data[[estimate_col]])) %>%
    transmute(
      Outcome   = Outcome,
      Condition = condition_label,
      Estimate  = .data[[estimate_col]],
      p_BH      = LRT_p_BH,
      neglog10p = -log10(pmax(LRT_p_BH, 1e-300)),
      Sig       = LRT_p_BH < BH_THRESH
    )
}

long <- bind_rows(
  prep_condition(fc_exp,   "Exploration\nFood Consumed", "f1_FoodConsumed_Estimate"),
  prep_condition(fc_for,   "Foraging\nFood Consumed",    "f1_FoodConsumed_Estimate"),
  prep_condition(dist_exp, "Exploration\nDistance",      "f1_Distance_Estimate"),
  prep_condition(dist_for, "Foraging\nDistance",         "f1_Distance_Estimate")
) %>%
  mutate(
    Type      = outcome_type(Outcome),
    Condition = factor(Condition, levels = c(
      "Exploration\nFood Consumed", "Foraging\nFood Consumed",
      "Exploration\nDistance",      "Foraging\nDistance"
    )),
    Sig_label = ifelse(Sig, "*", "")
  )

# ── outcome ordering ──────────────────────────────────────────────────────────
# Within each type, rank outcomes by mean –log10(p) across all four conditions
outcome_order <- long %>%
  group_by(Outcome, Type) %>%
  summarise(mean_nlp = mean(neglog10p, na.rm = TRUE), .groups = "drop") %>%
  arrange(Type, mean_nlp) %>%          # ascending so top = most significant
  pull(Outcome)

long <- long %>%
  mutate(Outcome = factor(Outcome, levels = outcome_order))

# Facet strip positions (where mm_ ends and Module begins)
type_breaks <- long %>%
  distinct(Outcome, Type) %>%
  mutate(Outcome = factor(Outcome, levels = outcome_order),
         y_pos   = as.integer(Outcome))

# =============================================================================
# Shared theme
# =============================================================================
theme_heatmap <- function() {
  theme_minimal(base_size = 10) %+replace%
    theme(
      panel.grid      = element_blank(),
      axis.text.x     = element_text(size = 9,  colour = "grey20"),
      axis.text.y     = element_text(size = 6.5, colour = "grey20"),
      axis.title      = element_blank(),
      legend.position = "right",
      legend.title    = element_text(size = 9),
      legend.text     = element_text(size = 8),
      plot.title      = element_text(face = "bold", size = 13, hjust = 0),
      plot.subtitle   = element_text(size = 9, colour = "grey45", hjust = 0),
      strip.text      = element_text(face = "bold", size = 9)
    )
}

# =============================================================================
# 1. SIGNIFICANCE HEATMAP  — fill = –log10(BH p), asterisk for sig
# =============================================================================
cat("Building significance heatmap...\n")

# cap –log10 p at 99th percentile so one extreme outcome doesn't crush palette
cap_val <- quantile(long$neglog10p, 0.99, na.rm = TRUE)
long_h  <- long %>%
  mutate(neglog10p_capped = pmin(neglog10p, cap_val))

heatmap_plot <- ggplot(long_h,
                       aes(x = Condition, y = Outcome, fill = neglog10p_capped)) +
  geom_tile(colour = "white", linewidth = 0.25) +
  geom_text(aes(label = Sig_label), size = 3, colour = "white",
            vjust = 0.75, fontface = "bold") +
  # type separator line
  geom_hline(
    data = type_breaks %>%
      group_by(Type) %>%
      summarise(y_max = max(y_pos) + 0.5, .groups = "drop") %>%
      filter(Type == "Micro-Motif"),        # line above mm_ group
    aes(yintercept = y_max),
    colour = "grey40", linewidth = 0.6, linetype = "solid",
    inherit.aes = FALSE
  ) +
  scale_fill_gradientn(
    name   = expression(-log[10](p[BH])),
    colours = c("#F7FBFF", "#6BAED6", "#08519C", "#08306B"),
    values  = rescale(c(0, 1.3, 3, cap_val)),
    limits  = c(0, cap_val),
    oob     = squish
  ) +
  # right-side annotation: outcome type label
  annotate("text",
           x     = 4.7,
           y     = c(median(type_breaks$y_pos[type_breaks$Type == "Micro-Motif"]),
                     median(type_breaks$y_pos[type_breaks$Type == "Module"])),
           label = c("Micro-\nMotif", "Module"),
           size  = 3, colour = "grey30", fontface = "italic",
           hjust = 0) +
  coord_cartesian(clip = "off") +
  labs(
    title    = "Significance heatmap: NB GLM full vs. reduced model",
    subtitle = paste0("Fill = –log10(BH-corrected p)  |  * = p < 0.05  |  ",
                      "Outcomes sorted by mean significance within type")
  ) +
  theme_heatmap() +
  theme(plot.margin = margin(5, 55, 5, 5))

# figure height scales with number of outcomes
n_outcomes <- length(levels(long_h$Outcome))
fig_h      <- max(6, n_outcomes * 0.175 + 1.5)

ggsave("~/Library/CloudStorage/Dropbox-GreggLab/Coni Hoerndli/BehaviorCartography/Coni/claude-foraging-grammar-repo/analysis/10-outcome-regression/figures/Heatmap_NB_Significance.pdf",
       heatmap_plot, width = 8, height = fig_h, device = "pdf")
cat("  Saved: figures/Heatmap_NB_Significance.pdf\n")

# =============================================================================
# 2. DOT PLOT — size = –log10(BH p), colour = NB coefficient (diverging)
# =============================================================================
cat("Building dot plot...\n")

# Scale estimates within each predictor so FC and Distance are comparable
# (Distance estimates are ~1000x smaller due to raw cm scale).
# We z-score within predictor group so both use the same colour scale.
long_d <- long %>%
  mutate(
    Predictor = ifelse(grepl("Food", as.character(Condition)),
                       "Food Consumed", "Distance")
  ) %>%
  group_by(Predictor) %>%
  mutate(
    est_z = as.numeric(scale(Estimate))   # z-score within predictor
  ) %>%
  ungroup()

# colour scale limits: symmetric around 0
clim <- max(abs(long_d$est_z), na.rm = TRUE)

dot_plot <- ggplot(long_d,
                   aes(x = Condition, y = Outcome)) +
  # background tile to show grid structure
  geom_tile(fill = "grey97", colour = "grey90", linewidth = 0.2) +
  # non-significant dots (smaller, muted)
  geom_point(data = filter(long_d, !Sig),
             aes(size = neglog10p, colour = est_z),
             shape = 16, alpha = 0.35) +
  # significant dots (full opacity + ring)
  geom_point(data = filter(long_d, Sig),
             aes(size = neglog10p, colour = est_z),
             shape = 21, stroke = 0.8, fill = NA,
             colour = "grey20") +
  geom_point(data = filter(long_d, Sig),
             aes(size = neglog10p, colour = est_z),
             shape = 16, alpha = 0.9) +
  # type separator
  geom_hline(
    data = type_breaks %>%
      group_by(Type) %>%
      summarise(y_max = max(y_pos) + 0.5, .groups = "drop") %>%
      filter(Type == "Micro-Motif"),
    aes(yintercept = y_max),
    colour = "grey40", linewidth = 0.6,
    inherit.aes = FALSE
  ) +
  # right-side outcome type label
  annotate("text",
           x     = 4.7,
           y     = c(median(type_breaks$y_pos[type_breaks$Type == "Micro-Motif"]),
                     median(type_breaks$y_pos[type_breaks$Type == "Module"])),
           label = c("Micro-\nMotif", "Module"),
           size  = 3, colour = "grey30", fontface = "italic",
           hjust = 0) +
  scale_colour_gradientn(
    name    = "Effect size\n(z-scored\nwithin predictor)",
    colours = c("#2166AC", "#92C5DE", "white", "#F4A582", "#D6604D"),
    values  = rescale(c(-clim, -clim/2, 0, clim/2, clim)),
    limits  = c(-clim, clim),
    oob     = squish
  ) +
  scale_size_continuous(
    name   = expression(-log[10](p[BH])),
    range  = c(0.5, 4.5),
    breaks = c(1, 2, 4, 8),
    labels = c("1", "2", "4", "8")
  ) +
  coord_cartesian(clip = "off") +
  labs(
    title    = "Effect size & significance: NB GLM full vs. reduced model",
    subtitle = paste0("Dot size = –log10(BH p)  |  Dot colour = NB coefficient (z-scored within predictor)\n",
                      "Outlined dots = BH-significant (p < 0.05)")
  ) +
  theme_heatmap() +
  theme(plot.margin = margin(5, 55, 5, 5))

ggsave("~/Library/CloudStorage/Dropbox-GreggLab/Coni Hoerndli/BehaviorCartography/Coni/claude-foraging-grammar-repo/analysis/10-outcome-regression/figures/Dotplot_NB_EffectSize.pdf",
       dot_plot, width = 8, height = fig_h, device = "pdf")
cat("  Saved: figures/Dotplot_NB_EffectSize.pdf\n")

cat("\nDone. Three figures in figures/:\n")
cat("  Heatmap_NB_Significance.pdf\n")
cat("  Dotplot_NB_EffectSize.pdf\n")
