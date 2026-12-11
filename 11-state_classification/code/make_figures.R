# ===========================================================================
# make_figures.R
# ---------------------------------------------------------------------------
# Figure-making for the scale/power-set analysis. Deliberately standalone: it
# reads only the saved CSV outputs (no models, no refitting), so it is fast and
# safe to re-run while iterating on plot style.
#
# Currently produces: confusion-matrix figures from
#   powerset_confusion_<BASIS>.csv   (long: featureset, model, true, pred, count)
# One PDF per feature set, with every model's confusion matrix faceted into a
# single grid ("aggregate all the with_location plots into one file"). Output is
# vector PDF with EDITABLE text (base pdf device -- text stays text in Illustrator).
#
# More figure types can be added in the clearly-marked section at the bottom.
#
# Run:  Rscript make_figures.R
# ===========================================================================

# setwd("C:/Users/NeuroAdmin/GreggLab Dropbox/Jared Emery/BehaviorCartography/Jared/claude-foraging-grammar/analysis/11-hidden_markov/code")

suppressPackageStartupMessages(library(ggplot2))

# ---- settings --------------------------------------------------------------
EXPORT_DIR <- file.path("..", "results", "local_only", "full", "exported_state_sequences")  # inputs
FIG_DIR    <- file.path("..", "figures")                       # outputs (draft figures)
BASIS      <- "frame"                                          # which run's CSVs to plot
# Master state ordering, covering BOTH the 5-state runs and the collapsed 3-state
# run. Each figure uses only the states actually present in its data, in this
# order, so 5-state and 3-state confusion matrices both render correctly.
STATE_ORDER <- c("Fed", "24hr fast", "72hr fast", "12hr refeed", "1 week refeed", "Fasted", "Refed")
# Tile fill: "recall" colours each cell by its share WITHIN the true class (so
# colour is comparable across classes of different size; the diagonal shows
# recall), "count" colours by the raw count. Cell LABELS are always raw counts.
FILL_BY    <- "recall"

if (!dir.exists(FIG_DIR)) dir.create(FIG_DIR, recursive = TRUE)

# ---- helper: one faceted confusion-matrix figure for a feature set ---------
plot_confusion_grid <- function(dsub, featureset) {
  # order the facets: single scales first, then pairs, then the full model
  mods <- unique(dsub$model)
  nsc  <- vapply(strsplit(mods, "+", fixed = TRUE), length, integer(1))  # #scales in each model
  dsub$model <- factor(dsub$model, levels = mods[order(nsc, mods)])

  # states present in THIS figure (5-state, or the collapsed 3-state), in master
  # order -- so both schemes plot without hard-coding a class count
  states <- intersect(STATE_ORDER, unique(c(as.character(dsub$true), as.character(dsub$pred))))
  # axes: predicted left->right in state order; true top->bottom (reverse levels
  # so the first state sits at the top and the diagonal runs top-left to bottom-right)
  dsub$pred <- factor(dsub$pred, levels = states)
  dsub$true <- factor(dsub$true, levels = rev(states))

  # fill value: within-true-row proportion (recall on the diagonal) or raw count
  dsub$prop <- ave(dsub$count, dsub$model, dsub$true,
                   FUN = function(x) if (sum(x) > 0) x / sum(x) else x * 0)
  dsub$fill <- if (FILL_BY == "recall") dsub$prop else dsub$count
  fill_lab  <- if (FILL_BY == "recall") "proportion\nof true class" else "count"

  # normalized fill (0-1) drives adaptive label colour: dark low cells need white
  # text, bright (high) yellow cells need dark text.
  mx <- max(dsub$fill); if (!is.finite(mx) || mx == 0) mx <- 1
  dsub$filln <- dsub$fill / mx

  ggplot(dsub, aes(pred, true, fill = fill)) +
    geom_tile(color = "grey85") +
    geom_text(aes(label = count, color = filln > 0.55), size = 2.8) +   # editable counts, adaptive colour
    facet_wrap(~ model, ncol = 3) +
    # viridis "inferno": dark (low) -> bright yellow (high); warmer/less blue than magma
    scale_fill_viridis_c(option = "inferno", limits = if (FILL_BY == "recall") c(0, 1) else NULL) +
    scale_color_manual(values = c(`FALSE` = "white", `TRUE` = "grey15"), guide = "none") +
    scale_x_discrete(position = "top") +
    labs(title = sprintf("Held-out (CV) confusion matrices - %s (%s)", featureset, BASIS),
         x = "predicted state", y = "true state", fill = fill_lab) +
    coord_fixed() +
    theme_minimal(base_size = 9) +
    theme(axis.text.x = element_text(angle = 45, hjust = 0),
          panel.grid  = element_blank(),
          strip.text  = element_text(face = "bold"))
}

# ---- build one PDF per feature set -----------------------------------------
conf_csv <- file.path(EXPORT_DIR, sprintf("powerset_confusion_%s.csv", BASIS))
if (!file.exists(conf_csv)) stop("confusion CSV not found: ", conf_csv)
conf <- read.csv(conf_csv, stringsAsFactors = FALSE)

for (fs in unique(conf$featureset)) {
  dsub <- conf[conf$featureset == fs, ]
  p    <- plot_confusion_grid(dsub, fs)
  nmod <- length(unique(dsub$model))
  ncol <- min(nmod, 3); nrow <- ceiling(nmod / ncol)          # grid shape (matches facet_wrap ncol=3)
  out  <- file.path(FIG_DIR, sprintf("confusion_%s_%s.pdf", fs, BASIS))
  ggsave(out, p, width = 3.4 * ncol + 1, height = 3.2 * nrow + 0.7, device = "pdf")  # editable-text PDF
  cat("saved ->", out, "\n")
}

# ===========================================================================
# ADD MORE FIGURES BELOW
# e.g. a commonality bar chart from powerset_<BASIS>_<featureset>.csv,
# or per-class F1 from powerset_classmetrics_<BASIS>.csv. Keep the same
# pattern: read a saved CSV, build a ggplot, ggsave() a vector PDF to FIG_DIR.
# ===========================================================================
