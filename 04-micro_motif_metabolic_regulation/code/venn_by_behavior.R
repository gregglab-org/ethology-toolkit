# =============================================================================
# venn_by_behavior.R
#
# Produces a 2-panel editable vector PDF:
#   Panel 1 (top)    : Exploration — all significantly changed micro-motifs
#                      (upregulated OR downregulated vs Fed, per condition)
#   Panel 2 (bottom) : Foraging   — all significantly changed micro-motifs
#
# Each panel is a 4-way Venn diagram across the four metabolic conditions
# compared to Fed, with a companion region-membership table to its right.
#
# Saved with cairo_pdf() → fully editable in Illustrator / Inkscape.
#
# Required packages:
#   install.packages(c("ggVennDiagram","ggplot2","patchwork","dplyr","gridExtra","grid"))
# =============================================================================

library(ggVennDiagram)
library(ggplot2)
library(patchwork)
library(dplyr)
library(grid)
library(gridExtra)

# --------------------------------------------------------------------------- #
#  1. PATHS
# --------------------------------------------------------------------------- #
data_dir   <- "~/Library/CloudStorage/Dropbox-GreggLab/Coni Hoerndli/BehaviorCartography/Coni/claude-foraging-grammar-repo/analysis/04-micro_motif_metabolic_regulation/data"
result_dir <- "~/Library/CloudStorage/Dropbox-GreggLab/Coni Hoerndli/BehaviorCartography/Coni/claude-foraging-grammar-repo/analysis/04-micro_motif_metabolic_regulation/figures"

exp_file <- file.path(data_dir,
  "emmeans_signOnly_state_cluster.ID_Interaction_sigModules_Exploration_male&female.txt")
for_file <- file.path(data_dir,
  "emmeans_signOnly_state_cluster.ID_Interaction_sigModules_Foraging_male&female.txt")
out_file <- file.path(result_dir, "venn_by_behavior.pdf")

# --------------------------------------------------------------------------- #
#  2. LOAD DATA
# --------------------------------------------------------------------------- #
exp_df <- read.delim(exp_file, stringsAsFactors = FALSE)
for_df <- read.delim(for_file, stringsAsFactors = FALSE)

# --------------------------------------------------------------------------- #
#  3. CONTRASTS AND COLOURS
# --------------------------------------------------------------------------- #
CONTRASTS <- list(
  "24h fasted" = "24hr fast - Fed",
  "72h fasted" = "72hr fast - Fed",
  "12h refed"  = "(72hr fast + 12hr refeed) - Fed",
  "1wk refed"  = "(72hr fast + 1 week refeed) - Fed"
)
COND_ORDER  <- names(CONTRASTS)
COND_COLORS <- c(
  "24h fasted" = "#00BCD4",
  "72h fasted" = "#555555",
  "12h refed"  = "#8BC34A",
  "1wk refed"  = "#2E7D32"
)

# --------------------------------------------------------------------------- #
#  4. EXTRACT SETS: union of up- and downregulated per condition
# --------------------------------------------------------------------------- #
get_all_sig <- function(df) {
  # Returns a named list (one entry per condition) of integer vectors:
  # the union of micro-motifs significantly up OR down vs Fed.
  lapply(CONTRASTS, function(contrast) {
    sub <- df[df$contrast == contrast, ]
    unique(as.integer(sub$cluster.ID))   # all significant, regardless of direction
  })
}

exp_sets <- get_all_sig(exp_df)
for_sets <- get_all_sig(for_df)

# --------------------------------------------------------------------------- #
#  5. REGION-MEMBERSHIP TABLE HELPER
# --------------------------------------------------------------------------- #
build_region_table <- function(sets_list, cond_order) {
  n    <- length(sets_list)
  rows <- list()
  for (mask in seq_len(2^n - 1)) {
    bits      <- as.integer(intToBits(mask))[seq_len(n)]
    in_region <- NULL
    for (i in seq_len(n)) {
      if (bits[i] == 1L)
        in_region <- if (is.null(in_region)) sets_list[[i]]
                     else intersect(in_region, sets_list[[i]])
    }
    for (i in seq_len(n))
      if (bits[i] == 0L) in_region <- setdiff(in_region, sets_list[[i]])
    if (length(in_region) > 0) {
      rows[[length(rows) + 1]] <- list(
        conditions   = paste(cond_order[bits == 1L], collapse = " \u2229 "),
        n_conds      = sum(bits),
        micro_motifs = paste(paste0("MM", sort(in_region)), collapse = ", ")
      )
    }
  }
  do.call(rbind.data.frame, rows) |> arrange(n_conds, conditions)
}

# --------------------------------------------------------------------------- #
#  6. BUILD ONE PANEL (Venn + table grob)
# --------------------------------------------------------------------------- #
make_panel <- function(sets_named, title, title_color) {

  sets_clean <- lapply(COND_ORDER, function(k) {
    v <- sets_named[[k]]
    if (is.null(v)) integer(0) else as.integer(v)
  })
  names(sets_clean) <- COND_ORDER

  # ── Venn ──────────────────────────────────────────────────────────────────
  vp <- ggVennDiagram(
    x           = sets_clean,
    label       = "count",
    label_alpha = 0,
    set_size    = 3.5,
    label_size  = 4,
    edge_size   = 0.4
  ) +
    scale_fill_gradient(low = "white", high = "#cccccc") +
    scale_color_manual(values = COND_COLORS) +
    ggtitle(title) +
    theme_void() +
    theme(
      plot.title      = element_text(colour = title_color, face = "bold",
                                     size = 13, hjust = 0.5,
                                     margin = margin(b = 8)),
      legend.position = "none",
      plot.margin     = margin(6, 6, 6, 6)
    )

  # ── Table ─────────────────────────────────────────────────────────────────
  tbl_data <- build_region_table(sets_clean, COND_ORDER)
  if (nrow(tbl_data) == 0)
    tbl_data <- data.frame(conditions = "\u2014", micro_motifs = "none",
                           stringsAsFactors = FALSE)

  tbl_grob <- tableGrob(
    tbl_data[, c("conditions", "micro_motifs")],
    rows  = NULL,
    cols  = c("Condition(s)", "Micro-Motifs"),
    theme = ttheme_minimal(
      core    = list(
        fg_params = list(fontsize = 7, hjust = 0, x = 0.03),
        bg_params = list(fill = rep(c("white", "#f4f4f4"), length.out = nrow(tbl_data)),
                         col  = NA)
      ),
      colhead = list(
        fg_params = list(fontsize = 8, fontface = "bold", hjust = 0, x = 0.03),
        bg_params = list(fill = "#e0e0e0", col = NA)
      ),
      padding = unit(c(2.5, 4), "mm")
    )
  )

  list(venn = vp, table = tbl_grob)
}

# --------------------------------------------------------------------------- #
#  7. BUILD PANELS
# --------------------------------------------------------------------------- #
panels_cfg <- list(
  list(title = "Exploration \u00b7 All Significant Changes vs Fed",
       sets  = exp_sets,  col = "#6A3D9A"),
  list(title = "Foraging \u00b7 All Significant Changes vs Fed",
       sets  = for_sets,  col = "#B15928")
)

panels_built <- lapply(panels_cfg, function(p) make_panel(p$sets, p$title, p$col))

# --------------------------------------------------------------------------- #
#  8. COMPOSE: each row = Venn (width 2) + Table (width 1)
# --------------------------------------------------------------------------- #
make_row <- function(pb) {
  pb$venn + wrap_elements(pb$table) +
    plot_layout(widths = c(2.2, 1))
}

full_fig <-
  make_row(panels_built[[1]]) /
  make_row(panels_built[[2]]) +
  plot_annotation(
    title    = "Micro-Motif Significant Changes vs Fed State",
    subtitle = "All significant emmeans contrasts (FDR\u00a0<\u00a00.05) \u2014 up- and downregulated combined",
    theme    = theme(
      plot.title    = element_text(face = "bold", size = 16, hjust = 0.5),
      plot.subtitle = element_text(size = 11,  hjust = 0.5, colour = "#555555",
                                   margin = margin(b = 10))
    )
  )

# --------------------------------------------------------------------------- #
#  9. SAVE AS EDITABLE PDF
# --------------------------------------------------------------------------- #
cairo_pdf(out_file, width = 20, height = 18, onefile = TRUE)
print(full_fig)
dev.off()

cat("Saved editable PDF:", out_file, "\n")

# --------------------------------------------------------------------------- #
# 10. PRINT REGION TABLES TO CONSOLE
# --------------------------------------------------------------------------- #
for (p in panels_cfg) {
  cat(sprintf("\n%s\n", p$title))
  sets_clean <- lapply(COND_ORDER, function(k) {
    v <- p$sets[[k]]; if (is.null(v)) integer(0) else as.integer(v)
  })
  names(sets_clean) <- COND_ORDER
  tbl <- build_region_table(sets_clean, COND_ORDER)
  if (nrow(tbl) == 0) cat("  (no significant micro-motifs)\n")
  else print(tbl[, c("conditions", "micro_motifs")], row.names = FALSE)
}
