# =============================================================================
# venn_by_direction.R
#
# Produces a 2-panel editable vector PDF:
#   Panel 1 (top)    : Upregulated vs Fed — Exploration ∪ Foraging combined
#   Panel 2 (bottom) : Downregulated vs Fed — Exploration ∪ Foraging combined
#
# Per condition, each set is the union of significantly up- (or down-)
# regulated micro-motifs across both behavioral phases.  This reveals which
# micro-motifs change in the same direction regardless of behavior context.
#
# Each panel is a 4-way Venn across the four metabolic conditions, with a
# companion region-membership table to its right.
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
out_file <- file.path(result_dir, "venn_by_direction.pdf")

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
#  4. EXTRACT SETS: up and down, per behavior
# --------------------------------------------------------------------------- #
get_sets <- function(df) {
  lapply(CONTRASTS, function(contrast) {
    sub <- df[df$contrast == contrast, ]
    list(
      up   = unique(as.integer(sub$cluster.ID[sub$estimate > 0])),
      down = unique(as.integer(sub$cluster.ID[sub$estimate < 0]))
    )
  })
}

exp_sets <- get_sets(exp_df)
for_sets <- get_sets(for_df)

# Combined sets: union across both behaviors, per direction
# Each element is a named list (one entry per condition) of integer vectors.
union_sets <- function(sets_a, sets_b, direction) {
  lapply(COND_ORDER, function(cond) {
    union(sets_a[[cond]][[direction]], sets_b[[cond]][[direction]])
  }) |> setNames(COND_ORDER)
}

up_sets   <- union_sets(exp_sets, for_sets, "up")
down_sets <- union_sets(exp_sets, for_sets, "down")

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
make_panel <- function(sets_named, title, title_color, fill_high) {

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
    scale_fill_gradient(low = "white", high = fill_high) +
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
  list(
    title     = "Upregulated vs Fed \u00b7 Exploration \u222a Foraging",
    sets      = up_sets,
    col       = "#C0392B",
    fill_high = "#FADBD8"   # light red tint for upregulated
  ),
  list(
    title     = "Downregulated vs Fed \u00b7 Exploration \u222a Foraging",
    sets      = down_sets,
    col       = "#2471A3",
    fill_high = "#D6EAF8"   # light blue tint for downregulated
  )
)

panels_built <- lapply(panels_cfg, function(p)
  make_panel(p$sets, p$title, p$col, p$fill_high))

# --------------------------------------------------------------------------- #
#  8. COMPOSE: each row = Venn (width 2.2) + Table (width 1)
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
    subtitle = "Exploration \u222a Foraging \u2014 separated by direction of change (FDR\u00a0<\u00a00.05)",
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

# --------------------------------------------------------------------------- #
# 11. BONUS: print per-condition set sizes for quick sanity check
# --------------------------------------------------------------------------- #
cat("\n--- Set sizes (n micro-motifs) ---\n")
cat(sprintf("%-14s  %12s  %14s\n", "Condition", "Up (Exp\u222aFor)", "Down (Exp\u222aFor)"))
for (k in COND_ORDER) {
  cat(sprintf("%-14s  %12d  %14d\n", k,
              length(up_sets[[k]]), length(down_sets[[k]])))
}
