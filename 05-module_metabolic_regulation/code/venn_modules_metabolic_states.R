# =============================================================================
# Venn Diagrams: Module Regulation vs Fed State
#
# Produces a 2×2 figure saved as an editable vector PDF:
#   Top-left    : Exploration — Upregulated vs Fed
#   Top-right   : Exploration — Downregulated vs Fed
#   Bottom-left : Foraging    — Upregulated vs Fed
#   Bottom-right: Foraging    — Downregulated vs Fed
#
# Each panel contains a 4-way Venn diagram for the four metabolic conditions
# compared to Fed state, plus a companion table listing the modules in
# each region.
#
# The PDF is written with cairo_pdf(), which produces fully editable vector
# graphics (open in Illustrator or Inkscape to edit colours, text, shapes).
#
# Required packages:  ggVennDiagram, ggplot2, patchwork, dplyr, gridExtra
# Install with:
#   install.packages(c("ggVennDiagram","ggplot2","patchwork","dplyr","gridExtra","grid"))
# =============================================================================

library(ggVennDiagram)
library(ggplot2)
library(patchwork)
library(dplyr)
library(grid)
library(gridExtra)

# --------------------------------------------------------------------------- #
#  1. PATHS — edit if needed
# --------------------------------------------------------------------------- #
data_dir   <- "~/Library/CloudStorage/Dropbox-GreggLab/Coni Hoerndli/BehaviorCartography/Coni/claude-foraging-grammar-repo/analysis/05-module_metabolic_regulation/data/SigModules_combinedSexes"
result_dir <- "~/Library/CloudStorage/Dropbox-GreggLab/Coni Hoerndli/BehaviorCartography/Coni/claude-foraging-grammar-repo/analysis/05-module_metabolic_regulation/figures"

exp_file <- file.path(data_dir,
  "emmeans_signOnly_state_Module_Interaction_sigModules_ExplorationPhase_SexesCombined.txt")
for_file <- file.path(data_dir,
  "emmeans_signOnly_state_Module_Interaction_sigModules_ForagingPhase_CombinedSexes.txt")
out_file <- file.path(result_dir, "venn_modules_metabolic_states.pdf")

# --------------------------------------------------------------------------- #
#  2. LOAD DATA
# --------------------------------------------------------------------------- #
exp_df <- read.delim(exp_file, stringsAsFactors = FALSE, row.names = 1)
for_df <- read.delim(for_file, stringsAsFactors = FALSE, row.names = 1)

# Remove non-module entries (e.g. "nM" — neurons not assigned to any module)
exp_df <- exp_df[exp_df$Module != "nM", ]
for_df <- for_df[for_df$Module != "nM", ]

# --------------------------------------------------------------------------- #
#  3. DEFINE CONTRASTS AND COLOURS
# --------------------------------------------------------------------------- #
CONTRASTS <- list(
  "24h fasted" = "24hr fast - Fed",
  "72h fasted" = "72hr fast - Fed",
  "12h refed"  = "(72hr fast + 12hr refeed) - Fed",
  "1wk refed"  = "(72hr fast + 1 week refeed) - Fed"
)
COND_ORDER  <- names(CONTRASTS)
COND_COLORS <- c("24h fasted" = "#00BCD4",
                 "72h fasted" = "#555555",
                 "12h refed"  = "#8BC34A",
                 "1wk refed"  = "#2E7D32")

# --------------------------------------------------------------------------- #
#  4. EXTRACT SETS
# --------------------------------------------------------------------------- #
get_sets <- function(df) {
  lapply(CONTRASTS, function(contrast) {
    sub <- df[df$contrast == contrast, ]
    list(
      up   = unique(sub$Module[sub$estimate > 0]),
      down = unique(sub$Module[sub$estimate < 0])
    )
  })
}

exp_sets <- get_sets(exp_df)
for_sets <- get_sets(for_df)

# --------------------------------------------------------------------------- #
#  5. HELPER: build region-membership table
# --------------------------------------------------------------------------- #
build_region_table <- function(sets_list, cond_order) {
  n <- length(sets_list)
  rows <- list()
  for (mask in seq_len(2^n - 1)) {
    bits <- as.integer(intToBits(mask))[seq_len(n)]
    in_region <- NULL
    for (i in seq_len(n)) {
      if (bits[i] == 1L) {
        in_region <- if (is.null(in_region)) sets_list[[i]]
                     else intersect(in_region, sets_list[[i]])
      }
    }
    for (i in seq_len(n)) {
      if (bits[i] == 0L) in_region <- setdiff(in_region, sets_list[[i]])
    }
    if (length(in_region) > 0) {
      conds <- cond_order[bits == 1L]
      # Sort: numeric IDs first (numerically), then non-numeric (e.g. "nM")
      num_ids  <- suppressWarnings(as.integer(in_region))
      is_num   <- !is.na(num_ids)
      sorted   <- c(in_region[is_num][order(num_ids[is_num])],
                    sort(in_region[!is_num]))
      mod_labels <- ifelse(grepl("^[0-9]+$", sorted), paste0("M", sorted), sorted)
      rows[[length(rows) + 1]] <- list(
        conditions = paste(conds, collapse = " \u2229 "),
        n_conds    = sum(bits),
        modules    = paste(mod_labels, collapse = ", ")
      )
    }
  }
  do.call(rbind.data.frame, rows) |>
    arrange(n_conds, conditions)
}

# --------------------------------------------------------------------------- #
#  6. PLOT FUNCTION
# --------------------------------------------------------------------------- #
make_panel <- function(sets_named, title, title_color) {
  # sets_named: named list, names = COND_ORDER, values = integer/numeric vectors

  # Ensure all 4 conditions present (even if empty)
  # Module IDs are kept as characters (some are numeric strings, some are "nM")
  sets_clean <- lapply(COND_ORDER, function(k) {
    v <- sets_named[[k]]
    if (is.null(v) || length(v) == 0) character(0) else as.character(v)
  })
  names(sets_clean) <- COND_ORDER

  # ── Venn plot ──────────────────────────────────────────────────────────────
  vp <- ggVennDiagram(
    x           = sets_clean,
    label       = "count",
    label_alpha = 0,
    set_size    = 3.2,
    label_size  = 3.5,
    edge_size   = 0.4
  ) +
    scale_fill_gradient(low = "white", high = "#dddddd") +
    scale_color_manual(values = COND_COLORS) +
    ggtitle(title) +
    theme_void() +
    theme(
      plot.title      = element_text(colour = title_color, face = "bold",
                                     size = 11, hjust = 0.5, margin = margin(b = 6)),
      legend.position = "none",
      plot.margin     = margin(4, 4, 4, 4)
    )

  # ── Region table ───────────────────────────────────────────────────────────
  tbl_data <- build_region_table(sets_clean, COND_ORDER)

  if (nrow(tbl_data) == 0) {
    tbl_data <- data.frame(conditions = "\u2014", modules = "none",
                           stringsAsFactors = FALSE)
  }

  tbl_grob <- tableGrob(
    tbl_data[, c("conditions", "modules")],
    rows  = NULL,
    cols  = c("Condition(s)", "Modules"),
    theme = ttheme_minimal(
      core    = list(fg_params = list(fontsize = 6.5, hjust = 0, x = 0.02),
                     bg_params = list(fill = c("white", "#f5f5f5"),
                                      col  = NA)),
      colhead = list(fg_params = list(fontsize = 7, fontface = "bold"),
                     bg_params = list(fill = "#e8e8e8", col = NA)),
      padding = unit(c(2, 3), "mm")
    )
  )

  list(venn = vp, table = tbl_grob)
}

# --------------------------------------------------------------------------- #
#  7. BUILD ALL FOUR PANELS
# --------------------------------------------------------------------------- #
panels_cfg <- list(
  list(title = "Exploration \u00b7 Upregulated vs Fed",   dir = "up",   data = exp_sets, col = "#C0392B"),
  list(title = "Exploration \u00b7 Downregulated vs Fed", dir = "down", data = exp_sets, col = "#2471A3"),
  list(title = "Foraging \u00b7 Upregulated vs Fed",      dir = "up",   data = for_sets, col = "#C0392B"),
  list(title = "Foraging \u00b7 Downregulated vs Fed",    dir = "down", data = for_sets, col = "#2471A3")
)

panels_built <- lapply(panels_cfg, function(p) {
  sets_named <- lapply(p$data, function(s) s[[p$dir]])
  make_panel(sets_named, p$title, p$col)
})

# --------------------------------------------------------------------------- #
#  8. COMPOSE AND SAVE AS EDITABLE PDF
# --------------------------------------------------------------------------- #
cairo_pdf(out_file, width = 22, height = 20, onefile = TRUE)

# 2×2 grid of venns via patchwork
venn_grid <- (panels_built[[1]]$venn | panels_built[[2]]$venn) /
             (panels_built[[3]]$venn | panels_built[[4]]$venn) +
  plot_annotation(
    title    = "Module Expression Changes vs Fed State",
    subtitle = "Significant emmeans contrasts (FDR < 0.05)",
    theme    = theme(
      plot.title    = element_text(face = "bold", size = 16, hjust = 0.5),
      plot.subtitle = element_text(size = 11, hjust = 0.5, color = "#555555")
    )
  )

print(venn_grid)
dev.off()

cat("Saved editable PDF:", out_file, "\n")
cat("\nNote: Region membership tables are printed below.\n")
cat("      Open the PDF in Illustrator or Inkscape to edit all elements.\n\n")

# Print tables to console
for (i in seq_along(panels_cfg)) {
  cat(sprintf("\n%s\n", panels_cfg[[i]]$title))
  sets_named <- lapply(panels_cfg[[i]]$data, function(s) s[[panels_cfg[[i]]$dir]])
  sets_clean <- lapply(COND_ORDER, function(k) {
    v <- sets_named[[k]]
    if (is.null(v) || length(v) == 0) character(0) else as.character(v)
  })
  names(sets_clean) <- COND_ORDER
  tbl <- build_region_table(sets_clean, COND_ORDER)
  if (nrow(tbl) == 0) {
    cat("  (no significant modules)\n")
  } else {
    print(tbl[, c("conditions", "modules")], row.names = FALSE)
  }
}

# --------------------------------------------------------------------------- #
#  9. ALTERNATIVE: full figure with region tables embedded (grid + gridExtra)
# --------------------------------------------------------------------------- #
cairo_pdf(sub(".pdf", "_with_tables.pdf", out_file),
          width = 28, height = 20, onefile = TRUE)
grid.newpage()
pushViewport(viewport(layout = grid.layout(3, 4,
  widths  = unit(c(2, 1.1, 2, 1.1), "null"),
  heights = unit(c(0.08, 1, 1), "null"))))
grid.text("Module Expression Changes vs Fed State",
          vp = viewport(layout.pos.row = 1, layout.pos.col = 1:4),
          gp = gpar(fontface = "bold", fontsize = 18))
panel_positions <- list(c(2,1), c(2,3), c(3,1), c(3,3))
table_positions <- list(c(2,2), c(2,4), c(3,2), c(3,4))
for (i in 1:4) {
  print(panels_built[[i]]$venn,
        vp = viewport(layout.pos.row = panel_positions[[i]][1],
                      layout.pos.col = panel_positions[[i]][2]))
  grid.draw(editGrob(panels_built[[i]]$table,
    vp = viewport(layout.pos.row = table_positions[[i]][1],
                  layout.pos.col = table_positions[[i]][2])))
}
dev.off()

cat("\nAlso saved version with embedded tables:",
    sub(".pdf", "_with_tables.pdf", out_file), "\n")
