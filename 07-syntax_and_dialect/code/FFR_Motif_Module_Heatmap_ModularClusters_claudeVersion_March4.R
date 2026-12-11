library(UpSetR)
library(readr)
library(tidyverse)
library(tidyr)
library(ggplot2)
library(dplyr)
library(conflicted)
conflicts_prefer(dplyr::select)
conflicts_prefer(dplyr::filter)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION — change these to switch phase or fasting state
# ─────────────────────────────────────────────────────────────────────────────

input_dir <- path.expand("~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25/BehavioralVocabulary/Motif_Location_Module_csvs")

output_dir <- path.expand("~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25/BehavioralVocabulary/Heatmaps")

PHASE         <- "Foraging"               # "Exploration" or "Foraging"
FASTING_STATE <- "72hr fast + 1 week refeed" # one of the five fasting states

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

required_cols <- c("Fasting.state", "Motif_Module", "cluster_labels",
                   "module_labels", "Mouse.ID", "Sex", "Phase")
missing_cols <- setdiff(required_cols, names(df_all))
if (length(missing_cols) > 0) stop("Missing required columns: ", paste(missing_cols, collapse = ", "))

# CORRECTION: select columns by name rather than position
df_hm <- df_all %>%
  dplyr::select(cluster_labels, module_labels, Motif_Module,
                Mouse.ID, Sex, Phase, Fasting.state) %>%
  mutate(uniMouseID = paste(Mouse.ID, Sex, Fasting.state, sep = "_"))

# Keep only modular clusters
load('~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25/FFR_correctedFilesAndOddMouseRemoved_121125_cluster_data_ratioTest.Rdata', verbose = TRUE)
modular <- cluster_data[cluster_data$modular == TRUE, ]
Mod     <- unique(modular$cluster)

df_mod <- df_hm %>% dplyr::filter(module_labels %in% Mod)

# Filter to selected phase and fasting state
df_select <- df_mod %>%
  dplyr::filter(Phase == PHASE, Fasting.state == FASTING_STATE)

cat("Rows in df_select:", nrow(df_select), "\n")
cat("Unique mice:", n_distinct(df_select$uniMouseID), "\n")

# ─────────────────────────────────────────────────────────────────────────────
# HEATMAP DATA PREPARATION
#
# CORRECTION 1 — Per-mouse proportions averaged across mice:
#   Original pooled all frames across mice before dividing, giving
#   disproportionate weight to high-activity or high-n groups.
#   Fixed: compute each mouse's proportion per cluster within its module,
#   then average across mice.
#
# CORRECTION 2 — complete() scoped to valid cluster x module combinations:
#   Original crossed ALL clusters with ALL modules, creating biologically
#   impossible combinations and distorting proportions.
#   Fixed: complete() fills only missing mice within each observed
#   cluster x module combination, using nesting() to respect the
#   cluster-to-module mapping in the data.
#
# CORRECTION 3 — Zero-frame guard:
#   Mice with no frames in any cluster of a module (prop = 0/0 = NaN)
#   are excluded via na.rm = TRUE in the mean, which is correct — these
#   are mice not observed in this fasting state, not mice with zero usage.
# ─────────────────────────────────────────────────────────────────────────────

# Full roster of mice for this phase and fasting state
all_mice <- df_select %>%
  dplyr::select(uniMouseID) %>%
  distinct()

# Valid cluster x module combinations drawn from the FULL dataset across all
# fasting states, not just the selected one. This ensures combinations that
# exist in other fasting states but not the current one are still shown
# (as zero tiles) rather than being dropped entirely, keeping the heatmap
# layout consistent across fasting states for visual comparison.
valid_combinations <- df_mod %>%
  dplyr::select(cluster_labels, module_labels) %>%
  distinct()

# All modules including those with no data in this fasting state,
# and all clusters observed across the full dataset
all_modules_full  <- as.character(sort(unique(as.numeric(df_mod$module_labels))))
all_clusters_full <- as.character(sort(unique(as.numeric(df_mod$cluster_labels))))

heatmap_df <- df_select %>%
  count(uniMouseID, cluster_labels, module_labels, name = "n_frames") %>%
  complete(
    uniMouseID = all_mice$uniMouseID,
    nesting(!!!valid_combinations),
    fill = list(n_frames = 0)
  ) %>%
  group_by(uniMouseID, module_labels) %>%
  mutate(prop_mouse = n_frames / sum(n_frames)) %>%
  ungroup() %>%
  group_by(cluster_labels, module_labels) %>%
  summarise(mean_prop = mean(prop_mouse, na.rm = TRUE), .groups = "drop") %>%
  # Force both key columns to character before the expansion join
  mutate(
    cluster_labels = as.character(cluster_labels),
    module_labels  = as.character(module_labels)
  )

# Expand to ALL modules and clusters from the full dataset in a separate step.
# Biologically impossible combinations (cluster never observed in that module
# across any fasting state) are filled with NA and rendered as grey tiles,
# distinguishing them from true zeros (combination exists but no frames in
# this fasting state, rendered as the lowest viridis colour).
full_grid <- expand.grid(
  cluster_labels = all_clusters_full,
  module_labels  = all_modules_full,
  stringsAsFactors = FALSE
)

heatmap_df <- full_grid %>%
  left_join(heatmap_df, by = c("cluster_labels", "module_labels"))

# Sanity check: proportions should sum to ~1 per module
sanity <- heatmap_df %>%
  group_by(module_labels) %>%
  summarise(sum_prop = sum(mean_prop, na.rm = TRUE))
cat("\nProportion sums per module (should all be ~1):\n")
print(sanity, n = Inf)

# CORRECTION: numeric sort with 0 at top, highest number at bottom
module_levels  <- sort(unique(as.numeric(all_modules_full)))
cluster_levels <- sort(unique(as.numeric(all_clusters_full)))

heatmap_df <- heatmap_df %>%
  mutate(
    # modules: ascending left to right (no rev())
    # clusters: 0 at top, highest number at bottom (rev())
    module_labels  = factor(as.numeric(module_labels),  levels = module_levels),
    cluster_labels = factor(as.numeric(cluster_labels), levels = rev(cluster_levels))
  )

# ─────────────────────────────────────────────────────────────────────────────
# PLOT
# ─────────────────────────────────────────────────────────────────────────────

p <- ggplot(
  heatmap_df,
  aes(x = module_labels, y = cluster_labels, fill = mean_prop)
) +
  geom_tile(color = "white") +
  scale_fill_viridis_c(
    trans   = "sqrt",
    breaks  = c(0, 0.01, 0.05, 0.1, 0.25, 0.5),
    labels  = scales::label_number(accuracy = 0.01),
    na.value = "grey80"   # biologically impossible combinations shown in grey
  ) +
  labs(
    title = paste(PHASE, "—", FASTING_STATE),
    x     = "Module",
    y     = "Motif",
    fill  = "Mean proportion\nacross mice (sqrt scale)"
  ) +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 0, hjust = 0.5))

print(p)

# ─────────────────────────────────────────────────────────────────────────────
# SAVE
# CORRECTION: phase and fasting state added from config variables,
# not extracted from the filtered dataframe (which was fragile).
# ─────────────────────────────────────────────────────────────────────────────

heatmap_df <- heatmap_df %>%
  mutate(
    phase         = PHASE,
    Fasting.state = FASTING_STATE
  )

# File name derived from config so it always matches the actual data
file_label <- gsub(" ", "_", gsub("\\+", "plus", FASTING_STATE))
save_path  <- file.path(output_dir,
                        paste0("FFR_heatmap_df_", PHASE, "_claudeVersion_", file_label, ".Rdata"))
save(heatmap_df, file = save_path)
cat("\nSaved to:", save_path, "\n")

# Save plot
ggsave(
  filename = file.path(output_dir,
                       paste0("FFR_heatmap_", PHASE, "_", file_label, ".pdf")),
  plot   = p,
  width  = 10,
  height = 8
)