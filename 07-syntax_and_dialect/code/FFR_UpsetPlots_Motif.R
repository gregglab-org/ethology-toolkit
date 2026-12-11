# ----------------- Settings -----------------
input_dir <- "~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25/BehavioralVocabulary/Motif_Location_Module_csvs"
# if your path contains ~, expand:
input_dir <- path.expand(input_dir)

# ----------------- Packages -----------------
if (!requireNamespace("UpSetR", quietly = TRUE)) install.packages("UpSetR")
if (!requireNamespace("dplyr", quietly = TRUE)) install.packages("dplyr")
if (!requireNamespace("readr", quietly = TRUE)) install.packages("readr") # optional but handy
library(UpSetR)
library(dplyr)
library(readr)

# ----------------- Read data -----------------
files <- list.files(path = input_dir, pattern = "\\.csv$", full.names = TRUE)
if (length(files) == 0) stop("No CSV files found in: ", input_dir)

# bind rows; readr::read_csv is fast and safe; fallback to read.csv if you prefer
df_all <- bind_rows(lapply(files, function(f) read_csv(f, show_col_types = FALSE)))

# ----------------- Basic checks & filter -----------------
required_cols <- c("Fasting.state", "cluster_labels")
missing_cols <- setdiff(required_cols, names(df_all))
if (length(missing_cols) > 0) stop("Missing required columns: ", paste(missing_cols, collapse = ", "))

# Remove cluster_labels == -1 (handle numeric or character)
df_all <- df_all %>%
  mutate(cluster_labels = as.character(cluster_labels)) %>%
  filter(cluster_labels != "-1")

# # Optional: drop rows with NA Motif_Location or NA Fasting.state
# df_all <- df_all %>% filter(!is.na(Motif_Module) & Motif_Module != "" & !is.na(Fasting.state) & Fasting.state != "")

##########

# Select one phase or do not run to keep both phases
df_all <- df_all[df_all$Phase == "Foraging",] # "Exploration"

##########

# --- Make presence/absence matrix -------------------------------------------
# Keep distinct pairs (so duplicates in file don't inflate counts)
df_pairs <- df_all %>%
  distinct(Fasting.state, cluster_labels) %>%
  mutate(present = 1)

# pivot to wide: one row per Motif_Location, columns = Fasting.state (0/1)
presence_wide <- df_pairs %>%
  pivot_wider(
    names_from  = Fasting.state,
    values_from = present,
    values_fill = list(present = 0)
  ) %>%
  arrange(cluster_labels)

state_cols <- setdiff(colnames(presence_wide), "cluster_labels")

# --- convert presence_wide to a plain 0/1 data.frame for UpSetR ---
# make a copy to avoid modifying the original
pw <- as.data.frame(presence_wide, stringsAsFactors = FALSE)

# check the motif column name and stop with a helpful message if missing
if (!"cluster_labels" %in% colnames(pw)) {
  stop("Column 'cluster_labels' not found in presence_wide. Check the column name (case sensitive).")
}

# set rownames from cluster_labels and remove that column
rownames(pw) <- pw$cluster_labels
pw$cluster_labels <- NULL

# coerce all remaining columns to integer 0/1 (handles characters, factors, logical, or numeric)
pw[] <- lapply(pw, function(x) {
  # try numeric conversion first, then coerce to 0/1
  xn <- suppressWarnings(as.numeric(as.character(x)))
  if (all(is.na(xn))) {
    # fallback: treat non-numeric truthy values as 1 (e.g., "TRUE", "T", "yes")
    as.integer(as.logical(x))
  } else {
    as.integer(xn > 0)
  }
})

# quick sanity checks
cat("clusters_labels (rows):", nrow(pw), "\n")
cat("Fasting.states (sets):", ncol(pw), "\n")
print(colSums(pw))  # how many motif_locations per state

# reverse the order of the Fasting.states (so Fed appears at the top)
pw <- pw[, c("Fed", "24hr fast", "72hr fast",
             "72hr fast + 12hr refeed",
             "72hr fast + 1 week refeed")]
             
# --- plot with UpSetR ---
upset(pw,
      nsets = ncol(pw),
      sets = colnames(pw),
      order.by = "freq",
      keep.order = FALSE,
      mb.ratio = c(0.6, 0.4),
      mainbar.y.label = "Number of mirco-motifs in intersection",
      sets.x.label = "micro-motifs per Fasting.state",
      text.scale = c(2, 1.6, 1.6, 1.2, 1.2, 1.2))
      
      
      
      
