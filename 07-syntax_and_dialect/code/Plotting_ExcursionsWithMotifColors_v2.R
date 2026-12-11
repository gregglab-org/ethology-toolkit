### plotting Excursions with Micromotif coloring ###

input_dir <- "~/Library/CloudStorage/Dropbox-GreggLab/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25/BehavioralVocabulary/Motif_Location_Module_csvs"
# if your path contains ~, expand:
input_dir <- path.expand(input_dir)

# ----------------- Packages -----------------
if (!requireNamespace("UpSetR", quietly = TRUE)) install.packages("UpSetR")
if (!requireNamespace("dplyr", quietly = TRUE)) install.packages("dplyr")
if (!requireNamespace("readr", quietly = TRUE)) install.packages("readr") # optional but handy
library(UpSetR)
library(dplyr)
library(readr)
library(tidyverse)
library(ggplot2)
library(plot3D)

# ----------------- Read data -----------------
files <- list.files(path = input_dir, pattern = "\\.csv$", full.names = TRUE)
if (length(files) == 0) stop("No CSV files found in: ", input_dir)

head(files)
file = files[grepl("Exploration_17", files)] # Select mouse and phase
file

df <- read.csv(file[1])

head(df)

df2 <- read.csv("~/Library/CloudStorage/Dropbox-GreggLab/Coni Hoerndli/BehaviorCartography/MouseTrackingData/new_deepfeats_files_august/refed/trial10_arena3_mouse17_Exploration_72hr fast + 12hr refeed.csv")

df3 <- df2[-1,]
df4 <- df3[-nrow(df3),]

dfc <- cbind(df4[,1:2],df)

dfc$Xc = -dfc$Xc
dfc$Yc = -dfc$Yc

# Identify non-NA positions
non_na <- !is.na(dfc$module_labels)

# Find start and end indices of non-NA runs
starts <- which(non_na & !c(FALSE, head(non_na, -1)))
ends   <- which(non_na & !c(tail(non_na, -1), FALSE))

# Keep only runs where the label is numeric
is_numeric_run <- sapply(starts, function(i) {
  !is.na(as.numeric(dfc$module_labels[i]))
})

#########################################
# Select the sequence to plot
start <- starts[is_numeric_run][19]
end   <- ends[is_numeric_run][19]

# Extract the sequence
sequence_df <- dfc[start:end, ]
df_sequence = sequence_df
head(df_sequence)


# Plot one sequence 
# packages
library(plot3D)
library(viridisLite)   # for turbo()

# --- INPUTS: --------------------------------
# df_all : your full dataset (used to compute global levels & axis ranges)
# dfc    : the subset to plot
# --------------------------------------------

# Global cluster levels (from the whole dataset)
global_levels <- levels(factor(dfc$cluster_labels))[-1] 
K <- length(global_levels)

# Palette for all clusters (20 distinct colors, or K if different)
# pal <- turbo(K)   # turbo(K) returns K visually separated colors

# # library(colorspace)

# pal <- qualitative_hcl(
  # 21,
  # palette = "Dark 3"
# )

library(RColorBrewer)

pal <- rev(colorRampPalette(brewer.pal(12, "Paired"))(21))


# Map subset cluster labels to numeric indices based on global_levels
# (this ensures the same cluster -> same index/color across subsets)
colvar <- match(df_sequence$cluster_labels, global_levels)   # integers 1..K (NA if cluster not present)

# Compute global x/y (and optionally z) limits from dfc
xlim_global <- range(dfc$Xc, na.rm = TRUE)
ylim_global <- range(dfc$Yc, na.rm = TRUE)
# optional: keep global time scale (uncomment if desired)
# zlim_global <- c(1, nrow(dfc))

# Prepare z (time) for the subset plot (or use absolute frame index from df_sequence if you have it)
z_vals <- seq_len(nrow(df_sequence))   # or dfc$X.1 if that's a time/frame column

# Plot: use colvar + col=pal so plot3D knows full palette and colkey can show all clusters
scatter3D(
  x = df_sequence$Xc,
  y = df_sequence$Yc,
  z = z_vals,
  colvar = colvar,
  type= "l",
  col = pal,
  clim = c(1,K),
  theta = 45,
  phi = 20,
  lwd = 8,
  cex = 0.6,                    # points + connecting lines (temporal order)
  xlim = xlim_global,
  ylim = ylim_global,
  # zlim = zlim_global,          # optional: keep z-scale consistent with df_all
  colkey = list(
    at = seq_len(K),             # positions for legend ticks (1..K)
    labels = global_levels       # labels (cluster names) from full data
  ),
  xlab = "X",
  ylab = "Y",
  zlab = "time (sec)",
  main = "Excursion (Module) with Micro-Motif color mapping"
)
